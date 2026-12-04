"""Arbiter training data: ``LabeledExample`` JSONL + per-state frames npz.

On-disk contract (the data engine writes these; see also cove/core/types.py)
---------------------------------------------------------------------------
JSONL, one ``LabeledExample`` per line::

    {"state_id": str, "goal": str, "subgoal": str, "frames_path": str,
     "options": [{"id", "skill", "kind", "params", "card", "done_when"}, ...],
     "q_hat": [float]*K, "on_track": float|null, "goal_reached": float, "no_option": float,
     "library_version": int, "split": "train"|"val"|"test",
     "current_option_id": str|null}          # optional extra field (else on_track is masked)

``frames_path`` (absolute, or relative to the JSONL's directory) is an ``.npz``
with uint8 arrays ``head_left`` and ``head_right`` of shape ``(N, H, W, 3)``
(last N instants, oldest first), optional ``wrist`` and ``step`` ``(N,)``.
``on_track`` may be null/NaN when nothing is running; it is then masked.
"""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from cove.core.types import ESCALATE_SKILL, SAFE_SKILL, Frames, LabeledExample, Option

from .prompt import ArbiterPrompt, PromptConfig, PromptTargets, build_prompt_from_parts, frames_to_images, targets_for


def example_to_json(ex: LabeledExample, current_option_id: str | None = None) -> str:
    d = asdict(ex)
    d["q_hat"] = [float(v) for v in np.asarray(ex.q_hat)]
    d["current_option_id"] = current_option_id
    return json.dumps(d)


def example_from_json(line: str) -> tuple[LabeledExample, str | None]:
    d = json.loads(line)
    cur = d.pop("current_option_id", None)
    d.pop("aux", None)  # v4a training-only targets, read by LabeledDataset(aux_names=...)
    d.pop("proprio", None)  # v4b proprioception history, read by LabeledDataset when enabled
    d.pop("start_frame", None)  # LFM3 option records (scripts/lfm3_enrich_labels.py), read by LabeledDataset
    d.pop("happening", None)
    d.pop("lag_frames", None)
    d["options"] = [Option(**o) for o in d["options"]]
    d["q_hat"] = np.asarray(d["q_hat"], dtype=np.float32)
    for k in ("on_track", "goal_reached", "no_option"):
        d[k] = float("nan") if d.get(k) is None else float(d[k])
    return LabeledExample(**d), cur


def load_frames(path: str | Path) -> list[Frames]:
    with np.load(path) as z:
        L, R = z["head_left"], z["head_right"]
        step = z["step"] if "step" in z.files else None
        return [Frames(head_left=L[i][None], head_right=R[i][None],
                       step=None if step is None else np.asarray([step[i]])) for i in range(L.shape[0])]


def save_frames(path: str | Path, left: np.ndarray, right: np.ndarray, step: np.ndarray | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    kw = {"head_left": left.astype(np.uint8), "head_right": right.astype(np.uint8)}
    if step is not None:
        kw["step"] = np.asarray(step)
    np.savez_compressed(path, **kw)


class LabeledDataset:
    """In-memory index over a JSONL file; frames loaded lazily (and cached as resized images)."""

    def __init__(self, jsonl: str | Path, prompt_cfg: PromptConfig = PromptConfig(), split: str | None = None,
                 cache_images: bool = True, aux_names: Sequence[str] = (), recovery_row_weight: float = 1.0,
                 happening: bool = False):
        self.path = Path(jsonl)
        self.happening = bool(happening)  # LFM3 option: "what is happening" class targets (row field ``happening``)
        self.start_frames: list[dict | None] = []  # LFM3 option: per item the option-start frame record
        self.happening_y: list[int] = []
        self.lag_frames: list[dict] = []  # LFM3 option: per item the frame_lag_steps record
        self.aux_names = tuple(aux_names)
        self.recovery_row_weight = float(recovery_row_weight)  # choice-loss weight of rows whose best shown option is a recovery
        self.aux: list[tuple[np.ndarray, np.ndarray]] = []  # per item (targets, valid); empty if no aux_names
        self.proprio: list[dict | None] = []  # v4b raw robot readings per item (rendered with noise in get())
        self.cfg = prompt_cfg
        self.items: list[tuple[LabeledExample, str | None]] = []
        for line in self.path.read_text().splitlines():
            if line.strip():
                ex, cur = example_from_json(line)
                if split is None or ex.split == split:
                    self.items.append((ex, cur))
                    if prompt_cfg.proprio:
                        self.proprio.append(json.loads(line).get("proprio"))
                    if prompt_cfg.frame_lag_steps:
                        lf = (json.loads(line).get("lag_frames") or {}).get(str(int(prompt_cfg.frame_lag_steps)))
                        if not lf:
                            raise ValueError(f"{self.path}: row {ex.state_id} has no lag_frames"
                                             f"[{prompt_cfg.frame_lag_steps}] record (lfm3_enrich_labels.py --lags)")
                        self.lag_frames.append(lf)
                    if prompt_cfg.start_frame or self.happening:
                        raw = json.loads(line)
                        if prompt_cfg.start_frame:
                            if not raw.get("start_frame"):
                                raise ValueError(f"{self.path}: row {ex.state_id} has no start_frame record "
                                                 "(prompt.start_frame needs scripts/lfm3_enrich_labels.py rows)")
                            self.start_frames.append(raw["start_frame"])
                        if self.happening:
                            h = raw.get("happening")
                            self.happening_y.append(-1 if not h or h.get("class") is None else int(h["class"]))
                    if self.aux_names:
                        a = json.loads(line).get("aux") or {}
                        v = [a.get(k) for k in self.aux_names]
                        self.aux.append((np.array([0.0 if x is None else float(x) for x in v], np.float32),
                                         np.array([x is not None for x in v], bool)))
        self._cache: dict[str, list[np.ndarray]] = {}
        self.cache_images = cache_images

    def __len__(self) -> int:
        return len(self.items)

    def _resolve(self, path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else self.path.parent / p

    def images(self, ex: LabeledExample, start: dict | None = None, lag: dict | None = None) -> list[np.ndarray]:
        key = ex.frames_path if start is None else f"{ex.frames_path}|{start['path']}#{int(start['index'])}"
        if lag is not None:
            key += f"|lag:{lag['path']}#{int(lag['index'])}"
        if key in self._cache:
            return self._cache[key]
        own = load_frames(self._resolve(ex.frames_path))
        if lag is not None:  # LFM3 option: [stored instant at now - lag, now]
            own = [load_frames(self._resolve(lag["path"]))[int(lag["index"])], own[-1]]
        ims = frames_to_images(own, self.cfg)
        if start is not None:  # LFM3 option: the option-start frame first (oldest first), same camera(s) and size
            f0 = load_frames(self._resolve(start["path"]))[int(start["index"])]
            ims = frames_to_images([f0], replace(self.cfg, n_frames=1)) + ims
        if self.cache_images:
            self._cache[key] = ims
        return ims

    def get(self, i: int, rng: np.random.Generator | None = None) -> tuple[ArbiterPrompt, PromptTargets]:
        ex, cur = self.items[i]
        ptxt = None
        if self.cfg.proprio:
            from cove.data.proprio import proprio_text

            pr = self.proprio[i]
            if pr is not None:
                ptxt = proprio_text(pr["w"], pr["ee"], pr["lags"], rng=rng)
        self._last_ptxt = ptxt  # get_pair rebuilds the second view with the same proprio text
        start = self.start_frames[i] if self.cfg.start_frame else None
        lag = self.lag_frames[i] if self.cfg.frame_lag_steps else None
        prompt = build_prompt_from_parts(ex.goal, ex.subgoal, self.images(ex, start, lag), ex.options, cur, self.cfg, rng,
                                         proprio=ptxt)
        tgt = targets_for(prompt, ex.q_hat, ex.on_track, ex.goal_reached, ex.no_option, full_options=ex.options)
        if self.aux_names:
            tgt.aux, tgt.aux_valid = self.aux[i]
        if self.happening:
            tgt.happening = self.happening_y[i]
        if self.recovery_row_weight != 1.0 and len(tgt.q):
            if prompt.options[int(np.argmax(tgt.q))].kind == "recovery":
                tgt.row_weight = self.recovery_row_weight
        return prompt, tgt

    def get_pair(self, i: int, rng: np.random.Generator):
        """Order-consistency views: (prompt1, targets1, prompt2, targets2, pi). View 1 = ``get(i, rng)`` (random
        subset and order); view 2 = the SAME options, frames, proprio text and targets in another random order:
        view-2 position j shows view-1 option ``pi[j]``."""
        from .prompt import PromptTargets

        p1, t1 = self.get(i, rng)
        ex, cur = self.items[i]
        pi = [int(j) for j in rng.permutation(p1.K)]
        shown = [p1.options[j] for j in pi]
        cfg2 = replace(self.cfg, max_options=max(self.cfg.max_options, len(shown)))
        p2 = build_prompt_from_parts(ex.goal, ex.subgoal, p1.images, shown, cur, cfg2, None, proprio=self._last_ptxt)
        assert [o.id for o in p2.options] == [o.id for o in shown]
        p2.perm = [p1.perm[j] for j in pi]
        t2 = PromptTargets(q=np.asarray(t1.q)[pi], yesno=t1.yesno, yesno_valid=t1.yesno_valid, aux=t1.aux,
                           aux_valid=t1.aux_valid, row_weight=t1.row_weight, happening=t1.happening)
        return p1, t1, p2, t2, pi

    def pair_batches(self, batch_size: int, rng: np.random.Generator):
        """Shuffled batches of order-consistency pairs: (prompts1 + prompts2, targets1, targets2, pis)."""
        from .losses import collate_targets

        idx = rng.permutation(len(self))
        for s in range(0, len(idx), batch_size):
            ps = [self.get_pair(int(i), rng) for i in idx[s:s + batch_size]]
            K = max(len(p[1].q) for p in ps)
            yield ([p[0] for p in ps] + [p[2] for p in ps], collate_targets([p[1] for p in ps], K),
                   collate_targets([p[3] for p in ps], K), [p[4] for p in ps])

    def batches(self, batch_size: int, rng: np.random.Generator | None, shuffle: bool = True,
                augment: bool = True) -> Iterator[tuple[list[ArbiterPrompt], "object"]]:
        from .losses import collate_targets

        idx = np.arange(len(self))
        if shuffle and rng is not None:
            idx = rng.permutation(idx)
        for s in range(0, len(idx), batch_size):
            pts = [self.get(int(i), rng if augment else None) for i in idx[s:s + batch_size]]
            yield [p for p, _ in pts], collate_targets([t for _, t in pts])


# --------------------------------------------------------------------------
# Synthetic data (tests, smoke runs). Learnable: q_hat depends on image colour + option text.
# --------------------------------------------------------------------------
_COLOURS = {"red": (220, 30, 30), "green": (30, 200, 40), "blue": (30, 40, 220)}


def make_synthetic(out_dir: str | Path, n: int, seed: int = 0, K: int = 6, n_frames: int = 2,
                   hw: tuple[int, int] = (48, 64), split: str = "train") -> Path:
    """Write ``n`` synthetic LabeledExamples + frames. The target colour shown in the frames
    determines which 'grasp the <colour> block' option succeeds."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    lines = []
    names = list(_COLOURS)
    for i in range(n):
        target = names[int(rng.integers(len(names)))]
        H, W = hw
        base = rng.integers(0, 40, size=(n_frames, H, W, 3)).astype(np.uint8)
        L = base.copy()
        L[:, H // 4: 3 * H // 4, W // 4: 3 * W // 4] = _COLOURS[target]
        R = np.roll(L, 3, axis=2)
        fp = f"frames/s{split}{i:05d}.npz"
        save_frames(out / fp, L, R, np.arange(n_frames) * 6)
        opts, q = [], []
        for k in range(K - 2):
            col = names[k % 3]
            opts.append(Option(f"o{k:02d}", "grasp", "progress", {"obj": f"{col}_block"},
                               f"Grasp the {col} block from above", f"holding({col}_block)"))
            q.append(0.9 if col == target else 0.1)
        opts.append(Option(f"o{K-2:02d}", SAFE_SKILL, "recovery", {}, "Retreat and hold position", "true"))
        q.append(0.3)
        opts.append(Option(f"o{K-1:02d}", ESCALATE_SKILL, "escalate", {}, "Ask the planner for new options", "true"))
        q.append(0.05)
        goal_reached = float(rng.random() < 0.3)
        cur = opts[int(rng.integers(K - 2))].id if rng.random() < 0.7 else None
        on_track = (q[[o.id for o in opts].index(cur)] if cur else float("nan"))
        ex = LabeledExample(state_id=f"{split}{i}", goal="Put the target block in the bin",
                            subgoal=f"Pick up the {target} block", frames_path=fp, options=opts,
                            q_hat=np.asarray(q, np.float32), on_track=on_track, goal_reached=goal_reached,
                            no_option=0.05, library_version=1, split=split)
        lines.append(example_to_json(ex, cur))
    path = out / f"{split}.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return path
