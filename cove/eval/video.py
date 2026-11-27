"""Demo video + static trace viewer for closed-loop episodes (CPU-only, backend-agnostic, Pillow).

Renders the per-episode traces written by ``cove.eval.experiments.run_method``
(``<results>/traces/<exp>/<method>[__<cond>].jsonl``, one ``{"outcome", "trace"}`` per line) at the
Arbiter rate (one video frame per tick, ~8.3 Hz real time) or at the control rate (``--rate control``:
every 2 control steps, camera frames cross-faded between renders). Each method panel shows:

- the egocentric head frames the Arbiter saw (current instant L large; R and the previous instant
  small; the loop's frame corruption, if any, is re-applied with the loop's own seed);
- goal / current subgoal, planner version, refresh reason and staleness;
- the option set, top-K by q with bars (progress green / recovery orange / escalate purple), the
  running option highlighted and the chosen one arrowed;
- on_track / goal_reached / no_option gauges with the Switcher thresholds;
- the switching decision (continue / interrupt / escalate / done) with a border flash on switches;
- disturbance banners when injected, and a timeline strip (skill segments coloured by skill,
  disturbances, switches, planner refreshes, success, scoring-only progress).

Side-by-side mode (``--compare``) puts several methods of the SAME episode (seed + disturbance
schedule, checked) on one synchronized clock and ends on an outcome banner (success, time, time to
recover). Every output names backend and method; anything not verifiably from a real backend is
watermarked ("MOCK — not a result" for backend=mock).

Frames: the eval traces carry no images. ``EpisodeRecorder`` records them without touching the loop
(a ``SimBackend`` proxy that keeps every ``render`` + a ``make_arbiter`` wrapper that binds env index ->
episode). ``--resim`` re-runs the picked episodes with the recorder from the results dir's own config
(the video then shows the re-simulation, its outcome next to the logged one). Without frames, panels
show a "no frames recorded" placeholder (the trace overlay is still complete).

CLI::

    python -m cove.eval.video --trace T.jsonl [--episode ID] [--compare T2.jsonl ...] --out demo.mp4
    python -m cove.eval.video --episodes-from RESULTS --exp disturbance_recovery \
        --methods cove_arbiter,greedy_foresight --pick median --resim --out demo_dir/

``--pick best|worst|median|recovery|random`` chooses episodes by a fixed, stated rule (printed on the
title card and in ``<out>.selection.json``). Encoding: mp4 through ``ffmpeg`` on PATH or the
``imageio_ffmpeg`` binary; otherwise an animated GIF (or WebP with ``--format webp``) via Pillow.
"""
from __future__ import annotations

import argparse
import bisect
import dataclasses
import json
import math
import shutil
import subprocess
import sys
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cove.core.types import ARBITER_EVERY, CONTROL_DT, ESCALATE_SKILL, SAFE_SKILL

MOCK_WATERMARK = "MOCK — not a result"
UNKNOWN_WATERMARK = "backend unknown — not a result"
REAL_BACKENDS = ("isaac",)
PICK_RULES = ("best", "worst", "median", "recovery", "random")

# Switcher defaults (cove.arbiter.switching.SwitchConfig); overridden by the trace's loop config if known.
THRESH = {"ot": 0.25, "gr": 0.8, "no": 0.7}

BG = (18, 20, 24)
PANEL = (28, 31, 37)
FG = (228, 230, 235)
DIM = (140, 146, 158)
KIND_COL = {"progress": (70, 175, 95), "recovery": (232, 145, 45), "escalate": (160, 95, 200)}
ACT_COL = {"continue": (120, 126, 138), "interrupt": (235, 90, 60), "escalate": (170, 100, 220),
           "done": (70, 190, 110)}
DIST_COL = (235, 60, 60)
PLAN_COL = (80, 150, 235)
SKILL_PALETTE = [(78, 121, 167), (242, 142, 43), (225, 87, 89), (118, 183, 178), (89, 161, 79), (237, 201, 72),
                 (176, 122, 161), (255, 157, 167), (156, 117, 95), (186, 176, 172), (95, 200, 230), (200, 220, 90)]


# ==========================================================================
# Loading traces / results
# ==========================================================================
def load_trace_file(path: str | Path) -> list[dict[str, Any]]:
    """Rows ``{"outcome", "trace"}`` of one ``traces/<exp>/<stem>.jsonl``."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def results_dir_of(trace_path: str | Path) -> Path | None:
    p = Path(trace_path).resolve()
    return p.parents[2] if len(p.parents) >= 3 and p.parent.parent.name == "traces" else None


def load_result_json(results: str | Path, exp: str) -> dict[str, Any] | None:
    r = Path(results)
    for p in [r / f"{exp}.json", *sorted(r.glob(f"{exp}__*.json"))]:
        if p.exists():
            try:
                return json.loads(p.read_text())
            except json.JSONDecodeError:
                return None
    return None


def trace_stems(results: str | Path, exp: str) -> dict[str, Path]:
    d = Path(results) / "traces" / exp
    return {p.stem: p for p in sorted(d.glob("*.jsonl"))} if d.is_dir() else {}


def _row_for(rows: Sequence[dict], episode_id: str) -> dict:
    for r in rows:
        if r["outcome"]["episode_id"] == episode_id:
            return r
    raise KeyError(f"episode {episode_id} not in trace file")


# ==========================================================================
# Frame recording (no loop changes: SimBackend proxy + make_arbiter wrapper)
# ==========================================================================
class RecordingSim:
    """Forwards everything to ``sim``; keeps every rendered head frame keyed by (batch, env, step).

    A full ``reset`` (env_ids=None, as ``run_batch`` does) starts a new batch (``on_batch_end`` is
    called with the finished batch index first); ``step`` counts control steps since that reset
    (= the loop's ``t``)."""

    def __init__(self, sim: Any, keep_right: bool = True, on_batch_end: Any = None):
        self._sim = sim
        self._keep_right = keep_right
        self._on_batch_end = on_batch_end
        self.batch = -1
        self.t = 0
        self.store: dict[tuple[int, int], dict[int, tuple[np.ndarray, np.ndarray | None]]] = {}

    def __getattr__(self, k):
        if k.startswith("__") or k == "_sim":
            raise AttributeError(k)
        return getattr(self._sim, k)

    def reset(self, seeds, env_ids=None):
        if env_ids is None and self.batch >= 0 and self._on_batch_end is not None:
            self._on_batch_end(self.batch)
        self._sim.reset(seeds, env_ids)
        if env_ids is None:
            self.batch += 1
            self.t = 0

    def step(self, actions):
        self._sim.step(actions)
        self.t += 1

    def render(self, env_ids=None):
        f = self._sim.render(env_ids)
        ids = list(range(self._sim.num_envs)) if env_ids is None else [int(e) for e in env_ids]
        for k, e in enumerate(ids):
            r = np.array(f.head_right[k], copy=True) if self._keep_right else None
            self.store.setdefault((self.batch, e), {})[self.t] = (np.array(f.head_left[k], copy=True), r)
        return f


class EpisodeRecorder:
    """Opt-in frame recorder for ``cove.eval.loop.run_batch`` / ``run_episodes`` (no loop changes)::

        rec = EpisodeRecorder(data_cfg, loop_cfg, out_dir=results / "frames" / exp / stem, method=name)
        res = run_episodes(rec.wrap_sim(sim), lib, eps, rec.wrap_method(method), loop_cfg, data_cfg)
        rec.save(res)   # writes <episode_id>.npz (head_left/head_right/step) + <episode_id>.json

    With ``out_dir`` set, each batch's frames are written and freed when the next batch starts, so
    memory holds one batch at a time. ``episodes`` (ids) restricts recording to those episodes."""

    def __init__(self, data_cfg: Any = None, loop_cfg: Any = None, out_dir: str | Path | None = None,
                 method: str | None = None, extra: dict[str, Any] | None = None,
                 episodes: Iterable[str] | None = None):
        self.data_cfg, self.loop_cfg = data_cfg, loop_cfg
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.method, self.extra = method, dict(extra or {})
        self.only = set(episodes) if episodes is not None else None
        self.sim: RecordingSim | None = None
        self.bind: dict[tuple[int, int], str] = {}
        self.text: dict[str, dict[str, Any]] = {}
        self.written: dict[str, Path] = {}

    def wrap_sim(self, sim: Any) -> RecordingSim:
        self.sim = RecordingSim(sim, on_batch_end=self._flush if self.out_dir is not None else None)
        return self.sim

    def wrap_method(self, method: Any) -> Any:
        orig = method.make_arbiter

        def make(e, ep):
            if self.sim is not None:
                self.bind[(self.sim.batch, e)] = ep.episode_id
                self.text[ep.episode_id] = self._goal_text(e, ep)
            return orig(e, ep)

        return dataclasses.replace(method, make_arbiter=make)

    def _goal_text(self, e: int, ep: Any) -> dict[str, Any]:
        """Goal / subgoal texts exactly as run_batch builds them (sim is reset at this point)."""
        if self.data_cfg is None or self.sim is None:
            return {}
        try:
            from cove.data.backends import descriptions
            from cove.data.tasks import task_context

            ctx = task_context(self.data_cfg, ep.task, self.sim.scene_info().scene)
            ft = ctx.task.format(descriptions(self.sim, e))
            return {"goal": ft.goal, "subgoals": [s.text for s in ft.subgoals]}
        except Exception as ex:  # pragma: no cover - text is cosmetic
            return {"goal_error": repr(ex)}

    def episode_frames(self, episode_id: str) -> dict[int, tuple[np.ndarray, np.ndarray | None]]:
        for key, eid in self.bind.items():
            if eid == episode_id and self.sim is not None:
                return self.sim.store.get(key, {})
        return {}

    def _meta(self, eid: str) -> dict[str, Any]:
        lc = self.loop_cfg
        return {"episode_id": eid, "backend": getattr(self.sim, "name", None), "method": self.method,
                "corruption": list(lc.corruption) if lc is not None and lc.corruption else None,
                "frame_every": getattr(lc, "frame_every", ARBITER_EVERY),
                "arbiter_every": getattr(lc, "arbiter_every", ARBITER_EVERY),
                "n_frames": getattr(lc, "n_frames", 2), "thresholds": _thresholds(lc),
                **self.text.get(eid, {}), **self.extra}

    def _write(self, out: Path, eid: str, fr: dict) -> Path:
        out.mkdir(parents=True, exist_ok=True)
        steps = sorted(fr)
        arrays = {"head_left": np.stack([fr[s][0] for s in steps]), "step": np.asarray(steps, np.int64)}
        if all(fr[s][1] is not None for s in steps):
            arrays["head_right"] = np.stack([fr[s][1] for s in steps])
        np.savez_compressed(out / f"{eid}.npz", **arrays)
        (out / f"{eid}.json").write_text(json.dumps(self._meta(eid), indent=1, default=str))
        self.written[eid] = out / f"{eid}.npz"
        return out / f"{eid}.npz"

    def _flush(self, batch: int, out: Path | None = None) -> None:
        if self.sim is None:
            return
        out = out or self.out_dir
        for key in [k for k in self.sim.store if k[0] == batch]:
            fr = self.sim.store.pop(key)
            eid = self.bind.get(key)
            if eid is None or not fr or (self.only is not None and eid not in self.only):
                continue
            self._write(out, eid, fr)

    def save(self, results: Sequence[Any] = (), out_dir: str | Path | None = None) -> list[Path]:
        """Write every not-yet-written episode, then add each episode's outcome to its .json."""
        out = Path(out_dir) if out_dir is not None else self.out_dir
        if out is None:
            raise ValueError("EpisodeRecorder.save needs out_dir")
        if self.sim is not None:
            for b in sorted({k[0] for k in self.sim.store}):
                self._flush(b, out)
        for r in results:
            o = getattr(r, "outcome", r)
            p = self.written.get(o["episode_id"])
            if p is not None:
                mp = p.with_suffix(".json")
                meta = json.loads(mp.read_text())
                meta["outcome"] = o
                mp.write_text(json.dumps(meta, indent=1, default=str))
        return [self.written[k] for k in sorted(self.written)]


def run_recorded(env: Any, name: str, episodes: Sequence[Any], loop_cfg: Any, exp: str, stem: str | None = None,
                 spec: dict | None = None, extra: dict[str, Any] | None = None) -> tuple[list[Any], Path]:
    """``experiments.run_method`` + frame recording: same trace layout
    (``<env.out>/traces/<exp>/<stem>.jsonl``) plus ``<env.out>/frames/<exp>/<stem>/<episode>.npz``."""
    from cove.core.io import to_jsonable

    from .loop import run_episodes
    from .methods import build_method

    stem = stem or name
    spec = dict(spec or env.cfg["methods"][name])
    m = build_method(name, spec, env.bc, loop_cfg)
    rec = EpisodeRecorder(env.data_cfg, loop_cfg, Path(env.out) / "frames" / exp / stem, name, extra)
    res = run_episodes(rec.wrap_sim(env.sim), env.library, episodes, rec.wrap_method(m), loop_cfg, env.data_cfg)
    rec.save(res)
    tdir = Path(env.out) / "traces" / exp
    tdir.mkdir(parents=True, exist_ok=True)
    tp = tdir / f"{stem}.jsonl"
    with open(tp, "w") as f:
        for r in res:
            f.write(json.dumps(to_jsonable({"outcome": r.outcome, "trace": r.trace})) + "\n")
    return res, tp


def _thresholds(lc: Any) -> dict[str, float]:
    sw = getattr(lc, "switch", None)
    if sw is None:
        return dict(THRESH)
    return {"ot": float(sw.on_track_threshold), "gr": float(sw.goal_threshold), "no": float(sw.no_option_threshold)}


@dataclass
class EpisodeFrames:
    steps: np.ndarray
    left: np.ndarray
    right: np.ndarray | None
    meta: dict[str, Any] = field(default_factory=dict)

    def index_at(self, t: float) -> int:
        return max(0, int(np.searchsorted(self.steps, t, side="right")) - 1)


def load_episode_frames(npz: str | Path) -> EpisodeFrames | None:
    p = Path(npz)
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    mp = p.with_suffix(".json")
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    return EpisodeFrames(d["step"], d["head_left"], d.get("head_right"), meta)


def find_frames(episode_id: str, trace_path: str | Path | None, frames_dir: str | Path | None) -> Path | None:
    cands: list[Path] = []
    stem = Path(trace_path).stem if trace_path else None
    if frames_dir:
        fd = Path(frames_dir)
        cands += [fd / f"{episode_id}.npz"] + ([fd / stem / f"{episode_id}.npz"] if stem else [])
    rd = results_dir_of(trace_path) if trace_path else None
    if rd is not None and stem:
        exp = Path(trace_path).resolve().parent.name
        cands.append(rd / "frames" / exp / stem / f"{episode_id}.npz")
    return next((c for c in cands if c.exists()), None)


# ==========================================================================
# Episode view (trace -> per-time state)
# ==========================================================================
@dataclass
class EpisodeView:
    outcome: dict[str, Any]
    trace: dict[str, Any]
    frames: EpisodeFrames | None = None
    backend: str | None = None
    label: str = ""
    goal: str | None = None
    note: str = ""

    def __post_init__(self):
        tr = self.trace
        self.ticks = sorted(tr.get("ticks", []), key=lambda k: k["t"])
        self.tick_t = [k["t"] for k in self.ticks]
        self.osets = {o["version"]: o for o in tr.get("option_sets", [])}
        self.oset_steps = sorted((o["step"], o["version"]) for o in tr.get("option_sets", []))
        self.disturb = list(self.outcome.get("disturbances") or tr.get("disturbances") or [])
        self.end = int(self.outcome.get("steps") or (self.tick_t[-1] if self.tick_t else 0))
        self.success_step = self.outcome.get("success_step")
        meta = self.frames.meta if self.frames is not None else {}
        self.thresh = dict(meta.get("thresholds") or THRESH)
        self.arbiter_every = int(meta.get("arbiter_every") or (np.median(np.diff(self.tick_t))
                                                              if len(self.tick_t) > 1 else ARBITER_EVERY))
        self.corruption = meta.get("corruption")
        if self.goal is None:
            self.goal = meta.get("goal")
        if self.backend is None:
            self.backend = meta.get("backend")
        self.method = self.outcome.get("method") or tr.get("method") or "?"
        self.label = self.label or self.method
        self.segments = self._segments()

    # ---- lookups
    def tick_at(self, t: float) -> dict[str, Any] | None:
        i = bisect.bisect_right(self.tick_t, t) - 1
        return self.ticks[i] if i >= 0 else None

    def options(self, ver: int | None) -> list[list[Any]]:
        o = self.osets.get(ver) if ver is not None else None
        return o["options"] if o else []

    def option(self, ver: int | None, oid: str | None) -> list[Any] | None:
        if oid is None:
            return None
        return next((o for o in self.options(ver) if o[0] == oid), None)

    def oset_at(self, t: float) -> dict[str, Any] | None:
        i = bisect.bisect_right([s for s, _ in self.oset_steps], t) - 1
        return self.osets[self.oset_steps[i][1]] if i >= 0 else None

    def _segments(self) -> list[tuple[int, int, str, str]]:
        """(start, end, skill, label) of the option the Switcher holds as current, tick to tick."""
        segs: list[list[Any]] = []
        for i, k in enumerate(self.ticks):
            nxt = self.ticks[i + 1]["t"] if i + 1 < len(self.ticks) else self.end
            cur = self.ticks[i + 1]["cur"] if i + 1 < len(self.ticks) else (k["o"] if k["a"] != "done" else k["cur"])
            ver = self.ticks[i + 1]["ver"] if i + 1 < len(self.ticks) else k["ver"]
            if k["a"] == "escalate":
                skill, lab = SAFE_SKILL, SAFE_SKILL
            else:
                op = self.option(ver, cur)
                skill = op[1] if op else ("idle" if cur is None else "?")
                lab = option_label(op) if op else skill
            if segs and segs[-1][2] == skill and segs[-1][3] == lab and segs[-1][1] == k["t"]:
                segs[-1][1] = nxt
            else:
                segs.append([k["t"], nxt, skill, lab])
        return [tuple(s) for s in segs if s[1] > s[0]]

    def events(self) -> list[tuple[int, str, str]]:
        """(step, kind, text) of switches / escalations / done / disturbances / success, time-ordered."""
        ev = []
        for k in self.ticks:
            if k["a"] in ("interrupt", "escalate", "done"):
                op = self.option(k["ver"], k.get("o"))
                txt = k["a"] + (f" -> {option_label(op)}" if op and k["a"] == "interrupt" else "")
                ev.append((k["t"], k["a"], txt))
        for d in self.disturb:
            ev.append((int(d["step"]), "disturbance", f"{d['kind']} {d.get('target') or ''}".strip()))
        if self.success_step is not None:
            ev.append((int(self.success_step), "success", "task success"))
        return sorted(ev, key=lambda e: (e[0], e[1]))

    # ---- frames
    def camera(self, t: float, interp: bool = False) -> tuple[Image.Image | None, list[Image.Image]]:
        """(current left, [current right, previous left, previous right]) as the Arbiter saw them."""
        f = self.frames
        if f is None or len(f.steps) == 0:
            return None, []
        i = f.index_at(min(t, self.end))
        left = self._img(f.left, i)
        if interp and i + 1 < len(f.steps) and f.steps[i + 1] > f.steps[i] and t < self.end:
            a = float(np.clip((t - f.steps[i]) / (f.steps[i + 1] - f.steps[i]), 0, 1))
            if a > 0:
                left = Image.blend(left, self._img(f.left, i + 1), a)
        small = []
        if f.right is not None:
            small.append(self._img(f.right, i))
        if i > 0:
            small.append(self._img(f.left, i - 1))
            if f.right is not None:
                small.append(self._img(f.right, i - 1))
        return left, small

    def _img(self, arr: np.ndarray, i: int) -> Image.Image:
        x = arr[i]
        if self.corruption:
            x = _corrupt(x, self.corruption, int(self.outcome.get("seed", 0)), int(self.frames.steps[i]))
        return Image.fromarray(np.ascontiguousarray(x[..., :3]).astype(np.uint8))

    def outcome_text(self) -> str:
        o = self.outcome
        if o.get("success"):
            s = f"SUCCESS in {o['time_to_completion_s']:.2f} s"
        else:
            s = f"FAILED (final progress {float(o.get('final_level') or 0):.2f}, {self.end * CONTROL_DT:.1f} s)"
        return s

    def recovery_text(self) -> list[str]:
        out = []
        for d in self.disturb:
            ttr = d.get("time_to_recover_s")
            out.append(f"{d['kind']} @{d['step'] * CONTROL_DT:.1f}s: " +
                       (f"recovered in {ttr:.2f} s" if d.get("recovered") and ttr is not None else "not recovered"))
        return out


def _corrupt(x: np.ndarray, corruption: Sequence[Any], seed: int, t: int) -> np.ndarray:
    try:
        from cove.envs.corruptions import corrupt_array

        return corrupt_array(x[None], str(corruption[0]), int(corruption[1]), seed=seed * 7919 + t)[0]
    except Exception:  # pragma: no cover - fall back to the raw frame
        return x


def option_label(op: Sequence[Any] | None) -> str:
    if not op:
        return "-"
    params = op[3] if len(op) > 3 else {}
    vals = [str(v) for k, v in sorted((params or {}).items()) if isinstance(v, (str, int, float))]
    return f"{op[1]}({', '.join(vals)})" if vals else str(op[1])


def skill_color(skill: str) -> tuple[int, int, int]:
    if skill == SAFE_SKILL:
        return (150, 150, 150)
    if skill == ESCALATE_SKILL:
        return KIND_COL["escalate"]
    if skill in ("idle", "?"):
        return (60, 63, 70)
    return SKILL_PALETTE[zlib.crc32(skill.encode()) % len(SKILL_PALETTE)]


# ==========================================================================
# Episode picking (stated rules)
# ==========================================================================
def _quality(o: dict) -> tuple:
    if o.get("success"):
        return (1, -float(o.get("time_to_completion_s") or 1e9))
    return (0, float(o.get("final_level") or 0.0))


def pick_episode(ref: Sequence[dict], rule: str, others: dict[str, Sequence[dict]] | None = None,
                 ref_name: str = "reference", seed: int = 0) -> tuple[str, str]:
    """(episode_id, rule statement) picked from the REFERENCE method's outcomes by a fixed rule."""
    if not ref:
        raise ValueError("no episodes to pick from")
    n = len(ref)
    by_seed = sorted(ref, key=lambda o: (o["seed"], o["episode_id"]))
    q = "quality = success first, then faster completion (successes) / higher final progress (failures)"
    if rule == "best":
        o = sorted(by_seed, key=_quality, reverse=True)[0]
        return o["episode_id"], f"best {ref_name} episode of {n} ({q}; ties -> lowest seed)"
    if rule == "worst":
        o = sorted(by_seed, key=_quality)[0]
        return o["episode_id"], f"worst {ref_name} episode of {n} ({q}; ties -> lowest seed)"
    if rule == "median":
        srt = sorted(by_seed, key=_quality)
        o = srt[(n - 1) // 2]
        return o["episode_id"], f"median {ref_name} episode of {n} (lower median by {q}; ties -> lowest seed)"
    if rule == "random":
        o = by_seed[int(np.random.default_rng(seed).integers(n))]
        return o["episode_id"], f"uniformly random {ref_name} episode of {n} (numpy default_rng({seed}))"
    if rule == "recovery":
        dist = [o for o in by_seed if o.get("disturbances")]
        if not dist:
            raise ValueError("--pick recovery: no disturbed episodes")

        def ttr(o):
            t = [d["time_to_recover_s"] for d in o["disturbances"] if d.get("recovered")]
            return float(np.mean(t)) if t else None

        def rec(o):
            return bool(o["disturbances"]) and all(d.get("recovered") for d in o["disturbances"])

        if others:
            cname, cmp_ = next(iter(others.items()))
            cm = {o["episode_id"]: o for o in cmp_}
            pairs = [(o, cm[o["episode_id"]]) for o in dist if o["episode_id"] in cm]
            win = [p for p in pairs if rec(p[0]) and not rec(p[1])]
            loss = [p for p in pairs if rec(p[1]) and not rec(p[0])]
            both = [p for p in pairs if rec(p[0]) and rec(p[1])]
            counts = (f"{ref_name} recovered & {cname} not: {len(win)}/{len(pairs)}; reverse: {len(loss)}/{len(pairs)}; "
                      f"both: {len(both)}/{len(pairs)}")
            if win:
                o = sorted(win, key=lambda p: (-(ttr(p[0]) is not None), ttr(p[0]) or 0.0))[0][0]
                return o["episode_id"], (f"disturbed episode where {ref_name} recovered and {cname} did not "
                                         f"(fastest {ref_name} recovery; ties -> lowest seed). {counts}")
            if both:
                o = sorted(both, key=lambda p: -((ttr(p[1]) or 0) - (ttr(p[0]) or 0)))[0][0]
                return o["episode_id"], (f"no episode where only {ref_name} recovered; picked the one where both "
                                         f"recovered with the largest time-to-recover gap in {ref_name}'s favour. "
                                         f"{counts}")
            o = sorted(pairs or [(d, None) for d in dist], key=lambda p: _quality(p[0]))[(len(pairs or dist) - 1) // 2][0]
            return o["episode_id"], f"no episode where {ref_name} recovered; median disturbed episode. {counts}"
        recd = [o for o in dist if rec(o)]
        pool = sorted(recd, key=lambda o: ttr(o) or 0.0) if recd else sorted(dist, key=_quality)
        o = pool[(len(pool) - 1) // 2]
        return o["episode_id"], (f"median time-to-recover among {len(recd)}/{len(dist)} disturbed {ref_name} episodes "
                                 "that recovered" if recd else
                                 f"no {ref_name} episode recovered: median disturbed episode by {q}")
    raise ValueError(f"unknown pick rule {rule!r} (choose from {PICK_RULES})")


# ==========================================================================
# Drawing
# ==========================================================================
_FONT_PATHS = {False: ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf",
                       "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"],
               True: ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf",
                      "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]}


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    for p in _FONT_PATHS[bold] + _FONT_PATHS[False]:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - Pillow < 10.1
        return ImageFont.load_default()


def _fit(d: ImageDraw.ImageDraw, text: str, f, width: float) -> str:
    if d.textlength(text, font=f) <= width:
        return text
    while text and d.textlength(text + "…", font=f) > width:
        text = text[:-1]
    return text + "…"


def _wrap(d: ImageDraw.ImageDraw, text: str, f, width: float, max_lines: int) -> list[str]:
    words, lines, cur = (text or "").split(), [], ""
    for w in words:
        nxt = (cur + " " + w).strip()
        if d.textlength(nxt, font=f) <= width or not cur:
            cur = nxt
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + [_fit(d, " ".join(lines[max_lines - 1:]), f, width)]
    return [_fit(d, ln, f, width) for ln in lines]


def watermark_text(backend: str | None) -> str | None:
    if backend == "mock":
        return MOCK_WATERMARK
    if backend not in REAL_BACKENDS:
        return UNKNOWN_WATERMARK
    return None


def apply_watermark(img: Image.Image, text: str | None) -> Image.Image:
    """Large semi-transparent diagonal text (tiled) + a solid corner tag."""
    if not text:
        return img
    W, H = img.size
    size = int(np.clip(min(W, H) // 9, 18, 64))
    f = font(size, True)
    probe = ImageDraw.Draw(img)
    tw = int(probe.textlength(text, font=f)) + 20
    tile = Image.new("RGBA", (tw, size + 20), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text((10, 5), text, font=f, fill=(255, 60, 60, 70))
    tile = tile.rotate(18, expand=True)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    step_y = max(tile.size[1], H // 2)
    for y in range(-tile.size[1] // 3, H, step_y):
        for x in range(-tile.size[0] // 4 + (y // step_y % 2) * tile.size[0] // 2, W, tile.size[0] + 40):
            _paste_clipped(layer, tile, x, y)
    out = Image.alpha_composite(img.convert("RGBA"), layer)
    d = ImageDraw.Draw(out)
    fs = font(int(np.clip(size // 3, 11, 18)), True)
    tag = f" {text} "
    w = d.textlength(tag, font=fs)
    d.rectangle([W - w - 6, H - fs.size - 10, W - 2, H - 2], fill=(200, 30, 30, 255))
    d.text((W - w - 3, H - fs.size - 7), tag, font=fs, fill=(255, 255, 255, 255))
    return out.convert("RGB")


def _paste_clipped(layer: Image.Image, tile: Image.Image, x: int, y: int) -> None:
    cx, cy = max(0, -x), max(0, -y)
    if cx >= tile.size[0] or cy >= tile.size[1]:
        return
    layer.alpha_composite(tile.crop((cx, cy, tile.size[0], tile.size[1])), (max(0, x), max(0, y)))


def _placeholder(size: tuple[int, int], text: str = "no frames recorded") -> Image.Image:
    im = Image.new("RGB", size, (40, 42, 48))
    d = ImageDraw.Draw(im)
    for x in range(-size[1], size[0], 16):
        d.line([(x, size[1]), (x + size[1], 0)], fill=(48, 50, 57), width=6)
    f = font(max(10, size[1] // 12))
    w = d.textlength(text, font=f)
    d.text(((size[0] - w) / 2, size[1] / 2 - f.size / 2), text, font=f, fill=DIM)
    return im


def _bar(d, x, y, w, h, v, col, thresh=None, bad_below=None):
    d.rectangle([x, y, x + w, y + h], fill=(48, 52, 60))
    v = float(np.clip(v, 0, 1))
    if v > 0:
        d.rectangle([x, y, x + max(1, int(w * v)), y + h], fill=col)
    if thresh is not None:
        tx = x + int(w * thresh)
        d.line([(tx, y - 2), (tx, y + h + 2)], fill=FG, width=1)


PW, PH = 660, 520  # one method panel
TL_H = 86  # timeline strip height


def draw_timeline(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], v: EpisodeView, t: float | None,
                  t_max: int, labels: bool = True) -> None:
    x0, y0, x1, y1 = box
    w = x1 - x0
    sx = lambda s: x0 + w * min(max(s, 0), t_max) / max(1, t_max)  # noqa: E731
    h = y1 - y0
    r1 = (y0, y0 + int(h * 0.36))  # skill segments
    r2 = (r1[1] + 2, r1[1] + 2 + int(h * 0.26))  # events
    r3 = (r2[1] + 2, y1)  # progress (scoring only) + on_track
    d.rectangle([x0, y0, x1, y1], fill=(22, 24, 29))
    fs = font(10)
    for s0, s1, skill, lab in v.segments:
        a, b = sx(s0), sx(s1)
        d.rectangle([a, r1[0], max(a + 1, b - 1), r1[1]], fill=skill_color(skill))
        if labels and b - a > 40:
            d.text((a + 3, r1[0] + 1), _fit(d, lab, fs, b - a - 5), font=fs, fill=(15, 15, 15))
    for s, ver in v.oset_steps:
        a = sx(s)
        d.line([(a, r2[1] - 5), (a, r2[1])], fill=PLAN_COL, width=2)
    for k in v.ticks:
        if k["a"] in ("interrupt", "escalate", "done"):
            a = sx(k["t"])
            d.line([(a, r2[0]), (a, r2[1] - 6)], fill=ACT_COL[k["a"]], width=2 if k["a"] != "interrupt" else 1)
    for dd in v.disturb:
        a = sx(dd["step"])
        d.polygon([(a - 6, r2[0]), (a + 6, r2[0]), (a, r2[1])], fill=DIST_COL)
        if dd.get("recover_step") is not None:
            b = sx(dd["recover_step"])
            d.line([(a, r2[1] - 2), (b, r2[1] - 2)], fill=DIST_COL, width=2)
        if labels:
            d.text((a + 7, r2[0]), dd["kind"], font=fs, fill=DIST_COL)
    if v.success_step is not None:
        a = sx(v.success_step)
        d.rectangle([a - 1, r1[0], a + 1, y1], fill=ACT_COL["done"])
        if labels:
            d.text((a + 4, r3[0]), "success", font=fs, fill=ACT_COL["done"])
    # progress (scoring only) and on_track traces
    for key, col in (("lvl", (230, 230, 230)), ("ot", (90, 200, 120))):
        pts = [(sx(k["t"]), r3[1] - (r3[1] - r3[0]) * float(np.clip(k.get(key, 0) or 0, 0, 1))) for k in v.ticks]
        if len(pts) > 1:
            d.line(pts, fill=col, width=1)
    if v.end < t_max:
        d.rectangle([sx(v.end), y0, x1, y1], fill=(14, 15, 18))
    if t is not None:
        a = sx(t)
        d.line([(a, y0 - 3), (a, y1 + 3)], fill=(255, 255, 255), width=2)
    if labels:
        d.text((x1 - 190, r3[0]), "progress (scoring only)  on_track", font=fs, fill=DIM)


def draw_panel(v: EpisodeView, t: float, t_max: int, flash: float = 0.0, interp: bool = False,
               topk: int = 7, final: bool = False) -> Image.Image:
    img = Image.new("RGB", (PW, PH), PANEL)
    d = ImageDraw.Draw(img)
    tc = min(t, v.end)
    tick = v.tick_at(tc)
    # ---- header
    priv = " [privileged]" if v.outcome.get("privileged") else ""
    d.rectangle([0, 0, PW, 26], fill=(38, 42, 50))
    d.text((8, 4), _fit(d, f"{v.label}{priv}", font(15, True), 360), font=font(15, True), fill=FG)
    d.text((PW - 230, 6), f"backend={v.backend or '?'}   t={tc * CONTROL_DT:5.2f} s", font=font(12), fill=DIM)
    # ---- camera(s)
    cam_w, cam_h = 330, 248
    left, small = v.camera(tc, interp)
    d.text((8, 30), "Arbiter input: head L (now)" + (f"  [corruption {v.corruption[0]} s{v.corruption[1]}]"
                                                      if v.corruption else ""), font=font(10), fill=DIM)
    main = left.resize((cam_w, cam_h), Image.BILINEAR) if left is not None else _placeholder((cam_w, cam_h))
    img.paste(main, (8, 44))
    sw_, sh_ = 106, 80
    names = ["R now", "L prev", "R prev"]
    for i in range(3):
        x = 8 + i * (sw_ + 6)
        im = small[i].resize((sw_, sh_), Image.BILINEAR) if i < len(small) else _placeholder((sw_, sh_), "-")
        img.paste(im, (x, 44 + cam_h + 16))
        d.text((x, 44 + cam_h + 3), names[i] if i < len(small) or left is None else "", font=font(10), fill=DIM)
    # disturbance banner (1 s after injection)
    for dd in v.disturb:
        if 0 <= tc - dd["step"] <= 50:
            msg = f"DISTURBANCE  {dd['kind']} {dd.get('target') or ''}  (mag {float(dd.get('magnitude', 0)):.2f})"
            d.rectangle([8, 44, 8 + cam_w, 66], fill=DIST_COL)
            d.text((14, 47), _fit(d, msg, font(13, True), cam_w - 10), font=font(13, True), fill=(255, 255, 255))
    if final or t > v.end:
        ok = bool(v.outcome.get("success"))
        col = ACT_COL["done"] if ok else DIST_COL
        d.rectangle([8, 44 + cam_h - 50, 8 + cam_w, 44 + cam_h], fill=col)
        d.text((16, 44 + cam_h - 46), v.outcome_text(), font=font(15, True), fill=(255, 255, 255))
        rt = v.recovery_text()
        if rt:
            d.text((16, 44 + cam_h - 22), _fit(d, "; ".join(rt), font(11), cam_w - 12), font=font(11), fill=(255, 255, 255))
    # ---- right column
    x = 348
    cw = PW - x - 8
    y = 30
    f10, f11, f12b = font(10), font(11), font(12, True)
    oset = v.oset_at(tc)
    d.text((x, y), "GOAL", font=f10, fill=DIM)
    for ln in _wrap(d, v.goal or (f"task: {v.outcome.get('task', '?')}"), f11, cw - 34, 2):
        d.text((x + 34, y), ln, font=f11, fill=FG)
        y += 14
    y += 2
    d.text((x, y), "SUB", font=f10, fill=DIM)
    for ln in _wrap(d, (oset or {}).get("subgoal") or "(initial safe set, no plan yet)", f11, cw - 34, 2):
        d.text((x + 34, y), ln, font=f11, fill=FG)
        y += 14
    # planner
    ver = tick["ver"] if tick else 0
    if oset is not None:
        age = (tc - oset["step"]) * CONTROL_DT
        reason = (oset.get("planner") or {}).get("reason") or "?"
        fresh = tc - oset["step"] < v.arbiter_every
        col = PLAN_COL if fresh else (DIM if age < 2.0 else (232, 145, 45))
        d.text((x, y + 2), f"PLANNER v{oset['version']}  age {age:4.1f} s  ({reason})" + ("  NEW" if fresh else ""),
               font=f11, fill=col)
    else:
        d.text((x, y + 2), "PLANNER  no OptionSet yet", font=f11, fill=DIM)
    y += 20
    # options top-K by q
    opts = v.options(ver)
    q = list(tick.get("q") or []) if tick else []
    cur = tick.get("cur") if tick else None
    chosen = tick.get("o") if tick and tick["a"] == "interrupt" else None
    rows = list(zip(opts, q)) if len(q) == len(opts) else [(o, None) for o in opts]
    rows.sort(key=lambda r: -(r[1] if r[1] is not None else -1))
    d.text((x, y), f"OPTIONS  top {min(topk, len(rows))} of {len(rows)} by q", font=f10, fill=DIM)
    y += 14
    shown = rows[:topk]
    if cur is not None and all(o[0] != cur for o, _ in shown):
        extra = next((r for r in rows if r[0][0] == cur), None)
        if extra is not None:
            shown = shown[:-1] + [extra]
    bw = 92
    for o, qv in shown:
        run = o[0] == cur
        if run:
            d.rectangle([x - 2, y - 1, x + cw, y + 15], outline=(255, 255, 255), width=1, fill=(50, 55, 66))
        mark = "▶" if run else ("→" if o[0] == chosen else " ")
        d.text((x, y), mark, font=f11, fill=ACT_COL["interrupt"] if o[0] == chosen else FG)
        kc = KIND_COL.get(o[2], DIM)
        d.rectangle([x + 13, y + 3, x + 18, y + 11], fill=kc)
        d.text((x + 22, y), _fit(d, option_label(o), f11, cw - bw - 60), font=f11, fill=FG if run else (200, 203, 210))
        if qv is not None:
            _bar(d, x + cw - bw - 32, y + 3, bw, 9, qv, kc)
            d.text((x + cw - 28, y), f"{qv:.2f}", font=f10, fill=DIM)
        y += 17
    if not rows:
        d.text((x, y), "(option set not recorded)", font=f11, fill=DIM)
        y += 17
    y = max(y, 226) + 4
    # gauges
    d.text((x, y), "ARBITER HEADS", font=f10, fill=DIM)
    y += 14
    for key, name in (("ot", "on_track"), ("gr", "goal_reached"), ("no", "no_option")):
        val = float(tick.get(key, 0) if tick else 0)
        th = v.thresh.get(key)
        alarm = (val < th) if key == "ot" else (val >= th)
        col = (235, 90, 60) if alarm and key != "gr" else ((70, 190, 110) if key == "gr" and alarm else (110, 150, 210))
        d.text((x, y), name, font=f11, fill=FG)
        _bar(d, x + 88, y + 3, cw - 130, 9, val, col, th)
        d.text((x + cw - 34, y), f"{val:.2f}", font=f10, fill=DIM)
        y += 16
    # decision
    y += 4
    a = tick["a"] if tick else "-"
    col = ACT_COL.get(a, DIM)
    d.rectangle([x - 2, y, x + cw, y + 40], fill=tuple(int(c * (0.35 + 0.65 * flash)) + int(40 * (1 - flash))
                                                        for c in col) if a != "continue" else (45, 48, 56))
    txt = a.upper()
    if a == "interrupt" and chosen:
        txt += " → " + option_label(v.option(ver, chosen))
    d.text((x + 4, y + 3), _fit(d, txt, f12b, cw - 8), font=f12b, fill=(255, 255, 255))
    sub = (tick.get("why") or "") if tick else ""
    if tick:
        sub = f"{sub}  ({tick.get('ms', 0):.0f} ms)".strip()
    d.text((x + 4, y + 22), _fit(d, sub, f10, cw - 8), font=f10, fill=(220, 220, 220))
    # ---- timeline
    draw_timeline(d, (8, PH - TL_H - 4, PW - 8, PH - 6), v, tc, t_max)
    if flash > 0 and a in ("interrupt", "escalate", "done"):
        wdt = max(2, int(6 * flash))
        d.rectangle([0, 0, PW - 1, PH - 1], outline=col, width=wdt)
    return img


def compose(views: Sequence[EpisodeView], t: float, t_max: int, interp: bool = False, final: bool = False,
            flash_ticks: int = 2) -> Image.Image:
    panels = []
    for v in views:
        fl = 0.0
        tc = min(t, v.end)
        k = v.tick_at(tc)
        if k is not None and k["a"] in ("interrupt", "escalate", "done") and t <= v.end:
            age = (tc - k["t"]) / max(1, v.arbiter_every)
            fl = max(0.0, 1.0 - age / flash_ticks)
        panels.append(draw_panel(v, t, t_max, fl, interp, final=final))
    img = Image.new("RGB", (PW * len(panels) + 6 * (len(panels) - 1), PH), BG)
    for i, p in enumerate(panels):
        img.paste(p, (i * (PW + 6), 0))
    return apply_watermark(img, _combined_watermark(views))


def _combined_watermark(views: Sequence[EpisodeView]) -> str | None:
    marks = [watermark_text(v.backend) for v in views]
    if MOCK_WATERMARK in marks:
        return MOCK_WATERMARK
    return next((m for m in marks if m), None)


def text_card(size: tuple[int, int], title: str, lines: Sequence[str], watermark: str | None,
              color: tuple[int, int, int] = FG) -> Image.Image:
    W, H = size
    img = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(img)
    y = 30
    for ln in _wrap(d, title, font(26, True), W - 60, 2):
        d.text((30, y), ln, font=font(26, True), fill=color)
        y += 34
    y += 10
    f = font(15)
    for line in lines:
        for ln in _wrap(d, line, f, W - 60, 4) or [""]:
            if y > H - 30:
                break
            d.text((30, y), ln, font=f, fill=FG)
            y += 21
        y += 4
    return apply_watermark(img, watermark)


def same_episode(views: Sequence[EpisodeView]) -> tuple[bool, str]:
    def key(v):
        sp = v.trace.get("spec") or {}
        return (v.outcome.get("seed"), v.outcome.get("task"), json.dumps(sp.get("disturbances"), sort_keys=True))
    ks = [key(v) for v in views]
    if all(k == ks[0] for k in ks):
        return True, "identical seed, task and disturbance schedule across panels"
    return False, "WARNING: panels are NOT the same seed / disturbance schedule"


def title_lines(views: Sequence[EpisodeView], selection: str, exp: str | None) -> list[str]:
    v0 = views[0]
    sp = v0.trace.get("spec") or {}
    dist = "; ".join(f"{(e.get('disturbance') or {}).get('kind')} on {(e.get('disturbance') or {}).get('target')}"
                     + (f" at step {e['at_step']}" if e.get("at_step") is not None else
                        f" {e.get('after')} steps after '{e.get('when')}' (deadline {e.get('deadline')})")
                     for e in sp.get("disturbances") or []) or "none"
    ok, same = same_episode(views)
    lines = [f"backend: {', '.join(sorted({str(v.backend) for v in views}))}   experiment: {exp or '?'}",
             f"methods: {' | '.join(v.label + (' [privileged]' if v.outcome.get('privileged') else '') for v in views)}",
             f"episode: {v0.outcome.get('episode_id')}   task: {v0.outcome.get('task')}   seed: {v0.outcome.get('seed')}",
             f"disturbance schedule: {dist}", same,
             f"episode selection: {selection}"]
    notes = [v.note for v in views if v.note]
    lines += notes
    if any(v.frames is None for v in views):
        lines.append("note: some panels have no recorded frames (trace overlay only).")
    wm = _combined_watermark(views)
    if wm:
        lines.append(f"{wm}: pipeline check only (DECISIONS.md #3)." if wm == MOCK_WATERMARK else
                     f"{wm}: backend could not be verified.")
    return lines


# ==========================================================================
# Writing video
# ==========================================================================
def ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class VideoWriter:
    """mp4 via an ffmpeg pipe when an ffmpeg binary exists; else animated GIF / WebP via Pillow.

    ``path`` is the requested file; ``close()`` returns the file actually written."""

    def __init__(self, path: str | Path, fps: float, fmt: str = "auto"):
        self.req = Path(path)
        self.fps = float(fps)
        suf = self.req.suffix.lower().lstrip(".")
        want = suf if fmt == "auto" else fmt
        if want not in ("mp4", "gif", "webp"):
            want = "mp4"
        self.exe = ffmpeg_exe() if want == "mp4" else None
        if want == "mp4" and self.exe is None:
            want = "gif"
            self.note = "no ffmpeg found (PATH or imageio_ffmpeg): wrote an animated GIF instead"
        else:
            self.note = ""
        self.fmt = want
        self.path = self.req.with_suffix("." + want)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.proc: subprocess.Popen | None = None
        self.size: tuple[int, int] | None = None
        self.frames: list[Image.Image] = []
        self.durations: list[int] = []
        self.n = 0

    def add(self, img: Image.Image, repeat: int = 1) -> None:
        img = img.convert("RGB")
        if self.size is None:
            self.size = (img.size[0] + img.size[0] % 2, img.size[1] + img.size[1] % 2)
        if img.size != self.size:
            canvas = Image.new("RGB", self.size, BG)
            canvas.paste(img.crop((0, 0, min(img.size[0], self.size[0]), min(img.size[1], self.size[1]))), (0, 0))
            img = canvas
        self.n += repeat
        if self.fmt == "mp4":
            if self.proc is None:
                W, H = self.size
                self.proc = subprocess.Popen(
                    [self.exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                     "-r", f"{self.fps:.4f}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                     "-movflags", "+faststart", str(self.path)], stdin=subprocess.PIPE)
            b = img.tobytes()
            for _ in range(repeat):
                self.proc.stdin.write(b)
            return
        ms = int(round(1000.0 / self.fps)) * repeat
        if self.fmt == "gif":
            img = img.quantize(colors=255, method=Image.Quantize.FASTOCTREE)
        self.frames.append(img)
        self.durations.append(ms)

    def close(self) -> Path:
        if self.fmt == "mp4":
            if self.proc is not None:
                self.proc.stdin.close()
                rc = self.proc.wait()
                if rc != 0:
                    raise RuntimeError(f"ffmpeg exited with {rc}")
            return self.path
        if not self.frames:
            raise RuntimeError("no frames")
        kw = {"save_all": True, "append_images": self.frames[1:], "duration": self.durations, "loop": 0}
        if self.fmt == "webp":
            kw.update(quality=80, method=4)
        self.frames[0].save(self.path, **kw)
        return self.path


def render_video(views: Sequence[EpisodeView], out: str | Path, selection: str = "explicitly chosen",
                 exp: str | None = None, rate: str = "arbiter", fmt: str = "auto", title_s: float = 3.0,
                 outro_s: float = 3.0, max_steps: int | None = None) -> Path:
    """Side-by-side (or single) video on one synchronized clock. Returns the written path."""
    t_max = max(v.end for v in views)
    if max_steps is not None:
        t_max = min(t_max, int(max_steps))
    every = max(1, int(views[0].arbiter_every)) if rate == "arbiter" else 2
    fps = 1.0 / (every * CONTROL_DT)
    w = VideoWriter(out, fps, fmt)
    size = (PW * len(views) + 6 * (len(views) - 1), PH)
    wm = _combined_watermark(views)
    title = " vs ".join(v.label for v in views) if len(views) > 1 else views[0].label
    w.add(text_card(size, f"COVE-Arbiter demo: {title}", title_lines(views, selection, exp), wm),
          repeat=max(1, int(title_s * fps)))
    t = 0
    while t <= t_max:
        w.add(compose(views, t, t_max, interp=rate == "control"))
        t += every
    last = compose(views, t_max + 1, t_max, final=True)
    w.add(last, repeat=max(1, int(outro_s * fps)))
    lines = []
    for v in views:
        lines.append(f"{v.label}: {v.outcome_text()}" + ("" if not v.recovery_text() else
                                                         "  |  " + "; ".join(v.recovery_text())))
    lines.append(f"episode selection: {selection}")
    w.add(text_card(size, "Outcome", lines, wm), repeat=max(1, int(outro_s * fps)))
    path = w.close()
    if w.note:
        print(f"[video] {w.note}: {path}")
    return path


def key_events(ev: Sequence[tuple[int, str, str]], max_keys: int) -> list[tuple[int, str, str]]:
    """All disturbances / success / escalations / done, then switches evenly sampled to fill ``max_keys``."""
    if len(ev) <= max_keys:
        return list(ev)
    must = [e for e in ev if e[1] != "interrupt"][:max_keys]
    rest = [e for e in ev if e[1] == "interrupt"]
    k = max_keys - len(must)
    fill = [rest[int(i)] for i in np.linspace(0, len(rest) - 1, k)] if k > 0 and rest else []
    return sorted(set(must) | set(fill), key=lambda e: (e[0], e[1]))


def render_static(v: EpisodeView, out: str | Path, selection: str | None = None, max_keys: int = 16) -> Path:
    """One PNG per episode: header, large timeline + head traces, key frames at every switch/disturbance."""
    W = 1280
    ev = v.events()
    keys = key_events(ev, max_keys)
    cols, tw, th = 4, 300, 225
    rows_n = max(1, math.ceil(len(keys) / cols))
    H = 150 + 230 + rows_n * (th + 40) + 20
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    priv = " [privileged]" if v.outcome.get("privileged") else ""
    d.text((20, 14), f"{v.label}{priv}  -  {v.outcome.get('episode_id')}", font=font(22, True), fill=FG)
    info = (f"backend={v.backend or '?'}   task={v.outcome.get('task')}   seed={v.outcome.get('seed')}   "
            f"{v.outcome_text()}   starts={v.outcome.get('n_starts')}   escalations={v.outcome.get('n_escalations')}")
    d.text((20, 46), info, font=font(14), fill=FG)
    rt = v.recovery_text()
    d.text((20, 68), "disturbances: " + ("; ".join(rt) if rt else "none"), font=font(14), fill=FG)
    if v.goal:
        d.text((20, 90), _fit(d, "goal: " + v.goal, font(13), W - 40), font=font(13), fill=DIM)
    if selection:
        d.text((20, 110), _fit(d, "selection: " + selection, font(13), W - 40), font=font(13), fill=DIM)
    if v.note:
        d.text((20, 128), _fit(d, v.note, font(12), W - 40), font=font(12), fill=DIM)
    # timeline + head plot
    draw_timeline(d, (20, 150, W - 20, 230), v, None, v.end)
    y0, y1 = 245, 365
    d.rectangle([20, y0, W - 20, y1], fill=(22, 24, 29))
    sx = lambda s: 20 + (W - 40) * s / max(1, v.end)  # noqa: E731
    for key, col, name in (("ot", (90, 200, 120), "on_track"), ("gr", (70, 150, 235), "goal_reached"),
                           ("no", (235, 90, 60), "no_option"), ("lvl", (230, 230, 230), "progress (scoring only)")):
        pts = [(sx(k["t"]), y1 - (y1 - y0) * float(np.clip(k.get(key, 0) or 0, 0, 1))) for k in v.ticks]
        if len(pts) > 1:
            d.line(pts, fill=col, width=2)
    lx = 26
    for key, col, name in (("ot", (90, 200, 120), "on_track"), ("gr", (70, 150, 235), "goal_reached"),
                           ("no", (235, 90, 60), "no_option"), ("lvl", (230, 230, 230), "progress (scoring only)")):
        d.text((lx, y0 + 2), name, font=font(11), fill=col)
        lx += d.textlength(name, font=font(11)) + 18
    for i in range(0, int(v.end * CONTROL_DT) + 1):
        d.text((sx(i / CONTROL_DT) - 4, y1 + 2), f"{i}s", font=font(10), fill=DIM)
    # key frames
    d.text((20, 382), f"key frames at switches / disturbances / success ({len(keys)} of {len(ev)} events)",
           font=font(13, True), fill=FG)
    for i, (s, kind, txt) in enumerate(keys):
        cx, cy = 20 + (i % cols) * (tw + 14), 405 + (i // cols) * (th + 40)
        left, _ = v.camera(s)
        im = left.resize((tw, th), Image.BILINEAR) if left is not None else _placeholder((tw, th))
        img.paste(im, (cx, cy))
        col = DIST_COL if kind == "disturbance" else ACT_COL.get(kind, ACT_COL["done"])
        d.rectangle([cx, cy, cx + tw - 1, cy + th - 1], outline=col, width=3)
        d.text((cx, cy + th + 4), _fit(d, f"t={s * CONTROL_DT:.2f}s  {txt}", font(12), tw), font=font(12), fill=col)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    apply_watermark(img, watermark_text(v.backend)).save(out)
    return out


# ==========================================================================
# Building views; re-simulation with recording
# ==========================================================================
def make_view(row: dict, trace_path: str | Path | None = None, frames_dir: str | Path | None = None,
              backend: str | None = None, label: str | None = None, note: str = "") -> EpisodeView:
    eid = row["outcome"]["episode_id"]
    fp = find_frames(eid, trace_path, frames_dir)
    fr = load_episode_frames(fp) if fp else None
    if backend is None and trace_path is not None:
        rd = results_dir_of(trace_path)
        res = load_result_json(rd, Path(trace_path).resolve().parent.name) if rd else None
        backend = (res or {}).get("backend")
    if backend is None and fr is not None:
        backend = fr.meta.get("backend")
    if fr is not None and fr.meta.get("resimulated"):
        lo = fr.meta.get("logged_outcome") or {}
        note = note or (f"{row['outcome']['method']}: re-simulated for video (logged run: "
                        f"success={lo.get('success')}, steps={lo.get('steps')}; this run: "
                        f"success={row['outcome'].get('success')}, steps={row['outcome'].get('steps')})")
    stem = Path(trace_path).stem if trace_path else None
    lab = label or (stem if stem and stem != row["outcome"]["method"] else row["outcome"]["method"])
    return EpisodeView(row["outcome"], row["trace"], fr, backend, lab, None, note)


def _loop_cfg_from(d: dict | None, env: Any) -> Any:
    from cove.arbiter.switching import SwitchConfig

    from .loop import LoopConfig

    if not d:
        return env.loop_cfg()
    d = dict(d)
    sw = d.pop("switch", None) or {}
    names = {f.name for f in dataclasses.fields(LoopConfig)}
    args = {k: v for k, v in d.items() if k in names}
    if args.get("corruption") is not None:
        args["corruption"] = tuple(args["corruption"])
    return LoopConfig(switch=SwitchConfig(**sw), **args)


def record_episodes(results: str | Path, exp: str, stems: Sequence[str], episode_ids: Sequence[str],
                    out: str | Path, backend: str | None = None, log=print) -> dict[str, Path]:
    """Re-run the given logged episodes of each method (trace stem) with frame recording, from the
    results dir's own eval config. Writes ``<out>/traces/<exp>/<stem>.jsonl`` and
    ``<out>/frames/<exp>/<stem>/<episode>.npz``; returns stem -> trace path."""
    from cove.core.io import from_dict

    from .experiments import make_env
    from .loop import EvalEpisode
    from .methods import method_available

    res = load_result_json(results, exp)
    if res is None:
        raise FileNotFoundError(f"{results}/{exp}.json not found (needed for the run's config)")
    backend = backend or res.get("backend", "mock")
    cfg = dict(res["config"]["eval"])
    stems_paths = trace_stems(results, exp)
    out = Path(out)
    written: dict[str, Path] = {}
    envs: dict[Any, Any] = {}  # one env (one simulator) per skill level: Isaac cannot start twice per process
    for stem in stems:
        rows = load_trace_file(stems_paths[stem])
        chosen = [_row_for(rows, eid) for eid in episode_ids]
        parts = stem.split("__")
        name = parts[0]
        level = next((p for p in parts[1:] if p in ("coarse", "mid", "fine")), cfg.get("level"))
        c = dict(cfg, level=level) if level else cfg
        if level not in envs:
            if envs and backend != "mock":
                raise RuntimeError("re-simulating several skill levels needs one process per level on a real backend")
            envs[level] = make_env(c, backend, out, log=lambda s: None)
        env = envs[level]
        spec = dict(c["methods"][name])
        if exp == "abstraction" and level and spec.get("kind") == "arbiter":  # the level's own checkpoint / server
            ab = (c.get("experiments") or {}).get("abstraction") or {}
            spec["checkpoint"] = (ab.get("checkpoints") or {}).get(level)
            rem = (ab.get("remotes") or {}).get(level)
            if rem and name == ab.get("reference", "cove_arbiter"):
                spec["remote"] = rem
        ok, note = method_available(spec, backend)
        if not ok:
            log(f"[video] {stem}: method not available on {backend}: {note}")
            continue
        lc = _loop_cfg_from((res.get("config") or {}).get("loop"), env)
        eps = [from_dict(EvalEpisode, r["trace"]["spec"]) for r in chosen]
        log(f"[video] re-simulating {len(eps)} episode(s) of {stem} on {backend}")
        rs, tp = run_recorded(env, name, eps, lc, exp, stem, spec,
                              {"resimulated": True, "source_results": str(results)})
        for r, row in zip(rs, chosen):  # the logged outcome next to the re-simulated one
            mp = out / "frames" / exp / stem / f"{row['outcome']['episode_id']}.json"
            if mp.exists():
                meta = json.loads(mp.read_text())
                meta["logged_outcome"] = row["outcome"]
                mp.write_text(json.dumps(meta, indent=1, default=str))
        written[stem] = tp
    (out / f"{exp}.json").write_text(json.dumps({"backend": backend, "experiment": exp, "resimulated_from": str(results),
                                                 "note": "re-simulated episodes for video only; not a result"}))
    return written


def _level_of(stem: str) -> str | None:
    return next((p for p in stem.split("__")[1:] if p in ("coarse", "mid", "fine")), None)


def resimulate(results: str | Path, exp: str, stems: Sequence[str], episode_id: str, out: str | Path,
               backend: str | None = None) -> dict[str, Path]:
    """``record_episodes`` in this process, or one subprocess per skill level on a real backend
    (one simulator per process)."""
    res = load_result_json(results, exp) or {}
    be = backend or res.get("backend", "mock")
    groups: dict[str | None, list[str]] = {}
    for st in stems:
        groups.setdefault(_level_of(st), []).append(st)
    if be == "mock" or len(groups) <= 1:
        return record_episodes(results, exp, stems, [episode_id], out, backend)
    for lvl, sts in groups.items():
        code = ("import sys; from cove.eval.video import record_episodes as r; "
                "r(sys.argv[1], sys.argv[2], sys.argv[3].split(','), [sys.argv[4]], sys.argv[5], sys.argv[6] or None)")
        subprocess.run([sys.executable, "-c", code, str(results), exp, ",".join(sts), episode_id, str(out), backend or ""],
                       check=True)
    found = trace_stems(out, exp)
    return {st: found[st] for st in stems if st in found}


# ==========================================================================
# CLI
# ==========================================================================
def _pick_from_rows(rows_by_stem: dict[str, list[dict]], ref: str, rule: str, seed: int) -> tuple[str, str]:
    others = {s: [r["outcome"] for r in rows] for s, rows in rows_by_stem.items() if s != ref}
    return pick_episode([r["outcome"] for r in rows_by_stem[ref]], rule, others or None, ref, seed)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", help="traces/<exp>/<method>.jsonl")
    ap.add_argument("--compare", action="append", default=[], help="more trace files (same episode), side by side")
    ap.add_argument("--episode", help="episode_id (default: --pick rule, else the first episode in the file)")
    ap.add_argument("--episodes-from", help="eval results dir (with traces/<exp>/)")
    ap.add_argument("--exp", default="disturbance_recovery")
    ap.add_argument("--methods", default=None, help="comma list of trace stems; first = reference for --pick")
    ap.add_argument("--pick", choices=PICK_RULES, default=None)
    ap.add_argument("--pick-seed", type=int, default=0)
    ap.add_argument("--frames", default=None, help="dir with <episode>.npz or <stem>/<episode>.npz")
    ap.add_argument("--resim", action="store_true", help="re-simulate the picked episodes with frame recording")
    ap.add_argument("--backend", default=None, help="backend label override (default: from results json / frames)")
    ap.add_argument("--out", required=True, help="video file (.mp4/.gif/.webp), or a dir for --episodes-from")
    ap.add_argument("--rate", choices=("arbiter", "control"), default="arbiter")
    ap.add_argument("--format", choices=("auto", "mp4", "gif", "webp"), default="auto")
    ap.add_argument("--static", action="store_true", help="also write one PNG per episode")
    ap.add_argument("--png-only", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)

    paths: list[Path]
    exp = a.exp
    if a.episodes_from:
        stems = trace_stems(a.episodes_from, exp)
        if not stems:
            ap.error(f"no traces in {a.episodes_from}/traces/{exp}")
        names = a.methods.split(",") if a.methods else list(stems)[:2]
        missing = [n for n in names if n not in stems]
        if missing:
            ap.error(f"no trace file for {missing}; available: {sorted(stems)}")
        paths = [stems[n] for n in names]
    else:
        if not a.trace:
            ap.error("--trace or --episodes-from is required")
        paths = [Path(a.trace)] + [Path(p) for p in a.compare]
        exp = Path(a.trace).resolve().parent.name if a.exp == "disturbance_recovery" else a.exp
    rows_by = {p.stem if p.stem not in [q.stem for q in paths[:i]] else f"{p.stem}#{i}": load_trace_file(p)
               for i, p in enumerate(paths)}
    keys = list(rows_by)
    if a.episode:
        eid, rule = a.episode, f"explicitly chosen by --episode {a.episode}"
    elif a.pick:
        eid, rule = _pick_from_rows(rows_by, keys[0], a.pick, a.pick_seed)
    else:
        eid = rows_by[keys[0]][0]["outcome"]["episode_id"]
        rule = "first episode in the trace file (no selection rule given)"
    print(f"[video] episode {eid}: {rule}")
    if a.resim:
        src = a.episodes_from or results_dir_of(paths[0])
        if src is None:
            ap.error("--resim needs a results dir layout (<results>/traces/<exp>/<stem>.jsonl)")
        out_dir = Path(a.out) if a.episodes_from else Path(a.out).with_suffix("")
        new = resimulate(src, exp, [p.stem for p in paths], eid, out_dir / "resim" / eid, a.backend)
        paths = [new.get(p.stem, p) for p in paths]
        rows_by = {p.stem: load_trace_file(p) for p in paths}
        keys = list(rows_by)
    views = [make_view(_row_for(rows_by[k], eid), p, a.frames, a.backend) for k, p in zip(keys, paths)]
    if a.episodes_from:
        base = Path(a.out) / f"demo_{exp}_{a.pick or 'chosen'}_{eid}"
    else:
        base = Path(a.out).with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    written = []
    if a.static or a.png_only:
        for v in views:
            written.append(render_static(v, f"{base}__{v.label}.png", rule))
    if not a.png_only:
        suffix = Path(a.out).suffix if not a.episodes_from and Path(a.out).suffix else ".mp4"
        written.append(render_video(views, base.with_suffix(suffix) if not a.episodes_from else
                                    Path(str(base) + suffix), rule, exp, a.rate, a.format, max_steps=a.max_steps))
    sel = {"episode_id": eid, "rule": rule, "pick": a.pick, "methods": [v.label for v in views],
           "backends": [v.backend for v in views], "outputs": [str(p) for p in written],
           "outcomes": {v.label: v.outcome_text() for v in views}}
    Path(str(base) + ".selection.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps(sel))
    return 0


if __name__ == "__main__":
    sys.exit(main())
