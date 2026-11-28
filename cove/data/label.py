"""Derive Arbiter ``LabeledExample``s from StateRecords + cached BranchResults.

Labels are recomputed from stored states and branches at any time; nothing here
touches a simulator. Only frames paths + text (goal, subgoal, option cards/params
over object names) reach an example: no privileged state.

Formulas (all knobs in ``LabelConfig``; u = 1 / n_stages of the task)
------------------------------------------------------------------------
Per rollout i of option k (s_i chunk success, dc_i chunk progress delta,
dh_i progress delta at the end of chunk + follow-up horizon, t_i control steps
from the option start until the final progress level was first reached):

    v_i = 0                                            if dc_i < -eps or dh_i < -eps   (made things worse)
    v_i = clip01( w_s * s_i
                + w_c * clip01(dc_i / u)
                + w_h * clip01(dh_i / u) * gamma ** (t_i / t_ref) )                   otherwise
    q_hat[k] = mean_i v_i                                (defaults w_s=.3, w_c=.35, w_h=.35, gamma=.5, t_ref=200)

    no-progress rule (``no_progress_success_credit`` = k, default 1 = off): s_i <- k * s_i when
                      dc_i <= eps and dh_i <= eps (the chunk reached its own done_when but the task did not move)

    escalate_replan:  q_hat = no_option (it is the right call exactly when nothing fits)
    retreat_and_hold: branched like any skill if in the library, else ``safe_default_q``

    no_option = sigmoid((theta_no - max_{k not in exclude} q_hat[k]) / tau_no)        (theta_no=.35, tau_no=.07;
                exclude = retreat_and_hold, escalate_replan)

    on_track (c = current option, always force-included in regular subsets):
        ref = max( max_{k != c, k != escalate} q_hat[k] - margin,  abs_thresh )
        on_track = sigmoid((q_hat[c] - ref) / tau_ot)                                (margin=.1, abs=.3, tau=.05)
        NaN (masked) when nothing is running or the current option was dropped
        (explicit no-option examples drop it if it is good).

    goal_reached = 1[subgoal checkpoint already satisfied at the state] (optionally shrunk toward .5)

Option subsets: per example a seeded random subset of the branched pool of size
U[subset_min, subset_max] (incl. the two mandatory options), current option forced
in, scripted stage options included with prob ``scripted_include_prob``, the rest
random, then shuffled with fresh ids o00..; explicit no-option examples offer only
options with q_hat < ``good_thresh`` (+ mandatory). Held-out skills are excluded
from train/val examples.

Output: ``labels/v<library_version>/<split>.jsonl`` in the cove/arbiter/dataset.py format.

CLI: ``python -m cove.data.label --root DATA``
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from cove.core.io import to_jsonable
from cove.core.types import ESCALATE_SKILL, SAFE_SKILL, BranchResult, LabeledExample, Option, SceneInfo, StateRecord
from cove.data.branch import BranchCache, _seed, branch_key, option_pool, params_hash
from cove.data.config import DataConfig, LabelConfig
from cove.data.storage import SPLITS, Layout, iter_states, write_json
from cove.data.tasks import TaskContext, card_kind, task_context
from cove.envs.scenes import get_scene
from cove.planner.candidates import ground, mandatory_candidates
from cove.skills.library import SkillLibrary

Step = tuple[str, dict[str, Any]]


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


# ---------------------------------------------------------------- formulas
def rollout_values(br: BranchResult, cfg: LabelConfig, n_stages: int | None = None) -> np.ndarray:
    n_stages = n_stages or int(br.effects.get("n_stages", 1)) or 1
    u = 1.0 / n_stages
    s = np.asarray(br.success, dtype=float)
    dh = np.asarray(br.progress, dtype=float)
    dc = np.asarray(br.effects.get("chunk_progress", dh), dtype=float)
    t = np.asarray(br.effects.get("t_end", br.steps), dtype=float)
    if getattr(cfg, "noop_success_credit", 1.0) != 1.0:
        steps = np.asarray(br.steps, dtype=float)
        noop = (steps <= getattr(cfg, "noop_steps", 6)) & (dc <= 1e-9)
        s = np.where(noop, s * cfg.noop_success_credit, s)
    kp = getattr(cfg, "no_progress_success_credit", 1.0)
    if kp != 1.0:  # no progress in the chunk nor by the end of the follow-up: its own done_when earns (almost) nothing
        nop = (dc <= cfg.regress_eps) & (dh <= cfg.regress_eps)
        s = np.where(nop, s * kp, s)
    v = (cfg.w_success * s + cfg.w_chunk * np.clip(dc / u, 0, 1)
         + cfg.w_horizon * np.clip(dh / u, 0, 1) * cfg.gamma ** (t / cfg.t_ref))
    v = np.where((dc < -cfg.regress_eps) | (dh < -cfg.regress_eps), 0.0, v)
    return np.clip(v, 0.0, 1.0)


def q_value(br: BranchResult, cfg: LabelConfig) -> float:
    return float(rollout_values(br, cfg).mean())


def no_option_value(q: np.ndarray, skills: Sequence[str], cfg: LabelConfig) -> float:
    vals = [float(v) for v, s in zip(q, skills) if s not in cfg.no_option_exclude]
    m = max(vals) if vals else 0.0
    return _sig((cfg.no_option_thresh - m) / cfg.no_option_temp)


def finalize_q(q: np.ndarray, skills: Sequence[str], cfg: LabelConfig) -> tuple[np.ndarray, float]:
    """Fallback options' q after the branched ones are known: returns (q, no_option). v1: q(escalate) = no_option;
    v2 (``escalate_q`` / ``retreat_q`` set): fixed small values, no_option stays its own label."""
    q = np.asarray(q, dtype=np.float32).copy()
    no = no_option_value(q, skills, cfg)
    esc = getattr(cfg, "escalate_q", None)
    ret = getattr(cfg, "retreat_q", None)
    for k, s in enumerate(skills):
        if s == ESCALATE_SKILL:
            q[k] = no if esc is None else esc
        elif s == SAFE_SKILL and ret is not None:
            q[k] = ret
    return q, float(no)


def on_track_value(q: np.ndarray, skills: Sequence[str], cur: int | None, cfg: LabelConfig) -> float:
    if cur is None:
        return float("nan")
    others = [float(v) for i, (v, s) in enumerate(zip(q, skills)) if i != cur and s != ESCALATE_SKILL]
    ref = max((max(others) if others else 0.0) - cfg.on_track_margin, cfg.on_track_abs)
    return _sig((float(q[cur]) - ref) / cfg.on_track_temp)


def example_line(ex: LabeledExample) -> str:
    """JSON line readable by both cove.core.io.from_dict and cove.arbiter.dataset.example_from_json."""
    d = to_jsonable(ex)
    d["q_hat"] = [float(v) for v in np.asarray(ex.q_hat, dtype=float)]
    for k in ("on_track", "goal_reached", "no_option"):
        v = getattr(ex, k)
        d[k] = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
    d["current_option_id"] = ex.current_option_id
    return json.dumps(d)


# ------------------------------------------------------------------ labeler
@dataclass
class _Pooled:
    step: Step
    q: float
    kind: str
    scripted: bool


class Labeler:
    def __init__(self, library: SkillLibrary, cfg: DataConfig, root: str, scene: str | None = None):
        self.lib, self.cfg = library, cfg
        self.root = root
        self.lay = Layout(root)
        self.cache = BranchCache(root)
        self.scene_cfg = get_scene(scene or cfg.collect.scene)
        self.scene: SceneInfo = self.scene_cfg.scene_info()
        self._ctx: dict[str, TaskContext] = {}
        self.missing = 0

    def ctx(self, task: str) -> TaskContext:
        if task not in self._ctx:
            self._ctx[task] = task_context(self.cfg, task, self.scene.scene)
        return self._ctx[task]

    def pooled(self, rec: StateRecord, meta: dict[str, Any]) -> tuple[list[_Pooled], dict[str, Any]] | None:
        ev = self.cache.eval(rec)
        if ev is None:
            self.missing += 1
            return None
        ctx = self.ctx(meta["task"])
        res = self.cache.results(rec)
        scripted = {(s, params_hash(p)) for s, p in ctx.plan + ctx.recovery}
        out = []
        held_ok = rec.split == "test"
        for s, p in option_pool(self.lib, rec, meta, ev, ctx, self.cfg, self.scene.objects):
            card = self.lib.card(s)
            if card.held_out and not held_ok:
                continue
            br = res.get(branch_key(s, card.version, p))
            if br is None:
                self.missing += 1
                if self.cfg.label.skip_incomplete:
                    return None
                continue
            out.append(_Pooled((s, p), q_value(br, self.cfg.label), card_kind(card, (s, p), ctx),
                               (s, params_hash(p)) in scripted))
        return out, ev

    def label_state(self, rec: StateRecord, meta: dict[str, Any]) -> list[LabeledExample]:
        got = self.pooled(rec, meta)
        if got is None:
            return []
        pool, ev = got
        lc = self.cfg.label
        rng = np.random.default_rng(_seed(rec.state_id, "label", self.lib.version))
        cur_key = (rec.current_skill, params_hash(rec.current_params or {})) if rec.current_skill else None
        safe = [x for x in pool if x.step[0] == SAFE_SKILL]
        body = [x for x in pool if x.step[0] != SAFE_SKILL]
        cur = next((x for x in body if (x.step[0], params_hash(x.step[1])) == cur_key), None)
        if cur is None and safe and cur_key and cur_key[0] == SAFE_SKILL:
            cur = safe[0]
        g = float(ev.get("subgoal_reached", False))
        g = lc.goal_reached_soft * g + (1 - lc.goal_reached_soft) * 0.5
        out = []
        n_ex = lc.examples_per_state + (int(getattr(lc, "goal_pos_extra_examples", 0)) if g > 0.5 else 0)
        for _ in range(n_ex):
            k = int(rng.integers(lc.subset_min, lc.subset_max + 1)) - 2
            chosen: list[_Pooled] = [cur] if (cur is not None and cur in body) else []
            for x in body:
                if x.scripted and x not in chosen and rng.random() < lc.scripted_include_prob:
                    chosen.append(x)
            rest = [x for x in body if x not in chosen]
            chosen += [rest[i] for i in rng.permutation(len(rest))[:max(0, k - len(chosen))]]
            out.append(self._example(rec, ev, chosen, safe, cur, g, rng))
        if rng.random() < lc.no_option_example_prob:
            low = [x for x in body if x.q < lc.good_thresh]
            if len(low) >= max(1, lc.subset_min - 2):
                k = int(rng.integers(lc.subset_min, lc.subset_max + 1)) - 2
                chosen = [low[i] for i in rng.permutation(len(low))[:max(1, k)]]
                c = cur if (cur is not None and cur in chosen) else None
                safe_lo = [x for x in safe if x.q < lc.good_thresh] or None
                out.append(self._example(rec, ev, chosen, safe_lo if safe_lo else safe, c, g, rng,
                                         tag="no_option"))
        return out

    def _example(self, rec: StateRecord, ev: dict[str, Any], chosen: list[_Pooled], safe: list[_Pooled],
                 cur: _Pooled | None, g: float, rng: np.random.Generator, tag: str = "") -> LabeledExample:
        lc = self.cfg.label
        esc_c, safe_c = mandatory_candidates(self.lib.cards())
        items: list[tuple[Any, str, float | None, _Pooled | None]] = []
        for x in chosen:
            items.append((ground(self.lib.card(x.step[0]), x.step[1]), x.kind, x.q, x))
        if safe:
            items.append((ground(self.lib.card(SAFE_SKILL), {}), "recovery", safe[0].q, safe[0]))
        else:
            items.append((safe_c, "recovery", lc.safe_default_q, None))
        items.append((esc_c, "escalate", None, None))
        order = rng.permutation(len(items))
        items = [items[i] for i in order]
        options: list[Option] = [c.to_option(f"o{i:02d}", kind) for i, (c, kind, _, _) in enumerate(items)]
        skills = [o.skill for o in options]
        q = np.array([0.0 if v is None else v for _, _, v, _ in items], dtype=np.float32)
        q, no = finalize_q(q, skills, lc)
        cur_i = next((i for i, (_, _, _, x) in enumerate(items) if cur is not None and x is cur), None)
        ot = on_track_value(q, skills, cur_i, lc)
        return LabeledExample(
            state_id=rec.state_id + (f"#{tag}" if tag else ""), goal=rec.goal, subgoal=rec.subgoal,
            frames_path=os.path.relpath(self.lay.p(rec.frames_path), self.lay.labels_dir(self.lib.version)),
            options=options, q_hat=q, on_track=ot, goal_reached=g, no_option=no,
            library_version=self.lib.version, split=rec.split,
            current_option_id=options[cur_i].id if cur_i is not None else None)

    def run(self, items: Iterable[tuple[StateRecord, dict[str, Any]]] | None = None) -> dict[str, Any]:
        items = list(iter_states(self.root) if items is None else items)
        by_split: dict[str, list[str]] = defaultdict(list)
        for rec, meta in items:
            for ex in self.label_state(rec, meta):
                by_split[ex.split].append(example_line(ex))
        d = self.lay.labels_dir(self.lib.version)
        d.mkdir(parents=True, exist_ok=True)
        counts = {}
        for split in SPLITS:
            if split in by_split or (d / f"{split}.jsonl").exists():
                (d / f"{split}.jsonl").write_text("".join(x + "\n" for x in by_split.get(split, [])))
                counts[split] = len(by_split.get(split, []))
        write_json(d / "meta.json", {"library_version": self.lib.version, "skills": [c.name for c in self.lib.cards()],
                                     "label_config": self.cfg.label, "counts": counts, "missing_branches": self.missing})
        return {"library_version": self.lib.version, "counts": counts, "missing_branches": self.missing,
                "dir": str(d)}


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    from cove.data.cli import base_parser, load_cfg, load_library

    ap = base_parser("Derive LabeledExamples from stored states + cached branches.", sim=False)
    args = ap.parse_args(argv)
    cfg = load_cfg(args)
    lib = load_library(args.library or cfg.library, cfg.privileged_skills)
    out = Labeler(lib, cfg, args.root).run()
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
