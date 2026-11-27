"""Skill libraries at three abstraction levels (the abstraction-level experiment).

- ``coarse``: task-level composites (pick, pick_and_place, pick_and_stack, clear_to, re_pick, ...),
  3-6 s+, monolithic (all-or-nothing recovery). cove/skills/coarse.py
- ``mid``: contact-state changes (the default library, unchanged), 0.4-2 s. cove/skills/scripted.py
- ``fine``: short primitives (align_over, descend_to, close_gripper, raise_to, move_toward,
  lower_into, let_go, nudges, ...), 0.1-0.4 s. cove/skills/fine.py

All share the 7-D action space, the ``Skill`` protocol, the predicate DSL, object-relative
params, the two mandatory options (retreat_and_hold, escalate_replan) and the same scripted
controllers underneath, so differences come from the vocabulary only.

API: ``library_for(level, privileged)``, ``plan_for(level, task)``, ``recovery_for(level, task,
kind)``, ``plan_spec(level)`` (data-engine plans), ``execute_plan`` (greedy oracle executor),
``level_stats(level, sim)``; ``python -m cove.skills.levels --stats``.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from cove.core.predicates import PredicateError, check_batch, format_template
from cove.core.types import ARBITER_EVERY, ESCALATE_SKILL, SAFE_SKILL, Disturbance, SimBackend, SkillCard
from cove.skills.coarse import COARSE_SKILLS, clear_to_card
from cove.skills.defaults import default_library
from cove.skills.evaluate import CASES as MID_CASES, StartCase, evaluate_case
from cove.skills.fine import FINE_SKILLS
from cove.skills.library import SkillLibrary
from cove.skills.runner import SkillRunResult, run_skill
from cove.skills.scripted import SCRIPTED_SKILLS, ScriptedConfig

LEVELS = ("coarse", "mid", "fine")
Step = tuple[str, dict[str, Any]]

# Seed vocabulary -> mid names (aliases for reports; NOT registered as extra skills, which would
# add exact duplicates to the option sets). drawer/rotate families are skipped: the counter
# scene has no articulated objects.
MID_ALIASES = {"approach": "reach_above", "move_held": "carry_above", "place_on": "stack_on",
               "push": "push_to", "retreat": SAFE_SKILL}

HELD_OUT = {"coarse": ("push_to", "upright"), "mid": ("push_to", "upright"), "fine": ("nudge_y", "yaw_nudge")}


def _lib(classes: dict[str, type], privileged: bool, held_out: Iterable[str], cfg: ScriptedConfig | None,
         cards: dict[str, SkillCard] | None = None, level: str = "mid") -> SkillLibrary:
    from cove.skills.spec import seed_spec

    ho = set(held_out)
    lib = SkillLibrary()
    for name, cls in classes.items():
        card = replace((cards or {}).get(name, cls.CARD), name=name, held_out=name in ho, source="scripted")

        def factory(cls=cls, card=card):
            return cls(privileged=privileged, card=card, cfg=cfg)

        lib.admit_spec(seed_spec(card, level, LEVEL_CASES.get(level, []), controller=name), factory)
    return lib


def library_for(level: str, privileged: bool, held_out: Iterable[str] | None = None,
                cfg: ScriptedConfig | None = None, scene: str = "counter") -> SkillLibrary:
    ho = HELD_OUT[level] if held_out is None else tuple(held_out)
    if level == "mid":
        return default_library(privileged, held_out=ho, cfg=cfg)
    if level == "coarse":
        return _lib(COARSE_SKILLS, privileged, ho, cfg, {"clear_to": clear_to_card(scene)}, level="coarse")
    if level == "fine":
        classes = dict(FINE_SKILLS)
        classes[SAFE_SKILL] = SCRIPTED_SKILLS[SAFE_SKILL]
        classes[ESCALATE_SKILL] = SCRIPTED_SKILLS[ESCALATE_SKILL]
        return _lib(classes, privileged, ho, cfg, level="fine")
    raise KeyError(f"level must be one of {LEVELS}, got {level!r}")


def specs_for(level: str, held_out: Iterable[str] | None = None, scene: str = "counter") -> dict:
    """Seed ``SkillSpec`` of every skill at ``level`` (cards identical to ``library_for``)."""
    return library_for(level, True, held_out=held_out, scene=scene).specs()


# module:function entry points for configs/data.yaml ``library:``
def coarse_library(privileged: bool = True) -> SkillLibrary:
    return library_for("coarse", privileged)


def mid_library(privileged: bool = True) -> SkillLibrary:
    return library_for("mid", privileged)


def fine_library(privileged: bool = True) -> SkillLibrary:
    return library_for("fine", privileged)


# ------------------------------------------------------------------ plans
# task -> (object, destination, mode) for the counter scene
TASK_ARGS: dict[str, tuple[str, str, str]] = {
    "put_mug_in_bin": ("mug_0", "bin_0", "into"), "stack_blocks": ("block_0", "block_1", "onto"),
    "mug_on_plate": ("mug_0", "plate_0", "into"), "block_to_shelf": ("block_1", "shelf_zone_0", "into"),
}


def plan_template(level: str, mode: str) -> list[Step]:
    """Plan with ``{obj}``/``{dest}`` placeholders (mode: into | onto)."""
    if level == "coarse":
        return [("pick_and_place", {"obj": "{obj}", "dest": "{dest}"})] if mode == "into" else \
            [("pick_and_stack", {"obj": "{obj}", "base": "{dest}"})]
    if level == "mid":
        last = ("place_in", {"obj": "{obj}", "dest": "{dest}"}) if mode == "into" else \
            ("stack_on", {"obj": "{obj}", "base": "{dest}"})
        return [("reach_above", {"obj": "{obj}"}), ("grasp", {"obj": "{obj}"}), ("lift", {"obj": "{obj}"}),
                ("carry_above", {"obj": "{obj}", "dest": "{dest}"}), last]
    if level == "fine":
        lower = ("lower_into", {"obj": "{obj}", "dest": "{dest}"}) if mode == "into" else \
            ("lower_onto", {"obj": "{obj}", "base": "{dest}"})
        return [("open_gripper", {}), ("align_over", {"obj": "{obj}"}), ("descend_to", {"obj": "{obj}"}),
                ("close_gripper", {"obj": "{obj}"}), ("raise_to", {"height": 0.18}),
                ("move_toward", {"dest": "{dest}", "step": 0.1}), lower, ("let_go", {"obj": "{obj}", "dest": "{dest}"})]
    raise KeyError(level)


def _fill(steps: Sequence[Step], obj: str, dest: str) -> list[Step]:
    sub = lambda v: v.replace("{obj}", obj).replace("{dest}", dest) if isinstance(v, str) else v  # noqa: E731
    return [(s, {k: sub(v) for k, v in p.items()}) for s, p in steps]


def plan_for(level: str, task: str) -> list[Step]:
    """Scripted plan (behaviour policy / greedy follow-up / MockPlanner script) for a counter task."""
    if level == "coarse" and task == "clear_counter":
        return [("clear_to", {"dest": "bin_0"})]
    obj, dest, mode = TASK_ARGS[task]
    return _fill(plan_template(level, mode), obj, dest)


def recovery_for(level: str, task: str, kind: str) -> list[Step]:
    """Recovery steps to run right after a disturbance of ``kind`` (then the plan resumes).
    Empty list = the plan itself recovers (greedy re-entry). Fine has no re-orientation
    primitive: a tip can only be escalated."""
    obj, dest, mode = TASK_ARGS[task] if task in TASK_ARGS else ("mug_0", "bin_0", "into")
    if level == "mid":
        table = {"slip": [("regrasp", {"obj": obj})], "tip": [("upright", {"obj": obj})],
                 "ee_bump": [("regrasp", {"obj": obj})], "push": [], "move_target": []}
    elif level == "coarse":
        table = {"slip": [("re_pick", {"obj": obj})], "tip": [("upright", {"obj": obj})],
                 "ee_bump": [("re_pick", {"obj": obj})], "push": [], "move_target": []}
    else:
        regrab = [("open_gripper", {}), ("align_over", {"obj": obj}), ("descend_to", {"obj": obj}),
                  ("close_gripper", {"obj": obj}), ("raise_to", {"height": 0.18})]
        table = {"slip": regrab, "ee_bump": regrab, "tip": [(SAFE_SKILL, {}), (ESCALATE_SKILL, {})],
                 "push": [], "move_target": []}
    return list(table.get(kind, []))


def recovery_union(level: str, task: str) -> list[Step]:
    out: list[Step] = []
    for k in ("slip", "tip", "ee_bump", "push", "move_target"):
        for s in recovery_for(level, task, k):
            if s not in out:
                out.append(s)
    if level == "mid":
        obj = TASK_ARGS.get(task, ("mug_0",))[0]
        out += [s for s in [("back_off", {"obj": obj})] if s not in out]
    if (SAFE_SKILL, {}) not in out:
        out.append((SAFE_SKILL, {}))
    return out


def plan_spec(level: str, tasks: Iterable[str] | None = None) -> dict[str, dict[str, list]]:
    """``configs/data.yaml``-style ``plans:`` block for a level (steps + recovery per task)."""
    out = {}
    for t in tasks or TASK_ARGS:
        if t not in TASK_ARGS:
            continue
        out[t] = {"steps": [[s, dict(p)] for s, p in plan_for(level, t)],
                  "recovery": [[s, dict(p)] for s, p in recovery_union(level, t)]}
    return out


# ------------------------------------------------------------------ greedy executor
def _check(expr: str, st, scene) -> np.ndarray:
    try:
        return check_batch(expr, st, scene)
    except (PredicateError, KeyError):
        return np.zeros(len(st.ee_pos), bool)


def choose_steps(lib: SkillLibrary, steps: Sequence[Step], st, scene) -> list[Step | None]:
    """Latest plan step whose precondition holds and done_when does not (privileged; same rule as
    cove.data.tasks.GreedyPlan)."""
    out: list[Step | None] = [None] * len(st.ee_pos)
    for s, p in steps:
        if s not in lib:
            continue
        c = lib.card(s)
        ok = _check(format_template(c.precondition, p), st, scene) & ~_check(format_template(c.done_when, p), st, scene)
        for e in np.nonzero(ok)[0]:
            out[e] = (s, p)
    return out


def execute_plan(sim: SimBackend, lib: SkillLibrary, steps: Sequence[Step], env_ids: Sequence[int],
                 success: str, perception: Any = None, max_chunks: int = 60, first: Sequence[Step] = ()) -> dict:
    """Run a plan greedily per env until ``success`` holds (chunk = one skill run to its done_when or
    max_steps). ``first`` steps are run once (in order) before the greedy loop (recovery)."""
    ids = np.asarray(list(env_ids), np.int64)
    scene = sim.scene_info()
    chunks: list[tuple[str, int]] = []
    n_chunks = np.zeros(len(ids), np.int64)
    for s, p in first:
        r = run_skill(sim, lib.make(s), ids, p, perception=None if lib.make(s).privileged else perception)
        chunks += [(s, int(k)) for k in r.steps]
        n_chunks += 1
    for _ in range(max_chunks):
        st = sim.state().select(ids)
        done = _check(success, st, scene)
        ch = choose_steps(lib, steps, st, scene)
        groups: dict[str, tuple[Step, list[int]]] = {}
        for r, (d, c) in enumerate(zip(done, ch)):
            if not d and c is not None:
                groups.setdefault(json.dumps(c, sort_keys=True), (c, []))[1].append(r)
        if not groups:
            break
        for (s, p), rows in groups.values():
            sk = lib.make(s)
            res = run_skill(sim, sk, ids[rows], p, perception=None if sk.privileged else perception)
            chunks += [(s, int(k)) for k in res.steps]
            n_chunks[rows] += 1
    ok = _check(success, sim.state().select(ids), scene)
    return {"success": ok, "n_chunks": n_chunks, "chunks": chunks,
            "steps": int(sum(k for _, k in chunks))}


def run_task(sim: SimBackend, level: str, task: str, env_ids: Sequence[int], privileged: bool = True,
             perception: Any = None, lib: SkillLibrary | None = None, **kw) -> dict:
    lib = lib or library_for(level, privileged)
    spec = sim.cfg.task(task) if hasattr(sim, "cfg") else None
    succ = spec.success if spec is not None else None
    return execute_plan(sim, lib, plan_for(level, task), env_ids, succ, perception=perception,
                        max_chunks=kw.pop("max_chunks", MAX_CHUNKS[level]), **kw)


MAX_CHUNKS = {"coarse": 6, "mid": 16, "fine": 80}


# ------------------------------------------------------------------ per-level valid-start cases
MUG, B0, B1, BIN, ZONE = "mug_0", "block_0", "block_1", "bin_0", "shelf_zone_0"
_G = [("grasp", {"obj": MUG})]
_GL = _G + [("lift", {"obj": MUG})]
LEVEL_CASES: dict[str, list[StartCase]] = {
    "mid": list(MID_CASES),
    "coarse": [
        StartCase("pick", {"obj": MUG}), StartCase("pick", {"obj": B0}),
        StartCase("pick_and_place", {"obj": MUG, "dest": BIN}),
        StartCase("pick_and_place", {"obj": B1, "dest": ZONE}),
        StartCase("pick_and_place", {"obj": MUG, "dest": BIN}, _GL),  # resumes from a held object
        StartCase("pick_and_stack", {"obj": B0, "base": B1}),
        StartCase("re_pick", {"obj": MUG}, _GL, Disturbance("slip", MUG), settle=30),
        StartCase("upright", {"obj": MUG}, [], Disturbance("tip", MUG), settle=5),
        StartCase("push_to", {"obj": B1, "dest": ZONE}),
        StartCase("clear_to", {"dest": BIN}),
        StartCase("retreat_and_hold", {}, _G), StartCase("escalate_replan", {}),
    ],
    "fine": [
        StartCase("open_gripper", {}, [("grasp", {"obj": B1}), ("release", {}), (SAFE_SKILL, {})]),
        StartCase("align_over", {"obj": MUG}), StartCase("align_over", {"obj": B1}),
        StartCase("descend_to", {"obj": MUG}, [("reach_above", {"obj": MUG, "height": 0.05})]),
        StartCase("descend_to", {"obj": B0}, [("reach_above", {"obj": B0, "height": 0.05})]),
        StartCase("close_gripper", {"obj": MUG}, [("reach_above", {"obj": MUG, "height": 0.05}),
                                                  ("descend_to", {"obj": MUG})]),
        StartCase("raise_to", {"height": 0.18}, [("grasp", {"obj": MUG})]),
        StartCase("move_toward", {"dest": BIN, "step": 0.1}, _GL),
        StartCase("lower_into", {"obj": MUG, "dest": BIN}, _GL + [("carry_above", {"obj": MUG, "dest": BIN})]),
        StartCase("lower_onto", {"obj": B0, "base": B1}, [("grasp", {"obj": B0}), ("lift", {"obj": B0}),
                                                          ("carry_above", {"obj": B0, "dest": B1})]),
        StartCase("let_go", {"obj": MUG, "dest": BIN}, _GL + [("place_in_hold", {"obj": MUG, "dest": BIN})]),
        StartCase("nudge_z", {"dir": "+z", "dist": 0.03}), StartCase("nudge_x", {"dir": "-x", "dist": 0.03}),
        StartCase("nudge_y", {"dir": "+y", "dist": 0.03}), StartCase("yaw_nudge", {"dir": "ccw"}),
        StartCase("retreat_and_hold", {}, _G), StartCase("escalate_replan", {}),
    ],
}


def _teacher() -> SkillLibrary:
    """Prefix library: mid skills + the fine primitives that prefixes use (privileged)."""
    lib = default_library(True)
    for n in ("descend_to",):
        cls = FINE_SKILLS[n]
        lib.admit(cls.CARD, lambda cls=cls: cls(privileged=True))
    from cove.skills.fine import LowerInto
    lib.admit(replace(LowerInto.CARD, name="place_in_hold"), lambda: LowerInto(True, card=replace(
        LowerInto.CARD, name="place_in_hold")))
    return lib


def prefix_library(level: str) -> SkillLibrary:
    """Privileged library holding the mid prefix skills used by LEVEL_CASES plus the level's own
    skills (same names -> the level's version). Used to build RL start banks per level."""
    lib = _teacher()
    lv = library_for(level, True)
    for c in lv.cards():
        if lv.spec(c.name) is not None:
            lib.admit_spec(lv.spec(c.name), lambda n=c.name: lv.make(n))
        else:
            lib.admit(c, lambda n=c.name: lv.make(n))
    return lib


# ------------------------------------------------------------------ stats
def level_stats(level: str, sim: SimBackend | None = None, num_envs: int = 12, seed: int = 9000,
                noisy: bool = True, delta: bool = True, delta_cases: int | None = None,
                tasks: Sequence[str] = ("put_mug_in_bin", "stack_blocks")) -> dict[str, Any]:
    """Descriptive stats of a level's library on the counter scene (MockSim numbers: mock-only)."""
    from cove.envs.mock import MockSim
    from cove.planner.candidates import enumerate_candidates, vocab_from_scene
    from cove.skills.admit import AdmissionConfig, effect_vectors, groundings, paired_energy_distance

    sim = sim or MockSim(num_envs, seeds=range(num_envs))
    scene = sim.scene_info()
    lib_p, lib_n = library_for(level, True), library_for(level, False)
    teacher = _teacher()
    cards = lib_p.cards()
    cs = enumerate_candidates(cards, vocab_from_scene(scene), max_candidates=100000)
    cs_trained = enumerate_candidates(cards, vocab_from_scene(scene), max_candidates=100000, include_held_out=False)
    per_skill: dict[str, dict[str, Any]] = {}
    durations: list[int] = []
    effects: dict[str, tuple] = {}
    for ci, case in enumerate(LEVEL_CASES[level]):
        row: dict[str, Any] = {}
        for tag, lib in (("priv", lib_p), ("noisy", lib_n)) if noisy else (("priv", lib_p),):
            out = evaluate_case(sim, case, lib, teacher, seed0=seed)
            row[tag] = out["success"]
            if tag == "priv":
                r: SkillRunResult = out["result"]
                durations += [int(s) for s in r.steps]
                row["steps_mean"] = float(np.mean(r.steps))
                row["pre"] = out["precondition_rate"]
        per_skill.setdefault(case.skill, {"cases": []})["cases"].append({"case": case.name, **row})
    for k, v in per_skill.items():
        cs_ = v["cases"]
        for tag in ("priv", "noisy"):
            vals = [c[tag] for c in cs_ if tag in c and np.isfinite(c[tag])]
            v[tag] = float(np.mean(vals)) if vals else float("nan")
        v["steps_mean"] = float(np.mean([c["steps_mean"] for c in cs_]))
        v["max_steps"] = lib_p.card(k).max_steps
    d = np.asarray(durations, float)
    out: dict[str, Any] = {
        "level": level, "n_skills": len(cards), "n_held_out": sum(c.held_out for c in cards),
        "n_candidates": len(cs.candidates), "n_candidates_trainable": len(cs_trained.candidates),
        "dur_steps": {"mean": float(d.mean()), "p10": float(np.percentile(d, 10)), "p90": float(np.percentile(d, 90))},
        "dur_ticks": {"mean": float(d.mean() / ARBITER_EVERY), "p10": float(np.percentile(d, 10) / ARBITER_EVERY),
                      "p90": float(np.percentile(d, 90) / ARBITER_EVERY)},
        "max_steps": {c.name: c.max_steps for c in cards},
        "per_skill": per_skill,
    }
    # plan lengths
    plans = {}
    for t in tasks:
        sim.reset(list(range(seed, seed + sim.num_envs)))
        res = execute_plan(sim, lib_p, plan_for(level, t), range(sim.num_envs), sim.cfg.task(t).success,
                           max_chunks=MAX_CHUNKS[level])
        plans[t] = {"plan_len": len(plan_for(level, t)), "success": float(res["success"].mean()),
                    "chunks_mean": float(res["n_chunks"].mean()), "steps_per_env": res["steps"] / sim.num_envs}
    out["plans"] = plans
    if delta:
        cfg = AdmissionConfig()
        cases = [c for c in LEVEL_CASES[level] if c.skill not in (ESCALATE_SKILL,)]
        cases = cases[:delta_cases] if delta_cases else cases
        names = sorted({c.name for c in cards} - {ESCALATE_SKILL})
        dmin: dict[tuple[str, str], float] = {}
        for case in cases:
            from cove.skills.evaluate import prepare
            ids = list(range(sim.num_envs))
            prepare(sim, case, teacher, ids, [seed + 50 + k for k in ids])
            snaps = [sim.snapshot(e) for e in ids]
            eff = {}
            for name in names:
                card = lib_p.card(name)
                gs = [case.params] if name == case.skill else groundings(card, case.params, scene, 2)
                best = []
                for g in gs:
                    for e, sn in enumerate(snaps):
                        sim.restore(sn, [e])
                    st0 = sim.state()
                    try:
                        run_skill(sim, lib_p.make(name), ids, g)
                    except (KeyError, ValueError):
                        continue
                    best.append(effect_vectors(st0, sim.state(), scene))
                eff[name] = best
            sidx = np.arange(len(ids))
            mine = eff[case.skill][0]
            for name in names:
                if name == case.skill or not eff[name]:
                    continue
                dd = min(paired_energy_distance(mine, sidx, e2, sidx) for e2 in eff[name])
                key = tuple(sorted((case.skill, name)))
                dmin[key] = min(dmin.get(key, np.inf), dd)
        below = [k for k, v in dmin.items() if v < cfg.delta]
        out["distinguishability"] = {"delta": cfg.delta, "pairs": len(dmin), "below_delta": len(below),
                                     "frac_below": len(below) / max(len(dmin), 1),
                                     "closest": sorted(((round(v, 3), *k) for k, v in dmin.items()))[:8]}
    return out


def format_stats(s: dict[str, Any]) -> str:
    lines = [f"== level {s['level']} (MockSim, mock-only numbers) ==",
             f"skills {s['n_skills']} (held out {s['n_held_out']}), grounded candidates {s['n_candidates']} "
             f"(trainable {s['n_candidates_trainable']})",
             "chunk steps mean/p10/p90 {mean:.0f}/{p10:.0f}/{p90:.0f}".format(**s["dur_steps"]) +
             "  ticks {mean:.1f}/{p10:.1f}/{p90:.1f}".format(**s["dur_ticks"])]
    for k, v in sorted(s["per_skill"].items()):
        lines.append(f"  {k:18s} priv {v['priv']:.2f}  noisy {v.get('noisy', float('nan')):.2f}  "
                     f"steps {v['steps_mean']:6.1f} / max {v['max_steps']}")
    for t, p in s["plans"].items():
        lines.append(f"  plan {t:16s} len {p['plan_len']}  success {p['success']:.2f}  chunks {p['chunks_mean']:.1f}"
                     f"  steps/env {p['steps_per_env']:.0f}")
    if "distinguishability" in s:
        d = s["distinguishability"]
        lines.append(f"  pairs below delta={d['delta']}: {d['below_delta']}/{d['pairs']} ({d['frac_below']:.2f}); "
                     f"closest {d['closest'][:4]}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--num_envs", type=int, default=12)
    ap.add_argument("--no_delta", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    allst = []
    for lv in a.levels.split(","):
        s = level_stats(lv, num_envs=a.num_envs, delta=not a.no_delta)
        allst.append(s)
        print(format_stats(s), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(allst, f, indent=1, default=float)


if __name__ == "__main__":
    main()
