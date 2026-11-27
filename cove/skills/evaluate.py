"""Per-skill success rates of the scripted library in MockSim from valid start states.

Start states are produced by running scripted prefixes (privileged) and optional disturbances,
so each skill is tested from states its precondition admits. Used by tests and by
``python -m cove.skills.evaluate`` (prints a table). MockSim numbers are never reported as
results (DECISIONS.md #3); they only validate the controllers.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from cove.core.predicates import check_batch, format_template
from cove.core.types import Disturbance, SimBackend
from cove.skills.library import SkillLibrary
from cove.skills.runner import run_skill


@dataclass
class StartCase:
    skill: str
    params: dict[str, Any]
    prefix: list[tuple[str, dict[str, Any]]] = field(default_factory=list)  # privileged scripted chunks
    disturb: Disturbance | None = None
    settle: int = 0  # idle steps after the disturbance

    @property
    def name(self) -> str:
        tag = "+".join([p for p, _ in self.prefix] + ([self.disturb.kind] if self.disturb else []))
        objs = ",".join(str(v) for v in self.params.values() if isinstance(v, str))
        return f"{self.skill}({objs})<-{tag or 'reset'}"


MUG, B0, B1, BIN = "mug_0", "block_0", "block_1", "bin_0"
CASES: list[StartCase] = [
    StartCase("reach_above", {"obj": MUG}),
    StartCase("reach_above", {"obj": B1}),
    StartCase("grasp", {"obj": MUG}),
    StartCase("grasp", {"obj": B0}, [("reach_above", {"obj": B0})]),
    StartCase("lift", {"obj": MUG}, [("grasp", {"obj": MUG})]),
    StartCase("carry_above", {"obj": MUG, "dest": BIN}, [("grasp", {"obj": MUG}), ("lift", {"obj": MUG})]),
    StartCase("place_in", {"obj": MUG, "dest": BIN}, [("grasp", {"obj": MUG}), ("lift", {"obj": MUG}),
                                                     ("carry_above", {"obj": MUG, "dest": BIN})]),
    StartCase("place_in", {"obj": B1, "dest": "shelf_zone_0"}, [("grasp", {"obj": B1})]),
    StartCase("stack_on", {"obj": B0, "base": B1}, [("grasp", {"obj": B0}), ("lift", {"obj": B0})]),
    StartCase("release", {}, [("grasp", {"obj": B1})]),
    StartCase("regrasp", {"obj": MUG}, [("grasp", {"obj": MUG}), ("lift", {"obj": MUG})],
              Disturbance("slip", MUG), settle=30),
    StartCase("regrasp", {"obj": B0}, [("grasp", {"obj": B0})], Disturbance("push", B0, 1.0), settle=5),
    StartCase("upright", {"obj": MUG}, [], Disturbance("tip", MUG), settle=5),
    StartCase("back_off", {"obj": B1}, [("grasp", {"obj": B1}), ("release", {})]),
    StartCase("push_to", {"obj": B1, "dest": "shelf_zone_0"}),
    StartCase("retreat_and_hold", {}, [("grasp", {"obj": MUG})]),
    StartCase("retreat_and_hold", {}, [("reach_above", {"obj": B1, "height": 0.05})]),
    StartCase("escalate_replan", {}),
]


def prepare(sim: SimBackend, case: StartCase, teacher: SkillLibrary, env_ids, seeds) -> None:
    """Reset ``env_ids`` with ``seeds`` and drive them to the case's start state (privileged)."""
    sim.reset(list(seeds), env_ids=list(env_ids))
    for name, p in case.prefix:
        sk = teacher.make(name)
        # teacher helpers with done_when ``false`` (levels._teacher: hover_above, close_hand) run until
        # their own phase machine finishes
        run_skill(sim, sk, env_ids, p, stop_on_skill_end=sk.card.done_when.strip() == "false")
    if case.disturb is not None:
        sim.disturb(case.disturb, list(env_ids))
        idle = np.zeros((sim.num_envs, 7))
        idle[:, 6] = np.clip(2 * sim.state().gripper_width / 0.08 - 1.002, -1, 1)
        for _ in range(case.settle):
            sim.step(idle)


def evaluate_case(sim: SimBackend, case: StartCase, lib: SkillLibrary, teacher: SkillLibrary,
                  seed0: int = 0, perception_factory: Callable[[SimBackend, list[int]], Any] | None = None) -> dict:
    B = sim.num_envs
    ids = list(range(B))
    seeds = [seed0 + k for k in ids]
    prepare(sim, case, teacher, ids, seeds)
    sk = lib.make(case.skill)
    per = None
    if not sk.privileged:
        if perception_factory is None:
            from cove.envs.perception import PerceptionModel
            per = PerceptionModel(B, len(sim.scene_info().objects), seeds=seeds)
        else:
            per = perception_factory(sim, seeds)
    pre = check_batch(format_template(sk.card.precondition, case.params), sim.state(), sim.scene_info())
    r = run_skill(sim, sk, ids, case.params, perception=per)
    fin = np.asarray(sk.finished(ids), bool) if hasattr(sk, "finished") else np.zeros(B, bool)
    return {"case": case.name, "skill": case.skill, "precondition_rate": float(pre.mean()),
            "finished_rate": float((fin | r.success)[pre].mean()) if pre.any() else float("nan"),
            "success": float(r.success[pre].mean()) if pre.any() else float("nan"),
            "steps": float(r.steps[pre].mean()) if pre.any() else float("nan"),
            "competence_success": float(r.competence_last[r.success].mean()) if r.success.any() else float("nan"),
            "competence_failure": float(r.competence_last[~r.success].mean()) if (~r.success).any() else float("nan"),
            "result": r}


def _make_sim(backend: str, num_envs: int):
    """One sim for the whole run (Isaac: one Kit app per process; cases re-``reset`` it)."""
    if backend == "mock":
        from cove.envs.mock import MockSim

        return MockSim(num_envs, seeds=range(num_envs))
    if backend == "isaac":  # REMOTE 5090 ONLY
        from cove.envs.isaac import IsaacSim, IsaacSimCfg
        from cove.envs.scenes import get_scene

        return IsaacSim(get_scene("counter"), num_envs=num_envs, cfg=IsaacSimCfg(cameras=False))
    raise ValueError(backend)


def evaluate_task(sim: SimBackend, task: str, privileged: bool, seed0: int, perception_factory=None) -> dict:
    """Chained task with the mid library: (a) the fixed plan run once in order, (b) the greedy
    plan executor (``levels.execute_plan``: re-chooses the first admissible step until success)."""
    from cove.envs.perception import PerceptionModel
    from cove.envs.scenes import get_scene
    from cove.skills.defaults import default_library
    from cove.skills.levels import execute_plan, plan_for
    from cove.skills.runner import run_chain

    B = sim.num_envs
    ids = list(range(B))
    succ = get_scene("counter").task(task).success
    lib = default_library(privileged)
    plan = plan_for("mid", task)
    out = {"task": task, "privileged": privileged}
    for mode in ("chain", "greedy"):
        seeds = [seed0 + k for k in ids]
        sim.reset(seeds)
        per = None if privileged else (perception_factory(sim, seeds) if perception_factory else
                                       PerceptionModel(B, len(sim.scene_info().objects), seeds=seeds))
        if mode == "chain":
            rs = run_chain(sim, lib, plan, ids, privileged=privileged, perception=per)
            ok = check_batch(succ, sim.state(), sim.scene_info())
            out["chain_success"] = float(ok.mean())
            out["chain_chunk_success"] = {f"{k}:{n}": float(r.success.mean()) for k, ((n, _), r) in enumerate(zip(plan, rs))}
        else:
            r = execute_plan(sim, lib, plan, ids, succ, perception=per, max_chunks=12)
            out["greedy_success"] = float(np.mean(r["success"]))
            out["greedy_mean_chunks"] = float(np.mean(r["n_chunks"]))
    return out


def main(argv=None) -> None:
    from cove.skills.defaults import default_library

    ap = argparse.ArgumentParser()
    ap.add_argument("--num_envs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--skill", default=None)
    ap.add_argument("--backend", choices=["mock", "isaac"], default="mock",
                    help="isaac: REMOTE 5090 only (cameras off). Mock numbers are never reported.")
    ap.add_argument("--modes", nargs="*", default=["priv", "noisy"], choices=["priv", "noisy"])
    ap.add_argument("--tasks", nargs="*", default=[], help="also run chained tasks, e.g. put_mug_in_bin")
    ap.add_argument("--no_cases", action="store_true")
    ap.add_argument("--json", default=None, help="write all rows here")
    a = ap.parse_args(argv)
    teacher = default_library(True)
    sim = _make_sim(a.backend, a.num_envs) if a.backend == "isaac" else None
    rows, tasks = [], []
    try:
        print(f"{'case':58s} {'priv':>6s} {'noisy':>6s} {'steps':>6s} {'pre':>5s}", flush=True)
        for case in [] if a.no_cases else CASES:
            if a.skill and case.skill != a.skill:
                continue
            out = {}
            for mode in a.modes:
                s = sim or _make_sim(a.backend, a.num_envs)
                out[mode] = evaluate_case(s, case, default_library(mode == "priv"), teacher, seed0=a.seed)
            f = lambda m, k: out[m][k] if m in out else float("nan")  # noqa: E731
            print(f"{case.name:58s} {f('priv', 'success'):6.2f} {f('noisy', 'success'):6.2f} "
                  f"{f(a.modes[-1], 'steps'):6.0f} {f(a.modes[0], 'precondition_rate'):5.2f}", flush=True)
            rows.append({"case": case.name, **{f"{m}_{k}": out[m][k] for m in out
                                               for k in ("success", "steps", "precondition_rate",
                                                         "competence_success", "competence_failure")},
                         **{f"{m}_reasons": _reasons(out[m]["result"]) for m in out}})
        for task in a.tasks:
            for mode in a.modes:
                s = sim or _make_sim(a.backend, a.num_envs)
                r = evaluate_task(s, task, mode == "priv", a.seed)
                print("TASK", r, flush=True)
                tasks.append(r)
    except BaseException:  # noqa: BLE001 - print before a possible hard exit below
        import traceback

        traceback.print_exc()
        raise
    finally:
        if a.json:
            import json
            from pathlib import Path

            Path(a.json).parent.mkdir(parents=True, exist_ok=True)
            Path(a.json).write_text(json.dumps({"backend": a.backend, "num_envs": a.num_envs, "seed": a.seed,
                                                "cases": rows, "tasks": tasks}, indent=1, default=float))
        if a.backend == "isaac":
            from cove.envs.isaac import hard_exit

            hard_exit(0)  # Kit hangs on graceful shutdown


def _reasons(r) -> dict:
    out: dict = {}
    for x in r.terminated_reason:
        out[x] = out.get(x, 0) + 1
    return out


if __name__ == "__main__":
    main()
