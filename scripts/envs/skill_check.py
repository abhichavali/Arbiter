"""Per-skill success check of the round-two library on a new environment / robot (remote Isaac only).

Cases are built from the environment's task plans (configs/<env>/data.yaml): for each task's object / destination,
reach_above, grasp, lift, carry_above, the final place (place_in / stack_on), release, regrasp after a slip,
regrasp after a push, upright after a tip (orientable objects only), back_off, retreat_and_hold; then every task
chained with the greedy plan executor. Start states come from privileged scripted prefixes (cove.skills.evaluate);
the evaluated skills are the noisy-state students (privileged_skills false, as in evaluation) unless --priv.

    python scripts/envs/skill_check.py --env env2 --num_envs 33 --seed 11500000 --json /workspace/runs/envs/skills/env2.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def cases_for(dc) -> list:
    from cove.core.types import Disturbance
    from cove.data.tasks import ORIENTABLE_CATEGORIES
    from cove.envs.scenes import get_scene
    from cove.skills.evaluate import StartCase

    sc = get_scene(dc.collect.scene)
    out = []
    for task in dc.collect.tasks:
        steps = dc.plans[task].steps
        obj = steps[0][1]["obj"]
        fin, fp = steps[-1]
        dk = "base" if fin == "stack_on" else "dest"
        dest = fp[dk]
        g = [("grasp", {"obj": obj})]
        gl = g + [("lift", {"obj": obj})]
        out += [
            StartCase("reach_above", {"obj": obj}),
            StartCase("grasp", {"obj": obj}),
            StartCase("lift", {"obj": obj}, g),
            StartCase("carry_above", {"obj": obj, "dest": dest}, gl),
            StartCase(fin, {"obj": obj, dk: dest}, gl + [("carry_above", {"obj": obj, "dest": dest})]),
            StartCase("release", {}, g),
            StartCase("regrasp", {"obj": obj}, gl, Disturbance("slip", obj), settle=30),
            StartCase("regrasp", {"obj": obj}, g, Disturbance("push", obj, 1.0), settle=5),
            StartCase("back_off", {"obj": obj}, g + [("release", {})]),
            StartCase("retreat_and_hold", {}, g),
        ]
        if sc.spec(obj).category in ORIENTABLE_CATEGORIES:
            out.append(StartCase("upright", {"obj": obj}, [], Disturbance("tip", obj), settle=5))
    seen, uniq = set(), []
    for c in out:
        if c.name not in seen:
            seen.add(c.name)
            uniq.append(c)
    return uniq


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--num_envs", type=int, default=33)
    ap.add_argument("--seed", type=int, default=None, help="default: val seed base + 500000")
    ap.add_argument("--priv", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="skill names to run")
    ap.add_argument("--no-tasks", action="store_true")
    ap.add_argument("--json", required=True)
    a = ap.parse_args(argv)
    from cove.data.cli import load_library
    from cove.data.config import load_config
    from cove.envs.isaac import IsaacSim, IsaacSimCfg, hard_exit
    from cove.envs.perception import PerceptionModel
    from cove.envs.scenes import get_scene
    from cove.skills.evaluate import evaluate_case, _reasons
    from cove.skills.levels import execute_plan

    dc = load_config(f"configs/{a.env}/data.yaml")
    seed = a.seed if a.seed is not None else dc.collect.seed_base["val"] + 500_000
    sc = get_scene(dc.collect.scene)
    B = a.num_envs
    sim = IsaacSim(sc, num_envs=B, cfg=IsaacSimCfg(cameras=False))
    print("home calibration residual (m, rad):", getattr(sim, "home_calib_residual", None), flush=True)
    teacher = load_library(dc.library, True)
    lib = load_library(dc.library, a.priv)
    rows = []
    out = {"env": a.env, "scene": sc.name, "robot": getattr(sc, "robot", "franka"), "num_envs": B, "seed": seed,
           "privileged_skills": a.priv, "rows": rows, "tasks": []}
    t0 = time.time()
    try:
        for case in cases_for(dc):
            if a.only and case.skill not in a.only:
                continue
            r = evaluate_case(sim, case, lib, teacher, seed0=seed)
            row = {k: r[k] for k in ("case", "skill", "precondition_rate", "success", "steps")}
            row["reasons"] = _reasons(r["result"])
            rows.append(row)
            print(f"{case.name:62s} succ {r['success']:.2f} pre {r['precondition_rate']:.2f} steps {r['steps']:.0f}"
                  f"  {row['reasons']}", flush=True)
        if not a.no_tasks:
            ids = list(range(B))
            for task in dc.collect.tasks:
                seeds = [seed + 1000 + k for k in ids]
                sim.reset(seeds)
                per = None if a.priv else PerceptionModel(B, len(sim.scene_info().objects), seeds=seeds)
                plan = [tuple(s) for s in dc.plans[task].steps]
                res = execute_plan(sim, lib, plan, ids, sc.task(task).success, perception=per, max_chunks=12)
                tr = {"task": task, "greedy_success": float(np.mean(res["success"])),
                      "mean_chunks": float(np.mean(res["n_chunks"]))}
                out["tasks"].append(tr)
                print("TASK", tr, flush=True)
    finally:
        out["wall_s"] = time.time() - t0
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1, default=str))
        print("wrote", a.json, flush=True)
        hard_exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
