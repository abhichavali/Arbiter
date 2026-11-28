"""Skill-level diagnosis of mug_on_plate and tip recovery on Isaac (mid library, scripted plans).

Env slot 0 idles (known Isaac bug); stats over slots 1..N. Validation-range seeds only.
Usage: $COVE_PY diag_tip.py --n 32 --seed 1700000 --conds plate_none,plate_tip_up,plate_tip_plan,bin_tip_up --json out.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from cove.core.types import Disturbance
from cove.skills.levels import (_check, _perception, execute_plan, library_for, plan_for, task_success)
from cove.skills.runner import run_skill

MUG = "mug_0"


def preds(sim, ids, extra=()):
    st, sc = sim.state().select(ids), sim.scene_info()
    out = {}
    for e in (f"upright({MUG})", f"tipped({MUG})", f"holding({MUG})", f"on({MUG},plate_0)",
              f"in({MUG},bin_0)") + tuple(extra):
        out[e] = float(_check(e, st, sc).mean())
    j = sc.index(MUG)
    out["mug_z"] = float(st.obj_pos[:, j, 2].mean())
    out["off_counter"] = float((st.obj_pos[:, j, 2] < sc.table_z - 0.05).mean())
    return out, st.obj_pos[:, j].copy()


def settle(sim, n=10):
    idle = np.zeros((sim.num_envs, 7))
    for _ in range(n):
        idle[:, 6] = np.clip(2 * sim.state().gripper_width / 0.08 - 1.002, -1, 1)
        sim.step(idle)


def run(sim, cond, priv, seed, ids, log):
    B = sim.num_envs
    seeds = [seed + k for k in range(B)]
    sim.reset(seeds)
    settle(sim, 5)
    task = "put_mug_in_bin" if cond.startswith("bin") else "mug_on_plate"
    lib = library_for("mid", priv)
    per = None if priv else _perception(sim, seeds)
    rec = {"cond": cond, "priv": priv, "n": len(ids), "task": task}
    p0, pos0 = preds(sim, ids)
    first = []
    if "tip" in cond:
        sim.disturb(Disturbance("tip", MUG, 1.0), ids)
        settle(sim, 10)
        rec["after_tip"], pos1 = preds(sim, ids)
        rec["after_tip"]["roll_xy_m"] = float(np.linalg.norm(pos1[:, :2] - pos0[:, :2], axis=1).mean())
        if cond.endswith("_up"):
            sk = lib.make("upright")
            r = run_skill(sim, sk, ids, {"obj": MUG}, perception=None if sk.privileged else per)
            reasons = {x: int(sum(1 for y in r.terminated_reason if y == x)) for x in set(r.terminated_reason)}
            rec["after_upright"], pos2 = preds(sim, ids)
            rec["after_upright"].update({"done": float(np.mean(r.success)), "steps": float(np.mean(r.steps)),
                                         "reasons": reasons,
                                         "drift_xy_m": float(np.linalg.norm(pos2[:, :2] - pos1[:, :2], axis=1).mean())})
            if hasattr(sk, "phase"):
                ph = sk.phase(list(ids))
                rec["after_upright"]["final_phase_hist"] = {int(k): int(v) for k, v in zip(*np.unique(ph, return_counts=True))}
    res = execute_plan(sim, lib, plan_for("mid", task), ids, task_success(sim, task), perception=per, max_chunks=16)
    hist = {}
    for s, _ in res["chunks"]:
        hist[s] = hist.get(s, 0) + 1
    rec["success"] = float(np.mean(res["success"]))
    rec["success_per_env"] = [bool(x) for x in res["success"]]
    rec["chunks_mean"] = float(np.mean(res["n_chunks"]))
    rec["chunk_hist"] = hist
    rec["final"], _ = preds(sim, ids, extra=(f"near({MUG},plate_0,0.12)",))
    log(f"[{cond} {'priv' if priv else 'noisy'}] success {rec['success']:.2f} n={len(ids)} "
        f"tip={rec.get('after_tip')} up={rec.get('after_upright')} final={rec['final']} chunks={hist}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1700000)
    ap.add_argument("--conds", default="plate_none,plate_tip_up,plate_tip_plan,bin_tip_up")
    ap.add_argument("--modes", default="noisy,priv")
    ap.add_argument("--json", default=None)
    ap.add_argument("--backend", default="isaac")
    a = ap.parse_args()
    if a.backend == "mock":
        from cove.envs.mock import MockSim
        sim = MockSim(a.n + 1, seeds=range(a.n + 1))
        hard_exit = lambda c: None  # noqa: E731
    else:
        from cove.envs.isaac import IsaacSim, IsaacSimCfg, hard_exit
        from cove.envs.scenes import get_scene
        sim = IsaacSim(get_scene("counter"), num_envs=a.n + 1, cfg=IsaacSimCfg(cameras=False))
    ids = list(range(1, a.n + 1))
    pr = lambda m: print(m, flush=True)  # noqa: E731
    out = []
    t0 = time.time()
    try:
        for ci, cond in enumerate(a.conds.split(",")):
            for mode in a.modes.split(","):
                out.append(run(sim, cond, mode == "priv", a.seed + 1000 * ci, ids, pr))
                if a.json:
                    open(a.json, "w").write(json.dumps(out, indent=1))
        pr(f"done in {time.time() - t0:.0f}s")
    except BaseException:
        import traceback
        traceback.print_exc()
    finally:
        if a.json:
            open(a.json, "w").write(json.dumps(out, indent=1))
        hard_exit(0)


if __name__ == "__main__":
    main()
