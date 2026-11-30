"""Trace one skill on a new robot (remote Isaac): phase, TCP, object, opening, command, latch every k steps.

    python scripts/envs/grasp_diag.py --env env2 --obj can_0 --skill grasp --n 4 --steps 260
"""
from __future__ import annotations

import argparse
import sys

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--obj", required=True)
    ap.add_argument("--skill", default="grasp")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11600000)
    ap.add_argument("--then", default=None, help="second skill after the first (e.g. lift)")
    a = ap.parse_args(argv)
    from cove.core.predicates import check_batch, format_template
    from cove.data.cli import load_library
    from cove.data.config import load_config
    from cove.envs.isaac import IsaacSim, IsaacSimCfg, hard_exit
    from cove.envs.scenes import get_scene

    dc = load_config(f"configs/{a.env}/data.yaml")
    sc = get_scene(dc.collect.scene)
    B = a.n + 1
    sim = IsaacSim(sc, num_envs=B, cfg=IsaacSimCfg(cameras=False))
    print("home residual", sim.home_calib_residual, flush=True)
    lib = load_library(dc.library, True)
    info = sim.scene_info()
    j = info.index(a.obj)
    sim.reset([a.seed + k for k in range(B)])
    ids = list(range(1, B))
    for name in [a.skill] + ([a.then] if a.then else []):
        sk = lib.make(name)
        sk.begin(ids, [{"obj": a.obj}] * len(ids), info)
        done = format_template(sk.card.done_when, {"obj": a.obj})
        for t in range(a.steps):
            st = sim.state()
            act = np.zeros((B, 7))
            act[:, 6] = 1.0
            act[1:] = sk.act(ids, st.select(np.array(ids)))
            if t % a.every == 0:
                ok = check_batch(done, st, info)
                ph = sk.phase(ids)
                for r, e in enumerate(ids):
                    lat = bool(sim._latch[e]) if hasattr(sim, "_latch") else None
                    print(f"{name} t{t:3d} e{e} ph{ph[r]:3d} ee {np.round(st.ee_pos[e] - [0, 0, sc.table_z], 3)} "
                          f"obj {np.round(st.obj_pos[e, j] - [0, 0, sc.table_z], 3)} w {st.gripper_width[e]:.4f} "
                          f"cmd {act[e, 6]:+.2f} latch {lat} done {bool(ok[e])}", flush=True)
            sim.step(act)
    hard_exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
