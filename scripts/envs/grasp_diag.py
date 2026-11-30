"""Trace one skill on a new robot (remote Isaac): phase, TCP, object, opening, command, latch every k steps.

    python scripts/envs/grasp_diag.py --env env2 --obj can_0 --skill grasp --n 4 --steps 260
"""
from __future__ import annotations

import argparse
import sys

import numpy as np


def _shots(sim, st, j, out, tag, at_ee=False):
    from pathlib import Path

    from PIL import Image

    from cove.envs.isaac_scene import look_at_quat_world

    B = sim.num_envs
    tgt = st.ee_pos[1] if at_ee else st.obj_pos[1, j]
    ims = []
    for off in ((0.0, -0.30, 0.0), (0.30, 0.0, 0.0)):
        eye = tgt + np.asarray(off)
        q = look_at_quat_world(eye, tgt)
        sim.set_camera_local_poses("left", np.tile(eye, (B, 1)), np.tile(q, (B, 1)), np.arange(B))
        ims.append(sim.render().head_left[1])
    Path(out).mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(ims, 1)).save(f"{out}/{tag}.png")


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
    ap.add_argument("--simcfg", nargs="*", default=[], help="IsaacSimCfg overrides key=value (python literal)")
    ap.add_argument("--hold-close", action="store_true", help="instead of skills: hold position, close gripper")
    ap.add_argument("--shots", default=None, help="dir: save close-up side/front frames of env 1 every --every steps")
    a = ap.parse_args(argv)
    from cove.core.predicates import check_batch, format_template
    from cove.data.cli import load_library
    from cove.data.config import load_config
    from cove.envs.isaac import IsaacSim, IsaacSimCfg, hard_exit
    from cove.envs.scenes import get_scene

    dc = load_config(f"configs/{a.env}/data.yaml")
    sc = get_scene(dc.collect.scene)
    B = a.n + 1
    if a.shots:
        from cove.data.backends import make_sim

        sim = make_sim("isaac", B, sc.name, render_hw=(384, 384))
    else:
        import ast

        kw = {k: ast.literal_eval(v) for k, v in (x.split("=", 1) for x in a.simcfg)}
        sim = IsaacSim(sc, num_envs=B, cfg=IsaacSimCfg(cameras=False, **kw))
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
            if a.hold_close:
                act[:, :6] = 0.0
                act[:, 6] = 1.0 if t < 20 else -1.0
            if t % a.every == 0:
                ok = check_batch(done, st, info)
                ph = sk.phase(ids)
                if a.shots:
                    _shots(sim, st, j, a.shots, f"{name}_t{t:03d}", at_ee=a.hold_close)
                for r, e in enumerate(ids):
                    lat = bool(sim._latch[e]) if hasattr(sim, "_latch") else None
                    print(f"{name} t{t:3d} e{e} ph{ph[r]:3d} ee {np.round(st.ee_pos[e] - [0, 0, sc.table_z], 3)} "
                          f"obj {np.round(st.obj_pos[e, j] - [0, 0, sc.table_z], 3)} w {st.gripper_width[e]:.4f} "
                          f"cmd {act[e, 6]:+.2f} latch {lat} done {bool(ok[e])} "
                          f"ikdes {np.round(sim._ik.ee_pos_des[e].cpu().numpy() - [0, 0, 0], 3)} "
                          f"q {np.round(sim.robot.data.joint_pos[e, :12].cpu().numpy(), 2)}", flush=True)
            sim.step(act)
    hard_exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
