"""Grasp-and-hold probe for a new robot (remote Isaac; go/no-go before a full port).

Per object (every graspable movable of the scene, or --objs): N envs from fresh layouts; scripted (privileged)
reach_above -> grasp -> lift (to 10 cm), then hold 2 s (100 control steps) while the TCP is shaken (+-1.5 cm in x/y
at 1 Hz, +-1 cm in z at 2 Hz). Pass = holding(obj) & lifted(obj, 0.05) at the end. Also reports grasp/lift success.
No kinematic finger writes or attachments: the gripper is driven only through the 7-D action.

    python scripts/envs/grasp_probe.py --scene pantry --n 16 --json /workspace/runs/envs/probe/jaco2_grasp.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--robot", default=None, help="override the scene's robot (cove/envs/robots.py name)")
    ap.add_argument("--base", type=float, nargs=3, default=None, help="probe only: override RobotSpec.base_pos")
    ap.add_argument("--pitch", type=float, default=None, help="probe only: override RobotSpec.approach_pitch_deg")
    ap.add_argument("--seed-joints", default=None, help="probe only: override RobotSpec.seed_joint_pos, name=val,...")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--objs", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=9_000_000)
    ap.add_argument("--json", required=True)
    ap.add_argument("--library", default="cove.skills.round2_library:library_upright_trained")
    a = ap.parse_args(argv)
    from cove.core.predicates import check_batch
    from cove.data.cli import load_library
    from cove.envs.isaac import IsaacSim, IsaacSimCfg, hard_exit
    from cove.envs.scenes import get_scene
    from cove.skills.runner import run_skill

    sc = get_scene(a.scene)
    if a.robot:
        import dataclasses

        sc = dataclasses.replace(sc, robot=a.robot)
    if a.base or a.seed_joints or a.pitch is not None:
        import dataclasses as _dc

        from cove.envs import robots as _r

        rs = _r.ROBOTS[sc.robot]
        kw = {}
        if a.base:
            kw["base_pos"] = tuple(a.base)
        if a.pitch is not None:
            kw["approach_pitch_deg"] = a.pitch
        if a.seed_joints:
            kw["seed_joint_pos"] = {k: float(v) for k, v in (x.split("=") for x in a.seed_joints.split(","))}
        _r.ROBOTS[sc.robot] = _dc.replace(rs, **kw)
        print("probe override", kw, flush=True)
    objs = a.objs or [o.name for o in sc.objects if o.graspable and not o.static and o.present_prob >= 1.0]
    B = a.n + 1  # slot 0 idle
    sim = IsaacSim(sc, num_envs=B, cfg=IsaacSimCfg(cameras=False))
    print("home residual", sim.home_calib_residual, flush=True)
    lib = load_library(a.library, True)
    info = sim.scene_info()
    ids = list(range(1, B))
    out = {"scene": a.scene, "robot": getattr(sc, "robot", "franka"), "n": a.n, "objects": {}}
    for k, obj in enumerate(objs):
        sim.reset([a.seed + 100 * k + e for e in range(B)])
        # stop_on_done=False: every env keeps executing its own skill (and gripper command) to the step limit, so an
        # env that finishes early is never handed the runner's idle action (which only re-commands the current
        # opening); success = done_when at the end of the chunk
        r1 = run_skill(sim, lib.make("reach_above"), ids, {"obj": obj}, stop_on_done=False)
        r2 = run_skill(sim, lib.make("grasp"), ids, {"obj": obj}, stop_on_done=False)
        r3 = run_skill(sim, lib.make("lift"), ids, {"obj": obj, "height": 0.10}, stop_on_done=False)
        st = sim.state()
        hold0 = check_batch(f"holding({obj}) & lifted({obj},0.05)", st, info)[1:]
        for t in range(100):
            st = sim.state()
            act = np.zeros((B, 7))
            ph = 2 * np.pi * t / 50.0
            act[:, 0] = 1.5 * np.cos(ph) * 2 * np.pi / 50 * 1.0  # d/dt of 1.5 cm sin, in 1 cm/step units
            act[:, 1] = 1.5 * np.cos(ph) * 2 * np.pi / 50
            act[:, 2] = 1.0 * np.cos(2 * ph) * 4 * np.pi / 50
            act[:, 6] = -1.0  # the lift skill's own last command (closed)
            sim.step(act)
        st = sim.state()
        held = check_batch(f"holding({obj}) & lifted({obj},0.05)", st, info)[1:]
        row = {"reach_above": float(r1.success.mean()), "grasp": float(r2.success.mean()),
               "lift": float(r3.success.mean()), "held_before_shake": float(hold0.mean()),
               "held_after_shake_2s": float(held.mean()),
               "width_after": [round(float(w), 4) for w in st.gripper_width[1:]]}
        out["objects"][obj] = row
        print(obj, {k2: v for k2, v in row.items() if k2 != "width_after"}, flush=True)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1))
    hard_exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
