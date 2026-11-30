"""Reachability map of a scene's robot with the gripper pointing down (remote Isaac): per grid target, drive the TCP
there with the backend's own IK for --steps control steps and print the residual position / orientation error.

    python scripts/envs/reach_map.py --scene pantry --z 0.03 0.25
"""
from __future__ import annotations

import argparse
import sys

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--robot", default=None, help="override the scene's robot (cove/envs/robots.py name)")
    ap.add_argument("--base", type=float, nargs=3, default=None, help="probe only: override RobotSpec.base_pos")
    ap.add_argument("--pitch", type=float, default=None, help="probe only: override RobotSpec.approach_pitch_deg")
    ap.add_argument("--seed-joints", default=None, help="probe only: override RobotSpec.seed_joint_pos, name=val,...")
    ap.add_argument("--xs", type=float, nargs="+", default=[0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
    ap.add_argument("--ys", type=float, nargs="+", default=[-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4])
    ap.add_argument("--z", type=float, nargs="+", default=[0.03, 0.25])
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--yaw", type=float, default=0.0, help="deg: gripper yaw about world z (pointing down)")
    a = ap.parse_args(argv)
    import torch

    from cove.envs.isaac import IsaacSim, IsaacSimCfg, hard_exit
    from cove.envs.scenes import get_scene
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
    grid = [(x, y, z) for z in a.z for x in a.xs for y in a.ys]
    B = len(grid) + 1
    sim = IsaacSim(sc, num_envs=B, cfg=IsaacSimCfg(cameras=False))
    print("home residual", sim.home_calib_residual, flush=True)
    from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul

    sim.reset([5] * B)
    tgt = torch.tensor([(0.0, 0.0, 0.3)] + [(x, y, z) for x, y, z in grid], device=sim.device)
    tgt[:, 2] += sc.table_z
    import math

    h = math.radians(a.yaw) / 2
    down = quat_mul(torch.tensor([math.cos(h), 0.0, 0.0, math.sin(h)], device=sim.device)[None],
                    torch.tensor([0.0, 1.0, 0.0, 0.0], device=sim.device)[None]).repeat(B, 1)
    for _ in range(a.steps):
        st = sim.state_torch()
        act = torch.zeros(B, 7, device=sim.device)
        act[:, :3] = ((tgt - st["ee_pos"]) / 0.01).clamp(-1, 1) * 0.7
        rot = axis_angle_from_quat(quat_mul(down, quat_conjugate(st["ee_quat"])))
        act[:, 3:6] = (0.5 * rot / 0.05).clamp(-1, 1)
        act[:, 6] = 1.0
        sim.step_torch(act)
    st = sim.state_torch()
    ep = (st["ee_pos"] - tgt).norm(dim=-1).cpu().numpy()
    er = axis_angle_from_quat(quat_mul(down, quat_conjugate(st["ee_quat"]))).norm(dim=-1).cpu().numpy()
    for z in a.z:
        print(f"z = table + {z:.2f}: rows x, cols y {a.ys}; cell = pos err cm / rot err deg ('ok' if < 1 cm and < 5 deg)")
        for x in a.xs:
            cells = []
            for y in a.ys:
                k = 1 + grid.index((x, y, z))
                cells.append("  ok " if ep[k] < 0.01 and er[k] < 0.087 else f"{ep[k] * 100:4.0f}/{np.degrees(er[k]):3.0f}")
            print(f"  x {x:.2f}: " + " ".join(cells), flush=True)
    hard_exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
