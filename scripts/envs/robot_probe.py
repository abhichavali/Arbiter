"""Print joint / body names, limits and default joint positions of an Isaac Lab robot asset (remote only).

    python scripts/envs/robot_probe.py isaaclab_assets.robots.universal_robots:UR10e_ROBOTIQ_2F_85_CFG [--sweep finger_joint 0 0.8]
With --sweep JOINT LO HI: drives that joint to 6 targets and prints every body whose name contains 'finger'/'pad'
(env-local positions), to calibrate gripper width vs joint value and the TCP point.
"""
from __future__ import annotations

import argparse
import importlib
import sys

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg")
    ap.add_argument("--sweep", nargs=3, default=None)
    ap.add_argument("--fix-base", action="store_true")
    ap.add_argument("--frame", default=None, help="also print swept bodies in this body's local frame")
    ap.add_argument("--joints", default=None, help="init joint positions name=val,name=val")
    ap.add_argument("--usd-bboxes", nargs="*", default=[], help="print local collision bboxes of these bodies")
    a = ap.parse_args(argv)
    from cove.envs.isaac import hard_exit, launch_app

    launch_app(headless=True, enable_cameras=False)
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg

    mod, name = a.cfg.split(":")
    rc = getattr(importlib.import_module(mod), name).replace(prim_path="{ENV_REGEX_NS}/Robot")
    rc.init_state.pos = (0.0, 0.0, 0.9)
    if a.joints:
        rc.init_state.joint_pos = {**rc.init_state.joint_pos,
                                   **{k: float(v) for k, v in (kv.split("=") for kv in a.joints.split(","))}}
    if a.fix_base:
        rc.spawn.articulation_props = rc.spawn.articulation_props.replace(fix_root_link=True)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device="cuda:0"))
    cfg = InteractiveSceneCfg(num_envs=1, env_spacing=3.0)
    cfg.ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    cfg.robot = rc
    scene = InteractiveScene(cfg)
    sim.reset()
    r = scene["robot"]
    for _ in range(3):
        sim.step(render=False)
        scene.update(0.005)
    d = r.data
    print("fixed_base", r.is_fixed_base, "num_joints", r.num_joints, "num_bodies", r.num_bodies)
    lim = d.soft_joint_pos_limits[0].cpu().numpy() if hasattr(d, "soft_joint_pos_limits") else None
    for i, n in enumerate(r.joint_names):
        print(f"J{i:2d} {n:40s} default {float(d.default_joint_pos[0, i]):+.3f} lim {lim[i] if lim is not None else ''}")
    for i, n in enumerate(r.body_names):
        print(f"B{i:2d} {n:40s} pos {np.round(d.body_pos_w[0, i].cpu().numpy(), 3)} quat {np.round(d.body_quat_w[0, i].cpu().numpy(), 3)}")
    print("actuators", {k: v.joint_names for k, v in r.actuators.items()})
    if a.sweep:
        j = r.find_joints(a.sweep[0])[0]
        sel = [k for k, n in enumerate(r.body_names) if any(s in n.lower() for s in ("finger", "pad", "knuckle", "tip", "gripper"))]
        for v in np.linspace(float(a.sweep[1]), float(a.sweep[2]), 6):
            tgt = d.default_joint_pos.clone()
            tgt[:, j] = float(v)
            for _ in range(200):
                r.set_joint_position_target(tgt)
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(0.005)
            print(f"--- {a.sweep[0]} target {v:.3f} actual {d.joint_pos[0, j].cpu().numpy()}")
            for k in sel:
                line = f"   {r.body_names[k]:36s} {np.round(d.body_pos_w[0, k].cpu().numpy(), 4)}"
                if a.frame:
                    from isaaclab.utils.math import subtract_frame_transforms
                    f = r.find_bodies(a.frame)[0][0]
                    pl, ql = subtract_frame_transforms(d.body_pos_w[:, f], d.body_quat_w[:, f], d.body_pos_w[:, k],
                                                       d.body_quat_w[:, k])
                    line += f"  in {a.frame}: {np.round(pl[0].cpu().numpy(), 4)} q {np.round(ql[0].cpu().numpy(), 3)}"
                print(line)
    if a.usd_bboxes:
        import omni.usd
        from pxr import Usd, UsdGeom

        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
        for b in a.usd_bboxes:
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if prim.GetName() == b:
                    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "proxy", "render", "guide"])
                    for ch in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                        if ch.IsA(UsdGeom.Gprim):
                            m = UsdGeom.Xformable(ch).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                            pm = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                            rel = m * pm.GetInverse()
                            bb = cache.ComputeUntransformedBound(ch).ComputeAlignedRange()
                            lo, hi = rel.Transform(bb.GetMin()), rel.Transform(bb.GetMax())
                            print(f"BBOX {b} child {ch.GetPath().pathString[-60:]} purpose "
                                  f"{UsdGeom.Imageable(ch).ComputePurpose()} lo {np.round(list(lo), 4)} hi {np.round(list(hi), 4)}")
                    break
    sys.stdout.flush()
    hard_exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
