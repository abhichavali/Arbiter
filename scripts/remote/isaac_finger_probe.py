#!/usr/bin/env python
"""Why do the fingers look 1-2 cm "inside" held objects? (REMOTE 5090 ONLY)

Measures, for the Franka in our IsaacSim scene:
  1. finger collision geometry in the finger-link frames (USD, static) -> the gap between the two inner
     collision faces as a function of the finger joints, vs ``gripper_width`` = sum of the joint positions;
  2. a grasp (privileged scripted ``grasp``) of block_0 / mug_0, then a hold: per-step width, latch state,
     the physical inner-face gap (from the PhysX finger body poses) and the object's extent along the hand y axis.

    $COVE_PY scripts/remote/isaac_finger_probe.py --num_envs 4 --out $COVE_RUNS/finger_probe
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def finger_points(stage, env: int = 0) -> dict[str, np.ndarray]:
    """Collision-mesh vertices of each finger link, expressed in that link's frame (USD at build)."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    out = {}
    for link in ("panda_leftfinger", "panda_rightfinger", "panda_hand"):
        root = stage.GetPrimAtPath(f"/World/envs/env_{env}/Robot/{link}")
        if not root.IsValid():
            print("no prim", link)
            continue
        Xl = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        inv = Xl.GetInverse()
        pts, info = [], []
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            X = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * inv
            attrs = {a.GetName(): a.Get() for a in p.GetAttributes()
                     if "Offset" in a.GetName() or a.GetName().startswith("physics:approximation")}
            info.append({"prim": str(p.GetPath()), "type": p.GetTypeName(), **{k: str(v) for k, v in attrs.items()}})
            vs = []
            if p.IsA(UsdGeom.Mesh):
                vs = [Gf.Vec3d(v) for v in UsdGeom.Mesh(p).GetPointsAttr().Get()]
            elif p.IsA(UsdGeom.Cube):
                s = UsdGeom.Cube(p).GetSizeAttr().Get() / 2
                vs = [Gf.Vec3d(a * s, b * s, c * s) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
            elif p.IsA(UsdGeom.Gprim):
                bb = UsdGeom.Boundable(p).ComputeExtent(Usd.TimeCode.Default())
                if bb:
                    lo, hi = bb[0], bb[1]
                    vs = [Gf.Vec3d(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
            pts += [np.array(X.Transform(v)) for v in vs]
        out[link] = np.array(pts) if pts else np.zeros((0, 3))
        print(f"[geom] {link}: {len(pts)} collision vertices; prims: {json.dumps(info)[:1500]}", flush=True)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--num_envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--hold", type=int, default=150)
    p.add_argument("--effort", type=float, default=None, help="finger effort cap (N); default IsaacSimCfg")
    p.add_argument("--close_cmd", action="store_true", help="hold with a full-close command (-1) instead of keep-width")
    p.add_argument("--out", default=str(ROOT / "runs" / "finger_probe"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from cove.core.geometry import quat_apply, quat_conj
    from cove.core.predicates import check_batch
    from cove.envs.isaac import IsaacSim, IsaacSimCfg
    from cove.envs.scenes import get_scene
    from cove.skills.defaults import default_library
    from cove.skills.runner import run_skill

    B = a.num_envs
    cfg = IsaacSimCfg(cameras=False)
    if a.effort is not None:
        cfg.finger_effort = a.effort
    print("[cfg] finger_effort", cfg.finger_effort, "grip_squeeze", cfg.grip_squeeze, "close_cmd", a.close_cmd)
    sim = IsaacSim(get_scene("counter"), num_envs=B, cfg=cfg)
    info = sim.scene_info()
    stage = sim._usd_stage()
    loc = finger_points(stage)
    rob = sim.robot
    li = rob.find_bodies("panda_leftfinger")[0][0]
    ri = rob.find_bodies("panda_rightfinger")[0][0]
    hi = rob.find_bodies("panda_hand")[0][0]
    jl = rob.data.joint_names
    print("[joints]", jl, "limits", rob.data.joint_pos_limits[0, -2:].tolist() if hasattr(rob.data, "joint_pos_limits") else None)
    try:
        from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG as F
        print("[actuators]", {k: (v.stiffness, v.damping, v.effort_limit_sim if hasattr(v, 'effort_limit_sim') else None)
                              for k, v in F.actuators.items()})
    except Exception as e:  # noqa: BLE001
        print("actuator cfg?", e)

    def gaps(e: int) -> dict:
        """Inner collision faces of both fingers along the hand y axis (PhysX body poses)."""
        d = rob.data
        P = d.body_pos_w[e].cpu().numpy()
        Q = d.body_quat_w[e].cpu().numpy()
        Rh = _mat(Q[hi])
        res = {}
        for name, bi in (("panda_leftfinger", li), ("panda_rightfinger", ri)):
            pts = loc.get(name)
            if pts is None or not len(pts):
                continue
            w = P[bi] + pts @ _mat(Q[bi]).T
            h = (w - P[hi]) @ Rh  # hand frame
            # pad region: the lowest 2 cm of the finger (largest hand-z)
            zmax = h[:, 2].max()
            pad = h[h[:, 2] > zmax - 0.02]
            res[name] = {"y_min": float(pad[:, 1].min()), "y_max": float(pad[:, 1].max()), "z_tip": float(zmax),
                         "link_y": float(((P[bi] - P[hi]) @ Rh)[1])}
        if len(res) == 2:
            L, R = res["panda_leftfinger"], res["panda_rightfinger"]
            # inner faces: the left finger sits at +y (or -y); take the facing sides
            if L["link_y"] > R["link_y"]:
                res["inner_gap"] = L["y_min"] - R["y_max"]
                res["outer_span"] = L["y_max"] - R["y_min"]
            else:
                res["inner_gap"] = R["y_min"] - L["y_max"]
                res["outer_span"] = R["y_max"] - L["y_min"]
        return res

    seeds = [a.seed + k for k in range(B)]
    sim.reset(seeds)
    sim.step(np.c_[np.zeros((B, 6)), np.ones(B)])
    st = sim.state()
    print("[open] width", st.gripper_width[:2].tolist(), "joints", st.joint_pos[0, 7:].tolist(), "gaps", json.dumps(gaps(0)))
    # close on nothing in env 0 view: command closed for 30 steps (all envs, no object between fingers)
    for _ in range(30):
        sim.step(np.c_[np.zeros((B, 6)), -np.ones(B)])
    st = sim.state()
    print("[closed-empty] width", st.gripper_width[:2].tolist(), "joints", st.joint_pos[0, 7:].tolist(),
          "gaps", json.dumps(gaps(0)), flush=True)

    lib = default_library(True)
    rows = []
    for obj in ("block_0", "mug_0"):
        sim.reset(seeds)
        run_skill(sim, lib.make("reach_above"), range(B), {"obj": obj})
        r = run_skill(sim, lib.make("grasp"), range(B), {"obj": obj})
        j = info.index(obj)
        size = np.array(info.objects[j].size)
        trace = []
        for t in range(a.hold):
            st = sim.state()
            if t % 10 == 0 or t < 10:
                e = 0
                # object extent along the hand y axis (box: |R_obj^T y_hand| . size/2; cylinder ~ radius)
                yh = quat_apply(st.ee_quat[e], np.array([0.0, 1.0, 0.0]))
                Ro = _mat(st.obj_quat[e, j])
                ext = float(np.abs(Ro.T @ yh) @ (size / 2)) * 2
                rel = quat_apply(quat_conj(st.ee_quat[e]), st.obj_pos[e, j] - st.ee_pos[e])
                g = gaps(e)
                row = {"obj": obj, "t": t, "w": float(st.gripper_width[e]), "joints": st.joint_pos[e, 7:].tolist(),
                       "latch": bool(sim._latch[e]), "grip_cmd": float(sim._grip_t[e]),
                       "inner_gap": g.get("inner_gap"), "outer_span": g.get("outer_span"), "obj_extent_y": ext,
                       "obj_in_hand": rel.tolist(),
                       "holding": bool(check_batch(f"holding({obj})", st.select([e]), info)[0]),
                       "w_all": np.round(st.gripper_width, 4).tolist()}
                trace.append(row)
                print("[hold]", json.dumps(row), flush=True)
            a_ = np.zeros((B, 7))
            a_[:, 6] = -1.0 if a.close_cmd else np.clip(2 * st.gripper_width / 0.08 - 1.0, -1, 1)  # idle = keep width
            if t >= a.hold // 2:  # second half: lift 1 cm/step for 10 steps, then hold in the air
                a_[:, 2] = 0.5 if t < a.hold // 2 + 20 else 0.0
            sim.step(a_)
        rows += trace
        print(f"[grasp {obj}] success {r.success.mean():.2f}", flush=True)
    (out / "finger_probe.json").write_text(json.dumps({"rows": rows, "geom": {k: v.tolist() for k, v in loc.items()}}))
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        os._exit(code)
