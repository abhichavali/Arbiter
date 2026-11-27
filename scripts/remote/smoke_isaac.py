#!/usr/bin/env python
"""Isaac smoke test + branching-fidelity gate + disturbance calibration. REMOTE 5090 ONLY.

    $COVE_PY scripts/remote/smoke_isaac.py --num_envs 8 --out $COVE_RUNS/smoke_isaac
    $COVE_PY scripts/remote/smoke_isaac.py --num_envs 256 --no_cameras --sections fidelity --out ...
    $COVE_PY scripts/remote/smoke_isaac.py --num_envs 8 --no_cameras --no_determinism --sections fidelity ...

Sections (``--sections``, default all):
  timing      random-action stepping (control/env steps per s), torch vs numpy path, restore timing
  render      stereo PNGs + a 256x256 contact sheet (the Arbiter input size), render FPS
  fidelity    branching fidelity on two CONTACT-RICH cases (see below)
  disturb     every disturbance kind with an asserted effect calibrated to MockSim
  repro       same-seed reset reproducibility

Fidelity cases. Each records an "original" trajectory in env 0 from a snapshot, then restores the
snapshot into ALL envs twice and replays env 0's recorded actions open-loop:
  push         scripted closed-loop push: the closed hand descends behind block_0 and sweeps it
               ~12 cm along +x. VALID only if block_0 moved >= --min_move (3 cm).
  grasp_carry  privileged scripted grasp -> lift -> carry_above(bin) on mug_0, snapshot taken
               mid-grasp (fingers closing). VALID only if the mug moved >= --min_move.
Reported per case (max over envs and over all objects + TCP, vs control step):
  div_vs_original   replay vs the original continuation (restore loses PhysX contact caches)
  div_same_slot     replay #2 vs replay #1 in the same env slot (restore repeatability)
  div_across_slots  replay copies vs replay slot 0 (slot dependence)
Verdict per case: INVALID (object did not move enough: the test says nothing), PASS / FAIL against
--tol_pos for each metric. The gate (exit code) uses div_across_slots + div_same_slot, i.e. branch
vs branch, which is what counterfactual labels compare (fallback 4 of docs/REMOTE_SETUP.md sec 7);
div_vs_original is reported, and is PASS only if the reference is itself a restored copy.

Exit codes: 0 all gates pass, 1 fidelity gate FAIL, 2 a fidelity case INVALID or a disturbance
assertion failed. The process always ends with os._exit (Kit hangs on graceful shutdown).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SECTIONS = ("timing", "render", "fidelity", "disturb", "repro")


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--num_envs", type=int, default=8)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--wrist", action="store_true")
    p.add_argument("--steps", type=int, default=100, help="random-action steps for physics timing")
    p.add_argument("--render_iters", type=int, default=20)
    p.add_argument("--tol_pos", type=float, default=5e-3,
                   help="gate: max branch-vs-branch position divergence (m). 2 mm is NOT reliably achievable on "
                        "contact (measured <= 2.95 mm at B=256 with the defaults); docs/REMOTE_SETUP.md sec 7")
    p.add_argument("--min_move", type=float, default=0.03, help="fidelity case valid only if object moved this far")
    p.add_argument("--out", type=str, default=str(ROOT / "runs" / "smoke_isaac"))
    p.add_argument("--no_determinism", action="store_true", help="disable PhysX enhanced determinism (A/B)")
    p.add_argument("--device", default="cuda:0", help="cuda:0 or cpu (CPU PhysX, fidelity fallback)")
    p.add_argument("--solver_iters", type=int, default=None, help="override object + robot position iterations")
    p.add_argument("--substeps", type=int, default=None, help="physics substeps per control step (dt = 0.02/N)")
    p.add_argument("--restore_flush", type=int, default=None, help="IsaacSimCfg.restore_flush_substeps override")
    p.add_argument("--scene", type=str, default="counter",
                   help="cove.envs.scenes.get_scene(name); 'builtin' = isaac_scene.default_counter_spec()")
    p.add_argument("--no_cameras", action="store_true",
                   help="RL/branching mode (IsaacSimCfg.cameras=False): no render section")
    p.add_argument("--sections", nargs="*", default=list(SECTIONS), choices=SECTIONS)
    p.add_argument("--fid_cases", nargs="*", default=["push", "grasp_carry"])
    return p.parse_args()


# ------------------------------------------------------------------ helpers
def maxdiv(a, b) -> float:
    """max over envs of max(|ee_pos diff|, |obj_pos diff|) (inf-norm per coordinate)."""
    return float(max(np.abs(a.ee_pos - b.ee_pos).max(), np.abs(a.obj_pos - b.obj_pos).max()))


def per_obj_div(a, b) -> np.ndarray:
    return np.abs(a.obj_pos - b.obj_pos).max(axis=(0, 2))


def scripted_push(st, i: int, target: np.ndarray, t: int, tz: float) -> np.ndarray:
    """Closed-hand push phase machine on env i (closed loop): above-behind -> down -> sweep +x."""
    a = np.zeros(7)
    a[6] = -1.0
    ee = st.ee_pos[i]
    behind = target + np.array([-0.07, 0.0, 0.0])
    behind[2] = tz + 0.02
    if t < 40:
        goal = behind + np.array([0.0, 0.0, 0.10])
    elif t < 70:
        goal = behind
    else:
        goal = target + np.array([0.14, 0.0, 0.0])
        goal[2] = tz + 0.02
    a[:3] = np.clip((goal - ee) / 0.01, -1.0, 1.0) * 0.5
    return a


def record_push(sim, seed: int):
    """Original push trajectory: returns (snapshot, actions[T,7], ref states[T], moved_m)."""
    B = sim.num_envs
    tz = sim.spec.table_z
    sim.reset(seeds=[seed] * B)
    j = sim.spec.scene_info().index("block_0")
    for _ in range(10):  # settle
        sim.step(np.tile([0, 0, 0, 0, 0, 0, -1.0], (B, 1)))
    snap = sim.snapshot(0)
    target = sim.state().obj_pos[0, j].copy()
    acts, ref = [], []
    for t in range(140):
        st = sim.state()
        a = np.tile(scripted_push(st, 0, target, t, tz), (B, 1))
        acts.append(a[0].copy())
        sim.step(a)
        ref.append(sim.state())
    moved = float(np.linalg.norm(ref[-1].obj_pos[0, j] - target))
    return snap, np.array(acts), ref, moved, "block_0"


def record_grasp_carry(sim, seed: int):
    """Privileged scripted grasp -> lift -> carry_above(bin) on mug_0; snapshot mid-grasp."""
    from cove.skills.defaults import default_library
    from cove.skills.runner import run_skill

    B = sim.num_envs
    lib = default_library(True)
    sim.reset(seeds=[seed] * B)
    j = sim.spec.scene_info().index("mug_0")
    p0 = sim.state().obj_pos[0, j].copy()
    run_skill(sim, lib.make("reach_above"), list(range(B)), {"obj": "mug_0"})
    rec = {"snap": None, "acts": [], "ref": []}
    grasp = lib.make("grasp")

    def on_step(t, s, act_ids, acts):
        if rec["snap"] is None:
            if grasp.phase([0])[0] == 2 and grasp.S["tp"][0] >= 2:  # fingers closing on the mug
                rec["snap"] = s.snapshot(0)
            return None
        rec["acts"].append(acts[0].copy())
        rec["ref"].append(s.state())
        return None

    def on_step_rec(t, s, act_ids, acts):
        if rec["snap"] is not None:
            rec["acts"].append(acts[0].copy())
            rec["ref"].append(s.state())

    r = run_skill(sim, grasp, list(range(B)), {"obj": "mug_0"}, on_step=on_step)
    for name, p in (("lift", {"obj": "mug_0"}), ("carry_above", {"obj": "mug_0", "dest": "bin_0"})):
        run_skill(sim, lib.make(name), list(range(B)), p, on_step=on_step_rec)
    if rec["snap"] is None:
        raise RuntimeError(f"grasp never reached the closing phase (grasp success {r.success.mean():.2f})")
    moved = float(np.linalg.norm(rec["ref"][-1].obj_pos[0, j] - p0)) if rec["ref"] else 0.0
    return rec["snap"], np.array(rec["acts"]), rec["ref"], moved, "mug_0"


def replay(sim, snap, acts):
    B = sim.num_envs
    sim.restore(snap, list(range(B)))
    out = []
    for a in acts:
        sim.step(np.tile(a, (B, 1)))
        out.append(sim.state())
    return out


def fidelity_case(sim, name: str, seed: int, tol: float, min_move: float) -> dict:
    rec = {"push": record_push, "grasp_carry": record_grasp_carry}[name]
    t0 = time.time()
    snap, acts, ref, moved, obj = rec(sim, seed)
    r1 = replay(sim, snap, acts)
    r2 = replay(sim, snap, acts)
    T = len(acts)
    names = sim.spec.names
    vs_orig = [maxdiv(r1[t], ref[t].select([0] * sim.num_envs)) for t in range(T)]
    same = [maxdiv(r1[t], r2[t]) for t in range(T)]
    across = [maxdiv(r1[t], r1[t].select([0] * sim.num_envs)) for t in range(T)]
    obj_orig = np.max([per_obj_div(r1[t], ref[t].select([0] * sim.num_envs)) for t in range(T)], axis=0)
    obj_across = np.max([per_obj_div(r1[t], r1[t].select([0] * sim.num_envs)) for t in range(T)], axis=0)
    j = names.index(obj)
    moved_replay = float(np.linalg.norm(r1[-1].obj_pos[:, j] - r1[0].obj_pos[:, j], axis=-1).min()) if T else 0.0
    valid = moved >= min_move
    stride = max(1, T // 30)

    def verdict(curve):
        if not valid:
            return "INVALID"
        return "PASS" if max(curve, default=0.0) <= tol else "FAIL"

    def first_over(curve):
        k = next((t for t, v in enumerate(curve) if v > tol), None)
        return k

    return {
        "case": name, "object": obj, "steps": T, "object_moved_m": round(moved, 4),
        "object_moved_replay_min_m": round(moved_replay, 4), "valid": valid,
        "max_div_vs_original": max(vs_orig, default=0.0), "max_div_same_slot": max(same, default=0.0),
        "max_div_across_slots": max(across, default=0.0),
        "verdict_vs_original": verdict(vs_orig), "verdict_same_slot": verdict(same),
        "verdict_across_slots": verdict(across),
        "first_step_over_tol": {"vs_original": first_over(vs_orig), "same_slot": first_over(same),
                                "across_slots": first_over(across)},
        "curve_stride": stride,
        "curve_vs_original": [round(v, 6) for v in vs_orig[::stride]],
        "curve_same_slot": [round(v, 6) for v in same[::stride]],
        "curve_across_slots": [round(v, 6) for v in across[::stride]],
        "per_object_max_vs_original": {n: round(float(v), 6) for n, v in zip(names, obj_orig)},
        "per_object_max_across_slots": {n: round(float(v), 6) for n, v in zip(names, obj_across)},
        "wall_s": round(time.time() - t0, 1),
    }


# ------------------------------------------------------------------ disturbances
def disturbance_checks(sim) -> dict:
    """Each kind with an asserted effect calibrated to MockSim (mock.py ``_disturb_one``)."""
    from cove.core.geometry import up_alignment
    from cove.core.predicates import check_batch
    from cove.core.types import Disturbance
    from cove.skills.defaults import default_library
    from cove.skills.runner import run_skill

    B = sim.num_envs
    ids = list(range(B))
    info = sim.scene_info()
    idle = lambda st: np.c_[np.zeros((B, 6)), np.clip(2 * st.gripper_width / 0.08 - 1, -1, 1)]  # noqa: E731
    out: dict = {}

    def settle(n):
        for _ in range(n):
            sim.step(idle(sim.state()))

    jb, jm, jbin = info.index("block_0"), info.index("mug_0"), info.index("bin_0")
    # push: 6 cm x magnitude, horizontal, explicit direction
    sim.reset(seeds=list(range(100, 100 + B)))
    settle(5)
    s0 = sim.state()
    sim.disturb(Disturbance("push", "block_0", 1.0, (0.0, 1.0, 0.0)), ids)
    settle(20)
    s1 = sim.state()
    d = s1.obj_pos[:, jb] - s0.obj_pos[:, jb]
    out["push"] = {"dy_mean_m": float(d[:, 1].mean()), "dy_min_m": float(d[:, 1].min()), "dy_max_m": float(d[:, 1].max()),
                   "expect": "0.06 (MockSim)", "ok": bool((np.abs(d[:, 1] - 0.06) < 0.015).mean() >= 0.75)}
    # push, random target + direction (coverage)
    s0 = sim.state()
    sim.disturb(Disturbance("push", None, 1.0), ids)
    settle(20)
    mv = np.linalg.norm(sim.state().obj_pos - s0.obj_pos, axis=-1).max(-1)
    out["push_random"] = {"max_obj_move_mean_m": float(mv.mean()), "ok": bool((mv > 0.04).mean() >= 0.75)}
    # tip: mug knocked over (90 deg), lands on its side
    sim.reset(seeds=list(range(200, 200 + B)))
    settle(5)
    sim.disturb(Disturbance("tip", "mug_0", 1.0), ids)
    settle(30)
    s1 = sim.state()
    up = up_alignment(s1.obj_quat[:, jm])
    tipped = check_batch("tipped(mug_0)", s1, info)
    out["tip"] = {"up_alignment_mean": float(up.mean()), "tipped_rate": float(tipped.mean()),
                  "on_counter_rate": float((s1.obj_pos[:, jm, 2] > sim.spec.table_z).mean()),
                  "expect": "tipped (MockSim: 90 deg)", "ok": bool(tipped.mean() >= 0.75)}
    # move_target: bin + riders 8 cm
    sim.reset(seeds=list(range(300, 300 + B)))
    settle(3)
    s0 = sim.state()
    sim.disturb(Disturbance("move_target", "bin_0", 1.0, (1.0, 0.0, 0.0)), ids)
    settle(10)
    d = sim.state().obj_pos[:, jbin] - s0.obj_pos[:, jbin]
    out["move_target"] = {"dx_mean_m": float(d[:, 0].mean()), "expect": "0.08 (MockSim)",
                          "ok": bool((np.abs(d[:, 0] - 0.08) < 0.01).all())}
    # ee_bump: TCP shoved 3 cm
    sim.reset(seeds=list(range(400, 400 + B)))
    settle(5)
    s0 = sim.state()
    sim.disturb(Disturbance("ee_bump", None, 1.0, (0.0, 1.0, 0.0)), ids)
    settle(8)
    d = sim.state().ee_pos - s0.ee_pos
    out["ee_bump"] = {"dy_mean_m": float(d[:, 1].mean()), "dy_min_m": float(d[:, 1].min()), "expect": "0.03 (MockSim)",
                      "ok": bool((np.abs(d[:, 1] - 0.03) < 0.01).mean() >= 0.75)}
    # slip: grasp + lift the mug, then slip -> released, drops
    lib = default_library(True)
    sim.reset(seeds=list(range(500, 500 + B)))
    for name in ("grasp", "lift"):
        run_skill(sim, lib.make(name), ids, {"obj": "mug_0"})
    held0 = check_batch("holding(mug_0)", sim.state(), info)
    z0 = sim.state().obj_pos[:, jm, 2]
    sim.disturb(Disturbance("slip", None, 1.0), ids)
    hold_cmd = np.zeros((B, 7))
    hold_cmd[:, 6] = -1.0  # the policy keeps commanding "closed": the slip must still release
    for _ in range(25):
        sim.step(hold_cmd)
    s1 = sim.state()
    held1 = check_batch("holding(mug_0)", s1, info)
    dz = z0 - s1.obj_pos[:, jm, 2]
    n_h = int(held0.sum())
    out["slip"] = {"held_before": n_h, "released_rate_of_held": float((~held1[held0]).mean()) if n_h else None,
                   "drop_mean_m": float(dz[held0].mean()) if n_h else None, "expect": "held object released (MockSim)",
                   "ok": bool(n_h > 0 and (~held1[held0]).mean() >= 0.75 and (dz[held0] > 0.02).mean() >= 0.75)}
    out["all_ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    return out


# ------------------------------------------------------------------ main
def main(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import dataclasses

    from cove.envs.isaac import IsaacSim, IsaacSimCfg, launch_app
    from cove.envs.isaac_scene import default_counter_spec, spec_from_config

    t0 = time.time()
    launch_app(headless=True, enable_cameras=not args.no_cameras, device=args.device)
    t_app = time.time() - t0
    import torch

    cuda = args.device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)

    if args.scene == "builtin":
        spec = default_counter_spec()
    else:
        from cove.envs.scenes import get_scene

        spec = spec_from_config(get_scene(args.scene))
    spec = dataclasses.replace(spec, camera=dataclasses.replace(spec.camera, width=args.width, height=args.height,
                                                                wrist=args.wrist))
    B = args.num_envs
    cfg = IsaacSimCfg(enhanced_determinism=not args.no_determinism, cameras=not args.no_cameras, device=args.device)
    if args.solver_iters:
        cfg.solver_position_iterations = args.solver_iters
    if args.restore_flush is not None:
        cfg.restore_flush_substeps = args.restore_flush
    if args.substeps:
        cfg.decimation = args.substeps
        cfg.physics_dt = 0.02 / args.substeps
    t0 = time.time()
    sim = IsaacSim(spec, num_envs=B, cfg=cfg)
    res: dict = {"scene": spec.scene, "cameras": not args.no_cameras, "num_envs": B, "device": args.device,
                 "determinism": not args.no_determinism, "solver_iters": args.solver_iters,
                 "substeps": cfg.decimation, "restore_flush": cfg.restore_flush_substeps, "res": [args.width, args.height],
                 "t_app_s": round(t_app, 1), "t_build_s": round(time.time() - t0, 1),
                 "home_calib_residual": getattr(sim, "home_calib_residual", None)}
    code = 0

    def dump():
        (out / "smoke_result.json").write_text(json.dumps(res, indent=2, default=str))

    if "timing" in args.sections:
        rng = np.random.default_rng(0)
        sim.reset(seeds=list(range(B)))
        sync()
        t0 = time.time()
        for _ in range(args.steps):
            sim.step(rng.uniform(-1, 1, (B, 7)) * 0.5)
            sim.state()
        sync()
        dt = time.time() - t0
        res["numpy_control_steps_per_s"] = round(args.steps / dt, 1)
        res["numpy_env_steps_per_s"] = round(args.steps * B / dt, 1)
        a_t = torch.zeros(B, 7, device=sim.device)
        sync()
        t0 = time.time()
        for _ in range(args.steps):
            sim.step_torch(a_t)
            sim.state_torch()
        sync()
        dt = time.time() - t0
        res["torch_control_steps_per_s"] = round(args.steps / dt, 1)
        res["torch_env_steps_per_s"] = round(args.steps * B / dt, 1)
        snaps = [sim.snapshot(b) for b in range(B)]
        t0 = time.time()
        for b, sn in enumerate(snaps[:16]):
            sim.restore(sn, [b])
        sync()
        res["restore_loop_ms_per_snap"] = round(1e3 * (time.time() - t0) / min(B, 16), 1)
        t0 = time.time()
        sim.restore_many(snaps, [[b] for b in range(B)])
        sync()
        res["restore_many_ms_all"] = round(1e3 * (time.time() - t0), 1)
        if cuda:
            free, total = torch.cuda.mem_get_info()
            res["gpu_mem_used_gb_device"] = round((total - free) / 1e9, 2)
        dump()

    if "render" in args.sections and not args.no_cameras:
        from PIL import Image

        sim.reset(seeds=list(range(B)))
        fr = sim.render()
        sync()
        t0 = time.time()
        for _ in range(args.render_iters):
            sim.step(np.zeros((B, 7)))
            fr = sim.render()
        sync()
        dt = time.time() - t0
        n_cams = 3 if args.wrist else 2
        res["render_calls_per_s"] = round(args.render_iters / dt, 2)
        res["camera_frames_per_s"] = round(args.render_iters * B * n_cams / dt, 1)
        res["frame_mean"] = float(fr.head_left.mean())
        res["frame_std"] = float(fr.head_left.std())
        res["stereo_lr_mean_absdiff"] = float(np.abs(fr.head_left.astype(int) - fr.head_right.astype(int)).mean())
        rows = [np.concatenate([fr.head_left[i], fr.head_right[i]], axis=1) for i in range(min(2, B))]
        Image.fromarray(np.concatenate(rows, axis=0)).save(out / "stereo_env0_env1.png")
        tiles = [np.asarray(Image.fromarray(fr.head_left[i]).resize((256, 256), Image.BILINEAR)) for i in range(min(8, B))]
        Image.fromarray(np.concatenate(tiles, 1)).save(out / "contact_sheet_256.png")
        if fr.wrist is not None:
            Image.fromarray(fr.wrist[0]).save(out / "wrist_env0.png")
        dump()

    if "fidelity" in args.sections:
        cases = {}
        for k, name in enumerate(args.fid_cases):
            try:
                cases[name] = fidelity_case(sim, name, 1234 + k, args.tol_pos, args.min_move)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                cases[name] = {"case": name, "error": repr(e), "valid": False}
            dump()
        res["fidelity"] = cases
        valid = all(c.get("valid") for c in cases.values())
        gate = valid and all(c.get("verdict_across_slots") == "PASS" and c.get("verdict_same_slot") == "PASS"
                             for c in cases.values())
        res["branching_fidelity_gate"] = "INVALID" if not valid else ("PASS" if gate else "FAIL")
        res["max_state_divergence_m"] = {n: {k: c.get(k) for k in ("max_div_vs_original", "max_div_same_slot",
                                                                   "max_div_across_slots")} for n, c in cases.items()}
        if not valid:
            code = max(code, 2)
        elif not gate:
            code = max(code, 1)
        dump()

    if "disturb" in args.sections:
        try:
            res["disturbances"] = disturbance_checks(sim)
            if not res["disturbances"]["all_ok"]:
                code = max(code, 2)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            res["disturbances"] = {"error": repr(e)}
            code = max(code, 2)
        dump()

    if "repro" in args.sections:
        sim.reset(seeds=[7] * B)
        s1 = sim.state()
        sim.reset(seeds=[7] * B)
        res["reset_repro_div"] = maxdiv(s1, sim.state())

    res["exit_code"] = code
    print("SMOKE_RESULT " + json.dumps(res, default=str), flush=True)
    dump()
    return code


if __name__ == "__main__":
    code = 3
    try:
        code = main(parse())
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)  # never call SimulationApp.close(): it hangs on the remote box
