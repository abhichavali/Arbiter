#!/usr/bin/env python
"""Isaac probes (REMOTE 5090 ONLY). One Kit process per invocation.

    $COVE_PY scripts/remote/isaac_probe.py camera  --out $COVE_RUNS/probe_cam
    $COVE_PY scripts/remote/isaac_probe.py profile --num_envs 256 --out $COVE_RUNS/probe_prof
    $COVE_PY scripts/remote/isaac_probe.py throughput --num_envs 256 1024 2048 --out ...   (no cameras)
    $COVE_PY scripts/remote/isaac_probe.py render --num_envs 16 --width 256 --height 256 --out ...

camera:     renders candidate stereo-rig poses (one per env, same scene seed) at several arm poses
            and writes a contact sheet of the LEFT eye resized to 256x256 (the Arbiter input).
profile:    cProfile of the control step without cameras; prints the top functions.
throughput: physics env-steps/s without cameras for several B (one process, B built once each is
            impossible -> pass ONE B per process; the list form runs them sequentially in subprocesses).
render:     camera frames/s at a resolution for a given B.
Always exits with os._exit (Kit can hang on interpreter shutdown).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _all_present_seed(spec) -> int:
    from cove.envs.isaac_scene import sample_layout

    for s in range(500):
        if sample_layout(spec, np.random.default_rng([s, 0])).present.all():
            return s
    return 0


def drive(sim, tgt, steps: int = 80, grip: float = 1.0, gain: float = 0.8):
    """P-control every env's TCP to ``tgt`` (B,3) or (3,) env-local via the 7-D action."""
    torch = sim._torch
    tgt = torch.as_tensor(np.asarray(tgt, float), device=sim.device, dtype=torch.float32)
    for _ in range(steps):
        st = sim.state_torch()
        a = torch.zeros(sim.num_envs, 7, device=sim.device)
        a[:, :3] = ((tgt - st["ee_pos"]) / 0.01).clamp(-1, 1) * gain
        a[:, 6] = grip
        sim.step_torch(a)
    return sim.state_torch()["ee_pos"]


# ------------------------------------------------------------------ camera
CANDIDATES = {  # name -> (eye, look_at) env-local offsets from (0, 0, table_z)
    "mast(-.05,0,1.05)": ((-0.05, 0.0, 1.05), (0.55, 0.0, 0.0)),
    "shL(.05,.30,.85)": ((0.05, 0.30, 0.85), (0.58, -0.05, 0.0)),
    "shLc(.10,.32,.70)": ((0.10, 0.32, 0.70), (0.58, -0.05, 0.0)),
    "shLc2(.15,.30,.62)": ((0.15, 0.30, 0.62), (0.60, -0.06, 0.0)),
    "shLhi(.0,.35,.95)": ((0.00, 0.35, 0.95), (0.60, -0.08, 0.0)),
    "shL3(.05,.45,.75)": ((0.05, 0.45, 0.75), (0.58, -0.05, 0.0)),
    "shLf(.25,.40,.70)": ((0.25, 0.40, 0.70), (0.60, -0.08, 0.0)),
    "shR(.05,-.30,.85)": ((0.05, -0.30, 0.85), (0.58, 0.05, 0.0)),
}


def cmd_camera(args) -> dict:
    import dataclasses

    from PIL import Image, ImageDraw

    from cove.envs.isaac import IsaacSim, IsaacSimCfg, launch_app
    from cove.envs.isaac_scene import quat_mul, quat_rotate, spec_from_config, stereo_rig_poses
    from cove.envs.scenes import get_scene

    launch_app(headless=True, enable_cameras=True)
    import torch

    spec = spec_from_config(get_scene("counter"))
    spec = dataclasses.replace(spec, camera=dataclasses.replace(spec.camera, width=args.width, height=args.height))
    cands = list(CANDIDATES.items())
    if args.candidates:
        cands = [(n, c) for n, c in cands if any(k in n for k in args.candidates)]
    B = len(cands)
    sim = IsaacSim(spec, num_envs=B, cfg=IsaacSimCfg(randomize_render=False))
    tz = spec.table_z
    seed = _all_present_seed(spec)

    def set_cams():
        for side in ("left", "right"):
            P, Q = [], []
            for i, (_, (e, t)) in enumerate(cands):
                eye = np.array(e) + [0, 0, tz]
                tgt = np.array(t) + [0, 0, tz]
                (pl, ql), (pr, qr) = stereo_rig_poses(eye, tgt, spec.camera.baseline)
                p, q = (pl, ql) if side == "left" else (pr, qr)
                P.append(p)
                Q.append(q)
            sim.set_camera_local_poses(side, np.stack(P), np.stack(Q), np.arange(B))

    sim.reset(seeds=[seed] * B)
    import carb

    print("CAMDBG fabricEnabled", carb.settings.get_settings().get("/physics/fabricEnabled"),
          "view._use_fabric", sim.cams["left"]._view._use_fabric, flush=True)
    set_cams()
    f0 = sim.render().head_left
    print("CAMDBG usd-path col diff", [float(np.abs(f0[0].astype(int) - f0[k].astype(int)).mean()) for k in range(B)], flush=True)
    cl = sim.cams["left"]
    print("CAMDBG pos_w after set:", cl.data.pos_w[:3].tolist(), flush=True)
    try:
        print("CAMDBG view poses:", [x[:3].tolist() for x in cl._view.get_world_poses()], flush=True)
    except Exception as e:  # noqa: BLE001
        print("CAMDBG view err", e)
    p0 = sim.state().ee_pos.copy()
    a = np.zeros((B, 7)); a[:, 1] = 1.0; a[:, 6] = 1.0
    for _ in range(15):
        sim.step(a)
    p1 = sim.state().ee_pos.copy()
    print("CAMDBG speed test: 15 steps a_y=+1 moved", np.round(p1[0] - p0[0], 4).tolist(), "(MockSim: ~0.15 m)", flush=True)
    sim.reset(seeds=[seed] * B)
    set_cams()
    st = sim.state()
    print("CAMDBG ee home", st.ee_pos[0].tolist(), "quat", st.ee_quat[0].tolist(), flush=True)
    names = sim.spec.names
    mug = st.obj_pos[0, names.index("mug_0")]
    binp = st.obj_pos[0, names.index("bin_0")]
    b1 = st.obj_pos[0, names.index("block_1")]
    poses = [
        ("home", None, 1.0),
        ("over_mug_low", mug + [0, 0, 0.01], 1.0),
        ("grasp_mug", mug + [0, 0, 0.0], 1.0),
        ("over_bin_hi", binp + [0, 0, 0.22], 1.0),
        ("far_left", np.array([0.80, 0.35, tz + 0.10]), 1.0),
        ("near_block1", b1 + [0, 0, 0.03], 1.0),
    ]
    tiles, rows = [], []
    full = None
    for pname, tgt, grip in poses:
        if tgt is not None:
            if pname == "grasp_mug":
                drive(sim, mug + [0, 0, 0.0], 40, 1.0)
            else:  # open and rise first so nothing is dragged across the counter
                cur = sim.state().ee_pos[0]
                drive(sim, np.r_[cur[:2], max(cur[2], tz + 0.25)], 40, 1.0)
            reached = drive(sim, tgt, 90, grip)
            print("CAMDBG", pname, "target", np.round(tgt, 3).tolist(), "reached", np.round(reached[0].cpu().numpy(), 3).tolist(), flush=True)
        fr = sim.render()
        row = []
        for i in range(B):
            im = Image.fromarray(fr.head_left[i]).resize((256, 256), Image.BILINEAR)
            d = ImageDraw.Draw(im)
            d.text((3, 3), f"{cands[i][0]} | {pname}", fill=(255, 0, 0))
            row.append(np.asarray(im))
        rows.append(np.concatenate(row, 1))
        if pname == "over_mug_low":
            full = fr
    sheet = np.concatenate(rows, 0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(out / "camera_candidates_256.png")
    for i in range(B):  # full-res stereo pair per candidate at the over-mug pose
        Image.fromarray(np.concatenate([full.head_left[i], full.head_right[i]], 1)).save(out / f"stereo_{i}.png")
    return {"seed": seed, "candidates": [c[0] for c in cands], "poses": [p[0] for p in poses],
            "sheet": str(out / "camera_candidates_256.png")}


# ------------------------------------------------------------------ profile / throughput
def _build_nocam(B: int, determinism: bool = True, substeps: int = 0):
    from cove.envs.isaac import IsaacSim, IsaacSimCfg, launch_app
    from cove.envs.scenes import get_scene

    launch_app(headless=True, enable_cameras=False)
    cfg = IsaacSimCfg(cameras=False, enhanced_determinism=determinism)
    if substeps:
        cfg.decimation, cfg.physics_dt = substeps, 0.02 / substeps
    return IsaacSim(get_scene("counter"), num_envs=B, cfg=cfg)


def cmd_profile(args) -> dict:
    import cProfile
    import io
    import pstats

    sim = _build_nocam(args.num_envs[0], not args.no_determinism, args.substeps)
    import torch

    B = sim.num_envs
    sim.reset(seeds=list(range(B)))
    a = torch.zeros(B, 7, device=sim.device)
    a[:, 6] = 1.0
    for _ in range(10):
        sim.step_torch(a)
    torch.cuda.synchronize()
    pr = cProfile.Profile()
    t0 = time.time()
    pr.enable()
    for _ in range(args.steps):
        sim.step_torch(a)
    torch.cuda.synchronize()
    pr.disable()
    dt = time.time() - t0
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(45)
    print(s.getvalue())
    s2 = io.StringIO()
    pstats.Stats(pr, stream=s2).sort_stats("tottime").print_stats(30)
    print(s2.getvalue())
    return {"num_envs": B, "control_steps_per_s": args.steps / dt, "env_steps_per_s": args.steps * B / dt}


def cmd_throughput(args) -> dict:
    if len(args.num_envs) > 1:  # one process per B
        res = {}
        for B in args.num_envs:
            cmd = [sys.executable, __file__, "throughput", "--num_envs", str(B), "--steps", str(args.steps),
                   "--out", args.out, "--substeps", str(args.substeps)] + (["--no_determinism"] if args.no_determinism else [])
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            line = [ln for ln in p.stdout.splitlines() if ln.startswith("PROBE_RESULT ")]
            res[B] = json.loads(line[-1][13:]) if line else {"error": p.stdout[-2000:] + p.stderr[-2000:]}
        return res
    sim = _build_nocam(args.num_envs[0], not args.no_determinism, args.substeps)
    import torch

    B = sim.num_envs
    sim.reset(seeds=list(range(B)))
    g = torch.Generator(device=sim.device).manual_seed(0)
    for _ in range(10):
        sim.step_torch(torch.zeros(B, 7, device=sim.device))
    out = {"num_envs": B, "determinism": not args.no_determinism, "substeps": sim.cfg.decimation}
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(args.steps):
        a = (torch.rand(B, 7, device=sim.device, generator=g) * 2 - 1) * 0.5
        sim.step_torch(a)
        sim.state_torch()
    torch.cuda.synchronize()
    dt = time.time() - t0
    out["torch_control_steps_per_s"] = round(args.steps / dt, 1)
    out["torch_env_steps_per_s"] = round(args.steps * B / dt, 1)
    rng = np.random.default_rng(0)
    t0 = time.time()
    n = max(args.steps // 4, 10)
    for _ in range(n):
        sim.step(rng.uniform(-0.5, 0.5, (B, 7)))
        sim.state()
    dt = time.time() - t0
    out["numpy_env_steps_per_s"] = round(n * B / dt, 1)
    snaps = [sim.snapshot(b) for b in range(min(B, 64))]
    torch.cuda.synchronize()
    t0 = time.time()
    sim.restore_many([snaps[0]], [list(range(B))])
    torch.cuda.synchronize()
    out["restore_one_into_all_ms"] = round(1e3 * (time.time() - t0), 1)
    t0 = time.time()
    sim.restore_many(snaps, [list(range(k, B, len(snaps))) for k in range(len(snaps))])
    torch.cuda.synchronize()
    out[f"restore_{len(snaps)}_snaps_ms"] = round(1e3 * (time.time() - t0), 1)
    t0 = time.time()
    for b in range(min(B, 64)):
        sim.snapshot(b)
    out["snapshot_ms_each"] = round(1e3 * (time.time() - t0) / min(B, 64), 2)
    free, total = torch.cuda.mem_get_info()
    out["gpu_mem_used_gb_device"] = round((total - free) / 1e9, 2)
    return out


def cmd_render(args) -> dict:
    import dataclasses

    from cove.envs.isaac import IsaacSim, IsaacSimCfg, launch_app
    from cove.envs.isaac_scene import spec_from_config
    from cove.envs.scenes import get_scene

    launch_app(headless=True, enable_cameras=True)
    import torch

    res = {}
    spec = spec_from_config(get_scene("counter"))
    spec = dataclasses.replace(spec, camera=dataclasses.replace(spec.camera, width=args.width, height=args.height))
    B = args.num_envs[0]
    sim = IsaacSim(spec, num_envs=B, cfg=IsaacSimCfg(rendering_mode=args.rendering_mode))
    sim.reset(seeds=list(range(B)))
    sim.render()
    a = np.zeros((B, 7))
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(args.steps):
        sim.step(a)
    torch.cuda.synchronize()
    t_phys = (time.time() - t0) / args.steps
    t0 = time.time()
    for _ in range(args.render_iters):
        sim.step(a)
        fr = sim.render()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / args.render_iters - t_phys
    t0 = time.time()
    for _ in range(args.render_iters):
        sim.render_torch() if hasattr(sim, "render_torch") else None
    torch.cuda.synchronize()
    dt_t = (time.time() - t0) / args.render_iters
    from PIL import Image

    Path(args.out).mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([fr.head_left[0], fr.head_right[0]], 1)).save(
        Path(args.out) / f"frame_{B}_{args.width}x{args.height}_{args.rendering_mode}.png")
    free, total = torch.cuda.mem_get_info()
    res.update(num_envs=B, res=[args.width, args.height], rendering_mode=args.rendering_mode,
               render_call_ms=round(1e3 * dt, 1), camera_frames_per_s=round(2 * B / dt, 1),
               render_torch_call_ms=round(1e3 * dt_t, 1) if hasattr(sim, "render_torch") else None,
               camera_frames_per_s_torch=round(2 * B / dt_t, 1) if hasattr(sim, "render_torch") else None,
               physics_step_ms=round(1e3 * t_phys, 1), gpu_mem_used_gb_device=round((total - free) / 1e9, 2),
               frame_mean=float(fr.head_left.mean()))
    return res


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["camera", "profile", "throughput", "render"])
    p.add_argument("--num_envs", type=int, nargs="+", default=[256])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--render_iters", type=int, default=20)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--rendering_mode", default="performance")
    p.add_argument("--candidates", nargs="*", default=None)
    p.add_argument("--no_determinism", action="store_true")
    p.add_argument("--force_fabric", action="store_true")
    p.add_argument("--substeps", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "runs" / "probe"))
    args = p.parse_args()
    res = {"camera": cmd_camera, "profile": cmd_profile, "throughput": cmd_throughput, "render": cmd_render}[args.cmd](args)
    print("PROBE_RESULT " + json.dumps(res), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    tag = f"{args.cmd}_{'_'.join(map(str, args.num_envs))}_sub{args.substeps}"
    if args.cmd == "render":
        tag += f"_{args.width}x{args.height}"
    (Path(args.out) / f"{tag}.json").write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:  # noqa: BLE001 - print, then hard-exit (Kit hangs on normal shutdown)
        import traceback

        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
