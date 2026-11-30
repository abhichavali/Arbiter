"""Seam check of chained RL students (env 3, Galbot; remote Isaac). No scripted prefix: fresh reset -> hover ->
grasp_and_lift -> place_at_destination, per kitchen task, nominal and perturbed (mid-chain object pushes and
end-effector bumps at the recipe rate 1/150 per env and step; no action-delay jitter here), scored by the TASK
success predicate after 25 idle steps. Students act on noisy perception (cove.envs.perception.PerceptionModel).
Optionally records overview frames of the first --video envs (PNG sequences + GIF).

    python scripts/envs/seam_check.py --pilot /workspace/runs/envs/skills/pilot --n 64 --out /workspace/runs/envs/seam
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

TASKS = {"cup_in_sink": ("cup_0", "sink_0"), "glass_on_rack": ("glass_0", "rack_0"),
         "bottle_to_shelf": ("bottle_0", "shelf_0"), "stack_lunchboxes": ("lunchbox_0", "lunchbox_1")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--video", type=int, default=3)
    ap.add_argument("--seed", type=int, default=21_700_000)
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    a = ap.parse_args(argv)
    from cove.core.predicates import check_batch
    from cove.core.types import Disturbance
    from cove.data.backends import make_sim
    from cove.envs.isaac import hard_exit
    from cove.envs.isaac_scene import look_at_quat_world
    from cove.envs.perception import PerceptionModel
    from cove.envs.scenes import get_scene
    from cove.skills.rl.skill import RLSkill
    from cove.skills.runner import run_skill

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sc = get_scene("kitchen")
    B = a.n + 1  # slot 0 idle
    sim = make_sim("isaac", B, "kitchen", render_hw=(320, 320)) if a.video else make_sim("isaac", B, "kitchen")
    info = sim.scene_info()
    P = Path(a.pilot) / "train"
    chain = [("hover_aligned_for_grasp", lambda o, d: {"obj": o, "height": 0.06}),
             ("grasp_and_lift", lambda o, d: {"obj": o}),
             ("place_at_destination", lambda o, d: {"obj": o, "dest": d})]
    ids = list(range(1, B))
    res = {"n": a.n, "chain": [c for c, _ in chain], "tasks": {}}
    rng = np.random.default_rng(a.seed)
    if a.video:
        tz, (cx, cy) = sc.table_z, sc.counter_center_xy
        eye, tgt = (cx + 0.05, 0.55, tz + 0.75), (cx - 0.05, -0.05, tz)
        q = look_at_quat_world(eye, tgt)
        cam_eye = np.tile(np.asarray(eye, float), (B, 1))
        cam_q = np.tile(q, (B, 1))
    for cond in ("nominal", "perturbed"):
        for ti, task in enumerate(a.tasks):
            obj, dest = TASKS[task]
            seeds = [a.seed + 1000 * ti + (0 if cond == "nominal" else 500) + e for e in range(B)]
            sim.reset(seeds)
            per = PerceptionModel(B, len(info.objects), seeds=seeds)
            frames: list[np.ndarray] = []
            n_pert = [0]

            def on_step(t, s, act_ids, acts, _cond=cond):
                if _cond == "perturbed":
                    hit = [e for e in ids if rng.random() < 1.0 / 150.0]
                    for e in hit:
                        if rng.random() < 0.5:
                            s.disturb(Disturbance("push", obj, float(rng.uniform(0.35, 0.8))), [e])
                        else:
                            s.disturb(Disturbance("ee_bump", None, float(rng.uniform(0.35, 0.65))), [e])
                    n_pert[0] += len(hit)
                if a.video and t % 4 == 0:
                    s.set_camera_local_poses("left", cam_eye, cam_q, np.arange(B))
                    frames.append(s.render().head_left[1:1 + a.video].copy())
                return True

            stage_ok = []
            t0 = time.time()
            for name, pf in chain:
                sk = RLSkill(P / name / "policy.pt", name, device="cuda:0")
                r = run_skill(sim, sk, ids, pf(obj, dest), perception=per, on_step=on_step)
                stage_ok.append(float(r.success.mean()))
            idle = np.zeros((B, 7))
            for _ in range(25):
                st = sim.state()
                idle[:, 6] = np.clip(2.0 * st.gripper_width / 0.08 - 1.0, -1, 1)
                sim.step(idle)
                on_step(0, sim, ids, idle) if a.video else None
            st = sim.state()
            ok = check_batch(sc.task(task).success, st, info)[1:]
            held = check_batch("holding(any)", st, info)[1:]
            res["tasks"].setdefault(task, {})[cond] = {
                "task_success": float(ok.mean()), "n_success": int(ok.sum()), "n": int(len(ok)),
                "stage_done_rates": dict(zip([c for c, _ in chain], stage_ok)),
                "still_holding_at_end": int(held.sum()), "perturbations": n_pert[0],
                "seconds": round(time.time() - t0, 1),
                "per_env_success_first_video_envs": [bool(x) for x in ok[:a.video]]}
            print(task, cond, json.dumps(res["tasks"][task][cond]), flush=True)
            if a.video and frames:
                from PIL import Image

                vd = out / "video" / f"{task}_{cond}"
                vd.mkdir(parents=True, exist_ok=True)
                for k in range(frames[0].shape[0]):
                    ims = [Image.fromarray(f[k]) for f in frames]
                    ims[0].save(vd / f"env{k + 1}.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
                    ims[-1].save(vd / f"env{k + 1}_final.png")
                    ims[len(ims) * 2 // 3].save(vd / f"env{k + 1}_t66.png")
    (out / "seam.json").write_text(json.dumps(res, indent=1))
    hard_exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
