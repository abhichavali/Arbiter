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
         "jar_to_shelf": ("jar_0", "shelf_0"), "stack_lunchboxes": ("lunchbox_0", "lunchbox_1")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--video", type=int, default=3)
    ap.add_argument("--seed", type=int, default=21_700_000)
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--conds", nargs="*", default=["nominal", "perturbed"])
    ap.add_argument("--cam", choices=["overview", "shelf"], default="overview")
    ap.add_argument("--skills", default=None, help="name=policy.pt,... overrides of the chain policies")
    ap.add_argument("--episode_log", default="on", choices=["on", "off"],
                    help="per-episode records (perturbations per env, stage done per env, final state) -> "
                         "episodes_<task>_<cond>.json (boss 2026-12-01: on for every eval)")
    ap.add_argument("--chain", default=None,
                    help="explicit chain, comma list of rl:<skill>:<policy.pt> or scr:<scripted skill> (scripted run on "
                         "noisy perception, round-two library); default = the 3 pilot RL skills")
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
        if a.cam == "shelf":  # sees the wall-cabinet shelf (0.80, 0.20, +0.24) from the front-left, below the cabinet top
            eye, tgt = (0.45, -0.25, tz + 0.40), (0.80, 0.20, tz + 0.22)
        q = look_at_quat_world(eye, tgt)
        cam_eye = np.tile(np.asarray(eye, float), (B, 1))
        cam_q = np.tile(q, (B, 1))
    over = dict(x.split("=", 1) for x in a.skills.split(",")) if a.skills else {}
    explicit = None
    if a.chain:
        from cove.data.cli import load_library

        slib = load_library("cove.skills.round2_library:library_upright_trained", False)
        explicit = [tuple(x.split(":", 2)) for x in a.chain.split(",")]
        res["chain"] = a.chain.split(",")

    def scripted_params(name, o, dd, task):
        if name in ("carry_above", "place_in"):
            return {"obj": o, "dest": dd}
        if name == "stack_on":
            return {"obj": o, "base": dd}
        if name == "lift":
            return {"obj": o, "height": 0.12}
        return {"obj": o}
    for cond in a.conds:
        for ti, task in enumerate(a.tasks):
            obj, dest = TASKS[task]
            seeds = [a.seed + 1000 * ti + (0 if cond == "nominal" else 500) + e for e in range(B)]
            sim.reset(seeds)
            per = PerceptionModel(B, len(info.objects), seeds=seeds)
            frames: list[np.ndarray] = []
            n_pert = [0]
            n_push = np.zeros(B, int)
            n_bump = np.zeros(B, int)
            stage_env: list[list[bool]] = []

            def on_step(t, s, act_ids, acts, _cond=cond):
                if _cond == "perturbed":
                    hit = [e for e in ids if rng.random() < 1.0 / 150.0]
                    for e in hit:
                        if rng.random() < 0.5:
                            s.disturb(Disturbance("push", obj, float(rng.uniform(0.35, 0.8))), [e])
                            n_push[e] += 1
                        else:
                            s.disturb(Disturbance("ee_bump", None, float(rng.uniform(0.35, 0.65))), [e])
                            n_bump[e] += 1
                    n_pert[0] += len(hit)
                if a.video and t % 4 == 0:
                    s.set_camera_local_poses("left", cam_eye, cam_q, np.arange(B))
                    frames.append(s.render().head_left[1:1 + a.video].copy())
                return True

            stage_ok = []
            t0 = time.time()
            if explicit is None:
                for name, pf in chain:
                    sk = RLSkill(over.get(name, P / name / "policy.pt"), name, device="cuda:0")
                    r = run_skill(sim, sk, ids, pf(obj, dest), perception=per, on_step=on_step)
                    stage_ok.append(float(r.success.mean()))
            else:
                for item in explicit:
                    if item[0] == "rl":
                        name = item[1]
                        sk = RLSkill(item[2], name, device="cuda:0")
                        pp = {"obj": obj}
                        if any(p.name == "dest" for p in sk.card.params):
                            pp["dest"] = dest
                        # float params: the RL skill's own spec defaults (spec next to the checkpoint), else 0.06
                        # (the hover height the earlier chains used); e.g. retreat_empty_gripper height 0.25
                        spf = Path(item[2]).parent.parent.parent / "specs" / f"{name}.json"
                        dfl = json.loads(spf.read_text()).get("param_defaults") or {} if spf.exists() else {}
                        for p_ in sk.card.params:
                            if p_.type == "float":
                                pp[p_.name] = float(dfl.get(p_.name, 0.06))
                    else:
                        name = item[1]
                        if name == "place_in" and task == "stack_lunchboxes":
                            name = "stack_on"
                        sk = slib.make(name)
                        pp = scripted_params(name, obj, dest, task)
                    r = run_skill(sim, sk, ids, pp, perception=per, on_step=on_step)
                    stage_ok.append(float(r.success.mean()))
                    stage_env.append([bool(x) for x in np.asarray(r.success).reshape(-1)])
            idle = np.zeros((B, 7))
            for _ in range(25):
                st = sim.state()
                idle[:, 6] = np.clip(2.0 * st.gripper_width / 0.08 - 1.0, -1, 1)
                sim.step(idle)
                on_step(0, sim, ids, idle) if a.video else None
            st = sim.state()
            ok = check_batch(sc.task(task).success, st, info)[1:]
            j, jd = info.index(obj), info.index(dest)
            from cove.core.geometry import up_alignment

            dump = [{"ok": bool(ok[k]), "obj_xyz_rel_dest": [round(float(x), 3) for x in st.obj_pos[k + 1, j] - st.obj_pos[k + 1, jd]],
                     "obj_z_above_counter": round(float(st.obj_pos[k + 1, j, 2] - sc.table_z), 3),
                     "upright": round(float(up_alignment(st.obj_quat[k + 1, j][None])[0]), 3),
                     "present": bool(st.obj_pos[k + 1, j, 2] > sc.table_z - 0.5)} for k in range(len(ok))]
            (out / f"final_{task}_{cond}.json").write_text(json.dumps(dump))
            if a.episode_log == "on":
                eps = [{**dump[k], "env": k + 1, "n_push": int(n_push[k + 1]), "n_bump": int(n_bump[k + 1]),
                        "stage_done": [st_[k] if k < len(st_) else None for st_ in stage_env]}
                       for k in range(len(ok))]
                (out / f"episodes_{task}_{cond}.json").write_text(json.dumps(
                    {"chain": res["chain"], "episodes": eps}))
            held = check_batch("holding(any)", st, info)[1:]
            res["tasks"].setdefault(task, {})[cond] = {
                "task_success": float(ok.mean()), "n_success": int(ok.sum()), "n": int(len(ok)),
                "stage_done_rates": dict(zip([c for c, _ in chain] if explicit is None else
                                             [":".join(x[:2]) for x in explicit], stage_ok)),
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
