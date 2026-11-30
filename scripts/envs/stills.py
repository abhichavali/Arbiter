"""Overview-camera stills + the Arbiter's actual input frames for a scene (envs branch; remote Isaac only).

For each seed: the stereo head frames as rendered in evaluation (render_hw, default 512 like the val60 runs), the
Arbiter's input image (left head camera resized to arbiter.yaml prompt.image_hw = 256x256 with the same
resize_uint8 the prompt builder uses), and two overview views (the left head camera temporarily moved to an
overview pose; nothing else changes). Optional: run the scripted plan of a task for --steps control steps first
so the arm and a held object are in view.

    python scripts/envs/stills.py --scene pantry --seeds 11000000 11000001 --out /workspace/runs/envs/stills/env2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def save(path: Path, im: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(im.astype(np.uint8))).save(path)


def sheet(ims: list[np.ndarray], cols: int) -> np.ndarray:
    h, w = ims[0].shape[:2]
    rows = (len(ims) + cols - 1) // cols
    out = np.full((rows * h, cols * w, 3), 255, np.uint8)
    for k, im in enumerate(ims):
        r, c = divmod(k, cols)
        out[r * h:(r + 1) * h, c * w:(c + 1) * w] = im[..., :3]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hw", type=int, default=512)
    ap.add_argument("--task", default=None, help="run this task's scripted plan before the snapshot")
    ap.add_argument("--data-config", default=None)
    ap.add_argument("--steps", type=int, default=0)
    a = ap.parse_args(argv)

    from cove.arbiter.prompt import resize_uint8
    from cove.data.backends import make_sim
    from cove.envs.isaac import hard_exit
    from cove.envs.isaac_scene import look_at_quat_world
    from cove.envs.scenes import get_scene

    out = Path(a.out)
    sc = get_scene(a.scene)
    B = len(a.seeds) + 1  # env slot 0 idle (known slot-0 bug, DECISIONS #39): duplicate of the first seed
    sim = make_sim("isaac", B, a.scene, render_hw=(a.hw, a.hw))
    seeds = [a.seeds[0]] + list(a.seeds)
    sim.reset(seeds)
    if a.task and a.steps:
        from cove.data.config import load_config
        from cove.data.tasks import GreedyPlan, task_context
        from cove.data.cli import load_library

        dc = load_config(a.data_config)
        lib = load_library(dc.library, True)
        ctx = task_context(dc, a.task, a.scene)
        gp = GreedyPlan(ctx.plan, lib)
        info = sim.scene_info()
        cur: list = [None] * B
        skills: dict = {}
        for t in range(a.steps):
            st = sim.state()
            if t % 6 == 0:
                ch = gp.choose(st, info)
                for e in range(B):
                    if ch[e] is not None and ch[e] != cur[e]:
                        cur[e] = ch[e]
                        sk = skills.setdefault((ch[e][0], e), lib.make(ch[e][0]))
                        sk.begin([e], [ch[e][1]], info)
            act = np.zeros((B, 7))
            act[:, 6] = 1.0
            for e in range(B):
                if cur[e] is not None:
                    act[e] = skills[(cur[e][0], e)].act([e], st.select(np.array([e])))[0]
            sim.step(act)
    fr = sim.render()
    tag = f"{a.task}_t{a.steps}_" if a.task and a.steps else ""
    heads, arb = [], []
    for k, s in enumerate(a.seeds, start=1):
        save(out / f"{tag}{s}_head_left_{a.hw}.png", fr.head_left[k])
        save(out / f"{tag}{s}_head_right_{a.hw}.png", fr.head_right[k])
        ai = resize_uint8(fr.head_left[k], (256, 256))
        save(out / f"{tag}{s}_arbiter_input_256.png", ai)
        heads.append(fr.head_left[k])
        arb.append(ai)
    save(out / f"{tag}sheet_head_left_{a.hw}.png", sheet(heads, min(4, len(heads))))
    save(out / f"{tag}sheet_arbiter_input_256.png", sheet(arb, min(4, len(arb))))
    # overview views: move the left camera (all envs) to an overview pose, render, then restore the rig
    tz = sc.table_z
    cx, cy = sc.counter_center_xy
    views = {"overview_side": ((-0.45, -0.95, tz + 0.85), (cx, 0.0, tz + 0.05)),
             "overview_front": ((cx + 0.05, 0.0, tz + 1.25), (cx + 0.02, 0.0, tz)),
             "overview_robot": ((-0.75, 0.0, tz + 0.75), (cx, 0.0, tz + 0.05))}
    ids = np.arange(B)
    for name, (eye, tgt) in views.items():
        q = look_at_quat_world(eye, tgt)
        sim.set_camera_local_poses("left", np.tile(np.asarray(eye, float), (B, 1)), np.tile(q, (B, 1)), ids)
        f2 = sim.render()
        ov = [f2.head_left[k] for k in range(1, B)]
        for k, s in enumerate(a.seeds, start=1):
            save(out / f"{tag}{s}_{name}_{a.hw}.png", f2.head_left[k])
        save(out / f"{tag}sheet_{name}_{a.hw}.png", sheet(ov, min(4, len(ov))))
    print(f"wrote stills to {out}")
    hard_exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
