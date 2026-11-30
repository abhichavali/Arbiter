"""Demo episodes (cove.vla.demo_record) -> LeRobotDataset (v3) for ACT / SmolVLA. Runs in /workspace/venv_vla.

Features: observation.images.head_left / head_right (256x256x3, video), observation.state (17-D robot state,
cove.vla.features), observation.environment_state (4-D task one-hot; read by ACT, which has no text input),
action (7-D, the applied action), task = the instruction (the same goal text the planner gets). fps 50.
Successful episodes only. A deterministic 5% of episodes (by seed hash) is held out (``--split heldout``) for the
offline action-prediction check; training uses ``--split train``.

    /workspace/venv_vla/bin/python -m cove.vla.to_lerobot --demos /workspace/data/vla/demos_r2b/episodes \
        --root /workspace/data/vla/lerobot/r2b_train --split train
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from . import features as F


def heldout(seed: int, frac: float = 0.05) -> bool:
    h = int(hashlib.md5(f"vla-heldout-{int(seed)}".encode()).hexdigest()[:8], 16)
    return (h % 10_000) < frac * 10_000


def onehot(task: str) -> np.ndarray:
    v = np.zeros(len(F.TASKS), np.float32)
    v[F.TASKS.index(task)] = 1.0
    return v


def episode_list(demos: str, split: str, frac: float = 0.05) -> list[Path]:
    out = []
    for j in sorted(glob.glob(str(Path(demos) / "*.json"))):
        m = json.loads(Path(j).read_text())
        if not m.get("success"):
            continue
        if (split == "heldout") != heldout(m["seed"], frac):
            continue
        out.append(Path(j).with_suffix(".npz"))
    return out


def lerobot_features(hw=F.IMAGE_HW) -> dict:
    cam = {"dtype": "video", "shape": (hw[0], hw[1], 3), "names": ["height", "width", "channels"]}
    return {"observation.images.head_left": dict(cam), "observation.images.head_right": dict(cam),
            "observation.state": {"dtype": "float32", "shape": (F.STATE_DIM,), "names": list(F.STATE_NAMES)},
            "observation.environment_state": {"dtype": "float32", "shape": (len(F.TASKS),), "names": list(F.TASKS)},
            "action": {"dtype": "float32", "shape": (7,), "names": list(F.ACTION_NAMES)}}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo-id", default="local/cove_vla")
    ap.add_argument("--split", default="train", choices=("train", "heldout"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .demo_record import load_demo

    eps = episode_list(a.demos, a.split)
    if a.limit:
        eps = eps[: a.limit]
    print(f"[to_lerobot] {len(eps)} successful {a.split} episodes", flush=True)
    ds = LeRobotDataset.create(a.repo_id, fps=50, features=lerobot_features(), root=a.root, robot_type="franka",
                               use_videos=True, image_writer_threads=a.threads)
    t0 = time.perf_counter()
    index = []
    for k, p in enumerate(eps):
        d = load_demo(p)
        m = d["meta"]
        T, steps = len(d["action"]), d["img_step"]
        assert len(steps) == T and (steps == np.arange(T)).all(), f"{p}: needs an image every step"
        oh = onehot(m["task"])
        for t in range(T):
            ds.add_frame({"observation.images.head_left": d["head_left"][t],
                          "observation.images.head_right": d["head_right"][t],
                          "observation.state": d["state"][t].astype(np.float32),
                          "observation.environment_state": oh,
                          "action": d["action"][t].astype(np.float32), "task": m["instruction"]})
        ds.save_episode()
        index.append({"episode_index": k, "episode_id": m["episode_id"], "seed": m["seed"], "task": m["task"],
                      "kind": m["kind"], "frames": T, "instruction": m["instruction"]})
        if k % 20 == 0:
            print(f"[to_lerobot] {k + 1}/{len(eps)} episodes, {time.perf_counter() - t0:.0f}s", flush=True)
    if hasattr(ds, "finalize"):
        ds.finalize()
    Path(a.root, "cove_index.json").write_text(json.dumps(index))
    print(f"[to_lerobot] DONE {len(eps)} episodes {sum(x['frames'] for x in index)} frames "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
