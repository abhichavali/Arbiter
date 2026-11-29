"""v4a: attach PRIVILEGED auxiliary targets to Arbiter label rows (training only).

For every label row, the stored SimState snapshot (<root>/snapshots/<ep>/<sid>.npz) and the branch
state eval (<root>/branches/<ep>/<sid>.eval.json) give binary facts about the task object:

  holding_obj   holding(obj)                         (slip detection)
  above_dest    holding(obj) & above(obj, dest)      (transport progress)
  obj_at_dest   final checkpoint: in/on(obj,dest) & ~holding(any)   (done detection)
  obj_present   obj still on the counter (not fallen off)
  obj_upright   up_alignment(obj) > 0.94             (tip detection)
  obj_tipped    up_alignment(obj) < 0.5
  obj_moving    |linear velocity(obj)| > 0.05 m/s    (slip / push in progress)
  gripper_open  finger width > 0.07 m

They are written as row["aux"] = {name: 0/1/None} and are used ONLY as extra training loss
targets (readout rows on the same hidden state). Nothing here reaches the deployed prompt.

usage: add_aux_targets.py IN_DIR OUT_DIR   (copies train/val/test.jsonl with aux added)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from cove.core.geometry import up_alignment
from cove.core.io import load_snapshot

AUX = ("holding_obj", "above_dest", "obj_at_dest", "obj_present", "obj_upright", "obj_tipped", "obj_moving",
       "gripper_open")


def aux_for(row: dict, base: Path | None = None) -> dict | None:
    fp = Path(row["frames_path"])
    if not fp.is_absolute() and base is not None:  # label.py writes paths relative to the labels dir
        fp = (base / fp).resolve()
    parts = fp.parts
    if "frames" not in parts:
        return None
    i = len(parts) - 1 - parts[::-1].index("frames")
    root, ep, sid = Path(*parts[:i]), parts[i + 1], fp.stem
    snap_p, ev_p = root / "snapshots" / ep / f"{sid}.npz", root / "branches" / ep / f"{sid}.eval.json"
    if not snap_p.exists() or not ev_p.exists():
        return None
    ev = json.loads(ev_p.read_text())
    cps = list(ev["checkpoints"].items())
    obj = None
    for k, _ in cps:
        m = re.fullmatch(r"holding\((\w+)\)", k.strip())
        if m:
            obj = m.group(1)
            break
    if obj is None:
        m = re.match(r"\s*(?:in|on)\((\w+),", cps[-1][0])
        obj = m.group(1) if m else None
    snap = load_snapshot(snap_p)
    names = list(snap.meta["objects"])
    out = {k: None for k in AUX}
    hold = [v for k, v in cps if re.fullmatch(r"holding\((\w+)\)", k.strip())]
    out["holding_obj"] = int(bool(hold[0])) if hold else None
    ab = [v for k, v in cps if "above(" in k]
    out["above_dest"] = int(bool(ab[0])) if ab else None
    out["obj_at_dest"] = int(bool(cps[-1][1]))
    jp = np.asarray(snap.payload["joint_pos"], float)
    out["gripper_open"] = int(jp[7:9].sum() > 0.07)
    if obj is not None and obj in names:
        present = obj in ev.get("present", names)
        out["obj_present"] = int(present)
        if present:
            j = names.index(obj)
            q = np.asarray(snap.payload["obj_root_pose"][j, 3:7], float)
            up = float(up_alignment(q))
            out["obj_upright"] = int(up > 0.94)
            out["obj_tipped"] = int(up < 0.5)
            v = np.asarray(snap.payload["obj_root_vel"][j, :3], float)
            out["obj_moving"] = int(np.linalg.norm(v) > 0.05)
    return out


def main(argv=None) -> None:
    a = argv or sys.argv[1:]
    src, dst = Path(a[0]).resolve(), Path(a[1])
    dst.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict | None] = {}
    for split in ("train", "val", "test"):
        f = src / f"{split}.jsonl"
        if not f.exists():
            continue
        n = miss = 0
        counts = {k: [0, 0] for k in AUX}
        with (dst / f"{split}.jsonl").open("w") as w:
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row["frames_path"]
                if key not in cache:
                    cache[key] = aux_for(row, src)
                aux = cache[key]
                if aux is None:
                    miss += 1
                    aux = {k: None for k in AUX}
                for k, v in aux.items():
                    if v is not None:
                        counts[k][0] += v
                        counts[k][1] += 1
                row["aux"] = aux
                w.write(json.dumps(row) + "\n")
                n += 1
        rates = {k: f"{c[0] / max(1, c[1]):.2f} (n={c[1]})" for k, c in counts.items()}
        print(f"[aux] {split}: {n} rows, {miss} without snapshot/eval; positive rates {rates}", flush=True)


if __name__ == "__main__":
    main()
