"""v4b: attach the robot's OWN proprioception history to Arbiter label rows (regenerated from stored states).

For each row, the snapshot at the state step (= the latest frame instant) and the latest stored snapshots of the
same episode at <= step-18 and <= step-36 (3 and 6 Arbiter ticks earlier; states are recorded every 3 ticks,
every tick in disturbance windows) give finger width (joint_pos[7:9]) and the TCP position (Franka FK of the
stored joint angles, the same point the Isaac backend reports as ee_pos; checked: held objects sit 8 mm from it).
Nothing about objects, targets or contacts. Written as row["proprio"] = {"lags": [...], "w": [...], "ee": [...]},
rendered to text (with small noise in training) by cove.data.proprio.proprio_text.

usage: add_proprio.py IN_DIR OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from cove.core.io import load_snapshot
from cove.data.proprio import franka_tcp

LAGS = (36, 18, 0)


def _step(p: Path) -> int | None:
    try:
        return int(p.stem.rsplit("_t", 1)[1])
    except (IndexError, ValueError):
        return None


_EP_CACHE: dict[Path, list[tuple[int, Path]]] = {}


def episode_snaps(d: Path) -> list[tuple[int, Path]]:
    if d not in _EP_CACHE:
        v = [(s, p) for p in d.glob("*.npz") if not p.name.endswith(".perception.npz") and (s := _step(p)) is not None]
        _EP_CACHE[d] = sorted(v)
    return _EP_CACHE[d]


_READ: dict[Path, tuple[float, list[float]]] = {}


def reading(p: Path) -> tuple[float, list[float]]:
    if p not in _READ:
        P = load_snapshot(p).payload
        if "tcp_pos" in P and "grip_width" in P:  # envs 2/3 non-Franka robots: stored by the backend directly
            _READ[p] = (float(P["grip_width"]), [round(float(x), 4) for x in np.asarray(P["tcp_pos"], float)])
        else:
            jp = np.asarray(P["joint_pos"], float)
            _READ[p] = (float(jp[7:9].sum()), [round(float(x), 4) for x in franka_tcp(jp, P["robot_root_pose"])])
    return _READ[p]


_SRC: list[Path] = []  # labels dir: relative frames_path values resolve against it (env-3 data, 2026-12-02 fix)


def proprio_for(row: dict) -> dict | None:
    fp = Path(row["frames_path"])
    if not fp.is_absolute() and _SRC:
        fp = (_SRC[0] / fp).resolve()
    parts = fp.parts
    i = len(parts) - 1 - parts[::-1].index("frames")
    root, ep, sid = Path(*parts[:i]), parts[i + 1], fp.stem
    snaps = episode_snaps(root / "snapshots" / ep)
    now = _step(Path(sid))
    if now is None or not snaps:
        return None
    lags, ws, ees = [], [], []
    for lag in LAGS:
        cand = [(s, p) for s, p in snaps if s <= now - lag] or [snaps[0]]
        s, p = cand[-1]
        w, ee = reading(p)
        lags.append(int(round((now - s) / 6)) * 6)
        ws.append(round(w, 4))
        ees.append(ee)
    return {"lags": lags, "w": ws, "ee": ees}


def main(argv=None) -> None:
    a = argv or sys.argv[1:]
    src, dst = Path(a[0]), Path(a[1])
    _SRC[:] = [src.resolve()]
    dst.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        f = src / f"{split}.jsonl"
        if not f.exists():
            continue
        n = miss = 0
        lag_hist: dict[tuple, int] = {}
        with (dst / f"{split}.jsonl").open("w") as w:
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                pr = proprio_for(row)
                miss += pr is None
                if pr:
                    lag_hist[tuple(pr["lags"])] = lag_hist.get(tuple(pr["lags"]), 0) + 1
                row["proprio"] = pr
                w.write(json.dumps(row) + "\n")
                n += 1
        top = sorted(lag_hist.items(), key=lambda kv: -kv[1])[:6]
        print(f"[proprio] {split}: {n} rows, {miss} missing; lag patterns {top}", flush=True)


if __name__ == "__main__":
    main()
