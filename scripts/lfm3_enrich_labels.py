"""LFM3 options (docs/D1_NOTES.md, section 10): add two records to each label row, from data that is already stored.

- ``start_frame``: the stored frame at the start of the row's running option. The option started at
  ``state.step - state.meta.chunk_elapsed`` (collect.py writes ``runner.elapsed``, sim steps since the option was
  assigned). Every state's frames npz holds 4 instants 6 steps apart and states are recorded every 18 steps (every 6
  when disturbed), so the episode's npz files together hold every 6th step. The record points at the latest stored
  instant AT OR BEFORE the start (``gap`` = start - that step, 0..5 steps, i.e. under one render tick at 50 Hz). No
  option running in the row (``current_option_id`` null) -> the row's own latest frame (``gap`` 0, ``idle`` true).
  Rows with no stored instant at or before the start are an error (nothing is invented).
- ``happening``: the "what is happening" class from the episode's simulator events (``traces/<ep>.npz``:
  ``event_steps``, ``event_json`` kind). The latest event with step <= now that is (option running) after the
  option's start, or (nothing running) within ``--idle-window`` steps of now; its kind maps through
  ``prompt.HAPPENING_OF_EVENT``; no such event -> ``as_planned``.

Reads ``<root>/states/<split>/*.jsonl``, ``<root>/traces/<ep>.npz``, ``<root>/frames/<ep>/*.npz`` (step arrays only)
and ``<root>/labels/<labels>/<split>.jsonl``; writes ``<root_out>/labels/<labels>_lfm3/<split>.jsonl`` (same rows,
same order, two more fields; relative paths keep the original layout, so the file belongs next to the original).
Refuses test files. Train and val only.

    python scripts/lfm3_enrich_labels.py --root remote_backup/data/r2 --labels v13_k1_proprio --split val \
        --out-root runs/lfm3_labels/r2
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cove.arbiter.prompt import HAPPENING_CLASSES, HAPPENING_OF_EVENT  # noqa: E402

CLASS_INDEX = {name: i for i, (name, _) in enumerate(HAPPENING_CLASSES)}


def load_states(root: Path, split: str) -> dict[str, dict]:
    out = {}
    for f in sorted(glob.glob(str(root / "states" / split / "*.jsonl"))):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                out[r["state_id"]] = r
    return out


def frame_index(root: Path, episode: str) -> dict[int, tuple[str, int]]:
    """step -> (frames npz path relative to root, index), first file that holds it (overlaps are identical)."""
    idx: dict[int, tuple[str, int]] = {}
    for f in sorted(glob.glob(str(root / "frames" / episode / "*.npz"))):
        with np.load(f) as z:
            steps = z["step"]
        for i, s in enumerate(steps):
            idx.setdefault(int(s), (os.path.relpath(f, root), i))
    return idx


def events(root: Path, episode: str) -> list[tuple[int, str]]:
    p = root / "traces" / f"{episode}.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p}: no trace (event timing unknown)")
    with np.load(p) as z:
        return [(int(s), json.loads(str(j))["kind"]) for s, j in zip(z["event_steps"], z["event_json"])]


def happening_of(evs: list[tuple[int, str]], now: int, start: int | None, idle_window: int) -> tuple[str, int | None]:
    kind, at = "as_planned", None
    for s, k in evs:
        if s > now:
            continue
        if (start is not None and s > start) or (start is None and now - s <= idle_window):
            if at is None or s >= at:
                kind, at = HAPPENING_OF_EVENT[k], s
    return kind, at


def enrich(root: Path, labels: str, split: str, out_root: Path, idle_window: int = 60,
           lags: tuple[int, ...] = (24,)) -> dict:
    if split not in ("train", "val"):
        raise SystemExit("train and val only (the test split is never read)")
    src = root / "labels" / labels / f"{split}.jsonl"
    states = load_states(root, split)
    rows = [json.loads(l) for l in open(src) if l.strip()]
    fidx: dict[str, dict] = {}
    evc: dict[str, list] = {}
    out_dir = out_root / "labels" / f"{labels}_lfm3"
    out_dir.mkdir(parents=True, exist_ok=True)
    label_dir = root / "labels" / labels  # paths in rows are relative to it
    stats = collections.Counter()
    gaps = collections.Counter()
    with open(out_dir / f"{split}.jsonl", "w") as f:
        for r in rows:
            if r.get("split") != split:
                raise SystemExit(f"row {r['state_id']} has split {r.get('split')!r}")
            sid = r["state_id"].split("#")[0]  # "#no_option" rows are copies of their base state
            st = states[sid]
            ep, now = st["episode_id"], int(st["step"])
            cur = r.get("current_option_id")
            co = next((o for o in r["options"] if o["id"] == cur), None)
            if co is not None and (co["skill"] != st["current_skill"] or co["params"] != st["current_params"]):
                raise SystemExit(f"{r['state_id']}: row's running option is not the state's ({st['current_skill']})")
            start = now - int(st["meta"]["chunk_elapsed"]) if co is not None else None
            if ep not in fidx:
                fidx[ep], evc[ep] = frame_index(root, ep), events(root, ep)
            want = start if start is not None else now
            have = [s for s in fidx[ep] if s <= want]
            if not have:
                raise SystemExit(f"{r['state_id']}: no stored frame at or before step {want}")
            s0 = max(have)
            rel, i = fidx[ep][s0]
            r["start_frame"] = {"path": os.path.relpath(root / rel, label_dir), "index": int(i), "step": int(s0),
                                "start_step": int(want), "gap": int(want - s0), "idle": co is None}
            r["lag_frames"] = {}
            for lag in lags:  # frame_lag_steps option: latest stored instant at or before now - lag (else the oldest)
                old = [s for s in fidx[ep] if s <= now - lag]
                sl = max(old) if old else min(fidx[ep])
                rl, il = fidx[ep][sl]
                r["lag_frames"][str(lag)] = {"path": os.path.relpath(root / rl, label_dir), "index": int(il),
                                             "step": int(sl), "lag": int(now - sl)}
            kind, at = happening_of(evc[ep], now, start, idle_window)
            r["happening"] = {"kind": kind, "class": CLASS_INDEX[kind], "event_step": at}
            stats[kind] += 1
            stats["idle" if co is None else "running"] += 1
            gaps[want - s0] += 1
            f.write(json.dumps(r) + "\n")
    rep = {"src": str(src), "out": str(out_dir / f"{split}.jsonl"), "rows": len(rows), "classes": dict(stats),
           "gap_steps": dict(sorted(gaps.items())), "idle_window": idle_window}
    print(json.dumps(rep))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--labels", default="v13_k1_proprio")
    ap.add_argument("--split", required=True, choices=("train", "val"))
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--idle-window", type=int, default=60, help="sim steps (= collect.disturbed_window_ticks 10 x 6)")
    ap.add_argument("--lags", default="24", help="comma-separated frame_lag_steps records to add (sim steps)")
    a = ap.parse_args(argv)
    enrich(Path(a.root), a.labels, a.split, Path(a.out_root), a.idle_window,
           tuple(int(x) for x in a.lags.split(",") if x))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
