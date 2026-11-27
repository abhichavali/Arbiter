"""Re-render stored states' CURRENT instant at a higher resolution from their snapshots (REMOTE ONLY; Kit with
cameras). Writes <out>/<state_id>.npz with head_left/head_right (1,H,W,3); also reports how closely an
area-downsample to the stored size matches the stored native frame (mean abs diff, 0-255 scale).

    $COVE_PY scripts/remote/rerender_states.py --root /workspace/data/v1 --ids ids.txt --hw 512 --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ids", required=True, help="file with one state_id per line")
    ap.add_argument("--hw", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-envs", type=int, default=9)
    a = ap.parse_args()
    from PIL import Image

    from cove.core.io import load_snapshot
    from cove.data.backends import make_sim
    from cove.data.config import load_config
    from cove.data.storage import Layout, iter_states, load_state_frames

    cfg = load_config()
    lay = Layout(a.root)
    want = {l.strip() for l in Path(a.ids).read_text().splitlines() if l.strip()}
    recs = [r for r, _ in iter_states(a.root) if r.state_id in want]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = make_sim("isaac", a.num_envs, cfg.collect.scene, (a.hw, a.hw))
    diffs = []
    slots = list(range(1, a.num_envs))  # env 0 not used (slot-0 restore bug)
    for i in range(0, len(recs), len(slots)):
        chunk = recs[i:i + len(slots)]
        sim.restore_many([load_snapshot(lay.p(r.snapshot_path)) for r in chunk], [[k] for k in slots[:len(chunk)]])
        fr = sim.render()
        for k, r in zip(slots, chunk):
            L, R = fr.head_left[k], fr.head_right[k]
            np.savez(out / f"{r.state_id}.npz", head_left=L[None], head_right=R[None])
            nat = load_state_frames(lay.p(r.frames_path))[-1].head_left[0]
            down = np.asarray(Image.fromarray(L).resize(nat.shape[1::-1], Image.BOX))
            diffs.append(float(np.abs(down.astype(float) - nat.astype(float)).mean()))
        print(f"[rerender] {min(i + len(slots), len(recs))}/{len(recs)}", flush=True)
    rep = {"n": len(diffs), "hw": a.hw, "downsample_vs_native_mad_mean": float(np.mean(diffs)),
           "p90": float(np.quantile(diffs, 0.9))}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)
    return 0


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
    sys.exit(0)
