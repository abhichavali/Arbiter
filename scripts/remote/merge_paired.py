"""Merge closed-loop disturbance_recovery runs of one PRE-DECLARED paired design (same methods, consecutive seed
blocks via episode_offset) and report per-method success and paired differences with bootstrap CIs at every
cumulative n (so the reader sees no optional stopping).

    python scripts/remote/merge_paired.py --target-n 200 --ref cove_arbiter --out merged.json DIR1 DIR2 ...
Each DIR holds traces/disturbance_recovery/<method>.jsonl. Episodes are matched by episode_id.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def boot(x: np.ndarray, n_boot: int = 4000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    if len(x) == 0:
        return [float("nan")] * 2
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    m = x[idx].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--target-n", type=int, required=True)
    ap.add_argument("--ref", default="cove_arbiter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoints", default="48,96,144,200,250,300")
    a = ap.parse_args()
    outc: dict[str, dict[str, dict]] = {}
    order: list[str] = []
    for d in a.dirs:
        for f in sorted(Path(d, "traces", "disturbance_recovery").glob("*.jsonl")):
            m = f.stem
            for line in f.read_text().splitlines():
                if line.strip():
                    o = json.loads(line)["outcome"]
                    outc.setdefault(m, {})[o["episode_id"]] = o
                    if o["episode_id"] not in order:
                        order.append(o["episode_id"])
    methods = sorted(outc)
    res = {"target_n": a.target_n, "pre_declared": True, "ref": a.ref, "dirs": a.dirs, "methods": {}, "paired": {},
           "by_n": {}}
    for m in methods:
        eps = [e for e in order if e in outc[m]]
        s = np.array([float(outc[m][e]["success"]) for e in eps])
        st = [outc[m][e] for e in eps]
        res["methods"][m] = {"n": len(s), "success": float(s.mean()) if len(s) else None, "ci95": boot(s),
                             "starts_mean": float(np.mean([o["n_starts"] for o in st])) if st else None,
                             "flapping_mean": float(np.mean([o.get("flapping_rate") or 0 for o in st])) if st else None,
                             "escalations_mean": float(np.mean([o["n_escalations"] for o in st])) if st else None}
    cps = [int(c) for c in a.checkpoints.split(",")]
    for m in methods:
        if m == a.ref or a.ref not in outc:
            continue
        common = [e for e in order if e in outc[m] and e in outc[a.ref]]
        d = np.array([float(outc[a.ref][e]["success"]) - float(outc[m][e]["success"]) for e in common])
        res["paired"][f"{a.ref} - {m}"] = {"n": len(d), "mean": float(d.mean()) if len(d) else None, "ci95": boot(d)}
        for c in cps:
            if c <= len(d):
                res["by_n"].setdefault(str(c), {})[f"{a.ref} - {m}"] = {"mean": float(d[:c].mean()),
                                                                       "ci95": boot(d[:c])}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("methods", "paired")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
