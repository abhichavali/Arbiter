"""Quick label-quality report over COMPLETELY branched states (every pool option has a BranchResult).

    $COVE_PY scripts/remote/label_report.py --root /workspace/data/v1 [--out report.json]
Prints: q_hat distribution, per-state best/second-best spread, argmax skill by disturbance / source,
yes/no label class balance from labels/v*/<split>.jsonl.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from cove.data.cli import load_library
    from cove.data.config import load_config
    from cove.data.label import Labeler
    from cove.data.storage import iter_states

    cfg = load_config()
    lib = load_library(cfg.library, cfg.privileged_skills)
    lab = Labeler(lib, cfg, a.root)
    allq, best, gap2, nopt = [], [], [], []
    arg_by = defaultdict(Counter)
    best_by = defaultdict(list)
    n_complete = n_partial = 0
    for rec, meta in iter_states(a.root):
        m0 = lab.missing
        got = lab.pooled(rec, meta)
        if got is None or lab.missing != m0:
            n_partial += got is not None
            continue
        pool, ev = got
        n_complete += 1
        body = [x for x in pool if x.step[0] not in ("retreat_and_hold",)]
        qs = np.array([x.q for x in body])
        if not len(qs):
            continue
        allq += qs.tolist()
        o = np.argsort(qs)[::-1]
        best.append(qs[o[0]])
        gap2.append(qs[o[0]] - (qs[o[1]] if len(qs) > 1 else 0))
        nopt.append(len(qs))
        key = rec.disturbance or ("disturbed" if rec.source == "disturbed" else "none")
        arg_by[key][body[o[0]].step[0]] += 1
        best_by[key].append(qs[o[0]])
    allq, best, gap2 = map(np.asarray, (allq, best, gap2))
    rep = {"complete_states": n_complete, "partial_states": n_partial,
           "q_hist": np.histogram(allq, bins=10, range=(0, 1))[0].tolist() if len(allq) else [],
           "q_frac_zero": float(np.mean(allq < 1e-6)) if len(allq) else None,
           "best_q_quantiles": {q: float(np.quantile(best, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(best) else {},
           "best_minus_second_quantiles": {q: float(np.quantile(gap2, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
           if len(gap2) else {},
           "options_per_state": float(np.mean(nopt)) if nopt else None,
           "argmax_by_disturbance": {k: dict(v.most_common(6)) for k, v in arg_by.items()},
           "best_q_mean_by_disturbance": {k: float(np.mean(v)) for k, v in best_by.items()},
           "n_by_disturbance": {k: len(v) for k, v in best_by.items()}}
    lv = sorted(Path(a.root, "labels").glob("v*"), key=lambda p: int(p.name[1:]))
    if lv:
        for split in ("train", "val", "test"):
            f = lv[-1] / f"{split}.jsonl"
            if not f.exists():
                continue
            rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            yn = {}
            for k in ("on_track", "goal_reached", "no_option"):
                v = np.array([r[k] for r in rows if r[k] is not None], float)
                yn[k] = {"n": int(len(v)), "mean": float(v.mean()) if len(v) else None,
                         "frac_gt_0.5": float((v > 0.5).mean()) if len(v) else None}
            K = [len(r["options"]) for r in rows]
            rep[f"labels_{split}"] = {"n": len(rows), "K_mean": float(np.mean(K)) if K else None, **yn}
    s = json.dumps(rep, indent=1)
    print(s)
    if a.out:
        Path(a.out).write_text(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
