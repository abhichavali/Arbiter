"""Post-hoc recalibration of the yes/no heads fitted on VALIDATION predictions, evaluated once on TEST.

    python scripts/remote/posthoc_calib.py --val offline_preds_cove_arbiter_val.npz --test offline_preds_cove_arbiter_test.npz
Variants per question (on_track, goal_reached, no_option): none (as served: per-question temperature),
platt (a*logit(p)+b, NLL fit), isotonic (pool-adjacent-violators on val). Reports ECE / Brier on val (in-sample)
and test.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from cove.eval.metrics import brier, ece

Q = ("on_track", "goal_reached", "no_option")


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(p, y, iters=2000, lr=0.05):
    z = logit(p)
    a, b = 1.0, 0.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(a * z + b)))
        g = q - y
        a -= lr * float(np.mean(g * z))
        b -= lr * float(np.mean(g))
    return lambda pp: 1 / (1 + np.exp(-(a * logit(pp) + b))), {"a": a, "b": b}


def fit_iso(p, y):
    o = np.argsort(p)
    xs, ys = p[o], y[o].astype(float)
    blocks = [[ys[i], 1.0, xs[i], xs[i]] for i in range(len(ys))]  # mean, weight, lo, hi
    out = []
    for bl in blocks:
        out.append(bl)
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            m2, w2, l2, h2 = out.pop()
            m1, w1, l1, h1 = out.pop()
            out.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, l1, h2])
    his = np.array([b[3] for b in out])
    vals = np.array([b[0] for b in out])

    def f(pp):
        i = np.clip(np.searchsorted(his, pp, side="left"), 0, len(vals) - 1)
        return vals[i]
    return f, {"blocks": len(out)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    V, T = np.load(a.val), np.load(a.test)
    res = {}
    for j, q in enumerate(Q):
        vm, tm = V["yesno_valid"][:, j], T["yesno_valid"][:, j]
        pv, yv = V["yesno_pred"][vm, j], V["yesno_y"][vm, j]
        pt, yt = T["yesno_pred"][tm, j], T["yesno_y"][tm, j]
        r = {"none": {"val_ece": ece(pv, yv), "test_ece": ece(pt, yt), "test_brier": brier(pt, yt)}}
        for name, fit in (("platt", fit_platt), ("isotonic", fit_iso)):
            f, par = fit(pv, yv)
            r[name] = {"val_ece": ece(f(pv), yv), "test_ece": ece(f(pt), yt), "test_brier": brier(f(pt), yt),
                       "params": par}
        res[q] = r
    s = json.dumps(res, indent=1, default=float)
    print(s)
    if a.out:
        open(a.out, "w").write(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
