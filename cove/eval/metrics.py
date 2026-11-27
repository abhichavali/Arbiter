"""Arbiter evaluation metrics: ECE, Brier, top-1 choice accuracy, regret, reliability data.

All functions take numpy arrays. Labels may be soft (Q_hat in [0, 1] from
branching); ECE then compares mean predicted vs mean label per bin (the
standard binned estimator generalised to soft targets).

Gate (README): ECE < ~0.1 per question.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class Reliability:
    bin_lo: np.ndarray  # (n_bins,)
    bin_hi: np.ndarray
    conf: np.ndarray  # mean predicted prob per bin (nan if empty)
    freq: np.ndarray  # mean label per bin (nan if empty)
    count: np.ndarray  # (n_bins,) int

    def as_dict(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("bin_lo", "bin_hi", "conf", "freq", "count")}


def _flat(p, y, mask=None):
    p = np.asarray(p, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()
    if mask is not None:
        m = np.asarray(mask, bool).ravel()
        p, y = p[m], y[m]
    ok = np.isfinite(p) & np.isfinite(y)
    return p[ok], y[ok]


def reliability(p, y, mask=None, n_bins: int = 10) -> Reliability:
    p, y = _flat(p, y, mask)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    sp = np.bincount(idx, weights=p, minlength=n_bins)
    sy = np.bincount(idx, weights=y, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        conf = np.where(count > 0, sp / np.maximum(count, 1), np.nan)
        freq = np.where(count > 0, sy / np.maximum(count, 1), np.nan)
    return Reliability(edges[:-1], edges[1:], conf, freq, count)


def ece(p, y, mask=None, n_bins: int = 10) -> float:
    """Binned expected calibration error: sum_b (n_b / N) |mean p_b - mean y_b|."""
    r = reliability(p, y, mask, n_bins)
    n = r.count.sum()
    if n == 0:
        return float("nan")
    ok = r.count > 0
    return float(np.sum(r.count[ok] / n * np.abs(r.conf[ok] - r.freq[ok])))


def brier(p, y, mask=None) -> float:
    p, y = _flat(p, y, mask)
    return float(np.mean((p - y) ** 2)) if p.size else float("nan")


def _masked_argmax(a, mask):
    a = np.where(mask, a, -np.inf)
    return np.argmax(a, axis=-1)


def top1_accuracy(q_pred, q_hat, mask=None) -> float:
    """Fraction of states where argmax q_pred == argmax q_hat (oracle best option).

    Ties in q_hat: counted correct if q_pred's argmax is any of the tied-best options.
    """
    q_pred, q_hat = np.asarray(q_pred, float), np.asarray(q_hat, float)
    mask = np.ones_like(q_pred, bool) if mask is None else np.asarray(mask, bool)
    chosen = _masked_argmax(q_pred, mask)
    best = np.where(mask, q_hat, -np.inf).max(-1)
    picked = np.take_along_axis(q_hat, chosen[:, None], 1)[:, 0]
    return float(np.mean(picked >= best - 1e-9))


def regret(q_pred, q_hat, mask=None) -> np.ndarray:
    """Per-state regret vs oracle: q_hat[oracle] - q_hat[chosen] (>= 0)."""
    q_pred, q_hat = np.asarray(q_pred, float), np.asarray(q_hat, float)
    mask = np.ones_like(q_pred, bool) if mask is None else np.asarray(mask, bool)
    chosen = _masked_argmax(q_pred, mask)
    best = np.where(mask, q_hat, -np.inf).max(-1)
    return best - np.take_along_axis(q_hat, chosen[:, None], 1)[:, 0]


def arbiter_metrics(q_pred, q_hat, mask, yesno_pred, yesno_y, yesno_valid=None, n_bins: int = 10,
                    names: Sequence[str] = ("on_track", "goal_reached", "no_option")) -> dict:
    """All metrics for one eval set. Returns a JSON-able dict."""
    out: dict = {
        "n_states": int(np.asarray(q_pred).shape[0]),
        "choice": {
            "ece": ece(q_pred, q_hat, mask, n_bins),
            "brier": brier(q_pred, q_hat, mask),
            "top1": top1_accuracy(q_pred, q_hat, mask),
            "regret_mean": float(np.mean(regret(q_pred, q_hat, mask))),
            "reliability": reliability(q_pred, q_hat, mask, n_bins).as_dict(),
        },
    }
    yv = np.ones_like(np.asarray(yesno_y), bool) if yesno_valid is None else np.asarray(yesno_valid, bool)
    for j, k in enumerate(names):
        pj, yj, vj = np.asarray(yesno_pred)[:, j], np.asarray(yesno_y)[:, j], yv[:, j]
        out[k] = {"ece": ece(pj, yj, vj, n_bins), "brier": brier(pj, yj, vj),
                  "acc@0.5": float(np.mean((pj[vj] > 0.5) == (yj[vj] > 0.5))) if vj.any() else float("nan"),
                  "reliability": reliability(pj, yj, vj, n_bins).as_dict()}
    return out


# ------------------------------------------------------------------ bootstrap CIs (experiments)
def bootstrap_ci(x, stat=np.mean, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of ``stat`` over the first axis (NaNs dropped). (nan, nan) if empty."""
    a = np.asarray(x, float)
    a = a[np.isfinite(a)] if a.ndim == 1 else a
    if len(a) == 0:
        return float("nan"), float("nan")
    if len(a) == 1:
        v = float(stat(a))
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    vals = np.array([stat(a[i]) for i in idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def summarize(x, n_boot: int = 2000, seed: int = 0) -> dict:
    """{"mean", "ci95": [lo, hi], "n"} with NaN/None dropped."""
    a = np.asarray([np.nan if v is None else v for v in x], float)
    a = a[np.isfinite(a)]
    lo, hi = bootstrap_ci(a, n_boot=n_boot, seed=seed)
    return {"mean": float(a.mean()) if a.size else float("nan"), "ci95": [lo, hi], "n": int(a.size)}


def paired_diff(a, b, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired (same seeds / disturbance schedules) difference a - b with a bootstrap CI over pairs."""
    x = np.asarray([np.nan if v is None else v for v in a], float)
    y = np.asarray([np.nan if v is None else v for v in b], float)
    if x.shape != y.shape:
        raise ValueError(f"paired_diff needs aligned samples, got {x.shape} vs {y.shape}")
    ok = np.isfinite(x) & np.isfinite(y)
    d = x[ok] - y[ok]
    lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
    return {"mean": float(d.mean()) if d.size else float("nan"), "ci95": [lo, hi], "n": int(d.size)}


def metric_bootstrap(fn, arrays: Sequence[np.ndarray], n_boot: int = 500, seed: int = 0) -> dict:
    """Bootstrap a metric ``fn(*arrays) -> float`` by resampling rows (states) jointly."""
    n = len(arrays[0])
    v = float(fn(*arrays)) if n else float("nan")
    if n < 2:
        return {"mean": v, "ci95": [v, v], "n": n}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        vals.append(fn(*[a[i] for a in arrays]))
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    return {"mean": v, "ci95": [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if vals.size
            else [float("nan")] * 2, "n": n}
