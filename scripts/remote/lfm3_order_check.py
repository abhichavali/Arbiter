"""Order-sensitivity diagnostic and the two-pass permutation ensemble (docs/D1_NOTES.md section 10, N1).

Inputs: two offline_eval JSONs of the SAME adapter on the SAME val file, one in the stored (identity) order, one with
``--present-shuffle m`` (each row's options in a fixed shuffled order; its npz holds ``present_perm``). The shuffled
pass's per-option probabilities are mapped back to the stored order; reported: top-1 agreement of the two passes,
mean |dP|, top-1 / regret of each pass, and the two-pass average (mean of calibrated probabilities, saved
temperatures; yes/no probabilities averaged too), with an episode-cluster paired bootstrap vs the identity pass.

    python scripts/remote/lfm3_order_check.py OUT.json IDENTITY.json SHUFFLED.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cove.arbiter.offline_eval import cluster_bootstrap, episode_of, metric_table, paired_bootstrap  # noqa: E402

KEYS = ("top1", "regret", "choice_brier", "goal_reached_brier", "on_track_brier", "no_option_brier")


def load(p):
    r = json.load(open(p))
    z = np.load(r["npz"], allow_pickle=False)
    return r, {k: z[k] for k in z.files}


def unshuffle(q: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """q[row, j] is the option perm[row, j] (original index) -> original order."""
    out = np.zeros_like(q)
    for i in range(len(q)):
        k = perm[i] >= 0
        out[i, perm[i][k]] = q[i, :k.sum()]
    return out


def main():
    out_path, ida, shb = sys.argv[1], sys.argv[2], sys.argv[3]
    r0, a = load(ida)
    r1, b = load(shb)
    assert r0["val_md5"] == r1["val_md5"] and (a["state_ids"] == b["state_ids"]).all()
    assert r0.get("adapter_md5") == r1.get("adapter_md5") and "present_perm" in b and "present_perm" not in a
    v0, v1 = r0["primary"], r1["primary"]
    perm = b["present_perm"]
    m, qh = a["mask"], a["q_hat"]
    q0, q1 = a[f"q_{v0}"], unshuffle(b[f"q_{v1}"], perm)
    assert np.allclose(unshuffle(b["q_hat"], perm), qh, atol=1e-6), "un-permuted targets differ"
    assert np.array_equal(unshuffle(b["mask"].astype(float), perm) > 0, m)
    yy, yv = a["yesno_y"], a["yesno_valid"]
    y0, y1 = a[f"yn_{v0}"], b[f"yn_{v1}"]
    groups = np.array([episode_of(s) for s in a["state_ids"]])
    t0 = np.where(m, q0, -1).argmax(1)
    t1 = np.where(m, q1, -1).argmax(1)
    runs = {"identity": (q0, y0), "shuffled": (q1, y1), "two_pass_mean": ((q0 + q1) / 2 * m, (y0 + y1) / 2)}
    f = {k: metric_table(q, qh, m, y, yy, yv) for k, (q, y) in runs.items()}
    out = {"identity": r0["name"], "shuffled": r1["name"], "present_shuffle": r1.get("present_shuffle"),
           "adapter_md5": r0.get("adapter_md5"), "n_rows": int(len(qh)),
           "top1_agreement": float((t0 == t1).mean()), "mean_abs_dP": float(np.abs(q0 - q1)[m].mean()),
           "p90_abs_dP": float(np.quantile(np.abs(q0 - q1)[m], 0.9)),
           "table": {k: {x: y for x, y in cluster_bootstrap(fn, groups).items() if x in KEYS} for k, fn in f.items()},
           "paired_vs_identity": {k: {x: y for x, y in paired_bootstrap(f[k], f["identity"], groups, 1000, 0).items()
                                      if x in KEYS} for k in ("shuffled", "two_pass_mean")}}
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"top-1 agreement {out['top1_agreement']:.3f}  mean|dP| {out['mean_abs_dP']:.4f}  p90 {out['p90_abs_dP']:.4f}")
    for k, t in out["table"].items():
        print(f"{k:14s} " + " ".join(f"{x} {t[x]['value']:.4f}" for x in ("top1", "regret", "goal_reached_brier")))
    for k, t in out["paired_vs_identity"].items():
        print(f"{k} - identity: " + " ".join(f"{x} {t[x]['diff']:+.4f} [{t[x]['ci95'][0]:+.4f}, {t[x]['ci95'][1]:+.4f}]"
                                             for x in ("top1", "regret", "goal_reached_brier")))


if __name__ == "__main__":
    main()
