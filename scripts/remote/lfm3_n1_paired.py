"""N1 paired analysis (docs/D1_NOTES.md section 10): every N1 offline_eval JSON vs the M = 1 one, row-aligned on all
val rows (same val file md5), episode-cluster paired bootstrap, for each mean the JSON holds (the primary `saved`
= prob mean, and `saved_logitmean`). M = 1 has one member, so both its means equal its plain readout.

    python scripts/remote/lfm3_n1_paired.py OUT.json M1.json M2.json [M4.json ...]
"""
import json
import sys

import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cove.arbiter.offline_eval import cluster_bootstrap, episode_of, metric_table, paired_bootstrap

KEYS = ("top1", "regret", "choice_brier", "choice_ece", "goal_reached_brier", "on_track_brier", "no_option_brier")


def load(p):
    r = json.load(open(p))
    z = np.load(r["npz"], allow_pickle=False)
    return r, {k: z[k] for k in z.files}


def fns(a, v):
    return metric_table(a[f"q_{v}"], a["q_hat"], a["mask"], a[f"yn_{v}"], a["yesno_y"], a["yesno_valid"])


def main():
    out_path, ref_path, others = sys.argv[1], sys.argv[2], sys.argv[3:]
    r0, a0 = load(ref_path)
    groups = np.array([episode_of(s) for s in a0["state_ids"]])
    f0 = fns(a0, r0["primary"])
    out = {"ref": r0["name"], "n_rows": int(len(groups)), "n_episodes": int(len(np.unique(groups))),
           "tokens_per_state": {r0["name"]: r0.get("tokens_per_state")}, "table": {}, "paired_vs_ref": {}}
    out["table"][r0["name"]] = {k: v for k, v in cluster_bootstrap(f0, groups).items() if k in KEYS}
    for p in others:
        r, a = load(p)
        assert r["val_md5"] == r0["val_md5"] and (a["state_ids"] == a0["state_ids"]).all(), r["name"]
        out["tokens_per_state"][r["name"]] = r.get("tokens_per_state")
        for v in [r["primary"]] + [k for k in r["variants"] if k.endswith("mean")]:
            name = f"{r['name']}:{v}"
            f = fns(a, v)
            out["table"][name] = {k: x for k, x in cluster_bootstrap(f, groups).items() if k in KEYS}
            pb = paired_bootstrap(f, f0, groups, 1000, 0)
            out["paired_vs_ref"][f"{name} - {r0['name']}"] = {k: x for k, x in pb.items() if k in KEYS}
    json.dump(out, open(out_path, "w"), indent=2)
    for n, t in out["table"].items():
        print(f"{n:40s} " + " ".join(f"{k} {t[k]['value']:.4f}" for k in ("top1", "regret", "goal_reached_brier")))
    for n, t in out["paired_vs_ref"].items():
        print(f"{n:52s} " + " ".join(f"{k} {json.dumps(t[k])}" for k in ("top1", "regret")))


if __name__ == "__main__":
    main()
