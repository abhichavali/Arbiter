"""Paired comparison on ALL val rows, aligned by row index (offline_eval.compare intersects unique state_ids: the
val file has 606 distinct state_ids among its 1,232 rows). Usage: python scripts/remote/glide_paired_rows.py REF.json OUT.json OTHER.json..."""
import json, sys
import numpy as np
from cove.arbiter.offline_eval import metric_table, paired_bootstrap, cluster_bootstrap, episode_of
ref_path, out_path, others = sys.argv[1], sys.argv[2], sys.argv[3:]
def load(p):
    r = json.load(open(p)); z = np.load(r["npz"], allow_pickle=False); v = r["primary"]
    a = {k: z[k] for k in z.files}
    return r, a, v
runs = [load(p) for p in [ref_path] + others]
r0, a0, _ = runs[0]
out = {"ref": r0["name"], "alignment": "row index (same val file md5)", "n_rows": int(len(a0["state_ids"])), "table": {}, "paired_vs_ref": {}}
fns = {}
for r, a, v in runs:
    assert r["val_md5"] == r0["val_md5"] and (a["state_ids"] == a0["state_ids"]).all(), r["name"]
    assert np.allclose(np.where(a["mask"], a["q_hat"], 0), np.where(a0["mask"], a0["q_hat"], 0)), r["name"]
    fns[r["name"]] = metric_table(a[f"q_{v}"], a["q_hat"], a["mask"], a[f"yn_{v}"], a["yesno_y"], a["yesno_valid"])
    out["table"][r["name"]] = {"variant": v, **{k: float(f(np.arange(len(a0["state_ids"])))) for k, f in fns[r["name"]].items()}}
groups = np.array([episode_of(s) for s in a0["state_ids"]])
for r, a, v in runs[1:]:
    out["paired_vs_ref"][f"{r['name']} - {r0['name']}"] = paired_bootstrap(fns[r["name"]], fns[r0["name"]], groups, 1000, 0)
json.dump(out, open(out_path, "w"), indent=2)
print(f"{'model':28s} {'top1':>7s} {'regret':>7s} {'c_brier':>8s} {'c_ece':>7s} {'ot_b':>7s} {'gr_b':>7s} {'no_b':>7s}")
for n, t in out["table"].items():
    print(f"{n:28s} {t['top1']:7.4f} {t['regret']:7.4f} {t['choice_brier']:8.4f} {t['choice_ece']:7.4f} {t['on_track_brier']:7.4f} {t['goal_reached_brier']:7.4f} {t['no_option_brier']:7.4f}")
for k, v in out["paired_vs_ref"].items():
    print(f"{k}: top1 {v['top1']['diff']:+.3f} [{v['top1']['ci95'][0]:+.3f},{v['top1']['ci95'][1]:+.3f}]  regret {v['regret']['diff']:+.4f} [{v['regret']['ci95'][0]:+.4f},{v['regret']['ci95'][1]:+.4f}]")
