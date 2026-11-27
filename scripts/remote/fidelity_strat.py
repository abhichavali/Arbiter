"""Stratified branching-fidelity check on Isaac (REMOTE ONLY): replay stored snapshots + recorded actions and
compare to the recorded trace, per category of what happens in the replay window.

    $COVE_PY scripts/remote/fidelity_strat.py --root /workspace/data/v1 --per-cat 10 --horizon 60 --out fid.json

Categories (first match): disturb_<kind> (a disturbance event in [t0-8, t0+horizon)), hold (gripper closed on
something at t0: 3 mm < width < 75 mm), free (no contact expected). Per replay: max |dpos| over objects+TCP+time
(as cove.data.branch.fidelity_check), the end-of-window max object divergence, and "qualitative" = some object's
end position differs by > 5 cm or its present/absent status differs (e.g. fell off the counter).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--per-cat", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from cove.core.io import from_dict, load_snapshot
    from cove.core.types import Disturbance
    from cove.data.backends import make_sim
    from cove.data.config import load_config
    from cove.data.storage import Layout, iter_states, load_arrays

    cfg = load_config()
    lay = Layout(a.root)
    traces: dict[str, dict] = {}
    cats: dict[str, list] = defaultdict(list)
    for rec, meta in iter_states(a.root):
        p = lay.trace_path(rec.episode_id)
        if not p.exists():
            continue
        if rec.episode_id not in traces:
            traces[rec.episode_id] = load_arrays(p)
        tr = traces[rec.episode_id]
        t0 = rec.step
        if t0 + a.horizon > len(tr["actions"]):
            continue
        ev = [(int(s), json.loads(str(js))) for s, js in zip(tr["event_steps"], tr["event_json"])]
        near = [d for s, d in ev if t0 - 8 <= s < t0 + a.horizon]
        g = float(tr["grip"][max(t0 - 1, 0)])
        cat = f"disturb_{near[0]['kind']}" if near else ("hold" if 0.003 < g < 0.075 else "free")
        cats[cat].append(rec)
    rng = np.random.default_rng(a.seed)
    pick = {c: [v[i] for i in rng.permutation(len(v))[: a.per_cat]] for c, v in cats.items()}
    print({c: (len(cats[c]), len(v)) for c, v in pick.items()}, flush=True)
    sim = make_sim("isaac", a.num_envs, cfg.collect.scene, None, cameras=False)
    tz = sim.scene_info().table_z
    rows = []
    for c, recs in pick.items():
        for rec in recs:
            tr = traces[rec.episode_id]
            snap = load_snapshot(lay.p(rec.snapshot_path))
            t0 = snap.step
            ids = list(range(sim.num_envs))
            sim.restore(snap, ids)
            evs = defaultdict(list)
            for s, js in zip(tr["event_steps"], tr["event_json"]):
                evs[int(s)].append(from_dict(Disturbance, json.loads(str(js))))
            mx = 0.0
            for i in range(a.horizon):
                s = t0 + i
                if i > 0:
                    for d in evs.get(s, []):
                        sim.disturb(d, ids)
                full = np.repeat(tr["actions"][s][None], sim.num_envs, 0)
                sim.step(full)
                st = sim.state()
                mx = max(mx, float(np.abs(st.obj_pos[1:] - tr["obj_pos"][s][None]).max()),
                         float(np.abs(st.ee_pos[1:] - tr["ee_pos"][s][None]).max()))  # env 0 excluded (slot-0 bug)
            ref = tr["obj_pos"][t0 + a.horizon - 1]
            st_all = st
            dend = np.linalg.norm(st.obj_pos[1:] - ref[None], axis=-1)  # (B-1, M), env 0 excluded
            pres = st.obj_pos[1:, :, 2] > tz - 0.5
            pres_ref = ref[:, 2] > tz - 0.5
            qual = bool((dend > 0.05).any() or (pres != pres_ref[None]).any())
            spread = float(np.linalg.norm(st.obj_pos[1:] - st.obj_pos[1:2], axis=-1).max())
            worst = int(np.unravel_index(np.argmax(dend), dend.shape)[1])
            d0 = float(np.linalg.norm(st_all.obj_pos[0] - ref, axis=-1).max())
            rows.append({"state_id": rec.state_id, "cat": c, "max_div": mx, "env0_end_div": d0, "end_div": float(dend.max()),
                         "qualitative": qual, "copy_spread_end": spread, "worst_obj": sim.scene_info().objects[worst].name,
                         "frac_copies_qual": float(((dend > 0.05).any(1) | (pres != pres_ref[None]).any(1)).mean())})
            print(json.dumps(rows[-1]), flush=True)
    summ = {}
    for c in sorted({r["cat"] for r in rows}) + ["ALL"]:
        rs = [r for r in rows if c == "ALL" or r["cat"] == c]
        m = np.array([r["max_div"] for r in rs])
        summ[c] = {"n": len(rs), "median_mm": float(np.median(m) * 1e3), "p90_mm": float(np.quantile(m, 0.9) * 1e3),
                   "max_mm": float(m.max() * 1e3), "frac_gt_5mm": float((m > 0.005).mean()),
                   "frac_qualitative": float(np.mean([r["qualitative"] for r in rs]))}
    out = {"horizon": a.horizon, "num_envs_copies": a.num_envs, "summary": summ, "rows": rows}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(summ, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
    sys.exit(0)
