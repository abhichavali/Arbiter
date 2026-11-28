"""CPU-only impact report for LabelConfig.no_progress_success_credit (k) on an existing branch cache.

Reads the dataset root (states/, branches/, episodes) written by cove.data.collect + cove.data.branch, and
optionally a labels JSONL written by cove.data.label. Reports:

1. Rollouts that succeeded (own done_when) with chunk progress dc <= eps AND chunk + follow-up progress
   dh <= eps (exactly the rollouts the rule changes), as a share of all rollouts, by skill and by
   (task, episode disturbance kind).
2. States whose RUNNING option is ``--skill`` (default regrasp): mean q(running option) and mean on_track
   under k = 1 (current labels) and k = 0. q and on_track are recomputed from the cache with the same
   functions as cove/data/label.py; on_track here is against ALL other branched options of the state (the
   labeler uses random option subsets, so per-example values differ; with --labels the stored k = 1 means
   are printed alongside as a cross-check).

  python scripts/remote/label_rule_impact.py --root /workspace/data/merged_v3 [--labels .../labels/v3/train.jsonl]
      [--skill regrasp] [--k 0.0] [--json out.json]
Writes nothing into the dataset.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from cove.core.io import from_dict
from cove.core.types import ESCALATE_SKILL, BranchResult
from cove.data.branch import params_hash
from cove.data.config import LabelConfig, load_config
from cove.data.label import on_track_value, rollout_values
from cove.data.storage import Layout, done_episodes, iter_states, read_jsonl


def state_results(lay: Layout, rec) -> list[BranchResult]:
    p = lay.branch_file(rec.episode_id, rec.state_id)
    if not Path(p).exists():
        return []
    latest: dict[tuple[str, str], BranchResult] = {}
    for row in read_jsonl(p):
        br = from_dict(BranchResult, row["result"])
        k = (br.skill, params_hash(br.params))
        if k not in latest or br.skill_version >= latest[k].skill_version:
            latest[k] = br  # newest skill version of each grounded option
    return list(latest.values())


def no_progress_mask(br: BranchResult, eps: float) -> np.ndarray:
    s = np.asarray(br.success, bool)
    dh = np.asarray(br.progress, float)
    dc = np.asarray(br.effects.get("chunk_progress", dh), float)
    return s & (dc <= eps) & (dh <= eps)


def analyse(root: str, labels: str | None = None, skill: str = "regrasp", k: float = 0.0,
            label_cfg: LabelConfig | None = None) -> dict[str, Any]:
    lay = Layout(root)
    lc0 = label_cfg or load_config().label
    lc1 = dataclasses.replace(lc0, no_progress_success_credit=1.0)
    lck = dataclasses.replace(lc0, no_progress_success_credit=k)
    eps = lc0.regress_eps
    eps_meta = done_episodes(root)
    by_skill = defaultdict(lambda: [0, 0])  # [affected rollouts, rollouts]
    by_cell = defaultdict(lambda: [0, 0])
    tot = [0, 0]
    run_q = {"k1": [], "k": []}
    run_ot = {"k1": [], "k": []}
    n_states = n_missing = 0
    for rec, meta in iter_states(root):
        n_states += 1
        res = state_results(lay, rec)
        if not res:
            n_missing += 1
            continue
        task = meta.get("task", "?")
        kind = (eps_meta.get(rec.episode_id) or {}).get("disturbance") or "none"
        for br in res:
            m = no_progress_mask(br, eps)
            a, n = int(m.sum()), int(len(m))
            for d, key in ((by_skill, br.skill), (by_cell, f"{task}|{kind}")):
                d[key][0] += a
                d[key][1] += n
            tot[0] += a
            tot[1] += n
        if rec.current_skill == skill:
            cur_h = params_hash(rec.current_params or {})
            skills = [br.skill for br in res]
            ci = next((i for i, br in enumerate(res) if br.skill == skill and params_hash(br.params) == cur_h), None)
            if ci is None:
                continue
            for tag, lc in (("k1", lc1), ("k", lck)):
                q = np.array([float(rollout_values(br, lc).mean()) for br in res])
                run_q[tag].append(float(q[ci]))
                run_ot[tag].append(on_track_value(q, skills, ci, lc))
    share = lambda v: (v[0] / v[1]) if v[1] else float("nan")  # noqa: E731
    out: dict[str, Any] = {
        "root": root, "k": k, "eps": eps, "states": n_states, "states_without_branches": n_missing,
        "rollouts": tot[1], "affected_rollouts": tot[0], "affected_share": share(tot),
        "by_skill": {s: {"affected": v[0], "rollouts": v[1], "share": share(v)} for s, v in sorted(by_skill.items())},
        "by_task_disturbance": {c: {"affected": v[0], "rollouts": v[1], "share": share(v)}
                                for c, v in sorted(by_cell.items())},
        "running_skill": skill, "running_states": len(run_q["k1"]),
        "running_q_mean": {"k=1": _mean(run_q["k1"]), f"k={k}": _mean(run_q["k"])},
        "running_on_track_mean": {"k=1": _mean(run_ot["k1"]), f"k={k}": _mean(run_ot["k"])},
        "running_on_track_gt_0.5": {"k=1": _frac(run_ot["k1"]), f"k={k}": _frac(run_ot["k"])},
    }
    if labels:
        qs, ots = [], []
        for row in read_jsonl(Path(labels)):
            cid = row.get("current_option_id")
            if not cid:
                continue
            ids = [o["id"] for o in row["options"]]
            if cid not in ids:
                continue
            i = ids.index(cid)
            if row["options"][i]["skill"] != skill:
                continue
            qs.append(float(row["q_hat"][i]))
            if row.get("on_track") is not None:
                ots.append(float(row["on_track"]))
        out["labels_file"] = {"path": labels, "examples_running_skill": len(qs), "q_mean": _mean(qs),
                              "on_track_mean": _mean(ots), "on_track_gt_0.5": _frac(ots)}
    return out


def _mean(v):
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float("nan")


def _frac(v):
    v = [x for x in v if x == x]
    return float(np.mean([x > 0.5 for x in v])) if v else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dataset root (states/, branches/)")
    ap.add_argument("--labels", default=None, help="labels jsonl (optional cross-check of stored k=1 values)")
    ap.add_argument("--skill", default="regrasp")
    ap.add_argument("--k", type=float, default=0.0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    out = analyse(a.root, a.labels, a.skill, a.k)
    txt = json.dumps(out, indent=1)
    print(txt)
    if a.json:
        Path(a.json).write_text(txt)


if __name__ == "__main__":
    main()
