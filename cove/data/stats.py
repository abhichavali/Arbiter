"""Dataset diagnostics for co-evolution step 1 ("Diagnose"), as a JSON report a
skill-author VLM prompt can consume.

Per state, q_hat of every branched pool option (label.py formula). Reported:
- distribution of the per-state best q_hat (excluding retreat_and_hold / escalate),
- vocabulary gaps: states where no option exceeds ``gap_thresh``, grouped by
  disturbance kind, source tag, task stage, and the dominant rollout failure label,
  with example states (subgoal text + what was tried),
- per-skill usefulness (fraction of states where it is the argmax, mean q, failure mix),
- confusable skill pairs: distinct skills whose best groundings are both good
  (>= ``good_thresh``) and within ``delta`` of each other in many states (README
  admission: distinguishability margin delta).

CLI: ``python -m cove.data.stats --root DATA [--out report.json]``
"""
from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np

from cove.core.types import ESCALATE_SKILL, SAFE_SKILL
from cove.data.branch import branch_key
from cove.data.config import DataConfig
from cove.data.label import Labeler
from cove.data.storage import Layout, iter_states, write_json
from cove.skills.library import SkillLibrary


def dataset_report(library: SkillLibrary, cfg: DataConfig, root: str, gap_thresh: float | None = None,
                   good_thresh: float | None = None, delta: float = 0.1, max_examples: int = 20) -> dict[str, Any]:
    lc = cfg.label
    gap_thresh = lc.no_option_thresh if gap_thresh is None else gap_thresh
    good_thresh = lc.good_thresh if good_thresh is None else good_thresh
    lab = Labeler(library, cfg, root)
    exclude = {SAFE_SKILL, ESCALATE_SKILL}
    best_qs: list[float] = []
    groups: dict[str, dict[str, list[bool]]] = {k: defaultdict(list) for k in ("disturbance", "source", "stage",
                                                                               "failure", "task", "split")}
    gaps: list[dict[str, Any]] = []
    skill_arg = Counter()
    skill_q: dict[str, list[float]] = defaultdict(list)
    skill_fail: dict[str, Counter] = defaultdict(Counter)
    skill_succ: dict[str, list[float]] = defaultdict(list)
    pair_close: Counter = Counter()
    pair_both: Counter = Counter()
    pair_diff: dict[tuple[str, str], list[float]] = defaultdict(list)
    n_states = 0
    for rec, meta in iter_states(root):
        got = lab.pooled(rec, meta)
        if got is None or not got[0]:
            continue
        pool, ev = got
        res = lab.cache.results(rec)
        n_states += 1
        fails = Counter()
        best_by_skill: dict[str, float] = {}
        for x in pool:
            s, p = x.step
            skill_q[s].append(x.q)
            br = res[branch_key(s, library.card(s).version, p)]
            for f in br.failure:
                skill_fail[s][f or "none"] += 1
                fails[f or "none"] += 1
            skill_succ[s].append(float(np.mean(br.success)))
            best_by_skill[s] = max(best_by_skill.get(s, 0.0), x.q)
        cand = [x for x in pool if x.step[0] not in exclude]
        best = max(cand, key=lambda x: x.q) if cand else None
        bq = best.q if best else 0.0
        best_qs.append(bq)
        if best is not None:
            skill_arg[best.step[0]] += 1
        gap = bq < gap_thresh
        dom = next((f for f, _ in fails.most_common() if f != "none"), "none")
        keys = {"disturbance": rec.disturbance or "none", "source": rec.source, "stage": str(meta.get("stage")),
                "failure": dom, "task": meta.get("task", "?"), "split": rec.split}
        for g, k in keys.items():
            groups[g][k].append(gap)
        if gap and len(gaps) < max_examples:
            gaps.append({"state_id": rec.state_id, "task": meta.get("task"), "goal": rec.goal,
                         "subgoal": rec.subgoal, "disturbance": rec.disturbance, "frames_path": rec.frames_path,
                         "best_option": {"skill": best.step[0], "params": best.step[1], "q": round(bq, 3)} if best else None,
                         "failures": dict(fails), "running": rec.current_skill})
        good = {s: q for s, q in best_by_skill.items() if s not in exclude and q >= good_thresh}
        for a, b in itertools.combinations(sorted(good), 2):
            pair_both[(a, b)] += 1
            pair_diff[(a, b)].append(abs(good[a] - good[b]))
            if abs(good[a] - good[b]) < delta:
                pair_close[(a, b)] += 1
    bq = np.asarray(best_qs) if best_qs else np.zeros(0)
    hist, edges = np.histogram(bq, bins=10, range=(0, 1))
    grp = {g: {k: {"n": len(v), "gap_frac": float(np.mean(v))} for k, v in sorted(d.items())}
           for g, d in groups.items()}
    skills = {}
    for c in library.cards():
        s = c.name
        skills[s] = {"argmax_frac": skill_arg[s] / max(n_states, 1), "mean_q": float(np.mean(skill_q[s])) if skill_q[s] else None,
                     "n_branched": len(skill_q[s]), "chunk_success_rate": float(np.mean(skill_succ[s])) if skill_succ[s] else None,
                     "failures": dict(skill_fail[s]), "source": c.source, "version": c.version, "held_out": c.held_out}
    pairs = sorted(({"a": a, "b": b, "n_both_good": pair_both[(a, b)], "n_close": pair_close[(a, b)],
                     "frac_close": pair_close[(a, b)] / pair_both[(a, b)],
                     "mean_abs_diff": float(np.mean(pair_diff[(a, b)]))} for a, b in pair_both),
                   key=lambda r: -r["n_close"])
    gap_frac = float(np.mean(bq < gap_thresh)) if len(bq) else 0.0
    summary = [f"{n_states} states; vocabulary-gap rate {gap_frac:.1%} (best q < {gap_thresh})."]
    for k, v in grp["disturbance"].items():
        summary.append(f"disturbance={k}: n={v['n']} gap={v['gap_frac']:.1%}")
    for k, v in grp["failure"].items():
        summary.append(f"dominant failure={k}: n={v['n']} gap={v['gap_frac']:.1%}")
    useless = [s for s, v in skills.items() if v["n_branched"] and v["argmax_frac"] == 0 and s not in exclude]
    if useless:
        summary.append(f"never the best option: {', '.join(useless)}")
    for p in pairs[:5]:
        if p["n_close"]:
            summary.append(f"confusable: {p['a']} vs {p['b']} within {delta} in {p['n_close']}/{p['n_both_good']} states")
    return {
        "library_version": library.version, "n_states": n_states, "gap_thresh": gap_thresh, "good_thresh": good_thresh,
        "delta": delta,
        "best_q": {"hist": hist.tolist(), "edges": edges.tolist(),
                   "quantiles": {str(q): float(np.quantile(bq, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(bq) else {}},
        "vocab_gap": {"frac": gap_frac, "by": grp, "examples": gaps},
        "skills": skills, "confusable_pairs": pairs, "summary": summary,
    }


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    from cove.data.cli import base_parser, load_cfg, load_library

    ap = base_parser("Dataset diagnostics (vocabulary gaps, skill usefulness, confusable pairs).", sim=False)
    ap.add_argument("--out", default=None)
    ap.add_argument("--delta", type=float, default=0.1)
    args = ap.parse_args(argv)
    cfg = load_cfg(args)
    lib = load_library(args.library or cfg.library, cfg.privileged_skills)
    rep = dataset_report(lib, cfg, args.root, delta=args.delta)
    out = args.out or str(Layout(args.root).p(f"reports/stats_v{lib.version}.json"))
    from pathlib import Path
    write_json(Path(out), rep)
    print("\n".join(rep["summary"]))
    return rep


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
