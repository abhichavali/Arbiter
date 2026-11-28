"""Merge the per-block disturbance_recovery results of ONE pre-declared paired design into a single DERIVED
result JSON (both arms, all blocks) so cove.eval.gates / cove.eval.report can read the full n.

Source files are not modified. Metrics are recomputed from the per-episode trace outcomes with the same
functions the runner uses (summarize_outcomes, paired, decompose).

    python scripts/remote/merge_block_results.py --out DIR --variant NAME BLOCK_DIR [BLOCK_DIR ...]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from cove.eval.experiments import paired, summarize_outcomes
from cove.eval.gates import decompose


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--reference", default="cove_arbiter")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--good-thresh", type=float, default=0.5)
    a = ap.parse_args()
    outcomes: dict[str, list] = {}
    traces: dict[str, list] = {}
    meta: dict[str, dict] = {}
    sources, md5s = [], set()
    base = None
    for d in a.dirs:
        rj = sorted(glob.glob(f"{d}/disturbance_recovery__*.json"))
        assert len(rj) == 1, (d, rj)
        res = json.loads(Path(rj[0]).read_text())
        base = base or res
        sources.append(rj[0])
        md5s.add((res.get("provenance") or {}).get("code_md5"))
        for m, b in res["methods"].items():
            if b.get("available"):
                meta.setdefault(m, b)
        for f in sorted(glob.glob(f"{d}/traces/disturbance_recovery/*.jsonl")):
            m = Path(f).stem
            for line in Path(f).read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    outcomes.setdefault(m, []).append(r["outcome"])
                    traces.setdefault(m, []).append(r["trace"])
    methods = {}
    for m, outs in outcomes.items():
        order = sorted(range(len(outs)), key=lambda i: outs[i]["episode_id"])
        o = [outs[i] for i in order]
        t = [traces[m][i] for i in order]
        ids = [x["episode_id"] for x in o]
        assert len(ids) == len(set(ids)), f"duplicate episodes in {m}"
        b = meta[m]
        methods[m] = {"available": True, "privileged": b.get("privileged"), "labels": b.get("labels"),
                      "spec": b.get("spec"), **summarize_outcomes(o, a.n_boot),
                      "decomposition": decompose(o, t, a.good_thresh), "episodes": ids}
        outcomes[m] = o
    pairs = {}
    ref = a.reference
    for m in methods:
        if m != ref and ref in methods:
            pairs[f"{ref} - {m}"] = paired(outcomes[ref], outcomes[m], a.n_boot)
    res = {k: base[k] for k in ("schema", "experiment", "exp_id", "backend", "level", "skill_sources", "split",
                                "privileged_skills", "finding", "smoke", "stamp", "isaac_slot0_idle", "planner_stage",
                                "goal_source") if k in base}
    res.update({"variant": a.variant, "derived": True, "derived_from": sources, "code_md5_of_sources": sorted(map(str, md5s)),
                "config": base.get("config"), "seeds": sorted({int(x["seed"]) for o in outcomes.values() for x in o}),
                "reference": ref, "methods": methods, "paired": pairs,
                "privileged_methods": [k for k, v in methods.items() if v.get("privileged")]})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"disturbance_recovery__{a.variant}.json"
    p.write_text(json.dumps(res, indent=1, default=str))
    print(f"wrote {p}: " + ", ".join(f"{m} n={v['n']}" for m, v in methods.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
