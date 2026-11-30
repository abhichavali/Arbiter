"""Count successes from eval traces (no model, CPU): per run, per task, per disturbance kind; paired wins.

    python scripts/envs/summarize.py RUN_DIR [RUN_DIR ...]
RUN_DIR is an eval --out directory (traces/disturbance_recovery/<method>.jsonl, disturbance_recovery__*.json).
Paired counts are printed for every pair of runs on the common episode ids.
"""
from __future__ import annotations

import collections
import glob
import itertools
import json
import sys
from pathlib import Path


def load(run: str) -> tuple[str, dict, float]:
    outs = {}
    for f in glob.glob(f"{run}/traces/disturbance_recovery/*.jsonl"):
        for line in open(f):
            if line.strip():
                o = json.loads(line)["outcome"]
                outs[o["episode_id"]] = o
    usd = 0.0
    for f in glob.glob(f"{run}/disturbance_recovery*.json"):
        r = json.loads(Path(f).read_text())
        for m in (r.get("methods") or r.get("results") or {}).values():
            if isinstance(m, dict):
                usd += float(((m.get("compute") or {}).get("stage_judge") or {}).get("usd", 0.0))
    return Path(run).name, outs, usd


def kind(o: dict) -> str:
    return o["disturbances"][0]["kind"] if o.get("disturbances") else o["episode_id"].rsplit("-", 1)[-1]


def main(argv) -> int:
    runs = [load(r) for r in argv]
    for name, outs, usd in runs:
        s = sum(bool(o["success"]) for o in outs.values())
        bt, bk = collections.Counter(), collections.Counter()
        nt, nk = collections.Counter(), collections.Counter()
        cell = collections.Counter()
        for o in outs.values():
            t, k = o.get("task", "?"), kind(o)
            nt[t] += 1
            nk[k] += 1
            bt[t] += bool(o["success"])
            bk[k] += bool(o["success"])
            cell[(t, k)] += bool(o["success"])
        dl = sum(any(d.get("fired_at_deadline") for d in o.get("disturbances", [])) for o in outs.values())
        print(f"{name}: {s}/{len(outs)}  judge ${usd:.2f}  deadline-fired {dl}")
        print("  by task: " + ", ".join(f"{t} {bt[t]}/{nt[t]}" for t in sorted(nt)))
        print("  by kind: " + ", ".join(f"{k} {bk[k]}/{nk[k]}" for k in sorted(nk)))
    for (a, A, _), (b, B, _) in itertools.combinations(runs, 2):
        common = sorted(set(A) & set(B))
        if not common:
            continue
        sa = sum(bool(A[e]["success"]) for e in common)
        sb = sum(bool(B[e]["success"]) for e in common)
        ao = sum(bool(A[e]["success"]) and not B[e]["success"] for e in common)
        bo = sum(bool(B[e]["success"]) and not A[e]["success"] for e in common)
        print(f"paired {a} vs {b} on {len(common)}: {sa} vs {sb}; {a}-only {ao}, {b}-only {bo}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
