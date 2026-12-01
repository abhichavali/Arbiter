"""Break eval failures down by perturbation type and failure label (diagnosis, boss 2026-12-01).

Reads episodes_v2.json written by train.py --rescore --episode_log (per-episode records of the eval re-run).
Perturbation type of an episode: push-only / bump-only / push+bump / none; plus delay (0-2 steps) and the spec's
start-case disturbance. Perception noise is on in every student episode (not a separate category).
Failure label (first that applies): fail_released (a perturbation hit while held, then not ok) / dropped (object not
held and not tipped at the end) / tipped (object tipped at the end) / failure_predicate (a terminate.failure fired) /
timeout / other.

    python scripts/envs/perturb_breakdown.py a/episodes_v2.json [b/episodes_v2.json ...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def ptype(r):
    p, b = r.get("n_push", 0), r.get("n_bump", 0)
    return "push+bump" if p and b else "push" if p else "bump" if b else "none"


def label(r):
    if r["ok"]:
        return "success"
    if r.get("held_hit"):
        return "fail_released"
    if r.get("end_tipped"):
        return "tipped"
    if r.get("end_present") is False:
        return "dropped(off-table)"
    if r.get("end_holding") is False:
        return "dropped/not held"
    if r.get("failed"):
        return "failure_predicate"
    if r.get("timeout"):
        return "timeout(held)"
    return "other"


def table(eps, key, title):
    tot, ok = Counter(), Counter()
    for r in eps:
        tot[key(r)] += 1
        ok[key(r)] += r["ok"]
    print(f"  {title}: " + "; ".join(f"{k} {ok[k]}/{tot[k]} ok ({ok[k] / tot[k]:.2f})" for k in sorted(tot)))


def main() -> int:
    for f in sys.argv[1:]:
        d = json.loads(Path(f).read_text())
        print(f"== {Path(f).parent.name}")
        for cond in ("nominal", "perturbed"):
            eps = d[cond]
            n = len(eps)
            s = sum(r["ok"] for r in eps)
            print(f" {cond}: {s}/{n} ok ({s / max(n, 1):.3f})")
            table(eps, ptype, "by perturbation type")
            table(eps, lambda r: f"delay{r.get('delay', 0)}", "by action delay")
            table(eps, lambda r: str(r.get("case_disturb")), "by start-case disturbance")
            fl = Counter(label(r) for r in eps if not r["ok"])
            print("  failures by label: " + ", ".join(f"{k} {v}" for k, v in fl.most_common()))
            cross = Counter((ptype(r), label(r)) for r in eps if not r["ok"])
            print("  failures type x label: " + ", ".join(f"{a}/{b} {v}" for (a, b), v in sorted(cross.items())))
            ff = Counter(x for r in eps for x in r.get("failure_fired", []))
            if ff:
                print("  failure predicates fired: " + ", ".join(f"{k} {v}" for k, v in ff.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
