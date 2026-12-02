"""Env-3 Arbiter-stage diagnosis (boss 2026-12-02, VALIDATION, CPU only): Arbiter run vs greedy on the same seeds.

    python scripts/envs/arbiter_diag.py <arbiter eval dir> <greedy eval dir> [plan config yaml]
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

KINDS = ["slip", "push", "ee_bump", "tip", "push_after_hover"]
TASKS = ["cup_in_sink", "glass_on_rack", "jar_to_shelf", "stack_lunchboxes"]


def load(d: Path):
    f = next(d.glob("traces/disturbance_recovery/*.jsonl"))
    out = {}
    for line in f.read_text().splitlines():
        r = json.loads(line)
        out[r["outcome"]["episode_id"]] = r
    return out


def starts(r):
    """(t, skill, kind, interrupted_running) for every option start."""
    tr = r["trace"]
    sets = {s["version"]: {o[0]: (o[1], o[2]) for o in s["options"]} for s in tr["option_sets"]}
    res = []
    for x in tr["ticks"]:
        if x.get("a") == "interrupt" and x.get("o"):
            sk, kind = sets.get(x.get("ver"), {}).get(x["o"], ("?", "?"))
            res.append((x["t"], sk, kind, x.get("cur") is not None))
    return res


def summarize(name, E):
    n = len(E)
    o = [r["outcome"] for r in E.values()]
    succ = sum(x["success"] for x in o)
    fails = [x for x in o if not x["success"]]
    to = sum(x["steps"] >= 900 for x in fails)
    esc = sum(x["n_escalations"] for x in o) / n
    nopt = sum(x.get("n_no_option", 0) for x in o) / n
    calls = [x["planner"]["calls"] for x in o]
    wait = sum(c * 145 / max(x["steps"], 1) for c, x in zip(calls, o)) / n
    st = [starts(r) for r in E.values()]
    nst = sum(len(s) for s in st) / n
    intr = sum(sum(1 for s in ss if s[3]) for ss in st) / n
    skills = Counter(s[1] for ss in st for s in ss)
    kinds = Counter(s[2] for ss in st for s in ss)
    print(f"## {name}: {succ}/{n}; failures {len(fails)} (timeouts at 900 steps {to}, other terminal {len(fails) - to}); "
          f"escalations/ep {esc:.1f}; no_option ticks/ep {nopt:.1f}; planner calls/ep {sum(calls) / n:.1f} "
          f"(x145 steps = {wait:.0%} of episode steps); option starts/ep {nst:.1f}, of which interrupting a running "
          f"skill {intr:.1f}/ep")
    print("   starts by skill:", dict(skills.most_common()))
    print("   starts by kind:", dict(kinds))
    return skills


def main() -> int:
    A, G = load(Path(sys.argv[1])), load(Path(sys.argv[2]))
    shared = sorted(set(A) & set(G))
    cell = defaultdict(lambda: [0, 0, 0])
    for e in shared:
        t, k = A[e]["outcome"]["task"], e.split("-", 2)[2]
        cell[(t, k)][0] += A[e]["outcome"]["success"]
        cell[(t, k)][1] += G[e]["outcome"]["success"]
        cell[(t, k)][2] += 1
    print("| task | " + " | ".join(KINDS) + " |  (arbiter/greedy of n)")
    print("|---|" + "---|" * len(KINDS))
    for t in TASKS:
        print(f"| {t} | " + " | ".join(f"{cell[(t, k)][0]}/{cell[(t, k)][1]} of {cell[(t, k)][2]}" for k in KINDS) + " |")
    a_only = sum(A[e]["outcome"]["success"] and not G[e]["outcome"]["success"] for e in shared)
    g_only = sum(G[e]["outcome"]["success"] and not A[e]["outcome"]["success"] for e in shared)
    print(f"paired: arbiter-only {a_only}, greedy-only {g_only}\n")
    sa = summarize("arbiter", {e: A[e] for e in shared})
    sg = summarize("greedy", {e: G[e] for e in shared})
    lib = set(sa) | set(sg)
    print("skills the arbiter never started:", sorted(s for s in lib if s not in sa))
    # interrupts of a running skill that greedy lets finish: arbiter interrupts per skill vs greedy finishes
    ai = Counter(s[1] for r in A.values() for s in starts(r) if s[3])
    gi = Counter(s[1] for r in G.values() for s in starts(r) if s[3])
    print("interrupting starts by NEW skill (arbiter):", dict(ai.most_common(8)))
    print("interrupting starts by NEW skill (greedy):", dict(gi.most_common(8)))
    # first started skill vs plan step 0 of each episode
    fa = Counter(starts(r)[0][1] if starts(r) else None for r in A.values())
    print("first start (arbiter):", dict(fa))
    return 0


if __name__ == "__main__":
    sys.exit(main())
