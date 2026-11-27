"""Summarize closed-loop traces per method: success, per-task / per-disturbance success, switching behaviour
(starts, flapping, escalations, done calls), decision-reason histogram, chosen-skill histogram, slot-0 flag.

    python3 scripts/remote/trace_report.py RESULTS_DIR [RESULTS_DIR...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def main() -> int:
    by: dict[str, list] = defaultdict(list)
    for d in sys.argv[1:]:
        for f in sorted(Path(d, "traces", "disturbance_recovery").glob("*.jsonl")):
            for line in f.read_text().splitlines():
                if line.strip():
                    by[f.stem].append(json.loads(line))
    for m, rs in sorted(by.items()):
        o = [r["outcome"] for r in rs]
        n = len(o)
        succ = sum(x["success"] for x in o)
        task = defaultdict(lambda: [0, 0])
        kind = defaultdict(lambda: [0, 0])
        for x in o:
            task[x["task"]][0] += x["success"]
            task[x["task"]][1] += 1
            k = x["disturbances"][0]["kind"] if x["disturbances"] else "none"
            kind[k][0] += x["success"]
            kind[k][1] += 1
        why, acts, skills = Counter(), Counter(), Counter()
        for r in rs:
            sets = {s["version"]: {o_[0]: o_[1] for o_ in s["options"]} for s in r["trace"]["option_sets"]}
            for t in r["trace"]["ticks"]:
                acts[t["a"]] += 1
                if t["a"] != "continue":
                    why[(t.get("why") or "")[:28]] += 1
                    sk = sets.get(t.get("ver"), {}).get(t.get("o"))
                    if sk:
                        skills[sk] += 1
        slot0 = [x["episode_id"] for x in o if x.get("env_slot") == 0]
        mean = lambda k: sum((x.get(k) or 0) for x in o) / max(n, 1)  # noqa: E731
        print(f"== {m}: success {succ}/{n} = {succ / max(n, 1):.3f}  starts {mean('n_starts'):.1f} "
              f"flap {mean('flapping_rate'):.2f} esc {mean('n_escalations'):.1f} done {mean('n_done'):.1f} "
              f"recov {sum(all(d['recovered'] for d in x['disturbances']) for x in o if x['disturbances'])}/{n}")
        print("   by task:", {k: f"{v[0]}/{v[1]}" for k, v in task.items()})
        print("   by dist:", {k: f"{v[0]}/{v[1]}" for k, v in kind.items()})
        print("   actions:", dict(acts.most_common()), "\n   reasons:", dict(why.most_common(8)))
        print("   started skills:", dict(skills.most_common(10)))
        if slot0:
            s0 = [x for x in o if x.get("env_slot") == 0]
            print(f"   slot-0 episodes: {len(s0)} success {sum(x['success'] for x in s0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
