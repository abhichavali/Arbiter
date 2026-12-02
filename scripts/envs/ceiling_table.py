"""Env-3 Arbiter-stage ceilings: per-cell (task x disturbance) success per method, totals (tip shown separately and
excluded in a second total), paired comparison on the shared episodes, wall time per episode.

    python scripts/envs/ceiling_table.py <eval root, e.g. /workspace/runs/envs/eval/env3_rl>
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

KINDS = ["slip", "push", "ee_bump", "tip", "push_after_hover"]
TASKS = ["cup_in_sink", "glass_on_rack", "jar_to_shelf", "stack_lunchboxes"]


def load(root: Path):
    out = {}
    for d in sorted(root.iterdir()):
        js = list(d.glob("disturbance_recovery__*.json"))
        tr = list(d.glob("traces/disturbance_recovery/*.jsonl"))
        if not js or not tr:
            continue
        j = json.loads(js[0].read_text())
        m = next(iter(j["methods"]))
        eps = {}
        for line in tr[0].read_text().splitlines():
            o = json.loads(line)["outcome"]
            kind = o["episode_id"].split("-", 2)[2]
            eps[o["episode_id"]] = (o["task"], kind, bool(o["success"]), o["steps"])
        out[m if m != "cove_arbiter" else f"cove_arbiter[{d.name}]"] = {"eps": eps, "wall_s": j["methods"][m].get("wall_s"), "dir": d.name,
                  "lat": j["config"]["eval"]["loop"].get("planner_latency_steps"),
                  "planner": j["config"]["eval"].get("planner")}
    return out


def main() -> int:
    root = Path(sys.argv[1])
    R = load(root)
    for m, r in R.items():
        eps = r["eps"]
        n = len(eps)
        cell = defaultdict(lambda: [0, 0])
        for t, k, s, _ in eps.values():
            cell[(t, k)][0] += s
            cell[(t, k)][1] += 1
        print(f"## {m}  ({r['dir']}; planner {r['planner']}, latency {r['lat']} steps; {n} episodes; "
              f"wall {r['wall_s']:.0f} s = {r['wall_s'] / max(n, 1):.1f} s/episode)")
        print("| task | " + " | ".join(KINDS) + " | task total |")
        print("|---|" + "---|" * (len(KINDS) + 1))
        for t in TASKS:
            row = [f"{cell[(t, k)][0]}/{cell[(t, k)][1]}" if cell[(t, k)][1] else "-" for k in KINDS]
            ts = sum(cell[(t, k)][0] for k in KINDS)
            tn = sum(cell[(t, k)][1] for k in KINDS)
            print(f"| {t} | " + " | ".join(row) + f" | {ts}/{tn} |")
        ks = [f"{sum(cell[(t, k)][0] for t in TASKS)}/{sum(cell[(t, k)][1] for t in TASKS)}" for k in KINDS]
        tot = sum(s for _, _, s, _ in eps.values())
        notip = [(s) for _, k, s, _ in eps.values() if k != "tip"]
        print("| kind total | " + " | ".join(ks) + f" | {tot}/{n} = {tot / max(n, 1):.3f} |")
        print(f"- total {tot}/{n} = {tot / max(n, 1):.3f}; excluding tip {sum(notip)}/{len(notip)} = "
              f"{sum(notip) / max(len(notip), 1):.3f}\n")
    ms = list(R)
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            a, b = R[ms[i]]["eps"], R[ms[j]]["eps"]
            shared = sorted(set(a) & set(b))
            if not shared:
                continue
            sa = sum(a[e][2] for e in shared)
            sb = sum(b[e][2] for e in shared)
            only_a = sum(a[e][2] and not b[e][2] for e in shared)
            only_b = sum(b[e][2] and not a[e][2] for e in shared)
            print(f"- paired on {len(shared)} shared episodes: {ms[i]} {sa} vs {ms[j]} {sb} "
                  f"(diff {(sa - sb) / len(shared):+.3f}; discordant {only_a} vs {only_b})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
