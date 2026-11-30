"""Per-cell demo counts: python3 -m cove.vla.demo_stats DEMO_DIR [DEMO_DIR ...] (reads episodes/*.json; stdlib only)."""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict


def main(dirs) -> dict:
    cells = defaultdict(lambda: [0, 0, 0])  # attempts, successes, steps in successes
    for d in dirs:
        for j in glob.glob(f"{d}/episodes/*.json"):
            m = json.load(open(j))
            c = cells[(m["task"], m["kind"])]
            c[0] += 1
            if m["success"]:
                c[1] += 1
                c[2] += int(m["steps"])
    tot = [sum(v[i] for v in cells.values()) for i in range(3)]
    for (t, k), (n, s, st) in sorted(cells.items()):
        print(f"{t:16s} {k:12s} {s:4d}/{n:<4d} steps {st}")
    print(f"TOTAL {tot[1]}/{tot[0]} successful, {tot[2]} steps in successful demos")
    return {f"{t}|{k}": v for (t, k), v in cells.items()}


if __name__ == "__main__":
    main(sys.argv[1:])
