"""Judged (sonnet_stage) vs privileged stage over time, from closed-loop traces (scoring only).

    python3 scripts/remote/stage_disagreement.py RESULTS_DIR
For each method: fraction of Arbiter ticks whose current judged stage differs from the true checkpoint level,
split into under-call (judged < true) / over-call; mean judge calls per episode; success with vs without any
long (>= 2 s) disagreement episode.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

N_STAGES = {"put_mug_in_bin": 3, "stack_blocks": 3, "mug_on_plate": 2, "block_to_shelf": 2}


def main() -> int:
    for f in sorted(Path(sys.argv[1], "traces", "disturbance_recovery").glob("*.jsonl")):
        tot = under = over = 0
        calls = []
        long_dis = defaultdict(list)
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            o, tr = r["outcome"], r["trace"]
            hist = [h for h in (tr.get("stage_judge") or []) if h.get("stage") is not None]
            calls.append(len(tr.get("stage_judge") or []))
            n = N_STAGES.get(o["task"], 3)
            run = longest = 0
            for t in tr["ticks"]:
                prev = [h for h in hist if h["step"] <= t["t"]]
                if not prev:
                    continue
                js = min(prev[-1]["stage"], n)
                ts = min(round(t["lvl"] * n), n)
                tot += 1
                if js < ts:
                    under += 1
                elif js > ts:
                    over += 1
                run = run + 1 if js != ts else 0
                longest = max(longest, run)
            long_dis[longest * 6 * 0.02 >= 2.0].append(o["success"])
        print(f"{f.stem}: ticks {tot} disagree {(under + over) / max(tot, 1):.3f} (under {under / max(tot, 1):.3f}, "
              f"over {over / max(tot, 1):.3f}); judge calls/episode {sum(calls) / max(len(calls), 1):.1f}; "
              f"success with a >=2 s disagreement {sum(long_dis[True])}/{len(long_dis[True])}, "
              f"without {sum(long_dis[False])}/{len(long_dis[False])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
