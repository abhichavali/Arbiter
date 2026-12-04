"""d1 closed-loop test analysis (LOCAL, on backed-up result files; reads only, writes nothing unless --json).

    python3 scripts/remote/d1_test_analysis.py --new ROOT_OF_test_d1 [--r2 remote_backup/runs/eval/test_r2] [--json OUT]

ROOT_OF_test_d1 holds <arm>_off<offset>/ block dirs as written by scripts/remote/d1_test.sh (on the eval box:
/workspace/runs/eval/test_d1). Round-two comparators (Arbiter r2b 159/200, greedy 115/200, seeds 2000400..2000599) are
read from the round-two dirs (arbiter_off*, greedy_off*), never rerun.

Per arm: successes / n; paired difference vs r2b and vs greedy on the SAME seeds with the round-two method
(final_analysis_r2.py: 20,000 resamples of the per-seed difference, random.Random(0), percentile 2.5 / 97.5);
C1 / C2 as in PREDECLARED_ROUND2.json (C1: diff >= +0.10 and CI excludes 0; C2: CI lower bound > -0.07), evaluated
only on the complete n = 200; per task, per disturbance kind and per (task, kind) cell tables; the d3_r2b
replication block (offset 400) against the original round-two r2b block (32/40), seed by seed.
Kind = the SCHEDULED kind from the episode id (crossed design cell), identical for every arm on a seed; round two's
RESULTS.md tables used the Arbiter episode's recorded kind (they differ on one seed, 2000491: no slip fired).
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path

OFFSETS = (400, 440, 480, 520, 560)
ARMS = ("d1_lora_b12", "d1_zeroshot", "d3_zeroshot", "d3_r2b")
KINDS = ("slip", "push", "tip", "move_target", "ee_bump")
SEEDS = list(range(2000400, 2000600))


def load_block(d: Path, expect_n: int = 40) -> tuple[dict[int, dict], dict] | None:
    js = glob.glob(str(d / "disturbance_recovery__*.json"))
    tr = glob.glob(str(d / "traces" / "*" / "*.jsonl"))
    if not js or not tr:
        return None
    j = json.load(open(js[0]))
    es = [json.loads(l)["outcome"] for p in tr for l in open(p) if l.strip()]
    if len(es) != expect_n:
        print(f"  WARNING {d}: {len(es)} episodes (expected {expect_n}): block skipped as incomplete")
        return None
    meta = {"dir": str(d), "n": len(es), "succ": sum(bool(e["success"]) for e in es),
            "md5_v2": j["provenance"]["code_md5_v2"], "md5": j["provenance"]["code_md5"], "created": j["created"],
            "split": j["split"], "variant": j.get("variant"),
            "model": (j["methods"].get("cove_arbiter") or {}).get("labels", {}).get("model")}
    if meta["split"] != "test":
        raise SystemExit(f"{d}: split {meta['split']} is not test")
    return {int(e["seed"]): e for e in es}, meta


def load_arm(root: Path, arm: str, offsets=OFFSETS) -> tuple[dict[int, dict], list[dict]]:
    r: dict[int, dict] = {}
    metas = []
    for off in offsets:
        b = load_block(root / f"{arm}_off{off}")
        if b is None:
            continue
        r.update(b[0])
        metas.append({"offset": off, **b[1]})
    return r, metas


def sched_kind(e: dict) -> str:
    k = str(e["episode_id"]).rsplit("-", 1)[-1]
    return k if k in KINDS else "none"


def boot(d: list[int], n: int = 20000, seed: int = 0) -> tuple[float, float, float]:
    """final_analysis_r2.ci: mean of per-seed differences, 2.5 / 97.5 percentiles of 20,000 resampled means."""
    rnd = random.Random(seed)
    m = len(d)
    bs = sorted(sum(d[rnd.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return sum(d) / m, bs[int(.025 * n)], bs[int(.975 * n)]


def paired(A: dict[int, dict], B: dict[int, dict], seeds: list[int]) -> dict:
    a = [int(bool(A[s]["success"])) for s in seeds]
    b = [int(bool(B[s]["success"])) for s in seeds]
    diff, lo, hi = boot([x - y for x, y in zip(a, b)])
    return {"n": len(seeds), "a": sum(a), "b": sum(b), "diff": diff, "lo": lo, "hi": hi,
            "a_only": sum(x and not y for x, y in zip(a, b)), "b_only": sum(y and not x for x, y in zip(a, b))}


def fmt(p: dict) -> str:
    return (f"n={p['n']:3d}  {p['a']:3d} vs {p['b']:3d}  diff {p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}]  "
            f"only-new {p['a_only']}  only-ref {p['b_only']}")


def criteria(p: dict) -> dict:
    return {"C1_superiority": p["diff"] >= 0.10 and p["lo"] > 0, "C2_non_inferiority": p["lo"] > -0.07}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", required=True, help="dir with <arm>_off<offset>/ blocks (backed-up test_d1)")
    ap.add_argument("--r2", default="remote_backup/runs/eval/test_r2")
    ap.add_argument("--json", default=None, help="also write the numbers here")
    a = ap.parse_args()
    new, r2 = Path(a.new), Path(a.r2)
    out: dict = {"arms": {}}

    print("== round-two comparators (not rerun)")
    R, rm = load_arm(r2, "arbiter")
    G, gm = load_arm(r2, "greedy")
    for m in rm + gm:
        print(f"  {Path(m['dir']).name}: {m['succ']}/{m['n']} md5_v2 {m['md5_v2'][:8]}")
    assert sorted(R) == sorted(G) == SEEDS, "round-two comparators incomplete"
    print(f"  r2b {sum(bool(R[s]['success']) for s in SEEDS)}/200, greedy {sum(bool(G[s]['success']) for s in SEEDS)}/200")

    for arm in ARMS:
        X, metas = load_arm(new, arm)
        if not X:
            print(f"\n== {arm}: no complete block under {new}")
            continue
        seeds = sorted(X)
        bad = [m for m in metas if m["md5_v2"] != "2184933c5c7740f5afbfef564b69dc40"]
        print(f"\n== {arm}: {sum(bool(X[s]['success']) for s in seeds)}/{len(seeds)} "
              f"({len(metas)} blocks: {', '.join(str(m['offset']) + ':' + str(m['succ']) for m in metas)})"
              + (f"  WARNING md5_v2 differs in {[m['offset'] for m in bad]}" if bad else ""))
        complete = seeds == SEEDS
        rec: dict = {"blocks": metas, "n": len(seeds), "succ": sum(bool(X[s]["success"]) for s in seeds),
                     "complete_200": complete}
        for ref_name, REF in (("r2b", R), ("greedy", G)):
            p = paired(X, REF, seeds)
            crit = criteria(p) if complete else "not evaluated (n < 200)"
            print(f"  vs {ref_name:6s}: {fmt(p)}  criteria {crit}")
            rec[f"vs_{ref_name}"] = {**p, "criteria": crit}
        print("  per task (new / r2b / greedy):")
        for t in sorted({X[s]["task"] for s in seeds}):
            ss = [s for s in seeds if X[s]["task"] == t]
            pg, pr = paired(X, G, ss), paired(X, R, ss)
            print(f"    {t:16s} n={len(ss):3d}  {pg['a']:3d} / {pr['b']:3d} / {pg['b']:3d}   vs greedy {pg['diff']:+.3f} "
                  f"[{pg['lo']:+.3f}, {pg['hi']:+.3f}]  vs r2b {pr['diff']:+.3f} [{pr['lo']:+.3f}, {pr['hi']:+.3f}]")
            rec.setdefault("by_task", {})[t] = {"vs_greedy": pg, "vs_r2b": pr}
        print("  per scheduled disturbance kind (new / r2b / greedy):")
        for k in KINDS:
            ss = [s for s in seeds if sched_kind(X[s]) == k]
            if not ss:
                continue
            pg, pr = paired(X, G, ss), paired(X, R, ss)
            print(f"    {k:12s} n={len(ss):3d}  {pg['a']:3d} / {pr['b']:3d} / {pg['b']:3d}   vs greedy {pg['diff']:+.3f} "
                  f"[{pg['lo']:+.3f}, {pg['hi']:+.3f}]  vs r2b {pr['diff']:+.3f} [{pr['lo']:+.3f}, {pr['hi']:+.3f}]")
            rec.setdefault("by_kind", {})[k] = {"vs_greedy": pg, "vs_r2b": pr}
        print("  cells new / r2b / greedy (successes of n):")
        print("    " + " " * 16 + "".join(f"{k:>16s}" for k in KINDS))
        for t in sorted({X[s]["task"] for s in seeds}):
            row = []
            for k in KINDS:
                ss = [s for s in seeds if X[s]["task"] == t and sched_kind(X[s]) == k]
                c = (sum(bool(X[s]["success"]) for s in ss), sum(bool(R[s]["success"]) for s in ss),
                     sum(bool(G[s]["success"]) for s in ss), len(ss))
                row.append(f"{c[0]}/{c[1]}/{c[2]} of {c[3]}")
                rec.setdefault("cells", {}).setdefault(t, {})[k] = c
            print(f"    {t:16s}" + "".join(f"{x:>16s}" for x in row))
        mism = sum(sched_kind(X[s]) != sched_kind(R[s]) or X[s]["task"] != R[s]["task"] for s in seeds)
        print(f"  episode design check: task/kind mismatches vs round two on the same seeds: {mism}")
        rec["design_mismatch"] = mism
        out["arms"][arm] = rec

    # r2b replication block (offset 400 only)
    b = load_block(new / "d3_r2b_off400")
    if b is not None:
        X = b[0]
        ss = sorted(X)
        a_ = [int(bool(X[s]["success"])) for s in ss]
        o_ = [int(bool(R[s]["success"])) for s in ss]
        p = paired(X, R, ss)
        print(f"\n== r2b replication (offset 400, new box) vs the original round-two r2b block (box 1)")
        print(f"  new {sum(a_)}/40 vs original {sum(o_)}/40 (round two reported 32/40); same outcome on "
              f"{sum(x == y for x, y in zip(a_, o_))}/40 seeds; success only new {p['a_only']}, only original {p['b_only']}")
        print(f"  paired diff {p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] (descriptive: cross-machine reproducibility; "
              f"Isaac is not bit-deterministic across machines)")
        pg = paired(X, G, ss)
        print(f"  for scale, original r2b vs greedy on these seeds: {paired(R, G, ss)['diff']:+.3f}; replication vs greedy "
              f"{pg['diff']:+.3f}")
        out["r2b_replication"] = {"new": sum(a_), "original": sum(o_), "agree": sum(x == y for x, y in zip(a_, o_)),
                                  "paired_vs_original": p, "differing_seeds": [s for s, x, y in zip(ss, a_, o_) if x != y]}
    else:
        print("\n== r2b replication block: not present / incomplete")

    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
        print(f"\n-> {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
