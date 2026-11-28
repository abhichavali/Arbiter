"""Compare xdiag JSONs cell by cell (paired by (task, kind, seed)).

  python scripts/skillfix/xcompare.py A.json B.json [--noise base_sh.json]
Prints per cell: successes A / B, discordant pairs (A only, B only) and an exact two-sided sign-test p.
With --noise: the same for A vs its slot-shuffled repeat, i.e. the change you get from moving an episode to
another env slot / batch (Isaac is bit-deterministic for identical slot layout, so this is the noise floor).
"""
from __future__ import annotations

import argparse
import json
from math import comb

TASKS = ("put_mug_in_bin", "stack_blocks", "mug_on_plate", "block_to_shelf")
KINDS = ("none", "slip", "push", "tip", "move_target", "ee_bump")


def load(p):
    return {(r["task"], r["kind"], r["seed"], r["privileged"]): bool(r["success"]) for r in json.load(open(p))}


def sign_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(a, b, label):
    keys = sorted(set(a) & set(b))
    print(f"== {label}: {len(keys)} paired episodes ==")
    print(f"{'task':16s} {'kind':12s} {'A':>9s} {'B':>9s} {'A-only':>7s} {'B-only':>7s} {'p':>6s}")
    tot = [0, 0, 0, 0, 0]
    for t in TASKS:
        for k in KINDS:
            ks = [x for x in keys if x[0] == t and x[1] == k]
            if not ks:
                continue
            sa, sb = sum(a[x] for x in ks), sum(b[x] for x in ks)
            ao = sum(a[x] and not b[x] for x in ks)
            bo = sum(b[x] and not a[x] for x in ks)
            tot = [tot[0] + sa, tot[1] + sb, tot[2] + ao, tot[3] + bo, tot[4] + len(ks)]
            print(f"{t:16s} {k:12s} {sa:>4d}/{len(ks):<4d} {sb:>4d}/{len(ks):<4d} {ao:>7d} {bo:>7d} {sign_p(ao, bo):>6.3f}")
    print(f"{'ALL':29s} {tot[0]:>4d}/{tot[4]:<4d} {tot[1]:>4d}/{tot[4]:<4d} {tot[2]:>7d} {tot[3]:>7d} {sign_p(tot[2], tot[3]):>6.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--noise", default=None)
    x = ap.parse_args()
    A, B = load(x.a), load(x.b)
    if x.noise:
        compare(A, load(x.noise), f"NOISE {x.a} vs slot-shuffled {x.noise}")
    compare(A, B, f"{x.a} (A) vs {x.b} (B)")


if __name__ == "__main__":
    main()
