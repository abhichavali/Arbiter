"""carry_high_above_dest_r1 diagnosis (boss 2026-12-02): final-state geometry of the RL eval (episodes_v2.json with
positions) vs the scripted carry_above reference (preflight.json), for H1 (timeout too short) and H2 (obj_xy_to gated
at lifted 0.15 pulls the object into the shelf side below the shelf top).

    python scripts/envs/carry_high_diag.py <episodes_v2.json> <preflight.json>
"""
from __future__ import annotations

import json
import sys

import numpy as np


def dist(name, xs, thr=None):
    xs = np.asarray([x for x in xs if x is not None], float)
    if not len(xs):
        return f"{name}: n/a"
    s = f"{name}: n={len(xs)} min {xs.min():.3f} p25 {np.percentile(xs, 25):.3f} median {np.median(xs):.3f} " \
        f"p75 {np.percentile(xs, 75):.3f} max {xs.max():.3f}"
    if thr:
        ops = {">=": np.greater_equal, "<=": np.less_equal}
        s += "; " + ", ".join(f"frac {op}{v}: {np.mean(ops[op](xs, v)):.3f}" for op, v in thr)
    return s


def main() -> int:
    ep = json.load(open(sys.argv[1]))
    pf = json.load(open(sys.argv[2]))
    for cond in ("nominal", "perturbed"):
        e = ep[cond]
        to = [r for r in e if r["timeout"]]
        print(f"== RL student, {cond}: {len(e)} episodes, {len(to)} timeouts, ok {sum(r['ok'] for r in e)}")
        for sel, lab in ((to, "timeouts"),):
            print(" ", dist("obj bottom above counter", [r.get("obj_bottom_above_counter") for r in sel],
                            [(">=", 0.26), (">=", 0.15), (">=", 0.25)]))
            print(" ", dist("obj bottom - shelf top", [r.get("obj_bottom_minus_dest_top") for r in sel], [(">=", 0.0)]))
            print(" ", dist("obj centre - shelf centre, horizontal", [r.get("obj_dest_xy_dist") for r in sel]))
            print(" ", dist("horizontal distance outside shelf footprint", [r.get("obj_dest_xy_outside_footprint")
                                                                            for r in sel], [("<=", 0.0), ("<=", 0.05)]))
            print(" ", dist("ee above counter", [r.get("ee_above_counter") for r in sel]))
            band = [r for r in sel if r.get("obj_bottom_above_counter") is not None and
                    0.15 <= r["obj_bottom_above_counter"] < 0.25]
            near_side = [r for r in band if 0 < r.get("obj_dest_xy_outside_footprint", 9) <= 0.05]
            print(f"  H2 pattern (bottom 0.15-0.25 AND within 5 cm outside the footprint): {len(near_side)}/{len(sel)}")
    print("== scripted reference (preflight iii):", pf.get("iii_scripted_sequence"), "success through settle",
          pf.get("iii_scripted_success_through_settle"))
    for s in pf.get("iii_reference_steps", []):
        print("  steps", s)
    g = pf.get("iii_geometry_end_of_reference", [])
    print(" ", dist("obj bottom above counter", [r.get("obj_bottom_above_counter") for r in g], [(">=", 0.26)]))
    print(" ", dist("obj bottom - shelf top", [r.get("obj_bottom_minus_dest_top") for r in g]))
    print(" ", dist("horizontal distance outside shelf footprint", [r.get("obj_dest_xy_outside_footprint") for r in g],
                    [("<=", 0.0)]))
    print(" ", dist("ee above counter", [r.get("ee_above_counter") for r in g]))
    print("  terms", pf.get("iii_term_truth_end_of_reference"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
