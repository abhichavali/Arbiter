"""Multi-draw table (boss 2026-12-02, secondary): official score, then each start-bank draw (seed 40000 = eval_v3_*,
50000 / 60000 = eval_v4_s*) with control (eval_v2 protocol, slip on) and noslip nominal/perturbed and bad starts per
case (episodes failing within 3 steps with n_perturb = 0; reported, never filtered); min/mean/max across draws per
protocol and whether the skill clears 0.60 perturbed on EVERY draw.

    python scripts/envs/multidraw_table.py <skills_root> [skill ...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

DRAWS = [("40000", "v3"), ("50000", "v4_s50000"), ("60000", "v4_s60000")]
ORDER = ["hover_aligned_for_grasp", "hover_over_dest", "reapproach_pushed_obj_mid", "grasp_lying_obj_and_lift",
         "place_at_destination_r1", "retreat_empty_gripper_to_safe_height_r1", "close_on_obj_from_hover_r1",
         "place_held_on_shelf_r1", "lift_held_obj", "grasp_and_lift_r1", "carry_held_to_above_rack_r1",
         "grasp_tall_cylinder_and_lift_r1", "release_and_open_v2pred"]


def tiers(p: Path, sk: str):
    if not p.exists():
        return None
    return json.loads(p.read_text()).get("tiers", {}).get(sk)


def bad(p: Path) -> str:
    if not p.exists():
        return "-"
    e = json.loads(p.read_text())
    parts = []
    for c in ("nominal", "perturbed"):
        b = [r for r in e.get(c) or [] if not r["ok"] and r["length"] <= 3 and r.get("n_perturb", 0) == 0]
        cc = Counter(r["case"] for r in b)
        parts.append(f"{c[:3]} {len(b)}" + ("(" + ",".join(f"c{k}:{v}" for k, v in sorted(cc.items())) + ")" if cc else ""))
    return " ".join(parts)


def main() -> int:
    root = Path(sys.argv[1])
    cmds = json.loads((root / "multidraw_cmds.json").read_text())
    for sk in (sys.argv[2:] or ORDER):
        if sk not in cmds:
            continue
        td = root / cmds[sk][0] / "train" / sk
        off = td / "eval_v2.json" if (td / "eval_v2.json").exists() else td / "eval.json"
        o = tiers(off, sk)
        print(f"## {sk}  official ({off.name}): " + (f"{o['nominal']:.3f}/{o['perturbed']:.3f}" if o else "-"))
        print("| draw | control nom/per | noslip nom/per | bad starts (control) | bad starts (noslip) |")
        print("|---|---|---|---|---|")
        acc = {"control": [], "noslip": []}
        for seed, tag in DRAWS:
            row = [seed]
            for prot in ("control", "noslip"):
                t = tiers(td / f"eval_{tag}_{prot}.json", sk)
                if t:
                    acc[prot].append((t["nominal"], t["perturbed"]))
                    row.append(f"{t['nominal']:.3f}/{t['perturbed']:.3f}")
                else:
                    row.append("not run")
            row += [bad(td / f"episodes_{tag}_control.json"), bad(td / f"episodes_{tag}_noslip.json")]
            print("| " + " | ".join(row) + " |")
        for prot, xs in acc.items():
            if xs:
                ps = [p for _, p in xs]
                ns = [n for n, _ in xs]
                print(f"- {prot}: {len(xs)} draws; nominal min/mean/max {min(ns):.3f}/{sum(ns)/len(ns):.3f}/{max(ns):.3f}; "
                      f"perturbed min/mean/max {min(ps):.3f}/{sum(ps)/len(ps):.3f}/{max(ps):.3f}; "
                      f"clears 0.60 on every draw: {'YES' if min(ps) >= 0.60 else 'no'}; "
                      f"robust (0.80+0.90) on every draw: "
                      f"{'YES' if all(p >= 0.80 and n >= 0.90 for n, p in xs) else 'no'}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
