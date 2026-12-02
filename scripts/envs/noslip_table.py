"""Table: official eval_v2 vs SECONDARY eval_v3_noslip per trained policy (boss 2026-12-02).

    python scripts/envs/noslip_table.py <skills_root>   (reads noslip_cmds.json + each train dir)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def tier(nom, per):
    if nom is None or per is None:
        return "-"
    return "robust" if per >= 0.80 and nom >= 0.90 else ("pass" if per >= 0.60 else "fail")


def main() -> int:
    root = Path(sys.argv[1])
    rows = json.loads((root / "noslip_cmds.json").read_text())
    print("| skill | dir | eval_v2 nom/per (tier) | v3_noslip nom/per (tier) | v3 perturbation mix push/bump/replaced |")
    print("|---|---|---|---|---|")
    for sk, (d, _) in rows.items():
        td = root / d / "train" / sk
        off = td / "eval_v2.json" if (td / "eval_v2.json").exists() else td / "eval.json"
        o = json.loads(off.read_text()).get("tiers", {}).get(sk, {}) if off.exists() else {}
        v = td / "eval_v3_noslip.json"
        if v.exists():
            vj = json.loads(v.read_text())
            t = vj.get("tiers", {}).get(sk, {})
            mix = vj.get("perturbed", {}).get("perturbation_mix") or {}
            vs = f"{t.get('nominal', float('nan')):.3f}/{t.get('perturbed', float('nan')):.3f} " \
                 f"({tier(t.get('nominal'), t.get('perturbed'))})"
            ms = f"{mix.get('n_push')}/{mix.get('n_bump')}/{mix.get('n_push_on_held_replaced')}"
        else:
            vs, ms = "not run", "-"
        os_ = f"{o.get('nominal', float('nan')):.3f}/{o.get('perturbed', float('nan')):.3f} " \
              f"({tier(o.get('nominal'), o.get('perturbed'))}) [{off.name}]" if o else "-"
        print(f"| {sk} | {d} | {os_} | {vs} | {ms} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
