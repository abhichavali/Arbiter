"""Table: official eval_v2 vs SECONDARY eval_v3_control / eval_v3_noslip per trained policy (boss 2026-12-02).
The slip effect is read only from noslip vs control (same saved bank, same seeds). "Bad starts" (a separate column,
not a score, never filtered out): episodes failing within the first 3 steps with n_perturb = 0, per case.

    python scripts/envs/noslip_table.py <skills_root>   (reads noslip_cmds.json + each train dir)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def tier(nom, per):
    if nom is None or per is None:
        return "-"
    return "ROBUST" if per >= 0.80 and nom >= 0.90 else ("pass" if per >= 0.60 else "fail")


def score(p: Path, sk: str):
    if not p.exists():
        return None, None
    j = json.loads(p.read_text())
    return j, j.get("tiers", {}).get(sk, {})


def fmt(t):
    if not t:
        return "-"
    return f"{t['nominal']:.3f}/{t['perturbed']:.3f} {tier(t['nominal'], t['perturbed'])}"


def bad_starts(p: Path):
    if not p.exists():
        return "n/a"
    e = json.loads(p.read_text())
    out = []
    for cond in ("nominal", "perturbed"):
        eps = e.get(cond) or []
        bad = [r for r in eps if not r["ok"] and r["length"] <= 3 and r.get("n_perturb", 0) == 0]
        bc = Counter(r["case"] for r in bad)
        out.append(f"{cond[:3]} {len(bad)}/{len(eps)}" +
                   (" (case " + ",".join(f"{c}:{n}" for c, n in sorted(bc.items())) + ")" if bc else ""))
    return "; ".join(out)


def main() -> int:
    root = Path(sys.argv[1])
    rows = json.loads((root / "noslip_cmds.json").read_text())
    print("| skill | eval_v2 (official) | v3_control | v3_noslip | noslip-control (perturbed) | noslip mix "
          "push/bump/replaced | bad starts, v2 bank | bad starts, v3 bank |")
    print("|---|---|---|---|---|---|---|---|")
    for sk, (d, _) in rows.items():
        td = root / d / "train" / sk
        off = td / "eval_v2.json" if (td / "eval_v2.json").exists() else td / "eval.json"
        _, o = score(off, sk)
        _, c = score(td / "eval_v3_control.json", sk)
        vj, v = score(td / "eval_v3_noslip.json", sk)
        mix = ((vj or {}).get("perturbed") or {}).get("perturbation_mix") or {}
        diff = f"{v['perturbed'] - c['perturbed']:+.3f}" if v and c else "-"
        ms = f"{mix.get('n_push')}/{mix.get('n_bump')}/{mix.get('n_push_on_held_replaced')}" if mix else "-"
        v2ep = td / "episodes_v2.json" if (td / "episodes_v2.json").exists() else td / "episodes.json"
        print(f"| {sk} ({d}) | {fmt(o)} [{off.name}] | {fmt(c)} | {fmt(v)} | {diff} | {ms} | {bad_starts(v2ep)} | "
              f"noslip: {bad_starts(td / 'episodes_v3_noslip.json')}; "
              f"control: {bad_starts(td / 'episodes_v3_control.json')} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
