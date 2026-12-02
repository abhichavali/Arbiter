"""Final env-3 skill-library table (boss deliverable): one row per spec name, across every production set.

    python scripts/envs/library_table.py --root <skills root (box path or local copy)> [--md out.md]

Columns: set | skill | predicate by (verifier_model) | preflight | trained | outcome | official tier |
eval_v3_noslip (secondary) | bank source | attempts (ledger rows) | counts toward ten.
"authored" = a spec JSON exists in <set>/specs; lib1 = Ember's mass list (only the reviewed subset went to mass).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SETS = ["pilot", "retrain", "v3", "mass", "reauthor", "round2", "lib1"]


def tier(ev):
    if not ev or ev.get("nominal") is None:
        return "-"
    n, p = ev["nominal"], ev["perturbed"]
    t = "ROBUST" if p >= 0.80 and n >= 0.90 else ("pass" if p >= 0.60 else "fail")
    return f"{t} {n:.3f}/{p:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    cr = root / "round2" / "count_rules.json"
    rules = json.loads(cr.read_text()) if cr.exists() else {"exclude": [], "groups": []}
    rows: dict[tuple[str, str], dict] = {}
    seen = set()
    for s in SETS:
        sd = root / s
        if not sd.exists():
            continue
        ledger = []
        if (sd / "ledger.jsonl").exists():
            ledger = [json.loads(x) for x in (sd / "ledger.jsonl").read_text().splitlines() if x.strip()]
        names = set()
        if (sd / "specs").exists():
            for p in (sd / "specs").glob("*.json"):
                st = p.stem
                names.add(st.split("_", 1)[1] if st[:2].isdigit() and st[2:3] == "_" else st)
        names |= {r["skill"] for r in ledger}
        for n in sorted(names):
            if s == "lib1" and n in seen:
                continue
            rs = [r for r in ledger if r["skill"] == n]
            last = rs[-1] if rs else {}
            vm = last.get("verifier_model")
            for f in (sd / "verified" / f"{n}.json", sd / "verified_pending" / f"{n}.json"):
                if not vm and f.exists():
                    pv = (json.loads(f.read_text()).get("provenance") or {}).get("success") or {}
                    vm = pv.get("model") if isinstance(pv, dict) else None
            pf = last.get("preflight")
            pfs = "-" if pf is None else ("pass" if pf.get("pass") else "FAIL " + "; ".join(
                x.split(":")[0] for x in pf.get("reasons", [])))
            outcome = last.get("outcome") or ("authored, not selected" if s == "lib1" else "authored, not queued")
            if outcome == "preflight_passed_pending_signoff" and not (last.get("train") or {}).get("cmd"):
                outcome = "preflight passed; not trained (not started before the 07:30 cutoff)"
            trained = "yes" if (last.get("train") or {}).get("cmd") else "no"
            td = sd / "train" / n
            bank = "-"
            if (td / "bank_source.json").exists():
                m = json.loads((td / "bank_source.json").read_text()).get("mapping", {})
                bank = ("RL " + ",".join(f"{k}->{v}" for k, v in m.items())) if m else "scripted"
            elif trained == "yes":
                bank = "scripted"
            if (td / "prefix_substitutions.json").exists():
                bank += "; scripted subst: " + ",".join(json.loads((td / "prefix_substitutions.json").read_text()))
            v3 = "-"
            if (td / "eval_v3_noslip.json").exists():
                v3 = tier(json.loads((td / "eval_v3_noslip.json").read_text()).get("tiers", {}).get(n))
            passed = outcome in ("passed", "robust")
            grp = next((g for g in rules["groups"] if n in g), None)
            counts = "-" if not passed else ("no (boss: not distinct)" if n in rules["exclude"] else
                                             (f"yes (group {grp[0]})" if grp else "yes"))
            if s in ("pilot", "retrain") and passed:
                counts = "no (pilot-era eval, superseded)"
            rows[(s, n)] = {"set": s, "skill": n, "pred": vm or "-", "preflight": pfs, "trained": trained,
                            "outcome": outcome, "tier": tier(last.get("eval")), "v3": v3, "bank": bank,
                            "attempts": len(rs), "counts": counts}
            seen.add(n)
    lines = ["| set | skill | predicate by | preflight | trained | outcome | official tier nom/per | "
             "eval_v3_noslip (secondary) | bank source | ledger rows | counts toward ten |", "|" + "---|" * 11]
    for r in rows.values():
        lines.append(f"| {r['set']} | {r['skill']} | {r['pred']} | {r['preflight']} | {r['trained']} | "
                     f"{r['outcome']} | {r['tier']} | {r['v3']} | {r['bank']} | {r['attempts']} | {r['counts']} |")
    txt = "\n".join(lines)
    print(txt)
    if a.md:
        Path(a.md).write_text(txt + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
