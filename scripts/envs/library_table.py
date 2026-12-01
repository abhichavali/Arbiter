"""Final env-3 skill-library table from the pipeline ledgers (CPU, local backup or box paths).

    python scripts/envs/library_table.py --root remote_backup/envs/skills
Rows: every spec attempt in pilot / retrain / v3 / mass / reauthor ledgers: stage dir, authored (Ember request),
preflight, trained, nominal / perturbed, tier, bank source, attempt index, eval version.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DIRS = [("pilot", "pilot 600/150, no settle; eval superseded by eval_v2 (idle settle) -> see eval_v2 column"),
        ("retrain", "RL-hover bank, no training settle"), ("v3", "settle window train+eval, post-pilot budget"),
        ("mass", "mass production"), ("reauthor", "single Ember re-author")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    rows = []
    for d, note in DIRS:
        lp = root / d / "ledger.jsonl"
        if not lp.exists():
            continue
        for line in lp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            name = r["skill"]
            tdir = root / d / "train" / name
            ev2 = tdir / "eval_v2.json"
            evv = None
            if ev2.exists():
                e = json.loads(ev2.read_text())
                evv = (e["nominal"]["success"].get(name), e["perturbed"]["success"].get(name))
            bank = "scripted prefixes"
            bs = tdir / "bank_source.json"
            if bs.exists():
                m = json.loads(bs.read_text()).get("mapping", {})
                bank = "RL: " + ", ".join(f"{k}->{v}" for k, v in m.items())
            subs = tdir / "prefix_substitutions.json"
            if subs.exists():
                bank += " | substituted: " + ",".join(json.loads(subs.read_text()))
            ev = r.get("eval") or {}
            pf = r.get("preflight")
            rows.append({"set": d, "skill": name, "outcome": r.get("outcome"),
                         "preflight": None if pf is None else ("pass" if pf.get("pass") else "FAIL: " + "; ".join(pf.get("reasons", []))[:120]),
                         "nominal": ev.get("nominal"), "perturbed": ev.get("perturbed"), "eval_v2_idle": evv,
                         "bank": bank, "wall_min": (r.get("train") or {}).get("wall_min"), "note": note})
    lines = ["| set | skill | outcome | preflight | nominal | perturbed | bank source | wall min |",
             "|---|---|---|---|---|---|---|---|"]
    f = lambda x: "" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))  # noqa: E731
    for r in rows:
        lines.append(f"| {r['set']} | {r['skill']} | {r['outcome']} | {f(r['preflight'])} | {f(r['nominal'])} | "
                     f"{f(r['perturbed'])} | {r['bank']} | {f(r['wall_min'])} |")
    txt = "\n".join(lines)
    print(txt)
    if a.md:
        Path(a.md).write_text(txt + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
