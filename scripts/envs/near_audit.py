"""Audit (boss 2026-12-02, files only): every verified predicate that combines near(a,b,d) (3-D centre distance) with
on / in / above / lifted on the same pair, and whether the centre distance can be < d given the kitchen geometry.

Lower bound on the vertical centre gap |dz| implied by the co-conjunct (DNF over | ; negated terms ignored):
  on(a,b)        bot_a within 0.015 of top_b              -> |dz| >= ha + hb - 0.015
  in(a,b)        bot_a in [bot_b - 0.01, top_b + 0.01]    -> |dz| >= max(0, ha - hb - 0.01)
  above(a,b,h)   bot_a >= top_b + h                       -> |dz| >= ha + hb + h
  lifted(a,h)    bot_a >= counter + h; b static: its centre z from the scene; b movable: assumed resting on the
                 counter (unless the same conjunct places b with on/in/above or holds it)
ha, hb = half heights (upright objects; ee = 0.02 box). Verdict: LB >= d -> UNSAT; d - LB < 0.01 -> MARGINAL; else SAT.
Bindings: every init case's params (+ param_defaults) of the spec.

    python scripts/envs/near_audit.py <skills_root>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from cove.core.predicates import format_template, parse
from cove.envs.scenes import get_scene

EE_HALF = 0.02


def dnf(n):
    op = n[0]
    if op == "and":
        return [a + b for a in dnf(n[1]) for b in dnf(n[2])]
    if op == "or":
        return dnf(n[1]) + dnf(n[2])
    if op == "pred":
        return [[n]]
    return [[]]  # not / true / false: ignored


def main() -> int:
    root = Path(sys.argv[1])
    sc = get_scene("kitchen")
    tz = sc.table_z
    geo = {o.name: (o.size, o.pos, o.static) for o in sc.objects}
    opened = {o.name for o in sc.objects if o.shape == "open_box"}
    # bottle_0 left the kitchen at the jar swap (2026-12-01); pilot-era specs still name it (16 cm bottle)
    geo.setdefault("bottle_0", ((0.06, 0.06, 0.16), (0.0, 0.0, tz + 0.08), False))

    def hh(x):
        return EE_HALF if x == "ee" else geo[x][0][2] / 2

    def top(x):
        return geo[x][1][2] + geo[x][0][2] / 2

    # outcomes: last ledger row per (dir, skill)
    out = {}
    for lf in sorted(root.glob("*/ledger.jsonl")):
        for line in lf.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                ev = r.get("eval") or {}
                pf = r.get("preflight") or {}
                desc = r.get("outcome")
                if ev:
                    desc += f" {ev.get('nominal', float('nan')):.3f}/{ev.get('perturbed', float('nan')):.3f}"
                if pf.get("reasons"):
                    desc += " [" + "; ".join(x.split(":")[0] for x in pf["reasons"]) + "]"
                out[(lf.parent.name, r["skill"])] = desc
    rows = []
    for vf in sorted(list(root.glob("*/verified/*.json")) + list(root.glob("*/verified_pending/*.json"))):
        d = json.loads(vf.read_text())
        succ = d.get("success") or ""
        if "near(" not in succ:
            continue
        prov = (d.get("provenance") or {}).get("success") or {}
        vm = prov.get("model") if isinstance(prov, dict) else None
        dfl = d.get("param_defaults") or {}
        binds = []
        for c in d["init_sampler"]["cases"]:
            p = {**dfl, **c["params"]}
            for ps in d["params"]:
                if ps["type"] == "float" and ps["name"] not in p and ps.get("lo") is not None:
                    p[ps["name"]] = 0.5 * (ps["lo"] + ps["hi"])
            if p not in binds:
                binds.append(p)
        per_bind = []
        for p in binds:
            try:
                expr = format_template(succ, p)
            except KeyError:
                continue
            best = None  # the predicate holds if ANY DNF conjunct can hold: keep the conjunct with the most slack
            for conj in dnf(parse(expr)):
                cw = None  # the tightest near term of this conjunct
                for t in conj:
                    if t[1] != "near":
                        continue
                    a_, b_, dd = t[2]
                    lb, why = 0.0, "no co-constraint on the pair"
                    for u in conj:
                        nm, args = u[1], u[2]
                        if nm in ("on", "in", "above") and set(args[:2]) == {a_, b_}:
                            x, y = args[0], args[1]
                            if nm == "on":
                                v = hh(x) + hh(y) - 0.015
                            elif nm == "in" and y in opened:  # rests on the container floor
                                v = max(0.0, abs(hh(x) - hh(y)) - 0.01)
                            elif nm == "in":  # solid 'container' (rack, lunchbox): rests on its top
                                v = hh(x) + hh(y) - 0.015
                            else:
                                v = hh(x) + hh(y) + float(args[2])
                            if v > lb:
                                lb, why = v, f"{nm}({x},{y}{',' + str(args[2]) if nm == 'above' else ''})"
                        elif nm == "lifted" and args[0] in (a_, b_):
                            x = args[0]
                            y = b_ if x == a_ else a_
                            if y == "ee":
                                continue
                            placed = any(w[1] in ("on", "in", "above", "holding") and w[2][0] == y for w in conj)
                            if geo[y][2]:
                                zc = geo[y][1][2]
                            elif not placed:
                                zc = tz + hh(y)
                            else:
                                continue
                            v = tz + float(args[1]) + hh(x) - zc
                            if v > lb:
                                lb, why = v, f"lifted({x},{args[1]}) vs {y} centre z {zc:.3f}"
                    slack = dd - lb
                    rec = (slack, f"near({a_},{b_},{dd}) vs LB {lb:.3f} from {why}")
                    if cw is None or rec[0] < cw[0]:
                        cw = rec
                if cw is not None and (best is None or cw[0] > best[0]):
                    best = cw
            if best is not None:
                v = "UNSAT" if best[0] <= 0 else ("MARGINAL" if best[0] < 0.01 else "SAT")
                per_bind.append((v, f"{p.get('obj', '-')}/{p.get('dest', '-')}"
                                    f"{' h=' + str(p['height']) if 'height' in p else ''}: {best[1]}"))
        if not per_bind:
            continue
        rank = {"UNSAT": 2, "MARGINAL": 1, "SAT": 0}
        nun = sum(v == "UNSAT" for v, _ in per_bind)
        nmar = sum(v == "MARGINAL" for v, _ in per_bind)
        overall = "UNSAT" if nun == len(per_bind) else ("PARTLY-UNSAT" if nun else ("MARGINAL" if nmar else "SAT"))
        rows.append({"dir": vf.parent.parent.name, "stage": vf.parent.name, "skill": d["name"], "success": succ,
                     "verifier_model": vm, "outcome": out.get((vf.parent.parent.name, d["name"]), "not run"),
                     "verdict": overall, "bindings_unsat": f"{nun}/{len(per_bind)}",
                     "per_binding": sorted(set(x for _, x in sorted(per_bind, key=lambda r: -rank[r[0]])),
                                           key=lambda s_: s_)[:8],
                     "per_binding_verdicts": [f"{v} {x}" for v, x in per_bind]})
    for r in rows:
        print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
