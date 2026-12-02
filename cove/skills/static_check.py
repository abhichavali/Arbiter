"""Static satisfiability check of a success predicate's near() terms (preflight check 0; boss 2026-12-02).

near(a,b,d) is the 3-D centre-to-centre distance. When the same DNF conjunct also places a and b with on / in /
above / lifted, the vertical centre gap has a lower bound from the object sizes and the scene, and near can be
impossible. Lower bounds on |dz| (half heights ha, hb; the hand 'ee' is a 0.02 m box):
  on(a,b)        bot_a within 0.015 of top_b                -> ha + hb - 0.015
  in(a,b)        open container (sink): rests on its floor   -> max(0, |ha - hb| - 0.01)
                 solid 'container' (rack, lunchbox): on top  -> ha + hb - 0.015
  above(a,b,h)   bot_a >= top_b + h                          -> ha + hb + h
  lifted(x,h)    bot_x >= counter + h against the other's centre z (static: from the scene; movable: resting on
                 the counter unless the same conjunct places or holds it)
A binding (init case params + defaults) is UNSAT when every DNF conjunct has a near term with LB >= d; MARGINAL
when the best conjunct's slack is < 1 cm. near_xy (horizontal) is never bounded by these terms (on / in / above
require the footprint) and is not checked. Negated terms are ignored (they only remove states).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from cove.core.predicates import format_template, parse

EE_HALF = 0.02


@dataclass
class Geo:
    size: tuple[float, float, float]
    pos: tuple[float, float, float]
    static: bool
    open_top: bool


def scene_geometry(scene_name: str) -> tuple[dict[str, Geo], float]:
    from cove.envs.scenes import get_scene

    sc = get_scene(scene_name)
    geo = {o.name: Geo(tuple(o.size), tuple(o.pos), bool(o.static), getattr(o, "shape", "") == "open_box")
           for o in sc.objects}
    return geo, float(sc.table_z)


def _dnf(n):
    op = n[0]
    if op == "and":
        return [a + b for a in _dnf(n[1]) for b in _dnf(n[2])]
    if op == "or":
        return _dnf(n[1]) + _dnf(n[2])
    if op == "pred":
        return [[n]]
    return [[]]


def check_binding(expr: str, geo: dict[str, Geo], tz: float) -> tuple[str, float, str] | None:
    """(verdict, slack, text) of one grounded predicate; None when it has no near() term."""
    def hh(x):
        return EE_HALF if x == "ee" else geo[x].size[2] / 2

    best = None
    for conj in _dnf(parse(expr)):
        cw = None
        for t in conj:
            if t[1] != "near":
                continue
            a, b, dd = t[2]
            lb, why = 0.0, "no co-constraint on the pair"
            for u in conj:
                nm, args = u[1], u[2]
                if nm in ("on", "in", "above") and set(args[:2]) == {a, b}:
                    x, y = args[0], args[1]
                    if nm == "on":
                        v = hh(x) + hh(y) - 0.015
                    elif nm == "in" and y != "ee" and geo[y].open_top:
                        v = max(0.0, abs(hh(x) - hh(y)) - 0.01)
                    elif nm == "in":
                        v = hh(x) + hh(y) - 0.015
                    else:
                        v = hh(x) + hh(y) + float(args[2])
                    if v > lb:
                        lb, why = v, f"{nm}({', '.join(str(z) for z in args)})"
                elif nm == "lifted" and args[0] in (a, b):
                    x = args[0]
                    y = b if x == a else a
                    if y == "ee":
                        continue
                    placed = any(w[1] in ("on", "in", "above", "holding") and w[2][0] == y for w in conj)
                    if geo[y].static:
                        zc = geo[y].pos[2]
                    elif not placed:
                        zc = tz + hh(y)
                    else:
                        continue
                    v = tz + float(args[1]) + hh(x) - zc
                    if v > lb:
                        lb, why = v, f"lifted({x},{args[1]}) vs {y} centre z {zc:.3f}"
            rec = (dd - lb, f"near({a},{b},{dd}) needs centre distance < {dd}; vertical gap >= {lb:.3f} from {why}")
            if cw is None or rec[0] < cw[0]:
                cw = rec
        if cw is not None and (best is None or cw[0] > best[0]):
            best = cw
    if best is None:
        return None
    verdict = "UNSAT" if best[0] <= 0 else ("MARGINAL" if best[0] < 0.01 else "SAT")
    return verdict, round(best[0], 4), best[1]


def check_spec(success: str, bindings: Sequence[dict[str, Any]], geo: dict[str, Geo], tz: float
               ) -> dict[str, Any]:
    """Per-binding verdicts; ``unsat`` lists the bindings for which the predicate can never hold."""
    rows = []
    for p in bindings:
        try:
            expr = format_template(success, p)
        except KeyError as e:
            rows.append({"binding": p, "verdict": "ERROR", "text": f"missing param {e}"})
            continue
        r = check_binding(expr, geo, tz)
        if r is not None:
            rows.append({"binding": p, "verdict": r[0], "slack_m": r[1], "text": r[2]})
    return {"bindings": rows, "unsat": [r for r in rows if r["verdict"] in ("UNSAT", "ERROR")],
            "marginal": [r for r in rows if r["verdict"] == "MARGINAL"]}


def spec_bindings(spec: Any) -> list[dict[str, Any]]:
    """Init-case params + param defaults (+ ParamSpec midpoint for any float still missing), de-duplicated."""
    out: list[dict[str, Any]] = []
    for c in spec.init_sampler.cases:
        p = {**(spec.param_defaults or {}), **c.params}
        for ps in spec.params:
            if ps.type == "float" and ps.name not in p and ps.lo is not None and ps.hi is not None:
                p[ps.name] = 0.5 * (ps.lo + ps.hi)
        if p not in out:
            out.append(p)
    return out


def geometry_record(st: Any, scene: Any, e: int, obj: str | None, dest: str | None) -> dict[str, Any]:
    """End-state geometry of env ``e`` for per-episode logs (boss 2026-12-02): object bottom / ee height above the
    counter, horizontal distance object centre -> destination centre and to the destination footprint edge
    (0 = inside), gripper width. Diagnosis only."""
    import numpy as np

    from cove.core.geometry import aabb_half

    tz = float(scene.table_z)
    names = list(scene.names)
    out: dict[str, Any] = {"ee_xyz": [round(float(x), 4) for x in st.ee_pos[e]],
                           "ee_above_counter": round(float(st.ee_pos[e, 2] - tz), 4),
                           "gripper_width": round(float(st.gripper_width[e]), 4)}
    if obj and obj in names:
        i = names.index(obj)
        hi = aabb_half(np.asarray(scene.objects[i].size), st.obj_quat[e, i])
        out["obj_xyz"] = [round(float(x), 4) for x in st.obj_pos[e, i]]
        out["obj_bottom_above_counter"] = round(float(st.obj_pos[e, i, 2] - hi[2] - tz), 4)
        if dest and dest in names:
            j = names.index(dest)
            hj = aabb_half(np.asarray(scene.objects[j].size), st.obj_quat[e, j])
            dxy = np.abs(st.obj_pos[e, i, :2] - st.obj_pos[e, j, :2])
            out["obj_dest_xy_dist"] = round(float(np.linalg.norm(dxy)), 4)
            out["obj_dest_xy_outside_footprint"] = round(float(np.linalg.norm(np.maximum(dxy - hj[:2], 0.0))), 4)
            out["obj_bottom_minus_dest_top"] = round(float(st.obj_pos[e, i, 2] - hi[2] - (st.obj_pos[e, j, 2] + hj[2])), 4)
    return out
