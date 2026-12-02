"""Tiny safe predicate DSL over SimState + SceneInfo (no eval()).

Grammar::

    expr  := or
    or    := and ('|' and)*
    and   := unary ('&' unary)*
    unary := '~' unary | '(' expr ')' | 'true' | 'false' | NAME '(' [arg (',' arg)*] ')'
    arg   := NAME | NUMBER

Predicates (``a``/``b`` may be ``ee`` where marked):
    holding(obj|any)    obj sits between closed-on-it fingers at the TCP
    on(a,b)             a rests on top of b
    in(a,c)             a's centre is inside c's footprint and a's bottom within c's height
    near(a,b,d)         3-D centre-to-centre distance < d (vertical gap included)   (a, b may be ee)
    near_xy(a,b,d)      horizontal centre-to-centre distance < d (height ignored)  (a, b may be ee)
    above(a,b,dz)       a over b's footprint, a's bottom >= b's top + dz  (a, b may be ee)
    lifted(a,dz)        a's bottom >= counter top + dz                    (a may be ee)
    upright(obj)        body z within ~20 deg of world z
    tipped(obj)         body z more than 60 deg from world z
    present(obj)        object is in the episode (absent ones are parked below the counter)
    open_gripper()      finger opening > 7 cm

Everything is evaluated batched: ``check_batch`` returns (B,) bool.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable, Sequence

import numpy as np

from cove.core.geometry import aabb_half, grasp_width, quat_to_mat, up_alignment
from cove.core.types import SceneInfo, SimState

EE_HALF = 0.02  # nominal half extent of the hand for footprint tests
OPEN_WIDTH = 0.07
_ARITY = {"holding": 1, "on": 2, "in": 2, "near": 3, "near_xy": 3, "above": 3, "upright": 1, "tipped": 1,
          "present": 1, "open_gripper": 0, "lifted": 2}
_NUMERIC_ARG = {"near": 2, "near_xy": 2, "above": 2, "lifted": 1}  # index of the float argument
_TOKEN = re.compile(r"\s*(?:(?P<num>-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|-?\.\d+)|(?P<name>[A-Za-z_]\w*)|(?P<op>[()&|~,]))")


class PredicateError(ValueError):
    pass


# --------------------------------------------------------------- parsing
def _tokenize(expr: str) -> list[tuple[str, str]]:
    toks, pos, expr = [], 0, expr.rstrip()
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        if not m or m.end() == pos:
            raise PredicateError(f"bad token at {pos} in {expr!r}")
        kind = m.lastgroup
        toks.append((kind, m.group(kind)))
        pos = m.end()
    return toks


class _Parser:
    def __init__(self, expr: str):
        self.expr, self.toks, self.i = expr, _tokenize(expr), 0

    def peek(self) -> tuple[str, str] | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self, value: str | None = None, kind: str | None = None) -> str:
        t = self.peek()
        if t is None or (value is not None and t[1] != value) or (kind is not None and t[0] != kind):
            raise PredicateError(f"expected {value or kind} at token {self.i} in {self.expr!r}, got {t}")
        self.i += 1
        return t[1]

    def parse(self) -> tuple:
        node = self.or_()
        if self.peek() is not None:
            raise PredicateError(f"trailing tokens in {self.expr!r}: {self.toks[self.i:]}")
        return node

    def or_(self) -> tuple:
        node = self.and_()
        while self.peek() == ("op", "|"):
            self.i += 1
            node = ("or", node, self.and_())
        return node

    def and_(self) -> tuple:
        node = self.unary()
        while self.peek() == ("op", "&"):
            self.i += 1
            node = ("and", node, self.unary())
        return node

    def unary(self) -> tuple:
        t = self.peek()
        if t == ("op", "~"):
            self.i += 1
            return ("not", self.unary())
        if t == ("op", "("):
            self.i += 1
            node = self.or_()
            self.take(")")
            return node
        name = self.take(kind="name")
        if name in ("true", "false"):
            return ("const", name == "true")
        if name not in _ARITY:
            raise PredicateError(f"unknown predicate {name!r} in {self.expr!r}")
        self.take("(")
        args: list = []
        while self.peek() != ("op", ")"):
            if args:
                self.take(",")
            kind, val = self.peek() or ("", "")
            if kind not in ("name", "num"):
                raise PredicateError(f"bad argument {val!r} in {self.expr!r}")
            self.i += 1
            args.append(float(val) if kind == "num" else val)
        self.take(")")
        if len(args) != _ARITY[name]:
            raise PredicateError(f"{name} takes {_ARITY[name]} args, got {len(args)} in {self.expr!r}")
        for k, a in enumerate(args):
            if (k == _NUMERIC_ARG.get(name)) != isinstance(a, float):
                raise PredicateError(f"argument {k} of {name} has wrong type in {self.expr!r}")
        return ("pred", name, tuple(args))


@lru_cache(maxsize=4096)
def parse(expr: str) -> tuple:
    """Parse to a nested-tuple AST. Raises PredicateError on bad syntax."""
    return _Parser(expr).parse()


def object_names(expr: str) -> set[str]:
    """Object names referenced by an expression (excluding ``ee``/``any``)."""
    out: set[str] = set()

    def walk(n):
        if n[0] == "pred":
            out.update(a for a in n[2] if isinstance(a, str) and a not in ("ee", "any"))
        elif n[0] in ("and", "or"):
            walk(n[1]), walk(n[2])
        elif n[0] == "not":
            walk(n[1])

    walk(parse(expr))
    return out


def validate(expr: str, scene: SceneInfo) -> None:
    """Raise PredicateError if the expression is malformed or names unknown objects."""
    unknown = object_names(expr) - set(scene.names)
    if unknown:
        raise PredicateError(f"unknown objects {sorted(unknown)} in {expr!r}")


# ------------------------------------------------------------ evaluation
class _Ctx:
    def __init__(self, state: SimState, scene: SceneInfo):
        self.s, self.scene = state, scene
        self.size = np.array([o.size for o in scene.objects], dtype=float)
        self.R = quat_to_mat(state.obj_quat)  # (B, M, 3, 3), shared by half extents and grasp widths
        self.half = np.einsum("...ij,...j->...i", np.abs(self.R), 0.5 * self.size)  # (B, M, 3) == aabb_half
        self._gw: np.ndarray | None = None
        self._idx = {o.name: i for i, o in enumerate(scene.objects)}

    def gw(self) -> np.ndarray:
        if self._gw is None:
            self._gw = grasp_width(self.size, self.s.obj_quat, self.R)  # (B, M)
        return self._gw

    def idx(self, name: str) -> int:
        i = self._idx.get(name)
        if i is None:
            raise PredicateError(f"unknown object {name!r}")
        return i


    def box(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(centre (B,3), half extents (B,3)); the hand is a small box at the TCP."""
        if name == "ee":
            return self.s.ee_pos, np.full_like(self.s.ee_pos, EE_HALF)
        i = self.idx(name)
        return self.s.obj_pos[:, i], self.half[:, i]

    def present(self, name: str) -> np.ndarray:
        if name == "ee":
            return np.ones(len(self.s.ee_pos), dtype=bool)
        return self.s.obj_pos[:, self.idx(name), 2] > self.scene.table_z - 0.5


_CTX_LAST: list = [None]


def _ctx(state: SimState, scene: SceneInfo) -> _Ctx:
    """_Ctx of the most recent (state, scene) pair, reused while the SAME SimState object is queried again
    (many predicates are checked against one state per control step). Backends return a fresh SimState
    per ``state()`` call; never mutate a SimState's arrays in place after querying predicates on it."""
    c = _CTX_LAST[0]
    if c is not None and c.s is state and c.scene is scene:
        return c
    c = _Ctx(state, scene)
    _CTX_LAST[0] = c
    return c

def _holding(c: _Ctx, name: str) -> np.ndarray:
    if name == "any":
        out = np.zeros(len(c.s.ee_pos), dtype=bool)
        for o in c.scene.objects:
            if o.graspable and not o.static:
                out |= _holding(c, o.name)
        return out
    i = c.idx(name)
    d = c.s.obj_pos[:, i] - c.s.ee_pos
    gw = c.gw()[:, i]
    w = c.s.gripper_width
    return ((w > 0.003) & (w < gw + 0.004) & (np.linalg.norm(d[:, :2], axis=1) < 0.035)
            & (np.abs(d[:, 2]) < c.half[:, i, 2] + 0.01) & c.present(name))


def _inside_xy(pa: np.ndarray, pb: np.ndarray, hb: np.ndarray, margin: float = 0.0) -> np.ndarray:
    return (np.abs(pa[:, :2] - pb[:, :2]) <= hb[:, :2] + margin).all(1)


def _pred(c: _Ctx, name: str, args: tuple) -> np.ndarray:
    if name == "holding":
        return _holding(c, args[0])
    if name == "open_gripper":
        return c.s.gripper_width > OPEN_WIDTH
    if name in ("upright", "tipped"):
        up = up_alignment(c.s.obj_quat[:, c.idx(args[0])])
        return (up > 0.94) if name == "upright" else (up < 0.5)
    if name == "present":
        return c.present(args[0])
    if name == "lifted":
        p, h = c.box(args[0])
        return c.present(args[0]) & (p[:, 2] - h[:, 2] >= c.scene.table_z + args[1])
    a, b = args[0], args[1]
    (pa, ha), (pb, hb) = c.box(a), c.box(b)
    both = c.present(a) & c.present(b)
    bot_a, top_b, bot_b = pa[:, 2] - ha[:, 2], pb[:, 2] + hb[:, 2], pb[:, 2] - hb[:, 2]
    if name == "near":  # 3-D centre-to-centre distance
        return both & (np.linalg.norm(pa - pb, axis=1) < args[2])
    if name == "near_xy":  # horizontal centre distance (added 2026-12-02; existing predicates untouched)
        return both & (np.linalg.norm(pa[:, :2] - pb[:, :2], axis=1) < args[2])
    if name == "above":
        return both & _inside_xy(pa, pb, hb, 0.01) & (bot_a >= top_b + args[2])
    if name == "on":
        return both & _inside_xy(pa, pb, hb, 0.005) & (np.abs(bot_a - top_b) < 0.015)
    if name == "in":
        return both & _inside_xy(pa, pb, hb) & (bot_a >= bot_b - 0.01) & (bot_a <= top_b + 0.01)
    raise PredicateError(name)


def _eval(node: tuple, c: _Ctx) -> np.ndarray:
    op = node[0]
    if op == "and":
        return _eval(node[1], c) & _eval(node[2], c)
    if op == "or":
        return _eval(node[1], c) | _eval(node[2], c)
    if op == "not":
        return ~_eval(node[1], c)
    if op == "const":
        return np.full(len(c.s.ee_pos), node[1])
    return _pred(c, node[1], node[2])


def compile_predicate(expr: str) -> Callable[[SimState, SceneInfo], np.ndarray]:
    ast = parse(expr)
    return lambda state, scene: _eval(ast, _ctx(state, scene))


def check_batch(expr: str, state: SimState, scene: SceneInfo) -> np.ndarray:
    """Evaluate on every env of a batched SimState -> (B,) bool."""
    return _eval(parse(expr), _ctx(state, scene))


def check(expr: str, state: SimState, scene: SceneInfo, env_id: int = 0) -> bool:
    """Evaluate for one env (``state`` may be batched; ``env_id`` selects)."""
    return bool(check_batch(expr, state.select([env_id]), scene)[0])


def task_progress(state: SimState, checkpoints: Sequence[str], scene: SceneInfo) -> np.ndarray:
    """(B,) fraction of checkpoint predicates currently satisfied (0 if none given)."""
    if not checkpoints:
        return np.zeros(len(state.ee_pos))
    c = _ctx(state, scene)
    return np.mean([_eval(parse(e), c) for e in checkpoints], axis=0)


_PH = re.compile(r"\{(\w+)\}")


def format_template(template: str, params: dict) -> str:
    """Fill ``{key}`` placeholders, e.g. ``holding({obj})`` + {"obj": "mug_0"} -> ``holding(mug_0)``.
    Missing keys raise KeyError; non-string values are formatted with ``repr`` for floats."""
    def sub(m: re.Match) -> str:
        v = params[m.group(1)]
        return repr(float(v)) if isinstance(v, (float, np.floating)) else str(v)
    return _PH.sub(sub, template)
