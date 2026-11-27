"""Shaped rewards for one skill as an RL task (privileged SimState, numpy).

r_t = k * (phi(s_{t+1}) - phi(s_t))       potential shaping (distance terms per skill)
      + bonus * done_when(s_{t+1})          sparse success from the card's grounded predicate
      - step_cost - action_cost * |a|^2
Episodes terminate on success; time-out at the card's max_steps is a truncation.
Potential-based shaping keeps the optimal policy of the sparse task (Ng et al. 1999).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from cove.core.geometry import aabb_half, up_alignment
from cove.core.predicates import check_batch
from cove.core.types import SceneInfo, SimState

HOLLOW = frozenset({"bin", "sink", "basket", "box", "drawer", "pot", "tray"})


@dataclass
class RewardConfig:
    shaping: float = 20.0
    success_bonus: float = 5.0
    step_cost: float = 0.005
    action_cost: float = 0.005


def _holding(st: SimState, j: np.ndarray, size: np.ndarray) -> np.ndarray:
    from cove.core.geometry import grasp_width
    ar = np.arange(len(j))
    d = st.obj_pos[ar, j] - st.ee_pos
    gw = grasp_width(size[j], st.obj_quat[ar, j])
    hz = aabb_half(size[j], st.obj_quat[ar, j])[:, 2]
    w = st.gripper_width
    return (w > 0.003) & (w < gw + 0.004) & (np.linalg.norm(d[:, :2], axis=1) < 0.035) & (np.abs(d[:, 2]) < hz + 0.01)


# coarse / fine skills shaped like their closest mid analog (skills without an object slot, e.g.
# raise_to / move_toward / nudges, only get the generic ee-height or sparse shaping)
POTENTIAL_ALIAS = {"pick": "regrasp", "re_pick": "regrasp", "pick_and_place": "place_in",
                   "pick_and_stack": "stack_on", "align_over": "reach_above", "descend_to": "grasp",
                   "close_gripper": "grasp", "lower_into": "place_in", "lower_onto": "stack_on",
                   "let_go": "release", "raise_to": "retreat_and_hold"}


def potential(skill: str, st: SimState, scene: SceneInfo, obj: np.ndarray, dest: np.ndarray,
              param: np.ndarray) -> np.ndarray:
    """(B,) potential (higher is better) for a batch of envs all running ``skill``."""
    skill = POTENTIAL_ALIAS.get(skill, skill)
    size = np.array([o.size for o in scene.objects], dtype=float)
    ar = np.arange(len(obj))
    tz = scene.table_z
    op, oq = st.obj_pos[ar, obj], st.obj_quat[ar, obj]
    oh = aabb_half(size[obj], oq)
    otop, obot = op[:, 2] + oh[:, 2], op[:, 2] - oh[:, 2]
    ee, w = st.ee_pos, st.gripper_width
    hold = _holding(st, obj, size).astype(float)
    if (dest >= 0).any():
        di = np.maximum(dest, 0)
        dp, dq = st.obj_pos[ar, di], st.obj_quat[ar, di]
        dh = aabb_half(size[di], dq)
        dtop, dbot = dp[:, 2] + dh[:, 2], dp[:, 2] - dh[:, 2]
        hollow = np.array([scene.objects[k].category in HOLLOW for k in di])
        support = np.where(hollow, dbot + 0.012, dtop)
    xy_err = np.linalg.norm(ee[:, :2] - op[:, :2], axis=1)
    if skill == "reach_above":
        tgt = np.c_[op[:, :2], otop + param]
        return -np.linalg.norm(ee - tgt, axis=1) - 0.02 * (1 - w / 0.08)
    if skill in ("grasp", "regrasp"):
        tz_ = np.where(xy_err < 0.015, op[:, 2], otop + 0.06)
        reach = -(xy_err + np.abs(ee[:, 2] - tz_))
        lift = np.clip(obot - tz, 0.0, 0.06)
        return np.where(hold > 0, 0.1 + 2.0 * lift, reach - 0.02 * np.where(xy_err < 0.015, 0.0, 1 - w / 0.08))
    if skill == "lift":
        return hold * np.minimum(obot - tz, param) - 0.1 * (1 - hold)
    if skill == "carry_above":
        return hold * (-np.linalg.norm(op[:, :2] - dp[:, :2], axis=1) - 0.5 * np.abs(obot - (dtop + 0.05))) - 0.2 * (1 - hold)
    if skill in ("place_in", "stack_on"):
        tgt = np.c_[dp[:, :2], support + oh[:, 2]]
        return -np.linalg.norm(op - tgt, axis=1) + 0.05 * (1 - hold) * (np.linalg.norm(op - tgt, axis=1) < 0.03)
    if skill == "release":
        return w / 0.08
    if skill == "retreat_and_hold":
        return np.minimum(ee[:, 2] - tz, 0.25)
    if skill == "back_off":
        return np.minimum(np.linalg.norm(ee - op, axis=1), 0.15)
    if skill == "push_to":
        return -np.linalg.norm(op[:, :2] - dp[:, :2], axis=1) - 0.3 * np.linalg.norm(ee - op, axis=1)
    if skill == "upright":
        return 0.2 * up_alignment(oq) - 0.3 * (1 - hold) * xy_err
    return np.zeros(len(obj))


def success(done_when: list[str], st: SimState, scene: SceneInfo) -> np.ndarray:
    out = np.zeros(len(done_when), bool)
    groups: dict[str, list[int]] = {}
    for k, e in enumerate(done_when):
        groups.setdefault(e, []).append(k)
    for e, ks in groups.items():
        ks = np.asarray(ks)
        out[ks] = check_batch(e, st.select(ks), scene)
    return out


# ============================================================================ term vocabulary
# Declarative reward for ``cove.skills.spec.SkillSpec.reward``: a list of weighted terms from this FIXED
# vocabulary (no code from language models). ``potential`` terms are summed into phi (shaped as
# shaping * (phi(s') - phi(s))); ``step`` terms are added every step. A term may carry a ``gate``
# (predicate DSL template): the term counts only where the gate holds. Object args name an object
# param of the skill; float args are a literal or the name of a float param.
#
#   r_t = shaping * (phi(s_{t+1}) - phi(s_t)) + sum_step w * value
#   phi = sum_potential w * gate * value
@dataclass(frozen=True)
class TermDef:
    name: str
    mode: str  # "potential" | "step"
    objects: tuple[str, ...] = ()  # object-arg names (values = object param names)
    floats: tuple[tuple[str, float | None], ...] = ()  # (float-arg name, default or None = required)
    doc: str = ""


def _td(name, mode, objects=(), floats=(), doc=""):
    return name, TermDef(name, mode, tuple(objects), tuple(floats), doc)


TERMS: dict[str, TermDef] = dict([
    # distance-to / alignment
    _td("ee_to_above", "potential", ("obj",), (("height", 0.1),), "-|ee - point `height` m above obj's top|"),
    _td("ee_dist", "potential", ("obj",), (), "-|ee - obj centre|"),
    _td("ee_xy_to", "potential", ("obj",), (), "-horizontal |ee - obj| (alignment over obj)"),
    _td("grasp_approach", "potential", ("obj",), (),
        "-(xy error + z error to grasp pose: hover 6 cm above the top until aligned within 1.5 cm, then obj "
        "centre) - 0.02 * gripper closedness while not aligned"),
    _td("obj_xy_to", "potential", ("obj", "dest"), (), "-horizontal |obj - dest|"),
    _td("obj_height_over", "potential", ("obj", "dest"), (("dz", 0.05),), "-|obj bottom - (dest top + dz)|"),
    _td("obj_to_support", "potential", ("obj", "dest"), (),
        "-|obj - resting pose on/in dest| (hollow dest: its floor, else its top)"),
    _td("released_near_support", "potential", ("obj", "dest"), (("tol", 0.03),),
        "1 if obj not held and within tol of its resting pose on/in dest"),
    _td("ee_away", "potential", ("obj",), (("max", 0.15),), "min(|ee - obj|, max)"),
    # lift height
    _td("obj_lift", "potential", ("obj",), (("max", 0.15), ("min", -1.0)), "clip(obj bottom - counter, min, max)"),
    _td("ee_height", "potential", (), (("max", 0.25),), "min(ee height above counter, max)"),
    # gripper width / contact / orientation
    _td("gripper_open", "potential", (), (), "finger opening / 8 cm"),
    _td("gripper_closed", "potential", (), (), "1 - finger opening / 8 cm"),
    _td("holding", "potential", ("obj",), (), "1 if obj is held (contact/holding)"),
    _td("uprightness", "potential", ("obj",), (), "alignment of obj's body z with world z (1 = upright)"),
    _td("const", "potential", (), (), "1 (use with a gate)"),
    # per-step terms
    _td("success_bonus", "step", (), (), "1 on the step the success predicate holds"),
    _td("failure_penalty", "step", (), (), "-1 on the step a terminate predicate fires"),
    _td("action_penalty", "step", (), (), "-|a|^2"),
    _td("step_cost", "step", (), (), "-1 every step"),
])


def _support(st: SimState, scene: SceneInfo, size: np.ndarray, di: np.ndarray) -> np.ndarray:
    ar = np.arange(len(di))
    dp, dq = st.obj_pos[ar, di], st.obj_quat[ar, di]
    dh = aabb_half(size[di], dq)
    hollow = np.array([scene.objects[k].category in HOLLOW for k in di])
    return np.where(hollow, dp[:, 2] - dh[:, 2] + 0.012, dp[:, 2] + dh[:, 2])


def term_value(name: str, st: SimState, scene: SceneInfo, objs: dict[str, np.ndarray],
               floats: dict[str, np.ndarray]) -> np.ndarray:
    """(B,) value of one potential term. ``objs``/``floats``: arg name -> (B,) object index / value."""
    B = len(st.ee_pos)
    size = np.array([o.size for o in scene.objects], dtype=float)
    ar = np.arange(B)
    tz = scene.table_z
    ee, w = st.ee_pos, st.gripper_width
    if name == "const":
        return np.ones(B)
    if name == "gripper_open":
        return w / 0.08
    if name == "gripper_closed":
        return 1.0 - w / 0.08
    if name == "ee_height":
        return np.minimum(ee[:, 2] - tz, floats["max"])
    o = objs["obj"]
    op, oq = st.obj_pos[ar, o], st.obj_quat[ar, o]
    oh = aabb_half(size[o], oq)
    otop, obot = op[:, 2] + oh[:, 2], op[:, 2] - oh[:, 2]
    xy_err = np.linalg.norm(ee[:, :2] - op[:, :2], axis=1)
    if name == "ee_to_above":
        return -np.linalg.norm(ee - np.c_[op[:, :2], otop + floats["height"]], axis=1)
    if name == "ee_dist":
        return -np.linalg.norm(ee - op, axis=1)
    if name == "ee_xy_to":
        return -xy_err
    if name == "grasp_approach":
        tz_ = np.where(xy_err < 0.015, op[:, 2], otop + 0.06)
        return -(xy_err + np.abs(ee[:, 2] - tz_)) - 0.02 * np.where(xy_err < 0.015, 0.0, 1 - w / 0.08)
    if name == "ee_away":
        return np.minimum(np.linalg.norm(ee - op, axis=1), floats["max"])
    if name == "obj_lift":
        return np.clip(obot - tz, floats["min"], floats["max"])
    if name == "holding":
        return _holding(st, o, size).astype(float)
    if name == "uprightness":
        return up_alignment(oq)
    d = objs["dest"]
    dp = st.obj_pos[ar, d]
    if name == "obj_xy_to":
        return -np.linalg.norm(op[:, :2] - dp[:, :2], axis=1)
    if name == "obj_height_over":
        dtop = dp[:, 2] + aabb_half(size[d], st.obj_quat[ar, d])[:, 2]
        return -np.abs(obot - (dtop + floats["dz"]))
    tgt = np.c_[dp[:, :2], _support(st, scene, size, d) + oh[:, 2]]
    dist = np.linalg.norm(op - tgt, axis=1)
    if name == "obj_to_support":
        return -dist
    if name == "released_near_support":
        return (1.0 - _holding(st, o, size)) * (dist < floats["tol"])
    raise KeyError(f"unknown reward term {name!r}")


@dataclass
class CompiledTerm:
    name: str
    mode: str
    weight: float
    obj_cols: dict[str, int]  # arg -> column in the skill's object-param index array
    float_src: dict[str, tuple[str, Any]]  # arg -> ("lit", value) | ("col", column in float-param array)
    gate: str = ""


@dataclass
class CompiledReward:
    """One skill's reward, compiled against its param order (see ``compile_reward``)."""

    potential: list[CompiledTerm]
    step: dict[str, float]  # step-term name -> weight

    def phi(self, st: SimState, scene: SceneInfo, oidx: np.ndarray, fval: np.ndarray,
            gates: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """(B,) potential. ``oidx`` (B, n_obj) object indices, ``fval`` (B, n_float) float params,
        ``gates`` grounded-gate -> (B,) bool (precomputed by the caller, keyed by template)."""
        out = np.zeros(len(st.ee_pos))
        for t in self.potential:
            objs = {a: oidx[:, c] for a, c in t.obj_cols.items()}
            fl = {a: (np.full(len(out), v) if k == "lit" else fval[:, v]) for a, (k, v) in t.float_src.items()}
            v = t.weight * term_value(t.name, st, scene, objs, fl)
            if t.gate:
                v = v * gates[t.gate]
            out += v
        return out

    def step_reward(self, ok: np.ndarray, failed: np.ndarray, a2: np.ndarray) -> np.ndarray:
        s = self.step
        return (s.get("success_bonus", 0.0) * ok - s.get("failure_penalty", 0.0) * failed
                - s.get("action_penalty", 0.0) * a2 - s.get("step_cost", 0.0))


def compile_reward(terms: list, object_params: list[str], float_params: list[str]) -> CompiledReward:
    """``terms``: ``cove.skills.spec.RewardTerm``-like (term, weight, args, gate)."""
    pot, step = [], {}
    for t in terms:
        td = TERMS[t.term]
        if td.mode == "step":
            step[t.term] = step.get(t.term, 0.0) + float(t.weight)
            continue
        oc = {a: object_params.index(t.args[a]) for a in td.objects}
        fs = {}
        for a, default in td.floats:
            v = t.args.get(a, default)
            fs[a] = ("col", float_params.index(v)) if isinstance(v, str) else ("lit", float(v))
        pot.append(CompiledTerm(t.term, td.mode, float(t.weight), oc, fs, t.gate or ""))
    return CompiledReward(pot, step)
