"""Scripted IK-style micro-policies on the 7-D ee-delta action space (DECISIONS.md #4, #10).

Every skill is a small vectorized phase machine over a batch of envs. The same
controller runs on privileged ``SimState`` (``privileged=True``: teacher / scripted
fallback, must be labeled as privileged in results) or on ``NoisyState``
(``privileged=False``): then object poses go through ``_ObjectFilter`` (outlier
gating, smoothing, hold-last on dropped readings) and a held object is tracked
from proprioception (its pose is predicted from the hand pose and the grasp
offset, so carrying does not depend on vision).

Conventions shared by both backends:
- action[:3] = desired TCP velocity / (0.01 m per step); action[3:6] = world-frame
  rotation vector / (0.05 rad per step); action[6] = absolute finger width target
  ``(a + 1) / 2 * 0.08`` m.
- The gripper points down (``EE_DOWN``); fingers close along the hand's y axis.

Skills are interruptible: ``begin`` fully re-initialises per-env state, nothing
assumes a previous skill finished, and every phase is re-entrant from whatever
pose the arm is in (most skills first rise to a clearance height when they are
low and far from their target). Chunks are variable length: a skill's own phase
machine reaches a terminal "hold" phase (``finished``) or gives up (``failed``);
the runner additionally stops on the card's ``done_when`` (privileged, labeling only)
or ``max_steps``.

Competence in [0, 1] is a heuristic: progress stalls (commanded motion that does
not happen), failed grasp attempts, a held object that was lost (fingers closed
to ~0), too many dropped perception readings, phase overruns and the time budget.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from cove.core.geometry import (aabb_half, grasp_width, quat_apply, quat_conj, quat_from_axis_angle,
                                quat_from_yaw, quat_mul, quat_normalize, quat_to_mat)
from cove.core.types import ACTION_DIM, ARBITER_EVERY, NoisyState, ParamSpec, SceneInfo, SimState, SkillCard

GRIP_MAX = 0.08
POS_STEP = 0.01  # m per control step at |action| = 1
ROT_STEP = 0.05  # rad per control step at |action| = 1
EE_DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # gripper pointing down (180 deg about x)
EE_RADIUS = 0.02  # horizontal half extent of the hand (pushing)
HOLLOW_CATEGORIES = frozenset({"bin", "sink", "basket", "box", "drawer", "pot", "tray"})
OPEN_W = 0.075  # "fully open" for phase logic
CLOSED_W = 0.003  # fingers closed on nothing


@dataclass
class ScriptedConfig:
    """Tunables shared by all scripted skills."""

    gain: float = 12.0  # P gain on position error (action units per metre)
    rot_gain: float = 0.6  # fraction of the rotation error closed per step
    outlier_jump: float = 0.04  # m; noisy readings jumping further are gated ...
    outlier_confirm: int = 3  # ... unless confirmed this many steps in a row
    smooth: float = 0.5  # EMA weight of a new (accepted) reading
    max_retries: int = 3
    clear_z: float = 0.25  # retreat height above the counter (m)


# ------------------------------------------------------------------ helpers
def servo(ee: np.ndarray, target: np.ndarray, gain: np.ndarray | float, vmax: np.ndarray | float) -> np.ndarray:
    """P controller -> (n, 3) action, norm-limited to ``vmax`` (direction preserved)."""
    a = np.asarray(gain, float).reshape(-1, 1) * (target - ee)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    vm = np.asarray(vmax, float).reshape(-1, 1)
    return np.where(n > vm, a * vm / np.maximum(n, 1e-12), a)


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(np.asarray(q, float))
    q = np.where(q[..., :1] < 0, -q, q)  # shortest rotation
    s = np.linalg.norm(q[..., 1:], axis=-1)
    ang = 2.0 * np.arctan2(s, q[..., 0])
    k = np.where(s > 1e-9, ang / np.maximum(s, 1e-12), 2.0)
    return q[..., 1:] * k[..., None]


def orient(eq: np.ndarray, q_des: np.ndarray, frac: float) -> np.ndarray:
    """Rotation action closing ``frac`` of the world-frame orientation error per step."""
    err = quat_to_rotvec(quat_mul(q_des, quat_conj(eq)))
    return np.clip(frac * err / ROT_STEP, -1.0, 1.0)


def down_quat(yaw: np.ndarray) -> np.ndarray:
    return quat_mul(quat_from_yaw(yaw), np.broadcast_to(EE_DOWN, np.shape(yaw) + (4,)))


def ee_yaw(eq: np.ndarray) -> np.ndarray:
    R = quat_to_mat(eq)
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


def wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def nearest_sym_yaw(target: np.ndarray, current: np.ndarray, period: float) -> np.ndarray:
    """``target + k * period`` closest to ``current``."""
    return current + (wrap((target - current) * (2 * np.pi / period)) * period / (2 * np.pi))


def grip_keep(w: np.ndarray) -> np.ndarray:
    """Gripper command that holds the current width (never opens on a held object)."""
    return np.clip(2.0 * np.asarray(w, float) / GRIP_MAX - 1.0, -1.0, 1.0)


def select_obs(obs: NoisyState | SimState, ids: Sequence[int] | np.ndarray) -> NoisyState | SimState:
    """Row-select a batched observation (``NoisyState`` has no ``select`` in core/types)."""
    ids = np.asarray(ids)
    if isinstance(obs, SimState):
        return obs.select(ids)
    return NoisyState(**{k: getattr(obs, k)[ids] for k in obs.__dataclass_fields__})


# ------------------------------------------------------------------ per-env state
class _Store:
    """Per-env arrays indexed by env id (grown on demand). Field shapes may use -1 for the
    number of scene objects ``m``."""

    def __init__(self, fields: dict[str, tuple[tuple[int, ...], Any, Any]], m: int):
        self.fields = {k: (tuple(m if d == -1 else d for d in shape), dt, dv) for k, (shape, dt, dv) in fields.items()}
        self.n = 0
        self.a: dict[str, np.ndarray] = {}
        self._grow(8)

    def _grow(self, n: int) -> None:
        for k, (shape, dtype, default) in self.fields.items():
            new = np.empty((n,) + shape, dtype=dtype)
            new[...] = default
            if k in self.a:
                new[: self.n] = self.a[k]
            self.a[k] = new
        self.n = n

    def ensure(self, n: int) -> None:
        if n > self.n:
            self._grow(max(n, 2 * self.n))

    def reset(self, ids: np.ndarray) -> None:
        for k, (shape, dtype, default) in self.fields.items():
            self.a[k][ids] = default

    def __getitem__(self, k: str) -> np.ndarray:
        return self.a[k]


_BASE_FIELDS: dict[str, tuple[tuple[int, ...], Any, Any]] = {
    "active": ((), bool, False), "fresh": ((), bool, True),
    "t": ((), np.int64, 0), "phase": ((), np.int64, 0), "tp": ((), np.int64, 0),
    "retries": ((), np.int64, 0), "failed": ((), bool, False), "lost": ((), bool, False),
    "anchor": ((3,), float, 0.0), "qanchor": ((4,), float, (1.0, 0.0, 0.0, 0.0)),
    "vec": ((3,), float, 0.0), "aux": ((), np.int64, 0), "fval": ((), float, 0.0),
    "prev_ee": ((3,), float, 0.0), "prev_a": ((3,), float, 0.0),
    "stall": ((), np.int64, 0), "zstall": ((), np.int64, 0), "unexp_stall": ((), np.int64, 0),
    "inv_n": ((), np.int64, 0), "comp": ((), float, 1.0), "prev_w": ((), float, GRIP_MAX),
    "gkeep": ((), float, 1.0),
    # object estimate filter (shape -1 => number of scene objects)
    "est_p": ((-1, 3), float, 0.0), "est_q": ((-1, 4), float, (1.0, 0.0, 0.0, 0.0)),
    "pend": ((-1,), np.int64, 0),
    # held-object belief (from proprioception)
    "held": ((), np.int64, -1), "off": ((3,), float, 0.0), "qrel": ((4,), float, (1.0, 0.0, 0.0, 0.0)),
    # skill-specific spare pose (Upright: hand pose at the grasp, to undo a turn that cannot finish)
    "paux": ((3,), float, 0.0), "qaux": ((4,), float, (1.0, 0.0, 0.0, 0.0)),
}


class Ctx:
    """Per-call view: hand state + estimated poses of the skill's object params."""

    def __init__(self, skill: "ScriptedSkill", ids: np.ndarray, obs: NoisyState | SimState):
        S = skill.S
        self.ids, self.n = ids, len(ids)
        self.ee, self.eq, self.w = obs.ee_pos, obs.ee_quat, obs.gripper_width
        self.tz = skill.scene.table_z
        self.phase, self.tp, self.t = S["phase"][ids], S["tp"][ids], S["t"][ids]
        self.ar = np.arange(self.n)
        self.skill = skill
        self.tgt = self.ee.copy()
        self.gain = np.full(self.n, skill.cfg.gain)
        self.vmax = np.ones(self.n)
        self.grip = S["gkeep"][ids].copy()
        self.q_des = down_quat(ee_yaw(self.eq))  # default: stay pointing down at the current yaw
        self.rot_frac = np.full(self.n, skill.cfg.rot_gain)
        self.rot_vmax = np.ones(self.n)  # cap on |rotation action| (1 = ROT_STEP rad per step)
        self.contact_ok = np.zeros(self.n, bool)  # stalls are expected (contact phases)
        self.need_hold = np.zeros(self.n, bool)  # the skill relies on holding its object

    def obj(self, key: str) -> dict[str, np.ndarray]:
        """Estimated pose/extent of the object bound to param ``key``."""
        sk = self.skill
        j = sk.S["p_" + key][self.ids]
        p = sk.S["est_p"][self.ids, j]
        q = sk.S["est_q"][self.ids, j]
        size = sk.size[j]
        h = aabb_half(size, q)
        return {"j": j, "p": p, "q": q, "h": h, "top": p[:, 2] + h[:, 2], "bot": p[:, 2] - h[:, 2],
                "gw": grasp_width(size, q), "size": size,
                "hollow": np.array([sk.scene.objects[k].category in HOLLOW_CATEGORIES for k in j])}

    def held(self, key: str) -> np.ndarray:
        return self.skill.S["held"][self.ids] == self.skill.S["p_" + key][self.ids]


class ScriptedSkill:
    """Base class implementing the ``Skill`` protocol for a scripted phase machine.

    Subclasses define ``CARD``, ``FLOAT_DEFAULTS`` and ``_plan(c: Ctx)`` which fills
    ``c.tgt / c.gain / c.vmax / c.grip / c.q_des`` and calls ``self._goto``.
    ``DONE_PHASE`` / ``FAIL_PHASE`` are the terminal phases.
    """

    CARD: SkillCard
    DONE_PHASE = 99
    FAIL_PHASE = 98
    PHASE_BUDGET = 150  # steps per phase before competence drops

    def __init__(self, privileged: bool = True, card: SkillCard | None = None, cfg: ScriptedConfig | None = None):
        self.card = card or self.CARD
        self.privileged = bool(privileged)
        self.cfg = cfg or ScriptedConfig()
        fields = dict(_BASE_FIELDS)
        for p in self.card.params:
            fields["p_" + p.name] = ((), np.int64 if p.type == "object" else float, 0)
        self._fields = fields
        self.S: _Store | None = None
        self.scene: SceneInfo | None = None
        self.size = np.zeros((0, 3))

    # ------------------------------------------------------------- protocol
    def begin(self, env_ids: Sequence[int], params: Sequence[dict[str, Any]], scene: SceneInfo) -> None:
        ids = np.asarray(list(env_ids), dtype=np.int64)
        if isinstance(params, dict):
            params = [params] * len(ids)
        if len(params) != len(ids):
            raise ValueError(f"{len(params)} param dicts for {len(ids)} envs")
        if self.scene is None or self.scene is not scene:
            self.scene = scene
            self.size = np.array([o.size for o in scene.objects], dtype=float)
            self.S = _Store(self._fields, len(scene.objects))
        self.S.ensure(int(ids.max()) + 1 if len(ids) else 1)
        self.S.reset(ids)
        for p in self.card.params:
            vals = [self._param(p, d) for d in params]
            self.S["p_" + p.name][ids] = vals
        self.S["active"][ids] = True

    def act(self, env_ids: Sequence[int], obs: NoisyState | SimState) -> np.ndarray:
        ids = np.asarray(list(env_ids), dtype=np.int64)
        if not len(ids):
            return np.zeros((0, ACTION_DIM))
        S = self.S
        self._update_estimates(ids, obs)
        fresh = S["fresh"][ids]
        if fresh.any():
            f = ids[fresh]
            S["anchor"][f] = obs.ee_pos[fresh]
            S["qanchor"][f] = obs.ee_quat[fresh]
            S["prev_ee"][f] = obs.ee_pos[fresh]
            S["prev_w"][f] = obs.gripper_width[fresh]
            S["gkeep"][f] = grip_keep(obs.gripper_width[fresh])
            self._init_belief(f, select_obs(obs, np.nonzero(fresh)[0]))
            S["fresh"][f] = False
        self._track_stalls(ids, obs)
        c = Ctx(self, ids, obs)
        self._plan(c)
        a = np.zeros((len(ids), ACTION_DIM))
        a[:, :3] = servo(c.ee, c.tgt, c.gain, c.vmax)
        a[:, 3:6] = np.clip(orient(c.eq, c.q_des, c.rot_frac[:, None]), -c.rot_vmax[:, None], c.rot_vmax[:, None])
        a[:, 6] = c.grip
        a = np.clip(a, -1.0, 1.0)
        S["prev_a"][ids] = a[:, :3]
        S["prev_ee"][ids] = obs.ee_pos
        S["prev_w"][ids] = obs.gripper_width
        S["t"][ids] += 1
        S["tp"][ids] += 1
        self._update_competence(ids, c, obs)
        return a

    def competence(self, env_ids: Sequence[int], obs: NoisyState | SimState) -> np.ndarray:
        ids = np.asarray(list(env_ids), dtype=np.int64)
        return self.S["comp"][ids].copy()

    # ---------------------------------------------------- extra (non-protocol) API
    def finished(self, env_ids: Sequence[int]) -> np.ndarray:
        """(n,) the phase machine reached its terminal hold phase (skill's own estimate)."""
        return self.S["phase"][np.asarray(list(env_ids), dtype=np.int64)] == self.DONE_PHASE

    def failed(self, env_ids: Sequence[int]) -> np.ndarray:
        """(n,) the skill gave up (retries exhausted / object lost)."""
        ids = np.asarray(list(env_ids), dtype=np.int64)
        return self.S["phase"][ids] == self.FAIL_PHASE

    def phase(self, env_ids: Sequence[int]) -> np.ndarray:
        return self.S["phase"][np.asarray(list(env_ids), dtype=np.int64)].copy()

    # -------------------------------------------------------------- internals
    FLOAT_DEFAULTS: dict[str, float] = {}

    def _param(self, spec: ParamSpec, d: dict[str, Any]):
        if spec.type == "object":
            if spec.name not in d:
                raise KeyError(f"{self.card.name}: missing object param {spec.name!r}")
            return self.scene.index(str(d[spec.name]))
        if spec.type == "enum":  # stored as the index into ``choices``
            v = d.get(spec.name, self.FLOAT_DEFAULTS.get(spec.name, spec.choices[0]))
            return float(spec.choices.index(v) if isinstance(v, str) else v)
        if spec.name in d and d[spec.name] is not None:
            v = float(d[spec.name])
        elif spec.name in self.FLOAT_DEFAULTS:
            v = self.FLOAT_DEFAULTS[spec.name]
        else:
            v = 0.5 * (spec.lo + spec.hi)
        if spec.lo is not None:
            v = max(v, spec.lo)
        if spec.hi is not None:
            v = min(v, spec.hi)
        return v

    def _goto(self, c: Ctx, mask: np.ndarray, phase: int) -> None:
        """Switch the masked envs (rows of ``c``) to ``phase``."""
        if not np.any(mask):
            return
        e = c.ids[mask]
        self.S["phase"][e] = phase
        self.S["tp"][e] = -1  # becomes 0 after this act's increment
        self.S["anchor"][e] = c.ee[mask]
        self.S["qanchor"][e] = c.eq[mask]
        self.S["zstall"][e] = 0
        self.S["stall"][e] = 0

    def _update_estimates(self, ids: np.ndarray, obs: NoisyState | SimState) -> None:
        S, cfg = self.S, self.cfg
        z, zq = obs.obj_pos, obs.obj_quat
        if isinstance(obs, SimState) or not hasattr(obs, "obj_valid"):
            S["est_p"][ids], S["est_q"][ids] = z, zq
            return
        valid = np.asarray(obs.obj_valid, bool)
        fresh = S["fresh"][ids]
        est, estq, pend = S["est_p"][ids], S["est_q"][ids], S["pend"][ids]
        est[fresh], estq[fresh], pend[fresh] = z[fresh], zq[fresh], 0
        jump = np.linalg.norm(z - est, axis=-1)
        ok = valid & (jump < cfg.outlier_jump)
        big = valid & ~ok
        pend = np.where(big, pend + 1, np.where(ok, 0, pend))
        accept = big & (pend >= cfg.outlier_confirm)
        est = np.where(ok[..., None], est + cfg.smooth * (z - est), est)
        est = np.where(accept[..., None], z, est)
        estq = np.where((ok | accept)[..., None], zq, estq)
        pend = np.where(accept, 0, pend)
        S["inv_n"][ids] = np.where(valid.mean(-1) < 0.999, S["inv_n"][ids] + 1, 0)
        # held object: predicted from proprioception
        h = S["held"][ids]
        hm = h >= 0
        if hm.any():
            r = np.nonzero(hm)[0]
            e = ids[r]
            est[r, h[r]] = obs.ee_pos[r] + quat_apply(obs.ee_quat[r], S["off"][e])
            estq[r, h[r]] = quat_mul(obs.ee_quat[r], S["qrel"][e])
        S["est_p"][ids], S["est_q"][ids], S["pend"][ids] = est, estq, pend

    def _init_belief(self, ids: np.ndarray, obs: NoisyState | SimState) -> None:
        """At chunk start: is the skill's ``obj`` already in the hand?"""
        if "p_obj" not in self.S.a:
            return
        j = self.S["p_obj"][ids]
        p = self.S["est_p"][ids, j]
        q = self.S["est_q"][ids, j]
        gw = grasp_width(self.size[j], q)
        hz = aabb_half(self.size[j], q)[:, 2]
        d = p - obs.ee_pos
        w = obs.gripper_width
        # width margin below the holding predicate's (gw + 0.004): a chunk that ends on ``~holding`` (upright,
        # place_in, release) hands over fingers just past gw + 0.004; with gw + 0.008 the next skill believed it
        # still held the object and chased its hand-predicted pose until timeout (noisy state only; 2026-11-28)
        held = (w > CLOSED_W) & (w < gw + 0.002) & (np.linalg.norm(d[:, :2], axis=1) < 0.04) & \
               (np.abs(d[:, 2]) < hz + 0.02)
        self._set_held(ids[held], j[held], obs.ee_pos[held], obs.ee_quat[held])

    def _set_held(self, e: np.ndarray, j: np.ndarray, ee: np.ndarray, eq: np.ndarray) -> None:
        if not len(e):
            return
        S = self.S
        p, q = S["est_p"][e, j], S["est_q"][e, j]
        d = p - ee
        d[:, :2] = np.clip(d[:, :2], -0.025, 0.025)
        S["off"][e] = np.einsum("bji,bj->bi", quat_to_mat(eq), d)  # into the hand frame
        S["qrel"][e] = quat_mul(quat_conj(eq), q)
        S["held"][e] = j

    def _clear_held(self, e: np.ndarray) -> None:
        if not len(e):
            return
        S = self.S
        S["held"][e] = -1
        S["pend"][e] = self.cfg.outlier_confirm  # accept the next reading of whatever was held

    def _track_stalls(self, ids: np.ndarray, obs: NoisyState | SimState) -> None:
        S = self.S
        disp = obs.ee_pos - S["prev_ee"][ids]
        pa = S["prev_a"][ids]
        cmd = np.linalg.norm(pa, axis=1)
        moved = np.einsum("bi,bi->b", disp, pa / np.maximum(cmd, 1e-9)[:, None])
        stalled = (cmd > 0.2) & (moved < 0.25 * cmd * POS_STEP)
        S["stall"][ids] = np.where(stalled, S["stall"][ids] + 1, 0)
        zst = (pa[:, 2] < -0.1) & (disp[:, 2] > -0.0004)
        S["zstall"][ids] = np.where(zst, S["zstall"][ids] + 1, 0)
        # lost object: the hand was believed to hold something and the fingers closed on nothing
        h = S["held"][ids]
        lost = (h >= 0) & (obs.gripper_width < CLOSED_W)
        if lost.any():
            S["lost"][ids[lost]] = True
            self._clear_held(ids[lost])

    def _update_competence(self, ids: np.ndarray, c: Ctx, obs: NoisyState | SimState) -> None:
        S = self.S
        st = np.where(c.contact_ok, 0, S["stall"][ids])
        S["unexp_stall"][ids] = np.where(st > 3, S["unexp_stall"][ids] + 1, np.maximum(S["unexp_stall"][ids] - 1, 0))
        f_stall = 1.0 - 0.07 * np.minimum(S["unexp_stall"][ids], 10)
        f_retry = 0.6 ** S["retries"][ids]
        f_lost = np.where(c.need_hold & S["lost"][ids], 0.05, 1.0)
        frac = S["t"][ids] / max(self.card.max_steps, 1)
        f_time = 1.0 - 0.5 * np.clip((frac - 0.6) / 0.4, 0.0, 1.0)
        f_valid = 1.0 - 0.03 * np.minimum(S["inv_n"][ids], 10)
        ph = S["phase"][ids]
        f_phase = np.where((S["tp"][ids] > self.PHASE_BUDGET) & (ph != self.DONE_PHASE), 0.6, 1.0)
        comp = f_stall * f_retry * f_lost * f_time * f_valid * f_phase
        comp = np.where(ph == self.FAIL_PHASE, 0.0, comp)
        S["comp"][ids] = np.clip(comp, 0.0, 1.0)

    # ---- reusable motion fragments (operate on masked rows of c) ----
    def _hover_then(self, c: Ctx, m: np.ndarray, xy: np.ndarray, hover_z: np.ndarray, next_phase: int,
                    tol: float = 0.008, yaw: np.ndarray | None = None, grip: float | None = 1.0,
                    need_open: bool = False, low_z: np.ndarray | None = None) -> None:
        """Rise to ``hover_z`` if low and far, move above ``xy`` at ``hover_z``; then ``next_phase``."""
        if not m.any():
            return
        ee = c.ee
        dxy = np.linalg.norm(xy - ee[:, :2], axis=1)
        low = ee[:, 2] < (hover_z if low_z is None else low_z) - 0.015
        rise = m & low & (dxy > 0.02)
        tgt = np.c_[xy, hover_z]
        tgt[rise] = np.c_[ee[rise, :2], hover_z[rise]]
        c.tgt[m] = tgt[m]
        if grip is not None:
            c.grip[m] = grip
        yaw_ok = np.ones(c.n, bool)
        if yaw is not None:
            c.q_des[m] = down_quat(yaw[m])
            yaw_ok = np.abs(wrap(yaw - ee_yaw(c.eq))) < 0.08
        reached = m & (dxy < tol) & (np.abs(ee[:, 2] - hover_z) < 0.012) & yaw_ok
        if need_open:
            reached &= c.w > OPEN_W
        self._goto(c, reached, next_phase)

    def _grasp_yaw(self, c: Ctx, o: dict[str, np.ndarray]) -> np.ndarray:
        """Hand yaw that puts the fingers across the object's footprint (90 deg symmetric)."""
        R = quat_to_mat(o["q"])
        oyaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        return nearest_sym_yaw(oyaw, ee_yaw(c.eq), np.pi / 2)

    def _in_hand(self, ids: np.ndarray, ee: np.ndarray, w: np.ndarray) -> np.ndarray:
        """(n,) some graspable object sits between nearly-closed fingers (same test as the
        ``holding`` predicate, slightly stricter on width), from the skill's own estimates."""
        out = np.zeros(len(ids), bool)
        for j, o in enumerate(self.scene.objects):
            if not o.graspable or o.static:
                continue
            p, q = self.S["est_p"][ids, j], self.S["est_q"][ids, j]
            d = p - ee
            gw = grasp_width(self.size[j], q)
            hz = aabb_half(self.size[j], q)[:, 2]
            out |= (w > CLOSED_W) & (w < gw + 0.003) & (np.linalg.norm(d[:, :2], axis=1) < 0.035) & \
                (np.abs(d[:, 2]) < hz + 0.01)
        return out

    def _held_index(self, ids: np.ndarray, ee: np.ndarray, w: np.ndarray) -> np.ndarray:
        """(n,) index of the object estimated to be in the hand, or -1."""
        out = np.full(len(ids), -1)
        for j, o in enumerate(self.scene.objects):
            if not o.graspable or o.static:
                continue
            p, q = self.S["est_p"][ids, j], self.S["est_q"][ids, j]
            d = p - ee
            gw = grasp_width(self.size[j], q)
            hz = aabb_half(self.size[j], q)[:, 2]
            hit = (w > CLOSED_W) & (w < gw + 0.006) & (np.linalg.norm(d[:, :2], axis=1) < 0.04) & \
                (np.abs(d[:, 2]) < hz + 0.015)
            out = np.where(hit & (out < 0), j, out)
        return out

    def _plan(self, c: Ctx) -> None:  # pragma: no cover - abstract
        raise NotImplementedError


# ============================================================================ skills
OBJ = ParamSpec("obj", "object", "object to act on")
DEST = ParamSpec("dest", "object", "container or zone (destination)")
BASE = ParamSpec("base", "object", "object to stack onto")


class ReachAbove(ScriptedSkill):
    CARD = SkillCard(
        "reach_above", "Move the open gripper to hover a few centimetres above an object, ready to grasp it.",
        (OBJ, ParamSpec("height", "float", "hover height above the object's top (m)", lo=0.05, hi=0.15)),
        ("progress", "recovery"), "present({obj}) & ~holding(any)",
        "above(ee,{obj},0.02) & open_gripper() & ~holding(any)", 150)

    def _plan(self, c: Ctx) -> None:
        o = c.obj("obj")
        hz = o["top"] + self.S["p_height"][c.ids]
        yaw = self._grasp_yaw(c, o)
        m0 = c.phase == 0
        self._hover_then(c, m0, o["p"][:, :2], hz, self.DONE_PHASE, yaw=yaw)
        md = c.phase == self.DONE_PHASE
        c.tgt[md] = np.c_[o["p"][md, :2], hz[md]]
        c.grip[md] = 1.0
        c.q_des[md] = down_quat(yaw[md])


class Grasp(ScriptedSkill):
    """Phases: 0 approach (hover, open, yaw), 1 descend, 2 close, 3 lift (regrasp only),
    4 retry (open + rise), DONE hold closed."""

    CARD = SkillCard(
        "grasp", "Lower the open gripper around an object, close the fingers on it and pick it up a little.",
        (OBJ,), ("progress",), "present({obj}) & ~holding(any) & near(ee,{obj},0.3)",
        "holding({obj}) & lifted({obj},0.015)", 220)
    LIFT_TO: float | None = 0.025  # object-bottom height above the counter after closing
    HOVER = 0.06
    SEARCH = np.array([0.0, 0.008, -0.008, 0.016, -0.016])  # m along the finger axis, per retry

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        o = c.obj("obj")
        held = c.held("obj")
        yaw = self._grasp_yaw(c, o)
        hover = o["top"] + self.HOVER
        gz = np.maximum(o["p"][:, 2], c.tz + 0.012)
        # retry search along the finger-closing axis (same offsets as fine.DescendTo): with biased
        # pose estimates a finger lands on a tight-fit object's rim again and again at the same spot
        # (measured on IsaacSim, noisy state: 6/32 mug grasps timed out after 3 identical retries)
        fy = quat_to_mat(down_quat(yaw))[:, :2, 1]
        sk = self.SEARCH[np.minimum(S["retries"][ids], len(self.SEARCH) - 1)]
        oxy = o["p"][:, :2] + sk[:, None] * fy
        dxy = np.linalg.norm(oxy - c.ee[:, :2], axis=1)
        ph = c.phase
        # 0: approach (tight-fit objects, e.g. a 7 cm mug in the 8 cm Franka hand, need a tighter
        # xy alignment before descending, else a finger lands on the rim: measured on IsaacSim)
        m = ph == 0
        tol = np.where(o["gw"] > GRIP_MAX - 0.02, 0.004, 0.008)
        self._hover_then(c, m, oxy, hover, 1, tol=tol, yaw=yaw, need_open=True,
                         low_z=o["top"] + 0.03)
        start_low = m & (dxy < tol) & (c.ee[:, 2] < hover) & (c.ee[:, 2] > o["top"] + 0.005) & \
            (c.w > OPEN_W) & (np.abs(wrap(yaw - ee_yaw(c.eq))) < 0.08)
        self._goto(c, start_low & (c.phase == 0), 1)  # already aligned below hover: descend directly
        # 1: descend
        m = ph == 1
        if m.any():
            c.tgt[m] = np.c_[oxy[m], gz[m]]
            c.gain[m], c.vmax[m], c.grip[m] = 10.0, 0.6, 1.0
            c.q_des[m] = down_quat(yaw[m])
            c.contact_ok[m] = True
            self._goto(c, m & (dxy > 0.025), 0)  # object moved: re-approach
            # progress-based stall (S.fval = lowest z so far, S.aux = steps since 2 mm of progress):
            # on a physical sim the P-controller's z action decays below the ``zstall`` threshold
            # while a finger rests on the object, so the descent could hang forever.
            e = ids[m]
            new = c.tp[m] == 0
            S["fval"][e] = np.where(new, c.ee[m, 2], S["fval"][e])
            better = c.ee[m, 2] < S["fval"][e] - 0.002
            S["fval"][e] = np.where(better, c.ee[m, 2], S["fval"][e])
            S["aux"][e] = np.where(new | better, 0, S["aux"][e] + 1)
            stuck = np.zeros(c.n, bool)
            stuck[m] = S["aux"][e] >= 8
            deep = c.ee[:, 2] < o["top"] - np.minimum(0.02, 0.4 * o["size"][:, 2])  # fingers around it
            blocked = m & (((S["zstall"][ids] >= 6) & (c.ee[:, 2] > gz + 0.01)) | (stuck & ~deep))
            self._goto(c, blocked & (c.phase == 1), 4)
            self._goto(c, m & ((np.abs(c.ee[:, 2] - gz) < 0.005) | (stuck & deep)) & (c.phase == 1), 2)
        # 2: close
        m = ph == 2
        if m.any():
            c.tgt[m] = S["anchor"][ids[m]]
            c.grip[m] = -1.0
            c.contact_ok[m] = True
            settled = (c.tp >= 4) & ((np.abs(c.w - S["prev_w"][ids]) < 2e-4) | (c.w < CLOSED_W))
            ok = m & settled & (c.w > CLOSED_W + 0.001)
            miss = m & settled & ~ok
            if ok.any():
                self._set_held(ids[ok], o["j"][ok], c.ee[ok], c.eq[ok])
                S["lost"][ids[ok]] = False
            self._goto(c, ok, 3 if self.LIFT_TO is not None else self.DONE_PHASE)
            self._goto(c, miss, 4)
        # 3: lift (regrasp)
        m = ph == 3
        if m.any():
            ext = c.ee[:, 2] - o["bot"]
            z = np.maximum(c.tz + self.LIFT_TO + ext + 0.01, S["anchor"][ids, 2] + self.LIFT_TO)
            c.tgt[m] = np.c_[S["anchor"][ids[m], :2], z[m]]
            c.gain[m], c.vmax[m], c.grip[m] = 8.0, 0.6, -1.0
            c.need_hold[m] = True
            # one-sided: reach the lift height (a 1 cm two-sided tolerance stopped 8 mm short, leaving
            # a tilted mug below done_when's lifted(obj, 0.015) on IsaacSim)
            self._goto(c, m & (c.ee[:, 2] > z - 0.003), self.DONE_PHASE)
            self._goto(c, m & ~held & S["lost"][ids], 4)
        # 4: retry: open and rise
        m = ph == 4
        if m.any():
            c.tgt[m] = np.c_[c.ee[m, :2], hover[m]]
            c.grip[m] = 1.0
            up = m & (c.w > OPEN_W) & (c.ee[:, 2] > hover - 0.015)
            if up.any():
                S["retries"][ids[up]] += 1
                S["lost"][ids[up]] = False
                gave_up = up & (S["retries"][ids] > self.cfg.max_retries)
                self._goto(c, gave_up, self.FAIL_PHASE)
                self._goto(c, up & ~gave_up, 0)
        # terminal
        m = ph == self.DONE_PHASE
        if m.any():
            c.tgt[m] = S["anchor"][ids[m]]
            c.grip[m] = -1.0
            c.need_hold[m] = True
            self._goto(c, m & S["lost"][ids], 4)  # dropped while holding: try again
        m = ph == self.FAIL_PHASE
        if m.any():
            c.tgt[m] = S["anchor"][ids[m]]
            c.grip[m] = 1.0


class Regrasp(Grasp):
    CARD = SkillCard(
        "regrasp", "Recover a dropped or slipping object: open the gripper, re-approach the object, "
        "grasp it again and lift it a little.",
        (OBJ,), ("recovery",), "present({obj}) & ~holding({obj})", "holding({obj}) & lifted({obj},0.05)", 350)
    LIFT_TO = 0.07
    HOVER = 0.07


class Lift(ScriptedSkill):
    CARD = SkillCard(
        "lift", "Lift the held object straight up off its support.",
        (OBJ, ParamSpec("height", "float", "object-bottom height above the counter (m)", lo=0.10, hi=0.20)),
        ("progress",), "holding({obj})", "holding({obj}) & lifted({obj},0.08)", 100)

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        o = c.obj("obj")
        ext = c.ee[:, 2] - o["bot"]
        z = c.tz + S["p_height"][ids] + ext
        m = c.phase == 0
        c.tgt[m] = np.c_[S["anchor"][ids[m], :2], z[m]]
        c.gain[m], c.vmax[m] = 8.0, 0.6
        c.grip[:] = -1.0
        c.need_hold[:] = True
        self._goto(c, m & (np.abs(c.ee[:, 2] - z) < 0.01), self.DONE_PHASE)
        self._goto(c, S["lost"][ids], self.FAIL_PHASE)
        md = c.phase == self.DONE_PHASE
        c.tgt[md] = S["anchor"][ids[md]]
        mf = c.phase == self.FAIL_PHASE
        c.tgt[mf] = S["anchor"][ids[mf]]


class _Transport(ScriptedSkill):
    """Shared carry logic: 0 rise to carry height, 1 move above dest, then subclass phases."""

    DEST_KEY = "dest"
    AFTER_CARRY = 99

    def _carry(self, c: Ctx) -> tuple[dict, dict, np.ndarray, np.ndarray]:
        S, ids = self.S, c.ids
        o, d = c.obj("obj"), c.obj(self.DEST_KEY)
        ext = np.clip(c.ee[:, 2] - o["bot"], 0.0, 0.3)  # object extent below the TCP
        cz = np.maximum(d["top"] + ext + 0.05, c.tz + 0.12 + ext)
        off = o["p"][:, :2] - c.ee[:, :2]  # held-object offset (from proprio when held)
        xy = d["p"][:, :2] - off
        c.grip[:] = -1.0
        ph = c.phase
        m = (ph == 0) | (ph == 1)
        c.need_hold[m] = True
        c.gain[m], c.vmax[m] = 8.0, 0.7
        self._hover_then(c, ph == 0, xy, cz, self.AFTER_CARRY, tol=0.008, grip=-1.0)
        # phase 1 is unused by _hover_then (it rises and moves in one phase); kept for subclasses
        self._goto(c, (c.phase <= 1) & S["lost"][ids], self.FAIL_PHASE)
        return o, d, xy, ext


class CarryAbove(_Transport):
    CARD = SkillCard(
        "carry_above", "Carry the held object to hover just above a destination.",
        (OBJ, DEST), ("progress",), "holding({obj})", "holding({obj}) & above({obj},{dest},0.01)", 200)

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        o, d, xy, ext = self._carry(c)
        md = c.phase == self.DONE_PHASE
        c.tgt[md] = S["anchor"][ids[md]]
        c.need_hold[md] = True
        self._goto(c, md & S["lost"][ids], self.FAIL_PHASE)
        mf = c.phase == self.FAIL_PHASE
        c.tgt[mf] = S["anchor"][ids[mf]]


class PlaceIn(_Transport):
    """0 carry above dest, 2 descend until supported, 3 release, 4 move up, DONE hold open."""

    CARD = SkillCard(
        "place_in", "Lower the held object into or onto a container or zone and let go of it.",
        (OBJ, DEST), ("progress",), "holding({obj})", "in({obj},{dest}) & ~holding({obj})", 250)
    AFTER_CARRY = 2

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        o, d, xy, ext = self._carry(c)
        ph = c.phase
        support = np.where(d["hollow"], d["bot"] + 0.012, d["top"])
        z = support + ext + 0.006
        m = ph == 2
        if m.any():
            c.tgt[m] = np.c_[xy[m], z[m]]
            c.gain[m], c.vmax[m], c.grip[m] = 8.0, 0.4, -1.0
            c.contact_ok[m], c.need_hold[m] = True, True
            down = m & ((np.abs(c.ee[:, 2] - z) < 0.004) | (S["zstall"][ids] >= 5))
            self._goto(c, down, 3)
            self._goto(c, m & S["lost"][ids] & (c.phase == 2), self.FAIL_PHASE)
        m = ph == 3
        if m.any():
            c.tgt[m] = S["anchor"][ids[m]]
            c.grip[m] = 1.0
            c.contact_ok[m] = True
            out = m & ((c.w > 0.07) | (c.tp > 15))
            self._clear_held(ids[out])
            self._goto(c, out, 4)
        m = ph == 4
        if m.any():
            z4 = S["anchor"][ids, 2] + 0.06
            c.tgt[m] = np.c_[S["anchor"][ids[m], :2], z4[m]]
            c.grip[m] = 1.0
            self._goto(c, m & (np.abs(c.ee[:, 2] - z4) < 0.01), self.DONE_PHASE)
        for p in (self.DONE_PHASE, self.FAIL_PHASE):
            mm = c.phase == p
            c.tgt[mm] = S["anchor"][ids[mm]]
            c.grip[mm] = 1.0


class StackOn(PlaceIn):
    CARD = SkillCard(
        "stack_on", "Lower the held object onto the top of another object and let go of it (stacking).",
        (OBJ, BASE), ("progress",), "holding({obj}) & present({base})", "on({obj},{base}) & ~holding({obj})", 250)
    DEST_KEY = "base"


class Release(ScriptedSkill):
    CARD = SkillCard(
        "release", "Open the gripper to let go of whatever it holds, then move up slightly.",
        (), ("progress", "recovery"), "holding(any)", "~holding(any) & open_gripper()", 60)

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        c.grip[:] = 1.0
        m = c.phase == 0
        c.tgt[m] = S["anchor"][ids[m]]
        c.contact_ok[m] = True
        self._goto(c, m & ((c.w > 0.072) | (c.tp > 20)), 1)
        m = c.phase == 1
        z = S["anchor"][ids, 2] + 0.04
        c.tgt[m] = np.c_[S["anchor"][ids[m], :2], z[m]]
        self._goto(c, m & (np.abs(c.ee[:, 2] - z) < 0.008), self.DONE_PHASE)
        md = c.phase == self.DONE_PHASE
        c.tgt[md] = S["anchor"][ids[md]]
        S["held"][ids] = -1


class Upright(ScriptedSkill):
    """Pivot re-orientation (approximate in MockSim): 0 approach with the hand's x axis along the
    lying object's axis, 1 descend, 2 close, 3 lift, 4 rotate 90 deg about the finger axis,
    5 lower until supported, 6 release, 7 retry, 8 pull out along the fingers, 9 turn the hand
    back down and rise, DONE hold."""

    CARD = SkillCard(
        "upright", "Stand a tipped-over object back upright: grasp it, rotate it and set it down.",
        (OBJ,), ("recovery",), "present({obj}) & tipped({obj}) & ~holding(any)",
        "upright({obj}) & ~holding({obj})", 450)
    PHASE_BUDGET = 120
    ROT_CLEAR = 0.06  # extra lift before the 90 deg turn (Isaac: turning 4 cm above the counter hit it)
    ROT_FRAC = 0.2  # fraction of the turn error closed per step
    # IsaacSim trace 2026-11-28 (128 envs, noisy, scripts/skillfix/trace_upright.py): 30/118 turns timed out
    # and 13 dropped the mug mid-turn; the timeout path (phase 7) opened the hand 10 cm up and the mug fell
    # and rolled (mean 24 cm drift, 10% off the counter). 19 of the 30 had stopped 2-8 deg short of the
    # 2.3 deg test with the mug already upright; the rest stalled near 35 deg (wrist limit).
    ROT_BUDGET = 160  # steps for the turn before giving up this attempt (slower turn below)
    ROT_VMAX = 0.5  # cap on the turn rate (x ROT_STEP rad per step): 1.25 rad/s instead of 2.5
    ROT_TOL = 0.04  # turn converged (rad) ...
    ROT_TOL_LATE = 0.12  # ... or, after ROT_LATE steps, the hand axis within this of horizontal (|z . world z|):
    # the stalled turns had the mug upright but kept a few degrees of twist about the other axes
    ROT_LATE = 40
    YAW_BUDGET = 90  # steps in the approach before trying the other grasp yaw
    SET_DOWN_EXTRA = 0.02  # m: phase 5 aims this far below the estimated support and stops on contact

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        o = c.obj("obj")
        R = quat_to_mat(o["q"])
        u = R[:, :, 2].copy()  # body z (world)
        u[:, 2] = 0.0
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        # grasp yaw (period pi). Odd retries take the other one (hand rolled 180 deg about the
        # approach axis): on IsaacSim the 90 deg turn sometimes cannot converge for one of the two
        # (wrist at its joint limit), so the retry would fail the same way. S.fval = start yaw.
        first = S["t"][ids] == 0
        S["fval"][ids[first]] = ee_yaw(c.eq[first])
        # S.aux = extra yaw flips: phase 0 flips the yaw again when the hand cannot reach it (IsaacSim trace:
        # 25/51 noisy timeouts sat above the mug in phase 0 after a retry, wrist at its limit for the +pi yaw)
        ref = S["fval"][ids] + np.pi * ((S["retries"][ids] + S["aux"][ids]) % 2)
        yaw = nearest_sym_yaw(np.arctan2(u[:, 1], u[:, 0]), ref, np.pi)
        hover = o["top"] + 0.06
        gz = np.maximum(o["p"][:, 2], c.tz + 0.012)
        dxy = np.linalg.norm(o["p"][:, :2] - c.ee[:, :2], axis=1)
        ph = c.phase
        m = ph == 0
        if m.any():
            self._hover_then(c, m, o["p"][:, :2], hover, 1, yaw=yaw, need_open=True, low_z=o["top"] + 0.03)
            flip = m & (c.phase == 0) & (c.tp > self.YAW_BUDGET)
            if flip.any():
                S["aux"][ids[flip]] += 1
                self._goto(c, flip, 0)
        m = ph == 1
        if m.any():
            c.tgt[m] = np.c_[o["p"][m, :2], gz[m]]
            c.gain[m], c.vmax[m] = 10.0, 0.6
            c.q_des[m] = down_quat(yaw[m])
            c.grip[m] = 1.0
            c.contact_ok[m] = True
            self._goto(c, m & (dxy > 0.025), 0)
            self._goto(c, m & (S["zstall"][ids] >= 6) & (c.ee[:, 2] > gz + 0.01) & (c.phase == 1), 7)
            self._goto(c, m & (np.abs(c.ee[:, 2] - gz) < 0.005) & (c.phase == 1), 2)
        m = ph == 2
        if m.any():
            c.tgt[m] = S["anchor"][ids[m]]
            c.grip[m] = -1.0
            c.contact_ok[m] = True
            settled = (c.tp >= 4) & ((np.abs(c.w - S["prev_w"][ids]) < 2e-4) | (c.w < CLOSED_W))
            ok = m & settled & (c.w > CLOSED_W + 0.001)
            if ok.any():
                self._set_held(ids[ok], o["j"][ok], c.ee[ok], c.eq[ok])
                S["vec"][ids[ok]] = R[ok, :, 2]  # body axis at grasp
                S["paux"][ids[ok]], S["qaux"][ids[ok]] = c.ee[ok], c.eq[ok]  # grasp pose (undo target)
                S["lost"][ids[ok]] = False
            self._goto(c, ok, 3)
            self._goto(c, m & settled & ~ok, 7)
        m = ph == 3
        if m.any():
            z = c.tz + 0.5 * o["size"][:, 2] + 0.04 + self.ROT_CLEAR
            c.tgt[m] = np.c_[S["anchor"][ids[m], :2], z[m]]
            c.gain[m], c.vmax[m], c.grip[m] = 8.0, 0.5, -1.0
            c.need_hold[m] = True
            self._goto(c, m & (np.abs(c.ee[:, 2] - z) < 0.01), 4)
        # dropped while lifting / turning / lowering (measured on IsaacSim: the turn can shake the
        # object loose; without this the phase machine hung in phase 4/5 with closed empty fingers)
        lost = (((ph >= 3) & (ph <= 5)) | (ph == 10) | (ph == 11)) & S["lost"][ids]
        self._goto(c, lost, 7)
        ph = np.where(lost, 7, ph)
        m = ph == 4
        if m.any():
            e = ids[m]
            v = S["vec"][e].copy()
            v[:, 2] = 0.0
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
            k = np.cross(v, [0.0, 0.0, 1.0])
            qd = quat_normalize(quat_mul(quat_from_axis_angle(k, np.full(len(e), np.pi / 2)), S["qanchor"][e]))
            c.q_des[m] = qd
            c.tgt[m] = S["anchor"][e]
            c.grip[m] = -1.0
            c.rot_frac[m] = self.ROT_FRAC
            c.rot_vmax[m] = self.ROT_VMAX
            c.need_hold[m] = True
            err = np.linalg.norm(quat_to_rotvec(quat_mul(qd, quat_conj(c.eq[m]))), axis=1)
            done = np.zeros(c.n, bool)
            level = np.abs(quat_to_mat(c.eq[m])[:, 2, 2]) < self.ROT_TOL_LATE  # hand axis ~horizontal
            done[np.nonzero(m)[0]] = (err < self.ROT_TOL) | (level & (c.tp[m] > self.ROT_LATE))
            # the turn does not converge (arm at a joint limit / in contact): turn back, set the object down
            # where it was grasped (10, 11), then release and retry with the other grasp yaw (7)
            self._goto(c, m & ~done & (c.tp > self.ROT_BUDGET), 10)
            S["vec"][ids[done]] = 0.0
            if done.any():  # remember the target orientation for the following phases
                S["qanchor"][ids[done]] = qd[done[m]]
            qa = S["qanchor"][ids[done]].copy()
            self._goto(c, done, 5)
            S["qanchor"][ids[done]] = qa
        m = ph == 5
        if m.any():
            # aim below the estimated support and stop on contact: the held object's bottom is predicted from a
            # noisy grasp offset, and stopping on that estimate released it in the air (IsaacSim, noisy: 16/51
            # timeouts ended with the mug tipped after phases 6-9)
            z = c.ee[:, 2] - (o["bot"] - c.tz) - self.SET_DOWN_EXTRA
            c.tgt[m] = np.c_[S["anchor"][ids[m], :2], z[m]]
            c.q_des[m] = S["qanchor"][ids[m]]
            c.gain[m], c.vmax[m], c.grip[m] = 8.0, 0.3, -1.0
            c.contact_ok[m], c.need_hold[m] = True, True
            # progress-based support detection (S.vec[0] = lowest z, [1] = steps since 2 mm progress):
            # when the object touches down before its estimated bottom does, the P action decays below
            # the zstall threshold and the phase hung (measured on IsaacSim)
            e = ids[m]
            new = c.tp[m] == 0
            S["vec"][e, 0] = np.where(new, c.ee[m, 2], S["vec"][e, 0])
            better = c.ee[m, 2] < S["vec"][e, 0] - 0.002
            S["vec"][e, 0] = np.where(better, c.ee[m, 2], S["vec"][e, 0])
            S["vec"][e, 1] = np.where(new | better, 0.0, S["vec"][e, 1] + 1.0)
            flat = np.zeros(c.n, bool)
            flat[m] = S["vec"][e, 1] >= 10
            down = m & ((o["bot"] < c.tz - self.SET_DOWN_EXTRA + 0.004) | (S["zstall"][ids] >= 5) | flat)
            qa = S["qanchor"][ids[down]].copy()
            self._goto(c, down, 6)
            S["qanchor"][ids[down]] = qa
        m = ph == 6
        if m.any():
            c.tgt[m] = S["anchor"][ids[m]]
            c.q_des[m] = S["qanchor"][ids[m]]
            c.grip[m] = 1.0
            c.contact_ok[m] = True
            out = m & ((c.w > OPEN_W) | (c.tp > 15))
            self._clear_held(ids[out])
            qa = S["qanchor"][ids[out]].copy()
            self._goto(c, out, 8)
            S["qanchor"][ids[out]] = qa
        m = ph == 10  # undo the turn in place
        if m.any():
            e = ids[m]
            c.tgt[m] = S["anchor"][e]
            c.q_des[m] = S["qaux"][e]
            c.rot_frac[m], c.rot_vmax[m] = self.ROT_FRAC, self.ROT_VMAX
            c.grip[m] = -1.0
            c.need_hold[m] = True
            e10 = np.zeros(c.n)
            e10[m] = np.linalg.norm(quat_to_rotvec(quat_mul(S["qaux"][e], quat_conj(c.eq[m]))), axis=1)
            self._goto(c, m & ((e10 < 0.1) | (c.tp > 100)), 11)
        m = ph == 11  # lower back to the grasp height before letting go
        if m.any():
            e = ids[m]
            z11 = S["paux"][ids, 2] + 0.005
            c.tgt[m] = np.c_[S["anchor"][e, :2], z11[m]]
            c.q_des[m] = S["qaux"][e]
            c.gain[m], c.vmax[m], c.grip[m] = 8.0, 0.3, -1.0
            c.contact_ok[m], c.need_hold[m] = True, True
            self._goto(c, m & ((np.abs(c.ee[:, 2] - z11) < 0.006) | (S["zstall"][ids] >= 5) | (c.tp > 80)), 7)
        m = ph == 7
        if m.any():
            # opening: forget the held belief, else the estimate follows the hand, ``hover`` rises with it and the
            # retry never starts (IsaacSim trace: 16/52 upright timeouts ended stuck here)
            self._clear_held(ids[m & (S["held"][ids] >= 0)])
            c.tgt[m] = np.c_[c.ee[m, :2], hover[m]]
            c.grip[m] = 1.0
            c.q_des[m] = down_quat(ee_yaw(c.eq[m]))
            up = m & (c.w > OPEN_W) & (c.ee[:, 2] > hover - 0.015)
            if up.any():
                S["retries"][ids[up]] += 1
                gave = up & (S["retries"][ids] > self.cfg.max_retries)
                self._goto(c, gave, self.FAIL_PHASE)
                self._goto(c, up & ~gave, 0)
        m = ph == 8
        if m.any():
            back = -quat_to_mat(S["qanchor"][ids[m]])[:, :, 2]  # minus the finger direction
            back[:, 2] = 0.0
            tgt = S["anchor"][ids[m]] + 0.09 * back / np.maximum(np.linalg.norm(back, axis=1, keepdims=True), 1e-9)
            c.tgt[m] = tgt
            c.q_des[m] = S["qanchor"][ids[m]]
            c.gain[m], c.vmax[m], c.grip[m] = 8.0, 0.25, 1.0
            reached = np.zeros(c.n, bool)
            reached[np.nonzero(m)[0]] = np.linalg.norm(tgt - c.ee[m], axis=1) < 0.008
            self._goto(c, reached | (m & (c.tp > 80)), 9)
        m = ph == 9
        if m.any():
            z = np.maximum(S["anchor"][ids, 2], o["top"] + 0.08)
            c.tgt[m] = np.c_[S["anchor"][ids[m], :2], z[m]]
            yaw9 = ee_yaw(S["qanchor"][ids])
            c.q_des[m] = down_quat(yaw9[m])
            c.grip[m] = 1.0
            err = np.linalg.norm(quat_to_rotvec(quat_mul(down_quat(yaw9), quat_conj(c.eq))), axis=1)
            self._goto(c, m & (err < 0.06) & (np.abs(c.ee[:, 2] - z) < 0.012), self.DONE_PHASE)
        for p in (self.DONE_PHASE, self.FAIL_PHASE):
            mm = c.phase == p
            c.tgt[mm] = S["anchor"][ids[mm]]
            c.grip[mm] = 1.0


class BackOff(ScriptedSkill):
    CARD = SkillCard(
        "back_off", "Move the gripper up and away from an object to get clear of it.",
        (OBJ,), ("recovery",), "present({obj}) & ~holding({obj})", "~near(ee,{obj},0.12) & ~holding({obj})", 100)

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        o = c.obj("obj")
        m = c.phase == 0
        first = m & (S["aux"][ids] == 0)
        if first.any():
            d = c.ee[first, :2] - o["p"][first, :2]
            n = np.linalg.norm(d, axis=1, keepdims=True)
            d = np.where(n > 0.01, d / np.maximum(n, 1e-9), np.array([-1.0, 0.0]))
            S["vec"][ids[first]] = np.c_[0.12 * d, np.full(len(d), 0.08)]
            S["aux"][ids[first]] = 1
        tgt = S["anchor"][ids] + S["vec"][ids]
        c.tgt[m] = tgt[m]
        c.gain[m], c.vmax[m] = 10.0, 0.8
        held_obj = c.held("obj")
        c.grip[m & held_obj] = 1.0  # let go of it (precondition says it is not held)
        self._goto(c, m & (np.linalg.norm(tgt - c.ee, axis=1) < 0.01), self.DONE_PHASE)
        md = c.phase == self.DONE_PHASE
        c.tgt[md] = S["anchor"][ids[md]]


class PushTo(ScriptedSkill):
    """Axis-aligned L-shaped push with the closed hand: for axis x then y: 0 rise, 1 go behind
    the object, 2 lower, 3 push until the object centre reaches the dest centre; DONE rise + hold."""

    CARD = SkillCard(
        "push_to", "Push an object across the counter into a zone or container footprint with the closed gripper.",
        (OBJ, DEST), ("progress", "recovery"), "present({obj}) & ~holding(any) & ~in({obj},{dest})",
        "in({obj},{dest}) & ~holding(any)", 600)
    TOL = 0.012
    # choose x-then-y or y-then-x by the objects each L-path sweeps through. Off: neutral on IsaacSim
    # (0.59 vs 0.58, n=64, with ALIGN_YAW="along") and on MockSim (n=48).
    LEG_ORDER = False
    ALIGN_YAW = "along"  # hand yaw during the push: "along" | "across" | "off" (see _plan)
    STALL_STEPS = 40  # steps without 4 mm of object progress -> retry with the other leg first (0 = off)

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        o, d = c.obj("obj"), c.obj("dest")
        clear = o["top"] + 0.05
        c.grip[:] = -1.0
        ph = c.phase
        err = d["p"] - o["p"]
        first = (S["t"][ids] == 0) & self.LEG_ORDER
        if first.any():  # leg order: the L-path (x-then-y or y-then-x) that sweeps through fewer objects
            r = np.nonzero(first)[0]
            S["fval"][ids[r]] = self._leg_order(c, o, d, r)
        # aux = bitmask of finished axes (1 = x, 2 = y); fval = current axis (0 = x, 1 = y)
        cur = S["fval"][ids].astype(np.int64)
        for _ in range(2):  # skip axes already within tolerance / finished
            e_cur = np.where(cur == 0, err[:, 0], err[:, 1])
            fin_cur = ((S["aux"][ids] >> cur) & 1).astype(bool) | ((ph == 0) & (np.abs(e_cur) < self.TOL))
            S["aux"][ids] |= np.where(fin_cur, 1 << cur, 0)
            cur = np.where(fin_cur & (S["aux"][ids] < 3), 1 - cur, cur)
        S["fval"][ids] = cur
        ax = np.where(S["aux"][ids] >= 3, 2, cur)
        skip = np.zeros(c.n, bool)
        e_ax = np.where(ax == 0, err[:, 0], np.where(ax == 1, err[:, 1], 0.0))
        s = np.where(e_ax >= 0, 1.0, -1.0)
        h_ax = np.where(ax == 0, o["h"][:, 0], o["h"][:, 1])
        unit = np.zeros((c.n, 2))
        unit[ax == 0, 0] = 1.0
        unit[ax == 1, 1] = 1.0
        other = 1.0 - unit
        pre = o["p"][:, :2] - (s * (h_ax + EE_RADIUS + 0.03))[:, None] * unit
        lo, hi = np.array(self.scene.workspace_lo[:2]), np.array(self.scene.workspace_hi[:2])
        pre = np.clip(pre, lo + 0.002, hi - 0.002)  # objects near the workspace edge: smaller gap
        m = ph == 0
        if m.any():
            c.tgt[m] = np.c_[c.ee[m, :2], np.maximum(clear[m], c.ee[m, 2])]
            # re-verify finished legs: the object can slide sideways during the other leg (measured on
            # IsaacSim: "both legs done" while 16 cm off the zone, ending in DONE outside the dest)
            off_ax = np.abs(err[:, :2]) > 2 * self.TOL
            redo = m & (S["aux"][ids] >= 3) & off_ax.any(1)
            if redo.any():
                er = ids[redo]
                S["aux"][er] = np.where(off_ax[redo, 0], 0, 1) | np.where(off_ax[redo, 1], 0, 2)
                S["fval"][er] = np.where(off_ax[redo, 0], 0.0, 1.0)
                S["retries"][er] += 1
            fin = m & (S["aux"][ids] >= 3)
            self._goto(c, fin, self.DONE_PHASE)
            self._goto(c, m & ~fin & ~skip & (c.ee[:, 2] > clear - 0.012), 1)
        # hand yaw during the push (measured on IsaacSim: with the hand housing across the push it
        # sweeps a ~20 cm swath at 6-10 cm height and x-legs stalled against the bin wall)
        # "across": hand y (finger pair, and the ~20 cm wide hand housing) across the push direction;
        # "along": hand y along the push (narrow 6 cm housing footprint sideways, one finger's 2 cm pad
        # pushes); "off": keep the current yaw. down_quat(0) has the hand y axis along world y.
        al = self.ALIGN_YAW
        yaw_p = nearest_sym_yaw(np.where((ax == 1) == (al == "across"), np.pi / 2, 0.0), ee_yaw(c.eq), np.pi)
        yaw_ok = (np.abs(wrap(yaw_p - ee_yaw(c.eq))) < 0.1) | (al == "off")
        mm = (ph >= 1) & (ph <= 3) & (al != "off")
        c.q_des[mm] = down_quat(yaw_p[mm])
        m = ph == 1
        if m.any():
            c.tgt[m] = np.c_[pre[m], clear[m]]
            c.gain[m], c.vmax[m] = 10.0, 0.8
            self._goto(c, m & yaw_ok & ((np.linalg.norm(pre - c.ee[:, :2], axis=1) < 0.006) | (S["stall"][ids] >= 8)), 2)
        m = ph == 2
        if m.any():
            pz = np.maximum(o["bot"] + 0.012, c.tz + 0.008)
            c.tgt[m] = np.c_[pre[m], pz[m]]
            c.contact_ok[m] = True
            self._goto(c, m & (np.abs(c.ee[:, 2] - pz) < 0.005), 3)
            blocked = m & (S["zstall"][ids] >= 6) & (c.phase == 2)  # landed on something: other axis first
            if blocked.any():
                S["retries"][ids[blocked]] += 1
                S["fval"][ids[blocked]] = 1.0 - S["fval"][ids[blocked]]
            self._goto(c, blocked, 0)
        m = ph == 3
        if m.any():
            goal_ee = d["p"][:, :2] - (s * (h_ax + EE_RADIUS))[:, None] * unit
            tgt_xy = goal_ee * unit + o["p"][:, :2] * other  # stay centred on the object laterally
            pz = np.maximum(o["bot"] + 0.012, c.tz + 0.008)
            c.tgt[m] = np.c_[tgt_xy[m], pz[m]]
            c.gain[m], c.vmax[m] = 10.0, 0.5
            c.contact_ok[m] = True
            along = np.einsum("bi,bi->b", goal_ee - c.ee[:, :2], unit) * s
            lat = np.abs(np.einsum("bi,bi->b", o["p"][:, :2] - c.ee[:, :2], other))
            lost_contact = m & (lat > np.where(ax == 0, o["h"][:, 1], o["h"][:, 0]) + 0.01)
            if lost_contact.any():
                S["retries"][ids[lost_contact]] += 1
            reached = m & ((along < 0.004) | (np.abs(e_ax) < 0.004))
            if reached.any():
                S["aux"][ids[reached]] |= (1 << ax[reached])
            # progress stall (object blocked, e.g. against a bin wall or another object): measured on
            # IsaacSim, the hand otherwise pushes into the obstacle until the 600-step budget runs out.
            # Retry with the other leg first. S.vec[0] = best object coordinate along the push, [1] = steps
            # since 4 mm of progress.
            e = ids[m]
            prog = np.einsum("bi,bi->b", o["p"][m, :2], unit[m]) * s[m]
            new = c.tp[m] == 0
            S["vec"][e, 0] = np.where(new, prog, S["vec"][e, 0])
            better = prog > S["vec"][e, 0] + 0.004
            S["vec"][e, 0] = np.where(better, prog, S["vec"][e, 0])
            S["vec"][e, 1] = np.where(new | better, 0.0, S["vec"][e, 1] + 1.0)
            stuck = np.zeros(c.n, bool)
            stuck[m] = S["vec"][e, 1] > self.STALL_STEPS
            stuck &= ~reached & (self.STALL_STEPS > 0)
            if stuck.any():
                es = ids[stuck]
                S["retries"][es] += 1
                other = 1 - ax[stuck].clip(0, 1)
                S["aux"][es] &= ~(1 << other)
                S["fval"][es] = other
            self._goto(c, reached | lost_contact | stuck | (m & (c.tp > 250)), 0)
        gave = (S["retries"][ids] > self.cfg.max_retries) & (c.phase != self.FAIL_PHASE)
        self._goto(c, gave, self.FAIL_PHASE)
        for p in (self.DONE_PHASE, self.FAIL_PHASE):
            mm = c.phase == p
            c.tgt[mm] = S["anchor"][ids[mm]]


    def _leg_order(self, c: Ctx, o: dict, d: dict, r: np.ndarray) -> np.ndarray:
        """(len(r),) first axis (0 = x, 1 = y) of the L-shaped push whose swept footprint (object + the
        hand behind it) overlaps fewer other objects (taller than 6 mm); ties -> x first."""
        S, sc = self.S, self.scene
        e = c.ids[r]
        P, Q = S["est_p"][e], S["est_q"][e]  # (n, M, 3/4)
        H = aabb_half(self.size[None].repeat(len(r), 0), Q)
        jo, jd = o["j"][r], d["j"][r]
        p0, p1 = o["p"][r, :2], d["p"][r, :2]
        ho = o["h"][r, :2] + EE_RADIUS + 0.01
        cost = np.zeros((len(r), 2))
        for first in (0, 1):
            corner = p0.copy()
            corner[:, first] = p1[:, first]
            # behind-the-object hand positions extend the first leg's start, the corner the second's
            for a0, a1 in ((p0, corner), (corner, p1)):
                lo = np.minimum(a0, a1) - ho
                hi = np.maximum(a0, a1) + ho
                for j, ob in enumerate(sc.objects):
                    if ob.size[2] < 0.006:
                        continue
                    pj, hj = P[:, j, :2], H[:, j, :2]
                    present = P[:, j, 2] > sc.table_z - 0.2
                    hit = (pj + hj > lo).all(1) & (pj - hj < hi).all(1) & present & (jo != j) & (jd != j)
                    cost[:, first] += hit
        return np.where(cost[:, 1] < cost[:, 0], 1.0, 0.0)


class RetreatAndHold(ScriptedSkill):
    CARD = SkillCard(
        "retreat_and_hold", "Lift the gripper clear of everything and hold still until a new plan arrives.",
        (), ("recovery",), "true", "lifted(ee,0.18)", 120)

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        a = S["anchor"][ids]
        hi = self.scene.workspace_hi[2] - 0.01
        z = np.minimum(np.maximum(a[:, 2], c.tz + self.cfg.clear_z + 0.02), hi)
        # gripper: close firmly if an object is in the hand (a bare "keep width" target gives no
        # squeeze force on a real gripper), otherwise open. Decided once, at the first step.
        und = S["fval"][ids] == 0.0
        if und.any():
            r = np.nonzero(und)[0]
            S["fval"][ids[r]] = np.where(self._in_hand(ids[r], c.ee[r], c.w[r]), -1.0, 1.0)
        g = S["fval"][ids]
        m = c.phase == 0
        c.tgt[m] = np.c_[a[m, :2], z[m]]
        c.gain[m], c.vmax[m], c.grip[m] = 10.0, 0.7, g[m]
        self._goto(c, m & (np.abs(c.ee[:, 2] - z) < 0.01), self.DONE_PHASE)
        md = c.phase == self.DONE_PHASE
        c.tgt[md] = S["anchor"][ids[md]]
        c.grip[md] = g[md]


class EscalateReplan(ScriptedSkill):
    """No-op: hold still for one Arbiter tick while the planner is asked for a new plan."""

    CARD = SkillCard(
        "escalate_replan", "Stop and ask the planner for a new plan; use when no offered option fits the situation.",
        (), ("escalate",), "true", "true", ARBITER_EVERY)

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        c.tgt[:] = S["anchor"][ids]
        c.q_des[:] = S["qanchor"][ids]
        self._goto(c, c.phase == 0, self.DONE_PHASE)


SCRIPTED_SKILLS: dict[str, type[ScriptedSkill]] = {
    cls.CARD.name: cls for cls in (ReachAbove, Grasp, Lift, CarryAbove, PlaceIn, StackOn, Release, Regrasp,
                                   Upright, BackOff, PushTo, RetreatAndHold, EscalateReplan)
}
