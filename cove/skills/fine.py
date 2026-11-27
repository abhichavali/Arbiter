"""Fine-level skills: many short primitives (~0.1-0.4 s, 1-3 Arbiter ticks) on the same 7-D
action space and controllers as the mid level (cove/skills/scripted.py).

Each chunk does one bounded thing (an xy alignment, a descent segment, a gripper command, a
bounded carry segment, a raw Cartesian/yaw nudge). Preconditions are tight enough that a
greedy "latest applicable plan step" policy sequences them correctly. done_when is as
checkable as the DSL allows; raw nudges have **no** state postcondition expressible in the DSL
(they are relative to the start pose), so their honest done_when is ``false``: they always run
to ``max_steps`` (time-boxed) - that is part of the abstraction-level finding.
"""
from __future__ import annotations

import numpy as np

from cove.core.types import ParamSpec, SkillCard
from cove.core.geometry import aabb_half
from cove.skills.scripted import CLOSED_W, OBJ, OPEN_W, Ctx, ScriptedSkill, down_quat, ee_yaw

DEST = ParamSpec("dest", "object", "container, zone or object to move toward (destination)")
BASE = ParamSpec("base", "object", "object to lower the held object onto")


class _Fine(ScriptedSkill):
    PHASE_BUDGET = 30

    def _keep_grip(self, c: Ctx) -> np.ndarray:
        """Close firmly when something is in the hand, otherwise keep the width."""
        held = self._held_index(c.ids, c.ee, c.w) >= 0
        return np.where(held, -1.0, self.S["gkeep"][c.ids])

    def _hold(self, c: Ctx, phases=(ScriptedSkill.DONE_PHASE, ScriptedSkill.FAIL_PHASE)) -> None:
        for p in phases:
            m = c.phase == p
            c.tgt[m] = self.S["anchor"][c.ids[m]]


class OpenGripper(_Fine):
    CARD = SkillCard("open_gripper", "Open the empty, closed gripper fully.", (), ("recovery",),
                     "~open_gripper() & ~holding(any)", "open_gripper()", 15)

    def _plan(self, c: Ctx) -> None:
        c.tgt[:] = self.S["anchor"][c.ids]
        c.grip[:] = 1.0
        self._goto(c, (c.phase == 0) & (c.w > OPEN_W), self.DONE_PHASE)


class AlignOver(_Fine):
    CARD = SkillCard("align_over", "Move the open gripper horizontally until it is over an object (rising first "
                     "if it is lower than the object's top), turning the fingers to fit it.",
                     (OBJ,), ("progress", "recovery"),
                     "present({obj}) & ~holding(any) & open_gripper() & ~near(ee,{obj},0.08)",
                     "above(ee,{obj},0.01)", 18)

    def _plan(self, c: Ctx) -> None:
        o = c.obj("obj")
        z = np.maximum(c.ee[:, 2], o["top"] + 0.04)
        m = c.phase == 0
        c.tgt[m] = np.c_[o["p"][m, :2], z[m]]
        c.q_des[m] = down_quat(self._grasp_yaw(c, o)[m])
        c.grip[:] = 1.0
        ok = m & (np.linalg.norm(o["p"][:, :2] - c.ee[:, :2], axis=1) < 0.006)
        self._goto(c, ok, self.DONE_PHASE)
        self._hold(c)


class DescendTo(_Fine):
    """Correct xy at the current height, then lower to grasp height. If the hand lands on top of
    the object (stall), rise 2 cm and retry with a lateral offset along the finger axis
    (+1, -1, +2, -2 cm): a small in-chunk search against biased position estimates."""

    CARD = SkillCard("descend_to", "Lower the open gripper around an object to grasp height (correcting xy first).",
                     (OBJ,), ("progress",),
                     "present({obj}) & ~holding(any) & open_gripper() & (above(ee,{obj},0.0) | near(ee,{obj},0.08))",
                     "near(ee,{obj},0.015)", 24)
    SEARCH = np.array([0.0, 0.01, -0.01, 0.02, -0.02])

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        o = c.obj("obj")
        from cove.core.geometry import quat_to_mat
        fy = quat_to_mat(c.eq)[:, :, 1]  # finger closing axis (world)
        off = self.SEARCH[np.minimum(S["retries"][ids], len(self.SEARCH) - 1)][:, None] * fy
        xy = o["p"][:, :2] + off[:, :2]
        gz = np.maximum(o["p"][:, 2], c.tz + 0.012)
        dxy = np.linalg.norm(xy - c.ee[:, :2], axis=1)
        m = c.phase == 0
        low = c.ee[:, 2] < o["top"] + 0.01
        z = np.where(dxy > 0.012, np.where(low, o["top"] + 0.03, c.ee[:, 2]), gz)
        xy_t = np.where(((dxy > 0.012) & low)[:, None], c.ee[:, :2], xy)  # misaligned and low: rise first
        c.tgt[m] = np.c_[xy_t[m], z[m]]
        c.gain[m], c.vmax[m] = 10.0, 0.6
        c.q_des[m] = down_quat(self._grasp_yaw(c, o)[m])
        c.contact_ok[:] = True
        self._goto(c, m & (np.abs(c.ee[:, 2] - gz) < 0.004) & (dxy < 0.008), self.DONE_PHASE)
        blocked = m & (S["zstall"][ids] >= 3) & (c.ee[:, 2] > gz + 0.008) & (c.phase == 0)
        if blocked.any():
            S["retries"][ids[blocked]] += 1
        self._goto(c, blocked, 1)
        m1 = c.phase == 1
        up = S["anchor"][ids, 2] + 0.02
        c.tgt[m1] = np.c_[S["anchor"][ids[m1], :2], up[m1]]
        self._goto(c, m1 & (c.ee[:, 2] > up - 0.004), 0)
        self._hold(c)
        c.grip[:] = 1.0


class CloseGripper(_Fine):
    CARD = SkillCard("close_gripper", "Close the fingers to grip the object that is between them.",
                     (OBJ,), ("progress",), "near(ee,{obj},0.025) & open_gripper()", "holding({obj})", 15)

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        c.tgt[:] = S["anchor"][ids]
        c.grip[:] = -1.0
        c.contact_ok[:] = True
        settled = (c.tp >= 3) & ((np.abs(c.w - S["prev_w"][ids]) < 2e-4) | (c.w < CLOSED_W))
        m = c.phase == 0
        ok = m & settled & (c.w > CLOSED_W + 0.001)
        self._goto(c, ok, self.DONE_PHASE)
        self._goto(c, m & settled & ~ok, self.FAIL_PHASE)
        self._hold(c)


class RaiseTo(_Fine):
    CARD = SkillCard("raise_to", "Move the hand (and what it holds) straight up to a height above the counter.",
                     (ParamSpec("height", "float", "height of the hand above the counter (m)", lo=0.08, hi=0.30),),
                     ("progress",), "holding(any)", "lifted(ee,{height})", 18)

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        z = c.tz + S["p_height"][ids] + 0.025
        m = c.phase == 0
        c.tgt[m] = np.c_[S["anchor"][ids[m], :2], z[m]]
        c.gain[m], c.vmax[m] = 8.0, 0.6
        c.grip[:] = self._keep_grip(c)
        self._goto(c, m & (np.abs(c.ee[:, 2] - z) < 0.006), self.DONE_PHASE)
        self._hold(c)


class MoveToward(_Fine):
    CARD = SkillCard("move_toward", "Carry the held object a short bounded step horizontally toward a destination "
                     "at carrying height.",
                     (DEST, ParamSpec("step", "float", "maximum horizontal distance per chunk (m)", lo=0.04, hi=0.12)),
                     ("progress",), "holding(any) & lifted(ee,0.1)", "above(ee,{dest},0.0)", 18)

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        d = c.obj("dest")
        j = self._held_index(ids, c.ee, c.w)
        ext = np.full(c.n, 0.05)
        has = j >= 0
        if has.any():
            r = np.nonzero(has)[0]
            p, q = S["est_p"][ids[r], j[r]], S["est_q"][ids[r], j[r]]
            ext[r] = np.clip(c.ee[r, 2] - (p[:, 2] - aabb_half(self.size[j[r]], q)[:, 2]), 0.02, 0.1)
        cz = np.maximum(c.ee[:, 2], d["top"] + ext + 0.04)
        a = S["anchor"][ids]
        v = d["p"][:, :2] - a[:, :2]
        dist = np.linalg.norm(v, axis=1, keepdims=True)
        stepv = np.minimum(dist, S["p_step"][ids][:, None]) * v / np.maximum(dist, 1e-9)
        tgt = np.c_[a[:, :2] + stepv, cz]
        m = c.phase == 0
        c.tgt[m] = tgt[m]
        c.gain[m], c.vmax[m] = 10.0, 0.7
        c.grip[:] = -1.0
        self._goto(c, m & (np.linalg.norm(tgt - c.ee, axis=1) < 0.006), self.DONE_PHASE)
        self._hold(c)


class LowerInto(_Fine):
    """Lower the held object until it is supported (target height or stall), keeping hold."""

    CARD = SkillCard("lower_into", "Lower the held object down into or onto a container or zone (without letting go).",
                     (OBJ, DEST), ("progress",), "holding({obj}) & (above(ee,{dest},0.0) | above({obj},{dest},0.0) | in({obj},{dest}))",
                     "on({obj},{dest}) | (in({obj},{dest}) & ~above({obj},{dest},-0.03))", 24)
    KEY = "dest"

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        o, d = c.obj("obj"), c.obj(self.KEY)
        ext = np.clip(c.ee[:, 2] - o["bot"], 0.0, 0.3)
        support = np.where(d["hollow"], d["bot"] + 0.012, d["top"])
        z = support + ext + 0.006
        off = o["p"][:, :2] - c.ee[:, :2]
        xy = d["p"][:, :2] - off
        dxy = np.linalg.norm(xy - c.ee[:, :2], axis=1)
        zt = np.where(dxy > 0.012, c.ee[:, 2], z)
        m = c.phase == 0
        c.tgt[m] = np.c_[xy[m], zt[m]]
        c.gain[m], c.vmax[m] = 8.0, 0.5
        c.grip[:] = -1.0
        c.contact_ok[m], c.need_hold[m] = True, True
        down = m & (dxy < 0.012) & ((np.abs(c.ee[:, 2] - z) < 0.004) | (S["zstall"][ids] >= 4))
        self._goto(c, down, self.DONE_PHASE)
        self._hold(c)


class LowerOnto(LowerInto):
    CARD = SkillCard("lower_onto", "Lower the held object onto the top of another object (without letting go).",
                     (OBJ, BASE), ("progress",), "holding({obj}) & (above(ee,{base},0.0) | above({obj},{base},0.0) | in({obj},{base}))",
                     "on({obj},{base})", 24)
    KEY = "base"


class LetGo(_Fine):
    CARD = SkillCard("let_go", "Open the fingers to let go of the object resting in or on a destination.",
                     (OBJ, DEST), ("progress",), "holding({obj}) & (on({obj},{dest}) | in({obj},{dest}))",
                     "~holding({obj}) & open_gripper()", 15)

    def _plan(self, c: Ctx) -> None:
        c.tgt[:] = self.S["anchor"][c.ids]
        c.grip[:] = 1.0
        c.contact_ok[:] = True
        self._goto(c, (c.phase == 0) & (c.w > OPEN_W), self.DONE_PHASE)


class _Nudge(_Fine):
    """Raw Cartesian nudge along one axis: no DSL postcondition (relative to the start pose)."""

    AXIS = 0

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        sgn = np.where(S["p_dir"][ids] < 0.5, 1.0, -1.0)
        first = S["aux"][ids] == 0
        tgt = S["anchor"][ids].copy()
        tgt[:, self.AXIS] += sgn * S["p_dist"][ids]
        S["vec"][ids[first]] = tgt[first]
        S["aux"][ids[first]] = 1
        c.tgt[:] = S["vec"][ids]
        c.gain[:], c.vmax[:] = 12.0, 0.6
        c.grip[:] = self._keep_grip(c)


def _nudge_card(name: str, axis_text: str, signs: tuple[str, str]) -> SkillCard:
    return SkillCard(name, f"Move the hand a few centimetres {axis_text}, keeping the gripper as it is.",
                     (ParamSpec("dir", "enum", "direction", choices=signs),
                      ParamSpec("dist", "float", "distance (m)", lo=0.01, hi=0.05)),
                     ("progress", "recovery"), "true", "false", 10)


class NudgeX(_Nudge):
    CARD = _nudge_card("nudge_x", "forward or back (x)", ("+x", "-x"))
    AXIS = 0


class NudgeY(_Nudge):
    CARD = _nudge_card("nudge_y", "left or right (y)", ("+y", "-y"))
    AXIS = 1


class NudgeZ(_Nudge):
    CARD = _nudge_card("nudge_z", "up or down (z)", ("+z", "-z"))
    AXIS = 2


class YawNudge(_Fine):
    CARD = SkillCard("yaw_nudge", "Turn the hand about the vertical axis by 15 degrees.",
                     (ParamSpec("dir", "enum", "direction", choices=("ccw", "cw")),),
                     ("progress", "recovery"), "true", "false", 8)

    def _plan(self, c: Ctx) -> None:
        S, ids = self.S, c.ids
        sgn = np.where(S["p_dir"][ids] < 0.5, 1.0, -1.0)
        yaw = ee_yaw(S["qanchor"][ids]) + sgn * np.deg2rad(15)
        c.tgt[:] = S["anchor"][ids]
        c.q_des[:] = down_quat(yaw)
        c.grip[:] = self._keep_grip(c)


FINE_SKILLS: dict[str, type[ScriptedSkill]] = {cls.CARD.name: cls for cls in (
    OpenGripper, AlignOver, DescendTo, CloseGripper, RaiseTo, MoveToward, LowerInto, LowerOnto, LetGo, NudgeX,
    NudgeY, NudgeZ, YawNudge)}
