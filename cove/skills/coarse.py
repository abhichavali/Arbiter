"""Coarse-level skills: task-level composites (3-6 s and longer), monolithic by design.

A ``Composite`` sequences mid-level scripted controllers internally (no intermediate option is
exposed to the planner/Arbiter). Any internal stage that fails or overruns its own budget fails
the whole chunk (all-or-nothing recovery: the remedy is to re-run a coarse skill, e.g.
``re_pick`` or the same ``pick_and_place`` again). Stages flagged ``skip_if_held`` are skipped
when the object is already in the hand at the start, so ``pick_and_place`` resumes from a held
object instead of re-picking it.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from cove.core.geometry import aabb_half
from cove.core.types import ACTION_DIM, NoisyState, SceneInfo, SimState, SkillCard
from cove.envs.scenes import get_scene
from cove.skills.scripted import (BASE, DEST, OBJ, SCRIPTED_SKILLS, ScriptedConfig, ScriptedSkill, grip_keep,
                                  select_obs)

Stage = tuple[str, dict[str, Any], bool]  # (mid skill, param map, skip_if_held)


class Composite(ScriptedSkill):
    STAGES: list[Stage] = []

    def __init__(self, privileged: bool = True, card: SkillCard | None = None, cfg: ScriptedConfig | None = None):
        super().__init__(privileged, card, cfg)
        names = {s for s, _, _ in self._all_stages()}
        self.subs: dict[str, ScriptedSkill] = {n: SCRIPTED_SKILLS[n](privileged=privileged, cfg=cfg) for n in names}
        self.raw: dict[int, dict[str, Any]] = {}

    def _all_stages(self) -> list[Stage]:
        return list(self.STAGES)

    def stages(self, e: int) -> list[Stage]:
        return self.STAGES

    def begin(self, env_ids: Sequence[int], params: Sequence[dict[str, Any]], scene: SceneInfo) -> None:
        super().begin(env_ids, params, scene)
        plist = [params] * len(list(env_ids)) if isinstance(params, dict) else list(params)
        for e, p in zip(env_ids, plist):
            self.raw[int(e)] = dict(p)
        ids = np.asarray(list(env_ids), np.int64)
        self.S["aux"][ids] = 0  # stage index
        self.S["fval"][ids] = 0.0  # stage started?

    def _sub_params(self, e: int, pmap: dict[str, Any]) -> dict[str, Any]:
        raw = self.raw[e]
        return {k: (raw[v] if isinstance(v, str) and v in raw else v) for k, v in pmap.items()}

    def _obj_in_hand(self, e: int, ee: np.ndarray, w: float) -> bool:
        if "obj" not in self.raw[e]:
            return False
        j = self.scene.index(self.raw[e]["obj"])
        return bool(self._held_index(np.array([e]), ee[None], np.array([w]))[0] == j)

    def _next_target(self, e: int, ee: np.ndarray, w: float) -> bool:
        """Dynamic composites (clear_to): choose the next object; False => nothing left."""
        return True

    def act(self, env_ids: Sequence[int], obs: NoisyState | SimState) -> np.ndarray:
        ids = np.asarray(list(env_ids), np.int64)
        S = self.S
        self._update_estimates(ids, obs)
        fresh = S["fresh"][ids]
        if fresh.any():
            f = ids[fresh]
            S["anchor"][f], S["qanchor"][f] = obs.ee_pos[fresh], obs.ee_quat[fresh]
            S["gkeep"][f] = grip_keep(obs.gripper_width[fresh])
            S["fresh"][f] = False
        a = np.zeros((len(ids), ACTION_DIM))
        a[:, 6] = grip_keep(obs.gripper_width)
        comp = np.ones(len(ids))
        groups: dict[tuple[str, int], list[int]] = {}
        for r, e in enumerate(ids):
            e = int(e)
            if S["phase"][e] in (self.DONE_PHASE, self.FAIL_PHASE):
                continue
            if S["fval"][e] == 0.0:  # start the next stage (skipping what is already done)
                st = self.stages(e)
                k = int(S["aux"][e])
                while k < len(st) and st[k][2] and self._obj_in_hand(e, obs.ee_pos[r], obs.gripper_width[r]):
                    k += 1
                if k >= len(st):
                    if self._next_target(e, obs.ee_pos[r], obs.gripper_width[r]):
                        k = 0
                        st = self.stages(e)
                    else:
                        S["phase"][e] = self.DONE_PHASE
                        S["anchor"][e] = obs.ee_pos[r]
                        continue
                S["aux"][e] = k
                name, pmap, _ = st[k]
                self.subs[name].begin([e], [self._sub_params(e, pmap)], self.scene)
                S["fval"][e] = 1.0
                S["tp"][e] = 0
            name = self.stages(e)[int(S["aux"][e])][0]
            groups.setdefault((name, 0), []).append(r)
        for (name, _), rows in groups.items():
            rows = np.asarray(rows)
            sub = self.subs[name]
            e_ids = ids[rows]
            o = select_obs(obs, rows)
            a[rows] = sub.act(list(e_ids), o)
            comp[rows] = sub.competence(list(e_ids), o)
            fin, fail = sub.finished(list(e_ids)), sub.failed(list(e_ids))
            over = S["tp"][e_ids] + 1 >= sub.card.max_steps
            for e, fi, fa, ov in zip(e_ids, fin, fail, over):
                if fa or (ov and not fi):
                    S["phase"][e] = self.FAIL_PHASE
                    S["anchor"][e] = obs.ee_pos[np.nonzero(ids == e)[0][0]]
                elif fi:
                    S["aux"][e] += 1
                    S["fval"][e] = 0.0
        hold = np.isin(S["phase"][ids], (self.DONE_PHASE, self.FAIL_PHASE))
        if hold.any():
            r = np.nonzero(hold)[0]
            a[r, :3] = np.clip(12.0 * (S["anchor"][ids[r]] - obs.ee_pos[r]), -1, 1)
        comp = np.where(S["phase"][ids] == self.FAIL_PHASE, 0.0, comp)
        S["comp"][ids] = comp
        S["t"][ids] += 1
        S["tp"][ids] += 1
        return np.clip(a, -1.0, 1.0)


_PICK: list[Stage] = [("reach_above", {"obj": "obj", "height": 0.08}, True), ("grasp", {"obj": "obj"}, True),
                      ("lift", {"obj": "obj", "height": 0.15}, False)]


class Pick(Composite):
    CARD = SkillCard("pick", "Pick an object up: approach it, grasp it and lift it clear of the counter.",
                     (OBJ,), ("progress",), "present({obj}) & ~holding(any)", "holding({obj}) & lifted({obj},0.08)", 450)
    STAGES = _PICK


class PickAndPlace(Composite):
    CARD = SkillCard("pick_and_place", "Pick an object up (unless already held), carry it to a container or zone "
                     "and set it down inside.", (OBJ, DEST), ("progress",), "present({obj}) & ~in({obj},{dest})",
                     "in({obj},{dest}) & ~holding({obj})", 900)
    STAGES = _PICK + [("carry_above", {"obj": "obj", "dest": "dest"}, False),
                      ("place_in", {"obj": "obj", "dest": "dest"}, False)]


class PickAndStack(Composite):
    CARD = SkillCard("pick_and_stack", "Pick an object up (unless already held) and stack it on top of another object.",
                     (OBJ, BASE), ("progress",), "present({obj}) & present({base}) & ~on({obj},{base})",
                     "on({obj},{base}) & ~holding({obj})", 900)
    STAGES = _PICK + [("stack_on", {"obj": "obj", "base": "base"}, False)]


class RePick(Composite):
    CARD = SkillCard("re_pick", "Start a pick over after a failure: let go, back up, re-approach the object, grasp "
                     "it again and lift it.", (OBJ,), ("recovery",), "present({obj}) & ~holding({obj})",
                     "holding({obj}) & lifted({obj},0.08)", 500)
    STAGES = [("regrasp", {"obj": "obj"}, False), ("lift", {"obj": "obj", "height": 0.15}, False)]


class ClearTo(Composite):
    """Put every movable object of the scene into ``dest``, nearest first (dynamic stages)."""

    CARD = SkillCard("clear_to", "Clear the counter: put every loose object into a container, one after another.",
                     (DEST,), ("progress",), "~holding(any)", "true", 3600)
    STAGES = PickAndPlace.STAGES

    def __init__(self, privileged: bool = True, card: SkillCard | None = None, cfg: ScriptedConfig | None = None):
        super().__init__(privileged, card, cfg)
        self.tries: dict[int, dict[int, int]] = {}

    def begin(self, env_ids, params, scene) -> None:
        super().begin(env_ids, params, scene)
        for e in env_ids:
            self.tries[int(e)] = {}
            self.raw[int(e)].pop("obj", None)
            self.S["aux"][int(e)] = len(self.STAGES)  # forces target selection at the first act

    def _next_target(self, e: int, ee: np.ndarray, w: float) -> bool:
        sc, S = self.scene, self.S
        dj = sc.index(self.raw[e]["dest"])
        P, Q = S["est_p"][e], S["est_q"][e]
        H = aabb_half(self.size, Q)
        best, bd = None, np.inf
        for j, o in enumerate(sc.objects):
            if o.static or not o.graspable or P[j, 2] < sc.table_z - 0.5:
                continue
            inside = (np.abs(P[j, :2] - P[dj, :2]) <= H[dj, :2]).all() and P[j, 2] - H[j, 2] <= P[dj, 2] + H[dj, 2] + 0.01
            if inside or self.tries[e].get(j, 0) >= 2:
                continue
            d = np.linalg.norm(P[j, :2] - ee[:2])
            if d < bd:
                best, bd = j, d
        if best is None:
            return False
        self.tries[e][best] = self.tries[e].get(best, 0) + 1
        self.raw[e]["obj"] = sc.objects[best].name
        return True


def clear_to_card(scene: str = "counter") -> SkillCard:
    """clear_to with a scene-grounded done_when (the DSL has no quantifiers)."""
    from dataclasses import replace
    objs = [o.name for o in get_scene(scene).objects if o.graspable and not o.static]
    done = " & ".join(f"(in({o},{{dest}}) | ~present({o}))" for o in objs) + " & ~holding(any)"
    return replace(ClearTo.CARD, done_when=done)


COARSE_SKILLS: dict[str, type[ScriptedSkill]] = {
    "pick": Pick, "pick_and_place": PickAndPlace, "pick_and_stack": PickAndStack, "re_pick": RePick,
    "clear_to": ClearTo, "upright": SCRIPTED_SKILLS["upright"], "push_to": SCRIPTED_SKILLS["push_to"],
    "retreat_and_hold": SCRIPTED_SKILLS["retreat_and_hold"], "escalate_replan": SCRIPTED_SKILLS["escalate_replan"],
}
