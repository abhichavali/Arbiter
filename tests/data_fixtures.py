"""Small scripted (privileged) test skills + library for tests/test_data_*.py.

They follow the ``Skill`` protocol only (the real library lives in cove/skills/),
built on the same raw-action control law as the helpers in tests/test_envs_mock.py.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from cove.core.types import ACTION_DIM, SAFE_SKILL, ParamSpec, SceneInfo, SimState, SkillCard
from cove.skills.library import SkillLibrary

OBJ = ParamSpec("obj", "object", "object to act on")
DEST = ParamSpec("dest", "object", "container or destination")
CARRY_DZ = 0.28  # carry height above the counter


def _goto(pos: np.ndarray, target: np.ndarray, gain: float = 12.0) -> np.ndarray:
    return np.clip(gain * (np.asarray(target) - pos), -1.0, 1.0)


def _hold_grip(width: float) -> float:
    return float(np.clip(width / 0.04 - 1.0, -1.0, 1.0))


class _Scripted:
    privileged = True

    def __init__(self, card: SkillCard):
        self.card = card
        self._m: dict[int, dict[str, Any]] = {}
        self.scene: SceneInfo | None = None

    def begin(self, env_ids: Sequence[int], params: Sequence[dict[str, Any]], scene: SceneInfo) -> None:
        self.scene = scene
        for e, p in zip(env_ids, params):
            self._m[int(e)] = {"p": dict(p), "phase": 0, "t": 0, "start": None}

    def act(self, env_ids: Sequence[int], obs: SimState) -> np.ndarray:
        out = np.zeros((len(env_ids), ACTION_DIM))
        for k, e in enumerate(env_ids):
            m = self._m[int(e)]
            out[k] = self._act1(m, obs, k)
            m["t"] += 1
        return out

    def competence(self, env_ids: Sequence[int], obs: SimState) -> np.ndarray:
        return np.ones(len(env_ids))

    # helpers
    def _obj(self, obs: SimState, k: int, name: str) -> np.ndarray:
        return obs.obj_pos[k, self.scene.index(name)]

    def _half_h(self, name: str) -> float:
        return 0.5 * self.scene.objects[self.scene.index(name)].size[2]

    def _act1(self, m: dict, obs: SimState, k: int) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class ReachAbove(_Scripted):
    def _act1(self, m, obs, k):
        a = np.zeros(ACTION_DIM)
        a[:3] = _goto(obs.ee_pos[k], self._obj(obs, k, m["p"]["obj"]) + [0, 0, 0.12])
        a[6] = 1.0
        return a


class Grasp(_Scripted):
    """Descend from where the hand is and close. Aligns xy only when already roughly above."""

    def _act1(self, m, obs, k):
        a = np.zeros(ACTION_DIM)
        ee, p = obs.ee_pos[k], self._obj(obs, k, m["p"]["obj"])
        if m["start"] is None:
            m["start"] = ee.copy()
        xy = p[:2] if np.linalg.norm(p[:2] - m["start"][:2]) < 0.04 else m["start"][:2]
        tgt = np.r_[xy, p[2]]
        if m["phase"] == 0:
            a[:3], a[6] = _goto(ee, tgt), 1.0
            if np.linalg.norm(tgt - ee) < 0.005 or m["t"] > 60:
                m["phase"] = 1
        else:
            a[6] = -1.0
        return a


class Regrasp(_Scripted):
    """Recovery: go above the object, descend and close (reach + grasp in one chunk)."""

    def _act1(self, m, obs, k):
        a = np.zeros(ACTION_DIM)
        ee, p = obs.ee_pos[k], self._obj(obs, k, m["p"]["obj"])
        if m["phase"] == 0:
            tgt = p + [0, 0, 0.10]
            a[:3], a[6] = _goto(ee, tgt), 1.0
            if np.linalg.norm(tgt - ee) < 0.006:
                m["phase"] = 1
        elif m["phase"] == 1:
            a[:3], a[6] = _goto(ee, p), 1.0
            if np.linalg.norm(p - ee) < 0.005:
                m["phase"] = 2
        else:
            a[6] = -1.0
        return a


class PlaceIn(_Scripted):
    def _act1(self, m, obs, k):
        a = np.zeros(ACTION_DIM)
        ee = obs.ee_pos[k]
        obj, dest = m["p"]["obj"], m["p"]["dest"]
        d = self._obj(obs, k, dest)
        tz = self.scene.table_z
        carry = tz + CARRY_DZ
        ph = m["phase"]
        if ph == 0:
            tgt = np.r_[ee[:2], carry]
            if abs(ee[2] - carry) < 0.01:
                m["phase"] = 1
        elif ph == 1:
            tgt = np.r_[d[:2], carry]
            if np.linalg.norm(tgt - ee) < 0.006:
                m["phase"] = 2
        elif ph == 2:
            tgt = np.r_[d[:2], d[2] + self._half_h(dest) + self._half_h(obj) + 0.02]
            if np.linalg.norm(tgt - ee) < 0.006:
                m["phase"], m["t_open"] = 3, m["t"]
        else:
            tgt = ee if m["t"] - m["t_open"] < 15 else np.r_[ee[:2], carry]
        a[:3] = _goto(ee, tgt)
        a[6] = 1.0 if ph >= 3 else -1.0
        return a


class RetreatAndHold(_Scripted):
    def _act1(self, m, obs, k):
        a = np.zeros(ACTION_DIM)
        ee = obs.ee_pos[k]
        a[:3] = _goto(ee, np.r_[ee[:2], self.scene.table_z + 0.30])
        a[6] = _hold_grip(float(obs.gripper_width[k]))
        return a


CARDS = {
    "reach_above": SkillCard("reach_above", "Move the open gripper above an object.", (OBJ,), ("progress", "recovery"),
                             "~holding(any)", "above(ee,{obj},0.03) & near(ee,{obj},0.16) & open_gripper()", 100),
    "grasp": SkillCard("grasp", "Grasp an object from directly above it.", (OBJ,), ("progress",),
                       "above(ee,{obj},0.0) & ~holding(any) & open_gripper()", "holding({obj})", 90),
    "place_in": SkillCard("place_in", "Carry the held object to a container and release it there.", (OBJ, DEST),
                          ("progress",), "holding({obj})", "in({obj},{dest}) & ~holding(any)", 220),
    "regrasp": SkillCard("regrasp", "Re-acquire an object that was dropped or knocked: approach it and grasp.", (OBJ,),
                         ("recovery",), "~holding(any)", "holding({obj})", 160),
    SAFE_SKILL: SkillCard(SAFE_SKILL, "Lift the gripper clear of everything and hold still.", (), ("recovery",),
                          "true", "true", 30),
}
CLASSES = {"reach_above": ReachAbove, "grasp": Grasp, "place_in": PlaceIn, "regrasp": Regrasp,
           SAFE_SKILL: RetreatAndHold}

# An extra skill admitted in the relabel test.
HOVER_CARD = SkillCard("hover", "Hover high above an object with the gripper open.", (OBJ,), ("recovery",),
                       "~holding(any)", "above(ee,{obj},0.03) & near(ee,{obj},0.2)", 100)


def admit(lib: SkillLibrary, card: SkillCard, cls: type) -> None:
    lib.admit(card, lambda c=card, k=cls: k(c))


def make_library(privileged: bool = True, names: Sequence[str] | None = None) -> SkillLibrary:
    lib = SkillLibrary()
    for n in names or CARDS:
        admit(lib, CARDS[n], CLASSES[n])
    return lib


def admit_hover(lib: SkillLibrary) -> None:
    admit(lib, HOVER_CARD, ReachAbove)


# Plans for the test task (skill names above); mirrors configs/data.yaml.
PLANS = {
    "put_mug_in_bin": {
        "steps": [["reach_above", {"obj": "mug_0"}], ["grasp", {"obj": "mug_0"}],
                  ["place_in", {"obj": "mug_0", "dest": "bin_0"}]],
        "recovery": [["regrasp", {"obj": "mug_0"}], [SAFE_SKILL, {}]],
    },
}


# ------------------------------------------------------------------ dataset helpers
def small_cfg(**branch_kw):
    """Tiny DataConfig for MockSim tests (test skills + plan above)."""
    import dataclasses

    from cove.data.config import BranchConfig, CollectConfig, DataConfig, LabelConfig, plans_from_dict

    col = CollectConfig(tasks=["put_mug_in_bin"], num_envs=4, episodes={"train": 2, "val": 1, "test": 1},
                        heldout_layout_episodes=1, render_hw=(32, 48), n_frames=2, record_every_ticks=6,
                        max_episode_steps=420, disturb_prob=0.5)
    br = dataclasses.replace(BranchConfig(rollouts=2, follow_up_horizon=80, pool_objects="task",
                                          pool_distractors=0), **branch_kw)
    return DataConfig(collect=col, branch=br, label=LabelConfig(examples_per_state=2), plans=plans_from_dict(PLANS))


def hand_state(sim, root, sid: str, task: str = "put_mug_in_bin", stage: int = 0, current=None,
               disturbance=None, split: str = "train"):
    """Store the current state of env 0 as a decision state (frames = one render, padded)."""
    from cove.data.collect import write_state
    from cove.envs.scenes import get_scene

    t = get_scene("counter").task(task)
    fr = sim.render([0])
    return write_state(root, sim, 0, sid.split("_")[0], int(sim.state().step[0]), t.goal, t.subgoals[stage].text,
                       [fr], 2, task, t.subgoals[stage].checkpoint, current=current,
                       source="disturbed" if disturbance else "scripted", disturbance=disturbance, split=split,
                       state_id=sid, extra={"stage": stage})
