"""Start-state bank for RL tasks: snapshots that satisfy a skill's precondition, produced by the
scripted (privileged) library from randomized resets, *including* other skills' terminal states,
chunks interrupted at a random step, and states after random disturbances (to shrink the seam gap).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from cove.core.predicates import check_batch, format_template
from cove.core.types import Disturbance, SimBackend, Snapshot
from cove.skills.evaluate import StartCase
from cove.skills.library import SkillLibrary
from cove.skills.runner import idle_actions, run_skill

MUG, B0, B1, BIN, ZONE = "mug_0", "block_0", "block_1", "bin_0", "shelf_zone_0"
_G = lambda o: [("grasp", {"obj": o})]  # noqa: E731
_GL = lambda o: [("grasp", {"obj": o}), ("lift", {"obj": o})]  # noqa: E731

RL_CASES: dict[str, list[StartCase]] = {
    "reach_above": [StartCase("reach_above", {"obj": o, "height": 0.1}) for o in (MUG, B0, B1)]
    + [StartCase("reach_above", {"obj": B1, "height": 0.1}, _G(B0) + [("place_in", {"obj": B0, "dest": BIN})])],
    "grasp": [StartCase("grasp", {"obj": o}) for o in (MUG, B0, B1)]
    + [StartCase("grasp", {"obj": o}, [("reach_above", {"obj": o})]) for o in (MUG, B1)],
    "lift": [StartCase("lift", {"obj": o, "height": 0.15}, _G(o)) for o in (MUG, B0, B1)],
    "carry_above": [StartCase("carry_above", {"obj": o, "dest": d}, _GL(o)) for o, d in ((MUG, BIN), (B0, BIN), (B1, ZONE))],
    "place_in": [StartCase("place_in", {"obj": o, "dest": d}, _GL(o) + [("carry_above", {"obj": o, "dest": d})])
                 for o, d in ((MUG, BIN), (B0, BIN), (B1, ZONE))]
    + [StartCase("place_in", {"obj": MUG, "dest": BIN}, _G(MUG))],
    "stack_on": [StartCase("stack_on", {"obj": B0, "base": B1}, _GL(B0)), StartCase("stack_on", {"obj": B1, "base": B0}, _GL(B1))],
    "release": [StartCase("release", {}, _G(o)) for o in (MUG, B1)],
    "regrasp": [StartCase("regrasp", {"obj": MUG}, _GL(MUG), Disturbance("slip", MUG), settle=30),
                StartCase("regrasp", {"obj": B0}, _G(B0), Disturbance("push", B0), settle=5),
                StartCase("regrasp", {"obj": B1}, _GL(B1), Disturbance("ee_bump", None, 2.0), settle=20)],
    "retreat_and_hold": [StartCase("retreat_and_hold", {}, _G(MUG)), StartCase("retreat_and_hold", {}),
                         StartCase("retreat_and_hold", {}, [("reach_above", {"obj": B1, "height": 0.05})])],
    "back_off": [StartCase("back_off", {"obj": B1}, _G(B1) + [("release", {})])],
    "push_to": [StartCase("push_to", {"obj": B1, "dest": ZONE})],
    "upright": [StartCase("upright", {"obj": MUG}, [], Disturbance("tip", MUG), settle=5)],
}
RANDOM_DISTURBANCES = (Disturbance("push", None, 0.5), Disturbance("ee_bump", None, 1.0),
                       Disturbance("move_target", None, 0.5))


@dataclass
class StartBank:
    """case index -> snapshots; ``cases[i]`` gives the skill + params for case i."""

    cases: list[StartCase]
    snaps: list[list[Snapshot]] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)  # per-case sampling weight (spec init mix); [] = uniform

    def sample(self, rng: np.random.Generator, case_ids: np.ndarray) -> list[Snapshot]:
        return [self.snaps[c][rng.integers(len(self.snaps[c]))] for c in case_ids]

    def nonempty(self) -> np.ndarray:
        return np.array([len(s) > 0 for s in self.snaps])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "StartBank":
        with open(path, "rb") as f:
            return pickle.load(f)


def build_bank(sim: SimBackend, teacher: SkillLibrary, cases: Sequence[StartCase], per_case: int,
               seed0: int = 0, truncate_prob: float = 0.3, disturb_prob: float = 0.3,
               rng: np.random.Generator | None = None,
               preconditions: dict[str, str] | None = None,
               param_defaults: dict[str, dict] | None = None) -> StartBank:
    """For each case: reset with fresh seeds, run the scripted prefix (the last prefix chunk is
    interrupted at a random step with ``truncate_prob``), apply the case's disturbance and/or a
    random one (``disturb_prob``), keep envs whose precondition holds, snapshot them."""
    rng = rng or np.random.default_rng(seed0)
    B = sim.num_envs
    scene = sim.scene_info()
    bank = StartBank(list(cases), [[] for _ in cases])
    seed = seed0
    for ci, case in enumerate(cases):
        pre = (preconditions or {}).get(case.skill)
        cp = {**(param_defaults or {}).get(case.skill, {}), **case.params}
        pre_t = format_template(pre if pre is not None else teacher.card(case.skill).precondition, cp)
        tries = 0
        while len(bank.snaps[ci]) < per_case and tries < 4 * per_case // B + 4:
            tries += 1
            ids = list(range(B))
            sim.reset(list(range(seed, seed + B)), env_ids=ids)
            seed += B
            per = None
            for k, (name, p) in enumerate(case.prefix):
                sk = teacher.make(name)
                T = sk.card.max_steps
                if k == len(case.prefix) - 1 and rng.random() < truncate_prob:
                    T = int(rng.integers(5, max(T // 2, 6)))
                if not getattr(sk, "privileged", True) and per is None:  # RL student prefix: noisy perception
                    from cove.envs.perception import PerceptionModel

                    per = PerceptionModel(B, len(scene.objects), seeds=list(range(seed - B, seed)))
                run_skill(sim, sk, ids, p, max_steps=T, perception=None if getattr(sk, "privileged", True) else per)
            dist = [case.disturb] if case.disturb else []
            if rng.random() < disturb_prob:
                dist.append(RANDOM_DISTURBANCES[rng.integers(len(RANDOM_DISTURBANCES))])
            for d in dist:
                sim.disturb(d, ids)
            for _ in range(case.settle + (5 if dist else 0)):
                sim.step(idle_actions(sim.state()))
            ok = check_batch(pre_t, sim.state(), scene)
            for e in np.nonzero(ok)[0]:
                if len(bank.snaps[ci]) < per_case:
                    bank.snaps[ci].append(sim.snapshot(int(e)))
    return bank


def bank_for_specs(sim: SimBackend, teacher: SkillLibrary, specs: Sequence[Any], per_case: int, seed0: int = 0,
                   rng: np.random.Generator | None = None) -> StartBank:
    """Start bank from ``SkillSpec.init_sampler``s: each spec's cases with its own interrupt / disturb
    probabilities, kept where its ``condition`` holds; case weights carried for the env's sampler."""
    rng = rng or np.random.default_rng(seed0)
    out = StartBank([], [], [])
    for k, sp in enumerate(specs):
        ini = sp.init_sampler
        b = build_bank(sim, teacher, ini.start_cases(sp.name), per_case, seed0=seed0 + 100_003 * k,
                       truncate_prob=ini.interrupt_prob, disturb_prob=ini.disturb_prob, rng=rng,
                       preconditions={sp.name: ini.condition},
                       param_defaults={sp.name: dict(getattr(sp, "param_defaults", {}) or {})})
        out.cases += b.cases
        out.snaps += b.snaps
        out.weights += [float(c.weight) for c in ini.cases]
    return out
