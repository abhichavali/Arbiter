"""Admission test (co-evolution step 4) with scripted skills: success, distinguishability margin,
independent verifier."""
from __future__ import annotations

from dataclasses import replace

import pytest

from cove.envs.mock import MockSim
from cove.skills.admit import AdmissionConfig, PredicateVerifier, admission_test, snapshot_starts
from cove.skills.library import SkillLibrary
from cove.skills.scripted import Grasp, Lift, ReachAbove, RetreatAndHold

# Written from the cards' text, separately from the skills' done_when (in the real loop this table
# comes from a different agent than the skill author).
CHECKS = {
    "grasp": "holding({obj}) && rose({obj},0.01)",
    "grasp_copy": "holding({obj}) && rose({obj},0.01)",
    "reach_above": "above(ee,{obj},0.0) & open_gripper() & ~holding(any)",
    "reach_above_lazy": "above(ee,{obj},0.0) & open_gripper() & ~holding(any)",
    "lift": "holding({obj}) && rose({obj},0.06)",
}
VERIFIER = PredicateVerifier(CHECKS, author="verifier-agent")
CFG = AdmissionConfig(min_success=0.8, delta=0.5, rollouts_per_start=1)


@pytest.fixture(scope="module")
def setup():
    sim = MockSim(6, seeds=range(6))
    starts = snapshot_starts(sim, range(300, 306))
    lib = SkillLibrary()
    for cls in (Grasp, RetreatAndHold):
        lib.admit(cls.CARD, lambda cls=cls: cls(privileged=True))
    return sim, starts, lib


def test_new_distinct_skill_is_admitted(setup):
    sim, starts, lib = setup
    r = admission_test(lib, ReachAbove.CARD, lambda: ReachAbove(True), sim, starts, {"obj": "mug_0"},
                       VERIFIER, author="skills-worker", cfg=CFG, commit=False)
    assert r.admitted, r.reasons
    assert r.success_rate >= 0.8 and r.min_distance >= CFG.delta and r.verifier_agreement >= 0.9
    assert set(r.distances) == {"grasp", "retreat_and_hold"}


def test_duplicate_skill_rejected_by_delta(setup):
    sim, starts, lib = setup
    card = replace(Grasp.CARD, name="grasp_copy", card="Close the gripper on an object from above and pick it up.")
    r = admission_test(lib, card, lambda: Grasp(True, card=card), sim, starts, {"obj": "mug_0"},
                       VERIFIER, author="skills-worker", cfg=CFG, commit=False)
    assert not r.admitted
    assert r.nearest == "grasp" and r.min_distance < CFG.delta
    assert any("distinguishable" in s for s in r.reasons)
    assert r.success_rate >= 0.8  # it is a perfectly good skill, just redundant


def test_vacuous_done_when_rejected_by_verifier(setup):
    sim, starts, lib = setup
    card = replace(ReachAbove.CARD, name="reach_above_lazy", done_when="true", max_steps=150)
    r = admission_test(lib, card, lambda: ReachAbove(True, card=card), sim, starts, {"obj": "mug_0"},
                       VERIFIER, author="skills-worker", cfg=CFG, commit=False)
    assert not r.admitted
    assert any("verifier" in s for s in r.reasons), r.reasons


def test_untestable_precondition_and_author_check(setup):
    sim, starts, lib = setup
    r = admission_test(lib, Lift.CARD, lambda: Lift(True), sim, starts, {"obj": "mug_0"},
                       VERIFIER, author="skills-worker", cfg=CFG, commit=False)
    assert not r.admitted and any("precondition" in s for s in r.reasons)  # nothing is held at reset
    with pytest.raises(ValueError):
        admission_test(lib, Lift.CARD, lambda: Lift(True), sim, starts, {"obj": "mug_0"},
                       PredicateVerifier(CHECKS, author="me"), author="me", cfg=CFG)


def test_commit_bumps_library_version(setup):
    sim, starts, _ = setup
    lib = SkillLibrary()
    lib.admit(RetreatAndHold.CARD, lambda: RetreatAndHold(True))
    v = lib.version
    r = admission_test(lib, ReachAbove.CARD, lambda: ReachAbove(True), sim, starts, {"obj": "block_1"},
                       VERIFIER, author="skills-worker", cfg=CFG, commit=True)
    assert r.admitted and "reach_above" in lib and lib.version == v + 1
