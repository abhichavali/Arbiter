"""Scripted skills in MockSim: done_when from valid starts under randomized dynamics, full tasks by
chaining, recovery from slip/tip/push, interruptibility, noisy-state degradation, library cards."""
from __future__ import annotations

import numpy as np
import pytest

from cove.core.predicates import check_batch, parse, validate
from cove.core.types import ESCALATE_SKILL, SAFE_SKILL, Disturbance, Skill
from cove.envs.mock import MockSim
from cove.envs.perception import PerceptionModel
from cove.envs.scenes import TABLE_Z as TZ
from cove.skills.defaults import default_library
from cove.skills.evaluate import CASES, evaluate_case
from cove.skills.runner import run_chain, run_skill

B = 12
TEACHER = default_library(True)
NOISY = default_library(False)

PUT_MUG = [("reach_above", {"obj": "mug_0"}), ("grasp", {"obj": "mug_0"}), ("lift", {"obj": "mug_0"}),
           ("carry_above", {"obj": "mug_0", "dest": "bin_0"}), ("place_in", {"obj": "mug_0", "dest": "bin_0"}),
           ("retreat_and_hold", {})]
STACK = [("reach_above", {"obj": "block_0"}), ("grasp", {"obj": "block_0"}), ("lift", {"obj": "block_0"}),
         ("stack_on", {"obj": "block_0", "base": "block_1"}), ("retreat_and_hold", {})]


def _sim(n=B, seed=0):
    return MockSim(n, seeds=range(seed, seed + n))


def _per(sim, seed=0):
    return PerceptionModel(sim.num_envs, sim.M, seeds=range(seed, seed + sim.num_envs))


# ------------------------------------------------------------------ library
def test_library_cards_and_protocol():
    sim = _sim(1)
    info = sim.scene_info()
    assert SAFE_SKILL in TEACHER and ESCALATE_SKILL in TEACHER
    held = {c.name for c in TEACHER.cards() if c.held_out}
    assert 1 <= len(held) <= 2
    assert len(TEACHER.cards(include_held_out=False)) == len(TEACHER) - len(held)
    for card in TEACHER.cards():
        sk = TEACHER.make(card.name)
        assert isinstance(sk, Skill) and sk.privileged and not NOISY.make(card.name).privileged
        assert card.max_steps > 0 and card.kinds and card.card
        params = {p.name: {"obj": "mug_0", "dest": "bin_0", "base": "block_1"}.get(p.name, 0.1) for p in card.params}
        from cove.core.predicates import format_template
        for tmpl in (card.precondition, card.done_when):
            e = format_template(tmpl, params)
            parse(e), validate(e, info)
            check_batch(e, sim.state(), info)
    assert TEACHER.card(ESCALATE_SKILL).kinds == ("escalate",)


def test_lifted_predicate():
    sim = _sim(2)
    info = sim.scene_info()
    assert not check_batch("lifted(mug_0,0.01)", sim.state(), info).any()
    assert check_batch("lifted(ee,0.1)", sim.state(), info).all()  # home pose is 30 cm up


# ------------------------------------------------------------ per-skill rates
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name + str(sorted(c.params.values())))
def test_skill_reaches_done_when_privileged(case):
    out = evaluate_case(_sim(), case, TEACHER, TEACHER, seed0=500)
    assert out["precondition_rate"] >= 0.5
    assert out["success"] >= 0.8, out


@pytest.mark.parametrize("case", [c for c in CASES if c.skill in ("grasp", "place_in", "regrasp", "upright",
                                                                    "push_to", "stack_on")],
                         ids=lambda c: c.name + str(sorted(c.params.values())))
def test_noisy_state_degrades_gracefully(case):
    out = evaluate_case(_sim(), case, NOISY, TEACHER, seed0=700)
    assert out["success"] >= 0.65, out


def test_competence_separates_success_from_failure():
    """Under noise some grasps need retries / fail; competence should be lower for those."""
    sim = _sim(24, seed=40)
    r = run_skill(sim, NOISY.make("grasp"), range(24), {"obj": "mug_0"}, perception=_per(sim, 40))
    assert ((r.competence_last >= 0) & (r.competence_last <= 1)).all()
    # a lost object drives competence to ~0
    sim = _sim(4)
    run_skill(sim, TEACHER.make("grasp"), range(4), {"obj": "mug_0"})
    sk = TEACHER.make("lift")
    sk.begin(range(4), [{"obj": "mug_0"}] * 4, sim.scene_info())
    sk.act(range(4), sim.state())
    sim.disturb(Disturbance("slip", "mug_0"), [0, 1])
    for _ in range(15):
        a = sk.act(range(4), sim.state())
        sim.step(a)
    c = sk.competence(range(4), sim.state())
    assert c[0] < 0.2 and c[1] < 0.2 and c[2] > 0.8 and c[3] > 0.8, c


# ------------------------------------------------------------ full tasks
@pytest.mark.parametrize("privileged", [True, False])
def test_put_mug_in_bin_by_chaining(privileged):
    sim = _sim(seed=10)
    lib = TEACHER if privileged else NOISY
    run_chain(sim, lib, PUT_MUG, range(B), perception=_per(sim, 10))
    ok = check_batch(sim.cfg.task("put_mug_in_bin").success, sim.state(), sim.scene_info())
    assert ok.mean() >= (0.9 if privileged else 0.75), ok


@pytest.mark.parametrize("privileged", [True, False])
def test_stack_blocks_by_chaining(privileged):
    sim = _sim(seed=20)
    lib = TEACHER if privileged else NOISY
    run_chain(sim, lib, STACK, range(B), perception=_per(sim, 20))
    ok = check_batch(sim.cfg.task("stack_blocks").success, sim.state(), sim.scene_info())
    assert ok.mean() >= (0.9 if privileged else 0.7), ok


# ------------------------------------------------------------ recovery
def test_recovery_from_slip_during_carry():
    sim = _sim(seed=30)
    run_chain(sim, TEACHER, PUT_MUG[:3], range(B))
    run_skill(sim, TEACHER.make("carry_above"), range(B), {"obj": "mug_0", "dest": "bin_0"}, max_steps=15)
    sim.disturb(Disturbance("slip", "mug_0"), range(B))
    run_skill(sim, TEACHER.make(ESCALATE_SKILL), range(B), {}, max_steps=10, stop_on_done=False)  # mug falls
    run_chain(sim, TEACHER, [("regrasp", {"obj": "mug_0"})] + PUT_MUG[3:], range(B))
    ok = check_batch(sim.cfg.task("put_mug_in_bin").success, sim.state(), sim.scene_info())
    assert ok.mean() >= 0.8, ok


def test_recovery_from_tip_then_task():
    sim = _sim(seed=31)
    sim.disturb(Disturbance("tip", "mug_0"), range(B))
    info = sim.scene_info()
    assert check_batch("tipped(mug_0)", sim.state(), info).all()
    run_chain(sim, TEACHER, [("upright", {"obj": "mug_0"})], range(B))
    assert check_batch("upright(mug_0)", sim.state(), info).mean() >= 0.8
    run_chain(sim, TEACHER, PUT_MUG, range(B))
    assert check_batch(sim.cfg.task("put_mug_in_bin").success, sim.state(), info).mean() >= 0.75


def test_recovery_from_push_during_approach():
    sim = _sim(seed=32)
    sk = TEACHER.make("grasp")
    run_skill(sim, sk, range(B), {"obj": "block_0"}, max_steps=40)  # mid-approach / descent
    sim.disturb(Disturbance("push", "block_0", 1.0), range(B))
    # the same chunk keeps going (re-approach logic), no new begin
    r = run_skill(sim, sk, range(B), {"obj": "block_0"}, begin=False, max_steps=250)
    assert r.success.mean() >= 0.8, r.terminated_reason


# ------------------------------------------------------------ interruptibility
def test_interrupt_mid_chunk_and_switch():
    """Stop every skill of the mug chain at a random step and switch to retreat_and_hold or a
    different skill, then resume the task from scratch-ish: the chain must still succeed."""
    rng = np.random.default_rng(0)
    sim = _sim(seed=50)
    ids = list(range(B))
    for name, p in PUT_MUG[:-1]:
        k = int(rng.integers(3, 40))
        run_skill(sim, TEACHER.make(name), ids, p, max_steps=k)  # interrupted chunk
        other = SAFE_SKILL if rng.random() < 0.5 else "reach_above"
        op = {} if other == SAFE_SKILL else {"obj": "block_1"}
        r = run_skill(sim, TEACHER.make(other), ids, op, max_steps=int(rng.integers(3, 30)))
        assert np.isfinite(r.competence_last).all()
    # recover: whatever state we are in, regrasp then finish the task
    run_chain(sim, TEACHER, [("regrasp", {"obj": "mug_0"})] + PUT_MUG[3:], ids)
    ok = check_batch(sim.cfg.task("put_mug_in_bin").success, sim.state(), sim.scene_info())
    assert ok.mean() >= 0.75, ok


def test_skill_instance_rebegin_and_subset_envs():
    """begin() on a subset re-initialises only those envs; act on arbitrary env subsets."""
    sim = _sim(6)
    sk = TEACHER.make("reach_above")
    sk.begin([0, 2, 4], [{"obj": "mug_0"}] * 3, sim.scene_info())
    sk.begin([1, 3, 5], [{"obj": "block_1"}] * 3, sim.scene_info())
    st = sim.state()
    a = sk.act([5, 0], st.select([5, 0]))
    assert a.shape == (2, 7) and (np.abs(a) <= 1).all()
    r = run_skill(sim, sk, [0, 1, 2, 3, 4, 5], [{"obj": "mug_0"}, {"obj": "block_1"}] * 3)
    assert r.success.all()


def test_actions_bounded_and_idle_envs_hold():
    sim = _sim(4)
    j = sim.scene_info().index("mug_0")
    p0 = sim.state().obj_pos[2:, j].copy()
    ee0 = sim.state().ee_pos[2:].copy()
    seen = []
    run_skill(sim, TEACHER.make("grasp"), [0, 1], {"obj": "mug_0"},
              on_step=lambda t, s, ids, acts: seen.append(np.abs(acts).max()))
    assert max(seen) <= 1.0
    np.testing.assert_allclose(sim.state().obj_pos[2:, j], p0)
    assert np.abs(sim.state().ee_pos[2:] - ee0).max() < 1e-6


def test_retreat_keeps_holding():
    sim = _sim(seed=60)
    run_skill(sim, TEACHER.make("grasp"), range(B), {"obj": "mug_0"})
    run_skill(sim, TEACHER.make(SAFE_SKILL), range(B), {})
    st, info = sim.state(), sim.scene_info()
    assert check_batch("holding(mug_0) & lifted(ee,0.18)", st, info).mean() >= 0.9
    assert (st.ee_pos[:, 2] > TZ + 0.2).all()
