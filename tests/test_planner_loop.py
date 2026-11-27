import time

import pytest

from cove.core.types import ESCALATE_SKILL, SAFE_SKILL
from cove.planner import AsyncPlannerLoop, BudgetExceeded, BudgetWarning, MockPlanner, PlanRequest, ScriptStage, SonnetPlanner
from cove.planner.candidates import mix_counts
from planner_fixtures import GOAL, SKILLS, VOCAB, FakeAnthropic, cfg, frames, ids_reply, ledger

SCRIPT = [
    ScriptStage("grasp the mug", progress=[("reach_above", {"obj": "mug_0"}), ("grasp", {"obj": "mug_0"})],
                recovery=[("regrasp", {"obj": "mug_0"}), ("upright", {"obj": "mug_0"})],
                checkpoints=["holding(mug_0)"]),
    ScriptStage("put the mug in the bin", progress=[("place", {"obj": "mug_0", "dest": "bin_0"})],
                recovery=[("regrasp", {"obj": "mug_0"})], checkpoints=["in(mug_0,bin_0)"]),
]


def mock(mode="free", **kw):
    m = MockPlanner(SKILLS, SCRIPT, mode=mode, target_options=14, **kw)
    m.reset(GOAL, VOCAB)
    return m


def test_mock_deterministic_and_scripted_first():
    a, b = mock(seed=3), mock(seed=3)
    oa, ob = a.plan(PlanRequest(None)), b.plan(PlanRequest(None))
    assert [(o.skill, o.params, o.kind) for o in oa.options] == [(o.skill, o.params, o.kind) for o in ob.options]
    assert (oa.options[0].skill, oa.options[1].skill) == ("reach_above", "grasp")
    assert len(oa.options) == 14
    assert [o.skill for o in oa.options][-2:] == [SAFE_SKILL, ESCALATE_SKILL]
    assert oa.subgoal == "grasp the mug"
    o2 = a.plan(PlanRequest(None, reason="subgoal_reached"))
    assert o2.subgoal == "put the mug in the bin" and o2.options[0].skill == "place"


@pytest.mark.parametrize("mode,check", [
    ("progress_only", lambda p, r: r == 0 and p == 12),
    ("forced_5050", lambda p, r: p == r == 6),
    ("free", lambda p, r: p + r == 12),
])
def test_mock_contingency_modes(mode, check):
    os_ = mock(mode).plan(PlanRequest(None))
    assert check(*mix_counts(os_))
    assert {SAFE_SKILL, ESCALATE_SKILL} <= {o.skill for o in os_.options}


def test_mock_stage_fn():
    m = mock(stage_fn=lambda req: 1)
    assert m.plan(PlanRequest(None)).subgoal == "put the mug in the bin"


def test_loop_current_is_non_blocking():
    slow = mock(latency_s=0.4)
    with AsyncPlannerLoop(slow, period_s=0.05) as loop:
        assert loop.current() is None
        f = frames()
        loop.submit(f, step=0)
        t0 = time.perf_counter()
        for _ in range(1000):
            loop.current()
            loop.submit(f, step=1)
            loop.request_refresh("no_option")
        assert time.perf_counter() - t0 < 0.1  # planner call (0.4 s) is in flight, we never wait on it
        assert loop.wait_for_version(0, timeout=3)
        assert loop.current() is not None
    assert not loop.running


def test_loop_early_refresh_and_stats():
    m = mock()
    with AsyncPlannerLoop(m, period_s=60.0) as loop:  # periodic refresh effectively off
        loop.submit(frames(), step=0)
        assert loop.wait_for_version(0, timeout=2)  # "start" refresh
        v = loop.version
        loop.request_refresh("no_option")
        assert loop.wait_for_version(v, timeout=2)
        cur = loop.current()
        loop.record_decision(cur.options[0])
        loop.record_decision(cur.options[-1])  # escalate
        loop.record_decision(None, no_option=True)
        loop.record_decision(cur.options[1])
        s = loop.stats(step=48)
    assert s["calls"] == 2 and s["refresh_reasons"] == {"start": 1, "no_option": 1}
    assert s["escalation_rate"] == 0.25 and s["missing_option_rate"] == 0.25
    assert s["staleness_steps"] == 48 and s["staleness_s"] >= 0
    assert s["mix_progress_mean"] + s["mix_recovery_mean"] == 12


def test_loop_periodic_refresh():
    with AsyncPlannerLoop(mock(), period_s=0.05) as loop:
        loop.submit(frames(), step=0)
        deadline = time.time() + 3
        while loop.version < 3 and time.time() < deadline:
            time.sleep(0.01)
    assert loop.stats()["calls"] >= 3


def test_loop_keeps_previous_on_invalid_and_stops_on_budget(tmp_path):
    led = ledger(tmp_path, budget=1.0)
    fake = FakeAnthropic(ids_reply(["c002", "c003"], []), usage={"input_tokens": 0, "output_tokens": 0,
                                                                 "cache_read_input_tokens": 0,
                                                                 "cache_creation_input_tokens": 0})
    p = SonnetPlanner(SKILLS, cfg(), led, client=fake)
    p.reset(GOAL, VOCAB)
    with AsyncPlannerLoop(p, period_s=60.0) as loop:
        loop.submit(frames(), step=0)
        assert loop.wait_for_version(0, timeout=2)
        good = loop.current()
        assert good.planner_meta["valid"]
        fake.reply = "garbage"
        v = loop.version
        loop.request_refresh("periodic")
        assert loop.wait_for_version(v, timeout=2)
        assert loop.current() is good and loop.stats()["invalid"] == 1
        with pytest.warns(BudgetWarning):
            led.record({"usd": 5.0})
        loop.request_refresh("no_option")
        loop.wait_for_version(loop.version, timeout=2)
        time.sleep(0.05)
        assert isinstance(loop.error, BudgetExceeded)
        assert not loop.running
        assert loop.current() is good  # Arbiter still has the last plan
