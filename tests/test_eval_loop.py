"""Closed three-layer loop on MockSim (pipeline checks only; never reported)."""
from __future__ import annotations

import numpy as np
import pytest

from cove.core.types import ArbiterInput, ArbiterOutput, Disturbance, Frames, NoisyState, Option, SimState
from cove.data.backends import make_sim
from cove.data.config import load_config
from cove.eval.baselines import GreedyForesightArbiter, OracleSwitchingArbiter, RandomArbiter
from cove.eval.foresight import Foresight, ForesightConfig
from cove.eval.guard import PrivilegedLeak, assert_non_privileged
from cove.eval.loop import (DisturbanceEvent, EvalEpisode, LoopConfig, MethodRuntime, flapping_rate, run_batch,
                            run_episodes)
from cove.skills.defaults import default_library

DC = load_config()
LIB = default_library(True)


@pytest.fixture(scope="module")
def bsim():
    return make_sim("mock", 12, render_hw=(32, 32))


def test_oracle_completes_put_mug_in_bin_and_recovers_from_slip(bsim):
    sim = make_sim("mock", 1, render_hw=(32, 32))
    slip = DisturbanceEvent(Disturbance("slip", "mug_0"), when="holding(mug_0) & lifted(mug_0,0.03)", after=10)
    ep = EvalEpisode("t-slip", 2000000, "put_mug_in_bin", disturbances=(slip,))
    fs = Foresight(bsim, LIB, DC, ForesightConfig(rollouts=1, horizon_steps=100, follow_up_horizon=30))
    m = MethodRuntime("oracle", lambda e, ep: OracleSwitchingArbiter(fs, every_ticks=12), privileged=True)
    r = run_batch(sim, LIB, [ep], m, LoopConfig(target_options=12, max_steps=600), DC)[0]
    o = r.outcome
    assert o["privileged"] is True
    assert len(o["disturbances"]) == 1 and o["disturbances"][0]["kind"] == "slip"
    assert o["success"], o
    assert o["disturbances"][0]["recovered"] and o["disturbances"][0]["time_to_recover_s"] > 0
    assert o["time_to_completion_s"] == pytest.approx(o["success_step"] * 0.02)
    assert fs.stats.calls > 0 and fs.stats.env_steps > 0


def test_greedy_foresight_at_least_random(bsim):
    sim = make_sim("mock", 2, render_hw=(32, 32))
    eps = [EvalEpisode(f"g{i}", 2000000 + i, "put_mug_in_bin") for i in (2, 3)]
    cfg = LoopConfig(target_options=12, max_steps=360)
    fs = Foresight(bsim, LIB, DC, ForesightConfig(rollouts=1, horizon_steps=60))
    g = run_batch(sim, LIB, eps, MethodRuntime("greedy", lambda e, ep: GreedyForesightArbiter(fs, every_ticks=6),
                                               privileged=True, switching="direct"), cfg, DC)
    r = run_batch(sim, LIB, eps, MethodRuntime("random", lambda e, ep: RandomArbiter(ep.seed), switching="direct"),
                  cfg, DC)
    score = lambda res: (sum(x.outcome["success"] for x in res), sum(x.outcome["final_level"] for x in res))  # noqa
    assert score(g) >= score(r), (score(g), score(r))


# ---------------------------------------------------------------- privileged-input guard
def _frames():
    return Frames(np.zeros((1, 4, 4, 3), np.uint8), np.zeros((1, 4, 4, 3), np.uint8), None, np.array([0]))


def test_guard_rejects_state_and_accepts_frames_text():
    opt = Option("o00", "grasp", "progress", {"obj": "mug_0"}, "Grasp", "holding(mug_0)")
    assert_non_privileged(ArbiterInput("g", "s", [_frames()], [opt], None))
    st = SimState(*[np.zeros((1, 3))] * 9)
    with pytest.raises(PrivilegedLeak):
        assert_non_privileged(ArbiterInput("g", "s", [_frames()], [opt], None).__class__("g", "s", [st], [opt]))
    with pytest.raises(PrivilegedLeak):
        assert_non_privileged(ArbiterInput("g", "s", [_frames()], [Option("o", "x", "progress", {"p": st}, "", "")]))
    with pytest.raises(PrivilegedLeak):
        assert_non_privileged({"obj_pos": np.zeros((1, 3))})
    noisy = NoisyState(*[np.zeros((1, 3))] * 8)
    with pytest.raises(PrivilegedLeak):
        assert_non_privileged([noisy])


class _Spy:
    """Non-privileged Arbiter that records exactly what it is given."""

    privileged = False
    name = "spy"

    def __init__(self):
        self.inputs = []

    def decide(self, x: ArbiterInput) -> ArbiterOutput:
        self.inputs.append(x)
        q = np.linspace(1, 0, len(x.options)).astype(np.float32)
        return ArbiterOutput([o.id for o in x.options], q, 1.0, 0.0, 0.0)


def test_loop_feeds_only_frames_and_text_to_non_privileged_layers():
    sim = make_sim("mock", 1, render_hw=(32, 32))
    spy = _Spy()
    seen_req = []

    def pf(lib, ctx, goal, subgoals, vocab, seed, mode="free", n=30):
        from cove.eval.loop import mock_planner_factory
        p = mock_planner_factory(lib, ctx, goal, subgoals, vocab, seed, mode, n)
        orig = p.plan

        def plan(req):
            seen_req.append(req)
            return orig(req)
        p.plan = plan
        return p

    ep = EvalEpisode("spy", 2000004, "put_mug_in_bin")
    run_batch(sim, LIB, [ep], MethodRuntime("spy", lambda e, ep: spy, planner_factory=pf), LoopConfig(max_steps=60), DC)
    assert spy.inputs and seen_req
    for x in spy.inputs:
        assert_non_privileged(x)
        assert all(isinstance(f, Frames) and f.head_left.dtype == np.uint8 for f in x.frames)
    for r in seen_req:
        assert_non_privileged(r)

    def leaky(lib, ctx, goal, subgoals, vocab, seed, mode="free", n=30):
        p = pf(lib, ctx, goal, subgoals, vocab, seed, mode, n)
        orig = p.plan

        def plan(req):
            os_ = orig(req)
            os_.options[0] = Option(os_.options[0].id, os_.options[0].skill, "progress",
                                    {"obj": "mug_0", "pose": sim.state()}, "", "")
            return os_
        p.plan = plan
        return p

    with pytest.raises(PrivilegedLeak):
        run_batch(sim, LIB, [ep], MethodRuntime("leak", lambda e, ep: _Spy(), planner_factory=leaky),
                  LoopConfig(max_steps=30), DC)


def test_sim_time_mode_is_reproducible():
    sim = make_sim("mock", 1, render_hw=(32, 32))
    ep = EvalEpisode("rep", 2000005, "put_mug_in_bin",
                     disturbances=(DisturbanceEvent(Disturbance("push", "mug_0", 1.0), at_step=40),))
    m = MethodRuntime("rand", lambda e, ep: RandomArbiter(7), switching="direct")
    cfg = LoopConfig(max_steps=120, planner_latency_steps=20, arbiter_delay_steps=2)
    a = run_episodes(sim, LIB, [ep], m, cfg, DC)[0]
    b = run_episodes(sim, LIB, [ep], m, cfg, DC)[0]
    strip = lambda tr: [{k: v for k, v in t.items() if k != "ms"} for t in tr["ticks"]]  # noqa: E731
    assert strip(a.trace) == strip(b.trace)
    assert a.outcome["disturbances"][0]["step"] == 40
    # the first plan becomes visible only after the modelled planner latency
    assert a.trace["option_sets"][0]["step"] == 20


def test_flapping_rate():
    s = [(0, "a"), (6, "b"), (12, "a"), (100, "b")]
    assert flapping_rate(s, 24) == pytest.approx(1 / 3)
    assert flapping_rate(s[:2], 24) == 0.0
