"""Lack-of-progress trigger (LoopConfig.lop_k/lop_m): default off and byte-identical; mask then escalate."""
from types import SimpleNamespace

import numpy as np

import cove.eval.loop as L
from cove.core.types import ArbiterOutput, Decision, Disturbance, Option
from cove.data.backends import make_sim
from cove.data.config import load_config
from cove.eval.loop import DisturbanceEvent, EvalEpisode, LoopConfig, MethodRuntime, run_episodes
from cove.skills.defaults import default_library

DC = load_config()
LIB = default_library(True)


class _Fixed:
    """Always prefers options of one skill (q=0.9), others 0.3; keeps everything on track."""
    name = "fixed"
    privileged = False

    def __init__(self, skill):
        self.skill = skill

    def decide(self, x):
        q = np.array([0.9 if o.skill == self.skill else 0.3 for o in x.options])
        return ArbiterOutput([o.id for o in x.options], q, 0.9, 0.0, 0.0, latency_ms=1.0)


def _run(cfg, skill="regrasp"):
    sim = make_sim("mock", 1, render_hw=(32, 32))
    ep = EvalEpisode("lop", 2000007, "put_mug_in_bin",
                     disturbances=(DisturbanceEvent(Disturbance("push", "mug_0", 1.0), at_step=40),))
    m = MethodRuntime("fixed", lambda e, ep: _Fixed(skill))
    return run_episodes(sim, LIB, [ep], m, cfg, DC)[0]


def _strip(tr):
    return [{k: v for k, v in t.items() if k != "ms"} for t in tr["ticks"]]


def test_default_off_identical():
    a = _run(LoopConfig(max_steps=240, planner_latency_steps=20))
    b = _run(LoopConfig(max_steps=240, planner_latency_steps=20, lop_k=0, lop_m=99))
    def _o(o):  # drop wall-clock fields
        o = dict(o); o["planner"] = {k: v for k, v in o["planner"].items() if k != "latency_s"}
        return o
    assert _strip(a.trace) == _strip(b.trace) and _o(a.outcome) == _o(b.outcome)
    assert not any("lop" in t for t in a.trace["ticks"])


def _env():
    return SimpleNamespace(lop_starts=[], lop_mask={}, lop_fired={},
                           planner=SimpleNamespace(current=SimpleNamespace(planner_meta={"stage": 0})))


def test_trigger_masks_then_escalates():
    cfg = LoopConfig(lop_k=3, lop_m=10)
    env = _env()
    x = SimpleNamespace(options=[Option("o1", "regrasp", "recovery", {}, "", ""), Option("o2", "grasp", "progress", {}, "", "")])
    start = Decision("interrupt", "o1", "start")
    assert L._lack_of_progress(env, start, x, 0, cfg) is None
    assert L._lack_of_progress(env, start, x, 6, cfg) is None
    ev = L._lack_of_progress(env, start, x, 12, cfg)
    assert ev["action"] == "mask" and ev["skill"] == "regrasp" and env.lop_mask["regrasp"] == 2 + 10
    # a stage advance between starts resets the count
    env2 = _env()
    L._lack_of_progress(env2, start, x, 0, cfg)
    env2.planner.current.planner_meta["stage"] = 1
    L._lack_of_progress(env2, start, x, 6, cfg)
    assert L._lack_of_progress(env2, start, x, 12, cfg) is None
    # after the mask expired, the same loop escalates
    for t in (100, 106):
        assert L._lack_of_progress(env, start, x, t, cfg) is None
    ev2 = L._lack_of_progress(env, start, x, 112, cfg)
    assert ev2["action"] == "escalate"
    # continue / done never count as starts
    assert L._lack_of_progress(_env(), Decision("continue", "o1"), x, 0, cfg) is None


def test_enabled_runs_and_records():
    r = _run(LoopConfig(max_steps=300, planner_latency_steps=20, lop_k=2, lop_m=5))
    assert isinstance(r.outcome["success"], bool) or r.outcome["success"] in (0, 1)
