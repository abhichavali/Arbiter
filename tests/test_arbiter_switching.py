import numpy as np

from cove.arbiter.switching import SwitchConfig, Switcher, SwitchState, switch_step
from cove.core.types import ESCALATE_SKILL, SAFE_SKILL, ArbiterOutput, Option

IDS = ["a", "b", "c"]


def out(q, on_track=0.9, goal=0.0, no_opt=0.0, ids=IDS):
    return ArbiterOutput(list(ids), np.asarray(q, float), on_track, goal, no_opt)


def test_start_then_default_continue():
    s = Switcher()
    d = s.step(out([0.2, 0.7, 0.1]))
    assert d.action == "interrupt" and d.option_id == "b" and d.reason == "start"
    for _ in range(20):
        d = s.step(out([0.25, 0.7, 0.1]))
        assert d.action == "continue" and d.option_id == "b"


def test_margin_requires_patience_consecutive():
    cfg = SwitchConfig(margin=0.15, patience=3, min_dwell=0)
    st = SwitchState(current_id="a")
    seq = [[0.3, 0.6, 0], [0.3, 0.6, 0], [0.3, 0.35, 0], [0.3, 0.6, 0], [0.3, 0.6, 0]]
    acts = []
    for q in seq:
        d, st = switch_step(out(q), st, cfg)
        acts.append(d.action)
    assert acts == ["continue"] * 5  # streak broken at tick 3
    d, st = switch_step(out([0.3, 0.6, 0]), st, cfg)
    assert d.action == "interrupt" and d.option_id == "b"
    assert st.current_id == "b" and st.beat_streak == 0


def test_min_dwell_blocks_margin_switch():
    cfg = SwitchConfig(margin=0.1, patience=1, min_dwell=3)
    st = SwitchState(current_id="a", dwell=0)
    d, st = switch_step(out([0.1, 0.9, 0]), st, cfg)
    assert d.action == "continue"
    d, st = switch_step(out([0.1, 0.9, 0]), st, cfg)
    assert d.action == "continue"
    d, st = switch_step(out([0.1, 0.9, 0]), st, cfg)
    assert d.action == "interrupt" and d.option_id == "b"


def test_goal_reached_done_with_patience():
    s = Switcher(SwitchConfig(goal_patience=2))
    s.reset("a")
    assert s.step(out([0.5, 0.2, 0.1], goal=0.95)).action == "continue"
    d = s.step(out([0.5, 0.2, 0.1], goal=0.95))
    assert d.action == "done" and d.option_id is None


def test_no_option_escalates_with_fallback_reason():
    s = Switcher(SwitchConfig(no_option_patience=2))
    s.reset("a")
    assert s.step(out([0.5, 0.2, 0.1], no_opt=0.9)).action == "continue"
    d = s.step(out([0.5, 0.2, 0.1], no_opt=0.9))
    assert d.action == "escalate" and SAFE_SKILL in d.reason and d.option_id is None


def test_off_track_interrupts_to_best_alternative_or_escalates():
    cfg = SwitchConfig(off_track_patience=2, on_track_threshold=0.3, min_alt_q=0.2)
    st = SwitchState(current_id="a", dwell=10)
    d, st = switch_step(out([0.6, 0.5, 0.4], on_track=0.1), st, cfg)
    assert d.action == "continue"
    d, st = switch_step(out([0.6, 0.5, 0.4], on_track=0.1), st, cfg)
    assert d.action == "interrupt" and d.option_id == "b"  # best alternative, even though q_cur higher
    st = SwitchState(current_id="a", dwell=10, off_streak=5)
    d, _ = switch_step(out([0.6, 0.05, 0.1], on_track=0.1), st, cfg)
    assert d.action == "escalate"


def test_escalate_option_as_best():
    opts = [Option("a", "grasp", "progress", {}, "g", "x"), Option("b", ESCALATE_SKILL, "escalate", {}, "e", "true"),
            Option("c", SAFE_SKILL, "recovery", {}, "r", "true")]
    d, _ = switch_step(out([0.1, 0.9, 0.2]), SwitchState(), SwitchConfig(), opts)
    assert d.action == "escalate"


def test_refreshed_option_set_restarts():
    st = SwitchState(current_id="zzz", dwell=4)
    d, st = switch_step(out([0.1, 0.2, 0.8]), st, SwitchConfig())
    assert d.action == "interrupt" and d.option_id == "c" and "refreshed" in d.reason


def test_no_flapping_under_noise():
    """Two near-equal options with independent noise: hysteresis must keep switches rare."""
    rng = np.random.default_rng(0)
    s = Switcher(SwitchConfig(margin=0.15, patience=3, min_dwell=2))
    switches = 0
    s.step(out([0.6, 0.6, 0.2]))
    for _ in range(2000):
        q = np.clip(np.array([0.6, 0.6, 0.2]) + rng.normal(0, 0.06, 3), 0, 1)
        d = s.step(out(q, on_track=float(np.clip(0.8 + rng.normal(0, 0.1), 0, 1))))
        switches += d.action == "interrupt"
    naive = 0
    prev = None
    rng = np.random.default_rng(0)
    for _ in range(2000):
        q = np.clip(np.array([0.6, 0.6, 0.2]) + rng.normal(0, 0.06, 3), 0, 1)
        a = int(np.argmax(q))
        naive += prev is not None and a != prev
        prev = a
    assert naive > 500
    assert switches <= 10, switches


def test_real_change_is_followed_quickly():
    rng = np.random.default_rng(1)
    s = Switcher(SwitchConfig(margin=0.15, patience=3, min_dwell=2))
    s.step(out([0.8, 0.3, 0.1]))
    for _ in range(10):
        s.step(out(np.array([0.8, 0.3, 0.1]) + rng.normal(0, 0.03, 3)))
    lag = None
    for t in range(20):
        d = s.step(out(np.array([0.2, 0.85, 0.1]) + rng.normal(0, 0.03, 3)))
        if d.action == "interrupt":
            lag = t + 1
            assert d.option_id == "b"
            break
    assert lag is not None and lag <= 3
