"""Abstraction experiment (round-two conditions): level libraries, mixed option order, level tags, n_frames 2."""
import numpy as np

from cove.arbiter.prompt import PromptConfig, frames_to_images
from cove.core.types import Disturbance, Frames
from cove.data.backends import make_sim
from cove.data.config import load_config
from cove.eval.loop import DisturbanceEvent, EvalEpisode, LoopConfig, MethodRuntime, run_episodes
from cove.eval.baselines import RandomArbiter
from cove.skills.abstraction_library import (coarse_library_r2, fine_library_r2, mixed_library_r2,
                                             mixed_stage_order)


def test_level_libraries_held_out():
    assert [c.name for c in coarse_library_r2(False).cards() if c.held_out] == ["push_to"]
    assert "upright" in coarse_library_r2(False)
    f = fine_library_r2(False)
    assert "upright" not in f and sorted(c.name for c in f.cards() if c.held_out) == ["nudge_y", "yaw_nudge"]
    m = mixed_library_r2(False)
    assert sorted(c.name for c in m.cards() if c.held_out) == ["nudge_y", "push_to", "yaw_nudge"]
    assert m.mixed_levels["pick_and_place"] == "coarse" and m.mixed_levels["grasp"] == "mid"
    assert m.mixed_levels["align_over"] == "fine" and m.mixed_levels["retreat_and_hold"] == "shared"


def test_mixed_order_round_robin_and_static():
    o0 = mixed_stage_order("put_mug_in_bin", 0, 3)
    assert [x[3] for x in o0[:3]] == ["coarse", "mid", "fine"]
    assert o0 == mixed_stage_order("put_mug_in_bin", 0, 3)  # deterministic, no state input
    o2 = mixed_stage_order("put_mug_in_bin", 2, 3)
    assert ("reach_above", {"obj": "mug_0"}, "progress", "mid") not in o2  # later stage: plan tail only
    assert any(x[2] == "recovery" and x[3] == "mid" for x in o2[:15])
    keys = [(x[0], tuple(sorted(x[1].items()))) for x in o0]
    assert len(keys) == len(set(keys))


def test_mixed_planner_and_trace_tags():
    dc = load_config("configs/abstraction/data_mixed.yaml")
    lib = mixed_library_r2(True)
    sim = make_sim("mock", 1, render_hw=(32, 32))
    ep = EvalEpisode("mx", 1000003, "put_mug_in_bin",
                     disturbances=(DisturbanceEvent(Disturbance("push", "mug_0", 1.0), at_step=40),))
    r = run_episodes(sim, lib, [ep], MethodRuntime("rand", lambda e, ep: RandomArbiter(1)),
                     LoopConfig(max_steps=120, planner_latency_steps=10, target_options=16), dc)[0]
    sets = r.trace["option_sets"]
    assert sets and all("levels" in s and len(s["levels"]) == len(s["options"]) for s in sets)
    assert all(len(s["options"]) <= 17 for s in sets)
    first = [lv for lv in sets[-1]["levels"] if lv not in ("shared",)][:3]
    assert first == ["coarse", "mid", "fine"]
    ticks = [t for t in r.trace["ticks"] if "lv" in t]
    assert ticks and all(sum(t["lv"].values()) >= 1 for t in ticks)


def test_mid_library_trace_has_no_level_tags():
    from cove.skills.defaults import default_library

    sim = make_sim("mock", 1, render_hw=(32, 32))
    ep = EvalEpisode("m", 1000003, "put_mug_in_bin")
    r = run_episodes(sim, default_library(True), [ep], MethodRuntime("rand", lambda e, ep: RandomArbiter(1)),
                     LoopConfig(max_steps=60, planner_latency_steps=10), load_config())[0]
    assert not any("levels" in s for s in r.trace["option_sets"]) and not any("lv" in t for t in r.trace["ticks"])


def test_two_instants_equal_last_two_of_four():
    rng = np.random.default_rng(0)
    fr = [Frames(rng.integers(0, 255, (1, 64, 64, 3), dtype=np.uint8), rng.integers(0, 255, (1, 64, 64, 3), dtype=np.uint8))
          for _ in range(4)]
    cfg = PromptConfig(n_frames=2, stereo=False, image_hw=(32, 32))
    a, b = frames_to_images(fr, cfg), frames_to_images(fr[-2:], cfg)
    assert len(a) == len(b) == 2 and all((x == y).all() for x, y in zip(a, b))
