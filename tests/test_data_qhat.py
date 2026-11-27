"""q_hat sanity on hand-built MockSim states (test skills from data_fixtures)."""
from __future__ import annotations

import numpy as np
import pytest

from data_fixtures import hand_state, make_library, small_cfg
from test_envs_mock import hold, move, pick, pick_and_place
from cove.core.predicates import check
from cove.core.types import Disturbance
from cove.data.backends import make_sim
from cove.data.branch import Brancher
from cove.data.label import Labeler, no_option_value, on_track_value, q_value
from cove.envs.mock import MockSim, RenderConfig

RC = RenderConfig(32, 48)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("q"))
    cfg = small_cfg(rollouts=3, follow_up_horizon=150)
    lib = make_library()
    b = Brancher(make_sim("mock", 16, render_hw=(32, 48)), lib, cfg, root, log=lambda s: None)
    return root, cfg, lib, b


def qs(b, cfg, rec, meta):
    b.branch([(rec, meta)])
    return {r.skill: q_value(r, cfg.label) for r in b.cache.results(rec).values()}, b.cache.results(rec)


def _sim():
    return MockSim(1, render_cfg=RC, seeds=[3], randomize_dynamics=False)


def test_grasp_high_above_mug_with_open_gripper(env):
    root, cfg, lib, b = env
    sim = _sim()
    p = sim.state().obj_pos[:, sim.scene_info().index("mug_0")]
    move(sim, p + [0, 0, 0.10], 1.0)
    assert check("above(ee,mug_0,0.0) & open_gripper()", sim.state(), sim.scene_info())
    q, _ = qs(b, cfg, *hand_state(sim, root, "qa_above", stage=0, current=("reach_above", {"obj": "mug_0"})))
    assert q["grasp"] > 0.6
    assert q["grasp"] > max(q["reach_above"], q["place_in"], q["retreat_and_hold"]) + 0.1
    assert q["place_in"] < 0.1  # precondition (holding) unmet


def test_grasp_low_when_mug_already_in_bin(env):
    root, cfg, lib, b = env
    sim = _sim()
    assert pick_and_place(sim, "mug_0", "bin_0")[0]
    rec, meta = hand_state(sim, root, "qb_inbin", stage=2)
    q, res = qs(b, cfg, rec, meta)
    assert q["grasp"] < 0.1 and q["regrasp"] < 0.1  # taking it out again is a regression
    assert b.cache.eval(rec)["subgoal_reached"] and b.cache.eval(rec)["task_success"]
    exs = Labeler(lib, cfg, root).label_state(rec, meta)
    assert exs and all(ex.goal_reached == 1.0 for ex in exs)


def test_recovery_scores_highest_after_slip(env):
    root, cfg, lib, b = env
    sim = _sim()
    info = sim.scene_info()
    i = info.index("mug_0")
    pick(sim, "mug_0")
    st = sim.state()
    v = st.obj_pos[0, info.index("bin_0"), :2] - st.ee_pos[0, :2]
    a = np.zeros((1, 7))
    a[0, :2], a[0, 6] = v / np.linalg.norm(v), -1.0
    for _ in range(8):  # carry fast towards the bin, then slip: the mug flies ahead of the hand
        sim.step(a)
    sim.disturb(Disturbance("slip", "mug_0"), [0])
    hold(sim, -1.0, 15)
    st = sim.state()
    assert not check("holding(any)", st, info)
    assert np.linalg.norm(st.obj_pos[0, i, :2] - st.ee_pos[0, :2]) > 0.04  # not under the hand any more
    rec, meta = hand_state(sim, root, "qc_slip", stage=0, current=("place_in", {"obj": "mug_0", "dest": "bin_0"}),
                           disturbance="slip")
    q, res = qs(b, cfg, rec, meta)
    assert max(q, key=q.get) == "regrasp"
    assert q["regrasp"] > q["place_in"] + 0.3 and q["regrasp"] > q["grasp"] + 0.3
    exs = Labeler(lib, cfg, root).label_state(rec, meta)
    ex = exs[0]
    cur = [o.id for o in ex.options].index(ex.current_option_id)
    assert ex.options[cur].skill == "place_in" and ex.on_track < 0.1  # the running option is off track


def test_formulas():
    from cove.data.config import LabelConfig

    c = LabelConfig()
    sk = ["grasp", "reach_above", "retreat_and_hold", "escalate_replan"]
    assert no_option_value(np.array([0.9, 0.2, 0.9, 0.0]), sk, c) < 0.01
    assert no_option_value(np.array([0.1, 0.05, 0.9, 0.0]), sk, c) > 0.9  # retreat does not count
    assert on_track_value(np.array([0.9, 0.85, 0.2, 0.0]), sk, 0, c) > 0.9
    assert on_track_value(np.array([0.3, 0.9, 0.2, 0.0]), sk, 0, c) < 0.01
    assert np.isnan(on_track_value(np.zeros(4), sk, None, c))
