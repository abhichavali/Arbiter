"""Paid live test. Deselected by default; run with: pytest -m api tests/test_planner_live.py -s"""
import os

import numpy as np
import pytest

from cove.core.types import Frames
from cove.planner import BudgetConfig, BudgetLedger, PlannerConfig, PlanRequest, SonnetPlanner
from planner_fixtures import GOAL, SKILLS, VOCAB


def synthetic_frames() -> Frames:
    img = np.full((1, 480, 640, 3), 200, np.uint8)
    img[:, 300:480] = (120, 90, 60)  # table
    img[:, 230:330, 250:330] = (200, 30, 30)  # "mug"
    img[:, 260:330, 420:560] = (60, 60, 60)  # "bin"
    right = np.roll(img, -12, axis=2)  # small stereo disparity
    return Frames(head_left=img, head_right=right)


@pytest.mark.api
def test_live_sonnet_two_frames():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    planner = SonnetPlanner(SKILLS, PlannerConfig.from_yaml(), BudgetLedger(BudgetConfig.from_yaml()))
    planner.reset(GOAL, VOCAB)
    prev = None
    for i in range(2):  # second call should read the cached prefix
        os_ = planner.plan(PlanRequest(synthetic_frames(), step=i * 75, previous=prev))
        m = os_.planner_meta
        print(f"\ncall {i}: valid={m.get('valid')} latency={m['latency_s']:.2f}s usd=${m['usd']:.5f} "
              f"in={m['input_tokens']} cache_read={m['cache_read_input_tokens']} "
              f"cache_write={m['cache_creation_input_tokens']} out={m['output_tokens']} "
              f"n_opts={len(os_.options)} mix=({m.get('n_progress')},{m.get('n_recovery')}) "
              f"subgoal={os_.subgoal!r} fallback={m.get('fallback_reason')}")
        prev = os_
    assert prev is not None and len(prev.options) >= 2
