"""LabelConfig.no_progress_success_credit: a rollout with no task progress (chunk or follow-up) loses its
success-term credit; default 1.0 leaves the old formula unchanged."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from cove.core.types import BranchResult
from cove.data.config import LabelConfig
from cove.data.label import rollout_values


def _br(success, dh, dc, steps=120, n_stages=2):
    n = len(success)
    return BranchResult("s", "regrasp", 1, {"obj": "mug_0"}, n, np.asarray(success, bool), np.zeros(n, bool),
                        np.full(n, steps), np.asarray(dh, float), [""] * n,
                        {"n_stages": n_stages, "chunk_progress": list(dc), "t_end": [steps] * n})


def test_default_off_is_old_formula():
    cfg = LabelConfig()
    assert cfg.no_progress_success_credit == 1.0
    v = rollout_values(_br([1, 1], dh=[0.0, 0.0], dc=[0.0, 0.0]), cfg)
    assert np.allclose(v, cfg.w_success)  # success-only credit (0.3) under the old formula


def test_no_progress_rollout_loses_success_credit():
    cfg = dataclasses.replace(LabelConfig(), no_progress_success_credit=0.0)
    # regrasp loop / grasp of a tipped mug under the round-2 checkpoint: done_when held, task did not move
    assert np.allclose(rollout_values(_br([1, 1], dh=[0.0, 0.0], dc=[0.0, 0.0]), cfg), 0.0)


@pytest.mark.parametrize("dc,dh", [(0.5, 0.5), (0.0, 0.5), (0.5, 0.0)])
def test_progress_rollouts_unchanged(dc, dh):
    old, new = LabelConfig(), dataclasses.replace(LabelConfig(), no_progress_success_credit=0.0)
    br = _br([1], dh=[dh], dc=[dc])
    assert np.allclose(rollout_values(br, old), rollout_values(br, new))  # e.g. upright then a follow-up grasp


def test_partial_credit_and_mixed_rollouts():
    cfg = dataclasses.replace(LabelConfig(), no_progress_success_credit=0.5)
    v = rollout_values(_br([1, 1], dh=[0.0, 0.5], dc=[0.0, 0.5]), cfg)
    assert np.isclose(v[0], 0.5 * cfg.w_success) and v[1] > 0.9 * cfg.w_success
