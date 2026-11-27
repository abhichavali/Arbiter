from __future__ import annotations

import numpy as np
import pytest

from cove.envs.corruptions import KINDS, corrupt, corrupt_array, random_corruption
from cove.envs.mock import MockSim, RenderConfig


@pytest.fixture(scope="module")
def frames():
    return MockSim(2, render_cfg=RenderConfig(96, 128)).render()


@pytest.mark.parametrize("kind", KINDS)
def test_each_corruption_monotone_in_severity(frames, kind):
    x = frames.head_left
    errs = []
    for sev in (1, 3, 5):
        y = corrupt_array(x, kind, sev, seed=0)
        assert y.shape == x.shape and y.dtype == np.uint8
        errs.append(np.abs(y.astype(float) - x).mean())
    assert 0 < errs[0] <= errs[1] <= errs[2], errs


def test_corrupt_frames_is_seeded_and_stereo_consistent(frames):
    a = corrupt(frames, "motion_blur", 4, seed=1)
    b = corrupt(frames, "motion_blur", 4, seed=1)
    np.testing.assert_array_equal(a.head_left, b.head_left)
    assert a.head_right.shape == frames.head_right.shape and a.wrist is None
    np.testing.assert_array_equal(a.step, frames.step)


def test_random_corruption(frames):
    out = {random_corruption(frames, s)[1:] for s in range(30)}
    assert len({k for k, _ in out}) == len(KINDS)
    f1, k1, s1 = random_corruption(frames, 7)
    f2, k2, s2 = random_corruption(frames, 7)
    assert (k1, s1) == (k2, s2) and np.array_equal(f1.head_left, f2.head_left)
    with pytest.raises(ValueError):
        corrupt_array(frames.head_left, "jpeg", 6)
