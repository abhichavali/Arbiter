from __future__ import annotations

import numpy as np

from cove.envs.mock import MockSim
from cove.envs.perception import PerceptionConfig, PerceptionModel


def _run(sim, pm, T, rng):
    out = []
    for _ in range(T):
        sim.step(rng.uniform(-1, 1, (sim.num_envs, 7)) * 0.3)
        out.append(pm.observe(sim.state()))
    return out


def test_shapes_and_noise_level():
    sim = MockSim(4)
    pm = PerceptionModel(4, sim.M, PerceptionConfig(latency_steps=0, drop_prob=0, outlier_prob=0), seeds=range(4))
    obs = pm.observe(sim.state())
    assert obs.obj_pos.shape == (4, sim.M, 3) and obs.obj_valid.all()
    errs = []
    for _ in range(200):
        obs = pm.observe(sim.state())
        errs.append(obs.obj_pos - sim.state().obj_pos)
    errs = np.array(errs)
    assert 0.003 < errs.std() < 0.03  # noise + bias
    assert np.abs(errs.mean(0)).max() > 0.001  # bias drifts slowly => non-zero time mean
    np.testing.assert_allclose(obs.gripper_width, sim.state().gripper_width)


def test_latency():
    sim = MockSim(1)
    cfg = PerceptionConfig(latency_steps=3, pos_noise_std=0, bias_std=0, rot_noise_std=0, drop_prob=0,
                           outlier_prob=0)
    pm = PerceptionModel(1, sim.M, cfg)
    hist, obs = [], []
    for t in range(10):
        sim._s["obj_pos"][0, 3, 0] = 0.4 + 0.01 * t  # privileged write for the test
        hist.append(sim.state().obj_pos[0, 3, 0])
        obs.append(pm.observe(sim.state()).obj_pos[0, 3, 0])
    np.testing.assert_allclose(obs[3:], hist[:-3])
    np.testing.assert_allclose(obs[:3], hist[0])  # buffer is pre-filled on the first call


def test_dropouts_hold_last_and_outliers():
    sim = MockSim(2)
    cfg = PerceptionConfig(drop_prob=0.2, outlier_prob=0.05, outlier_std=0.5)
    pm = PerceptionModel(2, sim.M, cfg)
    prev = pm.observe(sim.state())
    n_drop, big = 0, 0
    for _ in range(200):
        o = pm.observe(sim.state())
        held = ~o.obj_valid
        np.testing.assert_array_equal(o.obj_pos[held], prev.obj_pos[held])
        n_drop += held.sum()
        big += (np.abs(o.obj_pos - sim.state().obj_pos) > 0.2).any(-1).sum()
        prev = o
    assert n_drop > 50 and big > 10


def test_state_roundtrip_deterministic():
    sim = MockSim(3)
    pm = PerceptionModel(3, sim.M, seeds=[0, 1, 2])
    rng = np.random.default_rng(0)
    _run(sim, pm, 10, rng)
    ss, ps = sim.snapshot(1), pm.get_state(1)
    acts = rng.uniform(-1, 1, (20, 3, 7)) * 0.3
    acts[:, :] = acts[:, [1]]
    ref = []
    for a in acts:
        sim.step(a)
        ref.append(pm.observe(sim.state()).obj_pos[1].copy())
    sim.restore(ss, [0, 2])
    pm.set_state(ps, [0, 2])
    for t, a in enumerate(acts):
        sim.step(a)
        o = pm.observe(sim.state())
        np.testing.assert_array_equal(o.obj_pos[0], ref[t])
        np.testing.assert_array_equal(o.obj_pos[2], ref[t])
