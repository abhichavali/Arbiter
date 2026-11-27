"""Perception noise model: SimState -> NoisyState (what Layer-3 students see).

Per object, per env: latency (ring buffer of ``latency_steps``), slowly drifting
bias (Ornstein-Uhlenbeck), white Gaussian noise, occasional pose outliers, and
dropped readings (bursty; the last valid estimate is held and ``obj_valid`` is
False). Proprioception gets only tiny noise. Call ``observe`` once per control
step. All randomness is per-env seeded; ``get_state``/``set_state`` let the
model be snapshotted together with the simulator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from cove.core.geometry import quat_from_rotvec, quat_mul, quat_normalize
from cove.core.types import CONTROL_DT, NoisyState, SimState
from cove.envs._rng import rng_from_array, rng_to_array


@dataclass
class PerceptionConfig:
    pos_noise_std: float = 0.004  # m, white
    rot_noise_std: float = 0.03  # rad, white
    bias_std: float = 0.008  # m, stationary std of the OU bias
    bias_tau: float = 3.0  # s, OU correlation time
    latency_steps: int = 3  # control steps of delay (0 = none)
    drop_prob: float = 0.02  # per step, start of a dropout
    drop_stay_prob: float = 0.7  # per step, dropout continues
    outlier_prob: float = 0.005  # per step and object
    outlier_std: float = 0.10  # m
    proprio_noise_std: float = 0.0005  # m, on ee_pos
    dt: float = CONTROL_DT


_KEYS = ("buf_pos", "buf_quat", "ptr", "bias", "last_pos", "last_quat", "dropped", "fresh")


class PerceptionModel:
    def __init__(self, num_envs: int, num_objects: int, cfg: PerceptionConfig | None = None,
                 seeds: Sequence[int] | None = None):
        self.cfg = cfg or PerceptionConfig()
        B, M, L = num_envs, num_objects, self.cfg.latency_steps + 1
        self.num_envs, self.num_objects = B, M
        self._s = {
            "buf_pos": np.zeros((B, L, M, 3)), "buf_quat": np.zeros((B, L, M, 4)),
            "ptr": np.zeros(B, dtype=np.int64), "bias": np.zeros((B, M, 3)),
            "last_pos": np.zeros((B, M, 3)), "last_quat": np.tile([1.0, 0, 0, 0], (B, M, 1)),
            "dropped": np.zeros((B, M), dtype=bool), "fresh": np.ones(B, dtype=bool),
        }
        self._rngs = [np.random.default_rng(0) for _ in range(B)]
        self.reset(list(range(B)) if seeds is None else seeds)

    def reset(self, seeds: Sequence[int], env_ids: Sequence[int] | None = None) -> None:
        ids = list(range(self.num_envs)) if env_ids is None else [int(e) for e in env_ids]
        for seed, e in zip(seeds, ids):
            self._rngs[e] = np.random.default_rng([int(seed), 2])  # distinct from the sim's stream
            self._s["bias"][e] = self._rngs[e].normal(0.0, self.cfg.bias_std, (self.num_objects, 3))
            self._s["dropped"][e], self._s["fresh"][e], self._s["ptr"][e] = False, True, 0

    def observe(self, state: SimState) -> NoisyState:
        c, s = self.cfg, self._s
        B, M, L = self.num_envs, self.num_objects, c.latency_steps + 1
        fresh = s["fresh"].copy()
        s["buf_pos"][fresh] = state.obj_pos[fresh][:, None]  # first call: fill the whole delay line
        s["buf_quat"][fresh] = state.obj_quat[fresh][:, None]
        s["fresh"][:] = False
        b = np.arange(B)
        s["buf_pos"][b, s["ptr"]] = state.obj_pos
        s["buf_quat"][b, s["ptr"]] = state.obj_quat
        s["ptr"] = (s["ptr"] + 1) % L
        delayed_pos, delayed_quat = s["buf_pos"][b, s["ptr"]], s["buf_quat"][b, s["ptr"]]  # oldest slot

        # one draw per env per step, so streams depend only on the env's own history
        z = np.stack([r.standard_normal((M, 12)) for r in self._rngs])  # (B, M, 12)
        u = np.stack([r.random((M, 2)) for r in self._rngs])  # (B, M, 2)
        p_ee = np.stack([r.standard_normal(3) for r in self._rngs])  # (B, 3)
        a = c.dt / c.bias_tau
        s["bias"] = s["bias"] * (1 - a) + c.bias_std * np.sqrt(2 * a) * z[..., 0:3]
        pos = delayed_pos + s["bias"] + c.pos_noise_std * z[..., 3:6]
        pos = np.where((u[..., 0] < c.outlier_prob)[..., None], pos + c.outlier_std * z[..., 9:12], pos)
        quat = quat_normalize(quat_mul(quat_from_rotvec(c.rot_noise_std * z[..., 6:9]), delayed_quat))
        drop = np.where(s["dropped"], u[..., 1] < c.drop_stay_prob, u[..., 1] < c.drop_prob) & ~fresh[:, None]
        s["dropped"] = drop
        s["last_pos"] = np.where(drop[..., None], s["last_pos"], pos)
        s["last_quat"] = np.where(drop[..., None], s["last_quat"], quat)
        return NoisyState(
            ee_pos=state.ee_pos + c.proprio_noise_std * p_ee, ee_quat=state.ee_quat.copy(),
            gripper_width=state.gripper_width.copy(), joint_pos=state.joint_pos.copy(),
            obj_pos=s["last_pos"].copy(), obj_quat=s["last_quat"].copy(), obj_valid=~drop,
            step=state.step.copy())

    def get_state(self, env_id: int) -> dict[str, np.ndarray]:
        d = {k: v[env_id].copy() for k, v in self._s.items()}
        d["rng"] = rng_to_array(self._rngs[env_id])
        return d

    def set_state(self, d: dict[str, np.ndarray], env_ids: Sequence[int]) -> None:
        for e in env_ids:
            for k in _KEYS:
                self._s[k][int(e)] = d[k]
            self._rngs[int(e)] = rng_from_array(d["rng"])
