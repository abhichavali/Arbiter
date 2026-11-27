"""Vectorized torch perception noise for RL training (same parameters/semantics as
``cove.envs.perception.PerceptionModel``: latency ring buffer, OU drifting bias, white noise,
pose outliers, bursty dropped readings with hold-last). Not bit-identical to the numpy model
(one batched generator instead of per-env streams) - training only; evaluation uses the
numpy model. The numpy model loops over envs in Python, too slow at thousands of envs."""
from __future__ import annotations

import math

import torch

from cove.envs.perception import PerceptionConfig


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _quat_from_rotvec(v: torch.Tensor) -> torch.Tensor:
    ang = v.norm(dim=-1, keepdim=True)
    k = torch.where(ang > 1e-9, torch.sin(0.5 * ang) / ang.clamp(min=1e-9), torch.full_like(ang, 0.5))
    return torch.cat([torch.cos(0.5 * ang), k * v], -1)


class TorchPerception:
    def __init__(self, num_envs: int, num_objects: int, cfg: PerceptionConfig | None = None,
                 device: str | torch.device = "cpu", seed: int = 0, scale: float = 1.0):
        self.cfg = cfg or PerceptionConfig()
        self.B, self.M, self.dev = num_envs, num_objects, device
        self.L = self.cfg.latency_steps + 1
        self.scale = scale  # curriculum knob: multiplies all noise magnitudes / probabilities
        self.g = torch.Generator(device=device).manual_seed(seed)
        B, M, L = num_envs, num_objects, self.L
        self.buf_p = torch.zeros(B, L, M, 3, device=device)
        self.buf_q = torch.zeros(B, L, M, 4, device=device)
        self.ptr = 0
        self.bias = torch.zeros(B, M, 3, device=device)
        self.last_p = torch.zeros(B, M, 3, device=device)
        self.last_q = torch.zeros(B, M, 4, device=device)
        self.dropped = torch.zeros(B, M, dtype=torch.bool, device=device)
        self.fresh = torch.ones(B, dtype=torch.bool, device=device)

    def _n(self, *shape) -> torch.Tensor:
        return torch.randn(*shape, generator=self.g, device=self.dev)

    def _u(self, *shape) -> torch.Tensor:
        return torch.rand(*shape, generator=self.g, device=self.dev)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.fresh[env_ids] = True
        self.dropped[env_ids] = False
        self.bias[env_ids] = self._n(len(env_ids), self.M, 3) * self.cfg.bias_std * self.scale

    def observe(self, st: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        c, s = self.cfg, self.scale
        P, Q = st["obj_pos"], st["obj_quat"]
        f = self.fresh
        if f.any():
            self.buf_p[f] = P[f][:, None]
            self.buf_q[f] = Q[f][:, None]
            self.last_p[f], self.last_q[f] = P[f], Q[f]
        self.buf_p[:, self.ptr], self.buf_q[:, self.ptr] = P, Q
        self.ptr = (self.ptr + 1) % self.L
        dp, dq = self.buf_p[:, self.ptr], self.buf_q[:, self.ptr]
        a = c.dt / c.bias_tau
        self.bias = self.bias * (1 - a) + c.bias_std * s * math.sqrt(2 * a) * self._n(self.B, self.M, 3)
        pos = dp + self.bias + c.pos_noise_std * s * self._n(self.B, self.M, 3)
        out = self._u(self.B, self.M) < c.outlier_prob * s
        pos = torch.where(out[..., None], pos + c.outlier_std * self._n(self.B, self.M, 3), pos)
        quat = _quat_mul(_quat_from_rotvec(c.rot_noise_std * s * self._n(self.B, self.M, 3)), dq)
        quat = quat / quat.norm(dim=-1, keepdim=True)
        u = self._u(self.B, self.M)
        drop = torch.where(self.dropped, u < c.drop_stay_prob, u < c.drop_prob * s) & ~f[:, None]
        self.dropped = drop
        self.last_p = torch.where(drop[..., None], self.last_p, pos)
        self.last_q = torch.where(drop[..., None], self.last_q, quat)
        self.fresh[:] = False
        return {"ee_pos": st["ee_pos"] + c.proprio_noise_std * s * self._n(self.B, 3), "ee_quat": st["ee_quat"],
                "gripper_width": st["gripper_width"], "obj_pos": self.last_p.clone(), "obj_quat": self.last_q.clone(),
                "obj_valid": ~drop}
