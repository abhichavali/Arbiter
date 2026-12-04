"""v4b: proprioception for the Arbiter (the robot's OWN readings only).

``franka_tcp(joint_pos, root_pose)`` re-derives the TCP position the Isaac backend reports as
``ee_pos`` (panda_hand + 0.107 m along hand z, env-local) from stored joint angles, so that
training examples can be regenerated from stored snapshots. At deploy the loop reads
``ee_pos`` / ``gripper_width`` straight from the (noisy) robot state; nothing about objects,
targets or contacts is ever included.

``proprio_text`` renders a short, coarse history (oldest first, the last entries matching the
image instants) as a few dozen tokens, e.g.
``robot: t-6 w4.0 ee(52,-3,101); t-3 w4.0 ee(52,-3,99); now w1.2 ee(52,-3,97) cmd=close``
(w = finger width in cm, ee = TCP xyz in cm).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

# Franka Panda modified DH (Craig): (a, d, alpha) per joint, then the flange (d = 0.107)
_DH = ((0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2), (0.0, 0.316, np.pi / 2), (0.0825, 0.0, np.pi / 2),
       (-0.0825, 0.384, -np.pi / 2), (0.0, 0.0, np.pi / 2), (0.088, 0.0, np.pi / 2))
_FLANGE_D = 0.107
_TCP_OFF = 0.107


def _mdh(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])


def _quat_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def franka_tcp(joint_pos: np.ndarray, root_pose: np.ndarray) -> np.ndarray:
    """TCP position (3,) in the frame of ``root_pose`` (pos xyz + quat wxyz) from 7 arm joints."""
    T = np.eye(4)
    for (a, d, al), th in zip(_DH, np.asarray(joint_pos, float)[:7]):
        T = T @ _mdh(a, d, al, th)
    T = T @ _mdh(0.0, _FLANGE_D, 0.0, 0.0)
    p_base = T[:3, 3] + _TCP_OFF * T[:3, 2]
    rp = np.asarray(root_pose, float)
    return rp[:3] + _quat_mat(rp[3:7]) @ p_base


def proprio_text(widths: Sequence[float], ee: Sequence[Sequence[float]], lags: Sequence[int],
                 cmd_closed: bool | None = None, rng: np.random.Generator | None = None,
                 width_noise_m: float = 0.002, pos_noise_m: float = 0.005) -> str:
    """Coarse text history. ``lags`` are control ticks before now (0 = now), oldest first."""
    parts = []
    for w, p, lag in zip(widths, ee, lags):
        w, p = float(w), np.asarray(p, float)
        if rng is not None:
            w = w + rng.normal(0, width_noise_m)
            p = p + rng.normal(0, pos_noise_m, 3)
        tag = "now" if lag == 0 else f"t-{int(lag)}"
        parts.append(f"{tag} w{max(0.0, w) * 100:.1f} ee({p[0] * 100:.0f},{p[1] * 100:.0f},{p[2] * 100:.0f})")
    s = "robot: " + "; ".join(parts)
    if cmd_closed is not None:
        s += " cmd=" + ("close" if cmd_closed else "open")
    return s
