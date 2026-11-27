"""Small batched geometry helpers (quaternions wxyz, oriented boxes). Pure numpy."""
from __future__ import annotations

import numpy as np


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_normalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_from_axis_angle(axis: np.ndarray, angle: np.ndarray | float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    half = 0.5 * np.asarray(angle, dtype=float)[..., None]
    n = np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = axis / np.where(n > 0, n, 1.0)
    return np.concatenate([np.cos(half), np.sin(half) * axis], axis=-1)


def quat_from_rotvec(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    ang = np.linalg.norm(v, axis=-1)
    safe = np.where(ang > 1e-12, ang, 1.0)
    s = np.where(ang > 1e-12, np.sin(0.5 * ang) / safe, 0.5)
    return np.concatenate([np.cos(0.5 * ang)[..., None], s[..., None] * v], axis=-1)


def quat_from_yaw(yaw: np.ndarray | float) -> np.ndarray:
    yaw = np.asarray(yaw, dtype=float)
    return quat_from_axis_angle(np.broadcast_to([0.0, 0.0, 1.0], yaw.shape + (3,)), yaw)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(np.asarray(q, dtype=float), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], axis=-2)


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j->...i", quat_to_mat(q), v)


def aabb_half(size: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """World-axis-aligned half extents of an oriented box. size (...,3) full extents."""
    return np.einsum("...ij,...j->...i", np.abs(quat_to_mat(quat)), 0.5 * np.asarray(size, dtype=float))


def up_alignment(quat: np.ndarray) -> np.ndarray:
    """World-z component of the body z axis: 1 upright, 0 on its side, -1 upside down."""
    w, x, y, z = np.moveaxis(np.asarray(quat, dtype=float), -1, 0)
    return 1 - 2 * (x * x + y * y)


def grasp_width(size: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """Finger opening needed for a top-down grasp: the smallest extent along a
    roughly horizontal body axis (gripper yaw is assumed to align)."""
    R = quat_to_mat(quat)
    horiz = np.abs(R[..., 2, :]) < 0.7  # body axes (columns) that lie roughly horizontal
    size = np.broadcast_to(np.asarray(size, dtype=float), horiz.shape)
    return np.where(horiz, size, np.inf).min(axis=-1)
