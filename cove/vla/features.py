"""Shared observation definition for the VLA baselines (demo files, dataset conversion, closed loop).

Run-time inputs are the robot's OWN readings + the two head cameras + the task instruction. No object, target or
contact state. ``state`` (17-D) = ee_pos (3, m, env frame) | ee_quat (4, wxyz) | gripper_width (1, m) |
joint_pos (9: 7 arm + 2 fingers). The Arbiter's State line carries ee_pos + gripper width only; the joint encoders
are the robot's own proprioception (non-privileged)."""
from __future__ import annotations

import io
from typing import Sequence

import numpy as np

STATE_DIM = 17
STATE_NAMES = (["ee_x", "ee_y", "ee_z", "q_w", "q_x", "q_y", "q_z", "grip_w"] + [f"j{i}" for i in range(7)]
               + ["finger0", "finger1"])
ACTION_NAMES = ["dx", "dy", "dz", "rx", "ry", "rz", "grip"]
IMAGE_HW = (256, 256)  # = Arbiter input (eval renders 512 and the Arbiter resizes bilinearly to 256)
CAMERAS = ("head_left", "head_right")
TASKS = ("put_mug_in_bin", "stack_blocks", "mug_on_plate", "block_to_shelf")


def state_vector(st, ids: Sequence[int] | None = None) -> np.ndarray:
    """(B, 17) float32 from a SimState (robot fields only)."""
    sel = slice(None) if ids is None else np.asarray(ids)
    return np.concatenate([np.asarray(st.ee_pos)[sel], np.asarray(st.ee_quat)[sel],
                           np.asarray(st.gripper_width)[sel][:, None], np.asarray(st.joint_pos)[sel]],
                          axis=1).astype(np.float32)


def resize(im: np.ndarray, hw: tuple[int, int] = IMAGE_HW) -> np.ndarray:
    """Same bilinear PIL resize as the Arbiter's prompt pipeline (cove.arbiter.prompt.resize_uint8)."""
    im = np.asarray(im)
    if im.shape[:2] == tuple(hw):
        return im.astype(np.uint8)
    from PIL import Image

    return np.asarray(Image.fromarray(im.astype(np.uint8)).resize((hw[1], hw[0]), Image.BILINEAR))


def jpeg_bytes(im: np.ndarray, quality: int = 95) -> bytes:
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(np.asarray(im, np.uint8)).save(b, format="JPEG", quality=quality)
    return b.getvalue()


def jpeg_decode(b: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def jpeg_roundtrip(im: np.ndarray, quality: int = 95) -> np.ndarray:
    """Run-time option: the demos store JPEG q95, so the policy can see the same compression at run time."""
    return jpeg_decode(jpeg_bytes(im, quality))


def pack(blobs: Sequence[bytes]) -> tuple[np.ndarray, np.ndarray]:
    """bytes list -> (uint8 buffer, int64 offsets (n+1,))."""
    off = np.zeros(len(blobs) + 1, np.int64)
    off[1:] = np.cumsum([len(b) for b in blobs])
    return np.frombuffer(b"".join(blobs), np.uint8).copy(), off


def unpack(buf: np.ndarray, off: np.ndarray, i: int) -> bytes:
    return buf[off[i]:off[i + 1]].tobytes()
