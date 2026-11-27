"""Post-hoc image corruptions on uint8 RGB frames, severity 1-5.

Each function maps (..., H, W, 3) uint8 -> same shape uint8. ``corrupt`` applies
one corruption with identical parameters to every image in a ``Frames``
(both eyes, wrist if present), so stereo stays consistent.
"""
from __future__ import annotations

import io
from dataclasses import replace

import numpy as np
from PIL import Image
from scipy import ndimage

from cove.core.types import Frames

KINDS = ("defocus", "low_res", "motion_blur", "noise", "jpeg")


def _per_image(x: np.ndarray, fn) -> np.ndarray:
    flat = x.reshape((-1,) + x.shape[-3:])
    return np.stack([fn(im) for im in flat]).reshape(x.shape)


def _convolve(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    k = k / k.sum()
    return _per_image(x, lambda im: np.clip(ndimage.convolve(im.astype(np.float32), k[..., None], mode="nearest"),
                                            0, 255).round().astype(np.uint8))


def defocus(x: np.ndarray, severity: int, rng: np.random.Generator | None = None) -> np.ndarray:
    r = [1.0, 1.5, 2.0, 3.0, 4.0][severity - 1] * x.shape[-2] / 128  # radius scales with width
    n = int(np.ceil(r))
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    return _convolve(x, (xx ** 2 + yy ** 2 <= r * r + 0.25).astype(np.float32))


def low_res(x: np.ndarray, severity: int, rng: np.random.Generator | None = None) -> np.ndarray:
    f = [1.5, 2.0, 3.0, 4.0, 6.0][severity - 1]
    H, W = x.shape[-3:-1]
    small = (max(1, int(W / f)), max(1, int(H / f)))
    return _per_image(x, lambda im: np.asarray(
        Image.fromarray(im).resize(small, Image.BILINEAR).resize((W, H), Image.BILINEAR)))


def motion_blur(x: np.ndarray, severity: int, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    length = [3, 5, 7, 10, 14][severity - 1] * x.shape[-2] / 128
    n = max(1, int(np.ceil(length / 2)))
    ang = rng.uniform(0, np.pi)
    k = np.zeros((2 * n + 1, 2 * n + 1), dtype=np.float32)
    for t in np.linspace(-length / 2, length / 2, 4 * n + 1):
        k[int(round(n + t * np.sin(ang))), int(round(n + t * np.cos(ang)))] = 1.0
    return _convolve(x, k)


def noise(x: np.ndarray, severity: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Shot (signal-dependent) + read (Gaussian) sensor noise."""
    rng = rng or np.random.default_rng(0)
    read = [4, 8, 12, 18, 26][severity - 1]
    shot = [0.5, 1.0, 1.5, 2.0, 3.0][severity - 1]
    xf = x.astype(np.float32)
    y = xf + rng.standard_normal(x.shape).astype(np.float32) * (read + shot * np.sqrt(xf))
    return np.clip(y, 0, 255).round().astype(np.uint8)


def jpeg(x: np.ndarray, severity: int, rng: np.random.Generator | None = None) -> np.ndarray:
    q = [60, 40, 25, 15, 8][severity - 1]

    def enc(im: np.ndarray) -> np.ndarray:
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"))
    return _per_image(x, enc)


_FNS = {"defocus": defocus, "low_res": low_res, "motion_blur": motion_blur, "noise": noise, "jpeg": jpeg}


def corrupt_array(x: np.ndarray, kind: str, severity: int, seed: int = 0) -> np.ndarray:
    if not 1 <= severity <= 5:
        raise ValueError(f"severity must be 1-5, got {severity}")
    if x.dtype != np.uint8:
        raise TypeError("expected uint8 images")
    return _FNS[kind](x, severity, np.random.default_rng(seed))


def corrupt(frames: Frames, kind: str, severity: int, seed: int = 0) -> Frames:
    """Apply one corruption (same parameters) to every image in ``frames``."""
    f = lambda x: None if x is None else corrupt_array(x, kind, severity, seed)  # noqa: E731
    return replace(frames, head_left=f(frames.head_left), head_right=f(frames.head_right), wrist=f(frames.wrist))


def random_corruption(frames: Frames, seed: int, kinds: tuple[str, ...] = KINDS,
                      severities: tuple[int, ...] = (1, 2, 3, 4, 5)) -> tuple[Frames, str, int]:
    """Seeded random (kind, severity); returns (corrupted frames, kind, severity)."""
    rng = np.random.default_rng(seed)
    kind, sev = kinds[rng.integers(len(kinds))], int(severities[rng.integers(len(severities))])
    return corrupt(frames, kind, sev, seed=int(rng.integers(2**31))), kind, sev
