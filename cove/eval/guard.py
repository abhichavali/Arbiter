"""Invariant guard: Layers 1-2 see only egocentric Frames + text.

``assert_non_privileged(obj)`` walks an ArbiterInput / PlanRequest (dataclasses, lists,
dicts, tuples) and raises :class:`PrivilegedLeak` if it finds privileged simulator objects
(``SimState``, ``NoisyState``, ``Snapshot``, ``SceneInfo``, a ``SimBackend``), or numpy arrays
anywhere other than inside ``Frames`` (images / frame steps). The eval loop calls it before
every planner and Arbiter call of a non-privileged method.
"""
from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from cove.core.types import Frames, NoisyState, SceneInfo, SimBackend, SimState, Snapshot

FORBIDDEN = (SimState, NoisyState, Snapshot, SceneInfo)


class PrivilegedLeak(AssertionError):
    pass


def assert_non_privileged(obj: Any, path: str = "input", _depth: int = 0) -> None:
    if _depth > 12:
        return
    if isinstance(obj, FORBIDDEN):
        raise PrivilegedLeak(f"{path}: privileged {type(obj).__name__} reached a Layer 1-2 input")
    if isinstance(obj, Frames):
        for k in ("head_left", "head_right", "wrist"):
            v = getattr(obj, k)
            if v is not None and (not isinstance(v, np.ndarray) or v.dtype != np.uint8 or v.ndim != 4):
                raise PrivilegedLeak(f"{path}.{k}: frames must be uint8 (B,H,W,3) images")
        return
    if isinstance(obj, (str, int, float, bool, type(None), np.floating, np.integer, np.bool_)):
        return
    if isinstance(obj, np.ndarray):
        raise PrivilegedLeak(f"{path}: numpy array {obj.shape} outside Frames (possible state leak)")
    if not isinstance(obj, type) and isinstance(obj, SimBackend) and hasattr(obj, "snapshot"):
        raise PrivilegedLeak(f"{path}: simulator handle reached a Layer 1-2 input")
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            assert_non_privileged(getattr(obj, f.name), f"{path}.{f.name}", _depth + 1)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_non_privileged(v, f"{path}[{k!r}]", _depth + 1)
        return
    if isinstance(obj, (list, tuple, set)):
        for i, v in enumerate(obj):
            assert_non_privileged(v, f"{path}[{i}]", _depth + 1)
        return
    raise PrivilegedLeak(f"{path}: unexpected {type(obj).__name__} in a Layer 1-2 input")
