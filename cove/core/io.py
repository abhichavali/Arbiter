"""Serialization: Snapshot / Frames stacks <-> compressed npz, dataclasses <-> JSON.

JSON encodes numpy arrays as ``{"__ndarray__": [...], "dtype": ..., "shape": [...]}``
so they round-trip exactly; numpy scalars become Python scalars; nested
dataclasses are rebuilt from type hints (``from_dict``).
"""
from __future__ import annotations

import dataclasses
import json
import types
import typing
from pathlib import Path
from typing import Any, Sequence, TypeVar

import numpy as np

from cove.core.types import Frames, Snapshot

T = TypeVar("T")


# ------------------------------------------------------------------ npz
def save_snapshot(path: str | Path, snap: Snapshot) -> None:
    arrays = {f"payload/{k}": np.asarray(v) for k, v in snap.payload.items()}
    header = {"backend": snap.backend, "scene": snap.scene, "step": int(snap.step), "meta": to_jsonable(snap.meta)}
    np.savez_compressed(path, __header__=np.array(json.dumps(header)), **arrays)


def load_snapshot(path: str | Path) -> Snapshot:
    with np.load(path, allow_pickle=False) as z:
        h = json.loads(str(z["__header__"]))
        payload = {k[len("payload/"):]: z[k] for k in z.files if k.startswith("payload/")}
    return Snapshot(h["backend"], h["scene"], payload, h["step"], _decode(h["meta"]))


def save_frames(path: str | Path, frames: Frames | Sequence[Frames]) -> None:
    """Save one Frames or a time-ordered list; arrays are stacked to (T, B, H, W, 3)."""
    seq = [frames] if isinstance(frames, Frames) else list(frames)
    out = {"head_left": np.stack([f.head_left for f in seq]), "head_right": np.stack([f.head_right for f in seq])}
    if all(f.wrist is not None for f in seq):
        out["wrist"] = np.stack([f.wrist for f in seq])
    if all(f.step is not None for f in seq):
        out["step"] = np.stack([f.step for f in seq])
    np.savez_compressed(path, **out)


def load_frames(path: str | Path) -> list[Frames]:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    return [Frames(d["head_left"][t], d["head_right"][t],
                   d["wrist"][t] if "wrist" in d else None, d["step"][t] if "step" in d else None)
            for t in range(len(d["head_left"]))]


# ----------------------------------------------------------------- JSON
def to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": obj.tolist(), "dtype": str(obj.dtype), "shape": list(obj.shape)}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def _decode(obj: Any) -> Any:
    if isinstance(obj, dict):
        if "__ndarray__" in obj:
            return np.array(obj["__ndarray__"], dtype=obj["dtype"]).reshape(obj["shape"])
        return {k: _decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode(v) for v in obj]
    return obj


def _build(tp: Any, value: Any) -> Any:
    if value is None:
        return None
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if dataclasses.is_dataclass(tp):
        return from_dict(tp, value)
    if origin in (list, Sequence) and args:
        return [_build(args[0], v) for v in value]
    if origin is tuple and args:
        return tuple(_build(args[0], v) for v in value) if args[-1] is Ellipsis else \
            tuple(_build(a, v) for a, v in zip(args, value))
    if origin in (typing.Union, types.UnionType):
        for a in args:
            if a is not type(None) and dataclasses.is_dataclass(a):
                return from_dict(a, value)
        return value
    if tp is np.ndarray and not isinstance(value, np.ndarray):
        return np.asarray(value)
    return value


def from_dict(cls: type[T], d: dict[str, Any]) -> T:
    """Rebuild a dataclass (recursively) from ``to_jsonable`` output."""
    d = _decode(d)
    hints = typing.get_type_hints(cls)
    return cls(**{f.name: _build(hints[f.name], d[f.name]) for f in dataclasses.fields(cls) if f.name in d})


def dumps(obj: Any, **kw) -> str:
    return json.dumps(to_jsonable(obj), **kw)


def loads(s: str, cls: type[T]) -> T:
    return from_dict(cls, json.loads(s))


def save_json(path: str | Path, obj: Any) -> None:
    Path(path).write_text(dumps(obj, indent=1))


def load_json(path: str | Path, cls: type[T]) -> T:
    return loads(Path(path).read_text(), cls)
