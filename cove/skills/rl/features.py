"""State -> observation features (torch), shared by the RL env and ``RLSkill``.

One layout for teacher (privileged ``SimState``) and student (``NoisyState`` /
``TorchPerception`` output): only the source of the object poses differs. Positions are in
units of 10 cm; objects are referenced through per-env slots ``obj`` and ``dest``
(dest = -1 -> zeros). Goal-conditioned policies append a one-hot of the skill.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from cove.core.types import ACTION_DIM, NoisyState, SceneInfo, SimState

POS_UNIT = 0.1
BASE_DIM = 3 + 3 + 1 + 2 + 6 + 1 + 3 + 3 + 1 + 3 + 3 + 2 + 1 + 1 + ACTION_DIM  # = 40


@dataclass
class ObsSpec:
    skills: tuple[str, ...]  # one-hot order (len 1 => specialist, no one-hot appended)
    sizes: list[list[float]]  # (M, 3) object extents
    table_z: float
    ws_center: list[float]
    scene: str = "counter"
    obj_names: tuple[str, ...] = ()

    @classmethod
    def from_scene(cls, scene: SceneInfo, skills: tuple[str, ...]) -> "ObsSpec":
        c = [(a + b) / 2 for a, b in zip(scene.workspace_lo, scene.workspace_hi)]
        return cls(tuple(skills), [list(o.size) for o in scene.objects], scene.table_z, c, scene.scene, scene.names)

    @property
    def dim(self) -> int:
        return BASE_DIM + (len(self.skills) if len(self.skills) > 1 else 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def quat_to_mat_t(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def state_to_torch(obs: SimState | NoisyState, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
    d = {"ee_pos": f(obs.ee_pos), "ee_quat": f(obs.ee_quat), "gripper_width": f(obs.gripper_width),
         "obj_pos": f(obs.obj_pos), "obj_quat": f(obs.obj_quat)}
    valid = getattr(obs, "obj_valid", None)
    d["obj_valid"] = (torch.as_tensor(np.asarray(valid), device=device) if valid is not None else
                      torch.ones(d["obj_pos"].shape[:2], dtype=torch.bool, device=device))
    return d


@dataclass
class SlotCtx:
    """Per-env task context (torch, length B)."""

    skill: torch.Tensor  # long, index into spec.skills
    obj: torch.Tensor  # long
    dest: torch.Tensor  # long, -1 = none
    param: torch.Tensor  # float, the skill's float param (0 if none)
    tfrac: torch.Tensor  # float, steps / max_steps
    prev_a: torch.Tensor = field(default=None)  # (B, 7)


def build_features(st: dict[str, torch.Tensor], ctx: SlotCtx, spec: ObsSpec,
                   sizes_t: torch.Tensor | None = None) -> torch.Tensor:
    ee, eq, w = st["ee_pos"], st["ee_quat"], st["gripper_width"]
    P, Q, V = st["obj_pos"], st["obj_quat"], st["obj_valid"]
    B, dev = ee.shape[0], ee.device
    sizes = sizes_t if sizes_t is not None else torch.tensor(spec.sizes, dtype=torch.float32, device=dev)
    ar = torch.arange(B, device=dev)
    has_d = ctx.dest >= 0
    di = ctx.dest.clamp(min=0)
    op, oq = P[ar, ctx.obj], Q[ar, ctx.obj]
    dp = torch.where(has_d[:, None], P[ar, di], op)
    R = quat_to_mat_t(eq)
    rot6 = torch.cat([R[:, :, 0], R[:, :, 1]], -1)
    up = quat_to_mat_t(oq)[:, :, 2]
    tz = spec.table_z
    c = torch.tensor(spec.ws_center, dtype=torch.float32, device=dev)
    zeros3 = torch.zeros(B, 3, device=dev)
    feats = [
        (ee - op) / POS_UNIT,
        torch.where(has_d[:, None], (ee - dp) / POS_UNIT, zeros3),
        ((ee[:, 2] - tz) / POS_UNIT)[:, None],
        (ee[:, :2] - c[:2]) / POS_UNIT,
        rot6,
        (w / 0.08)[:, None],
        torch.where(has_d[:, None], (op - dp) / POS_UNIT, zeros3),
        up,
        ((op[:, 2] - tz) / POS_UNIT)[:, None],
        sizes[ctx.obj] / POS_UNIT,
        torch.where(has_d[:, None], sizes[di] / POS_UNIT, zeros3),
        torch.stack([V[ar, ctx.obj].float(), torch.where(has_d, V[ar, di].float(), torch.ones(B, device=dev))], -1),
        (ctx.param / POS_UNIT)[:, None],
        ctx.tfrac[:, None],
        ctx.prev_a if ctx.prev_a is not None else torch.zeros(B, ACTION_DIM, device=dev),
    ]
    if len(spec.skills) > 1:
        feats.append(torch.nn.functional.one_hot(ctx.skill, len(spec.skills)).float())
    return torch.cat(feats, -1)
