"""Backend glue: build a ``SimBackend`` by name, perception model, per-rollout snapshot noise.

Everything else in cove/data talks only to the ``SimBackend`` protocol.
"""
from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np

from cove.core.types import SimBackend, Snapshot
from cove.envs._rng import rng_to_array
from cove.envs.perception import PerceptionModel


def make_sim(backend: str, num_envs: int, scene: str = "counter", render_hw: tuple[int, int] | None = None,
             seeds: Sequence[int] | None = None, **kw: Any) -> SimBackend:
    if backend == "mock":
        from cove.envs.mock import MockSim, RenderConfig

        rc = RenderConfig(*render_hw) if render_hw else None
        return MockSim(num_envs, scene=scene, render_cfg=rc, seeds=seeds, **kw)
    if backend == "isaac":  # remote GPU only
        from cove.envs.isaac import IsaacSim
        from cove.envs.scenes import get_scene

        if render_hw and "camera" not in kw and kw.get("cameras", True):
            # Render at the resolution actually consumed (Arbiter: 256x256), not the 640x480 default.
            import dataclasses as _dc

            from cove.envs.isaac_scene import spec_from_config

            cam = spec_from_config(get_scene(scene)).camera
            kw["camera"] = _dc.replace(cam, width=int(render_hw[1]), height=int(render_hw[0]))
        sim = IsaacSim(scene=get_scene(scene), num_envs=num_envs, **kw)
        if seeds is not None:
            sim.reset(seeds)
        return sim
    raise ValueError(f"unknown backend {backend!r}")


def make_perception(sim: SimBackend, seeds: Sequence[int] | None = None) -> PerceptionModel:
    return PerceptionModel(sim.num_envs, len(sim.scene_info().objects), seeds=seeds)


def descriptions(sim: SimBackend, env_id: int) -> dict[str, str]:
    """Object name -> noun phrase for goal/subgoal text (backend extra if available)."""
    fn = getattr(sim, "descriptions", None)
    if callable(fn):
        return fn(env_id)
    return {o.name: (getattr(o, "label", None) or o.category) for o in sim.scene_info().objects}


def reseed_perception_state(state: dict[str, np.ndarray], seed: int) -> dict[str, np.ndarray]:
    out = dict(state)
    out["rng"] = rng_to_array(np.random.default_rng([int(seed), 7]))
    return out


# Payload keys whose values are dynamics parameters we may jitter (relative), per backend.
_DYN_KEYS = {"mock": ("friction", "strength", "mass"), "isaac": ("fric", "mass_scale")}


def perturb_snapshot(snap: Snapshot, rng: np.random.Generator, scale: float) -> Snapshot:
    """Per-rollout dynamics noise: multiplicative jitter on dynamics params and, on MockSim,
    a fresh sim RNG stream (slip/tip draws). ``scale == 0`` returns the snapshot unchanged."""
    if scale <= 0:
        return snap
    p = {k: np.array(v, copy=True) for k, v in snap.payload.items()}
    for k in _DYN_KEYS.get(snap.backend, ()):
        if k in p and np.issubdtype(p[k].dtype, np.floating):
            p[k] = p[k] * (1.0 + rng.uniform(-scale, scale, p[k].shape))
    if snap.backend == "mock" and "rng" in p:
        p["rng"] = rng_to_array(np.random.default_rng(int(rng.integers(2**63))))
    return Snapshot(snap.backend, snap.scene, p, snap.step, copy.deepcopy(snap.meta))
