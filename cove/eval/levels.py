"""Skill-abstraction level as a first-class eval parameter (experiment 8).

Codes against the skills package API ``cove.skills.levels``::

    LEVELS = ("coarse", "mid", "fine")
    library_for(level, privileged, held_out=None) -> SkillLibrary
    plan_for(level, task) -> plan (PlanSpec-like .steps/.recovery, a dict, or a step list)
    level_stats(level, sim) -> dict

If that module is absent, only ``mid`` (= the current default library + configs/data.yaml plans)
is available; other levels report ``not_run``.
"""
from __future__ import annotations

import dataclasses
import importlib
from typing import Any

from cove.data.config import DataConfig, PlanSpec
from cove.skills.library import SkillLibrary

DEFAULT_LEVEL = "mid"


def levels_module():
    try:
        return importlib.import_module("cove.skills.levels")
    except ImportError:
        return None


def available_levels() -> tuple[str, ...]:
    m = levels_module()
    return tuple(m.LEVELS) if m is not None else (DEFAULT_LEVEL,)


def level_available(level: str | None) -> bool:
    return level in (None, DEFAULT_LEVEL) or level in available_levels()


def library_for(level: str | None, privileged: bool, held_out=None, fallback: SkillLibrary | None = None
                ) -> SkillLibrary:
    m = levels_module()
    if m is not None and level is not None:
        return m.library_for(level, privileged, held_out=held_out)
    if level not in (None, DEFAULT_LEVEL):
        raise ValueError(f"level {level!r} needs cove.skills.levels (not installed yet)")
    if fallback is not None:
        return fallback
    from cove.skills.defaults import default_library

    return default_library(privileged, held_out=held_out)


def _plan_spec(p: Any) -> PlanSpec:
    if isinstance(p, PlanSpec):
        return p
    if hasattr(p, "steps"):
        return PlanSpec([(s, dict(q or {})) for s, q in p.steps], [(s, dict(q or {})) for s, q in
                                                                   getattr(p, "recovery", [])])
    if isinstance(p, dict):
        return PlanSpec([(s, dict(q or {})) for s, q in p.get("steps", [])],
                        [(s, dict(q or {})) for s, q in p.get("recovery", [])])
    return PlanSpec([(s, dict(q or {})) for s, q in p], [])


def data_cfg_for(data_cfg: DataConfig, level: str | None) -> DataConfig:
    """Same data config with the plans (behaviour policy, follow-up, MockPlanner script) of ``level``."""
    m = levels_module()
    if m is None or level is None:
        if level not in (None, DEFAULT_LEVEL):
            raise ValueError(f"level {level!r} needs cove.skills.levels (not installed yet)")
        return data_cfg
    from cove.data import config as dc

    if hasattr(dc, "apply_level"):  # the data package's own level switch (configs/data.yaml ``level:``)
        return dc.apply_level(data_cfg, level)
    rec = getattr(m, "recovery_union", None)
    plans = {}
    for task in data_cfg.plans:
        try:
            ps = _plan_spec(m.plan_for(level, task))
            if not ps.recovery and rec is not None:
                ps = PlanSpec(ps.steps, [(s, dict(q)) for s, q in rec(level, task)])
            plans[task] = ps
        except (KeyError, ValueError):
            continue
    out = dataclasses.replace(data_cfg, plans=plans)
    if any(f.name == "level" for f in dataclasses.fields(DataConfig)):
        out = dataclasses.replace(out, level=level)
    return out


def static_level_stats(level: str | None, lib: SkillLibrary, scene: Any) -> dict[str, Any]:
    """Simulation-free level description (smoke runs): sizes, chunk caps, grounded candidate count."""
    out: dict[str, Any] = {"level": level or DEFAULT_LEVEL, "mode": "static", "n_skills": len(lib),
                           "n_held_out": sum(c.held_out for c in lib.cards()),
                           "max_steps": {c.name: c.max_steps for c in lib.cards()}}
    try:
        from cove.planner.candidates import enumerate_candidates, vocab_from_scene

        out["n_candidates"] = len(enumerate_candidates(lib.cards(), vocab_from_scene(scene),
                                                       max_candidates=100000).candidates)
    except Exception as e:  # informational only
        out["n_candidates_error"] = f"{type(e).__name__}: {e}"
    return out


def level_stats(level: str | None, sim: Any, **kw: Any) -> dict[str, Any]:
    """Full descriptive stats (``cove.skills.levels.level_stats``: rolls every LEVEL_CASE on a MockSim;
    tens of seconds per level). Smoke runs use :func:`static_level_stats` instead."""
    import inspect

    m = levels_module()
    if m is None or not hasattr(m, "level_stats"):
        return {}
    try:
        ok = set(inspect.signature(m.level_stats).parameters)
        return dict(m.level_stats(level or DEFAULT_LEVEL, sim, **{k: v for k, v in kw.items() if k in ok}))
    except Exception as e:  # stats are informational
        return {"error": f"{type(e).__name__}: {e}"}


def skill_sources(lib: SkillLibrary) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in lib.cards():
        out[c.source] = out.get(c.source, 0) + 1
    return out
