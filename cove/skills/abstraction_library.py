"""Abstraction-level experiment, round-two conditions (branch ``abstraction``).

Libraries (configs/abstraction/data_<level>.yaml ``library:``):
- ``coarse_library_r2``: coarse composites; held out [push_to] (upright TRAINED, as in round two).
- ``fine_library_r2``: fine primitives (no re-orientation skill: a tip can only be escalated); held out
  [nudge_y, yaw_nudge] (the level's own card-only skills).
- ``mixed_library_r2``: union of coarse + mid + fine (shared names once); held out [push_to, nudge_y, yaw_nudge].
  ``SkillLibrary.mixed_levels`` maps skill -> level ("shared" for names present at several levels).

Mixed option-set rule (non-privileged, used by the MockPlanner / Sonnet stage planner, see ``mixed_stage_order``):
for the planner's current (judged) stage s of n, each level's own scripted plan is cut to its tail from index
floor(len(plan) * s / n) (static, no state), followed by that level's recovery steps; the levels are then
interleaved round-robin (coarse, mid, fine, coarse, ...); the planner keeps the first n_free entries (15 at
target_options 16), then retreat + escalate are added as always, then nothing else (no random fillers once the
scripted list fills the set; fillers only if it does not).
"""
from __future__ import annotations

import itertools
from typing import Any, Callable, Sequence

from cove.core.types import ESCALATE_SKILL, SAFE_SKILL
from cove.skills.library import SkillLibrary

FINE_HELD_OUT = ("nudge_y", "yaw_nudge")
MIXED_ORDER = ("coarse", "mid", "fine")


def coarse_library_r2(privileged: bool = True) -> SkillLibrary:
    from cove.skills.levels import library_for

    return library_for("coarse", privileged, held_out=("push_to",))


def fine_library_r2(privileged: bool = True) -> SkillLibrary:
    from cove.skills.levels import library_for

    return library_for("fine", privileged, held_out=FINE_HELD_OUT)


def level_of_skills() -> dict[str, str]:
    """skill name -> level ("shared" if it exists at more than one level)."""
    from cove.skills.levels import library_for

    seen: dict[str, set[str]] = {}
    for lv in MIXED_ORDER:
        for c in library_for(lv, True).cards():
            seen.setdefault(c.name, set()).add(lv)
    return {k: (next(iter(v)) if len(v) == 1 else "shared") for k, v in seen.items()}


def mixed_library_r2(privileged: bool = True) -> SkillLibrary:
    from cove.skills.levels import library_for

    held = tuple(sorted({"push_to", *FINE_HELD_OUT}))
    out = SkillLibrary()
    for lv in MIXED_ORDER:  # coarse first: shared names (upright, push_to, retreat, escalate) keep that definition
        lib = library_for(lv, privileged, held_out=held)
        for c in lib.cards():
            if c.name in out:
                continue
            spec = lib.spec(c.name)
            if spec is not None:
                out.admit_spec(spec, lib._factories[c.name])
            else:
                out.admit(c, lib._factories[c.name])
    out.mixed_levels = level_of_skills()  # type: ignore[attr-defined]
    return out


def mixed_stage_order(task: str, stage: int, n_stages: int,
                      allow: Callable[[str, dict[str, Any]], bool] | None = None) -> list[tuple[str, dict, str, str]]:
    """Ordered scripted options (skill, params, kind, level) for the mixed library at ``stage`` (see module doc)."""
    from cove.skills.levels import plan_for, recovery_union

    per: list[list[tuple[str, dict, str, str]]] = []
    for lv in MIXED_ORDER:
        plan = [s for s in plan_for(lv, task) if allow is None or allow(*s)]
        start = (len(plan) * max(0, stage)) // max(1, n_stages)
        rec = [s for s in recovery_union(lv, task) if s[0] not in (SAFE_SKILL, ESCALATE_SKILL)
               and (allow is None or allow(*s))]
        per.append([(s, dict(p), "progress", lv) for s, p in plan[start:]] +
                   [(s, dict(p), "recovery", lv) for s, p in rec])
    out, seen = [], set()
    for row in itertools.zip_longest(*per):
        for x in row:
            if x is None:
                continue
            key = (x[0], tuple(sorted(x[1].items())))
            if key not in seen:
                seen.add(key)
                out.append(x)
    return out
