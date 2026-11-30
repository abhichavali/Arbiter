"""Task context: checkpoints, monotone progress, scripted plans, greedy continuation, MockPlanner script.

Everything here may read privileged ``SimState``: it is used by the behaviour policy
during collection and for labels during branching, never as Arbiter/planner input.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from cove.core.predicates import PredicateError, check_batch, format_template, object_names, task_progress
from cove.core.types import SceneInfo, SimState, SkillCard
from cove.data.config import DataConfig, PlanSpec
from cove.envs.scenes import TaskSpec, get_scene
from cove.planner import MockPlanner, ScriptStage, VocabEntry
from cove.skills.library import SkillLibrary

Step = tuple[str, dict[str, Any]]


def cumulative_checkpoints(checkpoints: Sequence[str]) -> list[str]:
    """Checkpoint k' = c_k | c_{k+1} | ... so ``task_progress`` over them is the monotone stage level
    (e.g. mug in bin => 1.0 although ``holding(mug)`` is false by then)."""
    cps = list(checkpoints)
    return [" | ".join(f"({c})" for c in cps[k:]) for k in range(len(cps))]


def safe_check(expr: str, state: SimState, scene: SceneInfo) -> np.ndarray:
    try:
        return check_batch(expr, state, scene)
    except (PredicateError, KeyError):
        return np.zeros(len(state.ee_pos), dtype=bool)


@dataclass
class TaskContext:
    task: TaskSpec  # unformatted (checkpoints are predicate DSL over object names)
    plan: list[Step]
    recovery: list[Step] = field(default_factory=list)
    upright_policy: str = "all"  # see DataConfig.upright_policy
    orientable_objects: frozenset[str] = frozenset()  # scene objects whose upright orientation matters (mugs)

    def allows(self, skill: str, params: dict) -> bool:
        """Option-set rule for ``upright(obj)`` (scripted, filler and branched options alike):
        all        any grounding;
        needed     only if the task's success predicate contains ``upright(obj)``;
        orientable only if ``obj`` is an orientable object (category in ORIENTABLE_CATEGORIES, e.g. a mug) that
                   the task's checkpoints mention: mugs on every mug task, never cubes."""
        if self.upright_policy == "all" or skill != "upright":
            return True
        obj = params.get("obj")
        if self.upright_policy == "needed":
            return f"upright({obj})" in self.task.success.replace(" ", "")
        if self.upright_policy == "orientable":
            mentioned = set().union(*(object_names(c) for c in self.checkpoints)) if self.checkpoints else set()
            return obj in self.orientable_objects and obj in mentioned
        raise ValueError(f"upright_policy must be all | needed | orientable, got {self.upright_policy!r}")

    @property
    def checkpoints(self) -> list[str]:
        return self.task.checkpoints

    @property
    def cumulative(self) -> list[str]:
        return cumulative_checkpoints(self.checkpoints)

    def progress(self, state: SimState, scene: SceneInfo) -> np.ndarray:
        """(B,) monotone task progress in [0, 1] (fraction of stages reached)."""
        return task_progress(state, self.cumulative, scene)

    def stage(self, state: SimState, scene: SceneInfo) -> np.ndarray:
        """(B,) index of the first subgoal not yet reached (clamped to the last)."""
        lv = np.rint(self.progress(state, scene) * len(self.checkpoints)).astype(int)
        return np.minimum(lv, len(self.checkpoints) - 1)

    def success(self, state: SimState, scene: SceneInfo) -> np.ndarray:
        return safe_check(self.task.success, state, scene)

    def objects(self) -> set[str]:
        out: set[str] = set()
        for c in self.checkpoints:
            out |= object_names(c)
        for _, p in self.plan + self.recovery:
            out |= {v for v in p.values() if isinstance(v, str)}
        return out


# Object categories with a physically meaningful upright orientation (an open top that must face up). Cubes and
# other boxes are excluded: tipped() also fires for a cube lying on another face, and IsaacSim 2026-11-28 showed
# upright on cubes mostly fails (stack_blocks tip 82 -> 118/128, block_to_shelf 80 -> 115/128 without it).
ORIENTABLE_CATEGORIES = frozenset({"mug", "cup", "glass", "bottle", "jar", "can", "vase"})


def task_context(cfg: DataConfig, task_name: str, scene: str | None = None) -> TaskContext:
    sc = get_scene(scene or cfg.collect.scene)
    spec = sc.task(task_name)
    plan = cfg.plans.get(task_name, PlanSpec([]))
    pol = getattr(cfg, "upright_policy", "all")
    orient = frozenset(o.name for o in sc.objects if o.category in ORIENTABLE_CATEGORIES)
    return TaskContext(spec, list(plan.steps), list(plan.recovery), pol, orient)


class GreedyPlan:
    """Oracle continuation: pick the *latest* plan step whose precondition holds and whose
    done_when does not (falls back to earlier steps), per env, from privileged state."""

    def __init__(self, steps: Sequence[Step], library: SkillLibrary):
        self.steps: list[tuple[Step, str, str]] = []
        for skill, params in steps:
            if skill not in library:
                continue
            c = library.card(skill)
            try:
                pre, done = format_template(c.precondition, params), format_template(c.done_when, params)
            except KeyError:
                continue
            self.steps.append(((skill, dict(params)), pre, done))

    def choose(self, state: SimState, scene: SceneInfo) -> list[Step | None]:
        B = len(state.ee_pos)
        out: list[Step | None] = [None] * B
        for step, pre, done in self.steps:  # later steps overwrite earlier ones
            ok = safe_check(pre, state, scene) & ~safe_check(done, state, scene)
            for e in np.nonzero(ok)[0]:
                out[e] = step
        return out


def make_planner(library: SkillLibrary, ctx: TaskContext, goal: str, subgoals: Sequence[str],
                 vocab: Sequence[VocabEntry], seed: int, target_options: int = 30) -> tuple[MockPlanner, list[int]]:
    """MockPlanner whose stage is set externally via the returned one-element holder."""
    cards = library.cards()
    names = {c.name for c in cards}
    prog = [s for s in ctx.plan if s[0] in names and ctx.allows(*s)]
    rec = [s for s in ctx.recovery if s[0] in names and ctx.allows(*s)]
    script = [ScriptStage(sg, progress=list(prog), recovery=list(rec), checkpoints=[cp])
              for sg, cp in zip(subgoals, ctx.checkpoints)]
    if getattr(library, "mixed_levels", None) is not None:  # abstraction experiment: mixed-level option order
        from cove.skills.abstraction_library import mixed_stage_order

        for s, st in enumerate(script):
            st.ordered = [(sk, p, k) for sk, p, k, _ in mixed_stage_order(ctx.task.name, s, len(script), ctx.allows)
                          if sk in names]
    holder = [0]
    planner = MockPlanner(cards, script, target_options=target_options, seed=seed,
                          stage_fn=lambda req: holder[0], allow=ctx.allows)
    planner.reset(goal, vocab)
    return planner, holder


def card_kind(card: SkillCard, step: Step, ctx: TaskContext | None) -> str:
    if len(card.kinds) == 1 or ctx is None:
        return card.kinds[0]
    if any(s == step[0] and p == step[1] for s, p in ctx.recovery):
        return "recovery"
    return "progress" if "progress" in card.kinds else card.kinds[0]
