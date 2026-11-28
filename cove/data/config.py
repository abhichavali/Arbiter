"""Data-engine configuration (``configs/data.yaml``) as plain dataclasses."""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from cove.core.types import SAFE_SKILL, ESCALATE_SKILL


@dataclass
class CollectConfig:
    scene: str = "counter"
    tasks: list[str] = field(default_factory=lambda: ["put_mug_in_bin"])
    num_envs: int = 8
    episodes: dict[str, int] = field(default_factory=lambda: {"train": 80, "val": 10, "test": 10})
    # Disjoint seed ranges per split (split by episode seed, never by state).
    seed_base: dict[str, int] = field(default_factory=lambda: {"train": 0, "val": 1_000_000, "test": 2_000_000})
    heldout_layout_episodes: int = 10  # extra test episodes from a further disjoint seed range
    heldout_seed_base: int = 3_000_000
    max_episode_steps: int = 700
    n_frames: int = 4  # last-N stereo instants stored per state (rendered every ARBITER_EVERY steps)
    render_hw: tuple[int, int] = (240, 320)
    record_every_ticks: int = 2  # subsample Arbiter ticks
    record_every_ticks_disturbed: int = 0  # >0: record every k-th tick inside the post-disturbance window (oversample recovery)
    record_prob: float = 1.0
    epsilon: float = 0.15  # random option choice at a chunk boundary
    interrupt_prob: float = 0.03  # per Arbiter tick: interrupt the running option
    disturb_prob: float = 0.6  # per episode
    disturb_kinds: list[str] = field(default_factory=lambda: ["slip", "push", "tip", "move_target", "ee_bump"])
    disturb_tick_range: tuple[int, int] = (4, 40)
    # "random": task = tasks[seed % T], one disturbance with prob disturb_prob, kind uniform over disturb_kinds.
    # "crossed" (round 2): (task, kind) from cove.core.design.episode_cell over the episode index within each split,
    # kinds = ["none"] (if crossed_none) + disturb_kinds, so every task x kind cell occurs equally often per
    # block of T x K episodes (disturb_prob is then unused: the "none" cell gives 1/K undisturbed episodes).
    design: str = "random"
    crossed_none: bool = True
    disturbed_window_ticks: int = 8  # states this many ticks after a disturbance get source="disturbed"
    planner_period_ticks: int = 12  # subgoal/option set refresh (~1.5 s) -> stale subgoals give goal_reached=1
    target_options: int = 30
    post_success_ticks: int = 4
    episodes_per_shard: int = 64
    store_trace: bool = True  # actions + state trace per episode (branching-fidelity replays)
    perception: bool = True  # run the perception noise model (non-privileged skills see NoisyState)


@dataclass
class BranchConfig:
    rollouts: int = 4
    follow_up_horizon: int = 150  # control steps of greedy-plan continuation after the chunk (0 = off)
    min_chunk_steps: int = 6  # a chunk lasts at least one Arbiter tick
    action_noise_std: float = 0.05  # per-rollout Gaussian noise on arm actions
    dynamics_noise: float = 0.05  # relative jitter of friction/mass/strength + reseeded sim RNG
    perception_reseed: bool = True
    pool_objects: str = "all"  # all | task  (which present objects to ground options over)
    pool_distractors: int = 1  # with pool_objects=task: extra random present objects
    max_pool: int = 64
    held_out_splits: list[str] = field(default_factory=lambda: ["test"])  # branch held-out skills only here
    batch_across_states: bool = True
    # Branch only a deterministic subset of stored states (hash of state_id): states are cheap to store,
    # branching is the cost. Disturbed (recovery) states can be kept at a higher rate. Unbranched states get no labels.
    keep_prob: float = 1.0
    keep_prob_disturbed: float = 1.0
    fidelity_horizon: int = 60
    fidelity_tol: float = 0.0  # 0 on MockSim; e.g. 1e-3 m on Isaac


@dataclass
class LabelConfig:
    # q_hat (see label.py docstring)
    w_success: float = 0.3
    w_chunk: float = 0.35
    w_horizon: float = 0.35
    gamma: float = 0.5
    t_ref: float = 200.0
    regress_eps: float = 0.01
    # A chunk whose done_when already held at its first check (ended after <= noop_steps control steps) with no
    # stage progress did nothing: its success term is scaled by this (1.0 = old behaviour). Breaks the ties
    # between real progress options and trivially-done ones (back_off / release / reach_above when already there).
    noop_success_credit: float = 1.0
    noop_steps: int = 6
    # A rollout that made NO task progress at all (chunk delta dc <= regress_eps AND chunk + follow-up delta
    # dh <= regress_eps) gets its success term scaled by this, whatever its length (1.0 = off, the old formula;
    # 0.0 = a skill that only reaches its own done_when earns nothing). Targets the regrasp loop (a regrasp that
    # ends holding & lifted but never moves the task on) and grasp-on-tipped-mug under the round-2 checkpoint.
    no_progress_success_credit: float = 1.0
    # on_track
    on_track_margin: float = 0.1
    on_track_abs: float = 0.3
    on_track_temp: float = 0.05
    # no_option
    no_option_thresh: float = 0.35
    no_option_temp: float = 0.07
    no_option_exclude: list[str] = field(default_factory=lambda: [SAFE_SKILL, ESCALATE_SKILL])
    # v2 (Isaac kill test v1: 606/800 escalations were "escalate_replan is the argmax" loops): fixed small q for the
    # fallbacks instead of q(escalate)=no_option / branched q(retreat). None = v1 behaviour.
    escalate_q: float | None = None
    retreat_q: float | None = None
    good_thresh: float = 0.5  # options above this are "good" (dropped for explicit no-option examples)
    safe_default_q: float = 0.2  # q for retreat_and_hold when it is not a branched library skill
    # option subsets
    skip_incomplete: bool = True  # no examples for a state whose option pool is not fully branched
    examples_per_state: int = 2
    goal_pos_extra_examples: int = 0  # extra option-subset examples for states whose subgoal is already reached
    no_option_example_prob: float = 0.3
    subset_min: int = 4
    subset_max: int = 32
    scripted_include_prob: float = 0.8  # each scripted stage option (planner script) included with this prob
    goal_reached_soft: float = 1.0  # 1.0 = hard 0/1 labels; <1 shrinks toward 0.5


@dataclass
class PlanSpec:
    steps: list[tuple[str, dict[str, Any]]]
    recovery: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


@dataclass
class DataConfig:
    collect: CollectConfig = field(default_factory=CollectConfig)
    branch: BranchConfig = field(default_factory=BranchConfig)
    label: LabelConfig = field(default_factory=LabelConfig)
    plans: dict[str, PlanSpec] = field(default_factory=dict)
    library: str = "cove.skills.defaults:default_library"
    privileged_skills: bool = True
    level: str = "mid"  # skill abstraction level (cove.skills.levels): coarse | mid | fine
    # Which options may stand an object back up (cove.data.tasks.TaskContext.allows): "all" = any upright(obj)
    # grounding; "needed" = only upright(obj) when the task's success predicate requires upright(obj);
    # "orientable" (round 2) = only for orientable objects (mugs, cove.data.tasks.ORIENTABLE_CATEGORIES) that the
    # task's checkpoints mention, so put_mug_in_bin keeps upright(mug_0) and cubes never get it.
    # IsaacSim 2026-11-28: tipped() also fires for a cube lying on another face and upright on a cube mostly fails
    # (stack_blocks tip 82 -> 118/128, block_to_shelf 80 -> 115/128 with "needed").
    upright_policy: str = "all"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _fill(cls, d: dict[str, Any] | None):
    d = dict(d or {})
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(d) - set(names)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    for k, v in list(d.items()):
        if isinstance(v, list) and "tuple" in str(names[k].type):
            d[k] = tuple(v)
    return cls(**d)


def plans_from_dict(d: dict[str, Any] | None) -> dict[str, PlanSpec]:
    out = {}
    for task, p in (d or {}).items():
        out[task] = PlanSpec([(s, dict(pr or {})) for s, pr in p.get("steps", [])],
                             [(s, dict(pr or {})) for s, pr in p.get("recovery", [])])
    return out


def config_from_dict(d: dict[str, Any]) -> DataConfig:
    cfg = DataConfig(collect=_fill(CollectConfig, d.get("collect")), branch=_fill(BranchConfig, d.get("branch")),
                     label=_fill(LabelConfig, d.get("label")), plans=plans_from_dict(d.get("plans")),
                     library=d.get("library", DataConfig.library),
                     privileged_skills=bool(d.get("privileged_skills", True)),
                     upright_policy=str(d.get("upright_policy", "all")))
    return apply_level(cfg, d.get("level", "mid"))


def apply_level(cfg: DataConfig, level: str | None) -> DataConfig:
    """Switch the skill abstraction level: non-mid levels replace the library and the scripted
    plans with ``cove.skills.levels``' (mid keeps the configured library/plans unchanged)."""
    if not level or level == "mid":
        return dataclasses.replace(cfg, level="mid")
    from cove.skills.levels import LEVELS, plan_spec  # lazy: avoid an import cycle
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    tasks = list(cfg.plans) or None
    lib = cfg.library if cfg.library != DataConfig.library else f"cove.skills.levels:{level}_library"
    return dataclasses.replace(cfg, level=level, library=lib, plans=plans_from_dict(plan_spec(level, tasks)))


def load_config(path: str | Path | None = None) -> DataConfig:
    """``path`` or, if None, ``$COVE_DATA_CONFIG`` (round 2: configs/round2/data.yaml) or configs/data.yaml.
    Relative paths resolve against the repo root."""
    root = Path(__file__).resolve().parents[2]
    if path is None:
        path = os.environ.get("COVE_DATA_CONFIG") or root / "configs" / "data.yaml"
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = root / path
    return config_from_dict(yaml.safe_load(Path(path).read_text()) or {})


def smoke(cfg: DataConfig) -> DataConfig:
    """Tiny settings for ``--smoke`` runs (minutes on CPU, seconds of GPU)."""
    c = dataclasses.replace
    return dataclasses.replace(
        cfg,
        collect=c(cfg.collect, num_envs=min(cfg.collect.num_envs, 4), episodes={"train": 2, "val": 1, "test": 1},
                  heldout_layout_episodes=0, render_hw=(48, 64), n_frames=2, record_every_ticks=4,
                  max_episode_steps=400),
        branch=c(cfg.branch, rollouts=2, follow_up_horizon=60, pool_objects="task", pool_distractors=0,
                 max_pool=12),
        label=c(cfg.label, examples_per_state=1))
