"""Shared contracts for COVE-Arbiter-4B.

Every package (envs, skills, planner, arbiter, data, eval) talks through the
types in this file. Change them only via the boss agent and log the change in
DECISIONS.md.

Conventions
-----------
- All simulator arrays are batched with a leading env dimension ``B``.
- Positions in metres, world frame, z up. Quaternions are ``wxyz``.
- Control rate 50 Hz (``control_dt = 0.02``). Arbiter/frame rate 8 Hz
  (one decision every ``ARBITER_EVERY`` control steps). Planner 0.5-1 Hz.
- Layers 1-2 (planner, Arbiter) may only consume ``Frames`` plus text.
  ``SimState`` is *privileged*: anything derived from it that reaches layers
  1-2 violates an invariant. Layer 3 gets ``NoisyState`` (perception model),
  teachers may get ``SimState``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, Sequence, runtime_checkable

import numpy as np

CONTROL_HZ = 50
CONTROL_DT = 1.0 / CONTROL_HZ
ARBITER_HZ = 8
ARBITER_EVERY = 6  # control steps per Arbiter tick (~8.3 Hz)
ACTION_DIM = 7  # ee delta pos (3) + ee delta rotvec (3) + gripper cmd (1), all in [-1, 1]

OptionKind = Literal["progress", "recovery", "escalate"]
ESCALATE_SKILL = "escalate_replan"
SAFE_SKILL = "retreat_and_hold"


# --------------------------------------------------------------------------
# Scene / simulator state
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ObjectInfo:
    name: str  # unique instance name, e.g. "mug_0"
    category: str  # e.g. "mug", "block", "bin", "zone"
    size: tuple[float, float, float]  # bounding box extents (m)
    static: bool = False  # fixtures (bins, zones, counter) do not move
    graspable: bool = True
    container: bool = False  # things can be placed in/on it


@dataclass(frozen=True)
class SceneInfo:
    scene: str  # "counter" | "kitchen_station" | "kitchen" | "factory"
    objects: tuple[ObjectInfo, ...]
    workspace_lo: tuple[float, float, float]
    workspace_hi: tuple[float, float, float]
    table_z: float

    def index(self, name: str) -> int:
        for i, o in enumerate(self.objects):
            if o.name == name:
                return i
        raise KeyError(name)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(o.name for o in self.objects)


@dataclass
class SimState:
    """PRIVILEGED ground-truth state, batched over B envs and M objects."""

    ee_pos: np.ndarray  # (B, 3)
    ee_quat: np.ndarray  # (B, 4) wxyz
    gripper_width: np.ndarray  # (B,) metres, 0 = closed
    joint_pos: np.ndarray  # (B, 9) Franka arm (7) + fingers (2)
    obj_pos: np.ndarray  # (B, M, 3)
    obj_quat: np.ndarray  # (B, M, 4)
    obj_lin_vel: np.ndarray  # (B, M, 3)
    obj_ang_vel: np.ndarray  # (B, M, 3)
    step: np.ndarray  # (B,) int control steps since reset

    def select(self, env_ids: Sequence[int]) -> "SimState":
        ids = np.asarray(env_ids)
        return SimState(**{k: getattr(self, k)[ids] for k in self.__dataclass_fields__})


@dataclass
class NoisyState:
    """What Layer 3 student policies see: output of the perception noise model.

    Same layout as SimState minus velocities; ``obj_valid`` marks dropped
    readings (stale values are held in obj_pos/obj_quat when invalid).
    """

    ee_pos: np.ndarray  # (B, 3) proprioception, near-exact
    ee_quat: np.ndarray  # (B, 4)
    gripper_width: np.ndarray  # (B,)
    joint_pos: np.ndarray  # (B, 9)
    obj_pos: np.ndarray  # (B, M, 3) noisy, biased, delayed
    obj_quat: np.ndarray  # (B, M, 4)
    obj_valid: np.ndarray  # (B, M) bool
    step: np.ndarray  # (B,)


@dataclass
class Frames:
    """Egocentric images at one instant. uint8 RGB, (B, H, W, 3)."""

    head_left: np.ndarray
    head_right: np.ndarray
    wrist: np.ndarray | None = None  # off by default
    step: np.ndarray | None = None  # (B,) control step the frame was rendered at


@dataclass
class Snapshot:
    """Full restorable simulator state of ONE env. Opaque outside the backend."""

    backend: str  # "mock" | "isaac"
    scene: str
    payload: dict[str, np.ndarray]  # backend-defined, must be np.savez-able
    step: int
    meta: dict[str, Any] = field(default_factory=dict)  # seed, randomization params


@dataclass(frozen=True)
class Disturbance:
    """Injected event for recovery experiments."""

    kind: Literal["slip", "push", "tip", "move_target", "ee_bump", "none"]
    target: str | None = None  # object name
    magnitude: float = 1.0  # kind-specific scale in [0, ~2]
    direction: tuple[float, float, float] | None = None


@runtime_checkable
class SimBackend(Protocol):
    """Batched simulator. Implemented by envs.mock.MockSim and envs.isaac.IsaacSim."""

    num_envs: int
    control_dt: float
    name: str  # "mock" | "isaac"

    def scene_info(self) -> SceneInfo: ...

    def reset(self, seeds: Sequence[int], env_ids: Sequence[int] | None = None) -> None:
        """Reset given envs (all if None) with per-env seeds (start-state + dynamics randomization)."""

    def step(self, actions: np.ndarray) -> None:
        """Advance one control step. actions: (B, ACTION_DIM) in [-1, 1]."""

    def state(self) -> SimState: ...

    def render(self, env_ids: Sequence[int] | None = None) -> Frames: ...

    def snapshot(self, env_id: int) -> Snapshot: ...

    def restore(self, snap: Snapshot, env_ids: Sequence[int]) -> None:
        """Load one snapshot into each of env_ids (used for counterfactual branching)."""

    def disturb(self, d: Disturbance, env_ids: Sequence[int]) -> None: ...


# --------------------------------------------------------------------------
# Skills (Layer 3) and options (Layer 1 -> Layer 2)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamSpec:
    name: str
    type: Literal["object", "float", "vec3", "enum"]
    doc: str = ""
    choices: tuple[str, ...] = ()  # for enum
    lo: float | None = None
    hi: float | None = None


@dataclass(frozen=True)
class SkillCard:
    """Library entry. ``card`` is the only thing the Arbiter learns about a skill."""

    name: str  # e.g. "reach_above", "grasp", "regrasp", "retreat_and_hold"
    card: str  # 1-2 sentence natural-language description shown to planner + Arbiter
    params: tuple[ParamSpec, ...]
    kinds: tuple[OptionKind, ...]  # roles it may play
    precondition: str  # predicate DSL template, e.g. "near(ee,{obj},0.15) & ~holding(any)"
    done_when: str  # predicate DSL template, e.g. "holding({obj})"
    max_steps: int  # control steps; chunks are variable-length up to this
    version: int = 1
    source: Literal["scripted", "rl", "authored"] = "scripted"
    held_out: bool = False  # excluded from Arbiter training (generalization tests)


@dataclass(frozen=True)
class Option:
    """One grounded option offered to the Arbiter. JSON-serializable via asdict."""

    id: str  # unique within the option set, e.g. "o07"
    skill: str  # SkillCard.name (or ESCALATE_SKILL)
    kind: OptionKind
    params: dict[str, Any]  # object-relative, e.g. {"obj": "mug_0", "dest": "bin_0", "offset": [0,0,0.1]}
    card: str  # grounded description, e.g. "Grasp the red mug from above"
    done_when: str  # grounded predicate DSL, e.g. "holding(mug_0)"


@dataclass
class OptionSet:
    """Planner output for one 1-2 s window."""

    goal: str
    subgoal: str
    options: list[Option]  # ~30; always contains escalate_replan and retreat_and_hold
    checkpoints: list[str] = field(default_factory=list)  # predicate DSL strings
    created_step: int = 0
    planner_meta: dict[str, Any] = field(default_factory=dict)  # latency, tokens, cost, model


@runtime_checkable
class Skill(Protocol):
    """A micro-policy bound to a batch of envs. Stateless across envs except what
    ``begin`` stores. Scripted skills may read SimState only if ``privileged``."""

    card: SkillCard
    privileged: bool  # True => teacher / scripted with GT state; must be labeled in results

    def begin(self, env_ids: Sequence[int], params: Sequence[dict[str, Any]], scene: SceneInfo) -> None: ...

    def act(self, env_ids: Sequence[int], obs: NoisyState | SimState) -> np.ndarray:
        """Return (len(env_ids), ACTION_DIM) actions. obs is already selected to env_ids."""

    def competence(self, env_ids: Sequence[int], obs: NoisyState | SimState) -> np.ndarray:
        """(len(env_ids),) self-estimate in [0,1] that the chunk is going fine."""


# --------------------------------------------------------------------------
# Arbiter (Layer 2)
# --------------------------------------------------------------------------
@dataclass
class ArbiterInput:
    goal: str
    subgoal: str
    frames: list[Frames]  # last N instants, oldest first, each B=1
    options: list[Option]
    current_option_id: str | None = None
    # v4b: the robot's OWN readings as short text (gripper width + TCP position history, cove.data.proprio);
    # rendered only when PromptConfig.proprio is set. Never object/target/contact information.
    proprio: str | None = None
    # LFM3 option: the latest frame at or before the start of the running option (used only when
    # PromptConfig.start_frame is set; None when nothing runs -> the latest frame is repeated)
    start_frame: Frames | None = None


@dataclass
class ArbiterOutput:
    """One forward pass. All probabilities are calibrated (post temperature)."""

    option_ids: list[str]
    q: np.ndarray  # (K,) P(option succeeds / is the right thing to run now)
    on_track: float  # P(current chunk is on track)
    goal_reached: float  # P(subgoal reached)
    no_option: float  # P(no option suitable) -> early refresh + retreat_and_hold
    params: dict[str, Any] = field(default_factory=dict)  # optional refined params for the argmax
    latency_ms: float = 0.0
    q_kind: Literal["independent", "distribution"] = "independent"  # zero-shot d3 q sums to 1


@runtime_checkable
class Arbiter(Protocol):
    name: str

    def decide(self, x: ArbiterInput) -> ArbiterOutput: ...


@dataclass
class Decision:
    """Output of the switching rule (hysteresis, default continue)."""

    action: Literal["continue", "interrupt", "escalate", "done"]
    option_id: str | None  # option to run next (None for escalate/done)
    reason: str = ""


# --------------------------------------------------------------------------
# Data engine
# --------------------------------------------------------------------------
@dataclass
class StateRecord:
    """A stored decision state. We store STATES, never labels (relabel on library change)."""

    state_id: str
    episode_id: str
    step: int
    scene: str
    goal: str
    subgoal: str
    snapshot_path: str  # npz with Snapshot
    frames_path: str  # npz: uint8 head_left/head_right of shape (N, H, W, 3), oldest first, + optional step
    current_skill: str | None
    current_params: dict[str, Any] | None
    source: Literal["on_policy", "buffer", "disturbed", "scripted"]
    disturbance: str | None = None
    split: Literal["train", "val", "test"] = "train"


@dataclass
class BranchResult:
    """Outcome of rolling one (skill, params) from one stored state."""

    state_id: str
    skill: str
    skill_version: int
    params: dict[str, Any]
    n_rollouts: int
    success: np.ndarray  # (n,) bool: done_when reached within max_steps
    subgoal_reached: np.ndarray  # (n,) bool
    steps: np.ndarray  # (n,) control steps used
    progress: np.ndarray  # (n,) task-progress delta in [-1, 1]
    failure: list[str]  # (n,) failure label or ""
    effects: dict[str, Any] = field(default_factory=dict)  # e.g. object displacement summaries


@dataclass
class LabeledExample:
    """Derived (never stored as truth) training example for the Arbiter."""

    state_id: str
    goal: str
    subgoal: str
    frames_path: str
    options: list[Option]
    q_hat: np.ndarray  # (K,) soft labels in [0, 1] from branching
    on_track: float  # soft label
    goal_reached: float
    no_option: float
    library_version: int
    split: str = "train"
    current_option_id: str | None = None  # option running at this state; what on_track refers to
