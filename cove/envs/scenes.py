"""Data-driven scene and task configs, shared by MockSim and the Isaac backend
(``cove.envs.isaac_scene.spec_from_config`` reads these by field name).

Conventions (env-local frame): env origin on the floor below the robot base;
the Franka base sits at ``(0, 0, table_z)``, x forward over the counter, y left,
z up. Object ``pos`` is the nominal box/cylinder centre resting on the counter.
Objects absent in an episode are parked at ``table_z + PARK_DZ`` (the predicate
``present(obj)`` tests for that).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

from cove.core.types import ObjectInfo, SceneInfo

TABLE_Z = 0.9  # counter-top height (m), same default as the Isaac backend
PARK_DZ = -1.0  # absent objects live 1 m below the counter
# Default stereo-head rig (env-local, z relative to table_z): a "left shoulder" mount above and
# beside the robot base, looking down at the workspace. Chosen on the 5090 from rendered contact
# sheets of 16 candidate poses x 6 arm poses at the Arbiter's 256x256 input
# (runs_remote/probe_cam5/camera_candidates_256.png): the old (-0.20, 0, +0.70) rig sat behind the
# arm, which then filled most of the frame and hid the counter; rigs on the robot's sagittal plane
# put the arm over the objects; this one keeps the counter, bin and gripper in view in every pose.
HEAD_EYE = (0.05, 0.45, 0.75)
HEAD_LOOK = (0.58, -0.05, 0.0)

COLORS: dict[str, tuple[float, float, float]] = {
    "red": (0.85, 0.12, 0.12), "green": (0.15, 0.7, 0.2), "blue": (0.15, 0.3, 0.9),
    "yellow": (0.95, 0.85, 0.15), "orange": (0.95, 0.5, 0.1), "purple": (0.55, 0.2, 0.75),
    "white": (0.92, 0.92, 0.92), "black": (0.1, 0.1, 0.1), "gray": (0.5, 0.5, 0.5),
    "brown": (0.5, 0.32, 0.15), "pink": (0.95, 0.5, 0.7), "cyan": (0.1, 0.8, 0.85),
    "steel": (0.62, 0.65, 0.7), "wood": (0.7, 0.55, 0.38),
}


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    category: str
    size: tuple[float, float, float]  # full extents (m)
    pos: tuple[float, float, float]  # nominal env-local centre (resting on the counter)
    shape: str = "box"  # box | cylinder | sphere | open_box | zone  (MockSim draws all as boxes)
    yaw: float = 0.0  # nominal yaw (rad); movables get + U(obj_yaw_range)
    pos_jitter: tuple[float, float] = (0.0, 0.0)  # MockSim only: movables' xy +- range around pos
    colors: tuple[str, ...] = ("gray",)  # names in COLORS, sampled per episode; colors[0] is nominal
    present_prob: float = 1.0  # MockSim only (Isaac always spawns every object)
    mass: float = 0.1  # kg, nominal
    static: bool = False
    graspable: bool = True
    container: bool = False
    label: str | None = None  # text noun; default = category

    @property
    def color(self) -> tuple[float, float, float]:
        """Nominal RGB in [0, 1] (what the Isaac backend reads)."""
        return COLORS[self.colors[0]]

    @property
    def hollow(self) -> bool:
        """Open-top container with a floor (bin); other containers are flat supports."""
        return self.shape == "open_box"

    def info(self) -> ObjectInfo:
        return ObjectInfo(self.name, self.category, self.size, self.static, self.graspable, self.container)

    def describe(self, color: str) -> str:
        noun = self.label or self.category
        return noun if self.static else f"{color} {noun}"


@dataclass(frozen=True)
class Randomization:
    """Per-episode randomization ranges (field names shared with isaac_scene.RandomizationSpec)."""

    # start state
    obj_xy_margin: float = 0.05  # sampled movable centres stay this far inside the workspace
    obj_yaw_range: tuple[float, float] = (-math.pi, math.pi)
    min_obj_separation: float = 0.03  # gap between footprints (m)
    fixture_xy_jitter: float = 0.03  # +- on fixtures (bin, plate, zones)
    # dynamics
    friction_range: tuple[float, float] = (0.5, 1.2)  # finger-object friction coefficient
    mass_scale_range: tuple[float, float] = (0.8, 1.3)  # multiplies ObjectSpec.mass
    gripper_strength_range: tuple[float, float] = (0.7, 1.0)  # MockSim only: fraction of nominal grip force
    # render-time
    color_jitter: float = 0.08  # per-object, per-channel (+-); multiplicative in MockSim
    light_gain_range: tuple[float, float] = (0.75, 1.25)  # MockSim only (Isaac: light_intensity_range)
    cam_pos_jitter: float = 0.01  # m (+-), whole stereo rig
    cam_rot_jitter_deg: float = 1.5  # deg (+-)

    def nominal(self) -> dict[str, float]:
        mid = lambda r: 0.5 * (r[0] + r[1])  # noqa: E731
        return {"friction": mid(self.friction_range), "mass_scale": mid(self.mass_scale_range),
                "gripper_strength": mid(self.gripper_strength_range)}


@dataclass(frozen=True)
class CameraSpec:
    """Egocentric stereo head camera rig (both eyes look along head_pos -> look_at).
    ``None`` means: derive from the scene like isaac_scene.IsaacSceneSpec.head_pose."""

    head_pos: tuple[float, float, float] | None = None  # default HEAD_EYE (z + table_z)
    look_at: tuple[float, float, float] | None = None  # default HEAD_LOOK (z + table_z)
    baseline: float = 0.065
    hfov_deg: float = 90.0


@dataclass(frozen=True)
class Subgoal:
    text: str  # may contain {obj_name} placeholders -> object descriptions
    checkpoint: str  # predicate DSL over object names


@dataclass(frozen=True)
class TaskSpec:
    name: str
    goal: str
    subgoals: tuple[Subgoal, ...]

    @property
    def checkpoints(self) -> list[str]:
        return [s.checkpoint for s in self.subgoals]

    @property
    def success(self) -> str:
        return self.subgoals[-1].checkpoint

    def format(self, descriptions: dict[str, str]) -> "TaskSpec":
        """Fill ``{obj}`` placeholders in goal/subgoal texts with descriptions ("red mug")."""
        f = lambda t: fill(t, descriptions)  # noqa: E731
        return replace(self, goal=f(self.goal),
                       subgoals=tuple(Subgoal(f(s.text), s.checkpoint) for s in self.subgoals))


_PH = re.compile(r"\{(\w+)\}")


def fill(text: str, values: dict[str, object]) -> str:
    """Replace ``{key}`` with ``str(values[key])``. Missing keys raise KeyError."""
    return _PH.sub(lambda m: str(values[m.group(1)]), text)


@dataclass(frozen=True)
class SceneConfig:
    name: str
    objects: tuple[ObjectSpec, ...]
    workspace_lo: tuple[float, float, float]
    workspace_hi: tuple[float, float, float]
    table_z: float = TABLE_Z
    counter_center_xy: tuple[float, float] = (0.55, 0.0)
    counter_size_xy: tuple[float, float] = (0.9, 1.2)
    ee_home: tuple[float, float, float] = (0.45, 0.0, TABLE_Z + 0.30)
    ee_home_jitter: tuple[float, float, float] = (0.05, 0.08, 0.04)
    randomization: Randomization = field(default_factory=Randomization)
    camera: CameraSpec = field(default_factory=CameraSpec)
    tasks: tuple[TaskSpec, ...] = ()
    stub: bool = False  # placeholder config, not yet tuned/validated

    @property
    def scene(self) -> str:
        return self.name

    def head_pose(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """(eye, target) of the stereo rig centre, env-local."""
        eye = self.camera.head_pos or (HEAD_EYE[0], HEAD_EYE[1], self.table_z + HEAD_EYE[2])
        tgt = self.camera.look_at or (HEAD_LOOK[0], HEAD_LOOK[1], self.table_z + HEAD_LOOK[2])
        return eye, tgt

    def scene_info(self) -> SceneInfo:
        return SceneInfo(self.name, tuple(o.info() for o in self.objects),
                         self.workspace_lo, self.workspace_hi, self.table_z)

    def task(self, name: str) -> TaskSpec:
        for t in self.tasks:
            if t.name == name:
                return t
        raise KeyError(name)

    def spec(self, name: str) -> ObjectSpec:
        for o in self.objects:
            if o.name == name:
                return o
        raise KeyError(name)


def _put_in_bin(obj: str) -> Subgoal:
    return Subgoal(f"Put the {{{obj}}} in the bin.", f"(in({obj},bin_0) | ~present({obj})) & ~holding({obj})")


_GRASPABLE_COLORS = ("red", "green", "blue", "yellow", "orange", "purple", "white", "pink", "cyan")

def _at(x: float, y: float, h: float) -> tuple[float, float, float]:
    return (x, y, TABLE_Z + 0.5 * h)


COUNTER = SceneConfig(
    name="counter",
    objects=(
        # fixtures first (they are placed first during sampling)
        ObjectSpec("bin_0", "bin", (0.20, 0.20, 0.10), _at(0.55, -0.27, 0.10), "open_box", colors=("steel",),
                   static=True, graspable=False, container=True, mass=2.0),
        ObjectSpec("plate_0", "plate", (0.16, 0.16, 0.015), _at(0.40, 0.27, 0.015), "cylinder", colors=("white",),
                   static=True, graspable=False, container=True, mass=0.5),
        ObjectSpec("shelf_zone_0", "zone", (0.16, 0.14, 0.004), _at(0.70, 0.25, 0.004), "zone", colors=("brown",),
                   static=True, graspable=False, container=True, label="shelf zone"),
        # graspables
        ObjectSpec("mug_0", "mug", (0.07, 0.07, 0.10), _at(0.50, 0.05, 0.10), "cylinder", pos_jitter=(0.08, 0.10),
                   colors=("red", "blue", "white", "yellow"), mass=0.30),
        ObjectSpec("mug_1", "mug", (0.07, 0.07, 0.10), _at(0.36, 0.08, 0.10), "cylinder", pos_jitter=(0.04, 0.04),
                   colors=("green", "orange", "purple"), present_prob=0.5, mass=0.30),
        ObjectSpec("block_0", "block", (0.05, 0.05, 0.05), _at(0.60, 0.08, 0.05), pos_jitter=(0.06, 0.06),
                   colors=_GRASPABLE_COLORS, mass=0.10),
        ObjectSpec("block_1", "block", (0.05, 0.05, 0.05), _at(0.42, -0.05, 0.05), pos_jitter=(0.05, 0.05),
                   colors=_GRASPABLE_COLORS[::-1], mass=0.10),
        ObjectSpec("bowl_0", "bowl", (0.075, 0.075, 0.04), _at(0.65, -0.05, 0.04), "cylinder", pos_jitter=(0.04, 0.05),
                   colors=("white", "blue", "black"), present_prob=0.5, mass=0.25, container=True),
    ),
    workspace_lo=(0.25, -0.45, TABLE_Z + 0.005),
    workspace_hi=(0.85, 0.45, TABLE_Z + 0.50),
    tasks=(
        TaskSpec("put_mug_in_bin", "Put the {mug_0} in the bin.", (
            Subgoal("Grasp the {mug_0}.", "holding(mug_0)"),
            Subgoal("Carry the {mug_0} over the bin.", "holding(mug_0) & above(mug_0,bin_0,0.0)"),
            Subgoal("Release the {mug_0} into the bin.", "in(mug_0,bin_0) & ~holding(any)"),
        )),
        TaskSpec("stack_blocks", "Stack the {block_0} on the {block_1}.", (
            Subgoal("Grasp the {block_0}.", "holding(block_0)"),
            Subgoal("Hold the {block_0} above the {block_1}.", "holding(block_0) & above(block_0,block_1,0.005)"),
            Subgoal("Place the {block_0} on the {block_1}.", "on(block_0,block_1) & ~holding(any)"),
        )),
        TaskSpec("mug_on_plate", "Put the {mug_0} upright on the plate.", (
            # ~tipped: a lying mug held across its body satisfied "holding" and advanced the stage although no
            # single option can then finish the task (skillfix branch, 2026-11-28; pending coordinator decision)
            Subgoal("Grasp the {mug_0}.", "holding(mug_0) & ~tipped(mug_0)"),
            Subgoal("Place the {mug_0} on the plate.", "on(mug_0,plate_0) & upright(mug_0) & ~holding(any)"),
        )),
        TaskSpec("block_to_shelf", "Move the {block_1} to the shelf zone.", (
            Subgoal("Grasp the {block_1}.", "holding(block_1)"),
            Subgoal("Place the {block_1} in the shelf zone.", "in(block_1,shelf_zone_0) & ~holding(any)"),
        )),
        TaskSpec("clear_counter", "Clear the counter: put every object into the bin.", tuple(
            _put_in_bin(o) for o in ("mug_0", "mug_1", "block_0", "block_1", "bowl_0"))),
    ),
)

# Stub: next scene in the progression. Same robot/counter plus sink and rack
# fixtures; no tasks yet (to be authored at milestone 8).
KITCHEN_STATION = replace(
    COUNTER,
    name="kitchen_station",
    objects=COUNTER.objects + (
        ObjectSpec("sink_0", "sink", (0.18, 0.28, 0.12), _at(0.82, -0.05, 0.12), "open_box", colors=("steel",),
                   static=True, graspable=False, container=True, mass=10.0),
        ObjectSpec("rack_zone_0", "zone", (0.15, 0.20, 0.004), _at(0.30, -0.40, 0.004), "zone", colors=("gray",),
                   static=True, graspable=False, container=True, label="drying rack"),
    ),
    workspace_lo=(0.2, -0.55, TABLE_Z + 0.005),
    workspace_hi=(0.9, 0.55, TABLE_Z + 0.55),
    counter_size_xy=(1.0, 1.4),
    tasks=(),
    stub=True,
)

SCENES: dict[str, SceneConfig] = {s.name: s for s in (COUNTER, KITCHEN_STATION)}


def get_scene(name: str) -> SceneConfig:
    return SCENES[name]

# Environments 2 and 3 (branch envs): ADDED scenes, registered here so get_scene / collect.scene select them by name.
# Environment 1 (COUNTER) and every object above are untouched (regression: scripts/envs/env1_fingerprint.py).
from cove.envs.scenes_extra import EXTRA_SCENES  # noqa: E402  (needs the classes above)

SCENES.update(EXTRA_SCENES)
