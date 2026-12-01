"""Environments 2 and 3 (branch envs): 'pantry' and 'kitchen' scenes, selected by name like 'counter'.

ADDED alongside environment 1 (cove/envs/scenes.py: COUNTER), never by editing it: scenes.py registers these
in ``SCENES`` at import time, and a data config picks one with ``collect.scene`` (configs/env2/, configs/env3/).
Same robot, same skill library (cove/skills/round2_library), same predicate DSL and disturbance kinds.

``StyledSceneConfig`` is a ``SceneConfig`` plus a ``SceneStyle`` (render-only: counter / backdrop / floor colours,
light pose and tint, dome light, optional MDL counter material, visual-only decor geometry). The Isaac adapter
(``isaac_scene.spec_from_config``) builds a ``StyledIsaacSceneSpec`` only for configs that carry a style, so
environment 1's ``IsaacSceneSpec`` (and everything built from it) is bit-identical to round two's.

Constraints the object catalogs respect (from the skill code, not changed here):
- graspables are <= 6.6 cm across the grasp axis (Franka hand opens 8 cm; the 7 cm mug is the tight-fit limit);
- containers the skills lower INTO must have a category in scripted.HOLLOW_CATEGORIES (bin, sink, basket, box,
  drawer, pot, tray); every other static container is a solid support (objects are set on its top);
- so no graspable uses the category "box" (it would be treated as hollow when stacked on): boxes are "carton" /
  "lunchbox";
- upright(obj) is offered only for scripted ORIENTABLE_CATEGORIES (mug, cup, glass, bottle, jar, can, vase).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from cove.envs.scenes import CameraSpec, ObjectSpec, Randomization, SceneConfig, Subgoal, TaskSpec


@dataclass(frozen=True)
class Decor:
    """Visual-only geometry (never in SceneInfo, never seen by predicates / skills / planner vocabulary)."""

    name: str
    shape: str  # box | cylinder | sphere
    size: tuple[float, float, float]  # full extents (cylinder: diameter, diameter, height)
    pos: tuple[float, float, float]  # env-local centre
    color: tuple[float, float, float]
    yaw: float = 0.0
    roughness: float = 0.6
    metallic: float = 0.0
    collide: bool = False  # static collider (only for decor the arm can never reach)
    parent: str | None = None  # object name: the decor is a child prim of that (static) object and moves with it
                               # (move_target, fixture jitter); ``pos`` is then relative to the object's centre


@dataclass(frozen=True)
class SceneStyle:
    counter_color: tuple[float, float, float] = (0.75, 0.68, 0.55)
    counter_roughness: float = 0.7
    counter_mdl: str | None = None  # Isaac nucleus-relative MDL path ("{NVIDIA_NUCLEUS_DIR}/...") or None
    cabinet_color: tuple[float, float, float] | None = None  # None -> counter colour
    backdrop_color: tuple[float, float, float] = (0.85, 0.85, 0.82)
    floor_color: tuple[float, float, float] | None = None  # None -> Isaac's default grid ground plane
    dome_intensity: float = 800.0
    dome_color: tuple[float, float, float] = (0.9, 0.9, 0.95)
    light_pos: tuple[float, float, float] | None = None  # env-local; None -> env 1's (cx - 0.2, 0.3, tz + 1.2)
    light_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)  # multiplies the per-episode light colour
    decor: tuple[Decor, ...] = ()


@dataclass(frozen=True)
class StyledSceneConfig(SceneConfig):
    style: SceneStyle = field(default_factory=SceneStyle)
    env_id: str = ""  # "env2" | "env3"
    robot: str = "franka"  # cove/envs/robots.py name (user 2026-11-30: envs 2/3 must NOT use the Franka)


# ------------------------------------------------------------------------------------------------ helpers
def _at(x: float, y: float, h: float, tz: float) -> tuple[float, float, float]:
    return (x, y, tz + 0.5 * h)



# ================================================================================================ env 2: pantry
PANTRY_Z = 0.80  # lower counter than env 1 (0.90)


def _p(x: float, y: float, h: float) -> tuple[float, float, float]:
    return _at(x, y, h, PANTRY_Z)


PANTRY = StyledSceneConfig(
    name="pantry",
    env_id="env2",
    robot="jaco2",  # boss 2026-11-30: no Franka; UR10e+Robotiq and OpenArm were dead ends (cove/envs/robots.py)
    table_z=PANTRY_Z,
    counter_center_xy=(0.56, 0.0),
    counter_size_xy=(0.80, 1.10),
    ee_home=(0.44, 0.0, PANTRY_Z + 0.30),
    objects=(
        # fixtures (placed first)
        ObjectSpec("basket_0", "basket", (0.20, 0.17, 0.09), _p(0.58, 0.28, 0.09), "open_box", colors=("wood",),
                   static=True, graspable=False, container=True, mass=1.0),
        ObjectSpec("tray_0", "tray", (0.18, 0.15, 0.025), _p(0.40, -0.29, 0.025), "open_box", colors=("blue",),
                   static=True, graspable=False, container=True, mass=0.8),
        ObjectSpec("rack_low_0", "rack", (0.13, 0.15, 0.06), _p(0.75, -0.07, 0.06), colors=("steel",),
                   static=True, graspable=False, container=True, mass=3.0, label="lower rack level"),
        ObjectSpec("rack_high_0", "rack", (0.13, 0.15, 0.13), _p(0.75, -0.28, 0.13), colors=("steel",),
                   static=True, graspable=False, container=True, mass=3.0, label="upper rack level"),
        # graspables
        ObjectSpec("can_0", "can", (0.066, 0.066, 0.11), _p(0.48, 0.07, 0.11), "cylinder", pos_jitter=(0.07, 0.09),
                   colors=("red", "green", "yellow", "white"), mass=0.25),
        ObjectSpec("carton_0", "carton", (0.05, 0.05, 0.07), _p(0.60, 0.04, 0.07), pos_jitter=(0.05, 0.06),
                   colors=("orange", "purple", "cyan", "pink"), mass=0.12),
        ObjectSpec("carton_1", "carton", (0.065, 0.065, 0.06), _p(0.43, -0.11, 0.06), pos_jitter=(0.04, 0.05),
                   colors=("yellow", "green", "blue", "white"), mass=0.15),
        ObjectSpec("jar_0", "jar", (0.064, 0.064, 0.085), _p(0.35, 0.13, 0.085), "cylinder", pos_jitter=(0.04, 0.05),
                   colors=("green", "orange", "white", "brown"), mass=0.30),
        ObjectSpec("tin_0", "tin", (0.065, 0.065, 0.05), _p(0.57, -0.15, 0.05), "cylinder", pos_jitter=(0.04, 0.04),
                   colors=("steel", "red", "blue", "yellow"), mass=0.15),
        # distractor (never in a goal)
        ObjectSpec("bowl_0", "bowl", (0.075, 0.075, 0.04), _p(0.31, -0.03, 0.04), "cylinder", pos_jitter=(0.03, 0.05),
                   colors=("white", "black", "pink"), present_prob=0.5, mass=0.25, container=True),
    ),
    workspace_lo=(0.26, -0.40, PANTRY_Z + 0.005),
    workspace_hi=(0.84, 0.40, PANTRY_Z + 0.50),
    randomization=Randomization(obj_xy_margin=0.05, light_gain_range=(0.6, 1.4), fixture_xy_jitter=0.02),
    # right-shoulder rig (env 1: left shoulder), a little lower and narrower
    camera=CameraSpec(head_pos=(0.02, -0.42, PANTRY_Z + 0.70), look_at=(0.58, 0.06, PANTRY_Z), hfov_deg=80.0),
    style=SceneStyle(
        counter_color=(0.55, 0.38, 0.22),  # dark wood
        counter_roughness=0.55,
        cabinet_color=(0.32, 0.22, 0.14),
        backdrop_color=(0.70, 0.78, 0.72),  # sage green walls
        floor_color=(0.42, 0.40, 0.36),
        dome_intensity=650.0, dome_color=(0.95, 0.92, 0.85),
        light_pos=(0.35, -0.35, PANTRY_Z + 1.25),
        light_tint=(1.0, 0.93, 0.82),  # warm
        decor=(
            # pantry wall shelving behind the counter (out of reach: x > 0.96)
            Decor("pshelf_lo", "box", (0.22, 1.00, 0.02), (1.08, 0.0, PANTRY_Z + 0.35), (0.45, 0.31, 0.18)),
            Decor("pshelf_hi", "box", (0.22, 1.00, 0.02), (1.08, 0.0, PANTRY_Z + 0.70), (0.45, 0.31, 0.18)),
            Decor("pjar_a", "cylinder", (0.08, 0.08, 0.14), (1.08, -0.30, PANTRY_Z + 0.43), (0.85, 0.55, 0.20)),
            Decor("pjar_b", "cylinder", (0.07, 0.07, 0.12), (1.08, -0.15, PANTRY_Z + 0.42), (0.30, 0.55, 0.25)),
            Decor("pbox_a", "box", (0.06, 0.14, 0.20), (1.08, 0.10, PANTRY_Z + 0.46), (0.80, 0.20, 0.20)),
            Decor("pbox_b", "box", (0.06, 0.12, 0.16), (1.08, 0.30, PANTRY_Z + 0.44), (0.95, 0.80, 0.30)),
            Decor("pjar_c", "cylinder", (0.09, 0.09, 0.10), (1.08, -0.20, PANTRY_Z + 0.76), (0.75, 0.75, 0.85)),
            Decor("pbox_c", "box", (0.06, 0.16, 0.14), (1.08, 0.20, PANTRY_Z + 0.78), (0.25, 0.35, 0.70)),
        ),
    ),
    tasks=(
        TaskSpec("can_in_basket", "Put the {can_0} in the basket.", (
            Subgoal("Grasp the {can_0}.", "holding(can_0)"),
            Subgoal("Carry the {can_0} over the basket.", "holding(can_0) & above(can_0,basket_0,0.0)"),
            Subgoal("Release the {can_0} into the basket.", "in(can_0,basket_0) & ~holding(any)"),
        )),
        TaskSpec("stack_cartons", "Stack the {carton_0} on the {carton_1}.", (
            Subgoal("Grasp the {carton_0}.", "holding(carton_0)"),
            Subgoal("Hold the {carton_0} above the {carton_1}.", "holding(carton_0) & above(carton_0,carton_1,0.005)"),
            Subgoal("Place the {carton_0} on the {carton_1}.", "on(carton_0,carton_1) & ~holding(any)"),
        )),
        TaskSpec("jar_on_tray", "Put the {jar_0} upright on the tray.", (
            Subgoal("Grasp the {jar_0}.", "holding(jar_0) & ~tipped(jar_0)"),
            Subgoal("Place the {jar_0} on the tray.", "in(jar_0,tray_0) & upright(jar_0) & ~holding(any)"),
        )),
        TaskSpec("tin_to_rack", "Put the {tin_0} on the upper rack level.", (
            Subgoal("Grasp the {tin_0}.", "holding(tin_0)"),
            Subgoal("Place the {tin_0} on the upper rack level.", "in(tin_0,rack_high_0) & ~holding(any)"),
        )),
    ),
)

# ================================================================================================ env 3: kitchen
KITCHEN_Z = 0.92  # higher counter than env 1 (0.90) and env 2 (0.80)
SHELF_DZ = 0.24  # wall-shelf board height above the counter (open shelf of a wall cabinet)


def _k(x: float, y: float, h: float) -> tuple[float, float, float]:
    return _at(x, y, h, KITCHEN_Z)


_STEEL = (0.62, 0.65, 0.70)

def _kitchen() -> StyledSceneConfig:
    sh_x, sh_y, sh_z = 0.80, 0.20, KITCHEN_Z + SHELF_DZ
    sink = (0.64, -0.31)
    return StyledSceneConfig(
        name="kitchen",
        env_id="env3",
        robot="galbot",  # boss 2026-11-30: a humanoid; Galbot One Charlie left arm (cove/envs/robots.py), base pinned
        table_z=KITCHEN_Z,
        counter_center_xy=(0.58, 0.0),
        counter_size_xy=(0.90, 1.30),
        ee_home=(0.45, 0.0, KITCHEN_Z + 0.30),
        objects=(
            # fixtures
            ObjectSpec("sink_0", "sink", (0.22, 0.26, 0.12), _k(*sink, 0.12), "open_box", colors=("steel",),
                       static=True, graspable=False, container=True, mass=10.0),
            ObjectSpec("rack_0", "rack", (0.16, 0.20, 0.03), _k(0.42, 0.33, 0.03), colors=("white",),
                       static=True, graspable=False, container=True, mass=2.0, label="drying rack"),
            ObjectSpec("shelf_0", "shelf", (0.14, 0.30, 0.02), (sh_x, sh_y, sh_z), colors=("wood",),
                       static=True, graspable=False, container=True, mass=5.0, label="cabinet shelf"),
            ObjectSpec("stove_0", "stove", (0.18, 0.18, 0.012), _k(0.35, -0.31, 0.012), colors=("black",),
                       static=True, graspable=False, container=True, mass=5.0, label="stove top"),
            ObjectSpec("board_0", "cutting_board", (0.13, 0.20, 0.015), _k(0.29, 0.05, 0.015), colors=("wood",),
                       static=True, graspable=False, container=True, mass=1.0, label="cutting board"),
            # graspables (goal objects)
            ObjectSpec("cup_0", "cup", (0.065, 0.065, 0.09), _k(0.50, 0.00, 0.09), "cylinder", pos_jitter=(0.06, 0.08),
                       colors=("red", "blue", "white", "yellow"), mass=0.25),
            ObjectSpec("glass_0", "glass", (0.06, 0.06, 0.11), _k(0.42, -0.13, 0.11), "cylinder",
                       pos_jitter=(0.04, 0.05), colors=("cyan", "white", "green"), mass=0.25),
            # task change 2026-12-01 (boss): bottle_to_shelf -> jar_to_shelf. The 16 cm bottle released on the 14 cm
            # deep shelf toppled off in the RL seam chain (2/64 on the shelf, 33 fell to the floor, 29 tipped on the
            # counter); no other task uses the bottle, so it is removed. A squat jar (6 x 8 cm) replaces it.
            ObjectSpec("jar_0", "jar", (0.06, 0.06, 0.08), _k(0.62, 0.05, 0.08), "cylinder",
                       pos_jitter=(0.05, 0.06), colors=("green", "brown", "blue", "orange"), mass=0.30),
            ObjectSpec("lunchbox_0", "lunchbox", (0.06, 0.06, 0.045), _k(0.44, 0.16, 0.045), pos_jitter=(0.04, 0.04),
                       colors=("pink", "orange", "purple", "red"), mass=0.12),
            ObjectSpec("lunchbox_1", "lunchbox", (0.08, 0.08, 0.05), _k(0.60, 0.21, 0.05), pos_jitter=(0.03, 0.03),
                       colors=("blue", "green", "yellow", "white"), mass=0.20),
            # distractors (never part of a goal)
            ObjectSpec("apple_0", "apple", (0.07, 0.07, 0.07), _k(0.32, -0.13, 0.07), "sphere", pos_jitter=(0.03, 0.04),
                       colors=("red", "green"), present_prob=0.7, mass=0.18),
            ObjectSpec("sponge_0", "sponge", (0.07, 0.045, 0.025), _k(0.71, -0.10, 0.025), pos_jitter=(0.03, 0.03),
                       colors=("yellow", "green"), present_prob=0.7, mass=0.03),
            ObjectSpec("soap_0", "soap_bottle", (0.05, 0.035, 0.13), _k(0.76, -0.02, 0.13), pos_jitter=(0.02, 0.03),
                       colors=("purple", "cyan", "orange"), present_prob=0.6, mass=0.25, label="dish soap bottle"),
        ),
        workspace_lo=(0.25, -0.46, KITCHEN_Z + 0.005),
        workspace_hi=(0.88, 0.46, KITCHEN_Z + 0.52),
        randomization=Randomization(obj_xy_margin=0.04, light_gain_range=(0.7, 1.5), min_obj_separation=0.025,
                                    fixture_xy_jitter=0.02),
        # higher, more central head rig with a wider look-down angle
        camera=CameraSpec(head_pos=(0.00, 0.36, KITCHEN_Z + 0.82), look_at=(0.60, -0.04, KITCHEN_Z + 0.04),
                          hfov_deg=85.0),
        style=SceneStyle(
            counter_color=(0.88, 0.87, 0.84),  # light stone
            counter_roughness=0.35,
            cabinet_color=(0.20, 0.30, 0.45),  # navy base cabinets
            backdrop_color=(0.93, 0.92, 0.88),  # tiled-white walls
            floor_color=(0.55, 0.50, 0.45),
            dome_intensity=900.0, dome_color=(0.92, 0.95, 1.0),
            light_pos=(0.55, 0.10, KITCHEN_Z + 1.10),
            light_tint=(0.92, 0.96, 1.0),  # cool daylight
            decor=(
                # wall cabinet around the open shelf: side panels + top + back (visual only, children of shelf_0)
                Decor("cab_side_l", "box", (0.16, 0.015, 0.36), (0.0, 0.16, 0.17), (0.92, 0.92, 0.90), parent="shelf_0"),
                Decor("cab_side_r", "box", (0.16, 0.015, 0.36), (0.0, -0.16, 0.17), (0.92, 0.92, 0.90), parent="shelf_0"),
                Decor("cab_top", "box", (0.16, 0.335, 0.02), (0.0, 0.0, 0.35), (0.92, 0.92, 0.90), parent="shelf_0"),
                Decor("cab_back", "box", (0.01, 0.335, 0.36), (0.075, 0.0, 0.17), (0.85, 0.85, 0.82), parent="shelf_0"),
                # backsplash strip along the back edge of the counter
                Decor("backsplash", "box", (0.01, 1.30, 0.12), (1.025, 0.0, KITCHEN_Z + 0.06), (0.70, 0.80, 0.85)),
                # faucet behind the sink basin (children of sink_0)
                Decor("faucet_post", "cylinder", (0.025, 0.025, 0.22), (0.15, 0.0, 0.05), _STEEL,
                      metallic=0.8, roughness=0.3, parent="sink_0"),
                Decor("faucet_arm", "box", (0.12, 0.02, 0.02), (0.10, 0.0, 0.155), _STEEL,
                      metallic=0.8, roughness=0.3, parent="sink_0"),
                # stove burners (thin dark-red discs on the stove top)
                Decor("burner_a", "cylinder", (0.06, 0.06, 0.002), (-0.04, -0.04, 0.007), (0.35, 0.08, 0.06),
                      parent="stove_0"),
                Decor("burner_b", "cylinder", (0.06, 0.06, 0.002), (0.04, 0.04, 0.007), (0.35, 0.08, 0.06),
                      parent="stove_0"),
                # drying-rack slats (thin bars on the rack top)
                Decor("slat_a", "box", (0.16, 0.008, 0.006), (0.0, -0.06, 0.018), (0.80, 0.80, 0.80), parent="rack_0"),
                Decor("slat_b", "box", (0.16, 0.008, 0.006), (0.0, 0.0, 0.018), (0.80, 0.80, 0.80), parent="rack_0"),
                Decor("slat_c", "box", (0.16, 0.008, 0.006), (0.0, 0.06, 0.018), (0.80, 0.80, 0.80), parent="rack_0"),
                # out-of-reach counter clutter (x > 0.92): kettle, knife block, fruit bowl
                Decor("kettle", "cylinder", (0.14, 0.14, 0.18), (0.96, -0.05, KITCHEN_Z + 0.09), (0.75, 0.15, 0.12),
                      metallic=0.3),
                Decor("knife_block", "box", (0.08, 0.12, 0.20), (0.96, 0.42, KITCHEN_Z + 0.10), (0.35, 0.22, 0.12)),
                Decor("fruit_bowl", "cylinder", (0.18, 0.18, 0.06), (0.96, -0.50, KITCHEN_Z + 0.03), (0.90, 0.85, 0.70)),
            ),
        ),
        tasks=(
            TaskSpec("cup_in_sink", "Put the {cup_0} in the sink.", (
                Subgoal("Grasp the {cup_0}.", "holding(cup_0)"),
                Subgoal("Carry the {cup_0} over the sink.", "holding(cup_0) & above(cup_0,sink_0,0.0)"),
                Subgoal("Release the {cup_0} into the sink.", "in(cup_0,sink_0) & ~holding(any)"),
            )),
            TaskSpec("glass_on_rack", "Put the {glass_0} upright on the drying rack.", (
                Subgoal("Grasp the {glass_0}.", "holding(glass_0) & ~tipped(glass_0)"),
                Subgoal("Place the {glass_0} on the drying rack.",
                        "in(glass_0,rack_0) & upright(glass_0) & ~holding(any)"),
            )),
            TaskSpec("jar_to_shelf", "Put the {jar_0} on the cabinet shelf.", (
                Subgoal("Grasp the {jar_0}.", "holding(jar_0)"),
                Subgoal("Place the {jar_0} on the cabinet shelf.", "in(jar_0,shelf_0) & ~holding(any)"),
            )),
            TaskSpec("stack_lunchboxes", "Stack the {lunchbox_0} on the {lunchbox_1}.", (
                Subgoal("Grasp the {lunchbox_0}.", "holding(lunchbox_0)"),
                Subgoal("Hold the {lunchbox_0} above the {lunchbox_1}.",
                        "holding(lunchbox_0) & above(lunchbox_0,lunchbox_1,0.005)"),
                Subgoal("Place the {lunchbox_0} on the {lunchbox_1}.", "on(lunchbox_0,lunchbox_1) & ~holding(any)"),
            )),
        ),
    )


KITCHEN = _kitchen()

EXTRA_SCENES: dict[str, SceneConfig] = {s.name: s for s in (PANTRY, KITCHEN)}
ENV_IDS: dict[str, str] = {"env2": "pantry", "env3": "kitchen"}
