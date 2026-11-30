"""Non-Franka robots for environments 2/3 (branch envs), selected by the scene config's ``robot`` field.

Environment 1 never reaches this module: a scene without ``robot`` (or ``robot == "franka"``) builds the Franka
exactly as in round two (cove/envs/isaac.py keeps its original code path for it).

Interface kept identical to the Franka (cove/core/types.py, cove/envs/isaac.py):
- action: a[:3]*0.01 m and a[3:6]*0.05 rad TCP delta per 50 Hz control step (differential IK, DLS), a[6] -> absolute
  gripper OPENING target (a6 + 1) / 2 * 0.08 m, i.e. the Franka's 0..8 cm;
- ``ee_pos`` = TCP (point between the finger pads), ``ee_quat`` = a TCP frame with the Franka hand's convention
  (z = approach direction, y = finger-closing axis), so ``EE_DOWN`` = (0, 1, 0, 0) points the gripper down;
- ``gripper_width`` = measured opening between the pads, NORMALISED to the Franka's range: reported = measured *
  0.08 / max_opening (UR10e + 2F-85: 0.08 / 0.087), so fully open reads 8.0 cm and closed 0 on every robot; the action's
  width target is mapped the same way (target_physical = target * max_opening / 0.08). The proprioception text
  ("w<cm>") therefore has the same range on every robot; widths in cm are Franka-equivalent, not physical;
- ``joint_pos`` = the arm joints followed by two pseudo finger columns (width / 2 each), so ``joint_pos[-2:].sum()``
  is the width as on the Franka (9 columns there; 6 + 2 = 8 on the UR10e).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RobotSpec:
    name: str
    asset: str  # "module:ATTR" of an isaaclab ArticulationCfg
    arm_joints: str  # regex (preserve_order) of the arm joints the IK drives
    drive_joints: str  # regex of the gripper joint(s) we command (others are passive / mimic)
    hand_body: str  # body the TCP is rigidly attached to
    tcp_offset: tuple[float, float, float]  # TCP in the hand-body frame (m)
    # per commanded joint (find_joints order): target = sign * drive value. Robotiq: all six linkage joints get
    # consistent targets (as Isaac Lab's gear-assembly task does); driving only finger_joint let the linkage fight
    # the drive and pushed the wrist (box 2)
    drive_signs: tuple[float, ...] = (1.0,)
    tcp_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # hand -> Franka-convention TCP frame (wxyz)
    # gripper opening: measured from two pad-carrying bodies along the TCP y axis:
    #   width = width_c - (y_left - y_right)   (y in the TCP frame, metres)
    pad_bodies: tuple[str, ...] = ("", "")  # empty: opening = sum of the drive joints (prismatic fingers, Franka-like);
    # 3 bodies (thumb, finger, finger): width_c - (y_thumb - mean(y_finger)) ... see isaac.IsaacSim._width_now
    pad_sign: float = 1.0  # +1: width = width_c - (y_0 - y_1); -1: width = (y_0 - y_1) - width_c
    # optional piecewise-linear calibration (separation m -> Franka-equivalent opening m), replaces width_c/scale
    sep_table: tuple[tuple[float, float], ...] = ()
    width_c: float = 0.0
    # command map: (opening m, drive joint value) pairs, opening decreasing; linear interpolation between them
    cmd_table: tuple[tuple[float, float], ...] = ()
    grip_squeeze: float = 0.01  # latched-grasp squeeze below the measured opening (m), as IsaacSimCfg.grip_squeeze
    seed_joint_pos: dict = field(default_factory=dict)  # IK seed for the home calibration (merged into the asset's)
    base_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)  # added to (0, 0, table_z)
    fix_root: bool = True
    disable_gravity: bool | None = None  # None: as the asset says
    max_opening: float = 0.08  # physical full opening (m); reported/commanded widths are scaled by 0.08 / this
    # skill parameter: the deepest the TCP may go below an object's top when grasping (fingers shorter than the
    # Franka's: the palm hits a tall object's top before the TCP reaches its centre). None = no limit (Franka).
    finger_depth: float | None = None
    actuator_overrides: dict = field(default_factory=dict)  # actuator group -> {field: value} (ImplicitActuatorCfg)
    # approach-pose retune: the physical gripper is pitched by this angle about the closing (TCP y) axis relative to
    # the skills' "pointing down" TCP frame (robots whose wrists cannot point straight down over the counter)
    approach_pitch_deg: float = 0.0
    nullspace_gain: float = 0.0  # >0: null-space pull of the IK toward the home posture (redundant arms)
    latch_vel: float = 0.02  # m/s: the grip latch counts the fingers as blocked below this opening rate (Franka: 0.02)

    @property
    def width_scale(self) -> float:
        """Franka-equivalent width per physical metre."""
        return 0.08 / self.max_opening


# UR10e + Robotiq 2F-85 (isaaclab_assets UR10e_ROBOTIQ_2F_85_CFG; asset used by Isaac Lab's gear-assembly task).
# Geometry measured on box 2 (scripts/envs/robot_probe.py, 2026-11-30): in base_link_0 (the Robotiq base) frame
# z is the approach axis and y the closing axis (= Franka hand convention); the inner-finger links stay parallel
# and their origins sit at y = +-s/2 with s = 0.0148 / 0.0310 / 0.0486 / 0.0666 / 0.0848 m at finger_joint =
# 0.16 / 0.32 / 0.48 / 0.64 / 0.80 rad; the fingertip pad's inner face is 0.0435 m inside the link origin and the
# pad centre is ~0.13 m along z from the link origin; so opening = 0.087 - s and the TCP is ~0.136 m along z.
UR10E_2F85 = RobotSpec(
    name="ur10e_2f85",
    asset="isaaclab_assets.robots.universal_robots:UR10e_ROBOTIQ_2F_85_CFG",
    arm_joints="shoulder_pan_joint|shoulder_lift_joint|elbow_joint|wrist_1_joint|wrist_2_joint|wrist_3_joint",
    drive_joints="finger_joint|right_outer_knuckle_joint|left_inner_finger_joint|right_inner_finger_joint|"
                 "left_inner_finger_knuckle_joint|right_inner_finger_knuckle_joint",
    drive_signs=(1.0, 1.0, -1.0, 1.0, -1.0, -1.0),
    hand_body="base_link_0",
    tcp_offset=(0.0, 0.0, 0.136),
    pad_bodies=("left_inner_finger", "right_inner_finger"),
    width_c=0.087,
    # (no entry at the 0.8203 rad joint limit: driving the 4-bar linkage into its limit made the arm drift on box 2)
    cmd_table=((0.087, 0.0), (0.0722, 0.16), (0.0560, 0.32), (0.0384, 0.48), (0.0204, 0.64), (0.0022, 0.78)),
    grip_squeeze=0.04,
    max_opening=0.087,
    # box 2: descending onto the 11 cm can stalled with the TCP 4.3 cm below its top (palm on the can)
    finger_depth=0.035,
    # the asset's drive (stiffness 11.25, velocity limit 1 rad/s) closed 8 mm in 0.4 s on box 2 and the latch took
    # that slow closing for contact; a Robotiq 2F-85 closes at up to 150 mm/s and grips with 20-235 N
    # arm: high-PD like the Franka's FRANKA_PANDA_HIGH_PD_CFG (gravity is disabled in this asset): with the asset gains
    # (wrist 216 Nm/rad) closing the gripper turned wrist_2 by 0.2 rad and dragged the TCP 30 cm (box 2)
    actuator_overrides={"gripper_drive": {"stiffness": 40.0, "damping": 1.0, "velocity_limit_sim": 3.0,
                                          "effort_limit_sim": 10.0},
                        "gripper_finger": {"stiffness": 10.0, "damping": 0.05, "velocity_limit_sim": 10.0,
                                           "effort_limit_sim": 10.0},
                        "shoulder": {"stiffness": 8000.0, "damping": 400.0},
                        "elbow": {"stiffness": 6000.0, "damping": 300.0},
                        "wrist": {"stiffness": 4000.0, "damping": 200.0}},
    latch_vel=0.004,
    seed_joint_pos={"shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.5, "elbow_joint": 1.7,
                    "wrist_1_joint": -1.5708, "wrist_2_joint": -1.5708, "wrist_3_joint": 0.0},
    base_pos=(-0.30, 0.0, 0.0),  # -0.10 folded the arm so tightly that a finger pressed on the forearm (box 2)
)

# DEAD END (kept for the record; boss 2026-11-30: dropped, no kinematic/joint-write gripper). Measured on box 2 with the
# arm commanded to hold still while the 2F-85 closes in free air: asset gripper gains -> finger_joint stops at 0.16 rad
# (of 0.80); finger_joint drive 400/effort 50 -> wrist_2 turned ~2 rad and the TCP thrown ~45 cm in 1 s; all six
# linkage joints driven with the gear-assembly sign map (gains 10-200) -> stall at ~0.39 rad and 2-45 cm TCP drift;
# gear-assembly gains, finger_joint only -> stall at 0.40 rad, wrist_2 +0.08 rad, TCP drift 2.2 cm. The mimic / loop
# joints lag the drive (right side 0.50 vs left 0.61 rad) and push the wrist. Privileged grasp(can) 0/16.

# OpenArm unimanual (isaaclab_assets OPENARM_UNI_HIGH_PD_CFG: high-PD arm, gravity off, as for differential IK;
# Isaac Lab ships a lift task for it). Measured on box 2: openarm_hand frame z = approach, y = closing axis (Franka
# convention); two prismatic fingers 0..0.044 m each, the finger links' inner faces sit 0.8 mm inside the joint value
# (opening = q1 + q2 - 0.0016 m ~ q1 + q2, max 0.088 m); the finger collision meshes span z 0.011..0.0955 m in the
# hand frame -> TCP 0.075 m (lower part of the pads, 2 cm above the tips), palm 0.064 m above the TCP.
OPENARM = RobotSpec(
    name="openarm",
    asset="isaaclab_assets.robots.openarm:OPENARM_UNI_HIGH_PD_CFG",
    arm_joints="openarm_joint[1-7]",
    drive_joints="openarm_finger_joint1|openarm_finger_joint2",
    drive_signs=(1.0, 1.0),
    hand_body="openarm_hand",
    tcp_offset=(0.0, 0.0, 0.075),
    cmd_table=((0.088, 0.044), (0.0, 0.0)),  # opening -> per-finger joint value
    grip_squeeze=0.01,
    max_opening=0.088,
    finger_depth=0.05,
    seed_joint_pos={},  # the asset's default (j1 1.57, j3 -1.57, j4 1.57; Isaac Lab's lift-task start pose)
    base_pos=(0.0, 0.0, 0.12),
    nullspace_gain=0.05,
    actuator_overrides={},
)

# OpenArm DEAD END (boss 2026-11-30): reach_map with the gripper pointing down, 1 cm / 5 deg tolerance: base at counter
# height ~6/63 cells at yaw 0; mounted +0.35 m nothing at counter level; +0.12 m with null-space posture: only
# x 0.10-0.30, y -0.10..0.30 at yaw 90 and 0 cells at yaw 0; home (0.44, 0, +0.30) missed by 2.6 cm / 30 deg.

# Kinova Jaco2 N7S300 (7-DoF, ~0.9 m reach, underactuated 3-finger hand: finger_1 opposes fingers 2 and 3).
# Measured on box 2: in j2n7s300_end_effector the fingertips lie near z = 0 and close along the frame's x axis
# (tip_1 at +x, tips 2/3 at -x, y +-0.025); so the Franka-convention TCP frame is the end-effector frame turned
# -90 deg about z (TCP y = hand x). Opening = gap between tip_1 and the mean of tips 2/3 along that axis minus the
# pads (width_c), calibrated on grasped objects of known width.
JACO2 = RobotSpec(
    name="jaco2",
    asset="isaaclab_assets.robots.kinova:KINOVA_JACO2_N7S300_CFG",
    arm_joints="j2n7s300_joint_[1-7]",
    drive_joints="j2n7s300_joint_finger_[1-3]|j2n7s300_joint_finger_tip_[1-3]",
    drive_signs=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    hand_body="j2n7s300_end_effector",
    tcp_offset=(0.03, 0.0, 0.03),  # pad centre: ~3 cm beyond the end-effector origin and ~3 cm toward the thumb (a 5 cm carton settled 3.6 cm off a centred TCP, box 2)
    tcp_quat=(0.70710678, 0.0, 0.0, -0.70710678),
    pad_bodies=("j2n7s300_link_finger_tip_1", "j2n7s300_link_finger_tip_2", "j2n7s300_link_finger_tip_3"),
    pad_sign=-1.0,
    # tip separation along the closing axis, measured: 0.1204 fully open (finger joints 0.2), 0.1025 on a 5 cm carton,
    # <= 0.045 closed on nothing -> Franka-equivalent opening 0.08 / 0.046 / 0 (reads just under the object's width
    # when holding it, as the Franka's does)
    sep_table=((0.045, 0.0), (0.1025, 0.046), (0.1204, 0.08)),
    cmd_table=((0.08, 0.2), (0.0, 1.4)),  # Franka-equivalent opening -> finger (and tip) joint value
    grip_squeeze=0.02,
    max_opening=0.08,
    finger_depth=0.05,
    seed_joint_pos={"j2n7s300_joint_1": 0.0, "j2n7s300_joint_2": 3.6, "j2n7s300_joint_3": 0.0,
                    "j2n7s300_joint_4": 1.2, "j2n7s300_joint_5": 0.0, "j2n7s300_joint_6": 2.2,
                    "j2n7s300_joint_7": 0.0},
    base_pos=(0.05, 0.0, 0.0),
    disable_gravity=True,
    nullspace_gain=0.05,
    actuator_overrides={"arm": {"stiffness": 400.0, "damping": 80.0},
                        "gripper": {"stiffness": 40.0, "damping": 1.0, "effort_limit_sim": 10.0}},
    latch_vel=0.004,
)

# Galbot One Charlie (wheeled humanoid upper body; isaaclab_assets GALBOT_ONE_CHARLIE_CFG, used by Isaac Lab's
# cube-stacking task). Base PINNED (fix_root_link; no locomotion, no balance control), left arm (7 joints) with its
# parallel jaw (two prismatic fingers 0..0.045 m); right arm (suction cup) and legs/head held at the asset's default.
# Measured on box 2: left_gripper_tcp_link has x = approach (gripper base 0.231 m behind), y = closing axis (finger
# links at y = +-q), fingertips ~2 cm beyond it; so the Franka-convention TCP frame is that link turned +90 deg about y.
# Opening = q_left + q_right (max 0.09 m). Base placement as in the Isaac Lab stack task (0.6 m behind, 0.8 m below
# the table top).
GALBOT = RobotSpec(
    name="galbot",
    asset="isaaclab_assets.robots.galbot:GALBOT_ONE_CHARLIE_CFG",
    # option (A), boss 2026-11-30: IK over the torso ("waist": the 4 leg/torso joints lift and pitch the upper body)
    # + the left arm, with the null-space posture task; arm-only IK reached 0-8 of 49 counter cells on box 1
    arm_joints="leg_joint[1-4]|left_arm_joint[1-7]",
    drive_joints="left_gripper_left_joint|left_gripper_right_joint",
    drive_signs=(1.0, 1.0),
    hand_body="left_gripper_tcp_link",
    tcp_offset=(0.0, 0.0, 0.0),
    tcp_quat=(0.70710678, 0.0, 0.70710678, 0.0),
    cmd_table=((0.09, 0.045), (0.0, 0.0)),
    grip_squeeze=0.02,
    max_opening=0.09,
    finger_depth=0.08,
    # the asset's gripper gains (USD defaults) closed on a 6.5 cm cup but let it slip on lift (box 1); ~40 N per
    # finger, within a parallel jaw's usual range
    actuator_overrides={"left_gripper": {"stiffness": 2000.0, "damping": 100.0, "effort_limit_sim": 40.0}},
    latch_vel=0.004,
    seed_joint_pos={},
    # torso placed so the left shoulder (0.695 m above the base, 0.107 m ahead, 0.206 m left) sits ~0.35 m above the
    # counter top, ~0.05 m behind the counter edge, over y = 0 (the Isaac Lab stack-task placement, 0.6 m behind and
    # 0.8 m below the table top, left the arm stuck 0.2-1.0 m from every counter target on box 1)
    base_pos=(-0.15, -0.20, -0.345),
    nullspace_gain=0.05,
)

# Fourier GR1T2 (6-dof dexterous hands), REACH PROBE ONLY so far: pinned base, right arm (7 joints), hand frame
# right_hand_pitch_link (fingers along -z at the zero pose, arm hanging); TCP = palm centre ~0.10 m below the wrist,
# turned 180 deg about x so the skills' "down" points the fingers down. The finger synergy is a placeholder.
GR1T2 = RobotSpec(
    name="gr1t2",
    asset="isaaclab_assets.robots.fourier:GR1T2_HIGH_PD_CFG",
    arm_joints="right_shoulder_pitch_joint|right_shoulder_roll_joint|right_shoulder_yaw_joint|right_elbow_pitch_joint|"
               "right_wrist_yaw_joint|right_wrist_roll_joint|right_wrist_pitch_joint",
    drive_joints="R_index_proximal_joint|R_middle_proximal_joint",
    drive_signs=(-1.0, -1.0),
    hand_body="right_hand_pitch_link",
    tcp_offset=(0.0, 0.0, -0.10),
    tcp_quat=(0.0, 1.0, 0.0, 0.0),
    cmd_table=((0.08, 0.0), (0.0, 0.78)),
    max_opening=0.08,
    finger_depth=0.06,
    seed_joint_pos={"right_shoulder_pitch_joint": -0.6, "right_elbow_pitch_joint": -1.2},
    base_pos=(-0.10, 0.20, -0.065),
    nullspace_gain=0.05,
)

ROBOTS: dict[str, RobotSpec] = {r.name: r for r in (UR10E_2F85, OPENARM, JACO2, GALBOT, GR1T2)}


def get_robot(name: str | None) -> RobotSpec | None:
    """None for the Franka (environment 1's code path)."""
    if name in (None, "", "franka"):
        return None
    return ROBOTS[name]


def robot_for_scene(scene_name: str | None) -> RobotSpec | None:
    """RobotSpec of a scene by name (None: Franka / unknown scene). Used by the scripted skills for the few
    robot-specific skill parameters (RobotSpec.finger_depth)."""
    try:
        from cove.envs.scenes import get_scene

        return get_robot(getattr(get_scene(scene_name), "robot", None))
    except KeyError:
        return None


def width_to_cmd(spec: RobotSpec, width):
    """Opening target (m, array-like, torch or numpy) -> drive joint value by linear interpolation of cmd_table."""
    tab = spec.cmd_table
    ws = [w for w, _ in tab]
    js = [j for _, j in tab]
    try:
        import torch

        if isinstance(width, torch.Tensor):
            w = width.clamp(min(ws), max(ws))
            out = torch.full_like(w, js[-1])
            for k in range(len(tab) - 1):
                w0, w1, j0, j1 = ws[k], ws[k + 1], js[k], js[k + 1]
                m = (w <= w0) & (w >= w1)
                out = torch.where(m, j0 + (w0 - w) * (j1 - j0) / max(w0 - w1, 1e-9), out)
            return out
    except ImportError:  # pragma: no cover
        pass
    import numpy as np

    w = np.clip(np.asarray(width, float), min(ws), max(ws))
    return np.interp(-w, [-x for x in ws], js)
