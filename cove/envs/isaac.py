"""Isaac Lab backend implementing ``cove.core.types.SimBackend`` (batched).

Target: **Isaac Lab v2.3.2 / Isaac Sim 5.1.0** (see docs/REMOTE_SETUP.md). Runs ONLY on
the remote 5090. Every ``isaaclab`` / ``omni`` / ``pxr`` / ``torch`` import is lazy so that
``import cove.envs.isaac`` works on a CPU laptop with none of them installed.

Usage (remote)::

    from cove.envs.isaac import IsaacSim, IsaacSimCfg
    from cove.envs.scenes import get_scene
    sim = IsaacSim(get_scene("counter"), num_envs=16)                       # with stereo cameras
    sim = IsaacSim(get_scene("counter"), num_envs=2048, cameras=False)      # RL / branching
    sim.reset(seeds=range(16)); sim.step(np.zeros((16, 7))); frames = sim.render()

Only ONE IsaacSim per process (Kit app + SimulationContext are singletons). Whether cameras
exist is fixed at the first launch in a process.

Conventions (beyond types.py; identical to MockSim)
---------------------------------------------------
- Positions in ``SimState`` are **env-local** (env origin subtracted); the robot base is at
  ``(0, 0, table_z)``. Absent objects (``present_prob``) are parked at
  ``table_z + h/2 + scenes.PARK_DZ``, resting on the floor under the counter.
- ``ee_pos`` is the Franka TCP (panda_hand + 0.107 m along hand z); ``ee_quat`` is the hand
  orientation (wxyz).
- Action: ``a[:3] * 0.01`` m and ``a[3:6] * 0.05`` rad (rotation vector) TCP delta per control
  step, tracked by differential IK (DLS) at every physics substep; ``a[6]`` -> absolute gripper
  width ``(a6 + 1) / 2 * 0.08`` (-1 closed, +1 fully open).
- Joint order of ``joint_pos``: panda_joint1..7, panda_finger_joint1..2.

Extras beyond the protocol (proposed for types.py): ``state_torch()``, ``step_torch(a)``,
``restore_many(snaps, env_id_groups)``, ``descriptions(env_id)``, ``close()``.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from cove.core.types import (
    ACTION_DIM,
    CONTROL_DT,
    Disturbance,
    Frames,
    SceneInfo,
    SimState,
    Snapshot,
)
from cove.envs.isaac_scene import (
    FRANKA_TCP_OFFSET,
    LIGHT_BASE_INTENSITY,
    CameraSpec,
    IsaacSceneSpec,
    default_counter_spec,
    jitter_pose,
    quat_mul,
    quat_rotate,
    sample_layout,
    shader_paths,
    spec_from_config,
    stereo_rig_poses,
)

TARGET_ISAACLAB = "2.3.2"
TARGET_ISAACSIM = "5.1.0"
GRIPPER_MAX_WIDTH = 0.08
_RENDER_STREAM = 1_000_003  # separate RNG stream for render-time params (never shifts dynamics)

_APP_LAUNCHER = None
_APP_CAMERAS: bool | None = None


def launch_app(headless: bool = True, enable_cameras: bool = True, device: str = "cuda:0", **kwargs: Any):
    """Start the Omniverse Kit app exactly once per process (must precede any isaaclab.sim import)."""
    global _APP_LAUNCHER, _APP_CAMERAS
    if _APP_LAUNCHER is None:
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        os.environ.setdefault("ACCEPT_EULA", "Y")
        os.environ.setdefault("PRIVACY_CONSENT", "Y")
        from isaaclab.app import AppLauncher  # noqa: PLC0415

        import sys

        argv = sys.argv  # Kit parses sys.argv and dies on foreign flags (e.g. pytest's "-m gpu")
        sys.argv = argv[:1]
        try:
            _APP_LAUNCHER = AppLauncher(headless=headless, enable_cameras=enable_cameras, device=device, **kwargs)
        finally:
            sys.argv = argv
        _APP_CAMERAS = bool(enable_cameras)
    elif enable_cameras and not _APP_CAMERAS:
        raise RuntimeError("Kit app already launched without cameras in this process; start a new process.")
    return _APP_LAUNCHER.app


def hard_exit(code: int = 0) -> None:
    """Flush stdio and terminate the process NOW (no Kit shutdown, no atexit handlers).

    Measured on the 5090 box (Isaac Sim 5.1 container): ``SimulationApp.close()`` and Kit's
    interpreter-shutdown hooks can hang indefinitely after a run (the first smoke run sat until
    ``timeout`` killed it, exit 124). Every Isaac entry point therefore ends with this. The GPU
    context is released by the driver when the process dies."""
    import sys

    for f in (sys.stdout, sys.stderr):
        try:
            f.flush()
        except Exception:  # noqa: BLE001
            pass
    os._exit(int(code))


def close_app(exit_code: int | None = 0, timeout: float = 20.0) -> None:
    """Shut Kit down. Default: ``hard_exit(exit_code)`` immediately (see ``hard_exit``).
    ``exit_code=None`` tries a graceful ``app.close()`` guarded by a watchdog that hard-exits
    with code 0 after ``timeout`` s (only useful when the caller must keep running, which Kit
    does not support anyway: one app per process)."""
    global _APP_LAUNCHER, _APP_CAMERAS
    if exit_code is not None:
        hard_exit(exit_code)
    if _APP_LAUNCHER is not None:
        import threading

        t = threading.Timer(timeout, hard_exit, args=(0,))
        t.daemon = True
        t.start()
        _APP_LAUNCHER.app.close()
        t.cancel()
        _APP_LAUNCHER = None
        _APP_CAMERAS = None


@dataclass
class IsaacSimCfg:
    device: str = "cuda:0"
    cameras: bool = True  # False: no camera sensors, Kit launched without --enable_cameras; render() raises
    # 200 Hz physics, 4 substeps per 50 Hz control step (== types.CONTROL_DT). Measured on the 5090
    # (docs/REMOTE_SETUP.md sec 7): with dt = 0.01 an in-hand mug diverged 34 mm between restored
    # branches; dt = 0.005 + restore_flush_substeps=1 brings it to <= 2.1 mm at 256 envs, for ~10-15 %
    # fewer env-steps/s (the step is Python-overhead bound, not PhysX bound).
    physics_dt: float = 0.005
    decimation: int = 4
    env_spacing: float = 4.0
    # Known bug (2026-11-27, open): with replication ON, env slot 0 (the clone source) loses the contact
    # between a movable object and the counter after the object was parked under the counter and is put
    # back above its parking spot (restore or pose write): it falls through; envs 1..N are exact.
    # replicate_physics=False removes that, but breaks parking on the floor (mug_1 sinks to -0.25) and
    # the contact branching-fidelity test, so it stays ON. Regression test (currently failing):
    # tests/test_isaac_remote.py::test_parked_object_restored_onto_counter_stays_in_env0.
    replicate_physics: bool = True
    enhanced_determinism: bool = True  # PhysX GPU enhanced determinism (needed for branching fidelity)
    pos_scale: float = 0.01  # m per control step at |a|=1  (0.5 m/s, = MockSim MAX_LIN_SPEED*dt)
    rot_scale: float = 0.05  # rad per control step at |a|=1 (2.5 rad/s)
    ik_lambda: float = 0.05  # DLS damping
    ik_leash_pos: float = 0.03  # m: TCP target may lead the measured TCP by at most this (integrator wind-up)
    ik_leash_rot: float = 0.3  # rad: same for orientation
    # joint-velocity target = DLS(J, commanded TCP twist). Without it the high-PD Franka's damping
    # (D/K = 0.2 s) caps the TCP at ~0.1 m/s for a 3 cm leash (measured), i.e. 1/5 of MockSim speed.
    velocity_feedforward: bool = True
    # Gripper. The action is an absolute width target (MockSim semantics: a target equal to the
    # current width while holding KEEPS the object). A PD finger with target == current width
    # squeezes with zero force, so on Isaac an object "kept" that way slips out (measured: every
    # scripted chain dropped its object at the skill hand-over, where the runner idles with
    # grip_keep(width)). Latch (Franka grasp() semantics): once the fingers stall on something
    # while commanded narrower, they keep a ``grip_squeeze`` width offset (force ~ finger stiffness
    # x squeeze/2, capped by ``finger_effort``) until commanded wider than the measured width +
    # ``grip_release_margin``.
    grip_latch: bool = True
    grip_squeeze: float = 0.01  # m (total width) below the measured width while latched
    grip_release_margin: float = 0.004  # m: a command this much wider than measured opens
    finger_effort: float | None = 40.0  # N per finger (asset: 200 N; real Franka ~70 N total)
    restore_flush_substeps: int = 1  # see restore_many (branch-vs-branch determinism); 0 = off
    solver_position_iterations: int | None = None  # None: objects 16, Franka 8 (asset default)
    solver_velocity_iterations: int | None = None  # None: objects 1, Franka 0
    workspace_slack: float = 0.10  # IK targets clamped to workspace +- slack
    home_calib_steps: int = 150  # control steps of IK used once at build to find the ee_home joint config
    # "balanced": measured on the 5090, "performance" frames are grainy (sparkle noise on the arm and
    # counter, the bin renders half-transparent): runs_remote/render/mode_compare_crop.png.
    # Cost at 640x480, B=16: 716 vs 844 camera frames/s (quality: 476).
    rendering_mode: str | None = "balanced"  # "performance" | "balanced" | "quality" | None
    antialiasing_mode: str | None = None  # e.g. "Off", "FXAA", "DLAA"; None = Isaac default
    rerenders_after_teleport: int = 2  # extra render passes after reset/restore (temporal AA/denoiser)
    headless: bool = True
    randomize_dynamics: bool = True
    randomize_render: bool = True


class IsaacSim:
    """Batched Franka-at-a-counter simulator on Isaac Lab (implements ``SimBackend``)."""

    name = "isaac"

    def __init__(self, scene: Any = None, num_envs: int = 8, cfg: IsaacSimCfg | None = None,
                 camera: CameraSpec | None = None, cameras: bool | None = None, seeds: Sequence[int] | None = None):
        self.cfg = cfg or IsaacSimCfg()
        if cameras is not None:
            self.cfg.cameras = bool(cameras)
        self.spec: IsaacSceneSpec = spec_from_config(scene, camera) if scene is not None else default_counter_spec(camera)
        self.num_envs = int(num_envs)
        self.control_dt = self.cfg.physics_dt * self.cfg.decimation
        if abs(self.control_dt - CONTROL_DT) > 1e-9:
            raise ValueError(f"physics_dt*decimation={self.control_dt} must equal CONTROL_DT={CONTROL_DT}")
        launch_app(headless=self.cfg.headless, enable_cameras=self.cfg.cameras, device=self.cfg.device)
        self._build()
        if seeds is not None:
            self.reset(seeds)

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        from isaaclab.scene import InteractiveScene

        from cove.envs.isaac_scene import build_scene_cfg

        self._torch = torch
        if sim_utils.SimulationContext.instance() is not None:
            raise RuntimeError("Only one IsaacSim per process (SimulationContext is a singleton).")
        render_kw = {}
        if self.cfg.rendering_mode:
            render_kw["rendering_mode"] = self.cfg.rendering_mode
        if self.cfg.antialiasing_mode:
            render_kw["antialiasing_mode"] = self.cfg.antialiasing_mode
        sim_cfg = sim_utils.SimulationCfg(
            dt=self.cfg.physics_dt,
            device=self.cfg.device,
            render_interval=self.cfg.decimation,
            physx=sim_utils.PhysxCfg(enable_enhanced_determinism=self.cfg.enhanced_determinism,
                                     bounce_threshold_velocity=0.2),
            render=sim_utils.RenderCfg(**render_kw),
        )
        self.sim = sim_utils.SimulationContext(sim_cfg)
        scene_cfg = build_scene_cfg(self.spec, self.num_envs, self.cfg.env_spacing, self.cfg.replicate_physics,
                                    cameras=self.cfg.cameras, solver_iters=self.cfg.solver_position_iterations,
                                    finger_effort=self.cfg.finger_effort,
                                    solver_vel_iters=self.cfg.solver_velocity_iterations)
        self.scene = InteractiveScene(scene_cfg)
        self.sim.reset()

        dev = self.device = self.cfg.device
        B, M = self.num_envs, len(self.spec.objects)
        self._M = M
        self.robot = self.scene["robot"]
        self.objects = [self.scene[f"obj_{i}"] for i in range(M)]
        self.cams: dict[str, Any] = {}
        if self.cfg.cameras:
            self.cams = {"left": self.scene["cam_left"], "right": self.scene["cam_right"]}
            if self.spec.camera.wrist:
                self.cams["wrist"] = self.scene["cam_wrist"]

        from cove.envs.isaac_scene import StyledIsaacSceneSpec
        from cove.envs.robots import get_robot

        # envs 2/3 may use another robot (cove/envs/robots.py); None = the Franka, environment 1's code path
        self.rspec = get_robot(getattr(self.spec, "robot", None)) if isinstance(self.spec, StyledIsaacSceneSpec) else None
        rs = self.rspec
        arm_ids, _ = self.robot.find_joints(rs.arm_joints if rs else "panda_joint[1-7]", preserve_order=True)
        fin_ids, _ = self.robot.find_joints(rs.drive_joints if rs else "panda_finger_joint.*", preserve_order=True)
        self._arm_ids = list(arm_ids)
        self._fin_ids = list(fin_ids)
        self._arm_ids_t = torch.tensor(self._arm_ids, device=dev, dtype=torch.long)
        self._fin_ids_t = torch.tensor(self._fin_ids, device=dev, dtype=torch.long)
        self._jnt9_t = torch.tensor(self._arm_ids + self._fin_ids, device=dev, dtype=torch.long)
        self._hand_idx = self.robot.find_bodies(rs.hand_body if rs else "panda_hand")[0][0]
        self._jacobi_idx = self._hand_idx - 1 if self.robot.is_fixed_base else self._hand_idx
        self._jacobi_cols = self._arm_ids_t if self.robot.is_fixed_base else self._arm_ids_t + 6
        self._tcp_off = torch.tensor(rs.tcp_offset if rs else FRANKA_TCP_OFFSET, device=dev).repeat(B, 1)
        if rs is not None:
            q0 = torch.tensor(rs.tcp_quat, device=dev, dtype=torch.float32)
            if rs.approach_pitch_deg:
                from isaaclab.utils.math import quat_mul as _qm

                h = math.radians(rs.approach_pitch_deg) / 2
                q0 = _qm(q0[None], torch.tensor([[math.cos(h), 0.0, math.sin(h), 0.0]], device=dev))[0]
            self._tcp_rot = q0.repeat(B, 1)
            self._pad_idx = [self.robot.find_bodies(n)[0][0] for n in rs.pad_bodies] if rs.pad_bodies[0] else []
            self._w_prev = torch.full((B,), GRIPPER_MAX_WIDTH, device=dev)
            assert len(rs.drive_signs) == len(self._fin_ids), (rs.drive_signs, fin_ids)
            self._drive_signs = torch.tensor(rs.drive_signs, device=dev, dtype=torch.float32)[None]
        self._ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls",
                                        ik_params={"lambda_val": self.cfg.ik_lambda}),
            num_envs=B, device=dev,
        )
        self._origins = self.scene.env_origins.clone()  # (B,3)
        self._origins_np = self._origins.cpu().numpy()
        self._default_q = self.robot.data.default_joint_pos.clone()
        base = torch.tensor([0.0, 0.0, self.spec.table_z], device=dev)
        if rs is not None:  # IK targets live in the robot-root frame: the root may be offset (RobotSpec.base_pos)
            base = base + torch.tensor(rs.base_pos, device=dev)
        self._ws_lo = torch.tensor(self.spec.workspace_lo, device=dev) - base - self.cfg.workspace_slack
        self._ws_hi = torch.tensor(self.spec.workspace_hi, device=dev) - base + self.cfg.workspace_slack
        # never command the TCP into the counter top (root frame; a non-Franka root may sit above the counter)
        self._ws_lo[2] = max(float(self._ws_lo[2]), 0.005 - (rs.base_pos[2] if rs is not None else 0.0))

        # physics-material / mass defaults (PhysX tensor API lives on CPU)
        self._mat_default = [o.root_physx_view.get_material_properties().clone() for o in self.objects]
        self._mass_default = [o.root_physx_view.get_masses().clone() for o in self.objects]
        self._inertia_default = [o.root_physx_view.get_inertias().clone() for o in self.objects]

        # per-env bookkeeping (all snapshot-able)
        self._seed = np.zeros(B, np.int64)
        self._rng_calls = np.zeros(B, np.int64)
        self._step = np.zeros(B, np.int64)
        self._grip_t = torch.full((B,), GRIPPER_MAX_WIDTH, device=dev)  # commanded width
        self._fric = np.full((B, M), 0.9)
        self._mass_scale = np.ones((B, M))
        self._color_idx = np.zeros((B, M), np.int64)
        n_col = M + 1 + (1 if self.spec.backdrop else 0)
        self._colors = np.zeros((B, n_col, 3))
        self._light = np.zeros((B, 4))  # intensity, r, g, b
        self._cam_jit = np.tile(np.array([0, 0, 0, 1.0, 0, 0, 0]), (B, 1))  # dpos(3) + dquat(4)
        # kinematic disturbance animations (push / tip), per env x object (rare path, numpy)
        self._kin_left = np.zeros((B, M), np.int64)  # control steps remaining
        self._kin_n = np.ones((B, M), np.int64)  # total steps
        self._kin_kind = np.zeros((B, M), np.int64)  # 1 push, 2 tip
        self._kin_p0 = np.zeros((B, M, 3))  # env-local start position
        self._kin_q0 = np.tile(np.array([1.0, 0, 0, 0]), (B, M, 1))  # start orientation
        self._kin_vec = np.zeros((B, M, 3))  # push: total displacement; tip: pivot (env-local)
        self._kin_axis = np.zeros((B, M, 3))  # tip: rotation axis (world, horizontal)
        self._slip_steps = np.zeros(B, np.int64)
        self._slip_obj = np.full(B, -1, np.int64)
        self._des_valid = torch.zeros(B, dtype=torch.bool, device=dev)  # IK target initialised?
        self._latch = torch.zeros(B, dtype=torch.bool, device=dev)  # gripper latched on an object
        self._bump_left_t = torch.zeros(B, dtype=torch.long, device=dev)  # ee_bump steps remaining
        self._bump_vec_t = torch.zeros(B, 3, device=dev)  # ee_bump target offset per step (root frame)
        self._needs_rerender = True
        self._shader_paths = [shader_paths(self.spec, i) for i in range(B)]
        self._stage = None
        self._q_home = None  # (n_joints,) joint config putting the TCP at spec.ee_home
        self._J_home = None  # (3, 7) TCP position jacobian there (first-order ee_home_jitter)
        if self.spec.ee_home is not None:
            self._calibrate_home()

    def _calibrate_home(self) -> None:
        """Drive env 0's TCP to ``spec.ee_home`` with the hand pointing straight down (MockSim's
        ``EE_DOWN`` = (0, 1, 0, 0), yaw 0) once; remember the joints + jacobian."""
        from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul

        torch = self._torch
        self.reset(seeds=[0] * self.num_envs)
        tgt = torch.as_tensor(np.asarray(self.spec.ee_home, float), device=self.device, dtype=torch.float32)
        down = torch.tensor([0.0, 1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1)
        n_calib = self.cfg.home_calib_steps if self.rspec is None else max(self.cfg.home_calib_steps, 600)
        for _ in range(n_calib):
            st = self.state_torch()
            a = torch.zeros(self.num_envs, ACTION_DIM, device=self.device)
            a[:, :3] = ((tgt - st["ee_pos"]) / self.cfg.pos_scale).clamp(-1.0, 1.0) * 0.7
            rot = axis_angle_from_quat(quat_mul(down, quat_conjugate(st["ee_quat"])))
            a[:, 3:6] = (0.5 * rot / self.cfg.rot_scale).clamp(-1.0, 1.0)
            a[:, 6] = 1.0
            self.step_torch(a)
        st = self.state_torch()
        err = float((st["ee_pos"][0] - tgt).norm())
        rerr = float(axis_angle_from_quat(quat_mul(down, quat_conjugate(st["ee_quat"])))[0].norm())
        self.home_calib_residual = (err, rerr)
        if err > 0.01 or rerr > 0.05:
            print(f"[IsaacSim] WARNING ee_home calibration residual {err:.3f} m / {rerr:.3f} rad")
        self._q_home = self.robot.data.joint_pos[0].clone()
        if self.rspec is not None:
            self._q_rest = self._q_home[self._arm_ids_t][None].repeat(self.num_envs, 1)
        _, _, hq = self._ee_pose_b()
        self._J_home = self._jacobian_b(hq)[0, :3].clone()

    # ------------------------------------------------------------------ helpers
    def scene_info(self) -> SceneInfo:
        return self.spec.scene_info()

    def descriptions(self, env_id: int) -> dict[str, str]:
        """Object name -> text noun phrase for this episode ("red mug"), same rule as MockSim."""
        ci = self._color_idx[int(env_id)]
        return {o.name: o.describe(ci[i]) for i, o in enumerate(self.spec.objects)}

    def _ids(self, env_ids: Sequence[int] | None) -> np.ndarray:
        return np.arange(self.num_envs) if env_ids is None else np.asarray(list(env_ids), dtype=np.int64)

    def _t_ids(self, ids: np.ndarray):
        return self._torch.as_tensor(np.asarray(ids), device=self.device, dtype=self._torch.long)

    def _rng(self, i: int) -> np.random.Generator:
        """Per-env RNG reconstructible from (seed, call counter) -> snapshot/restore is exact."""
        g = np.random.default_rng([int(self._seed[i]), int(self._rng_calls[i])])
        self._rng_calls[i] += 1
        return g

    def _ee_pose_b(self):
        """TCP pose in robot-root frame + hand quat (for jacobian offset)."""
        from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms

        d = self.robot.data
        hand_pos_b, hand_quat_b = subtract_frame_transforms(
            d.root_pos_w, d.root_quat_w, d.body_pos_w[:, self._hand_idx], d.body_quat_w[:, self._hand_idx])
        if self.rspec is not None:  # TCP frame = hand frame rotated into the Franka convention
            tcp_pos_b, tcp_quat_b = combine_frame_transforms(hand_pos_b, hand_quat_b, self._tcp_off, self._tcp_rot)
            return tcp_pos_b, tcp_quat_b, hand_quat_b
        tcp_pos_b, tcp_quat_b = combine_frame_transforms(hand_pos_b, hand_quat_b, self._tcp_off)
        return tcp_pos_b, tcp_quat_b, hand_quat_b

    def _width_now(self):
        """(B,) gripper opening in metres. Franka: sum of the two finger joints (environment 1, unchanged).
        Other robots: pad-body separation along the TCP y axis (RobotSpec.width_c - (y_left - y_right)), clipped
        to the Franka's range [0, GRIPPER_MAX_WIDTH]."""
        if self.rspec is None:
            return self.robot.data.joint_pos[:, self._fin_ids_t].sum(-1)
        if not self.rspec.pad_bodies[0]:  # prismatic fingers: opening = sum of the finger joints (as the Franka)
            w = self.robot.data.joint_pos[:, self._fin_ids_t].sum(-1)
            return (w * self.rspec.width_scale).clamp(0.0, GRIPPER_MAX_WIDTH)
        from isaaclab.utils.math import quat_apply, quat_mul

        d = self.robot.data
        q = quat_mul(d.body_quat_w[:, self._hand_idx], self._tcp_rot)
        yax = quat_apply(q, self._torch.tensor([0.0, 1.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        p0 = d.body_pos_w[:, self._pad_idx[0]]
        p1 = d.body_pos_w[:, self._pad_idx[1:]].mean(1)  # 3-finger hands: mean of the opposing fingers
        sep = ((p0 - p1) * yax).sum(-1)
        if self.rspec.sep_table:  # piecewise-linear calibration straight to the Franka-equivalent opening
            xs = [a for a, _ in self.rspec.sep_table]
            ys = [b for _, b in self.rspec.sep_table]
            s_ = sep.clamp(xs[0], xs[-1])
            w = self._torch.full_like(s_, ys[0])
            for k in range(len(xs) - 1):
                m = (s_ >= xs[k]) & (s_ <= xs[k + 1])
                w = self._torch.where(m, ys[k] + (s_ - xs[k]) * (ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k]), w)
            return w.clamp(0.0, GRIPPER_MAX_WIDTH)
        w = (self.rspec.width_c - sep) if self.rspec.pad_sign > 0 else (sep - self.rspec.width_c)
        return (w * self.rspec.width_scale).clamp(0.0, GRIPPER_MAX_WIDTH)

    def _jacobian_b(self, hand_quat_b):
        """Arm jacobian of the TCP in the root frame, (B, 6, 7)."""
        from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_inv, skew_symmetric_matrix

        torch = self._torch
        jac = self.robot.root_physx_view.get_jacobians()[:, self._jacobi_idx]  # (B, 6, n_dof)
        jac = jac[:, :, self._jacobi_cols].clone()
        rot = matrix_from_quat(quat_inv(self.robot.data.root_quat_w))
        jac[:, :3] = torch.bmm(rot, jac[:, :3])
        jac[:, 3:] = torch.bmm(rot, jac[:, 3:])
        r = quat_apply(hand_quat_b, self._tcp_off)  # hand->TCP lever arm in root frame
        jac[:, :3] += torch.bmm(-skew_symmetric_matrix(r), jac[:, 3:])
        return jac

    # ------------------------------------------------------------------ SimBackend
    def reset(self, seeds: Sequence[int], env_ids: Sequence[int] | None = None) -> None:
        torch = self._torch
        ids = self._ids(env_ids)
        seeds = list(seeds)
        if len(seeds) != len(ids):
            raise ValueError("len(seeds) must equal number of envs being reset")
        n, M = len(ids), self._M
        obj_pos = np.zeros((n, M, 3))
        obj_quat = np.zeros((n, M, 4))
        tids = self._t_ids(ids)
        q = (self._default_q[tids] if self._q_home is None else self._q_home[None].repeat(n, 1)).clone()
        r = self.spec.randomization
        for k, (i, s) in enumerate(zip(ids, seeds)):
            self._seed[i] = int(s)
            self._rng_calls[i] = 0
            g = self._rng(i)
            lay = sample_layout(self.spec, g)
            obj_pos[k], obj_quat[k] = lay.pos, lay.quat
            self._color_idx[i] = lay.color_idx
            if self._J_home is not None:  # TCP at ee_home + U(+-ee_home_jitter), first-order IK
                dx = g.uniform(-1.0, 1.0, 3) * np.asarray(self.spec.ee_home_jitter)
                dq = torch.linalg.pinv(self._J_home) @ torch.as_tensor(dx, device=self.device, dtype=q.dtype)
                q[k, self._arm_ids] += dq
            else:
                dq = g.uniform(-r.joint_noise, r.joint_noise, len(self._arm_ids))
                q[k, self._arm_ids] += torch.as_tensor(dq, device=self.device, dtype=q.dtype)
            if self.cfg.randomize_dynamics:
                self._fric[i] = g.uniform(*r.friction_range, M)
                self._mass_scale[i] = g.uniform(*r.mass_scale_range, M)
            else:
                self._fric[i] = 0.5 * sum(r.friction_range)
                self._mass_scale[i] = 0.5 * sum(r.mass_scale_range)
            self._sample_render_params(i, np.random.default_rng([int(s), _RENDER_STREAM]))
        self._grip_t[tids] = GRIPPER_MAX_WIDTH
        self._step[ids] = 0
        self._kin_left[ids] = 0
        self._slip_steps[ids] = 0
        self._slip_obj[ids] = -1
        self._des_valid[tids] = False
        self._bump_left_t[tids] = 0
        self._latch[tids] = False

        self.scene.reset(tids)
        if self.rspec is None:
            q[:, self._fin_ids] = GRIPPER_MAX_WIDTH / 2
        else:
            from cove.envs.robots import width_to_cmd

            q[:, self._fin_ids] = float(width_to_cmd(self.rspec, GRIPPER_MAX_WIDTH / self.rspec.width_scale)) * \
                self._drive_signs
            self._w_prev[tids] = GRIPPER_MAX_WIDTH
        root = self.robot.data.default_root_state[tids].clone()
        root[:, :3] += self._origins[tids]
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids=tids)
        self.robot.write_root_velocity_to_sim(torch.zeros_like(root[:, 7:]), env_ids=tids)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=tids)
        self.robot.set_joint_position_target(q, env_ids=tids)
        self.robot.set_joint_velocity_target(torch.zeros_like(q), env_ids=tids)
        pos_t = torch.as_tensor(obj_pos, device=self.device, dtype=torch.float32)
        quat_t = torch.as_tensor(obj_quat, device=self.device, dtype=torch.float32)
        for j, obj in enumerate(self.objects):
            pose = torch.cat([pos_t[:, j] + self._origins[tids], quat_t[:, j]], dim=-1)
            obj.write_root_pose_to_sim(pose, env_ids=tids)
            obj.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), env_ids=tids)
        self._ik.reset(tids)
        self._apply_dynamics(ids)
        self._apply_render_params(ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        self._needs_rerender = True

    def step(self, actions: np.ndarray) -> None:
        a = np.asarray(actions, dtype=np.float32)
        if a.shape != (self.num_envs, ACTION_DIM):
            raise ValueError(f"actions must be {(self.num_envs, ACTION_DIM)}, got {a.shape}")
        self.step_torch(self._torch.as_tensor(a, device=self.device))

    def step_torch(self, actions) -> None:
        """Torch fast path: ``actions`` (B, 7) tensor (any device/dtype), clipped to [-1, 1]."""
        torch = self._torch
        at = actions.to(device=self.device, dtype=torch.float32).clamp(-1.0, 1.0)
        if at.shape != (self.num_envs, ACTION_DIM):
            raise ValueError(f"actions must be {(self.num_envs, ACTION_DIM)}, got {tuple(at.shape)}")
        tcp_pos, tcp_quat, _ = self._ee_pose_b()
        self._integrate_target(at, tcp_pos, tcp_quat)

        self._grip_t[:] = (at[:, 6] + 1.0) * (0.5 * GRIPPER_MAX_WIDTH)
        grip = self._grip_t
        if (self._slip_steps > 0).any():  # slip disturbance: fingers forced slightly open (rare path)
            sl = self._t_ids(np.nonzero(self._slip_steps > 0)[0])
            width_now = self._width_now()
            grip = grip.clone()
            grip[sl] = torch.maximum(grip[sl], width_now[sl] + 0.012)
        if self.cfg.grip_latch:
            if self.rspec is None:
                w = self.robot.data.joint_pos[:, self._fin_ids_t].sum(-1)
                wv = self.robot.data.joint_vel[:, self._fin_ids_t].sum(-1)
            else:  # opening rate from the measured opening (m/s), same threshold as the Franka's joint-rate test
                w = self._width_now()
                wv = (w - self._w_prev) / self.control_dt
                self._w_prev = w.clone()
            squeeze = self.cfg.grip_squeeze if self.rspec is None else self.rspec.grip_squeeze
            blocked = (grip < w - 0.004) & (wv.abs() < (0.02 if self.rspec is None else self.rspec.latch_vel)) & (w > 0.003)
            self._latch |= blocked
            self._latch &= ~(grip > w + self.cfg.grip_release_margin) & (w > 0.002)
            grip = torch.where(self._latch, (torch.minimum(grip, w) - squeeze).clamp_min(0.0), grip)
        if self.rspec is None:
            fin = (0.5 * grip)[:, None].repeat(1, 2)
        else:
            from cove.envs.robots import width_to_cmd

            fin = width_to_cmd(self.rspec, grip / self.rspec.width_scale)[:, None] * self._drive_signs
        if self._kin_left.any():
            self._animate_kinematic()

        for _ in range(self.cfg.decimation):
            tcp_pos, tcp_quat, hand_quat = self._ee_pose_b()
            jac = self._jacobian_b(hand_quat)
            q = self.robot.data.joint_pos[:, self._arm_ids_t]
            q_des = self._ik.compute(tcp_pos, tcp_quat, jac, q)
            if self.rspec is not None and self.rspec.nullspace_gain > 0:  # non-Franka 7-DoF arms only
                q_des = q_des + self._nullspace(jac, q)
            self.robot.set_joint_position_target(q_des, joint_ids=self._arm_ids)
            if self.cfg.velocity_feedforward:
                self.robot.set_joint_velocity_target(self._dls(jac, self._twist_cmd), joint_ids=self._arm_ids)
            self.robot.set_joint_position_target(fin, joint_ids=self._fin_ids)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.cfg.physics_dt)
        self._tick_disturbances()
        self._step += 1

    def _nullspace(self, jac, q):
        """Null-space pull toward the rest posture (RobotSpec.nullspace_gain; non-Franka robots): keeps a 7-DoF arm
        away from its joint limits, where the DLS IK otherwise stalls (OpenArm, box 2)."""
        torch = self._torch
        lam2 = self.cfg.ik_lambda ** 2
        jjt = torch.bmm(jac, jac.transpose(1, 2)) + lam2 * torch.eye(6, device=jac.device)[None]
        jp = torch.bmm(jac.transpose(1, 2), torch.linalg.inv(jjt))  # (B, n, 6)
        n = jac.shape[-1]
        N = torch.eye(n, device=jac.device)[None] - torch.bmm(jp, jac)
        rest = self._q_rest if getattr(self, "_q_rest", None) is not None else self._default_q[:, self._arm_ids_t]
        dq = self.rspec.nullspace_gain * (rest - q)
        return torch.bmm(N, dq.unsqueeze(-1)).squeeze(-1)

    def _dls(self, jac, v):
        """Damped least squares J^T (J J^T + l^2 I)^-1 v, (B,6,7) x (B,6) -> (B,7)."""
        torch = self._torch
        lam2 = self.cfg.ik_lambda ** 2
        jjt = torch.bmm(jac, jac.transpose(1, 2)) + lam2 * torch.eye(6, device=jac.device)[None]
        return torch.bmm(jac.transpose(1, 2), torch.linalg.solve(jjt, v.unsqueeze(-1))).squeeze(-1)

    def _integrate_target(self, at, tcp_pos, tcp_quat) -> None:
        """TCP pose target = previous target + action delta (an integrator, NOT re-based on the
        measured pose), leashed to ``ik_leash_pos`` / ``ik_leash_rot`` around the measured TCP.

        Measured on the 5090: re-basing every control step (Isaac Lab's relative IK mode) with the
        high-PD Franka makes the TCP crawl at ~1 mm/step instead of the commanded 1 cm/step (the PD
        closes only ~10 % of a 1-step error in 20 ms) and lets the hand orientation drift ~40 deg.
        The integrator tracks the commanded velocity (MockSim semantics); the leash bounds wind-up
        and the contact force when blocked."""
        from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul

        torch = self._torch
        ik = self._ik
        inv = ~self._des_valid
        if bool(inv.any()):
            ik.ee_pos_des[inv] = tcp_pos[inv]
            ik.ee_quat_des[inv] = tcp_quat[inv]
            self._des_valid[:] = True
        dpos = at[:, :3] * self.cfg.pos_scale
        if bool((self._bump_left_t > 0).any()):  # ee_bump in progress
            act = self._bump_left_t > 0
            dpos = dpos.clone()
            dpos[act] += self._bump_vec_t[act]
            self._bump_left_t[act] -= 1
        pos = ik.ee_pos_des + dpos
        # commanded TCP twist (root frame) -> joint-velocity feed-forward in the substeps
        self._twist_cmd = torch.cat([dpos, at[:, 3:6] * self.cfg.rot_scale], -1) / self.control_dt
        d = pos - tcp_pos
        n = d.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        pos = tcp_pos + d * (self.cfg.ik_leash_pos / n).clamp(max=1.0)
        pos = torch.max(torch.min(pos, self._ws_hi), self._ws_lo)
        quat = quat_mul(_quat_from_rotvec_t(torch, at[:, 3:6] * self.cfg.rot_scale), ik.ee_quat_des)
        err = axis_angle_from_quat(quat_mul(quat, quat_conjugate(tcp_quat)))
        ang = err.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        err = err * (self.cfg.ik_leash_rot / ang).clamp(max=1.0)
        quat = quat_mul(_quat_from_rotvec_t(torch, err), tcp_quat)
        ik.ee_pos_des[:] = pos
        ik.ee_quat_des[:] = quat / quat.norm(dim=-1, keepdim=True)

    def state_torch(self) -> dict[str, Any]:
        """Torch fast path: same fields as ``SimState`` (float32 on the sim device, env-local),
        plus ``obj_valid`` (all True) so it drops into ``cove.skills.rl.features`` directly.
        ``step`` is a long tensor. Tensors are fresh (safe to keep)."""
        torch = self._torch
        d = self.robot.data
        hq = d.body_quat_w[:, self._hand_idx]
        tcp_w = d.body_pos_w[:, self._hand_idx] + _quat_apply_t(hq, self._tcp_off)
        jp = d.joint_pos[:, self._jnt9_t]
        op = torch.stack([o.data.root_pos_w for o in self.objects], 1) - self._origins[:, None]
        if self.rspec is not None:  # TCP frame (Franka convention), measured opening, arm joints + 2 pseudo fingers
            from isaaclab.utils.math import quat_mul as _qm

            w = self._width_now()
            tcp_w = d.body_pos_w[:, self._hand_idx] + _quat_apply_t(hq, self._tcp_off)
            jp = torch.cat([d.joint_pos[:, self._arm_ids_t], 0.5 * w[:, None], 0.5 * w[:, None]], -1)
            hq = _qm(hq, self._tcp_rot)
            gw = w
        else:
            gw = jp[:, 7:9].sum(-1)
        return {
            "ee_pos": tcp_w - self._origins,
            "ee_quat": hq.clone(),
            "gripper_width": gw,
            "joint_pos": jp.clone(),
            "obj_pos": op,
            "obj_quat": torch.stack([o.data.root_quat_w for o in self.objects], 1),
            "obj_lin_vel": torch.stack([o.data.root_lin_vel_w for o in self.objects], 1),
            "obj_ang_vel": torch.stack([o.data.root_ang_vel_w for o in self.objects], 1),
            "obj_valid": torch.ones(self.num_envs, self._M, dtype=torch.bool, device=self.device),
            "step": torch.as_tensor(self._step, device=self.device),
        }

    def state(self) -> SimState:
        st = self.state_torch()
        np_ = lambda x: x.detach().cpu().numpy().astype(np.float64)  # noqa: E731
        return SimState(
            ee_pos=np_(st["ee_pos"]), ee_quat=np_(st["ee_quat"]), gripper_width=np_(st["gripper_width"]),
            joint_pos=np_(st["joint_pos"]), obj_pos=np_(st["obj_pos"]), obj_quat=np_(st["obj_quat"]),
            obj_lin_vel=np_(st["obj_lin_vel"]), obj_ang_vel=np_(st["obj_ang_vel"]), step=self._step.copy(),
        )

    def render(self, env_ids: Sequence[int] | None = None) -> Frames:
        """Render all tiles (tiled rendering always renders every env) and return the selection."""
        if not self.cfg.cameras:
            raise RuntimeError("IsaacSim was built with cameras=False (RL/branching mode): render() is unavailable. "
                               "Store snapshots and re-render them in a cameras=True process.")
        ids = self._ids(env_ids)
        passes = 1 + (self.cfg.rerenders_after_teleport if self._needs_rerender else 0)
        for _ in range(passes):
            self.sim.render()
        self._needs_rerender = False
        out = {}
        for k, cam in self.cams.items():
            cam.update(0.0, force_recompute=True)
            rgb = cam.data.output["rgb"]
            out[k] = rgb[..., :3].detach().cpu().numpy().astype(np.uint8)[ids]
        return Frames(head_left=out["left"], head_right=out["right"], wrist=out.get("wrist"),
                      step=self._step[ids].copy())

    # ------------------------------------------------------------------ snapshot / restore
    def snapshot(self, env_id: int) -> Snapshot:
        """Payload keys (all np arrays). Dynamics params re-applied on restore (jitter-able by
        cove.data.backends.perturb_snapshot): ``fric`` (M,) object static friction (dynamic =
        0.9x), ``mass_scale`` (M,) multiplier on the spawned mass (ignored for fixtures)."""
        i = int(env_id)
        st = self.scene.get_state(is_relative=True)
        rs = st["articulation"]["robot"]
        g = lambda x: x[i].detach().cpu().numpy().copy()  # noqa: E731
        p: dict[str, np.ndarray] = {
            "robot_root_pose": g(rs["root_pose"]),
            "robot_root_vel": g(rs["root_velocity"]),
            "joint_pos": g(rs["joint_position"]),
            "joint_vel": g(rs["joint_velocity"]),
            "joint_pos_target": g(self.robot.data.joint_pos_target),
            "joint_vel_target": g(self.robot.data.joint_vel_target),
            "obj_root_pose": np.stack([g(st["rigid_object"][f"obj_{j}"]["root_pose"]) for j in range(self._M)]),
            "obj_root_vel": np.stack([g(st["rigid_object"][f"obj_{j}"]["root_velocity"]) for j in range(self._M)]),
            "ik_pos_des": g(self._ik.ee_pos_des),
            "ik_quat_des": g(self._ik.ee_quat_des),
            "grip": g(self._grip_t),
            "grip_latch": g(self._latch),
            "fric": self._fric[i].copy(),
            "mass_scale": self._mass_scale[i].copy(),
            "color_idx": self._color_idx[i].copy(),
            "colors": self._colors[i].copy(),
            "light": self._light[i].copy(),
            "cam_jit": self._cam_jit[i].copy(),
            "kin_left": self._kin_left[i].copy(), "kin_n": self._kin_n[i].copy(),
            "kin_kind": self._kin_kind[i].copy(), "kin_p0": self._kin_p0[i].copy(),
            "kin_q0": self._kin_q0[i].copy(), "kin_vec": self._kin_vec[i].copy(),
            "kin_axis": self._kin_axis[i].copy(),
            "bump_left": np.asarray(int(self._bump_left_t[i])),
            "bump_vec": g(self._bump_vec_t),
            "slip_steps": np.asarray(self._slip_steps[i]),
            "slip_obj": np.asarray(self._slip_obj[i]),
            "seed": np.asarray(self._seed[i]),
            "rng_calls": np.asarray(self._rng_calls[i]),
        }
        if self.rspec is not None:  # robot-agnostic proprioception for scripts/remote/add_proprio.py (envs 2/3)
            st2 = self.state_torch()
            p["tcp_pos"] = st2["ee_pos"][i].detach().cpu().numpy().copy()
            p["grip_width"] = np.asarray(float(st2["gripper_width"][i]))
        return Snapshot(backend="isaac", scene=self.spec.scene, payload=p, step=int(self._step[i]),
                        meta={"seed": int(self._seed[i]), "isaaclab": TARGET_ISAACLAB, "isaacsim": TARGET_ISAACSIM,
                              "physics_dt": self.cfg.physics_dt, "decimation": self.cfg.decimation,
                              "objects": list(self.spec.names)})

    def restore(self, snap: Snapshot, env_ids: Sequence[int]) -> None:
        self.restore_many([snap], [env_ids])

    def restore_many(self, snaps: Sequence[Snapshot], env_ids: Sequence[Sequence[int]]) -> None:
        """Restore ``snaps[k]`` into every env of ``env_ids[k]`` with ONE batched sim write
        (one scene.reset_to, one target write, one material/mass write per object).
        Groups must be disjoint."""
        torch = self._torch
        if len(snaps) != len(env_ids):
            raise ValueError("need one env-id group per snapshot")
        groups = [self._ids(g) for g in env_ids]
        if not groups:
            return
        ids = np.concatenate(groups) if groups else np.zeros(0, np.int64)
        if len(ids) == 0:
            return
        if len(np.unique(ids)) != len(ids):
            raise ValueError("env-id groups overlap")
        for snap in snaps:
            if snap.backend != "isaac" or snap.scene != self.spec.scene:
                raise ValueError(f"snapshot from {snap.backend}/{snap.scene} cannot be restored into isaac/{self.spec.scene}")
        tids = self._t_ids(ids)

        def stack(key: str, sub=None) -> Any:  # (len(ids), ...) rows: snapshot k repeated len(groups[k]) times
            rows = [np.repeat(np.asarray(s.payload[key] if sub is None else s.payload[key][sub])[None], len(g), 0)
                    for s, g in zip(snaps, groups)]
            return torch.as_tensor(np.concatenate(rows), device=self.device, dtype=torch.float32)

        state = {
            "articulation": {"robot": {
                "root_pose": stack("robot_root_pose"), "root_velocity": stack("robot_root_vel"),
                "joint_position": stack("joint_pos"), "joint_velocity": stack("joint_vel"),
            }},
            "rigid_object": {f"obj_{j}": {"root_pose": stack("obj_root_pose", j), "root_velocity": stack("obj_root_vel", j)}
                             for j in range(self._M)},
            "deformable_object": {}, "gripper": {},
        }
        flush = int(self.cfg.restore_flush_substeps)
        others = np.setdiff1d(np.arange(self.num_envs), ids)
        if flush and len(others):  # the flush substep advances every env: remember the others
            pre = self.scene.get_state(is_relative=True)
            pre_jpt = self.robot.data.joint_pos_target.clone()
            pre_jvt = self.robot.data.joint_vel_target.clone()
        self.scene.reset(tids)  # clears wrench composers / sensor buffers of those envs
        self.scene.reset_to(state, env_ids=tids, is_relative=True)
        # reset_to sets targets := current joint state; put the real PD targets back
        self.robot.set_joint_position_target(stack("joint_pos_target"), env_ids=tids)
        self.robot.set_joint_velocity_target(stack("joint_vel_target"), env_ids=tids)
        if flush:
            # PhysX keeps per-pair contact caches (friction anchors, warm-start impulses) across a
            # teleport, so two restores of the same snapshot inherit different caches from whatever
            # ran before (measured: 16 mm same-slot divergence on an in-hand mug). Step once from
            # the restored state, then write it again: every copy now carries caches built from
            # the identical configuration.
            self.scene.write_data_to_sim()
            for _ in range(flush):
                self.sim.step(render=False)
            self.scene.update(self.cfg.physics_dt)
            self.scene.reset_to(state, env_ids=tids, is_relative=True)
            self.robot.set_joint_position_target(stack("joint_pos_target"), env_ids=tids)
            self.robot.set_joint_velocity_target(stack("joint_vel_target"), env_ids=tids)
            if len(others):
                oi = self._t_ids(others)
                sub = {kind: {name: {k: v[oi] for k, v in d.items()} for name, d in grp.items()}
                       for kind, grp in pre.items() if isinstance(grp, dict)}
                self.scene.reset_to(sub, env_ids=oi, is_relative=True)
                self.robot.set_joint_position_target(pre_jpt[oi], env_ids=oi)
                self.robot.set_joint_velocity_target(pre_jvt[oi], env_ids=oi)
        self._ik.ee_pos_des[tids] = stack("ik_pos_des")
        self._ik.ee_quat_des[tids] = stack("ik_quat_des")
        self._grip_t[tids] = stack("grip")
        self._des_valid[tids] = True
        if "grip_latch" in snaps[0].payload:
            self._latch[tids] = stack("grip_latch") > 0.5
        if "bump_left" in snaps[0].payload:
            self._bump_left_t[tids] = stack("bump_left").long()
            self._bump_vec_t[tids] = stack("bump_vec")
        for s, g in zip(snaps, groups):
            p = s.payload
            for name, key in (("_fric", "fric"), ("_mass_scale", "mass_scale"), ("_colors", "colors"),
                              ("_light", "light"), ("_cam_jit", "cam_jit"), ("_kin_left", "kin_left"),
                              ("_kin_n", "kin_n"), ("_kin_kind", "kin_kind"), ("_kin_p0", "kin_p0"),
                              ("_kin_q0", "kin_q0"), ("_kin_vec", "kin_vec"), ("_kin_axis", "kin_axis"),
                              ("_slip_steps", "slip_steps"), ("_slip_obj", "slip_obj"), ("_seed", "seed"),
                              ("_rng_calls", "rng_calls"), ("_color_idx", "color_idx")):
                if key in p:
                    getattr(self, name)[g] = p[key]
            self._step[g] = s.step
        self._apply_dynamics(ids)  # re-applies (possibly perturbed) fric / mass_scale
        for i in ids:  # an in-progress slip runs with reduced friction
            if self._slip_steps[i] > 0 and self._slip_obj[i] >= 0:
                self._set_friction(int(i), int(self._slip_obj[i]), 0.05)
        self._apply_render_params(ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        self._needs_rerender = True
        if self.rspec is not None:
            self._w_prev[tids] = self._width_now()[tids]

    # ------------------------------------------------------------------ disturbances
    # Disturbances follow MockSim's semantics (cove/envs/mock.py ``_disturb_one``), implemented
    # physically or as short kinematic animations so they are visible in frames and snapshot-able:
    #   push        object slides 6 cm x magnitude horizontally over PUSH_STEPS control steps
    #               (a held target is released first)
    #   tip         object rotates 90 deg about its bottom edge (lands on a face) over TIP_STEPS
    #   slip        the held object is released (fingers forced open, friction dropped)
    #   move_target a static container (default: random one) and everything resting on/in it shift
    #               8 cm x magnitude (teleport, like MockSim); a held object stays in the hand
    #   ee_bump     the TCP target is shoved 3 cm x magnitude over BUMP_STEPS steps; a held object
    #               is released with probability min(1, 0.4 x magnitude)
    PUSH_STEPS = 6
    TIP_STEPS = 8
    BUMP_STEPS = 4

    def disturb(self, d: Disturbance, env_ids: Sequence[int]) -> None:
        if d.kind == "none":
            return
        if d.kind not in ("slip", "push", "tip", "move_target", "ee_bump"):
            raise ValueError(f"unknown disturbance kind {d.kind}")
        torch = self._torch
        ids = self._ids(env_ids)
        st = self.state()
        held = self._held_objects(st)
        info = self.spec.scene_info()
        mag = float(d.magnitude)
        for i in ids:
            i = int(i)
            g = self._rng(i)
            h = int(held[i])
            if d.kind == "slip":
                j = info.index(d.target) if d.target else h
                if h >= 0 and j == h:
                    self._start_slip(i, h, mag)
            elif d.kind in ("push", "tip"):
                if d.target is not None:
                    j = info.index(d.target)
                else:
                    mov = [k for k, o in enumerate(self.spec.objects)
                           if o.graspable and not o.static and st.obj_pos[i, k, 2] > self.spec.table_z - 0.5]
                    if h >= 0:
                        j = h
                    elif mov:
                        j = mov[int(g.integers(len(mov)))]
                    else:
                        continue
                if h == j:
                    self._start_slip(i, h, 1.0)
                dirv = self._direction(d, g, horizontal=True)
                self._kin_p0[i, j] = st.obj_pos[i, j]
                self._kin_q0[i, j] = st.obj_quat[i, j]
                if d.kind == "push":
                    self._kin_kind[i, j], self._kin_n[i, j] = 1, self.PUSH_STEPS
                    self._kin_vec[i, j] = dirv * 0.06 * mag
                else:
                    self._kin_kind[i, j], self._kin_n[i, j] = 2, self.TIP_STEPS
                    pivot, axis = self._tip_geometry(j, st.obj_pos[i, j], st.obj_quat[i, j], dirv)
                    self._kin_vec[i, j], self._kin_axis[i, j] = pivot, axis
                self._kin_left[i, j] = self._kin_n[i, j]
            elif d.kind == "move_target":
                if d.target is not None:
                    j = info.index(d.target)
                else:
                    cont = [k for k, o in enumerate(self.spec.objects) if o.static and o.container]
                    if not cont:
                        continue
                    j = cont[int(g.integers(len(cont)))]
                dirv = self._direction(d, g, horizontal=True)
                self._shift_with_riders(i, j, dirv * 0.08 * mag, st, h)
            elif d.kind == "ee_bump":
                if d.direction is not None:
                    v = np.asarray(d.direction, float)
                else:
                    a = g.uniform(-math.pi, math.pi)
                    v = np.array([math.cos(a), math.sin(a), g.uniform(-0.3, 0.3)])
                v = v / max(np.linalg.norm(v), 1e-9)
                self._bump_vec_t[i] = torch.as_tensor(v * 0.03 * mag / self.BUMP_STEPS, device=self.device)
                self._bump_left_t[i] = self.BUMP_STEPS
                if h >= 0 and g.random() < min(1.0, 0.4 * mag) and not getattr(self, "no_bump_slip", False):
                    self._start_slip(i, h, 1.0)  # (no_bump_slip: eval_v3_noslip variant only; default False)

    def _held_objects(self, st: SimState) -> np.ndarray:
        """(B,) index of the object between the closed fingers (predicates.holding) or -1."""
        from cove.core.predicates import check_batch

        out = np.full(self.num_envs, -1, np.int64)
        info = self.spec.scene_info()
        for k, o in enumerate(self.spec.objects):
            if o.graspable and not o.static:
                hit = check_batch(f"holding({o.name})", st, info)
                out = np.where(hit & (out < 0), k, out)
        return out

    def _start_slip(self, i: int, j: int, mag: float) -> None:
        self._slip_obj[i] = j
        self._slip_steps[i] = max(8, int(round(10 * mag)))
        self._set_friction(i, j, 0.05)

    def _tip_geometry(self, j: int, p: np.ndarray, q: np.ndarray, dirv: np.ndarray):
        """MockSim ``_tip``: roll about the horizontal body axis closest to z x d, over the bottom
        edge on the d side. Returns (pivot env-local, unit axis)."""
        R = _quat_to_mat_np(q)
        dots = R.T @ np.cross([0.0, 0.0, 1.0], dirv)
        k = int(np.argmax(np.abs(dots)))
        axis = R[:, k] * np.sign(dots[k])
        axis[2] = 0.0
        axis /= max(np.linalg.norm(axis), 1e-9)
        d = np.cross(axis, [0.0, 0.0, 1.0])  # actual toppling direction
        half = 0.5 * np.asarray(self.spec.objects[j].size, float)
        cyl = self.spec.objects[j].resolved_shape() == "cylinder"
        hz = float(np.abs(R[2]) @ half)  # world half-height
        db = R.T @ d  # d in body frame
        if cyl:  # round in body x/y
            hd = half[0] * float(np.linalg.norm(db[:2])) + half[2] * abs(db[2])
        else:
            hd = float(np.abs(db) @ half)
        pivot = p + d * hd - np.array([0.0, 0.0, hz])
        return pivot, axis

    def _animate_kinematic(self) -> None:
        """Advance push/tip animations by one control step (called before the physics substeps)."""
        torch = self._torch
        dt = self.control_dt
        for j in np.nonzero(self._kin_left.any(0))[0]:
            envs = np.nonzero(self._kin_left[:, j] > 0)[0]
            obj = self.objects[j]
            ti = self._t_ids(envs)
            cur = obj.data.root_pos_w[ti].cpu().numpy() - self._origins_np[envs]
            curq = obj.data.root_quat_w[ti].cpu().numpy()
            pose = np.zeros((len(envs), 7))
            vel = np.zeros((len(envs), 6))
            for r, i in enumerate(envs):
                n, left = self._kin_n[i, j], self._kin_left[i, j]
                frac = (n - left + 1) / n
                last = left == 1
                if self._kin_kind[i, j] == 1:  # push
                    p = cur[r].copy()
                    p[:2] = self._kin_p0[i, j, :2] + self._kin_vec[i, j, :2] * frac
                    pose[r] = np.r_[p, curq[r]]
                    if not last:
                        vel[r, :3] = self._kin_vec[i, j] / (n * dt)
                else:  # tip about the pivot edge
                    ax, pv = self._kin_axis[i, j], self._kin_vec[i, j]
                    th = 0.5 * math.pi * frac
                    qr = np.r_[math.cos(th / 2), math.sin(th / 2) * ax]
                    p = pv + _quat_to_mat_np(qr) @ (self._kin_p0[i, j] - pv)
                    pose[r] = np.r_[p, quat_mul(qr, self._kin_q0[i, j])]
                    if not last:
                        w = ax * (0.5 * math.pi / (n * dt))
                        vel[r, :3] = np.cross(w, p - pv)
                        vel[r, 3:] = w
                pose[r, :3] += self._origins_np[i]
                self._kin_left[i, j] -= 1
            obj.write_root_pose_to_sim(torch.as_tensor(pose, device=self.device, dtype=torch.float32), env_ids=ti)
            obj.write_root_velocity_to_sim(torch.as_tensor(vel, device=self.device, dtype=torch.float32), env_ids=ti)
        self._needs_rerender = True

    def _shift_with_riders(self, i: int, j: int, delta: np.ndarray, st: SimState, held: int) -> None:
        """Teleport object j and everything resting on/in it by ``delta`` (MockSim move_target)."""
        from cove.core.geometry import aabb_half

        torch = self._torch
        size = np.array([o.size for o in self.spec.objects], float)
        half = aabb_half(size, st.obj_quat[i])  # (M, 3)
        P = st.obj_pos[i]
        bot = P[:, 2] - half[:, 2]
        present = P[:, 2] > self.spec.table_z - 0.5
        riders = (np.abs(P[:, :2] - P[j, :2]) <= half[j, :2]).all(-1) & present & \
            (bot >= bot[j] - 0.01) & (bot <= P[j, 2] + half[j, 2] + 0.02)
        riders[j] = True
        if held >= 0:
            riders[held] = False
        ti = self._t_ids(np.array([i]))
        for k in np.nonzero(riders)[0]:
            pos = P[k] + np.r_[delta[:2], 0.0] + self._origins_np[i]
            pose = torch.as_tensor(np.r_[pos, st.obj_quat[i, k]], device=self.device, dtype=torch.float32)[None]
            self.objects[k].write_root_pose_to_sim(pose, env_ids=ti)
            self.objects[k].write_root_velocity_to_sim(torch.zeros(1, 6, device=self.device), env_ids=ti)
        self._needs_rerender = True

    @staticmethod
    def _direction(d: Disturbance, g: np.random.Generator, horizontal: bool) -> np.ndarray:
        if d.direction is not None:
            v = np.asarray(d.direction, float)
        elif horizontal:
            a = g.uniform(-math.pi, math.pi)
            v = np.array([math.cos(a), math.sin(a), 0.0])
        else:
            v = g.normal(size=3)
        if horizontal:
            v = np.array([v[0], v[1], 0.0])
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])

    def _tick_disturbances(self) -> None:
        sl = self._slip_steps > 0
        if sl.any():
            self._slip_steps[sl] -= 1
            for i in np.nonzero(sl & (self._slip_steps == 0))[0]:
                j = int(self._slip_obj[i])
                self._set_friction(int(i), j, float(self._fric[i, j]))
                self._slip_obj[i] = -1

    # ------------------------------------------------------------------ physics params
    def _set_friction(self, i: int, j: int, mu: float) -> None:
        view = self.objects[j].root_physx_view
        mats = view.get_material_properties()
        mats[i, :, 0] = mu
        mats[i, :, 1] = 0.9 * mu
        view.set_material_properties(mats, self._torch.tensor([i], dtype=self._torch.int32))

    def _apply_dynamics(self, ids: np.ndarray) -> None:
        torch = self._torch
        cpu_ids = torch.as_tensor(ids, dtype=torch.int32)
        idx = torch.as_tensor(ids, dtype=torch.long)
        for j, obj in enumerate(self.objects):
            view = obj.root_physx_view
            mats = view.get_material_properties()
            mats[idx] = self._mat_default[j][idx]
            fr = torch.as_tensor(self._fric[ids, j], dtype=mats.dtype)
            mats[idx, :, 0] = fr[:, None]
            mats[idx, :, 1] = 0.9 * fr[:, None]
            view.set_material_properties(mats, cpu_ids)
            if self.spec.objects[j].static:
                continue  # kinematic: mass irrelevant
            sc = torch.as_tensor(self._mass_scale[ids, j], dtype=self._mass_default[j].dtype)
            masses = view.get_masses()
            masses[idx] = self._mass_default[j][idx] * sc[:, None]
            view.set_masses(masses, cpu_ids)
            inert = view.get_inertias()
            inert[idx] = self._inertia_default[j][idx] * sc.view(-1, *([1] * (inert.dim() - 1)))
            view.set_inertias(inert, cpu_ids)

    # ------------------------------------------------------------------ render-time randomization
    def _sample_render_params(self, i: int, g: np.random.Generator) -> None:
        """Always sampled (even with cameras=False) so snapshots render identically later."""
        r = self.spec.randomization
        rnd = self.cfg.randomize_render
        base = [o.choices()[int(self._color_idx[i, k])] for k, o in enumerate(self.spec.objects)]
        base.append(self.spec.counter_color)
        jit = [r.color_jitter] * len(base)
        if self.spec.backdrop:
            base.append(self.spec.backdrop_color)
            jit.append(r.backdrop_color_jitter)
        for k, (c, s) in enumerate(zip(base, jit)):
            self._colors[i, k] = np.clip(np.asarray(c) + (g.uniform(-s, s, 3) if rnd else 0.0), 0.0, 1.0)
        if r.light_gain_range is not None:
            gain = g.uniform(*r.light_gain_range) if rnd else 0.5 * sum(r.light_gain_range)
            inten = LIGHT_BASE_INTENSITY * gain
        else:
            inten = g.uniform(*r.light_intensity_range) if rnd else 0.5 * sum(r.light_intensity_range)
        col = np.clip(1.0 + (g.uniform(-r.light_color_jitter, r.light_color_jitter, 3) if rnd else np.zeros(3)), 0.0, 1.0)
        self._light[i] = [inten, *col]
        if rnd:
            dp, dq = jitter_pose(np.zeros(3), np.array([1.0, 0, 0, 0]), g, r.cam_pos_jitter, r.cam_rot_jitter_deg)
        else:
            dp, dq = np.zeros(3), np.array([1.0, 0, 0, 0])
        self._cam_jit[i] = np.concatenate([dp, dq])

    def _usd_stage(self):
        if self._stage is None:
            import omni.usd

            self._stage = omni.usd.get_context().get_stage()
        return self._stage

    def _apply_render_params(self, ids: np.ndarray) -> None:
        if not self.cfg.cameras:
            return  # nothing renders; params stay in the snapshot for a later cameras=True process
        from pxr import Gf

        torch = self._torch
        stage = self._usd_stage()
        keys = list(self.spec.names) + ["counter"] + (["backdrop"] if self.spec.backdrop else [])
        for i in ids:
            paths = self._shader_paths[int(i)]
            for k, key in enumerate(keys):
                c = Gf.Vec3f(*[float(x) for x in self._colors[i, k]])
                for pth in paths.get(key, []):
                    prim = stage.GetPrimAtPath(pth)
                    if prim.IsValid() and prim.GetAttribute("inputs:diffuseColor"):
                        prim.GetAttribute("inputs:diffuseColor").Set(c)
            light = stage.GetPrimAtPath(f"/World/envs/env_{int(i)}/Light")
            if light.IsValid():
                light.GetAttribute("inputs:intensity").Set(float(self._light[i, 0]))
                col = self._light[i, 1:]
                tint = getattr(self.spec, "light_tint", None)  # envs 2/3 (StyledIsaacSceneSpec) only
                if tint is not None:
                    col = np.clip(col * np.asarray(tint, float), 0.0, 1.0)
                light.GetAttribute("inputs:color").Set(Gf.Vec3f(*[float(x) for x in col]))
        # stereo rig extrinsics (+ per-env jitter of the whole rig, rotated about its centre)
        eye, tgt = self.spec.head_pose()
        cam = self.spec.camera
        pos: dict[str, list] = {"left": [], "right": []}
        quat: dict[str, list] = {"left": [], "right": []}
        for i in ids:
            dp, dq = self._cam_jit[i, :3], self._cam_jit[i, 3:]
            (pl, ql), (pr, qr) = stereo_rig_poses(eye + dp, tgt + dp, cam.baseline)
            ctr = eye + dp
            for side, pp, qq in (("left", pl, ql), ("right", pr, qr)):
                pos[side].append(ctr + quat_rotate(dq, pp - ctr))  # env-local
                quat[side].append(quat_mul(dq, qq))
        for side in ("left", "right"):
            self.set_camera_local_poses(side, np.stack(pos[side]), np.stack(quat[side]), ids)

    def set_camera_local_poses(self, side: str, pos: np.ndarray, quat_world_conv: np.ndarray, ids) -> None:
        """Move camera ``side`` of envs ``ids`` to env-local ``pos`` with orientation in Isaac Lab's
        ``world`` camera convention (forward +X, up +Z).

        Written as USD *local* xform ops (the camera prims are children of the env Xform, so local ==
        env-local). Measured on the box: ``Camera.set_world_poses`` (USD world or Fabric
        worldMatrix path) is NOT picked up by the RTX renderer with Fabric enabled (renders kept the
        build-time pose), so per-env rig jitter silently did nothing before this."""
        from isaaclab.utils.math import convert_camera_frame_orientation_convention

        torch = self._torch
        q = torch.as_tensor(np.asarray(quat_world_conv), device=self.device, dtype=torch.float32)
        q = convert_camera_frame_orientation_convention(q, origin="world", target="opengl")
        p = torch.as_tensor(np.asarray(pos), device=self.device, dtype=torch.float32)
        self.cams[side]._view.set_local_poses(p, q, self._t_ids(np.asarray(ids)))
        self._needs_rerender = True

    # ------------------------------------------------------------------ misc
    def close(self, exit_code: int | None = 0) -> None:
        """Ends the PROCESS by default (``hard_exit``): Kit cannot be restarted in-process and its
        graceful shutdown hangs on the remote box. Flush/write results before calling this."""
        close_app(exit_code)


def _quat_to_mat_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _quat_from_rotvec_t(torch, r):
    """(B,3) rotation vectors -> (B,4) wxyz quaternions (safe at 0)."""
    ang = r.norm(dim=-1, keepdim=True)
    k = torch.where(ang > 1e-9, torch.sin(0.5 * ang) / ang.clamp_min(1e-9), torch.full_like(ang, 0.5))
    return torch.cat([torch.cos(0.5 * ang), r * k], dim=-1)


def _quat_apply_t(q, v):
    from isaaclab.utils.math import quat_apply

    return quat_apply(q, v)


__all__ = ["IsaacSim", "IsaacSimCfg", "launch_app", "close_app", "hard_exit", "TARGET_ISAACLAB", "TARGET_ISAACSIM"]
