"""MockSim: a kinematic / quasi-physical numpy tabletop implementing ``SimBackend``.

FOR TESTS AND PIPELINE DEBUGGING ONLY. No result from this backend is ever
reported (DECISIONS.md #3).

Model (per env, batched with numpy):
- Positions are env-local (see scenes.py). The end effector (``ee_pos`` = fingertip
  centre, ``ee_quat`` = hand orientation) follows delta actions (full scale 0.01 m
  and 0.05 rad per step) with a first-order velocity lag, clamped to the
  workspace. ``action[6]`` maps linearly to an absolute finger-opening target
  ``(a + 1) / 2 * 0.08`` m (-1 closed, +1 fully open), approached at 0.3 m/s.
- Closing fingers around an object attaches it; while held, a per-step slip
  hazard grows with load = mass * (g + 0.3 |a_ee|) / (friction * strength * F).
- Free objects fall onto the highest support below their centre (counter,
  container floor/top, another object => stacking). Tall objects may tip when
  dropped hard or when hit high by a fast-moving gripper. The gripper pushes
  free objects it overlaps (unless they sit between open fingers) and cannot
  pass down through them.
- All randomness uses per-env PCG64 generators whose state is part of the
  snapshot, so restore + same actions => bit-identical trajectories.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from cove.core.geometry import (aabb_half, grasp_width, quat_apply, quat_conj, quat_from_axis_angle,
                                quat_from_rotvec, quat_from_yaw, quat_mul, quat_normalize, quat_to_mat,
                                up_alignment)
from cove.core.types import ACTION_DIM, CONTROL_DT, Disturbance, Frames, SceneInfo, SimState, Snapshot
from cove.envs._rng import rng_from_array, rng_to_array
from cove.envs.scenes import COLORS, PARK_DZ, SceneConfig, get_scene

MAX_LIN_SPEED = 0.5  # m/s at |action| = 1 (0.01 m per control step, same as the Isaac backend)
MAX_ANG_SPEED = 2.5  # rad/s at |action| = 1 (0.05 rad per control step)
EE_LAG = 0.5  # fraction of the velocity error closed per step
GRIP_MAX = 0.08  # Franka max finger opening (m)
GRIP_SPEED = 0.3  # m/s
GRAVITY = 9.81
GRIP_FORCE = 10.0  # N, nominal
SLIP_GAIN = 0.02  # per-step slip hazard = SLIP_GAIN * max(load - SLIP_LOAD0, 0)^2
SLIP_LOAD0 = 0.6
EE_RADIUS = 0.02  # horizontal collision radius of the hand
EE_SPAN = 0.08  # vertical collision extent of the hand above the TCP
WALL = 0.01  # wall/floor thickness of hollow containers
EE_DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # gripper pointing down (180 deg about x)
_Q_HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
_J_FAKE = np.random.default_rng(1234).normal(0.0, 0.8, size=(7, 7))  # fake "IK": arm joints = home + J [dpos, dquat]
_COLOR_NAMES = list(COLORS)
_COLOR_RGB = np.array([COLORS[c] for c in _COLOR_NAMES])
_LIGHT = np.array([0.3, 0.2, 1.0]) / np.linalg.norm([0.3, 0.2, 1.0])

# (6 faces, 4 corners, 3) sign pattern of box corners, and the face axis/sign.
_FACE_AXIS = [(a, s) for a in range(3) for s in (1.0, -1.0)]
_FACE_SIGNS = np.zeros((6, 4, 3))
for _f, (_a, _s) in enumerate(_FACE_AXIS):
    for _k, (_sb, _sc) in enumerate(((1, 1), (1, -1), (-1, -1), (-1, 1))):
        _FACE_SIGNS[_f, _k, _a], _FACE_SIGNS[_f, _k, (_a + 1) % 3], _FACE_SIGNS[_f, _k, (_a + 2) % 3] = _s, _sb, _sc


@dataclass
class RenderConfig:
    height: int = 480
    width: int = 640
    randomize: bool = True  # sample lighting / colour / camera jitter at reset (ranges: scene.randomization)


class MockSim:
    name = "mock"
    control_dt = CONTROL_DT

    def __init__(self, num_envs: int = 1, scene: str | SceneConfig = "counter",
                 render_cfg: RenderConfig | None = None, randomize_dynamics: bool = True,
                 seeds: Sequence[int] | None = None):
        self.cfg = get_scene(scene) if isinstance(scene, str) else scene
        self.num_envs = B = int(num_envs)
        self.render_cfg = render_cfg or RenderConfig()
        self.randomize_dynamics = randomize_dynamics
        self._info = self.cfg.scene_info()
        objs = self.cfg.objects
        self.M = M = len(objs)
        self._size = np.array([o.size for o in objs], dtype=float)
        self._static = np.array([o.static for o in objs])
        self._graspable = np.array([o.graspable and not o.static for o in objs])
        self._hollow = np.array([o.hollow for o in objs])
        self._tall = self._size[:, 2] > 1.3 * self._size[:, :2].min(axis=1)
        self._mass0 = np.array([o.mass for o in objs])
        self._lo, self._hi = np.array(self.cfg.workspace_lo), np.array(self.cfg.workspace_hi)
        self._tz = float(self.cfg.table_z)
        self._s: dict[str, np.ndarray] = {
            "ee_pos": np.zeros((B, 3)), "ee_quat": np.tile(EE_DOWN, (B, 1)), "ee_vel": np.zeros((B, 3)),
            "grip": np.full(B, GRIP_MAX),
            "obj_pos": np.zeros((B, M, 3)), "obj_quat": np.tile([1.0, 0, 0, 0], (B, M, 1)),
            "obj_vel": np.zeros((B, M, 3)),
            "held": np.full(B, -1, dtype=np.int64), "held_off": np.zeros((B, 3)), "held_qrel": np.zeros((B, 4)),
            "present": np.ones((B, M), dtype=bool), "color_idx": np.zeros((B, M), dtype=np.int64),
            "friction": np.ones(B), "mass": np.ones((B, M)), "strength": np.ones(B),
            "light": np.ones(B), "col_jit": np.ones((B, M, 3)), "cam_jit": np.zeros((B, 6)),
            "step": np.zeros(B, dtype=np.int64), "seed": np.zeros(B, dtype=np.int64),
        }
        self._rngs: list[np.random.Generator] = [np.random.default_rng(0) for _ in range(B)]
        self._grid_cache: dict[tuple[int, int], np.ndarray] = {}
        self._bg_cache: dict[tuple, np.ndarray] = {}
        self.reset(list(range(B)) if seeds is None else seeds)

    # ------------------------------------------------------------------ API
    def scene_info(self) -> SceneInfo:
        return self._info

    def reset(self, seeds: Sequence[int], env_ids: Sequence[int] | None = None) -> None:
        ids = list(range(self.num_envs)) if env_ids is None else [int(e) for e in env_ids]
        if len(seeds) != len(ids):
            raise ValueError(f"{len(seeds)} seeds for {len(ids)} envs")
        for seed, e in zip(seeds, ids):
            self._reset_env(int(seed), e)

    def step(self, actions: np.ndarray) -> None:
        a = np.clip(np.asarray(actions, dtype=float).reshape(self.num_envs, ACTION_DIM), -1.0, 1.0)
        s, dt = self._s, self.control_dt
        old_pos, old_vel = s["ee_pos"].copy(), s["ee_vel"].copy()
        vel = old_vel + EE_LAG * (a[:, :3] * MAX_LIN_SPEED - old_vel)
        pos = np.clip(old_pos + vel * dt, self._lo, self._hi)
        s["ee_quat"] = quat_normalize(quat_mul(quat_from_rotvec(a[:, 3:6] * MAX_ANG_SPEED * dt), s["ee_quat"]))
        s["ee_pos"] = self._ee_contacts(old_pos, pos)
        s["ee_vel"] = (s["ee_pos"] - old_pos) / dt
        acc = np.linalg.norm(s["ee_vel"] - old_vel, axis=-1) / dt
        self._gripper(a[:, 6])
        self._carry(np.arange(self.num_envs))
        self._slip(acc)
        self._push()
        self._gravity()
        s["step"] += 1

    def state(self) -> SimState:
        s, B = self._s, self.num_envs
        dpose = np.concatenate([s["ee_pos"] - np.array(self.cfg.ee_home), s["ee_quat"] - EE_DOWN], axis=1)
        arm = _Q_HOME + dpose @ _J_FAKE.T
        fingers = np.repeat(0.5 * s["grip"][:, None], 2, axis=1)
        return SimState(
            ee_pos=s["ee_pos"].copy(), ee_quat=s["ee_quat"].copy(), gripper_width=s["grip"].copy(),
            joint_pos=np.concatenate([arm, fingers], axis=1), obj_pos=s["obj_pos"].copy(),
            obj_quat=s["obj_quat"].copy(), obj_lin_vel=s["obj_vel"].copy(),
            obj_ang_vel=np.zeros((B, self.M, 3)), step=s["step"].copy())

    def render(self, env_ids: Sequence[int] | None = None) -> Frames:
        ids = list(range(self.num_envs)) if env_ids is None else [int(e) for e in env_ids]
        pairs = [self._render_env(e) for e in ids]
        return Frames(head_left=np.stack([p[0] for p in pairs]), head_right=np.stack([p[1] for p in pairs]),
                      step=self._s["step"][ids].copy())

    def snapshot(self, env_id: int) -> Snapshot:
        e = int(env_id)
        payload = {k: v[e].copy() for k, v in self._s.items()}
        payload["rng"] = rng_to_array(self._rngs[e])
        meta = {"seed": int(self._s["seed"][e]), "friction": float(self._s["friction"][e]),
                "gripper_strength": float(self._s["strength"][e]),
                "mass": self._s["mass"][e].tolist(), "present": self._s["present"][e].tolist()}
        return Snapshot("mock", self.cfg.name, payload, int(self._s["step"][e]), meta)

    def restore(self, snap: Snapshot, env_ids: Sequence[int]) -> None:
        if snap.backend != "mock" or snap.scene != self.cfg.name:
            raise ValueError(f"cannot restore {snap.backend}/{snap.scene} into mock/{self.cfg.name}")
        for e in env_ids:
            e = int(e)
            for k, v in self._s.items():
                v[e] = snap.payload[k]
            self._rngs[e] = rng_from_array(snap.payload["rng"])

    def disturb(self, d: Disturbance, env_ids: Sequence[int]) -> None:
        for e in env_ids:
            self._disturb_one(d, int(e))

    # ------------------------------------------------- privileged extras
    @property
    def held(self) -> np.ndarray:
        """(B,) index of the held object or -1. Privileged (teachers/tests only)."""
        return self._s["held"].copy()

    def descriptions(self, env_id: int) -> dict[str, str]:
        """Object name -> text noun phrase for this episode, e.g. {"mug_0": "red mug"}."""
        ci = self._s["color_idx"][env_id]
        return {o.name: o.describe(_COLOR_NAMES[ci[i]]) for i, o in enumerate(self.cfg.objects)}

    # -------------------------------------------------------------- reset
    def _reset_env(self, seed: int, e: int) -> None:
        s, cfg, M = self._s, self.cfg, self.M
        rng = np.random.default_rng(seed)
        self._rngs[e] = rng
        rz = cfg.randomization
        if self.randomize_dynamics:
            fr, ms = rng.uniform(*rz.friction_range), rng.uniform(*rz.mass_scale_range, size=M)
            st = rng.uniform(*rz.gripper_strength_range)
        else:
            nom = rz.nominal()
            fr, ms, st = nom["friction"], np.full(M, nom["mass_scale"]), nom["gripper_strength"]
        s["friction"][e], s["mass"][e], s["strength"][e] = fr, ms * self._mass0, st
        placed: list[tuple[float, float, float, float]] = []
        sep = rz.min_obj_separation
        for i, o in enumerate(cfg.objects):
            present = o.static or rng.random() < o.present_prob
            s["color_idx"][e, i] = _COLOR_NAMES.index(o.colors[rng.integers(len(o.colors))])
            q = quat_from_yaw(o.yaw + (0.0 if o.static else rng.uniform(*rz.obj_yaw_range)))
            hx, hy = aabb_half(np.array(o.size), q)[:2]
            xy = np.array(o.pos[:2], dtype=float)
            if o.static:
                xy = xy + rng.uniform(-1.0, 1.0, 2) * rz.fixture_xy_jitter
            elif present:
                m = np.maximum(rz.obj_xy_margin, [hx, hy])
                for k in range(60):  # rejection sampling; the range widens if the spot is crowded
                    jit = np.array(o.pos_jitter) * (1.0 + k / 15) + (0.0 if k < 15 else 0.01 * k)
                    xy = np.clip(np.array(o.pos[:2]) + rng.uniform(-1.0, 1.0, 2) * jit, self._lo[:2] + m, self._hi[:2] - m)
                    if all(abs(xy[0] - px) >= hx + phx + sep or abs(xy[1] - py) >= hy + phy + sep
                           for px, py, phx, phy in placed):
                        break
            if present:
                placed.append((xy[0], xy[1], hx, hy))
            z = self._tz + 0.5 * o.size[2] + (0.0 if present else PARK_DZ)
            s["present"][e, i] = present
            s["obj_pos"][e, i] = (xy[0], xy[1], z)
            s["obj_quat"][e, i] = q
        s["obj_vel"][e] = 0.0
        s["ee_pos"][e] = np.clip(np.array(cfg.ee_home) + rng.uniform(-1, 1, 3) * np.array(cfg.ee_home_jitter),
                                 self._lo, self._hi)
        s["ee_quat"][e], s["ee_vel"][e], s["grip"][e] = EE_DOWN, 0.0, GRIP_MAX
        s["held"][e], s["held_off"][e], s["held_qrel"][e] = -1, 0.0, (1.0, 0, 0, 0)
        s["step"][e], s["seed"][e] = 0, seed
        rc = self.render_cfg
        rr = np.random.default_rng([seed, 1])  # separate stream: render randomization never shifts dynamics
        if rc.randomize:
            rot = np.deg2rad(rz.cam_rot_jitter_deg)
            s["light"][e] = rr.uniform(*rz.light_gain_range)
            s["col_jit"][e] = 1.0 + rr.uniform(-rz.color_jitter, rz.color_jitter, (M, 3))
            s["cam_jit"][e] = np.concatenate([rr.uniform(-rz.cam_pos_jitter, rz.cam_pos_jitter, 3),
                                              rr.uniform(-rot, rot, 3)])
        else:
            s["light"][e], s["col_jit"][e], s["cam_jit"][e] = 1.0, 1.0, 0.0

    # ------------------------------------------------------------ physics
    def _half(self) -> np.ndarray:
        return aabb_half(self._size, self._s["obj_quat"])  # (B, M, 3)

    def _between_fingers(self, j: int, ee_pos: np.ndarray, width: np.ndarray, half: np.ndarray,
                         vertical: bool) -> tuple[np.ndarray, np.ndarray]:
        """(B,) whether object j sits between the open fingers (optionally also at TCP height)."""
        s = self._s
        d = np.einsum("bji,bj->bi", quat_to_mat(s["ee_quat"]), s["obj_pos"][:, j] - ee_pos)  # in ee frame
        gw = grasp_width(self._size[j], s["obj_quat"][:, j])
        ok = (width > gw + 1e-3) & (np.abs(d[:, 1]) < 0.5 * (width - gw) + 0.005) & (np.abs(d[:, 0]) < 0.025)
        if vertical:
            z, hz, tz = s["obj_pos"][:, j, 2], half[:, j, 2], ee_pos[:, 2]
            ok &= (tz >= z - hz - 0.01) & (tz <= z + hz - 0.005)
        return ok, gw

    def _support(self, e: np.ndarray, xy: np.ndarray, bottom: np.ndarray, exclude, half: np.ndarray) -> np.ndarray:
        """Height of the highest surface below ``bottom`` under point ``xy`` for envs ``e``."""
        s = self._s
        P, H, pres, held = s["obj_pos"][e], half[e], s["present"][e], s["held"][e]
        sup = np.full(len(e), self._tz)
        for k in range(self.M):
            valid = pres[:, k] & (held != k) & (np.asarray(exclude) != k)
            d = np.abs(xy - P[:, k, :2])
            hk = H[:, k]
            inside = (d <= hk[:, :2]).all(-1)
            top = P[:, k, 2] + hk[:, 2]
            if self._hollow[k]:
                cand = np.where((d <= hk[:, :2] - WALL).all(-1), P[:, k, 2] - hk[:, 2] + WALL, top)
            else:
                cand = top
            ok = valid & inside & (cand <= bottom + 0.01)
            sup = np.where(ok, np.maximum(sup, cand), sup)
        return sup

    def _ee_contacts(self, old: np.ndarray, pos: np.ndarray) -> np.ndarray:
        s, half, P = self._s, self._half(), self._s["obj_pos"]
        for j in np.nonzero(~self._static)[0]:  # free objects block the hand from above
            free = s["present"][:, j] & (s["held"] != j)
            top = P[:, j, 2] + half[:, j, 2]
            over = (np.abs(pos[:, 0] - P[:, j, 0]) < half[:, j, 0] + EE_RADIUS) & \
                   (np.abs(pos[:, 1] - P[:, j, 1]) < half[:, j, 1] + EE_RADIUS)
            straddle, _ = self._between_fingers(j, pos, s["grip"], half, vertical=False)
            block = free & over & ~straddle & (old[:, 2] >= top - 0.002) & (pos[:, 2] < top)
            pos[:, 2] = np.where(block, top, pos[:, 2])
        e = np.nonzero(s["held"] >= 0)[0]
        if len(e):  # a held object cannot sink into what is below it
            j = s["held"][e]
            q = quat_mul(s["ee_quat"][e], s["held_qrel"][e])
            c = pos[e] + quat_apply(s["ee_quat"][e], s["held_off"][e])
            hz = aabb_half(self._size[j], q)[:, 2]
            sup = self._support(e, c[:, :2], c[:, 2] - hz, j, half)
            pos[e, 2] += np.maximum(sup - (c[:, 2] - hz), 0.0)
        return pos

    def _gripper(self, cmd: np.ndarray) -> None:
        s, dt = self._s, self.control_dt
        target = 0.5 * (cmd + 1.0) * GRIP_MAX  # absolute width target: -1 closed, +1 fully open
        w, hold = s["grip"], s["held"] >= 0
        w_new = np.clip(target, w - GRIP_SPEED * dt, w + GRIP_SPEED * dt)
        opening = target > w + 1e-9
        w_new = np.where(hold & ~opening, w, w_new)  # fingers rest on the held object
        self._release(np.nonzero(hold & opening)[0])
        cand = (target < w - 1e-9) & ~hold
        if cand.any():
            half = self._half()
            best, best_gw = np.full(self.num_envs, -1), np.zeros(self.num_envs)
            for j in np.nonzero(self._graspable)[0]:
                ok, gw = self._between_fingers(j, s["ee_pos"], w, half, vertical=True)
                ok &= cand & s["present"][:, j] & (w_new <= gw) & (gw > best_gw)
                best, best_gw = np.where(ok, j, best), np.where(ok, gw, best_gw)
            e = np.nonzero(best >= 0)[0]
            if len(e):
                w_new[e] = best_gw[e]
                self._attach(e, best[e])
        s["grip"] = w_new

    def _attach(self, e: np.ndarray, j: np.ndarray) -> None:
        s = self._s
        d = np.einsum("bji,bj->bi", quat_to_mat(s["ee_quat"][e]), s["obj_pos"][e, j] - s["ee_pos"][e])
        d[:, 1] = 0.0  # closing fingers centre the object between them
        s["held"][e], s["held_off"][e] = j, d
        s["held_qrel"][e] = quat_mul(quat_conj(s["ee_quat"][e]), s["obj_quat"][e, j])

    def _release(self, e: np.ndarray) -> None:
        self._s["held"][e] = -1  # object keeps the hand's velocity (set while carried)

    def _carry(self, e: np.ndarray) -> None:
        s = self._s
        e = e[s["held"][e] >= 0]
        j = s["held"][e]
        s["obj_pos"][e, j] = s["ee_pos"][e] + quat_apply(s["ee_quat"][e], s["held_off"][e])
        s["obj_quat"][e, j] = quat_mul(s["ee_quat"][e], s["held_qrel"][e])
        s["obj_vel"][e, j] = s["ee_vel"][e]

    def _slip(self, acc: np.ndarray) -> None:
        s = self._s
        e = np.nonzero(s["held"] >= 0)[0]
        if not len(e):
            return
        j = s["held"][e]
        load = s["mass"][e, j] * (GRAVITY + 0.3 * acc[e]) / (s["friction"][e] * s["strength"][e] * GRIP_FORCE)
        hazard = SLIP_GAIN * np.maximum(load - SLIP_LOAD0, 0.0) ** 2
        u = np.array([self._rngs[i].random() for i in e])
        self._release(e[u < hazard])

    def _push(self) -> None:
        s, half, P = self._s, self._half(), self._s["obj_pos"]
        pos, speed = s["ee_pos"], np.linalg.norm(s["ee_vel"][:, :2], axis=-1)
        for j in np.nonzero(~self._static)[0]:
            free = s["present"][:, j] & (s["held"] != j)
            c, hj = P[:, j], half[:, j]
            dx, dy = c[:, 0] - pos[:, 0], c[:, 1] - pos[:, 1]
            px, py = hj[:, 0] + EE_RADIUS - np.abs(dx), hj[:, 1] + EE_RADIUS - np.abs(dy)
            vert = (pos[:, 2] + EE_SPAN > c[:, 2] - hj[:, 2]) & (pos[:, 2] < c[:, 2] + hj[:, 2] - 1e-6)
            straddle, _ = self._between_fingers(j, pos, s["grip"], half, vertical=False)
            hit = free & (px > 0) & (py > 0) & vert & ~straddle
            if not hit.any():
                continue
            alongx = px < py
            P[:, j, 0] += np.where(hit & alongx, np.where(dx >= 0, px, -px), 0.0)
            P[:, j, 1] += np.where(hit & ~alongx, np.where(dy >= 0, py, -py), 0.0)
            if self._tall[j]:  # hit high and fast -> topples away from the hand
                high = pos[:, 2] - (c[:, 2] - hj[:, 2]) > 1.2 * hj[:, 2]
                tip = hit & high & (speed > 0.15) & (up_alignment(s["obj_quat"][:, j]) > 0.9)
                for e in np.nonzero(tip)[0]:
                    self._tip(e, j, P[e, j, :2] - pos[e, :2])

    def _gravity(self) -> None:
        s, dt = self._s, self.control_dt
        P, V, half = s["obj_pos"], s["obj_vel"], self._half()
        for j in np.nonzero(~self._static)[0]:
            e = np.nonzero(s["present"][:, j] & (s["held"] != j))[0]
            if not len(e):
                continue
            hz = half[e, j, 2]
            sup = self._support(e, P[e, j, :2], P[e, j, 2] - hz, j, half)
            air = P[e, j, 2] - hz > sup + 1e-6
            v = np.where(air[:, None], V[e, j], 0.0)
            v[:, 2] -= np.where(air, GRAVITY * dt, 0.0)
            p = P[e, j] + v * dt
            land = air & (p[:, 2] - hz <= sup)
            impact = -v[:, 2]
            p[:, 2] = np.where(land, sup + hz, p[:, 2])
            v[land] = 0.0
            P[e, j], V[e, j] = p, v
            if self._tall[j]:  # hard landings can knock tall objects over
                for i in np.nonzero(land & (impact > 1.0))[0]:
                    b = e[i]
                    if up_alignment(s["obj_quat"][b, j]) > 0.9 and \
                            self._rngs[b].random() < min(0.8, 0.5 * (impact[i] - 1.0)):
                        a = self._rngs[b].uniform(0, 2 * np.pi)
                        self._tip(b, j, np.array([np.cos(a), np.sin(a)]))

    def _tip(self, e: int, j: int, direction: np.ndarray) -> None:
        s = self._s
        d = np.array([direction[0], direction[1], 0.0])
        d /= max(np.linalg.norm(d), 1e-9)
        old_hz = aabb_half(self._size[j], s["obj_quat"][e, j])[2]
        bottom = s["obj_pos"][e, j, 2] - old_hz
        # roll about the body axis closest to z x d, so the object lands flat on a face
        R = quat_to_mat(s["obj_quat"][e, j])
        dots = R.T @ np.cross([0.0, 0.0, 1.0], d)
        k = int(np.argmax(np.abs(dots)))
        axis = R[:, k] * np.sign(dots[k])
        axis[2] = 0.0
        axis /= np.linalg.norm(axis)
        d = np.cross(axis, [0.0, 0.0, 1.0])  # actual toppling direction
        q = quat_from_axis_angle(axis, np.pi / 2)
        s["obj_quat"][e, j] = quat_normalize(quat_mul(q, s["obj_quat"][e, j]))
        s["obj_pos"][e, j, :2] += d[:2] * old_hz  # topples over its edge
        s["obj_pos"][e, j, 2] = bottom + aabb_half(self._size[j], s["obj_quat"][e, j])[2]
        s["obj_vel"][e, j] = 0.0

    # -------------------------------------------------------- disturbances
    def _disturb_one(self, d: Disturbance, e: int) -> None:
        s, rng, mag = self._s, self._rngs[e], float(d.magnitude)
        if d.kind == "none":
            return
        j = self._info.index(d.target) if d.target else None
        held = int(s["held"][e])

        def direction2() -> np.ndarray:
            if d.direction is not None:
                v = np.array(d.direction[:2], dtype=float)
                return v / max(np.linalg.norm(v), 1e-9)
            a = rng.uniform(0, 2 * np.pi)
            return np.array([np.cos(a), np.sin(a)])

        if d.kind == "slip":
            if held >= 0 and (j is None or j == held):
                self._release(np.array([e]))
        elif d.kind in ("push", "tip"):
            if j is None:
                j = held if held >= 0 else int(rng.choice(np.nonzero(self._graspable & s["present"][e])[0]))
            if held == j:
                self._release(np.array([e]))
            if d.kind == "push":
                s["obj_pos"][e, j, :2] += direction2() * 0.06 * mag
            else:
                self._tip(e, j, direction2())
        elif d.kind == "move_target":
            if j is None:
                j = int(rng.choice(np.nonzero(self._static & np.array([o.container for o in self.cfg.objects]))[0]))
            half, P = self._half()[e], s["obj_pos"][e]
            bot = P[:, 2] - half[:, 2]
            riders = (np.abs(P[:, :2] - P[j, :2]) <= half[j, :2]).all(-1) & s["present"][e] & \
                     (bot >= bot[j] - 0.01) & (bot <= P[j, 2] + half[j, 2] + 0.02)
            riders[j] = True
            if held >= 0:
                riders[held] = False  # the held object stays in the hand
            P[riders, :2] += direction2() * 0.08 * mag
        elif d.kind == "ee_bump":
            if d.direction is not None:
                v = np.array(d.direction, dtype=float)
            else:
                v = np.append(direction2(), rng.uniform(-0.3, 0.3))
            s["ee_pos"][e] = np.clip(s["ee_pos"][e] + v / np.linalg.norm(v) * 0.03 * mag, self._lo, self._hi)
            self._carry(np.array([e]))
            if held >= 0 and rng.random() < min(1.0, 0.4 * mag):
                self._release(np.array([e]))
        else:
            raise ValueError(d.kind)

    # ------------------------------------------------------------ render
    def _pixel_dirs(self, H: int, W: int) -> np.ndarray:
        if (H, W) not in self._grid_cache:
            f = 0.5 * W / np.tan(0.5 * np.deg2rad(self.cfg.camera.hfov_deg))
            u, v = np.meshgrid((np.arange(W) + 0.5 - 0.5 * W) / f, (np.arange(H) + 0.5 - 0.5 * H) / f)
            self._grid_cache[(H, W)] = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)
        return self._grid_cache[(H, W)]

    def _render_env(self, e: int) -> tuple[np.ndarray, np.ndarray]:
        s, cam, rc = self._s, self.cfg.camera, self.render_cfg
        H, W = rc.height, rc.width
        jit = s["cam_jit"][e]
        eye0, tgt = self.cfg.head_pose()
        c0 = np.array(eye0) + jit[:3]
        fwd = np.array(tgt) - c0
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        Rwc = quat_to_mat(quat_from_rotvec(jit[3:])) @ np.stack([right, np.cross(fwd, right), fwd])
        pts, col, nrm, two = self._faces(e)
        gain = s["light"][e]
        f = 0.5 * W / np.tan(0.5 * np.deg2rad(cam.hfov_deg))
        lam = nrm @ _LIGHT
        shade = np.clip(col * gain * (0.45 + 0.55 * np.where(two, np.abs(lam), np.maximum(lam, 0.0))[:, None]), 0, 1)
        centre = pts.mean(1)
        out = []
        for sign in (-1.0, 1.0):  # left eye, right eye
            eye = c0 + sign * 0.5 * cam.baseline * Rwc[0]
            key = (sign, H, W, gain, jit.tobytes())  # background is static within an episode
            if key not in self._bg_cache:
                if len(self._bg_cache) > 4 * self.num_envs + 8:
                    self._bg_cache.clear()
                self._bg_cache[key] = self._background(eye, Rwc, H, W, gain)
            img = self._bg_cache[key].copy()
            pc = (pts - eye) @ Rwc.T  # (N, 4, 3) camera frame
            keep = (two | (np.einsum("ni,ni->n", nrm, eye - centre) > 0)) & (pc[..., 2] > 0.02).all(1)
            idx = np.nonzero(keep)[0]
            idx = idx[np.argsort(-np.linalg.norm(centre[idx] - eye, axis=1), kind="stable")]  # painter: far first
            uv = f * pc[idx, :, :2] / pc[idx, :, 2:3] + np.array([0.5 * W, 0.5 * H])
            _fill_quads(img, uv, shade[idx])
            out.append((img * 255).astype(np.uint8))
        return out[0], out[1]

    def _background(self, eye: np.ndarray, Rwc: np.ndarray, H: int, W: int, gain: float) -> np.ndarray:
        d = self._pixel_dirs(H, W) @ Rwc  # world ray directions
        t = np.where(d[:, 2] < -1e-6, (self._tz - eye[2]) / np.minimum(d[:, 2], -1e-6), np.inf)
        x, y = eye[0] + t * d[:, 0], eye[1] + t * d[:, 1]
        (cx, cy), (sx, sy) = self.cfg.counter_center_xy, self.cfg.counter_size_xy
        xlo, xhi, ylo, yhi = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2
        table = np.isfinite(t) & (x >= xlo) & (x <= xhi) & (y >= ylo) & (y <= yhi)
        img = np.empty((H * W, 3))
        img[:] = np.array([0.78, 0.8, 0.84]) * (0.8 + 0.2 * np.clip(d[:, 2:3] + 0.5, 0, 1))  # wall
        img[np.isfinite(t) & ~table] = (0.35, 0.33, 0.32)  # floor beyond the counter
        tx, ty = x[table], y[table]
        checker = ((np.floor(tx / 0.1) + np.floor(ty / 0.1)) % 2)[:, None]
        img[table] = np.array([0.62, 0.55, 0.47]) * (0.92 + 0.08 * checker)
        return (img * gain).clip(0, 1).reshape(H, W, 3)

    def _faces(self, e: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """World-space quads for objects and gripper: pts (N,4,3), rgb (N,3), normal (N,3), two_sided (N,)."""
        s = self._s
        P, C, N, T = [], [], [], []

        def box(c, R, h, col, hollow=False):
            pts = c + (_FACE_SIGNS * h) @ R.T
            for fi, (a, sg) in enumerate(_FACE_AXIS):
                if hollow and a == 2:  # open top; the floor is drawn as an inner quad
                    if sg < 0:
                        P.append(c + (_FACE_SIGNS[fi] * (h - [WALL, WALL, 0])) @ R.T + R[:, 2] * WALL)
                        C.append(col * 0.6), N.append(R[:, 2]), T.append(False)
                    continue
                P.append(pts[fi]), C.append(col), N.append(sg * R[:, a]), T.append(hollow)

        for j in np.nonzero(s["present"][e])[0]:
            box(s["obj_pos"][e, j], quat_to_mat(s["obj_quat"][e, j]), 0.5 * self._size[j],
                _COLOR_RGB[s["color_idx"][e, j]] * s["col_jit"][e, j], bool(self._hollow[j]))
        R, c, w = quat_to_mat(s["ee_quat"][e]), s["ee_pos"][e], s["grip"][e]
        for off, size, g in (((0, 0, -0.07), (0.03, 0.12, 0.03), 0.25),
                             ((0, 0.5 * w + 0.008, -0.025), (0.02, 0.016, 0.05), 0.45),
                             ((0, -0.5 * w - 0.008, -0.025), (0.02, 0.016, 0.05), 0.45)):
            box(c + R @ np.array(off), R, 0.5 * np.array(size), np.full(3, g))
        return np.array(P), np.array(C), np.array(N), np.array(T)


def _fill_quads(img: np.ndarray, uv: np.ndarray, colors: np.ndarray) -> None:
    """Paint convex quads uv (N,4,2) in pixel coords, in order, with colors (N,3) (in place)."""
    H, W = img.shape[:2]
    nxt = np.roll(uv, -1, axis=1)
    area = np.sum(uv[..., 0] * nxt[..., 1] - nxt[..., 0] * uv[..., 1], axis=1)
    sgn = np.sign(area)[:, None]
    # edge functions e = A x + B y + C, >= 0 inside (for either winding)
    A, Bc = -(nxt[..., 1] - uv[..., 1]) * sgn, (nxt[..., 0] - uv[..., 0]) * sgn
    Cc = -(A * uv[..., 0] + Bc * uv[..., 1])
    lo = np.floor(uv.min(1)).astype(int).clip(0, [W, H])
    hi = np.ceil(uv.max(1)).astype(int).clip(0, [W, H])
    xs, ys = np.arange(W) + 0.5, np.arange(H) + 0.5
    for i in range(len(uv)):
        (x0, y0), (x1, y1) = lo[i], hi[i]
        if x0 >= x1 or y0 >= y1 or area[i] == 0:
            continue
        e = A[i, :, None, None] * xs[None, None, x0:x1] + Bc[i, :, None, None] * ys[None, y0:y1, None] \
            + Cc[i, :, None, None]
        img[y0:y1, x0:x1][(e >= 0).all(0)] = colors[i]
