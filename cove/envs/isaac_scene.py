"""Scene specification + Isaac Lab scene-config builder for the Isaac backend.

Target stack: **Isaac Lab v2.3.2 on Isaac Sim 5.1.0** (Python 3.11, torch 2.7.0+cu128).
See docs/REMOTE_SETUP.md for why not Isaac Lab 3.0 yet.

Two layers:

1. Pure-python/numpy (importable anywhere, unit-tested locally):
   ``ObjectSpec``, ``RandomizationSpec``, ``IsaacSceneSpec``, ``spec_from_config``,
   ``default_counter_spec``, ``sample_layout``, and camera geometry helpers.
2. ``build_scene_cfg(spec, num_envs, ...)``: imports ``isaaclab`` lazily and must only
   be called after the Kit app has been launched (``cove.envs.isaac.launch_app``).

Frame conventions (match cove/core/types.py): metres, z up, quaternions wxyz.
All poses in a spec are in the *env-local* frame (env origin at the floor below the
robot base); the robot base sits at ``(0, 0, table_z)``, +x points over the counter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from cove.core.types import ObjectInfo, SceneInfo

# Franka TCP offset from panda_hand along hand z (same value Isaac Lab's Franka IK-rel tasks use).
FRANKA_TCP_OFFSET = (0.0, 0.0, 0.107)
from cove.envs.scenes import HEAD_EYE, HEAD_LOOK  # noqa: E402  (pure python; default stereo rig)

# Horizontal aperture (mm) of the default Isaac pinhole camera; focal length is derived from HFOV.
CAM_HORIZONTAL_APERTURE = 20.955

_CYLINDER_CATS = {"mug", "cup", "can", "bottle", "jar", "glass", "cylinder"}
_SPHERE_CATS = {"ball", "sphere", "orange", "apple", "fruit"}
_PALETTE = {
    "mug": (0.80, 0.15, 0.15),
    "block": (0.15, 0.35, 0.85),
    "bin": (0.35, 0.35, 0.38),
    "zone": (0.20, 0.70, 0.25),
    "plate": (0.92, 0.92, 0.88),
}


# --------------------------------------------------------------------------
# Spec dataclasses
# --------------------------------------------------------------------------
def _park_dz() -> float:
    """Absent objects live ``table_z + PARK_DZ`` below their resting height (scenes.PARK_DZ)."""
    try:
        from cove.envs.scenes import PARK_DZ

        return float(PARK_DZ)
    except Exception:  # pragma: no cover - scenes.py is pure python, should always import
        return -1.0


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    category: str
    size: tuple[float, float, float]
    static: bool = False
    graspable: bool = True
    container: bool = False
    color: tuple[float, float, float] | None = None  # nominal linear RGB in [0, 1]
    shape: str | None = None  # "box" | "cylinder" | "sphere" | "open_box" | "zone" | None = infer
    mass: float | None = None  # kg; None -> 0.15 for movables
    usd_path: str | None = None  # optional USD asset instead of a primitive
    pos: tuple[float, float, float] | None = None  # nominal env-local position (centre); None -> auto
    yaw: float = 0.0  # nominal yaw (rad)
    pos_jitter: tuple[float, float] = (0.0, 0.0)  # movables: xy +- around pos (MockSim semantics)
    present_prob: float = 1.0  # movables: P(object is in the episode); absent ones are parked
    palette: tuple[tuple[float, float, float], ...] = ()  # per-episode colour choices (RGB)
    color_names: tuple[str, ...] = ()  # names matching ``palette`` (for text descriptions)
    label: str | None = None  # text noun; default = category

    def resolved_shape(self) -> str:
        if self.shape:
            return self.shape
        if self.category == "zone":
            return "zone"
        if self.container and self.category in {"bin", "box", "tray", "basket"}:
            return "open_box"
        if self.category in _CYLINDER_CATS:
            return "cylinder"
        if self.category in _SPHERE_CATS:
            return "sphere"
        return "box"

    def resolved_color(self) -> tuple[float, float, float]:
        if self.color is not None:
            return tuple(float(c) for c in self.color)  # type: ignore[return-value]
        if self.palette:
            return tuple(self.palette[0])  # type: ignore[return-value]
        return _PALETTE.get(self.category, (0.6, 0.6, 0.6))

    def choices(self) -> tuple[tuple[float, float, float], ...]:
        return tuple(self.palette) if self.palette else (self.resolved_color(),)

    def resolved_mass(self) -> float:
        return float(self.mass) if self.mass is not None else 0.15

    def describe(self, color_idx: int) -> str:
        """Same rule as scenes.ObjectSpec.describe: fixtures by noun, movables '<color> <noun>'."""
        noun = self.label or self.category
        if self.static or not self.color_names:
            return noun
        return f"{self.color_names[int(color_idx) % len(self.color_names)]} {noun}"


@dataclass(frozen=True)
class RandomizationSpec:
    """Per-env randomization ranges. Start-state + dynamics are applied on reset(seed);
    render-time params are also sampled on reset and stored in snapshots.
    Field names are shared with ``cove.envs.scenes.Randomization``."""

    # start state
    obj_xy_margin: float = 0.05  # keep sampled object centres this far inside the workspace
    obj_yaw_range: tuple[float, float] = (-math.pi, math.pi)
    min_obj_separation: float = 0.02  # gap between footprints (m)
    fixture_xy_jitter: float = 0.0  # fixtures (bins, zones) stay at their nominal pose by default
    joint_noise: float = 0.05  # rad on arm joints; used only when the spec has no ee_home
    # dynamics
    friction_range: tuple[float, float] = (0.5, 1.2)  # object static friction; dynamic = 0.9 * static
    mass_scale_range: tuple[float, float] = (0.7, 1.3)
    # render-time
    color_jitter: float = 0.08  # additive per-channel jitter on object/counter colours
    light_intensity_range: tuple[float, float] = (1500.0, 4500.0)  # per-env sphere light (if no gain range)
    light_gain_range: tuple[float, float] | None = None  # scenes.py: multiplier on LIGHT_BASE_INTENSITY
    light_color_jitter: float = 0.1
    backdrop_color_jitter: float = 0.15  # per-env colour of the backdrop walls
    cam_pos_jitter: float = 0.01  # m, per-env extrinsic jitter of the stereo rig (both eyes together)
    cam_rot_jitter_deg: float = 1.5


LIGHT_BASE_INTENSITY = 3000.0  # per-env sphere light, nominal
COUNTER_SLAB = 0.05  # thickness of the counter-top collider


@dataclass(frozen=True)
class CameraSpec:
    width: int = 640  # 0.31 MP
    height: int = 480
    hfov_deg: float = 90.0
    baseline: float = 0.065
    head_pos: tuple[float, float, float] | None = None  # env-local; None -> derived from table_z
    look_at: tuple[float, float, float] | None = None
    clip: tuple[float, float] = (0.03, 6.0)
    wrist: bool = False
    wrist_width: int = 320
    wrist_height: int = 240


@dataclass(frozen=True)
class IsaacSceneSpec:
    scene: str
    objects: tuple[ObjectSpec, ...]
    workspace_lo: tuple[float, float, float]
    workspace_hi: tuple[float, float, float]
    table_z: float = 0.9
    counter_center_xy: tuple[float, float] = (0.55, 0.0)
    counter_size_xy: tuple[float, float] = (0.9, 1.5)
    counter_color: tuple[float, float, float] = (0.75, 0.68, 0.55)
    # Visual-only walls (back + sides) around each env. They stop the 90 deg head cameras from
    # seeing neighbouring envs (whose robots move independently -> frame leakage between branches)
    # and block most light cross-talk between per-env lights.
    backdrop: bool = True
    backdrop_color: tuple[float, float, float] = (0.85, 0.85, 0.82)
    randomization: RandomizationSpec = field(default_factory=RandomizationSpec)
    camera: CameraSpec = field(default_factory=CameraSpec)
    ee_home: tuple[float, float, float] | None = None  # env-local TCP start position (scenes.py)
    ee_home_jitter: tuple[float, float, float] = (0.0, 0.0, 0.0)
    park_dz: float = field(default_factory=_park_dz)

    @property
    def ground_z(self) -> float:
        """Floor height. Absent objects rest ON the floor at exactly table_z + h/2 + park_dz
        (MockSim's parking height), so the floor sits at table_z + park_dz when that is below 0."""
        return min(0.0, self.table_z + self.park_dz)

    def scene_info(self) -> SceneInfo:
        return SceneInfo(
            scene=self.scene,
            objects=tuple(
                ObjectInfo(o.name, o.category, tuple(o.size), o.static, o.graspable, o.container)  # type: ignore[arg-type]
                for o in self.objects
            ),
            workspace_lo=tuple(self.workspace_lo),  # type: ignore[arg-type]
            workspace_hi=tuple(self.workspace_hi),  # type: ignore[arg-type]
            table_z=self.table_z,
        )

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(o.name for o in self.objects)

    def head_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """(eye, target) of the stereo rig centre, env-local."""
        eye = self.camera.head_pos or (HEAD_EYE[0], HEAD_EYE[1], self.table_z + HEAD_EYE[2])
        tgt = self.camera.look_at or (HEAD_LOOK[0], HEAD_LOOK[1], self.table_z + HEAD_LOOK[2])
        return np.asarray(eye, float), np.asarray(tgt, float)


@dataclass(frozen=True)
class DecorSpec:
    """Visual-only geometry (envs 2/3: cove.envs.scenes_extra.Decor); not an object, not in SceneInfo."""

    name: str
    shape: str  # box | cylinder | sphere
    size: tuple[float, float, float]
    pos: tuple[float, float, float]
    color: tuple[float, float, float]
    yaw: float = 0.0
    roughness: float = 0.6
    metallic: float = 0.0
    collide: bool = False
    parent: str | None = None  # object name: child prim of that object (moves with it); pos relative to its centre


@dataclass(frozen=True)
class StyledIsaacSceneSpec(IsaacSceneSpec):
    """IsaacSceneSpec + render-only style (envs 2/3). Built by ``spec_from_config`` ONLY for configs with a
    ``style`` (scenes_extra.StyledSceneConfig); environment 1 keeps the plain IsaacSceneSpec, so its spec and
    scene are unchanged. ``build_scene_cfg`` reads these fields with getattr defaults equal to env 1's values."""

    counter_roughness: float = 0.7
    counter_mdl: str | None = None
    cabinet_color: tuple[float, float, float] | None = None
    floor_color: tuple[float, float, float] | None = None
    dome_intensity: float = 800.0
    dome_color: tuple[float, float, float] = (0.9, 0.9, 0.95)
    light_pos: tuple[float, float, float] | None = None
    light_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    decor: tuple[DecorSpec, ...] = ()
    env_id: str = ""
    robot: str = "franka"  # cove.envs.robots name; "franka" = environment 1's robot


# --------------------------------------------------------------------------
# Adapter from cove/envs/scenes.py configs (duck-typed so either side can evolve)
# --------------------------------------------------------------------------
def _get(obj: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if hasattr(obj, n):
            return getattr(obj, n)
    return default


def _color_table() -> dict[str, tuple[float, float, float]]:
    try:
        from cove.envs.scenes import COLORS

        return dict(COLORS)
    except Exception:  # pragma: no cover
        return {}


def spec_from_config(cfg: Any, camera: CameraSpec | None = None) -> IsaacSceneSpec:
    """Build an IsaacSceneSpec from a ``cove.envs.scenes.SceneConfig``, a ``SceneInfo``, or a dict.

    Fields read (all optional unless marked):
      scene|name (str, required), objects (required; each: name, category, size, static,
      graspable, container, colors (names in scenes.COLORS; [0] nominal) | color (RGB), shape,
      mass, usd_path|usd, pos|init_pos|position, yaw, pos_jitter, present_prob, label),
      workspace_lo, workspace_hi (required), table_z, counter_center_xy, counter_size_xy,
      counter_color, ee_home, ee_home_jitter, camera (head_pos, look_at, baseline, hfov_deg),
      randomization (object or dict with RandomizationSpec field names; MockSim-only fields such
      as gripper_strength_range are ignored).
    """
    if isinstance(cfg, IsaacSceneSpec):
        return cfg if camera is None else _replace(cfg, camera=camera)
    table = _color_table()
    objs = []
    for o in _get(cfg, "objects"):
        pos = _get(o, "pos", "init_pos", "position")
        names = tuple(str(c) for c in (_get(o, "colors") or ()) if str(c) in table)
        palette = tuple(table[c] for c in names)
        col = _get(o, "color")  # nominal RGB (scenes.ObjectSpec.color == COLORS[colors[0]])
        if col is None and palette:
            col = palette[0]
        objs.append(
            ObjectSpec(
                name=str(_get(o, "name")),
                category=str(_get(o, "category", default="block")),
                size=tuple(float(s) for s in _get(o, "size")),  # type: ignore[arg-type]
                static=bool(_get(o, "static", default=False)),
                graspable=bool(_get(o, "graspable", default=True)),
                container=bool(_get(o, "container", default=False)),
                color=None if col is None else tuple(float(c) for c in col),  # type: ignore[arg-type]
                shape=_get(o, "shape"),
                mass=_get(o, "mass"),
                usd_path=_get(o, "usd_path", "usd"),
                pos=None if pos is None else tuple(float(p) for p in pos),  # type: ignore[arg-type]
                yaw=float(_get(o, "yaw", default=0.0)),
                pos_jitter=tuple(float(x) for x in (_get(o, "pos_jitter") or (0.0, 0.0))),  # type: ignore[arg-type]
                present_prob=float(_get(o, "present_prob", default=1.0)),
                palette=palette, color_names=names,
                label=_get(o, "label"),
            )
        )
    rnd_src = _get(cfg, "randomization")
    rnd = RandomizationSpec()
    if rnd_src is not None:
        kw = {}
        for f in RandomizationSpec.__dataclass_fields__:
            v = _get(rnd_src, f)
            if v is not None:
                kw[f] = tuple(v) if isinstance(v, (list, tuple)) else v
        rnd = RandomizationSpec(**kw)
    table_z = float(_get(cfg, "table_z", default=0.9))
    kw2: dict[str, Any] = {}
    for f in ("counter_center_xy", "counter_size_xy", "counter_color", "ee_home", "ee_home_jitter"):
        v = _get(cfg, f)
        if v is not None:
            kw2[f] = tuple(float(x) for x in v)
    if camera is None:
        c = _get(cfg, "camera")
        camera = CameraSpec()
        if c is not None and not isinstance(c, CameraSpec):
            ckw = {k: _get(c, k) for k in ("head_pos", "look_at", "baseline", "hfov_deg") if _get(c, k) is not None}
            camera = _replace_cam(camera, **ckw)
        elif isinstance(c, CameraSpec):
            camera = c
    style = _get(cfg, "style")
    if style is not None:  # envs 2/3 only (scenes_extra.StyledSceneConfig); env 1 never takes this branch
        return _styled_spec(cfg, style, objs, table_z, rnd, camera, kw2)
    return IsaacSceneSpec(
        scene=str(_get(cfg, "scene", "name")),
        objects=tuple(objs),
        workspace_lo=tuple(float(x) for x in _get(cfg, "workspace_lo")),  # type: ignore[arg-type]
        workspace_hi=tuple(float(x) for x in _get(cfg, "workspace_hi")),  # type: ignore[arg-type]
        table_z=table_z,
        randomization=rnd,
        camera=camera,
        **kw2,
    )


def _styled_spec(cfg: Any, style: Any, objs: list, table_z: float, rnd: RandomizationSpec, camera: CameraSpec,
                 kw2: dict) -> StyledIsaacSceneSpec:
    t3 = lambda v: None if v is None else tuple(float(x) for x in v)  # noqa: E731
    decor = tuple(DecorSpec(name=str(_get(d, "name")), shape=str(_get(d, "shape", default="box")),
                            size=t3(_get(d, "size")), pos=t3(_get(d, "pos")), color=t3(_get(d, "color")),
                            yaw=float(_get(d, "yaw", default=0.0)), roughness=float(_get(d, "roughness", default=0.6)),
                            metallic=float(_get(d, "metallic", default=0.0)),
                            collide=bool(_get(d, "collide", default=False)), parent=_get(d, "parent"))
                  for d in (_get(style, "decor") or ()))
    kw = dict(kw2)
    for f in ("counter_color", "backdrop_color"):
        if _get(style, f) is not None:
            kw[f] = t3(_get(style, f))
    return StyledIsaacSceneSpec(
        scene=str(_get(cfg, "scene", "name")),
        objects=tuple(objs),
        workspace_lo=tuple(float(x) for x in _get(cfg, "workspace_lo")),  # type: ignore[arg-type]
        workspace_hi=tuple(float(x) for x in _get(cfg, "workspace_hi")),  # type: ignore[arg-type]
        table_z=table_z, randomization=rnd, camera=camera,
        counter_roughness=float(_get(style, "counter_roughness", default=0.7)),
        counter_mdl=_get(style, "counter_mdl"),
        cabinet_color=t3(_get(style, "cabinet_color")),
        floor_color=t3(_get(style, "floor_color")),
        dome_intensity=float(_get(style, "dome_intensity", default=800.0)),
        dome_color=t3(_get(style, "dome_color")) or (0.9, 0.9, 0.95),
        light_pos=t3(_get(style, "light_pos")),
        light_tint=t3(_get(style, "light_tint")) or (1.0, 1.0, 1.0),
        decor=decor, env_id=str(_get(cfg, "env_id", default="")), robot=str(_get(cfg, "robot", default="franka")),
        **kw,
    )


def _replace_cam(cam: CameraSpec, **kw: Any) -> CameraSpec:
    import dataclasses

    kw = {k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in kw.items()}
    return dataclasses.replace(cam, **kw)


def _replace(spec: IsaacSceneSpec, **kw: Any) -> IsaacSceneSpec:
    import dataclasses

    return dataclasses.replace(spec, **kw)


def default_counter_spec(camera: CameraSpec | None = None) -> IsaacSceneSpec:
    """Fallback 'counter' scene used by the smoke test (independent of scenes.py)."""
    tz = 0.9
    return IsaacSceneSpec(
        scene="counter",
        objects=(
            ObjectSpec("mug_0", "mug", (0.08, 0.08, 0.10), color=(0.8, 0.15, 0.15)),
            ObjectSpec("block_0", "block", (0.05, 0.05, 0.05), color=(0.15, 0.35, 0.85)),
            ObjectSpec("block_1", "block", (0.05, 0.05, 0.05), color=(0.95, 0.80, 0.10)),
            ObjectSpec("bin_0", "bin", (0.20, 0.25, 0.08), static=True, graspable=False, container=True,
                       pos=(0.55, -0.40, tz + 0.04)),
            ObjectSpec("zone_0", "zone", (0.18, 0.18, 0.002), static=True, graspable=False, container=True,
                       pos=(0.55, 0.40, tz + 0.001)),
        ),
        workspace_lo=(0.30, -0.30, tz),
        workspace_hi=(0.75, 0.30, tz + 0.45),
        table_z=tz,
        camera=camera or CameraSpec(),
    )


# --------------------------------------------------------------------------
# Pure-numpy geometry helpers (wxyz quaternions)
# --------------------------------------------------------------------------
def focal_length_for_hfov(hfov_deg: float, horizontal_aperture: float = CAM_HORIZONTAL_APERTURE) -> float:
    return horizontal_aperture / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_from_axis_angle(axis: Sequence[float], angle: float) -> np.ndarray:
    ax = np.asarray(axis, float)
    n = np.linalg.norm(ax)
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    ax = ax / n
    return np.concatenate([[math.cos(angle / 2)], math.sin(angle / 2) * ax])


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    return r @ np.asarray(v, float)


def look_at_quat_world(eye: Sequence[float], target: Sequence[float]) -> np.ndarray:
    """Quaternion (wxyz) for Isaac Lab's ``convention="world"`` camera frame
    (forward +X, up +Z, left +Y) looking from ``eye`` to ``target`` with zero roll."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    yaw = math.atan2(f[1], f[0])
    pitch = math.asin(-f[2])  # +pitch about +Y tilts +X downwards
    return quat_mul(quat_from_axis_angle((0, 0, 1), yaw), quat_from_axis_angle((0, 1, 0), pitch))


def stereo_rig_poses(eye: Sequence[float], target: Sequence[float], baseline: float
                     ) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """((pos_left, quat_left), (pos_right, quat_right)), parallel optical axes, world convention."""
    q = look_at_quat_world(eye, target)
    left = quat_rotate(q, np.array([0.0, baseline / 2.0, 0.0]))
    e = np.asarray(eye, float)
    return (e + left, q), (e - left, q)


def jitter_pose(pos: np.ndarray, quat: np.ndarray, rng: np.random.Generator, pos_sigma: float, rot_deg: float
                ) -> tuple[np.ndarray, np.ndarray]:
    dp = rng.uniform(-pos_sigma, pos_sigma, 3)
    axis = rng.normal(size=3)
    ang = math.radians(rng.uniform(-rot_deg, rot_deg))
    return pos + dp, quat_mul(quat_from_axis_angle(axis, ang), quat)


# --------------------------------------------------------------------------
# Start-state layout sampling (numpy, deterministic given rng)
# --------------------------------------------------------------------------
def nominal_positions(spec: IsaacSceneSpec) -> np.ndarray:
    """(M, 3) nominal env-local centres; objects without ``pos`` get a grid in the workspace."""
    lo, hi = np.asarray(spec.workspace_lo), np.asarray(spec.workspace_hi)
    free = [i for i, o in enumerate(spec.objects) if o.pos is None]
    out = np.zeros((len(spec.objects), 3))
    n = max(len(free), 1)
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    for k, i in enumerate(free):
        r, c = divmod(k, cols)
        x = lo[0] + (r + 0.5) * (hi[0] - lo[0]) / rows
        y = lo[1] + (c + 0.5) * (hi[1] - lo[1]) / cols
        out[i] = (x, y, spec.table_z + spec.objects[i].size[2] / 2 + 0.002)
    for i, o in enumerate(spec.objects):
        if o.pos is not None:
            out[i] = o.pos
    return out


@dataclass
class Layout:
    pos: np.ndarray  # (M, 3) env-local centres (absent objects parked at +park_dz)
    quat: np.ndarray  # (M, 4) wxyz
    present: np.ndarray  # (M,) bool
    color_idx: np.ndarray  # (M,) int index into ObjectSpec.choices()


def _aabb_half_xy(size: Sequence[float], yaw: float) -> tuple[float, float]:
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    return 0.5 * (c * size[0] + s * size[1]), 0.5 * (s * size[0] + c * size[1])


def sample_layout(spec: IsaacSceneSpec, rng: np.random.Generator, max_tries: int = 60) -> Layout:
    """Sample one env's start layout, env-local, following MockSim's rules (cove/envs/mock.py):

    objects in spec order; ``present = static or U < present_prob``; colour index uniform over
    ``choices()``; yaw = nominal (+ U(obj_yaw_range) for movables, 0 for spheres); fixtures at
    ``pos`` + U(+-fixture_xy_jitter); present movables with a nominal ``pos`` rejection-sampled
    at ``pos + U(+-pos_jitter)`` (range widens when crowded), movables without ``pos`` uniform
    in the workspace; axis-aligned footprint separation ``min_obj_separation``; absent objects at
    their nominal xy and z = table_z + h/2 + park_dz.
    """
    r = spec.randomization
    nom = nominal_positions(spec)
    M = len(spec.objects)
    pos = nom.copy()
    yaw = np.zeros(M)
    present = np.ones(M, bool)
    cidx = np.zeros(M, np.int64)
    lo_w = np.asarray(spec.workspace_lo[:2], float)
    hi_w = np.asarray(spec.workspace_hi[:2], float)
    placed: list[tuple[float, float, float, float]] = []
    sep = r.min_obj_separation
    for i, o in enumerate(spec.objects):
        present[i] = o.static or rng.random() < o.present_prob
        cidx[i] = rng.integers(len(o.choices()))
        sph = o.resolved_shape() == "sphere"
        yaw[i] = 0.0 if sph else o.yaw + (0.0 if o.static else rng.uniform(*r.obj_yaw_range))
        hx, hy = _aabb_half_xy(o.size, yaw[i])
        xy = nom[i, :2].copy()
        if o.static:
            if r.fixture_xy_jitter:
                xy = xy + rng.uniform(-1.0, 1.0, 2) * r.fixture_xy_jitter
        elif present[i]:
            m = np.maximum(r.obj_xy_margin, [hx, hy])
            for k in range(max_tries):
                if o.pos is not None:
                    jit = np.asarray(o.pos_jitter, float) * (1.0 + k / 15) + (0.0 if k < 15 else 0.01 * k)
                    xy = np.clip(nom[i, :2] + rng.uniform(-1.0, 1.0, 2) * jit, lo_w + m, hi_w - m)
                else:
                    xy = rng.uniform(lo_w + m, hi_w - m)
                if all(abs(xy[0] - px) >= hx + phx + sep or abs(xy[1] - py) >= hy + phy + sep
                       for px, py, phx, phy in placed):
                    break
        if present[i]:
            placed.append((float(xy[0]), float(xy[1]), hx, hy))
        pos[i, :2] = xy
        if not o.static or o.pos is None:
            pos[i, 2] = spec.table_z + 0.5 * o.size[2] + (0.0 if present[i] else spec.park_dz)
    quat = np.stack([quat_from_axis_angle((0, 0, 1), y) for y in yaw]) if M else np.zeros((0, 4))
    return Layout(pos, quat, present, cidx)


# --------------------------------------------------------------------------
# Isaac Lab scene config (lazy imports; call only after the app is launched)
# --------------------------------------------------------------------------
def shader_paths(spec: IsaacSceneSpec, env_idx: int) -> dict[str, list[str]]:
    """USD shader prims whose ``inputs:diffuseColor`` we randomize, per object + 'counter'."""
    base = f"/World/envs/env_{env_idx}"
    out: dict[str, list[str]] = {"counter": [f"{base}/Counter/geometry/material/Shader",
                                             f"{base}/Cabinet/geometry/material/Shader"]}
    if isinstance(spec, StyledIsaacSceneSpec) and spec.cabinet_color is not None:
        out["counter"] = out["counter"][:1]  # envs 2/3: the cabinet keeps its own colour
    if spec.backdrop:
        out["backdrop"] = [f"{base}/Backdrop_{k}/geometry/material/Shader" for k in range(3)]
    for o in spec.objects:
        if o.usd_path:
            out[o.name] = []  # colours of USD assets are left as authored
        elif o.resolved_shape() == "open_box":
            out[o.name] = [f"{base}/{_prim(o.name)}/part_{k}/geometry/material/Shader" for k in range(5)]
        else:
            out[o.name] = [f"{base}/{_prim(o.name)}/geometry/material/Shader"]
    return out


def _prim(name: str) -> str:
    """Object name -> valid USD prim name."""
    s = "".join(c if c.isalnum() else "_" for c in name)
    return s if s[:1].isalpha() else f"O_{s}"


def build_scene_cfg(spec: IsaacSceneSpec, num_envs: int, env_spacing: float = 3.0, replicate_physics: bool = True,
                    cameras: bool = True, solver_iters: int | None = None, solver_vel_iters: int | None = None,
                    finger_effort: float | None = None):
    """Return an ``InteractiveSceneCfg`` instance with robot, counter, objects, lights, cameras.

    ``cameras=False`` builds no camera sensors at all (RL training / branching: no render buffers).

    Floor: a ground plane at ``spec.ground_z`` (= table_z + park_dz when that is below 0), so
    absent objects rest on it at exactly MockSim's parking height. The counter is therefore a
    5 cm collider slab on a visual-only cabinet; nothing but the floor is under it.

    Entity names: ``robot``, ``counter`` (static collider slab), ``cabinet`` (visual), ``obj_<i>`` (RigidObject, one per
    spec object, same order; open boxes are compound floor+4-wall bodies),
    ``cam_left``/``cam_right`` (TiledCamera), ``cam_wrist`` (optional), ``light`` (per env),
    ``dome`` (global).
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import TiledCameraCfg
    from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

    tz = spec.table_z
    cfg = InteractiveSceneCfg(num_envs=num_envs, env_spacing=env_spacing, replicate_physics=replicate_physics)

    def add(name: str, value: Any) -> None:  # InteractiveScene iterates cfg.__dict__ in insertion order
        setattr(cfg, name, value)

    gz = spec.ground_z
    styled = isinstance(spec, StyledIsaacSceneSpec)  # envs 2/3; env 1 builds exactly as in round two
    floor = getattr(spec, "floor_color", None)
    add("ground", AssetBaseCfg(prim_path="/World/ground",
                               spawn=sim_utils.GroundPlaneCfg(color=floor) if floor is not None else sim_utils.GroundPlaneCfg(),
                               init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, gz))))
    add("dome", AssetBaseCfg(prim_path="/World/DomeLight",
                             spawn=sim_utils.DomeLightCfg(intensity=spec.dome_intensity if styled else 800.0,
                                                          color=spec.dome_color if styled else (0.9, 0.9, 0.95))))
    from cove.envs.robots import get_robot

    rspec = get_robot(getattr(spec, "robot", None)) if isinstance(spec, StyledIsaacSceneSpec) else None
    if rspec is not None:  # envs 2/3 with a non-Franka robot (cove/envs/robots.py)
        robot = _robot_cfg(rspec, tz)
    else:
        robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        robot.init_state.pos = (0.0, 0.0, tz)
    if finger_effort is not None and rspec is None:
        robot.actuators = dict(robot.actuators)
        robot.actuators["panda_hand"] = robot.actuators["panda_hand"].replace(effort_limit_sim=float(finger_effort))
    if solver_iters is not None or solver_vel_iters is not None:
        ap = robot.spawn.articulation_props
        robot.spawn.articulation_props = ap.replace(
            solver_position_iteration_count=solver_iters or ap.solver_position_iteration_count,
            solver_velocity_iteration_count=ap.solver_velocity_iteration_count if solver_vel_iters is None else solver_vel_iters)
    add("robot", robot)

    cx, cy = spec.counter_center_xy
    sx, sy = spec.counter_size_xy
    add("counter", AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Counter",
        spawn=sim_utils.CuboidCfg(
            size=(sx, sy, COUNTER_SLAB),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.7),
            visual_material=(_counter_material(sim_utils, spec) if styled else
                             sim_utils.PreviewSurfaceCfg(diffuse_color=spec.counter_color, roughness=0.7)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(cx, cy, tz - COUNTER_SLAB / 2.0)),
    ))
    cab_h = tz - COUNTER_SLAB - gz
    add("cabinet", AssetBaseCfg(  # visual only: absent objects are parked on the floor inside it
        prim_path="{ENV_REGEX_NS}/Cabinet",
        spawn=sim_utils.CuboidCfg(size=(sx - 0.02, sy - 0.02, cab_h), visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(spec.cabinet_color or spec.counter_color) if styled else spec.counter_color, roughness=0.8)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(cx, cy, gz + cab_h / 2.0)),
    ))

    ped_h = tz - 0.005 - gz
    add("pedestal", AssetBaseCfg(  # visual-only robot stand
        prim_path="{ENV_REGEX_NS}/Pedestal",
        spawn=sim_utils.CuboidCfg(size=(0.25, 0.25, ped_h),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.22))),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.02, 0.0, gz + ped_h / 2.0) if rspec is None else
                                                (rspec.base_pos[0] - 0.02, rspec.base_pos[1], gz + ped_h / 2.0)),
    ))
    if spec.backdrop:
        for k, (p, s) in enumerate(backdrop_parts(spec)):
            add(f"backdrop_{k}", AssetBaseCfg(  # no collision_props -> visual only
                prim_path="{ENV_REGEX_NS}/" + f"Backdrop_{k}",
                spawn=sim_utils.CuboidCfg(size=s, visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=spec.backdrop_color, roughness=0.9)),
                init_state=AssetBaseCfg.InitialStateCfg(pos=p),
            ))

    nom = nominal_positions(spec)
    for i, o in enumerate(spec.objects):
        prim = "{ENV_REGEX_NS}/" + _prim(o.name)
        spawn = _object_spawner(sim_utils, o, solver_iters, solver_vel_iters)
        add(f"obj_{i}", RigidObjectCfg(
            prim_path=prim, spawn=spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(nom[i]), rot=tuple(quat_from_axis_angle((0, 0, 1), o.yaw))),
        ))

    add("light", AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Light",
                              spawn=sim_utils.SphereLightCfg(intensity=LIGHT_BASE_INTENSITY, radius=0.1, color=(1.0, 0.97, 0.92)),
                              init_state=AssetBaseCfg.InitialStateCfg(
                                  pos=(spec.light_pos if styled and spec.light_pos else (cx - 0.2, 0.3, tz + 1.2)))))
    if styled:
        for d in spec.decor:  # visual-only geometry (static colliders only if d.collide)
            under = f"{_prim(d.parent)}/" if d.parent else ""  # child of a (kinematic) object: moves with it
            add(f"decor_{_prim(d.name)}", AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/" + f"{under}Decor_{_prim(d.name)}", spawn=_decor_spawner(sim_utils, d),
                init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(d.pos),
                                                        rot=tuple(quat_from_axis_angle((0, 0, 1), d.yaw)))))

    if not cameras:
        return cfg
    cam = spec.camera
    eye, tgt = spec.head_pose()
    (pl, ql), (pr, qr) = stereo_rig_poses(eye, tgt, cam.baseline)
    pin = sim_utils.PinholeCameraCfg(
        focal_length=focal_length_for_hfov(cam.hfov_deg), horizontal_aperture=CAM_HORIZONTAL_APERTURE,
        focus_distance=1.0, clipping_range=cam.clip,
    )
    for side, p, q in (("left", pl, ql), ("right", pr, qr)):
        add(f"cam_{side}", TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/" + f"HeadCam_{side}",
            offset=TiledCameraCfg.OffsetCfg(pos=tuple(p), rot=tuple(q), convention="world"),
            data_types=["rgb"], spawn=pin, width=cam.width, height=cam.height, update_period=0.0,
        ))
    if cam.wrist:
        # same mount as Isaac Lab's Franka stack visuomotor task (ros convention)
        add("cam_wrist", TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_hand/wrist_cam",
            offset=TiledCameraCfg.OffsetCfg(pos=(0.13, 0.0, -0.15), rot=(-0.70614, 0.03701, 0.03701, -0.70614),
                                            convention="ros"),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=focal_length_for_hfov(cam.hfov_deg), focus_distance=0.4,
                                             horizontal_aperture=CAM_HORIZONTAL_APERTURE, clipping_range=(0.01, 2.0)),
            width=cam.wrist_width, height=cam.wrist_height, update_period=0.0,
        ))
    return cfg


def _robot_cfg(rspec: Any, tz: float):
    """ArticulationCfg of a non-Franka robot (cove/envs/robots.RobotSpec) standing at the counter."""
    import importlib

    mod, attr = rspec.asset.split(":")
    robot = getattr(importlib.import_module(mod), attr).replace(prim_path="{ENV_REGEX_NS}/Robot")
    bx, by, bz = rspec.base_pos
    robot.init_state.pos = (bx, by, tz + bz)
    jp = dict(robot.init_state.joint_pos)
    if ".*" in jp and rspec.seed_joint_pos:  # a catch-all key would double-match the seeded joints (GR1T2)
        rest = jp.pop(".*")
        jp["(?!(" + "|".join(rspec.seed_joint_pos) + ")$).*"] = rest
    robot.init_state.joint_pos = {**jp, **rspec.seed_joint_pos}
    ap = robot.spawn.articulation_props
    if rspec.fix_root and ap is not None:
        robot.spawn.articulation_props = ap.replace(fix_root_link=True)
    if rspec.actuator_overrides:
        robot.actuators = dict(robot.actuators)
        for k, kw in rspec.actuator_overrides.items():
            robot.actuators[k] = robot.actuators[k].replace(**kw)
    if rspec.disable_gravity is not None and robot.spawn.rigid_props is not None:
        robot.spawn.rigid_props = robot.spawn.rigid_props.replace(disable_gravity=rspec.disable_gravity)
    return robot


def _counter_material(sim_utils: Any, spec: "StyledIsaacSceneSpec"):
    """Counter-top material of a styled scene: MDL (nucleus) if configured, else a preview surface."""
    if spec.counter_mdl:
        from isaaclab.utils.assets import NVIDIA_NUCLEUS_DIR

        return sim_utils.MdlFileCfg(mdl_path=spec.counter_mdl.replace("{NVIDIA_NUCLEUS_DIR}", NVIDIA_NUCLEUS_DIR),
                                    project_uvw=True)
    return sim_utils.PreviewSurfaceCfg(diffuse_color=spec.counter_color, roughness=spec.counter_roughness)


def _decor_spawner(sim_utils: Any, d: DecorSpec):
    vis = sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(d.color), roughness=d.roughness, metallic=d.metallic)
    kw: dict[str, Any] = {"visual_material": vis}
    if d.collide:
        kw["collision_props"] = sim_utils.CollisionPropertiesCfg()
    if d.shape == "cylinder":
        return sim_utils.CylinderCfg(radius=min(d.size[0], d.size[1]) / 2, height=d.size[2], axis="Z", **kw)
    if d.shape == "sphere":
        return sim_utils.SphereCfg(radius=min(d.size) / 2, **kw)
    return sim_utils.CuboidCfg(size=tuple(d.size), **kw)


def backdrop_parts(spec: IsaacSceneSpec, height: float = 2.6, t: float = 0.02):
    """(centre, size) of back wall + two side walls (env-local)."""
    cx, cy = spec.counter_center_xy
    sx, sy = spec.counter_size_xy
    x_back = cx + sx / 2 + 0.25
    x_front = -1.2
    half_w = sy / 2 + 0.6
    depth = x_back - x_front
    gz = spec.ground_z
    zc = gz + height / 2
    return [
        ((x_back, 0.0, zc), (t, 2 * half_w, height)),
        (((x_back + x_front) / 2, half_w, zc), (depth, t, height)),
        (((x_back + x_front) / 2, -half_w, zc), (depth, t, height)),
    ]


def _open_box_parts(size: Sequence[float], t: float = 0.01) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """(offset from centre, size) for floor + 4 walls of an open-top box of outer ``size``."""
    sx, sy, sz = size
    return [
        ((0.0, 0.0, -sz / 2 + t / 2), (sx, sy, t)),
        ((sx / 2 - t / 2, 0.0, 0.0), (t, sy, sz)),
        ((-sx / 2 + t / 2, 0.0, 0.0), (t, sy, sz)),
        ((0.0, sy / 2 - t / 2, 0.0), (sx - 2 * t, t, sz)),
        ((0.0, -sy / 2 + t / 2, 0.0), (sx - 2 * t, t, sz)),
    ]


def _object_spawner(sim_utils: Any, o: ObjectSpec, solver_iters: int | None = None, solver_vel_iters: int | None = None):
    """Spawner cfg for one object. Static objects are kinematic rigid bodies (teleportable,
    readable through the same RigidObject API); zones have collisions disabled."""
    kin = o.static
    rigid = sim_utils.RigidBodyPropertiesCfg(
        kinematic_enabled=kin, disable_gravity=kin, solver_position_iteration_count=solver_iters or 16,
        solver_velocity_iteration_count=1 if solver_vel_iters is None else solver_vel_iters, max_depenetration_velocity=1.0,
    )
    mass = sim_utils.MassPropertiesCfg(mass=o.resolved_mass())
    vis = sim_utils.PreviewSurfaceCfg(diffuse_color=o.resolved_color(), roughness=0.5)
    phys = sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.8)
    coll = sim_utils.CollisionPropertiesCfg(collision_enabled=o.resolved_shape() != "zone")
    shape = o.resolved_shape()
    if o.usd_path:
        return sim_utils.UsdFileCfg(usd_path=o.usd_path, rigid_props=rigid, mass_props=mass, collision_props=coll)
    common = dict(rigid_props=rigid, mass_props=mass, collision_props=coll, visual_material=vis, physics_material=phys)
    if shape == "cylinder":
        return sim_utils.CylinderCfg(radius=min(o.size[0], o.size[1]) / 2, height=o.size[2], axis="Z", **common)
    if shape == "sphere":
        return sim_utils.SphereCfg(radius=min(o.size) / 2, **common)
    if shape == "open_box":  # compound body (floor + 4 walls); kinematic if static, so it can still be teleported
        return _open_box_cfg_cls()(size=tuple(o.size), **common)
    return sim_utils.CuboidCfg(size=tuple(o.size), **common)


_OPEN_BOX_CLS = None


def _open_box_cfg_cls():
    """Compound rigid body (floor + 4 walls) spawner for open containers (bins, trays)."""
    global _OPEN_BOX_CLS
    if _OPEN_BOX_CLS is not None:
        return _OPEN_BOX_CLS
    from dataclasses import MISSING

    import isaaclab.sim as sim_utils
    from isaaclab.sim import schemas
    from isaaclab.sim.utils import clone, create_prim, get_current_stage
    from isaaclab.utils import configclass

    @clone
    def spawn_open_box(prim_path, cfg, translation=None, orientation=None, **kwargs):
        stage = get_current_stage()
        create_prim(prim_path, prim_type="Xform", translation=translation, orientation=orientation, stage=stage)
        for k, (p, s) in enumerate(_open_box_parts(cfg.size)):
            part = sim_utils.CuboidCfg(size=s, collision_props=cfg.collision_props, visual_material=cfg.visual_material,
                                       physics_material=cfg.physics_material)
            part.func(f"{prim_path}/part_{k}", part, translation=p)
        if cfg.rigid_props is not None:
            schemas.define_rigid_body_properties(prim_path, cfg.rigid_props, stage=stage)
        if cfg.mass_props is not None:
            schemas.define_mass_properties(prim_path, cfg.mass_props, stage=stage)
        return stage.GetPrimAtPath(prim_path)

    @configclass
    class OpenBoxCfg(sim_utils.CuboidCfg):
        func: Any = spawn_open_box
        size: tuple = MISSING

    _OPEN_BOX_CLS = OpenBoxCfg
    return OpenBoxCfg
