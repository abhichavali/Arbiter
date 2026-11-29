"""Third-person overview camera for demos, added without editing ``cove/envs`` (pinned on round2).

``install()`` wraps ``cove.envs.isaac_scene.build_scene_cfg`` (imported lazily inside ``IsaacSim._build``) so
the scene cfg gets one extra ``TiledCamera`` ``cam_overview`` per env. The Arbiter / planner cameras
(``cam_left`` / ``cam_right``) are untouched and ``IsaacSim.render`` never returns the overview frames: they
only reach the demo UI / videos (``grab``). Call ``install()`` before the simulator is built.

The overview camera has no geometry and no physics, so the simulated episode is the same; the only side effect
is extra ``sim.render()`` passes between control steps (render-only, physics is not stepped), which can change
the temporal anti-aliasing state of the head-camera images slightly vs. an eval run.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

# env-local (robot base at (0, 0, table_z), x forward over the counter, y left). z is relative to table_z.
# Picked on the box from rendered candidates (scripts in cove.demo.clips --probe-overview).
PRESETS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], float]] = {
    # name: (eye, look_at, hfov_deg)
    "front_right": ((1.05, -0.80, 0.62), (0.45, 0.02, 0.02), 62.0),
    "front_left": ((1.05, 0.80, 0.62), (0.45, -0.02, 0.02), 62.0),
    "side_right": ((0.50, -1.05, 0.55), (0.48, 0.00, 0.02), 66.0),
    "behind_high": ((-0.45, 0.0, 0.95), (0.55, 0.0, 0.0), 60.0),
    "top": ((0.55, 0.0, 1.25), (0.55, 0.0, 0.0), 62.0),
}
DEFAULT_PRESET = "front_right"

_INSTALLED: dict[str, Any] = {}


def install(preset: str = DEFAULT_PRESET, width: int = 1280, height: int = 720,
            eye: Sequence[float] | None = None, look: Sequence[float] | None = None, hfov: float | None = None,
            extra: dict[str, tuple] | None = None) -> None:
    """Add ``cam_overview`` (and optional ``cam_ov_<name>`` extras for probing) to every Isaac scene built
    afterwards in this process."""
    import cove.envs.isaac_scene as isc

    if "orig" not in _INSTALLED:
        _INSTALLED["orig"] = isc.build_scene_cfg
    orig = _INSTALLED["orig"]
    pe, pl, ph = PRESETS[preset]
    cams = {"cam_overview": (tuple(eye or pe), tuple(look or pl), float(hfov or ph))}
    for k, v in (extra or {}).items():
        cams[f"cam_ov_{k}"] = v
    _INSTALLED.update(width=int(width), height=int(height), cams=cams)

    def build_scene_cfg(spec, num_envs, *a, cameras: bool = True, **kw):
        cfg = orig(spec, num_envs, *a, cameras=cameras, **kw)
        if not cameras:
            return cfg
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import TiledCameraCfg

        tz = spec.table_z
        for name, (e, l, fov) in cams.items():
            e3 = (e[0], e[1], tz + e[2])
            l3 = (l[0], l[1], tz + l[2])
            q = isc.look_at_quat_world(e3, l3)
            pin = sim_utils.PinholeCameraCfg(
                focal_length=isc.focal_length_for_hfov(fov), horizontal_aperture=isc.CAM_HORIZONTAL_APERTURE,
                focus_distance=1.2, clipping_range=(0.02, 8.0))
            setattr(cfg, name, TiledCameraCfg(
                prim_path="{ENV_REGEX_NS}/" + name.replace("cam_", "Demo_"),
                offset=TiledCameraCfg.OffsetCfg(pos=tuple(float(x) for x in e3), rot=tuple(float(x) for x in q),
                                                convention="world"),
                data_types=["rgb"], spawn=pin, width=_INSTALLED["width"], height=_INSTALLED["height"],
                update_period=0.0))
        return cfg

    isc.build_scene_cfg = build_scene_cfg


def installed() -> bool:
    return "cams" in _INSTALLED


def _base(sim: Any) -> Any:
    """Unwrap proxies (RecordingSim, LiveSim, _LazySim) down to the backend object."""
    seen = 0
    while seen < 8:
        seen += 1
        for k in ("_sim",):
            inner = sim.__dict__.get(k) if hasattr(sim, "__dict__") else None
            if inner is not None:
                sim = inner
                break
        else:
            return sim
    return sim


def grab(sim: Any, ids: Sequence[int], render: bool = True, name: str = "cam_overview") -> np.ndarray:
    """(len(ids), H, W, 3) uint8 overview frames. Isaac: renders (no physics step) and reads ``cam_overview``.
    Mock: the head-left frame upscaled (there is no third-person camera in MockSim)."""
    b = _base(sim)
    ids = [int(i) for i in ids]
    if getattr(b, "name", "") == "isaac" and installed():
        if render:
            b.sim.render()
        cam = b.scene[name]
        cam.update(0.0, force_recompute=True)
        rgb = cam.data.output["rgb"]
        return rgb[..., :3].detach().cpu().numpy().astype(np.uint8)[ids]
    f = b.render(ids)
    from PIL import Image

    w, h = (_INSTALLED.get("width", 960), _INSTALLED.get("height", 540))
    out = []
    for k in range(len(ids)):
        im = Image.fromarray(np.asarray(f.head_left[k])[..., :3].astype(np.uint8)).resize((w, h), Image.NEAREST)
        out.append(np.asarray(im))
    return np.stack(out)
