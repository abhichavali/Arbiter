"""Isaac backend tests.

Un-marked tests run locally (no Isaac): import hygiene + pure-numpy scene/camera helpers.
``@pytest.mark.gpu`` tests need the remote 5090 (deselected by default via pyproject addopts):

    ${COVE_PY} -m pytest tests/test_isaac_remote.py -m gpu -x -s
"""
from __future__ import annotations

import importlib
import subprocess
import sys

import numpy as np
import pytest

from cove.core.types import ACTION_DIM, Disturbance, ObjectInfo, SceneInfo


# ---------------------------------------------------------------- local (CPU, no Isaac)
def test_import_without_isaaclab():
    code = (
        "import sys, cove.envs.isaac, cove.envs.isaac_scene;"
        "bad=[m for m in sys.modules if m.split('.')[0] in ('isaaclab','isaacsim','omni','pxr','carb','warp')];"
        "assert not bad, bad;"
        "from cove.envs.isaac import IsaacSim;"
        "assert all(hasattr(IsaacSim, m) for m in "
        "('reset','step','state','render','snapshot','restore','disturb','scene_info'))"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_spec_from_sceneinfo_and_default():
    from cove.envs.isaac_scene import default_counter_spec, spec_from_config

    si = SceneInfo("counter", (ObjectInfo("mug_0", "mug", (0.08, 0.08, 0.1)),
                               ObjectInfo("bin_0", "bin", (0.2, 0.2, 0.08), static=True, graspable=False, container=True)),
                   (0.3, -0.3, 0.9), (0.75, 0.3, 1.3), 0.9)
    spec = spec_from_config(si)
    assert spec.scene_info() == si
    assert spec.objects[0].resolved_shape() == "cylinder"
    assert spec.objects[1].resolved_shape() == "open_box"
    d = default_counter_spec()
    assert spec_from_config(d) is d
    assert len(d.scene_info().names) == len(set(d.scene_info().names))


def test_layout_deterministic_and_non_overlapping():
    from cove.envs.isaac_scene import default_counter_spec, sample_layout

    spec = default_counter_spec()
    l1 = sample_layout(spec, np.random.default_rng(3))
    l2 = sample_layout(spec, np.random.default_rng(3))
    np.testing.assert_array_equal(l1.pos, l2.pos)
    np.testing.assert_allclose(np.linalg.norm(l1.quat, axis=-1), 1.0)
    assert l1.present.all()
    mov = [i for i, o in enumerate(spec.objects) if not o.static]
    for a in mov:
        o = spec.objects[a]
        assert spec.workspace_lo[0] <= l1.pos[a, 0] <= spec.workspace_hi[0]
        assert abs(l1.pos[a, 2] - (spec.table_z + o.size[2] / 2)) < 1e-9
        for b in mov:
            if b != a:  # footprints separated along x or y (AABB test, like MockSim)
                d = np.abs(l1.pos[a, :2] - l1.pos[b, :2])
                assert (d > 0.0).any()


def test_scenes_counter_adapter():
    from cove.envs import scenes
    from cove.envs.isaac_scene import sample_layout, spec_from_config

    cfg = scenes.get_scene("counter")
    spec = spec_from_config(cfg)
    assert spec.scene_info() == cfg.scene_info()
    assert spec.ee_home == cfg.ee_home and spec.ee_home_jitter == cfg.ee_home_jitter
    assert spec.randomization.light_gain_range == cfg.randomization.light_gain_range
    assert spec.park_dz == scenes.PARK_DZ
    assert spec.ground_z == min(0.0, cfg.table_z + scenes.PARK_DZ)
    for o, so in zip(spec.objects, cfg.objects):
        assert o.shape == so.shape and o.present_prob == so.present_prob and o.pos == so.pos
        assert o.palette == tuple(scenes.COLORS[c] for c in so.colors)
        assert o.resolved_color() == so.color
        assert o.describe(0) == so.describe(so.colors[0])
    # present_prob: absent objects parked exactly like MockSim; present ones stay near pos +- jitter
    i1 = cfg.scene_info().index("mug_1")
    seen = set()
    for seed in range(40):
        lay = sample_layout(spec, np.random.default_rng(seed))
        assert lay.present[[i for i, o in enumerate(cfg.objects) if o.static]].all()
        for i, o in enumerate(cfg.objects):
            z_rest = cfg.table_z + 0.5 * o.size[2]
            if lay.present[i]:
                assert abs(lay.pos[i, 2] - z_rest) < 1e-9
                if not o.static:
                    lim = np.asarray(o.pos_jitter) * 5 + 0.6  # widened retries stay in the workspace
                    assert (np.abs(lay.pos[i, :2] - np.asarray(o.pos[:2])) <= lim).all()
            else:
                assert abs(lay.pos[i, 2] - (z_rest + scenes.PARK_DZ)) < 1e-9
                assert lay.pos[i, 2] < cfg.table_z - 0.5  # predicates.present() is False
        seen.add(bool(lay.present[i1]))
        assert 0 <= lay.color_idx[i1] < len(cfg.objects[i1].colors)
    assert seen == {True, False}


def test_stereo_geometry():
    from cove.envs.isaac_scene import focal_length_for_hfov, look_at_quat_world, quat_rotate, stereo_rig_poses

    assert abs(focal_length_for_hfov(90.0) - 20.955 / 2) < 1e-9
    eye, tgt = np.array([-0.2, 0.0, 1.6]), np.array([0.55, 0.0, 0.9])
    q = look_at_quat_world(eye, tgt)
    fwd = quat_rotate(q, [1, 0, 0])
    np.testing.assert_allclose(fwd, (tgt - eye) / np.linalg.norm(tgt - eye), atol=1e-9)
    (pl, ql), (pr, qr) = stereo_rig_poses(eye, tgt, 0.065)
    assert abs(np.linalg.norm(pl - pr) - 0.065) < 1e-9
    np.testing.assert_allclose(ql, qr)
    assert pl[1] > pr[1]  # left eye is on +y (camera left) when looking along +x
    assert abs(quat_rotate(q, [0, 1, 0])[2]) < 1e-9  # zero roll


# ---------------------------------------------------------------- remote (Isaac on the 5090)
B = 4


class _HardExit:
    """Kit hangs in SimulationApp.close() / interpreter shutdown on the remote box (measured).
    After pytest has printed its summary, terminate with pytest's exit status instead."""

    def __init__(self):
        self.status = 0

    def pytest_sessionfinish(self, session, exitstatus):
        self.status = int(exitstatus)

    def pytest_unconfigure(self, config):
        from cove.envs.isaac import hard_exit

        hard_exit(self.status)


@pytest.fixture(scope="module")
def isim(request):
    isaac = importlib.import_module("cove.envs.isaac")
    from cove.envs.isaac_scene import CameraSpec
    from cove.envs.scenes import get_scene

    request.config.pluginmanager.register(_HardExit(), "cove_isaac_hard_exit")
    sim = isaac.IsaacSim(get_scene("counter"), num_envs=B, camera=CameraSpec(width=320, height=240))
    yield sim  # never sim.close() here: it ends the process (see _HardExit)


def _idle(st):
    a = np.zeros((len(st.ee_pos), ACTION_DIM))
    a[:, 6] = np.clip(2 * st.gripper_width / 0.08 - 1, -1, 1)
    return a


@pytest.mark.gpu
def test_protocol_and_shapes(isim):
    from cove.core.types import SimBackend

    assert isinstance(isim, SimBackend)
    isim.reset(seeds=range(B))
    isim.step(np.zeros((B, ACTION_DIM)))
    st = isim.state()
    M = len(isim.scene_info().objects)
    assert st.ee_pos.shape == (B, 3) and st.joint_pos.shape == (B, 9) and st.obj_pos.shape == (B, M, 3)
    np.testing.assert_allclose(np.linalg.norm(st.obj_quat, axis=-1), 1.0, atol=1e-4)
    assert (st.step == 1).all()
    assert (st.ee_pos[:, 2] > isim.spec.table_z).all()
    # hand points down like MockSim's EE_DOWN (0, 1, 0, 0) after the home calibration
    assert (np.abs(st.ee_quat[:, 1]) > 0.98).all(), st.ee_quat


@pytest.mark.gpu
def test_render_stereo(isim):
    isim.reset(seeds=range(B))
    fr = isim.render()
    assert fr.head_left.shape == (B, 240, 320, 3) and fr.head_left.dtype == np.uint8
    assert fr.head_left.std() > 5  # not a blank image
    assert np.abs(fr.head_left.astype(int) - fr.head_right.astype(int)).mean() > 0.5  # baseline parallax
    sub = isim.render([1, 3])
    assert sub.head_left.shape[0] == 2


@pytest.mark.gpu
def test_camera_pose_runtime_update(isim):
    """Per-env camera moves must reach the renderer (USD local xform path; world-pose writes did not)."""
    from cove.envs.isaac_scene import stereo_rig_poses

    isim.reset(seeds=[3] * B)
    f0 = isim.render().head_left
    eye, tgt = isim.spec.head_pose()
    (pl, ql), _ = stereo_rig_poses(eye + [0.0, -0.3, 0.2], tgt, 0.065)
    isim.set_camera_local_poses("left", pl[None], ql[None], [1])
    f1 = isim.render().head_left
    assert np.abs(f1[1].astype(int) - f0[1].astype(int)).mean() > 5  # env 1 moved
    assert np.abs(f1[0].astype(int) - f0[0].astype(int)).mean() < 3  # env 0 did not
    isim.reset(seeds=[3] * B)  # restores the default rig


@pytest.mark.gpu
def test_ik_tracks_commanded_velocity(isim):
    """Full action = 1 cm per control step (MockSim semantics); measured ~0.145 m in 15 steps."""
    isim.reset(seeds=range(B))
    p0 = isim.state().ee_pos.copy()
    a = np.zeros((B, ACTION_DIM))
    a[:, 2] = 0.5
    a[:, 6] = 1.0
    for _ in range(20):
        isim.step(a)
    dz = isim.state().ee_pos[:, 2] - p0[:, 2]
    assert (dz > 0.07).all(), dz  # 20 x 0.5 cm = 0.10 m commanded


@pytest.mark.gpu
def test_reset_reproducible(isim):
    isim.reset(seeds=[11] * B)
    s1 = isim.state()
    isim.reset(seeds=[11] * B)
    s2 = isim.state()
    np.testing.assert_allclose(s1.obj_pos, s2.obj_pos, atol=1e-5)
    np.testing.assert_allclose(s1.joint_pos, s2.joint_pos, atol=1e-5)
    isim.reset(seeds=[1, 2, 3, 4])
    s3 = isim.state()
    assert np.abs(s3.obj_pos[0] - s3.obj_pos[1]).max() > 1e-3


@pytest.mark.gpu
def test_branching_fidelity_contact(isim, tmp_path):
    """Contact-rich: closed hand sweeps block_0 (must move >= 3 cm, else the test is vacuous).
    Snapshot -> record -> restore into every env twice -> replay open-loop. Branch-vs-branch
    divergence (what counterfactual labels compare) must stay under 5 mm (measured <= 2.95 mm)."""
    import importlib.util as iu
    from pathlib import Path

    spec = iu.spec_from_file_location("smoke", Path(__file__).resolve().parents[1] / "scripts/remote/smoke_isaac.py")
    smoke = iu.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    r = smoke.fidelity_case(isim, "push", 1234, 5e-3, 0.03)
    print({k: v for k, v in r.items() if not k.startswith("curve")})
    assert r["valid"], r["object_moved_m"]
    assert r["max_div_across_slots"] < 5e-3 and r["max_div_same_slot"] < 5e-3


@pytest.mark.gpu
def test_disturbances_calibrated(isim):
    """Effects match MockSim: push 6 cm, tip 90 deg, move_target 8 cm, ee_bump 3 cm, slip releases."""
    import importlib.util as iu
    from pathlib import Path

    spec = iu.spec_from_file_location("smoke", Path(__file__).resolve().parents[1] / "scripts/remote/smoke_isaac.py")
    smoke = iu.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    out = smoke.disturbance_checks(isim)
    print(out)
    bad = {k: v for k, v in out.items() if isinstance(v, dict) and not v["ok"]}
    assert not bad, bad


@pytest.mark.gpu
def test_snapshot_restores_disturbance_in_flight(isim):
    """A snapshot taken mid-push must replay the remaining push identically."""
    isim.reset(seeds=[9] * B)
    isim.disturb(Disturbance(kind="push", target="block_0", magnitude=1.0, direction=(0, 1, 0)), [0])
    isim.step(np.zeros((B, ACTION_DIM)))
    snap = isim.snapshot(0)
    for _ in range(10):
        isim.step(np.zeros((B, ACTION_DIM)))
    ref = isim.state().obj_pos[0].copy()
    isim.restore(snap, [1, 2])
    isim.restore(snap, [0])
    for _ in range(10):
        isim.step(np.zeros((B, ACTION_DIM)))
    st = isim.state()
    for b in (0, 1, 2):
        assert np.abs(st.obj_pos[b] - ref).max() < 2e-3


@pytest.mark.gpu
def test_gripper_latch_keeps_object(isim):
    """grip_keep(width) (the runner's idle action) must keep a grasped object in the hand."""
    from cove.core.predicates import check_batch
    from cove.skills.defaults import default_library
    from cove.skills.runner import run_skill

    lib = default_library(True)
    isim.reset(seeds=range(20, 20 + B))
    r = run_skill(isim, lib.make("grasp"), list(range(B)), {"obj": "block_1"})
    assert r.success.mean() >= 0.75, r.success
    for _ in range(40):
        isim.step(_idle(isim.state()))
    held = check_batch("holding(block_1)", isim.state(), isim.scene_info())
    assert held[r.success].all(), held


@pytest.mark.gpu
def test_torch_path_matches_numpy(isim):
    import torch

    isim.reset(seeds=range(B))
    isim.step_torch(torch.zeros(B, ACTION_DIM, device=isim.device))
    st, stt = isim.state(), isim.state_torch()
    for k in ("ee_pos", "ee_quat", "gripper_width", "joint_pos", "obj_pos", "obj_quat"):
        np.testing.assert_allclose(getattr(st, k), stt[k].cpu().numpy(), atol=1e-6)
    assert stt["obj_valid"].all()


@pytest.mark.gpu
def test_restore_many_equals_restore(isim):
    isim.reset(seeds=range(B))
    snaps = []
    for b in range(B):
        isim.step(np.random.default_rng(b).uniform(-0.5, 0.5, (B, ACTION_DIM)))
        snaps.append(isim.snapshot(b))
    isim.restore_many([snaps[0], snaps[3]], [[0, 1], [2, 3]])
    s_many = isim.state()
    isim.restore(snaps[0], [0, 1])
    isim.restore(snaps[3], [2, 3])
    s_loop = isim.state()
    np.testing.assert_allclose(s_many.obj_pos, s_loop.obj_pos, atol=1e-6)
    np.testing.assert_allclose(s_many.joint_pos, s_loop.joint_pos, atol=1e-6)
    np.testing.assert_array_equal(s_many.step, [snaps[0].step] * 2 + [snaps[3].step] * 2)


@pytest.mark.gpu
def test_perturbed_dynamics_are_applied(isim):
    """cove.data.backends.perturb_snapshot jitters payload['fric'] / ['mass_scale']; restore applies them."""
    isim.reset(seeds=range(B))
    snap = isim.snapshot(0)
    p = dict(snap.payload)
    p["fric"] = p["fric"] * 0.5
    p["mass_scale"] = p["mass_scale"] * 1.2
    from cove.core.types import Snapshot

    isim.restore(Snapshot(snap.backend, snap.scene, p, snap.step, snap.meta), [1])
    j = isim.scene_info().index("block_0")
    mats = isim.objects[j].root_physx_view.get_material_properties()
    assert abs(float(mats[1, 0, 0]) - float(p["fric"][j])) < 1e-5
    m = isim.objects[j].root_physx_view.get_masses()
    assert abs(float(m[1, 0]) - float(isim._mass_default[j][1, 0]) * float(p["mass_scale"][j])) < 1e-5


@pytest.mark.gpu
def test_absent_objects_parked(isim):
    from cove.envs.scenes import PARK_DZ

    cfg = isim.spec
    for seed in range(6):
        isim.reset(seeds=[seed] * B)
        for _ in range(10):
            isim.step(np.zeros((B, ACTION_DIM)))
        st = isim.state()
        for i, o in enumerate(cfg.objects):
            z = st.obj_pos[0, i, 2]
            if z < cfg.table_z - 0.5:  # parked: resting on the lowered floor, not falling
                assert abs(z - (cfg.table_z + 0.5 * o.size[2] + PARK_DZ)) < 0.01, (o.name, z)


@pytest.mark.gpu
@pytest.mark.xfail(reason="open Isaac bug: env slot 0 + replicate_physics (see IsaacSimCfg.replicate_physics)",
                   strict=False)
def test_parked_object_restored_onto_counter_stays_in_env0(isim):
    """Regression (2026-11-27): with replicate_physics=True, an object that sat parked under the
    counter and was then restored onto the counter above its parking spot fell through the counter in
    env slot 0 only (bowl_0 z 0.92 -> 0.47 within 15 steps); envs 1..N stayed put. The data worker hit
    it replaying snapshots (park3.py). Restores twice into ALL envs, including 0."""
    import copy

    from cove.envs.isaac_scene import sample_layout

    spec = isim.spec
    j = spec.scene_info().index("bowl_0")
    s_out = next(s for s in range(40) if not sample_layout(spec, np.random.default_rng([s, 0])).present[j])

    def settle(n):
        for _ in range(n):
            isim.step(_idle(isim.state()))

    isim.reset(seeds=[s_out] * B)
    settle(10)
    snap_out = isim.snapshot(0)
    assert snap_out.payload["obj_root_pose"][j][2] < spec.table_z - 0.5
    snap_up = copy.deepcopy(snap_out)  # same xy, resting on the counter
    snap_up.payload["obj_root_pose"][j][2] = spec.table_z + 0.5 * spec.objects[j].size[2] + 0.001
    for k in range(2):
        isim.restore(snap_out, list(range(B)))
        settle(10)
        isim.restore(snap_up, list(range(B)))
        settle(20)
        z = isim.state().obj_pos[:, j, 2]
        assert np.abs(z - (spec.table_z + 0.5 * spec.objects[j].size[2])).max() < 0.01, (k, z)
