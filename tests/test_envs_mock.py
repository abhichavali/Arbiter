"""MockSim tests: API conformance, scripted pick-and-place, physics, disturbances,
snapshot/restore determinism (the branching-fidelity gate in miniature), rendering."""
from __future__ import annotations

import time

import numpy as np
import pytest

from cove.core.geometry import up_alignment
from cove.core.predicates import check, check_batch
from cove.core.types import ACTION_DIM, Disturbance, Frames, SimBackend
from cove.envs.mock import MockSim, RenderConfig
from cove.envs.scenes import TABLE_Z as TZ

SMALL = RenderConfig(height=96, width=128)


# ------------------------------------------------- scripted raw-action helpers (privileged)
def move(sim, target, grip: float, steps: int = 120, tol: float = 0.004, gain: float = 12.0, env_ids=None):
    """Drive the TCP of the given envs (all others idle) towards ``target`` (B,3)."""
    B = sim.num_envs
    target = np.broadcast_to(np.asarray(target, dtype=float), (B, 3))
    for _ in range(steps):
        pos = sim.state().ee_pos
        a = np.zeros((B, 7))
        a[:, :3] = np.clip(gain * (target - pos), -1, 1)
        a[:, 6] = grip
        sim.step(a)
        if np.all(np.linalg.norm(target - sim.state().ee_pos, axis=1) < tol):
            break


def hold(sim, grip: float, steps: int):
    a = np.zeros((sim.num_envs, 7))
    a[:, 6] = grip
    for _ in range(steps):
        sim.step(a)


def pick(sim, obj: str):
    info = sim.scene_info()
    i = info.index(obj)
    p = sim.state().obj_pos[:, i]
    move(sim, p + [0, 0, 0.12], 1.0)
    p = sim.state().obj_pos[:, i]
    move(sim, p + [0, 0, 0.10], 1.0)
    move(sim, p, 1.0)
    hold(sim, -1.0, 20)
    move(sim, sim.state().ee_pos * [1, 1, 0] + [0, 0, TZ + 0.28], -1.0)


def place_over(sim, dest: str, drop_clearance: float = 0.05, obj: str | None = None):
    info = sim.scene_info()
    st = sim.state()
    d = st.obj_pos[:, info.index(dest)]
    top = d[:, 2] + 0.5 * info.objects[info.index(dest)].size[2]
    obj_h = 0.5 * info.objects[info.index(obj)].size[2] if obj else 0.05
    move(sim, np.c_[d[:, :2], np.full(len(d), TZ + 0.28)], -1.0)
    move(sim, np.c_[d[:, :2], top + obj_h + drop_clearance], -1.0)
    hold(sim, 1.0, 15)
    move(sim, sim.state().ee_pos * [1, 1, 0] + [0, 0, TZ + 0.3], 1.0)
    hold(sim, 1.0, 30)


def pick_and_place(sim, obj: str, dest: str, drop_clearance: float = 0.02):
    pick(sim, obj)
    place_over(sim, dest, drop_clearance, obj)
    return check_batch(f"in({obj},{dest}) & ~holding(any)", sim.state(), sim.scene_info())


def idx(sim, name):
    return sim.scene_info().index(name)


# ------------------------------------------------------------------ API
def test_protocol_and_shapes():
    sim = MockSim(3, render_cfg=SMALL)
    assert isinstance(sim, SimBackend)
    st = sim.state()
    M = len(sim.scene_info().objects)
    assert st.ee_pos.shape == (3, 3) and st.ee_quat.shape == (3, 4) and st.joint_pos.shape == (3, 9)
    assert st.obj_pos.shape == (3, M, 3) and st.obj_quat.shape == (3, M, 4) and st.step.tolist() == [0, 0, 0]
    sim.step(np.zeros((3, ACTION_DIM)))
    assert sim.state().step.tolist() == [1, 1, 1]


def test_reset_seeded():
    a, b = MockSim(2, seeds=[5, 6]), MockSim(2, seeds=[5, 7])
    assert np.array_equal(a.state().obj_pos[0], b.state().obj_pos[0])
    assert not np.array_equal(a.state().obj_pos[1], b.state().obj_pos[1])
    before = a.state().obj_pos[0].copy()
    a.reset([99], env_ids=[1])
    assert np.array_equal(a.state().obj_pos[0], before)
    st = a.state()
    assert check_batch("present(mug_0) & present(bin_0) & upright(mug_0) & open_gripper()", st, a.scene_info()).all()


def test_actions_move_ee_and_clamp():
    sim = MockSim(1)
    p0 = sim.state().ee_pos[0].copy()
    a = np.zeros((1, 7)); a[0, 0] = 1.0
    for _ in range(10):
        sim.step(a)
    assert sim.state().ee_pos[0, 0] > p0[0] + 0.03
    a[0, :3] = (0, 0, -1)
    for _ in range(200):
        sim.step(a)
    assert sim.state().ee_pos[0, 2] >= sim.cfg.workspace_lo[2] - 1e-12


# ------------------------------------------------------- pick and place
def test_scripted_pick_and_place_mug_into_bin():
    sim = MockSim(8, randomize_dynamics=False, render_cfg=SMALL)
    task = sim.cfg.task("put_mug_in_bin")
    info = sim.scene_info()
    pick(sim, "mug_0")
    assert (sim.held == idx(sim, "mug_0")).all()
    assert check_batch("holding(mug_0) & ~holding(block_0) & holding(any)", sim.state(), info).all()
    ok = check_batch(task.checkpoints[0], sim.state(), info)
    assert ok.all()
    ok = place_over(sim, "bin_0", 0.02, "mug_0")
    st = sim.state()
    assert check_batch(task.success, st, info).all()
    assert (st.obj_pos[:, idx(sim, "mug_0"), 2] < TZ + 0.1).all()  # resting on the bin floor


def test_pick_and_place_under_dynamics_randomization():
    sim = MockSim(16, render_cfg=SMALL)
    ok = pick_and_place(sim, "mug_0", "bin_0")
    assert ok.sum() >= 12, ok


def test_stacking_blocks():
    sim = MockSim(6, randomize_dynamics=False)
    pick(sim, "block_0")
    place_over(sim, "block_1", 0.005, "block_0")
    info = sim.scene_info()
    assert check_batch(sim.cfg.task("stack_blocks").success, sim.state(), info).all()
    z = sim.state().obj_pos[:, idx(sim, "block_0"), 2]
    np.testing.assert_allclose(z, TZ + 0.075, atol=1e-6)  # 5 cm block on a 5 cm block


def test_hard_drop_can_tip_tall_objects():
    sim = MockSim(12, randomize_dynamics=False)
    pick(sim, "mug_0")
    move(sim, sim.state().ee_pos * [1, 1, 0] + [0, 0, TZ + 0.5], -1.0)
    hold(sim, 1.0, 60)
    st, info = sim.state(), sim.scene_info()
    tipped = check_batch("tipped(mug_0)", st, info)
    assert 0 < tipped.sum() < 12
    assert (sim.held == -1).all()


# --------------------------------------------------------- contacts
def test_hand_cannot_pass_down_through_object():
    sim = MockSim(1, randomize_dynamics=False)
    p = sim.state().obj_pos[0, idx(sim, "block_1")]
    move(sim, p + [0, 0, 0.1], -1.0)  # closed gripper above the block
    move(sim, p, -1.0)
    assert sim.state().ee_pos[0, 2] >= p[2] + 0.025 - 1e-9
    np.testing.assert_allclose(sim.state().obj_pos[0, idx(sim, "block_1")], p)


def test_hand_pushes_objects_sideways():
    sim = MockSim(1, randomize_dynamics=False)
    j = idx(sim, "block_1")
    p = sim.state().obj_pos[0, j].copy()
    move(sim, p + [-0.12, 0, 0.1], -1.0)  # approach from the robot side, where nothing stands
    move(sim, p + [-0.12, 0, 0.0], -1.0)
    move(sim, p + [0.05, 0, 0.0], -1.0, steps=100)
    q = sim.state().obj_pos[0, j]
    assert q[0] > p[0] + 0.03 and abs(q[2] - p[2]) < 1e-9


# ----------------------------------------------------- disturbances
def test_disturbance_slip():
    sim = MockSim(4, randomize_dynamics=False)
    pick(sim, "mug_0")
    sim.disturb(Disturbance("slip", "mug_0"), [0, 2])
    hold(sim, -1.0, 40)
    st, info = sim.state(), sim.scene_info()
    assert check_batch("holding(mug_0)", st, info).tolist() == [False, True, False, True]
    assert sim.held.tolist() == [-1, 3, -1, 3]
    assert (st.obj_pos[[0, 2], idx(sim, "mug_0"), 2] < TZ + 0.06).all()  # fell back to the counter


def test_disturbance_push():
    sim = MockSim(2)
    j = idx(sim, "block_0")
    p = sim.state().obj_pos[:, j].copy()
    sim.disturb(Disturbance("push", "block_0", 1.0, (1.0, 0.0, 0.0)), [0])
    q = sim.state().obj_pos[:, j]
    np.testing.assert_allclose(q[0] - p[0], [0.06, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(q[1], p[1])


def test_disturbance_push_off_stack_falls():
    sim = MockSim(1, randomize_dynamics=False)
    pick(sim, "block_0")
    place_over(sim, "block_1", 0.005, "block_0")
    sim.disturb(Disturbance("push", "block_0", 2.0, (0.0, 1.0, 0.0)), [0])
    hold(sim, 1.0, 30)
    assert abs(sim.state().obj_pos[0, idx(sim, "block_0"), 2] - TZ - 0.025) < 1e-6


def test_disturbance_tip():
    sim = MockSim(2)
    info = sim.scene_info()
    assert check_batch("upright(mug_0)", sim.state(), info).all()
    sim.disturb(Disturbance("tip", "mug_0"), [1])
    hold(sim, 1.0, 5)
    st = sim.state()
    assert check_batch("tipped(mug_0)", st, info).tolist() == [False, True]
    np.testing.assert_allclose(st.obj_pos[1, idx(sim, "mug_0"), 2], TZ + 0.035, atol=1e-9)  # lying on its side


def test_disturbance_move_target_carries_contents():
    sim = MockSim(2, randomize_dynamics=False)
    pick_and_place(sim, "mug_0", "bin_0")
    st, info = sim.state(), sim.scene_info()
    b, m = idx(sim, "bin_0"), idx(sim, "mug_0")
    sim.disturb(Disturbance("move_target", "bin_0", 1.0, (0.0, -1.0, 0.0)), [0])
    st2 = sim.state()
    np.testing.assert_allclose(st2.obj_pos[0, [b, m], 1] - st.obj_pos[0, [b, m], 1], [-0.08, -0.08])
    np.testing.assert_allclose(st2.obj_pos[1], st.obj_pos[1])
    hold(sim, 1.0, 10)
    assert check_batch("in(mug_0,bin_0)", sim.state(), info).all()


def test_disturbance_ee_bump_and_none():
    sim = MockSim(2)
    p = sim.state().ee_pos.copy()
    sim.disturb(Disturbance("ee_bump", None, 1.0, (0.0, 0.0, 1.0)), [0])
    sim.disturb(Disturbance("none"), [1])
    np.testing.assert_allclose(sim.state().ee_pos - p, [[0, 0, 0.03], [0, 0, 0]], atol=1e-12)


def test_ee_bump_while_holding_moves_object_or_slips():
    sim = MockSim(8, randomize_dynamics=False)
    pick(sim, "mug_0")
    m = idx(sim, "mug_0")
    sim.disturb(Disturbance("ee_bump", magnitude=2.0), range(8))
    st = sim.state()
    held = sim.held == m
    assert 0 < held.sum() < 8  # p(slip) = 0.8 at magnitude 2, seeded
    np.testing.assert_allclose(st.obj_pos[held, m, :2], st.ee_pos[held, :2], atol=0.03)


# ----------------------------------------- snapshot / restore determinism
def _trace(sim, actions, disturb_at=(5, 15, 25)):
    out = []
    for t, a in enumerate(actions):
        if t == disturb_at[0]:
            sim.disturb(Disturbance("ee_bump", magnitude=1.0), range(sim.num_envs))  # random dir + slip draw
        if t == disturb_at[1]:
            sim.disturb(Disturbance("push", magnitude=0.5), range(sim.num_envs))  # random target + dir
        if t == disturb_at[2]:
            sim.disturb(Disturbance("tip"), range(sim.num_envs))
        sim.step(a)
        st = sim.state()
        out.append(np.concatenate([st.ee_pos.ravel(), st.ee_quat.ravel(), st.gripper_width, st.obj_pos.ravel(),
                                   st.obj_quat.ravel(), st.obj_lin_vel.ravel(), sim.held.astype(float)]))
    return np.array(out)


def _per_env(trace, sim, e):
    B, M = sim.num_envs, sim.M
    parts = [3 * B, 4 * B, B, 3 * B * M, 4 * B * M, 3 * B * M, B]
    chunks, i = [], 0
    for n in parts:
        chunks.append(trace[:, i:i + n].reshape(len(trace), B, -1)[:, e])
        i += n
    return np.concatenate(chunks, axis=1)


def test_snapshot_restore_bit_identical_branching():
    rng = np.random.default_rng(0)
    sim = MockSim(3)  # randomized dynamics: slip hazard draws exercise the per-env RNG
    pick(sim, "mug_0")
    for _ in range(5):
        sim.step(rng.uniform(-1, 1, (3, 7)) * [0.5, 0.5, 0.5, 0.2, 0.2, 0.2, 0] + [0, 0, 0, 0, 0, 0, -1])
    snap = sim.snapshot(1)
    T = 60
    acts = rng.uniform(-1, 1, (T, 3, 7)) * 0.6
    acts[:, :, 6] = np.where(np.arange(T) < 30, -1.0, 1.0)[:, None]
    ref = _per_env(_trace(sim, acts), sim, 1)
    # branch: one snapshot into several envs of a different-sized batch whose other envs do other things
    br = MockSim(5, seeds=[11, 12, 13, 14, 15])
    br.restore(snap, [0, 2, 4])
    bacts = rng.uniform(-1, 1, (T, 5, 7))
    bacts[:, [0, 2, 4]] = acts[:, [1]]
    tr = _trace(br, bacts)
    for e in (0, 2, 4):
        np.testing.assert_array_equal(_per_env(tr, br, e), ref)
    # restoring again into the original sim reproduces it too
    sim.restore(snap, [0])
    acts2 = acts.copy(); acts2[:, 0] = acts[:, 1]
    np.testing.assert_array_equal(_per_env(_trace(sim, acts2), sim, 0), ref)
    assert snap.step == int(snap.payload["step"]) and snap.meta["seed"] == 1


def test_snapshot_is_a_copy():
    sim = MockSim(1)
    snap = sim.snapshot(0)
    before = snap.payload["obj_pos"].copy()
    sim.disturb(Disturbance("push", "block_0", 1.0, (1, 0, 0)), [0])
    np.testing.assert_array_equal(snap.payload["obj_pos"], before)


def test_restore_rejects_other_scene():
    snap = MockSim(1).snapshot(0)
    other = MockSim(1, scene="kitchen_station")
    with pytest.raises(ValueError):
        other.restore(snap, [0])


# ------------------------------------------------------------- render
def test_render_stereo_shapes_and_content():
    sim = MockSim(2, render_cfg=SMALL)
    f = sim.render()
    assert isinstance(f, Frames) and f.wrist is None
    assert f.head_left.shape == (2, 96, 128, 3) and f.head_left.dtype == np.uint8
    assert not np.array_equal(f.head_left, f.head_right)  # baseline gives disparity
    assert f.step.tolist() == [0, 0]
    g = sim.render([1])
    np.testing.assert_array_equal(g.head_left[0], f.head_left[1])
    sim.disturb(Disturbance("push", "mug_0", 1.5, (0, 1, 0)), [0])
    h = sim.render()
    assert (h.head_left[0] != f.head_left[0]).any(axis=-1).sum() > 20  # the moved mug is visible
    np.testing.assert_array_equal(h.head_left[1], f.head_left[1])


def test_render_randomization_hooks():
    a = MockSim(1, seeds=[1], render_cfg=SMALL)
    b = MockSim(1, seeds=[1], render_cfg=RenderConfig(96, 128, randomize=False))
    np.testing.assert_array_equal(a.state().obj_pos, b.state().obj_pos)  # render rng never shifts dynamics
    assert not np.array_equal(a.render().head_left, b.render().head_left)
    c = MockSim(1, render_cfg=RenderConfig(48, 64))
    assert c.render().head_right.shape == (1, 48, 64, 3)


def test_render_speed_small():
    sim = MockSim(4, render_cfg=SMALL)
    sim.render()
    t = time.perf_counter()
    for _ in range(10):
        sim.render()
    ms = (time.perf_counter() - t) / 40 * 1e3
    print(f"render 96x128 stereo: {ms:.2f} ms/env")
    assert ms < 15  # target < 5 ms; loose bound for slow CI machines


def test_kitchen_station_stub_runs():
    sim = MockSim(2, scene="kitchen_station", render_cfg=SMALL)
    assert sim.cfg.stub and "sink_0" in sim.scene_info().names
    sim.step(np.zeros((2, 7)))
    sim.render()


def test_gripper_command_is_absolute_width_target():
    sim = MockSim(3)
    move(sim, sim.state().ee_pos + [0, 0, 0.05], 1.0, steps=5)  # away from objects
    a = np.zeros((3, 7))
    a[:, 6] = (-1.0, 0.0, 1.0)
    for _ in range(30):
        sim.step(a)
    np.testing.assert_allclose(sim.state().gripper_width, [0.0, 0.04, 0.08], atol=1e-9)
