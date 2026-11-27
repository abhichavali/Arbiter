from __future__ import annotations

import numpy as np

from cove.core.io import (dumps, load_frames, load_json, load_snapshot, loads, save_frames, save_json,
                          save_snapshot)
from cove.core.types import BranchResult, Option, OptionSet, StateRecord
from cove.envs.mock import MockSim, RenderConfig


def test_snapshot_npz_roundtrip_restores_identically(tmp_path):
    sim = MockSim(2)
    for _ in range(5):
        sim.step(np.full((2, 7), 0.3))
    snap = sim.snapshot(0)
    save_snapshot(tmp_path / "s.npz", snap)
    back = load_snapshot(tmp_path / "s.npz")
    assert (back.backend, back.scene, back.step, back.meta) == (snap.backend, snap.scene, snap.step, snap.meta)
    for k, v in snap.payload.items():
        np.testing.assert_array_equal(back.payload[k], v)
        assert back.payload[k].dtype == v.dtype
    sim.restore(back, [1])
    a = np.random.default_rng(0).uniform(-1, 1, (20, 1, 7)).repeat(2, axis=1)
    for x in a:
        sim.step(x)
    st = sim.state()
    np.testing.assert_array_equal(st.obj_pos[0], st.obj_pos[1])


def test_frames_roundtrip(tmp_path):
    sim = MockSim(2, render_cfg=RenderConfig(48, 64))
    seq = [sim.render()]
    sim.step(np.zeros((2, 7)))
    seq.append(sim.render())
    save_frames(tmp_path / "f.npz", seq)
    back = load_frames(tmp_path / "f.npz")
    assert len(back) == 2 and back[1].step.tolist() == [1, 1] and back[0].wrist is None
    np.testing.assert_array_equal(back[1].head_right, seq[1].head_right)
    save_frames(tmp_path / "g.npz", seq[0])
    assert len(load_frames(tmp_path / "g.npz")) == 1


def test_json_roundtrip(tmp_path):
    o = Option("o01", "grasp", "progress", {"obj": "mug_0", "offset": [0, 0, 0.1], "w": np.float32(0.5)},
               "Grasp the red mug", "holding(mug_0)")
    os_ = OptionSet("goal", "sub", [o, Option("o02", "escalate_replan", "escalate", {}, "Ask", "true")],
                    ["holding(mug_0)"], 12, {"latency_ms": np.float64(800.0), "tokens": np.int64(1200)})
    back = loads(dumps(os_), OptionSet)
    assert isinstance(back.options[0], Option) and back.options[0].params["w"] == 0.5
    assert back.planner_meta["tokens"] == 1200 and back.checkpoints == ["holding(mug_0)"]
    sr = StateRecord("s1", "ep1", 30, "counter", "g", "sg", "a.npz", "b.npz", None, None, "disturbed", "slip")
    save_json(tmp_path / "sr.json", sr)
    assert load_json(tmp_path / "sr.json", StateRecord) == sr
    br = BranchResult("s1", "grasp", 2, {"obj": "mug_0"}, 3, np.array([True, False, True]),
                      np.array([True, False, False]), np.array([10, 40, 12]), np.array([0.5, -0.1, 0.2]),
                      ["", "slip", ""], {"disp": np.zeros((3, 2))})
    b2 = loads(dumps(br), BranchResult)
    for f in ("success", "subgoal_reached", "steps", "progress"):
        np.testing.assert_array_equal(getattr(b2, f), getattr(br, f))
        assert getattr(b2, f).dtype == getattr(br, f).dtype
    assert b2.effects["disp"].shape == (3, 2) and b2.failure == br.failure
