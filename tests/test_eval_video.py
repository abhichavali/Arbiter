"""Demo video / trace viewer (cove.eval.video) on MockSim + TinyArbiter stand-ins (pipeline checks only).

Set COVE_VIDEO_TEST_OUT=<dir> to keep the rendered outputs."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cove.core.types import Disturbance
from cove.eval import video as V
from cove.eval.experiments import load_eval_config, make_env, write_result
from cove.eval.loop import DisturbanceEvent, EvalEpisode

from eval_fixtures import FAST

EXP = "disturbance_recovery"


def _o(eid, seed, success, ttc=None, lvl=0.0, dist=None):
    return {"episode_id": eid, "seed": seed, "success": success, "time_to_completion_s": ttc, "final_level": lvl,
            "disturbances": dist or []}


def _d(rec, ttr=None):
    return [{"kind": "slip", "step": 10, "recovered": rec, "time_to_recover_s": ttr}]


def test_pick_rules_are_fixed_and_stated():
    ref = [_o("a", 1, True, 5.0), _o("b", 2, True, 3.0), _o("c", 3, False, lvl=0.6), _o("d", 4, False, lvl=0.1),
           _o("e", 5, True, 4.0)]
    assert V.pick_episode(ref, "best")[0] == "b"
    assert V.pick_episode(ref, "worst")[0] == "d"
    eid, rule = V.pick_episode(ref, "median", ref_name="cove_arbiter")
    assert eid == "a" and "median cove_arbiter episode of 5" in rule  # order d < c < a(5s) < e(4s) < b(3s)
    assert V.pick_episode(ref, "random", seed=3) == V.pick_episode(ref, "random", seed=3)
    ref = [_o("x", 1, True, 5, dist=_d(True, 1.0)), _o("y", 2, True, 5, dist=_d(True, 0.5)),
           _o("z", 3, False, dist=_d(False))]
    cmp_ = [_o("x", 1, False, dist=_d(False)), _o("y", 2, True, 5, dist=_d(True, 0.4)), _o("z", 3, True, 6,
                                                                                         dist=_d(True, 2.0))]
    eid, rule = V.pick_episode(ref, "recovery", {"greedy_foresight": cmp_}, "cove_arbiter")
    assert eid == "x"
    assert "cove_arbiter recovered & greedy_foresight not: 1/3; reverse: 1/3; both: 1/3" in rule
    with pytest.raises(ValueError):
        V.pick_episode(ref, "cherry")


def test_watermark_rules():
    assert V.watermark_text("mock") == V.MOCK_WATERMARK == "MOCK — not a result"
    assert V.watermark_text("isaac") is None
    assert V.watermark_text(None) == V.UNKNOWN_WATERMARK
    img = V.apply_watermark(Image.new("RGB", (400, 300), (0, 0, 0)), V.MOCK_WATERMARK)
    a = np.asarray(img)
    assert a[-4, -4, 0] > 150 and a[-4, -4, 1] < 80  # solid red corner tag
    assert (a[..., 0] > 20).mean() > 0.05  # diagonal tiled text


@pytest.mark.parametrize("fmt", ["gif", "webp", "mp4"])
def test_writer_formats(tmp_path, fmt):
    if fmt == "mp4" and V.ffmpeg_exe() is None:
        pytest.skip("no ffmpeg binary (PATH or imageio_ffmpeg)")
    w = V.VideoWriter(tmp_path / "x.mp4", 8.0, fmt)
    for i in range(4):
        w.add(Image.new("RGB", (63, 41), (60 * i, 20, 20)), repeat=2)
    p = w.close()
    assert p.suffix == "." + fmt and p.stat().st_size > 0
    if fmt != "mp4":
        assert Image.open(p).n_frames >= 2


def test_mp4_falls_back_without_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "ffmpeg_exe", lambda: None)
    w = V.VideoWriter(tmp_path / "x.mp4", 8.0)
    w.add(Image.new("RGB", (32, 32)))
    w.add(Image.new("RGB", (32, 32), (255, 0, 0)))
    assert w.close() == tmp_path / "x.gif" and "no ffmpeg" in w.note


# ---------------------------------------------------------------- end to end on MockSim
@pytest.fixture(scope="module")
def results(tmp_path_factory):
    keep = os.environ.get("COVE_VIDEO_TEST_OUT")
    root = Path(keep) if keep else tmp_path_factory.mktemp("video")
    over = {**FAST, "render_hw": [48, 64], "loop": {**FAST["loop"], "max_steps": 150}}
    cfg = load_eval_config(None, True, over)
    env = make_env(cfg, "mock", root / "res", log=lambda s: None)
    push = DisturbanceEvent(Disturbance("push", "mug_0", 1.0), at_step=40)
    eps = [EvalEpisode("test-02000000-push", 2000000, "put_mug_in_bin", "test", (push,)),
           EvalEpisode("test-02000001-none", 2000001, "put_mug_in_bin", "test", ())]
    lc = env.loop_cfg()
    out = {}
    for name in ("cove_arbiter", "random"):
        out[name] = V.run_recorded(env, name, eps, lc, EXP)
    write_result(env, EXP, {"methods": {}}, [e.seed for e in eps], {"loop": __import__("dataclasses").asdict(lc)})
    return root, env, out


def test_recorder_frames_match_loop_ticks(results):
    root, env, out = results
    res, tp = out["cove_arbiter"]
    assert tp == root / "res" / "traces" / EXP / "cove_arbiter.jsonl"
    for r in res:
        fr = V.load_episode_frames(root / "res" / "frames" / EXP / "cove_arbiter" / f"{r.outcome['episode_id']}.npz")
        assert fr is not None and fr.meta["backend"] == "mock" and fr.meta["goal"]
        assert fr.meta["outcome"]["episode_id"] == r.outcome["episode_id"]
        assert np.all(fr.steps % fr.meta["frame_every"] == 0) and fr.left.shape[1:] == (48, 64, 3)
        assert {k["t"] for k in r.trace["ticks"]} <= set(fr.steps.tolist())  # every tick had its frame
        v = V.EpisodeView(r.outcome, r.trace, fr, "mock")
        assert v.segments[0][0] == 0 and v.segments[-1][1] == v.end
        if r.outcome["disturbances"]:
            assert any(e[1] == "disturbance" and e[0] == 40 for e in v.events())


def test_cli_episodes_from_side_by_side_and_static(results, tmp_path):
    root, _, _ = results
    od = root / "demo" if os.environ.get("COVE_VIDEO_TEST_OUT") else tmp_path
    rc = V.main(["--episodes-from", str(root / "res"), "--exp", EXP, "--methods", "cove_arbiter,random",
                 "--pick", "worst", "--static", "--out", str(od)])
    assert rc == 0
    sel = json.loads(next(od.glob("*.selection.json")).read_text())
    assert sel["rule"].startswith("worst cove_arbiter episode of 2") and sel["backends"] == ["mock", "mock"]
    outs = [Path(p) for p in sel["outputs"]]
    assert all(p.exists() and p.stat().st_size > 0 for p in outs)
    assert sum(p.suffix == ".png" for p in outs) == 2 and any(p.suffix in (".mp4", ".gif") for p in outs)
    png = Image.open(next(p for p in outs if p.suffix == ".png"))
    assert png.size[0] == 1280


def test_cli_trace_mode_gif_and_resim_is_faithful_on_mock(results, tmp_path):
    root, _, out = results
    tp = root / "res" / "traces" / EXP / "random.jsonl"
    eid = "test-02000000-push"
    rc = V.main(["--trace", str(tp), "--episode", eid, "--resim", "--format", "gif", "--max-steps", "36",
                 "--out", str(tmp_path / "one.gif")])
    assert rc == 0 and (tmp_path / "one.gif").exists()
    assert Image.open(tmp_path / "one.gif").n_frames > 5
    rs = V.load_trace_file(tmp_path / "one" / "resim" / eid / "traces" / EXP / "random.jsonl")
    logged = next(r for r in out["random"][0] if r.outcome["episode_id"] == eid).outcome
    assert [(k["t"], k["a"], k["o"]) for k in rs[0]["trace"]["ticks"]] == \
        [(k["t"], k["a"], k["o"]) for k in next(r for r in out["random"][0]
                                                 if r.outcome["episode_id"] == eid).trace["ticks"]]
    assert rs[0]["outcome"]["success"] == logged["success"] and rs[0]["outcome"]["steps"] == logged["steps"]


def test_panel_without_frames_and_compare_mismatch_warning(results):
    _, _, out = results
    a, b = out["cove_arbiter"][0]
    va = V.EpisodeView(a.outcome, a.trace, None, None)
    vb = V.EpisodeView(b.outcome, b.trace, None, "mock")
    ok, msg = V.same_episode([va, vb])
    assert not ok and "NOT the same" in msg
    img = V.compose([va, vb], 30, max(va.end, vb.end))
    assert img.size == (2 * V.PW + 6, V.PH)
    assert any(V.MOCK_WATERMARK in ln for ln in V.title_lines([va, vb], "test", EXP))
