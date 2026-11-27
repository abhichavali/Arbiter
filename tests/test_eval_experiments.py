"""Every experiment runs in smoke mode on MockSim and emits a valid, mock-stamped result JSON."""
from __future__ import annotations

import json

import pytest

from eval_fixtures import FAST, copy_dataset
from cove.eval.experiments import EXPERIMENTS, MOCK_STAMP, RUNNERS, SCHEMA, deep_merge, load_eval_config, make_env
from cove.eval.run import main as run_main


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("exp")
    root = copy_dataset(d / "ds")
    over = deep_merge(FAST, {"data_root": root, "experiments": {"abstraction": {
        "levels": ["mid"], "data_roots": {"mid": root}}}})
    return make_env(load_eval_config(smoke=True, overrides=over), "mock", d / "out", log=lambda s: None)


def _valid(path, exp):
    r = json.loads(path.read_text())
    assert r["schema"] == SCHEMA and r["experiment"] == exp and r["backend"] == "mock"
    assert r["finding"] is False and r["stamp"] == MOCK_STAMP and r["smoke"] is True
    assert "hash" in r["git"] and isinstance(r["seeds"], list) and r["config"]["eval"]
    assert r["level"] == "mid" and "skill_sources" in r
    return r


@pytest.mark.parametrize("exp", EXPERIMENTS)
def test_experiment_smoke_emits_valid_json(env, exp):
    r = _valid(RUNNERS[exp](env), exp)
    if exp == "fidelity":
        assert r["summary"]["max_divergence"] == 0.0 and r["summary"]["pass"]
    if exp == "disturbance_recovery":
        m = r["methods"]
        assert m["greedy_foresight"]["privileged"] and "greedy_foresight" in r["privileged_methods"]
        assert not m["cove_arbiter"]["privileged"] and m["cove_arbiter"]["labels"]["standin"] == "TinyArbiter"
        for k in ("success", "recovery", "time_to_completion_s", "time_to_recover_s"):
            assert {"mean", "ci95", "n"} <= set(m["cove_arbiter"]["metrics"][k])
        dec = m["cove_arbiter"]["decomposition"]
        assert sum(dec["counts"].values()) == dec["failures"]
        assert "cove_arbiter - greedy_foresight" in r["paired"]
        assert m["cove_arbiter"]["episodes"] == m["greedy_foresight"]["episodes"]  # identical episodes
    if exp in ("calibration", "generalization"):
        assert r.get("status") != "not_run"
    if exp == "calibration":
        q = r["methods"]["cove_arbiter"]
        assert {"choice", "on_track", "goal_reached", "no_option"} <= set(q)
        assert len(q["choice"]["reliability"]["count"]) == 10
    if exp == "latency":
        assert r["layers"]["8hz"]["arbiter_ms"]["n"] > 0
    if exp == "abstraction":
        lv = r["levels"]
        assert lv["mid"]["status"] == "run" and lv["mid"]["checkpoint"]
        mid = lv["mid"]["methods"]["cove_arbiter"]["metrics"]
        assert {"starts", "flapping_rate", "chunk_ticks", "option_set_size", "missing_option_rate"} <= set(mid)
        assert "env_steps_per_labeled_state" in lv["mid"]["cost"]


def test_cli_smoke(tmp_path):
    assert run_main(["--exp", "0", "--backend", "mock", "--smoke", "--out", str(tmp_path),
                     "--set", "render_hw=[32,40]", "--set", "experiments.fidelity.episodes=1",
                     "--set", "experiments.fidelity.horizon=5", "--set", "num_envs=1"]) == 0
    _valid(tmp_path / "fidelity.json", "fidelity")


@pytest.mark.parametrize("level", ["coarse", "fine"])
def test_level_is_first_class(tmp_path, level):
    pytest.importorskip("cove.skills.levels")
    over = deep_merge(FAST, {"level": level, "experiments": {"disturbance_recovery": {"methods": ["random"]}},
                             "loop": {"decompose": False}})
    e = make_env(load_eval_config(smoke=True, overrides=over), "mock", tmp_path, log=lambda s: None)
    r = json.loads(RUNNERS["disturbance_recovery"](e).read_text())
    assert r["level"] == level


def test_sweep_on_validation_then_one_test_run(env, tmp_path):
    import yaml

    from cove.eval.sweep import run_sweep

    sw = tmp_path / "sw.yaml"
    sw.write_text(yaml.safe_dump({
        "gate": "kill_test", "experiment": "disturbance_recovery",
        "metric": ["paired", "cove_arbiter - random", "success", "mean"], "maximize": True,
        "budget": {"max_gpu_hours": 1, "max_api_usd": 0.0},
        "variants": [{"name": "base", "set": {}}, {"name": "margin", "set": {"arbiter.switching.margin": 0.05}},
                     {"name": "lr", "set": {"arbiter.train.lr": 3e-4}}]}))
    cfg = deep_merge(env.cfg, {"experiments": {"disturbance_recovery": {"methods": ["cove_arbiter", "random"]}},
                               "loop": {"decompose": False}})
    p = run_sweep(sw, cfg, "mock", tmp_path / "out", make_env, RUNNERS, log=lambda s: None)
    s = json.loads(p.read_text())
    assert s["completed"] and s["split"] == "val" and len(s["ranked"]) == 3 and s["chosen"]
    assert {r["variant"] for r in s["ranked"] if r["retrained"]} == {"lr"}
    for r in s["ranked"]:
        v = json.loads((tmp_path / "out" / f"disturbance_recovery__{r['variant']}.json").read_text())
        assert v["split"] == "val" and all(x >= 1_000_000 for x in v["seeds"]) and all(x < 2_000_000 for x in v["seeds"])
    final = json.loads((tmp_path / "out" / "disturbance_recovery.json").read_text())
    assert final["split"] == "test" and final["chosen_variant"] == s["chosen"] and final["chosen_on"] == "val"
    assert all(x >= 2_000_000 for x in final["seeds"])
