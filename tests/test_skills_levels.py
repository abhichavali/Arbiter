"""Skill abstraction levels (coarse / mid / fine): libraries, task plans by chaining (privileged and
noisy), slip recovery with each level's own mapping, data-engine smoke with the level switch,
level_stats."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from cove.core.predicates import check_batch, format_template, validate
from cove.core.types import ESCALATE_SKILL, SAFE_SKILL, Disturbance
from cove.envs.mock import MockSim
from cove.envs.perception import PerceptionModel
from cove.skills.defaults import default_library
from cove.skills.levels import (LEVELS, MAX_CHUNKS, execute_plan, level_stats, library_for, plan_for, plan_spec,
                                recovery_for, run_task)
from cove.skills.runner import run_chain, run_skill

B = 6
TASKS = ("put_mug_in_bin", "stack_blocks")


@pytest.mark.parametrize("level", LEVELS)
def test_library_cards(level):
    sim = MockSim(1)
    info = sim.scene_info()
    lib = library_for(level, True)
    assert SAFE_SKILL in lib and ESCALATE_SKILL in lib
    assert 1 <= sum(c.held_out for c in lib.cards()) <= 2
    for c in lib.cards():
        p = {s.name: {"obj": "mug_0", "dest": "bin_0", "base": "block_1"}.get(s.name, s.choices[0] if s.choices else 0.1)
             for s in c.params}
        for t in (c.precondition, c.done_when):
            e = format_template(t, p)
            validate(e, info)
            check_batch(e, sim.state(), info)
        assert not library_for(level, False).make(c.name).privileged
    for t in TASKS + ("mug_on_plate", "block_to_shelf"):
        assert all(s in lib for s, _ in plan_for(level, t))


def test_level_ordering_and_default_unchanged():
    libs = {lv: library_for(lv, True) for lv in LEVELS}
    assert len(libs["coarse"]) < len(libs["mid"]) < len(libs["fine"])
    mean_T = {lv: np.median([c.max_steps for c in l.cards() if c.name not in (SAFE_SKILL, ESCALATE_SKILL)])
              for lv, l in libs.items()}
    assert mean_T["coarse"] > mean_T["mid"] > mean_T["fine"]
    assert [c.name for c in libs["mid"].cards()] == [c.name for c in default_library(True).cards()]
    from cove.data.config import load_config
    cfg = load_config()
    assert cfg.level == "mid" and cfg.library == "cove.skills.defaults:default_library"
    assert cfg.plans["put_mug_in_bin"].steps[0][0] == "reach_above"


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("privileged", [True, False])
def test_level_solves_task_by_chaining(level, task, privileged):
    sim = MockSim(B, seeds=range(70, 70 + B))
    per = PerceptionModel(B, sim.M, seeds=range(70, 70 + B))
    r = run_task(sim, level, task, range(B), privileged=privileged, perception=per)
    assert r["success"].mean() >= (0.9 if privileged else 0.7), (level, task, r["success"], r["n_chunks"])
    assert (r["n_chunks"] <= MAX_CHUNKS[level]).all()


@pytest.mark.parametrize("level", LEVELS)
def test_level_recovers_from_slip(level):
    sim = MockSim(B, seeds=range(90, 90 + B))
    teacher = default_library(True)
    run_chain(sim, teacher, [("grasp", {"obj": "mug_0"}), ("lift", {"obj": "mug_0"})], range(B))
    run_skill(sim, teacher.make("carry_above"), range(B), {"obj": "mug_0", "dest": "bin_0"}, max_steps=15)
    sim.disturb(Disturbance("slip", "mug_0"), range(B))
    run_skill(sim, teacher.make(ESCALATE_SKILL), range(B), {}, max_steps=10, stop_on_done=False)  # mug falls
    info = sim.scene_info()
    assert not check_batch("holding(mug_0)", sim.state(), info).any()
    lib = library_for(level, True)
    rec = recovery_for(level, "put_mug_in_bin", "slip")
    assert rec and all(s in lib for s, _ in rec)
    r = execute_plan(sim, lib, plan_for(level, "put_mug_in_bin"), range(B), sim.cfg.task("put_mug_in_bin").success,
                     max_chunks=MAX_CHUNKS[level], first=rec)
    assert r["success"].mean() >= 0.8, r["success"]


def test_coarse_composite_is_all_or_nothing():
    """A slip during the carry fails the whole pick_and_place chunk (competence 0); re_pick recovers."""
    lib = library_for("coarse", True)
    params = {"obj": "mug_0", "dest": "bin_0"}
    for seed in range(3):
        sim = MockSim(1, seeds=[seed])
        sk = lib.make("pick_and_place")
        carry = [n for n, (s, _, _) in enumerate(sk.STAGES) if s == "carry_above"][0]
        # interrupt a few steps into the carry stage
        run_skill(sim, sk, [0], params, on_step=lambda t, s, ids, a: not (sk.S["aux"][0] == carry and sk.S["tp"][0] > 5))
        assert sk.S["aux"][0] == carry and check_batch("holding(mug_0)", sim.state(), sim.scene_info()).all()
        sim.disturb(Disturbance("slip", "mug_0"), [0])
        r = run_skill(sim, sk, [0], params, begin=False, max_steps=200, stop_on_skill_end=True)
        assert r.terminated_reason == ["skill_failed"] and r.competence_last[0] == 0
        r2 = run_skill(sim, lib.make("re_pick"), [0], {"obj": "mug_0"})
        r3 = run_skill(sim, lib.make("pick_and_place"), [0], params)  # resumes from the held mug
        assert r2.success[0] and r3.success[0] and r3.steps[0] < 400


def test_plan_spec_matches_data_config_format():
    from cove.data.config import apply_level, load_config, plans_from_dict
    for lv in ("coarse", "fine"):
        cfg = apply_level(load_config(), lv)
        assert cfg.level == lv and cfg.library == f"cove.skills.levels:{lv}_library"
        assert set(cfg.plans) == set(load_config().plans)
        assert plans_from_dict(plan_spec(lv))["stack_blocks"].steps == plan_for(lv, "stack_blocks")
    import argparse
    from cove.data.cli import base_parser, load_cfg
    args = base_parser("x").parse_args(["--root", "/tmp/x", "--level", "fine"])
    assert load_cfg(args).level == "fine"


@pytest.mark.parametrize("level", ["coarse", "fine"])
def test_data_collect_branch_label_smoke(level, tmp_path):
    from cove.data.backends import make_sim
    from cove.data.branch import Brancher
    from cove.data.cli import load_library
    from cove.data.collect import Collector
    from cove.data.config import apply_level, load_config, smoke
    from cove.data.label import Labeler
    from cove.data.storage import iter_states
    cfg = smoke(apply_level(load_config(), level))
    cfg = dataclasses.replace(cfg, collect=dataclasses.replace(cfg.collect, tasks=["put_mug_in_bin"], num_envs=2,
                                                               episodes={"train": 1, "val": 0, "test": 0}),
                              branch=dataclasses.replace(cfg.branch, max_pool=6, follow_up_horizon=30))
    lib = load_library(cfg.library, cfg.privileged_skills)
    root = str(tmp_path)
    out = Collector(make_sim("mock", 2, render_hw=cfg.collect.render_hw), lib, cfg, root, log=lambda s: None).run()
    assert out["states"] > 0
    items = sorted(iter_states(root), key=lambda x: x[0].state_id)[:1]
    assert any(r.current_skill in lib for r, _ in sorted(iter_states(root), key=lambda x: x[0].state_id))
    b = Brancher(make_sim("mock", 8, render_hw=cfg.collect.render_hw), lib, cfg, root, log=lambda s: None).branch(items)
    assert b["branched"] > 0
    lab = Labeler(lib, cfg, root).run(items)
    assert sum(lab["counts"].values()) > 0 and lab["missing_branches"] == 0


def test_level_stats_runs():
    s = level_stats("fine", num_envs=4, noisy=False, delta=True, delta_cases=2, tasks=("put_mug_in_bin",))
    assert s["n_skills"] == len(library_for("fine", True))
    assert s["n_candidates"] > s["n_skills"]
    assert s["dur_steps"]["p10"] <= s["dur_steps"]["mean"] <= s["dur_steps"]["p90"] + 1e-9
    assert 0.0 <= s["distinguishability"]["frac_below"] <= 1.0
    assert s["plans"]["put_mug_in_bin"]["success"] >= 0.75
