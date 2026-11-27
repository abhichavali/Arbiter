"""SkillSpec schema: seeds wrap every card exactly, legacy shaping == spec reward terms, validation catches
mistakes, provenance / independence, the RL env and training CLI consume a spec."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from cove.core.predicates import check_batch, format_template
from cove.core.types import ParamSpec
from cove.envs.mock import MockSim, RenderConfig
from cove.skills.defaults import default_library
from cove.skills.levels import LEVELS, library_for, specs_for
from cove.skills.rl.env import SkillRLEnv, slot_indices
from cove.skills.rl.rewards import TERMS, compile_reward, potential
from cove.skills.runner import run_skill
from cove.skills.spec import (FieldProvenance, InitCase, InitSampler, RewardTerm, SkillSpec, Terminate, errors,
                              states_from_cases, validate_spec, with_success)

OBJ = ParamSpec("obj", "object", "object to act on")


def _authored(**kw) -> SkillSpec:
    base = dict(name="raise_held", card="Raise the held object straight up off its support.",
                params=[OBJ, ParamSpec("height", "float", "bottom height", lo=0.1, hi=0.2)], kinds=["progress"],
                init_sampler=InitSampler("holding({obj})", [InitCase({"obj": "mug_0"}, [("grasp", {"obj": "mug_0"})])]),
                success="holding({obj}) & lifted({obj},0.08)",
                reward=[RewardTerm("obj_lift", 1.0, {"obj": "obj", "max": "height"}, "holding({obj})"),
                        RewardTerm("success_bonus", 5.0)],
                terminate=Terminate(["~present({obj})"], 100), duration_s=(0.2, 2.0), source="authored",
                controller="lift", param_defaults={"height": 0.15})
    base.update(kw)
    return SkillSpec(**base)


def codes(spec, **kw) -> set[str]:
    return {i.code for i in validate_spec(spec, **kw) if i.level == "error"}


@pytest.fixture(scope="module")
def sim():
    return MockSim(6, render_cfg=RenderConfig(32, 32, randomize=False), seeds=range(6))


def test_every_card_at_every_level_is_derived_from_its_spec(sim):
    scene = sim.scene_info()
    for lv in LEVELS:
        lib = library_for(lv, True)
        specs = lib.specs()
        assert set(specs) == {c.name for c in lib.cards()}
        for c in lib.cards():
            sp = specs[c.name]
            assert sp.to_card() == c and sp.level == lv
            assert SkillSpec.from_json(sp.to_json()).to_card() == c  # serializable, lossless
            assert sp.provenance["success"].role == "seed" and "same author" in sp.provenance["success"].note
            assert not sp.success_independent()  # honest: seed success is not independently verified
            assert not errors(validate_spec(sp, scene)), (lv, c.name, errors(validate_spec(sp, scene)))
    assert default_library(False).spec("grasp").to_card() == default_library(False).card("grasp")
    assert specs_for("mid")["grasp"].init_sampler.cases  # RL bank cases became the init sampler


def _mixed_states(sim):
    """States with and without an object in hand (mug grasped in half the envs)."""
    lib = default_library(True)
    sim.reset(list(range(500, 506)))
    run_skill(sim, lib.make("grasp"), [0, 1, 2], {"obj": "mug_0"})
    run_skill(sim, lib.make("lift"), [0, 1], {"obj": "mug_0", "height": 0.15})
    run_skill(sim, lib.make("reach_above"), [3, 4], {"obj": "block_1"}, max_steps=20)
    return sim.state()


def test_legacy_shaping_equals_spec_reward_terms(sim):
    st = _mixed_states(sim)
    scene = sim.scene_info()
    names = list(scene.names)
    grounding = {"obj": "mug_0", "dest": "bin_0", "base": "block_1", "height": 0.12}
    checked = 0
    for lv in LEVELS:
        lib = library_for(lv, True)
        for c in lib.cards():
            sp = lib.spec(c.name)
            if any(p.type == "object" and p.name not in grounding for p in c.params):
                continue
            params = {p.name: grounding[p.name] for p in c.params if p.name in grounding}
            o, d, f = slot_indices(c, params, names)
            B = len(st.ee_pos)
            if len([p for p in c.params if p.type == "object"]) < 2 and c.name in ("carry_above", "place_in"):
                continue
            legacy = potential(c.name, st, scene, np.full(B, o), np.full(B, d), np.full(B, f))
            cr = compile_reward(sp.reward, sp.object_params(), sp.float_params())
            oidx = np.array([[names.index(params[n]) for n in sp.object_params()] + [0] * 4] * B)
            fval = np.array([[float(params.get(n, 0.0)) for n in sp.float_params()] + [0.0] * 4] * B)
            gates = {t.gate: check_batch(format_template(t.gate, params), st, scene) for t in cr.potential if t.gate}
            new = cr.phi(st, scene, oidx, fval, gates)
            np.testing.assert_allclose(new, legacy, atol=1e-9, err_msg=f"{lv}:{c.name}")
            checked += bool(cr.potential)
    assert checked >= 15


def test_validation_catches_mistakes(sim):
    scene = sim.scene_info()
    teacher = {c.name for c in default_library(True).cards()}
    good = _authored()
    assert not errors(validate_spec(good, scene, teacher)), errors(validate_spec(good, scene, teacher))
    assert "unknown_predicate" in codes(replace(good, success="grabbed({obj})"), scene=scene)
    assert "unknown_param" in codes(replace(good, success="holding({thing})"), scene=scene)
    assert "unknown_object" in codes(replace(good, success="in({obj},sink_9)"), scene=scene)
    assert "unknown_term" in codes(replace(good, reward=[RewardTerm("make_it_work", 1.0)]), scene=scene)
    assert "reward_missing_param" in codes(replace(good, reward=[RewardTerm("obj_xy_to", 1.0, {"obj": "obj", "dest": "dest"})]))
    assert "reward_missing_param" in codes(replace(good, reward=[RewardTerm("obj_lift", 1.0, {"obj": "obj", "max": "hgt"})]))
    assert "reward_bad_arg" in codes(replace(good, reward=[RewardTerm("holding", 1.0, {"obj": "obj", "speed": 2})]))
    unused = replace(good, params=good.params + [ParamSpec("speed", "float", "unused", lo=0, hi=1)])
    assert "param_unused" in codes(unused)
    assert "duration_range" in codes(replace(good, duration_s=(0.5, 9.0)))  # > timeout (2 s)
    assert "duration_range" in codes(replace(good, duration_s=(2.0, 1.0)))
    assert "duration_range" in codes(replace(good, level="fine", terminate=Terminate([], 1000), duration_s=(1, 10)))
    assert "success_terminate_overlap" in codes(replace(good, terminate=Terminate([good.success], 100)))
    assert "init_unknown_skill" in codes(replace(good, init_sampler=InitSampler(
        "holding({obj})", [InitCase({"obj": "mug_0"}, [("teleport", {})])])), existing=teacher)
    assert "init_missing_param" in codes(replace(good, init_sampler=InitSampler("holding({obj})", [InitCase({})])))
    assert "success_missing" in codes(replace(good, success=""))
    assert "success_missing" not in {i.code for i in validate_spec(replace(good, success=""), require_success=False)}
    # state-based: vacuous at typical init states / unsatisfiable on reference end states / overlap on states
    lib = default_library(True)
    init, ref = states_from_cases(sim, lib, good, run_reference=True)
    assert init and ref
    assert not errors(validate_spec(good, scene, teacher, init, ref))
    assert "success_vacuous" in codes(replace(good, success="holding({obj})"), scene=scene, init_states=init)
    assert "success_unsatisfiable" in codes(replace(good, success="holding({obj}) & lifted({obj},0.5)"), scene=scene,
                                            init_states=init, reference_states=ref)
    assert "success_terminate_overlap" in codes(replace(good, terminate=Terminate(["lifted({obj},0.05)"], 100)),
                                                scene=scene, init_states=init, reference_states=ref)


def test_provenance_independence_and_admission_refusal(sim):
    from cove.skills.admit import AdmissionConfig, PredicateVerifier, admission_test, snapshot_starts
    from cove.skills.library import SkillLibrary
    from cove.skills.scripted import Lift

    a = FieldProvenance("author:meta/muse-ember#ctx-1", "author", "meta/muse-ember", "t", "", "ctx-1")
    prov = {f: a for f in ("card", "params", "reward", "init_sampler", "terminate", "duration_s")}
    own = _authored(provenance={**prov, "success": replace(a, role="author")})
    assert not own.success_independent() and own.provenance_issues()
    v = FieldProvenance("verifier:claude-sonnet-5-5#ctx-2", "verifier", "claude-sonnet-5-5", "t", "", "ctx-2")
    ok = _authored(provenance={**prov, "success": v})
    assert ok.success_independent() and not ok.provenance_issues() and not ok.same_model_verification()
    same_ctx = _authored(provenance={**prov, "success": replace(v, context="ctx-1")})
    assert same_ctx.provenance_issues()  # written inside the author's context
    s1 = FieldProvenance("author:claude-sonnet-5-5#ctx-7", "author", "claude-sonnet-5-5", "t", "", "ctx-7")
    sm = _authored(provenance={**{f: s1 for f in prov}, "success": replace(v, context="ctx-8")})
    assert sm.success_independent() and sm.same_model_verification()  # allowed, but flagged
    lib = SkillLibrary()
    starts = snapshot_starts(sim, range(900, 902))
    rep = admission_test(lib, own.to_card(), lambda: Lift(True, card=own.to_card()), sim, starts, {"obj": "mug_0"},
                         PredicateVerifier({own.name: own.success}, author="someone-else"),
                         author=a.writer, cfg=AdmissionConfig(), spec=own)
    assert not rep.admitted and any("provenance" in r for r in rep.reasons)
    assert "raise_held" not in lib


def test_env_consumes_spec_terminate_and_case_weights(sim):
    from cove.skills.rl.bank import bank_for_specs
    from cove.skills.rl.features import ObsSpec

    lib = default_library(True)
    sp = lib.spec("reach_above")
    sp = replace(sp, terminate=Terminate(["open_gripper()"], 50),  # fires at once from open-gripper starts
                 init_sampler=replace(sp.init_sampler, cases=[replace(c, weight=w) for c, w in
                                                              zip(sp.init_sampler.cases, [1, 0, 0, 0])]))
    bank = bank_for_specs(sim, lib, [sp], per_case=2, seed0=3)
    assert bank.weights == [1, 0, 0, 0]
    spec = ObsSpec.from_scene(sim.scene_info(), ("reach_above",))
    env = SkillRLEnv(sim, {c.name: c for c in lib.cards()}, bank, spec, history=2, seed=0,
                     specs={"reach_above": sp})
    assert set(env.case.tolist()) <= {0}  # weight-0 cases are never drawn
    obs, r, d, ex = env.step(torch.zeros(sim.num_envs, 7))
    f = ex["failed"].numpy()
    assert f.any() and d.numpy()[f].all() and not ex["time_outs"].numpy()[f].any()
    assert "failed/reach_above" in env.pop_stats()


def test_train_cli_consumes_a_spec_file_and_reports_eval(tmp_path):
    from cove.skills.rl.train import main

    sp = default_library(True).spec("reach_above")
    sp = replace(sp, reward=[replace(t, weight=t.weight * 2) for t in sp.reward])  # a reward variant
    p = sp.save(tmp_path / "spec.json")
    budget = tmp_path / "budget.yaml"
    budget.write_text(f"gpu:\n  max_hours_per_run: 12\n  ledger_path: {tmp_path}/ledger.jsonl\n  checkpoint_minutes: 30\n")
    s = main(["--spec", str(p), "--backend", "mock", "--smoke", "--device", "cpu", "--out", str(tmp_path / "run"),
              "--budget", str(budget), "--num_envs", "4", "--teacher_iters", "1", "--student_iters", "1",
              "--eval_episodes", "4"])
    assert s["status"] == "done" and "reach_above" in s["eval"]["success"]
    ck = torch.load(tmp_path / "run" / "policy.pt", weights_only=False)
    assert SkillSpec.from_dict(ck["skill_specs"]["reach_above"]).reward[0].weight == sp.reward[0].weight
    assert json.loads((tmp_path / "run" / "eval.json").read_text())["metric"].startswith("spec success")


def test_term_vocabulary_is_fixed_and_documented():
    assert {"ee_to_above", "ee_xy_to", "obj_lift", "gripper_open", "holding", "action_penalty", "success_bonus",
            "step_cost", "failure_penalty", "uprightness"} <= set(TERMS)
    assert all(t.doc and t.mode in ("potential", "step") for t in TERMS.values())
