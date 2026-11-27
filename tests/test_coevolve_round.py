"""One COVE round end-to-end on MockSim with MockAuthor (pipeline check only)."""
from __future__ import annotations

import json

import pytest

from eval_fixtures import FAST, copy_dataset
from cove.coevolve import (STEPS, CoevolveConfig, CoevolveRun, InitCase, InitSampler, LoraArbiterTrainer, MockAuthor,
                           MockVerifierAuthor, RewardTerm, ScriptedSynthesisTrainer, SkillSpec, Terminate,
                           default_evaluate_fn, verifier_view)
from cove.core.types import ParamSpec
from cove.coevolve.loop import dataset_config
from cove.data.backends import make_sim
from cove.data.config import load_config
from cove.eval.experiments import deep_merge

OBJ = ParamSpec("obj", "object", "object to act on")
BASE = ["reach_above", "grasp", "place_in", "retreat_and_hold", "escalate_replan"]
SECRET = "AUTHOR-NOTE-never-shown-to-the-verifier"


def draft(name, card, height, pre, case, reward, T, controller, success="", **kw):
    return SkillSpec(name, card, [OBJ, ParamSpec("height", "float", "height (m)", lo=height[0], hi=height[1])],
                     ["progress"], InitSampler(pre, [case]), success, reward, Terminate(kw.pop("failure", []), T),
                     (0.1, T * 0.02), source="authored", controller=controller, notes=SECRET, **kw)


# the mock author "volunteers" a success predicate on RAISE: it must be discarded (verifier writes success)
RAISE = draft("raise_held", "Raise the held object straight up off its support.", (0.10, 0.20), "holding({obj})",
              InitCase({"obj": "mug_0"}, [("grasp", {"obj": "mug_0"})]),
              [RewardTerm("obj_lift", 1.0, {"obj": "obj", "max": "height"}, "holding({obj})"),
               RewardTerm("success_bonus", 5.0)], 100, "lift", success="true", param_defaults={"height": 0.15},
              failure=["tipped({obj}) & ~holding({obj})"])
HOVER = draft("hover_above", "Hover the open gripper just above an object.", (0.05, 0.15),
              "present({obj}) & ~holding(any)", InitCase({"obj": "mug_0"}),
              [RewardTerm("ee_to_above", 1.0, {"obj": "obj", "height": "height"})], 150, "reach_above")
BAD = draft("bad spec", "?", (0.1, 0.2), "nonsense((", InitCase({"obj": "mug_0"}), [], 50, None)
# written by the (mock) verifier from the card text only
CHECKS = {"raise_held": "holding({obj}) & lifted({obj},0.08)",
          "hover_above": "above(ee,{obj},0.02) & open_gripper() & ~holding(any)"}


def test_one_round_end_to_end(tmp_path):
    root = copy_dataset(tmp_path / "ds")
    with pytest.raises(ValueError, match="manifest"):  # full configs/data.yaml on a smoke root: refused
        CoevolveRun(tmp_path / "bad", root, load_config(), None, None, MockAuthor([]), MockVerifierAuthor({}),
                    ScriptedSynthesisTrainer(), None)
    dcfg = dataset_config(root)  # relabel with the settings the root was built with
    sim, bsim = make_sim("mock", 4, render_hw=(32, 40)), make_sim("mock", 12, render_hw=(32, 40))
    verifier = MockVerifierAuthor(CHECKS)
    ev = default_evaluate_fn("mock", True, deep_merge(FAST, {
        "experiments": {"disturbance_recovery": {"methods": ["cove_arbiter"]}}, "loop": {"decompose": False}}))
    cfg = CoevolveConfig(proposals_per_round=3, freeze_after_round=1, base_include=BASE, n_starts=4,
                         admission={"min_success": 0.5, "delta": 0.15, "max_groundings": 1, "rollouts_per_start": 1})
    mk = lambda: CoevolveRun(tmp_path / "run", root, dcfg, sim, bsim, MockAuthor([RAISE, HOVER, BAD]), verifier,  # noqa
                             ScriptedSynthesisTrainer(True), LoraArbiterTrainer(
                                 tiny=True, max_steps=2, overrides={"prompt": {"image_hw": [64, 64]}}),
                             cfg, evaluate_fn=ev, log=lambda s: None)
    run = mk()
    v0 = run.library().version
    s = run.run_round()
    rd = tmp_path / "run" / "round_0"
    assert json.loads((rd / "state.json").read_text())["done"].keys() == set(STEPS)
    prop = json.loads((rd / "propose.json").read_text())
    assert [r["valid"] for r in prop["specs"]] == [True, True, False], prop["specs"]
    assert all(r["spec"]["success"] == "" for r in prop["specs"])  # author-written success discarded
    ver = {r["name"]: r for r in json.loads((rd / "verify.json").read_text())["results"]}
    assert ver["raise_held"]["ok"] and ver["raise_held"]["success"] == CHECKS["raise_held"]
    assert ver["raise_held"]["n_reference_states"] > 0 and not ver["bad spec"]["ok"]
    pv = ver["raise_held"]["provenance"]
    assert pv["success"]["role"] == "verifier" and pv["success"]["writer"].startswith("verifier:mock-sonnet#")
    assert pv["reward"]["writer"].startswith("author:mock-ember#") and pv["success"]["context"] != pv["reward"]["context"]
    adm = {r["name"]: r for r in json.loads((rd / "admit.json").read_text())["results"]}
    assert adm["raise_held"]["admitted"], adm["raise_held"]
    assert not adm["hover_above"]["admitted"] and any("distinguishable" in x for x in adm["hover_above"]["reasons"])
    assert adm["raise_held"]["verifier"] != adm["raise_held"]["author"] and adm["raise_held"]["success_independent"]
    # independence: the verifier only ever saw the whitelisted request (no reward / terminate / notes / success)
    blob = json.dumps(verifier.seen)
    assert verifier.seen and SECRET not in blob and "obj_lift" not in blob and "tipped({obj})" not in blob
    assert verifier.seen[0]["skill"] == verifier_view(RAISE)
    assert run.hit_rate == pytest.approx(1 / 3) and s["admit"]["hit_rate"] == pytest.approx(1 / 3)
    lib = run.library()
    assert "raise_held" in lib and lib.version == v0 + 1 and lib.card("raise_held").source == "authored"
    assert lib.spec("raise_held").success == CHECKS["raise_held"] == lib.card("raise_held").done_when
    rel = json.loads((rd / "relabel.json").read_text())
    assert rel["library_version"] == lib.version and "raise_held" in rel["branched_skills"]
    ta = json.loads((rd / "train_arbiter.json").read_text())
    assert ta["heldout_leak"] == 0 and ta["checkpoint"]
    evj = json.loads((rd / "evaluate.json").read_text())
    assert evj["backend"] == "mock" and evj["summary"]["finding"] is False
    # round evaluations feed later decisions -> validation seeds only, never the held-out test range
    assert evj["split"] == "val" and evj["seeds"] and all(1_000_000 <= x < 2_000_000 for x in evj["seeds"])
    # resumable: a new process skips every finished step; frozen round skips propose/train/admit
    run2 = mk()
    assert run2.library().version == lib.version
    run2.cfg.proposals_per_round = 0
    s2 = run2.run_round(0)
    assert s2["library_version"] == lib.version
    with pytest.raises(ValueError):
        CoevolveRun(tmp_path / "x", root, dcfg, sim, bsim, MockAuthor([], name="same"),
                    MockVerifierAuthor({}, name="same"), ScriptedSynthesisTrainer(), None)
