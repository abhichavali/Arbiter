"""Independent success verifier + author with fake transports (no network): whitelisted request, identity /
provenance, bounded retry, validation (vacuity), spot check vs hand labels, verify_seeds, Ember author."""
from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from cove.coevolve.author import EmberAuthor, MockAuthor, SonnetAuthor, make_author
from cove.coevolve.muse import MuseConfig, OpenRouterClient
from cove.coevolve.verifier import (REQUEST_SKILL_FIELDS, MockSuccessWriter, SonnetVerifier, build_verifier_request,
                                    labeled_states, spot_check, write_success)
from cove.coevolve.verify_seeds import main as verify_seeds_main, verify_seeds
from cove.core.types import ParamSpec
from cove.envs.mock import MockSim, RenderConfig
from cove.planner.budget import BudgetLedger
from cove.planner.config import BudgetConfig
from cove.skills.defaults import default_library
from cove.skills.spec import (AUTHOR_FIELDS, FieldProvenance, InitCase, InitSampler, RewardTerm, SkillSpec, Terminate,
                              states_from_cases)

SECRET = "AUTHOR-ONLY-NOTE-reward-hack-plan"
AUTH = FieldProvenance("author:meta/muse-ember#ctx-a", "author", "meta/muse-ember", "t", "", "ctx-a")


def draft(**kw) -> SkillSpec:
    d = dict(name="raise_held", card="Raise the held object straight up off its support.",
             params=[ParamSpec("obj", "object", "object to act on"),
                     ParamSpec("height", "float", "bottom height (m)", lo=0.1, hi=0.2)],
             kinds=["progress"],
             init_sampler=InitSampler("holding({obj})", [InitCase({"obj": "mug_0"}, [("grasp", {"obj": "mug_0"})])]),
             success="", reward=[RewardTerm("obj_lift", 1.0, {"obj": "obj", "max": "height"}, "holding({obj}) & upright({obj})"),
                                 RewardTerm("success_bonus", 5.0)],
             terminate=Terminate(["tipped({obj}) | ~present({obj})"], 100), duration_s=(0.2, 2.0), source="authored",
             controller="lift", param_defaults={"height": 0.15}, notes=SECRET,
             provenance={f: AUTH for f in AUTHOR_FIELDS})
    d.update(kw)
    return SkillSpec(**d)


@pytest.fixture(scope="module")
def sim():
    return MockSim(4, render_cfg=RenderConfig(32, 32, randomize=False), seeds=range(4))


@pytest.fixture(scope="module")
def states(sim):
    return states_from_cases(sim, default_library(True), draft(), run_reference=True)


@pytest.fixture
def ledger(tmp_path):
    return BudgetLedger(BudgetConfig(budget_usd=1.0, warn_fraction=0.99, ledger_path=tmp_path / "api_ledger.jsonl"))


def test_request_is_whitelisted_and_never_contains_author_fields(sim):
    sp = draft(success="holding({obj}) & lifted({obj},0.33)")  # even a stray success must not leak
    req = build_verifier_request(replace(sp, success=""), sim.scene_info())
    assert set(req) == {"skill", "scene_objects", "dsl", "feedback"} and tuple(req["skill"]) == REQUEST_SKILL_FIELDS
    blob = json.dumps(req)
    for s in (SECRET, "tipped({obj}) | ~present({obj})", "holding({obj}) & upright({obj})", "obj_lift",
              "success_bonus", "lifted({obj},0.33)", "holding({obj})\"", "grasp"):
        assert s not in blob, s
    w = MockSuccessWriter({"raise_held": "holding({obj}) & lifted({obj},0.08)"})
    res = write_success(sp, w, sim.scene_info())
    assert res.spec is not None and SECRET not in json.dumps(w.seen) and "0.33" not in json.dumps(w.seen)


def test_sonnet_verifier_is_a_fresh_single_turn_context(sim, ledger):
    calls = []

    class FakeMessages:
        def create(self, **kw):
            calls.append(kw)
            return SimpleNamespace(model="claude-sonnet-5-5", stop_reason="end_turn", usage={"input_tokens": 10,
                                   "output_tokens": 5}, content=[SimpleNamespace(type="text", text=json.dumps(
                                       {"success": "holding({obj}) & lifted({obj},0.08)", "rationale": "r"}))])

    fake = SimpleNamespace(messages=FakeMessages(), beta=SimpleNamespace(messages=FakeMessages()))
    v = SonnetVerifier(ledger=ledger, client=fake)
    res = write_success(draft(), v, sim.scene_info())
    assert res.spec.success == "holding({obj}) & lifted({obj},0.08)"
    kw = calls[0]
    assert len(kw["messages"]) == 1 and kw["messages"][0]["role"] == "user"  # no history, no author turn
    sent = json.dumps(kw, default=str)
    assert SECRET not in sent and "tipped({obj})" not in sent and "obj_lift" not in sent
    p = res.spec.provenance["success"]
    assert p.role == "verifier" and p.model == "claude-sonnet-5-5" and p.writer.startswith("verifier:claude-sonnet-5-5#")
    assert res.spec.success_independent() and not res.same_model
    assert ledger.spent > 0  # paid call went through the shared ledger


def test_identity_check_same_model_flag_and_bounded_retry(sim, states):
    init, ref = states
    sp = draft()
    with pytest.raises(ValueError):  # verifier identity == author identity
        write_success(replace(sp, provenance={f: replace(AUTH, writer="me") for f in AUTHOR_FIELDS}),
                      MockSuccessWriter({}, name="me"), sim.scene_info())
    # Sonnet authored (no OpenRouter key) and a separate Sonnet context verifies: allowed, flagged
    s_auth = FieldProvenance("author:claude-sonnet-5-5#ctx-s", "author", "claude-sonnet-5-5", "t", "", "ctx-s")
    sm = replace(sp, provenance={f: s_auth for f in AUTHOR_FIELDS})
    res = write_success(sm, MockSuccessWriter({"raise_held": "holding({obj}) & lifted({obj},0.08)"},
                                              model="claude-sonnet-5-5"), sim.scene_info(), init, ref)
    assert res.same_model and res.spec.same_model_verification() and res.spec.success_independent()
    assert res.spec.provenance["success"].context != "ctx-s" and "separate context" in res.spec.provenance["success"].note
    # bad (vacuous at init: the object is already held) -> feedback -> fixed on retry
    replies = iter(["holding({obj})", "holding({obj}) & lifted({obj},0.08)"])
    w = MockSuccessWriter(lambda req: next(replies))
    res = write_success(sp, w, sim.scene_info(), init, ref, max_retries=2)
    assert res.spec is not None and len(res.attempts) == 2
    assert any("success_vacuous" in e for e in res.attempts[0]["errors"])
    assert "rejected" in w.seen[1]["feedback"][0] and SECRET not in json.dumps(w.seen[1])
    # never valid -> bounded: max_retries + 1 attempts, no spec
    res = write_success(sp, MockSuccessWriter(lambda req: "grabbed({obj})"), sim.scene_info(), init, ref, max_retries=1)
    assert res.spec is None and len(res.attempts) == 2
    # unsatisfiable on the scripted reference's end states
    res = write_success(sp, MockSuccessWriter(lambda req: "holding({obj}) & lifted({obj},0.6)"), sim.scene_info(),
                        init, ref, max_retries=0)
    assert res.spec is None and any("unsatisfiable" in e for e in res.attempts[0]["errors"])


def test_spot_check_against_hand_labels(sim):
    teacher = default_library(True)
    sp = teacher.spec("grasp")
    lab = labeled_states(sim, teacher, sp, sp.success, max_cases=2)
    assert lab and 0 < sum(x.label for x in lab) < len(lab)  # mixed labels (start / mid / end states)
    same = spot_check(sp.success, lab, sim.scene_info())
    assert same.agreement == 1.0 and same.fp == same.fn == 0
    wrong = spot_check("open_gripper()", lab, sim.scene_info())
    assert wrong.agreement < 1.0 and wrong.disagreements


def test_verify_seeds_reports_and_never_replaces(sim, tmp_path):
    lib = default_library(True)
    before = {n: s.success for n, s in lib.specs().items()}
    # fake verifier (test author, card text only): right for grasp, deliberately weaker for lift
    table = {"grasp": "holding({obj}) & lifted({obj},0.015)", "lift": "holding({obj})"}
    rep = verify_seeds(["mid"], sim, MockSuccessWriter(table), skills=["grasp", "lift"], max_retries=0,
                       max_cases=2, log=lambda s: None)
    rows = {r["skill"]: r for r in rep["rows"]}
    assert rows["grasp"]["status"] == "agree"
    assert rows["lift"]["status"] == "verifier_failed"  # vacuous at lift's init states -> rejected, listed
    assert {d["skill"] for d in rep["for_boss_adjudication"]} == {"lift"}
    assert rep["finding"] is False and "nothing is replaced" in rep["policy"]
    assert {n: s.success for n, s in default_library(True).specs().items()} == before
    out = tmp_path / "vs.json"
    assert verify_seeds_main(["--levels", "mid", "--skills", "release", "--num-envs", "2", "--max-cases", "1",
                              "--predicate", "release=~holding(any) & open_gripper()", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["rows"][0]["status"] == "agree"


class FakeHTTP:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, url, headers, body, timeout):
        self.requests.append(json.loads(body.decode()))
        return 200, json.dumps({"choices": [{"message": {"content": self.replies.pop(0)}}],
                                "usage": {"prompt_tokens": 1000, "completion_tokens": 400}}).encode()


def _nv(d):
    return [{"name": k, "value": str(v)} for k, v in d.items()]


def _draft_json(name="raise_held", **over):
    d = {"name": name, "card": "Raise the held object straight up off its support.", "kinds": ["progress"],
         "params": [{"name": "obj", "type": "object", "doc": "object"},
                    {"name": "height", "type": "float", "doc": "h", "lo": 0.1, "hi": 0.2}],
         "precondition": "holding({obj})",
         "init_cases": [{"params": _nv({"obj": "mug_0"}), "after": [{"skill": "grasp", "params": _nv({"obj": "mug_0"})}],
                         "settle": 0}],
         "init_mix": {"reset_prob": 0.3, "interrupt_prob": 0.3, "disturb_prob": 0.3},
         "reward": [{"term": "obj_lift", "weight": 1.0, "args": _nv({"obj": "obj", "max": "height"}),
                     "gate": "holding({obj})"}, {"term": "success_bonus", "weight": 5.0, "args": [], "gate": ""}],
         "terminate": {"failure": [], "timeout_steps": 100}, "duration_s": [0.2, 2.0], "controller": "lift",
         "param_defaults": _nv({"height": 0.15}), "notes": "n", "success": "holding({obj})"}  # volunteered: discarded
    d.update(over)
    return d


def test_ember_author_validates_retries_and_never_writes_success(sim, ledger, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FAKEKEY0123456789abcdef")
    bad = _draft_json(reward=[{"term": "teleport_bonus", "weight": 1.0, "args": [], "gate": ""}])
    http = FakeHTTP(["not json at all", json.dumps({"skills": [bad]}), json.dumps({"skills": [_draft_json()]})])
    au = EmberAuthor(OpenRouterClient(MuseConfig(), ledger, http, purpose="skill_author"), max_retries=2)
    teacher = {c.name for c in default_library(True).cards()}
    out = au.propose({}, default_library(True).cards(), {}, 1, scene=sim.scene_info(), existing=teacher)
    assert [s.name for s in out] == ["raise_held"] and len(http.requests) == 3
    s = out[0]
    assert s.success == "" and any("discarded" in x for d in au.last["attempts"][-1]["drafts"] for x in d["discarded"])
    assert any("unknown_term" in e for d in au.last["attempts"][1]["drafts"] for e in d["errors"])
    assert "teleport_bonus" in http.requests[2]["messages"][1]["content"]  # errors fed back
    p = s.provenance["reward"]
    assert p.role == "author" and p.model == "meta/muse-ember" and p.writer.startswith("author:meta/muse-ember#")
    assert all(f in s.provenance for f in AUTHOR_FIELDS) and "success" not in s.provenance
    assert ledger.spent > 0
    # bounded: an author that never produces a valid draft yields nothing after max_retries + 1 calls
    http2 = FakeHTTP([json.dumps({"skills": [bad]})] * 2)
    au2 = EmberAuthor(OpenRouterClient(MuseConfig(), ledger, http2), max_retries=1)
    assert au2.propose({}, [], {}, 1, scene=sim.scene_info()) == [] and len(http2.requests) == 2


def test_make_author_picks_ember_with_key_else_sonnet(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake")  # client is constructed, never called
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert isinstance(make_author(), SonnetAuthor)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FAKEKEY0123456789abcdef")
    a = make_author()
    assert isinstance(a, EmberAuthor) and a.model == "meta/muse-ember"
    m = MockAuthor([draft(success="holding({obj})")])
    assert m.propose({}, [], {}, 1)[0].success == ""
