"""Optional Muse Ember overseer (OpenRouter) with a fake HTTP layer: no network, no key on disk."""
from __future__ import annotations

import json

import numpy as np
import pytest

from cove.coevolve.muse import (AllOfVerifier, MuseConfig, MuseTrainingMonitor, MuseUnavailable, MuseVerifier,
                                OpenRouterClient, frame_strip, muse_verifier_from_config)
from cove.core.types import ParamSpec, SkillCard
from cove.data.backends import make_sim
from cove.planner.budget import BudgetExceeded, BudgetLedger, BudgetWarning
from cove.planner.config import BudgetConfig
from cove.skills.admit import OutcomeSummary, PredicateVerifier

KEY = "sk-or-v1-THISISAFAKEKEY0123456789"
CARD = SkillCard("raise_held", "Raise the held object straight up off its support.",
                 (ParamSpec("obj", "object", "object to act on"),), ("progress",), "holding({obj})",
                 "holding({obj}) & lifted({obj},0.08)", 100, source="authored")


class FakeHTTP:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, url, headers, body, timeout):
        self.requests.append({"url": url, "headers": dict(headers), "body": json.loads(body.decode())})
        status, content, usage = self.replies.pop(0)
        if status != 200:
            return status, json.dumps({"error": {"message": content}}).encode()
        return 200, json.dumps({"choices": [{"message": {"content": content}}],
                                "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}}).encode()


@pytest.fixture
def ledger(tmp_path):
    return BudgetLedger(BudgetConfig(budget_usd=1.0, warn_fraction=0.99, ledger_path=tmp_path / "api_ledger.jsonl"))


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)


def _outcomes(n=2):
    sim = make_sim("mock", n, render_hw=(32, 40))
    sim.reset(list(range(4_100_000, 4_100_000 + n)))
    st = sim.state()
    return sim.scene_info(), [OutcomeSummary(k, {"obj": "mug_0"}, st.select([k]), st.select([k]), 40, "done", True)
                              for k in range(n)]


def test_config_off_by_default():
    c = MuseConfig.from_yaml()
    assert c.enabled is False and c.verifier == "off" and c.monitor_enabled is False
    assert c.model == "meta/muse-ember" and c.base_url == "https://openrouter.ai/api/v1"
    assert c.price_input_per_mtok == 0.10 and c.price_output_per_mtok == 0.50
    assert muse_verifier_from_config(c) is None
    assert MuseTrainingMonitor.from_config(c) is None
    with pytest.raises(ValueError):
        MuseConfig.from_dict({"verifier": "sometimes"})


def test_client_request_cost_and_ledger(tmp_path, ledger, key):
    http = FakeHTTP([(200, '{"x": 1}', (1000, 200))])
    cli = OpenRouterClient(MuseConfig(enabled=True), ledger, http, purpose="t")
    r = cli.chat([{"role": "user", "content": "hi"}], tag="unit")
    assert r.ok and json.loads(r.text) == {"x": 1}
    rq = http.requests[0]
    assert rq["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert rq["body"]["model"] == "meta/muse-ember" and rq["headers"]["Authorization"] == f"Bearer {KEY}"
    assert r.usd == pytest.approx(1000 * 0.10e-6 + 200 * 0.50e-6)
    assert ledger.spent == pytest.approx(r.usd)
    text = (tmp_path / "api_ledger.jsonl").read_text()
    row = json.loads(text)
    assert row["provider"] == "openrouter" and row["purpose"] == "t" and row["input_tokens"] == 1000
    assert KEY not in text and "sk-or" not in text
    assert not hasattr(cli, "key") and KEY not in json.dumps(vars(cli.cfg))


def test_client_errors_are_scrubbed(tmp_path, ledger, key):
    http = FakeHTTP([(401, f"bad key {KEY}", (0, 0))])
    r = OpenRouterClient(MuseConfig(enabled=True), ledger, http).chat([{"role": "user", "content": "x"}])
    assert not r.ok and KEY not in (r.error or "") and "redacted" in r.error
    assert KEY not in (tmp_path / "api_ledger.jsonl").read_text()


def test_no_key_and_budget_stop_before_any_request(tmp_path, ledger, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    http = FakeHTTP([])
    with pytest.raises(MuseUnavailable):
        OpenRouterClient(MuseConfig(enabled=True), ledger, http).chat([{"role": "user", "content": "x"}])
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    with pytest.warns(BudgetWarning):
        ledger.record({"usd": 5.0, "purpose": "earlier"})
    with pytest.raises(BudgetExceeded):
        OpenRouterClient(MuseConfig(enabled=True), ledger, http).chat([{"role": "user", "content": "x"}])
    assert http.requests == []


def test_muse_verifier_judges_rollouts_without_seeing_done_when(ledger, key):
    scene, outs = _outcomes(2)
    reply = json.dumps({"rollouts": [{"index": 0, "success": True, "why": "lifted"},
                                     {"index": 1, "success": False, "why": "did not move"}], "summary": "mixed"})
    http = FakeHTTP([(200, reply, (900, 80))])
    frames = lambda o: [np.zeros((32, 40, 3), np.uint8), np.full((32, 40, 3), 200, np.uint8)]  # noqa: E731
    v = MuseVerifier(OpenRouterClient(MuseConfig(enabled=True), ledger, http), frames_fn=frames)
    assert v.author == "meta/muse-ember" and v.author != "sonnet-author"
    rep = v.verify(CARD, scene, outs)
    assert rep.passed and rep.success.tolist() == [True, False] and "mixed" in rep.notes
    body = json.dumps(http.requests[0]["body"])
    assert CARD.card in body and "lifted({obj},0.08)" not in body and "holding({obj})" not in body
    assert "author_success" not in body
    parts = http.requests[0]["body"]["messages"][1]["content"]
    assert sum(p["type"] == "image_url" for p in parts) == 2
    assert parts[-1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_muse_verifier_fails_closed(ledger, key):
    scene, outs = _outcomes(2)
    http = FakeHTTP([(200, "I think it worked!", (10, 5)), (500, "upstream", (0, 0)),
                     (200, json.dumps({"rollouts": [{"index": 0, "success": True}]}), (10, 5))])
    v = MuseVerifier(OpenRouterClient(MuseConfig(enabled=True), ledger, http))
    r1, r2, r3 = (v.verify(CARD, scene, outs) for _ in range(3))
    assert not r1.passed and not r1.success.any()
    assert not r2.passed and "failed" in r2.notes
    assert not r3.passed and r3.success.tolist() == [True, False] and "unjudged" in r3.notes


def test_all_of_verifier_ands_rollouts(ledger, key):
    scene, outs = _outcomes(2)
    pv = PredicateVerifier({"raise_held": "present({obj})"}, author="sonnet-verifier", name="sonnet-verifier")
    reply = json.dumps({"rollouts": [{"index": 0, "success": False}, {"index": 1, "success": True}]})
    mv = MuseVerifier(OpenRouterClient(MuseConfig(enabled=True), ledger, FakeHTTP([(200, reply, (1, 1))])))
    a = AllOfVerifier([pv, mv])
    rep = a.verify(CARD, scene, outs)
    assert rep.passed and rep.success.tolist() == [False, True]
    assert a.authors() == ["sonnet-verifier", "meta/muse-ember"]


def test_coevolve_refuses_muse_with_author_identity(tmp_path, ledger):
    from cove.coevolve import CoevolveRun, MockAuthor, MockVerifierAuthor, ScriptedSynthesisTrainer
    from cove.data.config import load_config

    mv = MuseVerifier(OpenRouterClient(MuseConfig(enabled=True), ledger, FakeHTTP([])))
    with pytest.raises(ValueError, match="differ"):
        CoevolveRun(tmp_path / "r", tmp_path / "nodata", load_config(), None, None,
                    MockAuthor([], name="meta/muse-ember"), MockVerifierAuthor({}), ScriptedSynthesisTrainer(), None,
                    muse_verifier=mv, muse_mode="add")
    with pytest.raises(ValueError, match="needs a muse_verifier"):
        CoevolveRun(tmp_path / "r2", tmp_path / "nodata", load_config(), None, None, MockAuthor([]),
                    MockVerifierAuthor({}), ScriptedSynthesisTrainer(), None, muse_mode="replace")


def test_training_monitor(tmp_path, ledger, key):
    reply = json.dumps({"degenerate": True, "flags": ["hovering"], "note": "hand never descends"})
    http = FakeHTTP([(200, reply, (500, 40))])
    cfg = MuseConfig(enabled=True, monitor_enabled=True, monitor_every_steps=1000, monitor_max_frames=4)
    mon = MuseTrainingMonitor.from_config(cfg, ledger, tmp_path, http)
    fr = [np.full((48, 64, 3), i * 20, np.uint8) for i in range(10)]
    v = mon.maybe_review(0, "grasp", "Grasp the object.", {"success": 0.9, "ep_len": 300}, lambda: fr)
    assert v is not None and v.degenerate and v.flags == ["hovering"]
    assert mon.maybe_review(500, "grasp", "", {}) is None  # not due yet: no call
    assert len(http.requests) == 1
    log = [json.loads(line) for line in (tmp_path / "muse_monitor.jsonl").read_text().splitlines()]
    assert log[0]["skill"] == "grasp" and log[0]["degenerate"] is True
    assert frame_strip(fr, 4, height=32).shape == (32, 4 * 43, 3)
