import base64
import io
import json
import warnings

import numpy as np
import pytest
from PIL import Image

from cove.core.types import ESCALATE_SKILL, SAFE_SKILL
from cove.planner import BudgetExceeded, BudgetWarning, PlanRequest, SonnetPlanner, encode_image, usage_cost
from planner_fixtures import GOAL, SKILLS, VOCAB, FakeAnthropic, cfg, frames, ids_reply, ledger


def make(tmp_path, reply, **kw):
    fake = FakeAnthropic(reply, **{k: v for k, v in kw.items() if k in ("stop_reason", "usage", "raise_exc")})
    c = cfg(**{k: v for k, v in kw.items() if k not in ("stop_reason", "usage", "raise_exc")})
    led = ledger(tmp_path)
    p = SonnetPlanner(SKILLS, c, led, client=fake)
    p.reset(GOAL, VOCAB)
    return p, fake, led


def cid(p, skill, **params):
    from cove.planner.candidates import ground
    lib = {s.name: s for s in SKILLS}
    return p.cands.by_key[ground(lib[skill], params).key()].id


def test_encode_image_downscales_jpeg():
    blk = encode_image(np.zeros((480, 640, 3), np.uint8), max_side=320, quality=70)
    im = Image.open(io.BytesIO(base64.b64decode(blk["source"]["data"])))
    assert im.format == "JPEG" and max(im.size) == 320 and im.size == (320, 240)


def test_id_mode_parse_and_expand(tmp_path):
    p, fake, _ = make(tmp_path, "")
    g, pl, rg = cid(p, "grasp", obj="mug_0"), cid(p, "place", obj="mug_0", dest="bin_0"), cid(p, "regrasp", obj="mug_0")
    fake.reply = ids_reply([g, pl, "c999", rg], [rg, "c001"])  # unknown id, wrong role, mandatory listed
    os_ = p.plan(PlanRequest(frames(), step=12))
    m = os_.planner_meta
    assert m["valid"] is True
    assert m["parse_stats"] == {"unknown_id": 1, "bad_role": 1, "mandatory_listed": 1}
    by_skill = {(o.skill, o.kind) for o in os_.options}
    assert ("grasp", "progress") in by_skill and ("place", "progress") in by_skill
    assert ("regrasp", "recovery") in by_skill
    place = next(o for o in os_.options if o.skill == "place")
    assert place.params == {"obj": "mug_0", "dest": "bin_0"} and place.done_when == "in(mug_0,bin_0)"
    assert [o.skill for o in os_.options][-2:] == [SAFE_SKILL, ESCALATE_SKILL]
    assert os_.subgoal == "grasp the mug" and os_.checkpoints == ["holding(mug_0)"]
    assert os_.created_step == 12


def test_request_shape_caching_and_images(tmp_path):
    p, fake, _ = make(tmp_path, "", effort="low")
    fake.reply = ids_reply([cid(p, "grasp", obj="mug_0"), cid(p, "grasp", obj="block_0")], [])
    p.plan(PlanRequest(frames(), reason="periodic"))
    p.plan(PlanRequest(frames(seed=1), reason="no_option"))
    k1, k2 = fake.calls
    assert k1["model"] == "claude-sonnet-5-5"
    assert k1["output_config"]["effort"] == "low"
    assert k1["output_config"]["format"]["type"] == "json_schema"
    # Static prefix byte-identical across calls; breakpoints on skill cards and episode block.
    assert k1["system"] == k2["system"]
    assert "cache_control" in k1["system"][-1]
    c1, c2 = k1["messages"][0]["content"], k2["messages"][0]["content"]
    assert c1[0] == c2[0] and "cache_control" in c1[0] and "CANDIDATES" in c1[0]["text"]
    assert [b["type"] for b in c1] == ["text", "text", "image", "image"]
    assert "no_option" in c2[1]["text"]
    assert fake.beta_calls == 0  # fallbacks disabled in cfg()


def test_fallbacks_use_beta_endpoint(tmp_path):
    p, fake, _ = make(tmp_path, "", fallbacks="default")
    fake.reply = ids_reply([cid(p, "grasp", obj="mug_0"), cid(p, "grasp", obj="block_0")], [])
    p.plan(PlanRequest(frames()))
    assert fake.beta_calls == 1
    assert fake.calls[0]["fallbacks"] == "default" and fake.calls[0]["betas"]


@pytest.mark.parametrize("bad", ["not json", '{"subgoal": "x"}', json.dumps({"subgoal": 1, "checkpoints": [],
                                 "progress": [], "recovery": []}), ids_reply(["c999"], [])])
def test_malformed_keeps_previous(tmp_path, bad):
    p, fake, _ = make(tmp_path, "")
    fake.reply = ids_reply([cid(p, "grasp", obj="mug_0"), cid(p, "place", obj="mug_0", dest="bin_0")], [])
    good = p.plan(PlanRequest(frames(), step=5))
    fake.reply = bad
    out = p.plan(PlanRequest(frames(), step=30, previous=good))
    assert out.planner_meta["valid"] is False and out.planner_meta["stale_fallback"]
    assert [o.id for o in out.options] == [o.id for o in good.options]
    assert out.created_step == 5


def test_malformed_without_previous_is_safe_set(tmp_path):
    p, _, _ = make(tmp_path, "{{{")
    out = p.plan(PlanRequest(frames()))
    assert [o.skill for o in out.options] == [SAFE_SKILL, ESCALATE_SKILL]


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_bad_stop_reason_falls_back(tmp_path, stop):
    p, _, led = make(tmp_path, ids_reply(["c002", "c003"], []), stop_reason=stop)
    out = p.plan(PlanRequest(frames()))
    assert out.planner_meta["fallback_reason"] == stop
    assert led.spent > 0  # still billed and logged


def test_api_exception_falls_back_and_logs(tmp_path):
    p, _, led = make(tmp_path, "", raise_exc=ConnectionError("boom"))
    out = p.plan(PlanRequest(frames()))
    assert out.planner_meta["fallback_reason"] == "ConnectionError"
    line = json.loads(led.path.read_text().splitlines()[0])
    assert line["ok"] is False and line["usd"] == 0.0


def test_ledger_line_contents(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-SECRET-DO-NOT-LOG")
    p, fake, led = make(tmp_path, "")
    fake.reply = ids_reply([cid(p, "grasp", obj="mug_0"), cid(p, "grasp", obj="block_0")], [])
    p.plan(PlanRequest(frames()))
    txt = led.path.read_text()
    assert "SECRET" not in txt
    e = json.loads(txt.splitlines()[0])
    for k in ("ts", "model", "latency_s", "usd", "input_tokens", "output_tokens",
              "cache_read_input_tokens", "cache_creation_input_tokens"):
        assert k in e
    expect = usage_cost(fake.usage, cfg().price("claude-sonnet-5-5"))
    assert e["usd"] == pytest.approx(expect)
    assert expect == pytest.approx(400 * 2e-6 + 300 * 10e-6 + 4000 * 0.1e-6)


def test_budget_guard(tmp_path):
    led = ledger(tmp_path, budget=1.0, warn=0.75)
    fake = FakeAnthropic(ids_reply(["c002", "c003"], []))
    p = SonnetPlanner(SKILLS, cfg(), led, client=fake)
    p.reset(GOAL, VOCAB)
    led.record({"usd": 0.5})
    p.plan(PlanRequest(frames()))  # below 75%: no warning required
    with pytest.warns(BudgetWarning):
        led.record({"usd": 0.3})
    led.record({"usd": 0.2})  # now exactly 100%
    n = len(fake.calls)
    with pytest.raises(BudgetExceeded):
        p.plan(PlanRequest(frames()))
    assert len(fake.calls) == n  # no request was sent


def test_budget_persists_across_ledgers(tmp_path):
    a = ledger(tmp_path, budget=1.0)
    with pytest.warns(BudgetWarning):
        a.record({"usd": 1.5})
    b = ledger(tmp_path, budget=1.0)  # e.g. another process / a later run
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BudgetWarning)
        with pytest.raises(BudgetExceeded):
            b.check()


def test_full_json_mode(tmp_path):
    reply = json.dumps({"subgoal": "lift mug", "checkpoints": ["lifted(mug_0)"], "options": [
        {"skill": "lift", "kind": "progress", "params": [{"name": "obj", "value": "mug_0"},
                                                          {"name": "height", "value": "0.2"}]},
        {"skill": "place", "kind": "progress", "params": [{"name": "obj", "value": "mug_0"},
                                                           {"name": "dest", "value": "bin_0"}]},
        {"skill": "regrasp", "kind": "recovery", "params": [{"name": "obj", "value": "mug_0"}]},
        {"skill": "lift", "kind": "progress", "params": [{"name": "obj", "value": "mug_0"},
                                                          {"name": "height", "value": "9"}]},  # out of range
        {"skill": "grasp", "kind": "progress", "params": [{"name": "obj", "value": "ghost_9"}]},  # not in scene
        {"skill": "fly", "kind": "progress", "params": []},
    ]})
    p, fake, _ = make(tmp_path, reply, output_mode="full")
    os_ = p.plan(PlanRequest(frames()))
    assert os_.planner_meta["valid"]
    assert os_.planner_meta["parse_stats"] == {"bad_params": 2, "unknown_skill": 1}
    lift = next(o for o in os_.options if o.skill == "lift")
    assert lift.params == {"obj": "mug_0", "height": 0.2} and lift.done_when == "lifted(mug_0)"
    assert fake.calls[0]["output_config"]["format"]["schema"]["required"] == ["subgoal", "checkpoints", "options"]


def test_contingency_prompt_switch_and_enforcement(tmp_path):
    p, fake, _ = make(tmp_path, "", contingency_mode="progress_only")
    prog = [cid(p, "grasp", obj="mug_0"), cid(p, "grasp", obj="block_0")]
    rec = [cid(p, "regrasp", obj="mug_0")]
    fake.reply = ids_reply(prog, rec)
    os_ = p.plan(PlanRequest(frames()))
    assert "progress options only" in fake.calls[0]["system"][0]["text"]
    assert os_.planner_meta["n_recovery"] == 0
    p.set_contingency_mode("forced_5050")
    os_ = p.plan(PlanRequest(frames()))
    assert "exactly 14 progress options and exactly 14 recovery" in fake.calls[1]["system"][0]["text"]
    assert os_.planner_meta["n_progress"] == os_.planner_meta["n_recovery"] == 1
    p.set_contingency_mode("free")
    os_ = p.plan(PlanRequest(frames()))
    assert "loose hint" in fake.calls[2]["system"][0]["text"]
    assert (os_.planner_meta["n_progress"], os_.planner_meta["n_recovery"]) == (2, 1)


def test_key_only_from_env(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        SonnetPlanner(SKILLS, cfg(), ledger(tmp_path))
