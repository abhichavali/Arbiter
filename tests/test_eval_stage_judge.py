"""sonnet_stage planner: the judge request carries only egocentric images + task-spec text (no simulator
state), parses the structured reply, may move the stage backwards, and feeds MockPlanner's stage."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from cove.core.types import Frames
from cove.eval.guard import assert_non_privileged
from cove.eval.stage_judge import SonnetStagePlanner, StageJudge, _cp_words


class FakeAPI:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        stage = self.replies.pop(0)
        return SimpleNamespace(model=kw["model"], stop_reason="end_turn", _request_id="req_x",
                               usage=SimpleNamespace(input_tokens=500, output_tokens=40, cache_read_input_tokens=300,
                                                     cache_creation_input_tokens=0),
                               content=[SimpleNamespace(type="text", text=json.dumps({"stage": stage,
                                                                                      "confidence": "high"}))])


class FakeClient:
    def __init__(self, replies):
        self.messages = FakeAPI(replies)
        self.beta = SimpleNamespace(messages=self.messages)


class FakeLedger:
    def check(self):
        pass

    def record(self, row):
        pass


def _frames():
    im = np.zeros((1, 64, 64, 3), np.uint8)
    return Frames(im, im.copy(), None, np.array([0]))


def test_judge_request_is_non_privileged_and_parsed():
    cl = FakeClient(["1", "done", "0"])
    j = StageJudge(ledger=FakeLedger(), client=cl)
    subs = [("Grasp the red mug.", "mug_0 is held"), ("Put it in the bin.", "mug_0 is inside bin_0")]
    s, conf, meta = j.judge(_frames(), "Put the red mug in the bin.", subs, None, "grasp")
    assert s == 1 and conf == "high" and meta["ok"]
    kw = cl.messages.calls[0]
    for block in kw["messages"][0]["content"]:  # only text + base64 images
        assert block["type"] in ("text", "image")
        assert_non_privileged(block)
    assert kw["system"][0].get("cache_control") == {"type": "ephemeral"}
    assert j.judge(_frames(), "g", subs, 1, None)[0] == 2  # "done" -> len(subgoals)
    assert j.judge(_frames(), "g", subs, 2, None)[0] == 0  # backwards is allowed
    assert j.stats.calls == 3 and j.stats.usd > 0


def test_stage_planner_drives_mock_stage():
    class Mock:
        stage_fn = None
        stage = 0

        def plan(self, req):
            self.stage = self.stage_fn(req)
            return SimpleNamespace(planner_meta={}, stage=self.stage)

    ctx = SimpleNamespace(checkpoints=["holding(mug_0)", "in(mug_0, bin_0)"])
    j = StageJudge(ledger=FakeLedger(), client=FakeClient(["1", "0"]))
    p = SonnetStagePlanner(Mock(), j, "goal", ["Grasp", "Place"], ctx)
    p.set_descriptions({"mug_0": "red mug", "bin_0": "blue bin"})
    assert "red mug" in p.subgoals[0][1]
    req = SimpleNamespace(frames=_frames(), step=10, reason="periodic", previous=None, env_index=0)
    os_ = p.plan(req)
    assert os_.stage == 1 and os_.planner_meta["planner"] == "sonnet_stage" and os_.planner_meta["input_tokens"] == 500
    assert p.plan(req).stage == 0
    assert _cp_words("holding(mug_0) & ~tipped(mug_0)").startswith("mug_0 is held")
