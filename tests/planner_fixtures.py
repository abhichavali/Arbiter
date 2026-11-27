"""Shared fixtures for tests/test_planner_*.py (no network)."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from cove.core.types import Frames, ParamSpec, SkillCard
from cove.planner import BudgetConfig, BudgetLedger, PlannerConfig, VocabEntry

OBJ = ParamSpec("obj", "object", "object to act on")
DEST = ParamSpec("dest", "object", "container or destination")

SKILLS = [
    SkillCard("reach_above", "Move the gripper above an object.", (OBJ,), ("progress", "recovery"),
              "~holding(any)", "near(ee,{obj},0.1)", 100),
    SkillCard("grasp", "Grasp an object from above.", (OBJ,), ("progress",),
              "near(ee,{obj},0.1) & ~holding(any)", "holding({obj})", 150),
    SkillCard("place", "Place the held object into a container.", (OBJ, DEST), ("progress",),
              "holding({obj})", "in({obj},{dest})", 200),
    SkillCard("lift", "Lift the held object.", (OBJ, ParamSpec("height", "float", "m", lo=0.05, hi=0.25)),
              ("progress",), "holding({obj})", "lifted({obj})", 80),
    SkillCard("regrasp", "Re-grasp an object that is slipping.", (OBJ,), ("recovery",),
              "near(ee,{obj},0.1)", "holding({obj})", 150),
    SkillCard("upright", "Stand a tipped object back up.", (OBJ,), ("recovery",),
              "~holding(any)", "upright({obj})", 250),
    SkillCard("push", "Push an object along a direction.",
              (OBJ, ParamSpec("direction", "enum", choices=("left", "right"))), ("recovery",),
              "~holding(any)", "moved({obj})", 120),
    SkillCard("retreat_and_hold", "Lift the gripper clear and hold still.", (), ("recovery",),
              "true", "clear(ee)", 60),
]

VOCAB = (
    VocabEntry("mug_0", "mug"),
    VocabEntry("block_0", "block"),
    VocabEntry("block_1", "block"),
    VocabEntry("bin_0", "bin", graspable=False, container=True, static=True),
    VocabEntry("zone_0", "zone", graspable=False, container=True, static=True),
)

GOAL = "Put the mug in the bin."


def frames(h: int = 480, w: int = 640, seed: int = 0) -> Frames:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, size=(1, h, w, 3), dtype=np.uint8)
    return Frames(head_left=img, head_right=img[:, :, ::-1].copy(), step=np.array([0]))


def ledger(tmp_path, budget: float = 40.0, warn: float = 0.75) -> BudgetLedger:
    return BudgetLedger(BudgetConfig(budget_usd=budget, warn_fraction=warn, ledger_path=tmp_path / "ledger.jsonl"))


def cfg(**kw: Any) -> PlannerConfig:
    base = dict(fallbacks=None)
    base.update(kw)
    return PlannerConfig(**base)


def ids_reply(progress: list[str], recovery: list[str], subgoal: str = "grasp the mug") -> str:
    return json.dumps({"subgoal": subgoal, "checkpoints": ["holding(mug_0)"],
                       "progress": progress, "recovery": recovery})


class FakeAnthropic:
    """Mimics client.messages.create / client.beta.messages.create."""

    def __init__(self, reply: str | Callable[[dict], str] = "", stop_reason: str = "end_turn",
                 usage: dict | None = None, delay_s: float = 0.0, raise_exc: Exception | None = None,
                 model: str = "claude-sonnet-5-5"):
        self.reply, self.stop_reason, self.delay_s, self.raise_exc, self.model = (
            reply, stop_reason, delay_s, raise_exc, model)
        self.usage = usage or {"input_tokens": 400, "output_tokens": 300,
                               "cache_read_input_tokens": 4000, "cache_creation_input_tokens": 0}
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create_beta))
        self.beta_calls = 0

    def _create_beta(self, **kw: Any) -> Any:
        self.beta_calls += 1
        return self._create(**kw)

    def _create(self, **kw: Any) -> Any:
        self.calls.append(kw)
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.raise_exc is not None:
            raise self.raise_exc
        text = self.reply(kw) if callable(self.reply) else self.reply
        return SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(**self.usage), stop_reason=self.stop_reason, model=self.model,
            _request_id="req_fake",
        )
