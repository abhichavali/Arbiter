"""Round 2 record-only fields on fired disturbances: condition_met / fired_at_deadline (firing rule unchanged)."""
from types import SimpleNamespace

import numpy as np

import cove.eval.loop as L
from cove.core.types import Disturbance
from cove.eval.loop import DisturbanceEvent


class _Sim:
    def __init__(self):
        self.fired = []

    def disturb(self, d, envs):
        self.fired.append(d.kind)

    def state(self):
        return None

    def scene_info(self):
        return None


def _env(events, trigger_at=None):
    ctx = SimpleNamespace(progress=lambda sub, scene: np.zeros(1))
    return SimpleNamespace(events=events, trigger_at=dict(trigger_at or {}), ctx=ctx, disturb=[])


def test_record_fields(monkeypatch):
    monkeypatch.setattr(L, "select", lambda st, ids: st)
    sim = _Sim()
    slip = DisturbanceEvent(Disturbance("slip", "mug_0", 1.0), when="holding(mug_0)", after=20, deadline=450)
    push = DisturbanceEvent(Disturbance("push", "mug_0", 1.0), at_step=50)
    # slip triggered by its condition (trigger set to t), push at its step
    env = _env([slip, push], {0: 100})
    assert L._fire_disturbances(sim, env, 0, 100, None)
    assert L._fire_disturbances(sim, env, 0, 50, None)
    rec = {d["kind"]: d for d in env.disturb}
    assert rec["slip"]["condition_met"] and not rec["slip"]["fired_at_deadline"]
    assert rec["push"]["condition_met"] and not rec["push"]["fired_at_deadline"]
    # slip never triggered: fires at its deadline without the condition
    env2 = _env([slip])
    assert L._fire_disturbances(sim, env2, 0, 450, None)
    d = env2.disturb[0]
    assert d["kind"] == "slip" and not d["condition_met"] and d["fired_at_deadline"]
    # nothing fires before the deadline without a trigger
    env3 = _env([slip])
    assert not L._fire_disturbances(sim, env3, 0, 449, None) and env3.disturb == []


def test_orientable_task_objects():
    ctx = SimpleNamespace(orientable_objects=frozenset({"mug_0", "mug_1"}),
                          checkpoints=["holding(mug_0) & ~tipped(mug_0)", "on(mug_0,plate_0) & ~holding(any)"])
    assert L._orientable_task_objects(ctx) == ["mug_0"]
    assert L._orientable_task_objects(SimpleNamespace(orientable_objects=frozenset({"mug_0"}),
                                                      checkpoints=["holding(block_0)"])) == []
    assert L._orientable_task_objects(SimpleNamespace(checkpoints=["holding(mug_0)"])) == []
