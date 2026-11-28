"""Round 2 option-set rule: upright(obj) is offered only where the task's success needs upright(obj)."""
from __future__ import annotations

import dataclasses

import pytest

from cove.data.config import load_config
from cove.data.tasks import make_planner, task_context
from cove.envs.scenes import get_scene
from cove.planner import PlanRequest
from cove.planner.candidates import vocab_from_scene
from cove.skills.defaults import default_library

TASKS = ("put_mug_in_bin", "stack_blocks", "mug_on_plate", "block_to_shelf")


def _cfg(policy):
    return dataclasses.replace(load_config(), upright_policy=policy)


def test_configs_select_policy():
    assert load_config("configs/data.yaml").upright_policy == "all"  # tonight's config: unchanged behaviour
    assert load_config("configs/round2/data.yaml").upright_policy == "orientable"


def test_env_var_selects_round2(monkeypatch):
    monkeypatch.setenv("COVE_DATA_CONFIG", "configs/round2/data.yaml")
    assert load_config().upright_policy == "orientable"


@pytest.mark.parametrize("task,obj,ok", [("mug_on_plate", "mug_0", True), ("put_mug_in_bin", "mug_0", True),
                                         ("stack_blocks", "block_0", False), ("stack_blocks", "block_1", False),
                                         ("block_to_shelf", "block_1", False),
                                         ("stack_blocks", "mug_0", False),  # a mug the task never mentions
                                         ("put_mug_in_bin", "mug_1", False), ("put_mug_in_bin", "block_0", False)])
def test_orientable(task, obj, ok):
    assert task_context(_cfg("orientable"), task).allows("upright", {"obj": obj}) is ok
    assert task_context(_cfg("orientable"), task).allows("grasp", {"obj": obj}) is True


@pytest.mark.parametrize("task,obj,needed", [("mug_on_plate", "mug_0", True), ("put_mug_in_bin", "mug_0", False),
                                             ("stack_blocks", "block_0", False), ("block_to_shelf", "block_1", False)])
def test_allows(task, obj, needed):
    assert task_context(_cfg("needed"), task).allows("upright", {"obj": obj}) is needed
    assert task_context(_cfg("all"), task).allows("upright", {"obj": obj}) is True
    for other in ("mug_1", "block_0", "block_1", "bowl_0"):  # never another object's upright, even on the plate task
        if other != obj:
            assert task_context(_cfg("needed"), task).allows("upright", {"obj": other}) is False
    assert task_context(_cfg("needed"), task).allows("grasp", {"obj": obj}) is True


def test_bad_policy_raises():
    with pytest.raises(ValueError):
        task_context(_cfg("sometimes"), "stack_blocks").allows("upright", {"obj": "block_0"})


@pytest.mark.parametrize("policy", ["needed", "orientable", "all"])
@pytest.mark.parametrize("task", TASKS)
def test_option_sets(policy, task):
    cfg = _cfg(policy)
    lib = default_library(True)
    scene = get_scene("counter")
    vocab = vocab_from_scene(scene.scene_info())
    ctx = task_context(cfg, task)
    ft = ctx.task.format({o.name: o.name for o in scene.objects})
    subgoals = [s.text for s in ft.subgoals]
    ups = set()
    for seed in range(12):
        planner, holder = make_planner(lib, ctx, ft.goal, subgoals, vocab, seed, target_options=40)
        for stage in range(len(subgoals)):
            holder[0] = stage
            os_ = planner.plan(PlanRequest(None, reason="periodic"))
            ups |= {o.params.get("obj") for o in os_.options if o.skill == "upright"}
    if policy == "needed":
        assert ups == ({"mug_0"} if task == "mug_on_plate" else set())
    elif policy == "orientable":
        assert ups == ({"mug_0"} if task in ("mug_on_plate", "put_mug_in_bin") else set())
    else:
        assert len(ups) >= 2  # fillers offer upright for several objects without the rule
