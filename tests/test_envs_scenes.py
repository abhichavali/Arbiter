from __future__ import annotations

import pytest

from cove.core.predicates import validate
from cove.envs.mock import MockSim
from cove.envs.scenes import SCENES, fill, get_scene


@pytest.mark.parametrize("name", list(SCENES))
def test_scene_configs_consistent(name):
    cfg = get_scene(name)
    info = cfg.scene_info()
    assert len(set(info.names)) == len(info.names)
    assert all(lo < hi for lo, hi in zip(cfg.workspace_lo, cfg.workspace_hi))
    for t in cfg.tasks:
        for sg in t.subgoals:
            validate(sg.checkpoint, info)
            fill(sg.text, {n: n for n in info.names})  # every placeholder names an object
        fill(t.goal, {n: n for n in info.names})
    assert get_scene("kitchen_station").stub and not get_scene("counter").stub


def test_counter_has_required_content():
    cfg = get_scene("counter")
    cats = {o.category for o in cfg.objects}
    assert {"mug", "block", "bowl", "bin", "plate", "zone"} <= cats
    assert {t.name for t in cfg.tasks} >= {"put_mug_in_bin", "stack_blocks", "clear_counter"}


def test_task_text_formatting():
    sim = MockSim(1, seeds=[3])
    desc = sim.descriptions(0)
    t = sim.cfg.task("put_mug_in_bin").format(desc)
    assert t.goal == f"Put the {desc['mug_0']} in the bin." and "{" not in t.goal
    assert desc["mug_0"].endswith(" mug") and desc["bin_0"] == "bin"
    assert t.checkpoints == sim.cfg.task("put_mug_in_bin").checkpoints


def test_optional_objects_and_colors_vary():
    seen_present, seen_colors = set(), set()
    for seed in range(20):
        sim = MockSim(1, seeds=[seed])
        seen_present.add(bool(sim._s["present"][0, sim.scene_info().index("mug_1")]))
        seen_colors.add(sim.descriptions(0)["mug_0"])
    assert seen_present == {True, False} and len(seen_colors) > 1


@pytest.mark.parametrize("name", list(SCENES))
def test_isaac_adapter_reads_config(name):
    isaac_scene = pytest.importorskip("cove.envs.isaac_scene")
    cfg = get_scene(name)
    spec = isaac_scene.spec_from_config(cfg)
    assert spec.scene == name and spec.table_z == cfg.table_z
    assert spec.scene_info() == cfg.scene_info()
    if "bin_0" not in spec.names:  # envs 2/3 (pantry, kitchen) have no bin: tests/test_envs_new_scenes.py
        return
    bin_ = spec.objects[[o.name for o in spec.objects].index("bin_0")]
    assert bin_.resolved_shape() == "open_box" and len(bin_.pos) == 3 and bin_.color == cfg.spec("bin_0").color
    assert spec.randomization.min_obj_separation == cfg.randomization.min_obj_separation
