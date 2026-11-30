"""Environments 2 (pantry) and 3 (kitchen), branch envs: scene/task/config consistency and the env-1 regression."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from cove.core.predicates import object_names, validate
from cove.data.config import load_config
from cove.envs.mock import MockSim
from cove.envs.scenes import COUNTER, SCENES, get_scene
from cove.envs.scenes_extra import ENV_IDS, EXTRA_SCENES, StyledSceneConfig
from cove.skills.scripted import HOLLOW_CATEGORIES

REPO = Path(__file__).resolve().parents[1]
NEW = list(EXTRA_SCENES)


def _fp_module():
    spec = importlib.util.spec_from_file_location("env1_fp", REPO / "scripts" / "envs" / "env1_fingerprint.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_env1_mock_fingerprint_unchanged(tmp_path):
    """Env-1 ('counter') reset states, frames, 30-step rollouts, layouts, specs, round-two configs and the val60 /
    test200 episode lists equal the round-two tree's (fixture made on round2 55ea33b before any envs change)."""
    fp = _fp_module()
    out, arrays = {}, {}
    fp.static_part(out, arrays)
    fp.episodes_part(out, "mock")
    fp.sim_part(out, arrays, "mock")
    ref = json.loads((REPO / "tests" / "fixtures" / "env1_fingerprint_mock_r2_55ea33b.json").read_text())
    for k in ("scene_config_repr", "isaac_spec_repr", "layouts", "data_configs", "episodes", "sim", "descriptions"):
        assert out[k] == ref[k], k


@pytest.mark.parametrize("name", NEW)
def test_registered_and_styled(name):
    sc = get_scene(name)
    assert isinstance(sc, StyledSceneConfig) and name in SCENES and not sc.stub
    assert ENV_IDS[sc.env_id] == name
    assert not isinstance(COUNTER, StyledSceneConfig)


@pytest.mark.parametrize("name", NEW)
def test_catalog_respects_skill_constraints(name):
    import re

    sc = get_scene(name)
    goal_objs = {m for t in sc.tasks for c in t.checkpoints for m in re.findall(r"holding\((\w+)\)", c)} - {"any"}
    assert len(goal_objs) == 4
    for o in sc.objects:
        if o.name in goal_objs:  # objects a task must pick up (distractors like the 7.5 cm bowl are exempt, as in env 1)
            assert min(o.size[0], o.size[1]) <= 0.066 + 1e-9, o.name  # Franka hand: 8 cm open, mug = 7 cm limit
        if o.graspable and not o.static:
            assert o.category not in HOLLOW_CATEGORIES, o.name  # a hollow graspable breaks stack_on / place_in
        lo, hi = np.array(sc.workspace_lo), np.array(sc.workspace_hi)
        if o.static:
            assert (lo[:2] <= np.array(o.pos[:2])).all() and (np.array(o.pos[:2]) <= hi[:2]).all(), o.name
    names = {o.name for o in sc.objects}
    for d in sc.style.decor:
        if d.parent:
            assert d.parent in names and sc.spec(d.parent).static, d.name


@pytest.mark.parametrize("env", list(ENV_IDS))
def test_generated_configs_up_to_date_and_recipe(env):
    spec = importlib.util.spec_from_file_location("mk", REPO / "scripts" / "envs" / "make_env_configs.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    for p, txt in mk.generate().items():
        assert p.read_text() == txt, f"{p} is stale: run scripts/envs/make_env_configs.py"
    r2 = load_config("configs/round2/data_upright_trained.yaml")
    r2b = load_config("configs/round2/data_baseline_scoring.yaml")
    d = load_config(f"configs/{env}/data.yaml")
    b = load_config(f"configs/{env}/data_baseline_scoring.yaml")
    assert d.collect.scene == ENV_IDS[env] == b.collect.scene
    assert d.branch == r2.branch and d.label == r2.label and d.library == r2.library  # v2 recipe, round-2 library
    assert b.branch == r2b.branch and b.label == r2b.label and b.label.escalate_q is None  # baseline scoring
    assert d.upright_policy == r2.upright_policy == "orientable"
    assert d.collect.episodes.get("test", 0) == 0  # no test-split collection before the go


def test_seed_ranges_disjoint_between_environments():
    ranges = []
    for p in ("configs/round2/data_upright_trained.yaml", "configs/env2/data.yaml", "configs/env3/data.yaml"):
        c = load_config(p).collect
        b = sorted([*c.seed_base.values(), c.heldout_seed_base])
        ranges.append((b[0], b[-1] + 1_000_000))
        assert b == [b[0] + k * 1_000_000 for k in range(4)]  # env 1's scheme: bases 1e6 apart
    ranges.sort()
    assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))


@pytest.mark.parametrize("env", list(ENV_IDS))
def test_tasks_plans_and_option_rule(env):
    from cove.data.tasks import task_context

    d = load_config(f"configs/{env}/data.yaml")
    sc = get_scene(d.collect.scene)
    info = sc.scene_info()
    assert [t.name for t in sc.tasks] == d.collect.tasks
    for t in sc.tasks:
        for cp in t.checkpoints:
            validate(cp, info)
        ctx = task_context(d, t.name)
        steps = ctx.plan + ctx.recovery
        assert all(v in info.names for _, p in steps for v in p.values())
        final, fp = ctx.plan[-1]
        dest = fp.get("dest") or fp.get("base")
        assert dest in object_names(t.success)
        # place_in into a container: the skill lowers INTO hollow categories, onto anything else
        ups = [p["obj"] for s, p in ctx.recovery if s == "upright"]
        for o in ups:
            assert ctx.allows("upright", {"obj": o}), (t.name, o)  # orientable goal objects get upright


@pytest.mark.parametrize("name", NEW)
def test_mock_runs_new_scene(name):
    sim = MockSim(3, scene=name, seeds=[0, 1, 2])
    st = sim.state()
    assert st.obj_pos.shape == (3, len(sim.scene_info().objects), 3)
    sim.step(np.zeros((3, 7)))
    fr = sim.render()
    assert fr.head_left.shape[0] == 3 and fr.head_left.dtype == np.uint8


@pytest.mark.parametrize("name", NEW)
def test_isaac_spec_styled_only_for_new_scenes(name):
    isaac_scene = pytest.importorskip("cove.envs.isaac_scene")
    sp = isaac_scene.spec_from_config(get_scene(name))
    assert isinstance(sp, isaac_scene.StyledIsaacSceneSpec) and sp.decor
    assert sp.scene_info() == get_scene(name).scene_info()
    base = isaac_scene.spec_from_config(COUNTER)
    assert type(base) is isaac_scene.IsaacSceneSpec
    paths = isaac_scene.shader_paths(sp, 0)
    assert len(paths["counter"]) == 1  # styled: cabinet keeps its own colour


def test_provenance_env_pins():
    from cove.eval.provenance import code_md5_env, code_md5_v2, provenance

    p = provenance()
    assert p["code_md5_env2"] == code_md5_env("env2") != code_md5_env("env3") == p["code_md5_env3"]
    assert p["code_md5_v2"] == code_md5_v2()
