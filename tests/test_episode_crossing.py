"""Crossed task x disturbance design for eval (make_episodes) and data collection (episode_specs).

The old eval rotation confounded task and kind when K = T + 1 (4 tasks, 5 kinds: task t always got kind t and
ee_bump never occurred)."""
from __future__ import annotations

import collections
import dataclasses
import itertools

import pytest

from cove.core.design import episode_cell, legacy_eval_cell


@pytest.mark.parametrize("T,K", [(4, 5), (4, 6), (4, 4), (1, 5), (4, 1), (3, 6), (5, 2)])
def test_every_block_covers_every_cell_once(T, K):
    for block in range(3):
        cells = [episode_cell(block * T * K + j, T, K) for j in range(T * K)]
        assert sorted(cells) == sorted(itertools.product(range(T), range(K)))


def test_tasks_rotate_and_is_deterministic():
    assert [episode_cell(i, 4, 5)[0] for i in range(8)] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert [episode_cell(i, 4, 5) for i in range(40)] == [episode_cell(i, 4, 5) for i in range(40)]


def test_legacy_rule_was_confounded():
    assert len({legacy_eval_cell(i, 4, 5) for i in range(200)}) == 4  # each task saw a single kind
    assert len({episode_cell(i, 4, 5) for i in range(200)}) == 20


@pytest.fixture(scope="module")
def eval_env(tmp_path_factory):
    from eval_fixtures import FAST, copy_dataset
    from cove.eval.experiments import deep_merge, load_eval_config, make_env

    d = tmp_path_factory.mktemp("cross")
    root = copy_dataset(d / "ds")
    over = deep_merge(FAST, {"data_root": root, "tasks": ["put_mug_in_bin", "stack_blocks", "mug_on_plate",
                                                          "block_to_shelf"]})
    return make_env(load_eval_config("configs/round2/eval.yaml", smoke=True, overrides=over), "mock", d / "out",
                    log=lambda s: None)


KINDS = ["slip", "push", "tip", "move_target", "ee_bump"]


def test_eval_config_selects_crossed(eval_env):
    from cove.eval.experiments import load_eval_config

    assert eval_env.cfg["episode_design"] == "crossed"
    assert eval_env.cfg["data_config"] == "configs/round2/data.yaml"
    assert eval_env.data_cfg.upright_policy == "orientable" and eval_env.data_cfg.collect.design == "crossed"
    assert "episode_design" not in load_eval_config()  # tonight's configs/eval.yaml: legacy rotation
    r2 = load_eval_config("configs/round2/eval.yaml")
    assert r2["episodes"]["test"] % 20 == 0 and r2["episodes"]["test_heldout_layout"] % 20 == 0


def test_make_episodes_crossed_counts_equal(eval_env):
    from cove.eval.experiments import make_episodes

    eps = make_episodes(eval_env, "test", n=200, kinds=KINDS)
    tasks = sorted({e.task for e in eps})
    cnt = collections.Counter((e.task, e.episode_id.rsplit("-", 1)[1]) for e in eps)
    assert len(tasks) == 4
    assert set(cnt) == set(itertools.product(tasks, KINDS))  # all 20 cells, ee_bump included
    assert set(cnt.values()) == {10}  # 200 episodes = 10 per cell


def test_make_episodes_legacy_is_code_default(eval_env):
    from cove.eval.experiments import make_episodes

    env = dataclasses.replace(eval_env, cfg={k: v for k, v in eval_env.cfg.items() if k != "episode_design"})
    eps = make_episodes(env, "test", n=40, kinds=KINDS)
    tasks = sorted({e.task for e in eps})
    cells = {(e.task, e.episode_id.rsplit("-", 1)[1]) for e in eps}
    assert len(tasks) == 4
    assert len(cells) == 4 and not any(k == "ee_bump" for _, k in cells)  # the old confounded rotation


def test_collect_crossed_counts_equal():
    from cove.data.collect import episode_specs
    from cove.data.config import load_config

    assert load_config("configs/data.yaml").collect.design == "random"  # tonight's config unchanged
    cfg = load_config("configs/round2/data.yaml")
    assert cfg.collect.design == "crossed" and cfg.collect.crossed_none
    assert all(v % 24 == 0 for v in cfg.collect.episodes.values())
    T = len([t for t in cfg.collect.tasks if t in cfg.plans])
    K = 1 + len(cfg.collect.disturb_kinds)
    n = 3 * T * K
    cfg = dataclasses.replace(cfg, collect=dataclasses.replace(cfg.collect, episodes={"train": n, "val": T * K,
                                                                                       "test": T * K},
                                                               heldout_layout_episodes=0))
    sp = episode_specs(cfg)
    for split, m in (("train", 3), ("val", 1), ("test", 1)):
        cnt = collections.Counter((s.task, s.kind) for s in sp if s.split == split)
        assert len(cnt) == T * K and set(cnt.values()) == {m}
        assert {k for _, k in cnt} == {"none", *cfg.collect.disturb_kinds}  # ee_bump included


def test_collect_random_design_unchanged():
    from cove.data.collect import episode_specs
    from cove.data.config import load_config

    cfg = load_config("configs/data.yaml")
    tasks = [t for t in cfg.collect.tasks if t in cfg.plans]
    assert all(s.kind is None and s.task == tasks[s.seed % len(tasks)] for s in episode_specs(cfg))


def test_round2_counts_exactly_balanced():
    from cove.data.collect import episode_specs
    from cove.data.config import load_config

    cfg = load_config("configs/round2/data.yaml")
    sp = episode_specs(cfg)
    kinds = {"none", *cfg.collect.disturb_kinds}
    for split, m in (("train", 6), ("val", 1), ("test", 1)):
        cnt = collections.Counter((s.task, s.kind) for s in sp if s.split == split)
        assert len(cnt) == 24 and set(cnt.values()) == {m} and {k for _, k in cnt} == kinds
