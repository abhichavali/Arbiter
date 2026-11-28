"""make_episodes crosses tasks and disturbance kinds (the old rotation confounded them when K = T + 1)."""
from __future__ import annotations

import itertools

import pytest

from cove.eval.experiments import episode_cell


@pytest.mark.parametrize("T,K", [(4, 5), (4, 4), (1, 5), (4, 1), (3, 6), (5, 2)])
def test_every_block_covers_every_cell_once(T, K):
    for block in range(3):
        cells = [episode_cell(block * T * K + j, T, K) for j in range(T * K)]
        assert sorted(cells) == sorted(itertools.product(range(T), range(K)))


def test_tasks_rotate_and_is_deterministic():
    assert [episode_cell(i, 4, 5)[0] for i in range(8)] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert [episode_cell(i, 4, 5) for i in range(40)] == [episode_cell(i, 4, 5) for i in range(40)]


def test_old_rule_was_confounded():
    old = {(i % 4, (i + i // 4) % 5) for i in range(200)}
    assert len(old) == 4  # each task saw a single kind
    new = {episode_cell(i, 4, 5) for i in range(200)}
    assert len(new) == 20


def test_make_episodes_crosses(tmp_path):
    from eval_fixtures import FAST, copy_dataset
    from cove.eval.experiments import deep_merge, load_eval_config, make_env, make_episodes

    root = copy_dataset(tmp_path / "ds")
    over = deep_merge(FAST, {"data_root": root})
    env = make_env(load_eval_config(smoke=True, overrides=over), "mock", tmp_path / "out", log=lambda s: None)
    kinds = ["slip", "push", "tip", "move_target", "ee_bump"]
    eps = make_episodes(env, "test", n=4 * len(kinds) * 2, kinds=kinds)
    tasks = sorted({e.task for e in eps})
    cells = {(e.task, e.episode_id.rsplit("-", 1)[1]) for e in eps}
    assert len(cells) == len(tasks) * len(kinds)
