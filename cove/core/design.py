"""Episode designs shared by data collection (cove/data/collect.py) and evaluation (cove/eval/experiments.py)."""
from __future__ import annotations


def episode_cell(i: int, n_tasks: int, n_kinds: int) -> tuple[int, int]:
    """(task index, kind index) of episode ``i`` in the CROSSED design: every block of ``n_tasks * n_kinds``
    consecutive episodes covers each (task, kind) cell exactly once, and consecutive episodes rotate tasks.

    Replaces the eval rule ``kind = (i + i // T) % K``, which reduces to ``kind = i % T`` when K = T + 1
    (4 tasks, 5 kinds): every task always got the same disturbance and ee_bump never occurred (2026-11-28)."""
    if n_tasks < 1 or n_kinds < 1:
        raise ValueError("need at least one task and one kind")
    c = i % (n_tasks * n_kinds)
    t = c % n_tasks
    return t, (c // n_tasks + t) % n_kinds


def legacy_eval_cell(i: int, n_tasks: int, n_kinds: int) -> tuple[int, int]:
    """The pre-round-2 eval rotation (kept so old result files stay reproducible)."""
    return i % n_tasks, (i + i // n_tasks) % n_kinds
