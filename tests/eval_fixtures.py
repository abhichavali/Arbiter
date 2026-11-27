"""Shared, process-cached fixtures for tests/test_eval_*.py and tests/test_coevolve_*.py (MockSim only)."""
from __future__ import annotations

import atexit
import functools
import os
import shutil
import tempfile
from pathlib import Path

try:  # tiny CPU models: many OpenMP threads only add contention (esp. under pytest-xdist)
    import torch

    torch.set_num_threads(int(os.environ.get("COVE_TEST_TORCH_THREADS", "2")))
except ImportError:  # pragma: no cover
    pass

from cove.data.config import load_config
from cove.eval.data_utils import build_tiny_dataset, tiny_data_cfg
from cove.skills.defaults import default_library


@functools.lru_cache(maxsize=1)
def tiny_dataset() -> str:
    """collect -> branch -> label a handful of states with the default (mid) library. Built once per process."""
    root = Path(tempfile.mkdtemp(prefix="cove_eval_ds_"))
    atexit.register(shutil.rmtree, root, True)
    build_tiny_dataset(root / "ds", "mock", default_library(True), tiny_data_cfg(load_config()))
    return str(root / "ds")


def copy_dataset(dst: Path) -> str:
    shutil.copytree(tiny_dataset(), dst)
    return str(dst)


# Overrides that keep every experiment to a few seconds on CPU.
FAST = {
    "num_envs": 1, "branch_envs": 12, "render_hw": [32, 40], "n_boot": 50,
    "episodes": {"test": 1, "test_heldout_layout": 1}, "tasks": ["put_mug_in_bin"],
    "loop": {"max_steps": 120, "target_options": 12, "decompose_max": 1, "planner_latency_steps": 0},
    "methods": {"greedy_foresight": {"kind": "greedy_foresight", "rollouts": 1, "horizon_steps": 20, "every_ticks": 8},
                "oracle": {"kind": "oracle", "rollouts": 1, "horizon_steps": 40, "follow_up_horizon": 10,
                           "every_ticks": 10}},
    "decomposer": {"rollouts": 1, "follow_up_horizon": 10},
    "experiments": {
        "fidelity": {"episodes": 1, "horizon": 10},
        "disturbance_recovery": {"methods": ["cove_arbiter", "greedy_foresight", "random"]},
        "contingency_ablation": {"modes": ["free", "progress_only"]},
        "generalization": {"corruption_kinds": ["noise"], "severities": [3], "offline_methods": ["cove_arbiter"],
                           "closed_loop_corruption": None},
        "calibration": {"methods": ["cove_arbiter", "cnn"]},
        "scaling": {"sizes": {"s5": ["reach_above", "grasp", "place_in", "retreat_and_hold", "escalate_replan"]}},
        "seam_gap": {"n_starts": 1, "tasks": ["put_mug_in_bin"], "max_steps_per_task": 1},
        "latency": {"rates_hz": [8]},
        "abstraction": {"methods": ["cove_arbiter"], "smoke_train_steps": 2},
    },
}
