"""Small helpers around cove/data for the eval harness: tiny datasets for --smoke runs, label lookup."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Callable

import numpy as np

from cove.data.config import DataConfig, smoke
from cove.data.storage import Layout, iter_states
from cove.skills.library import SkillLibrary


def tiny_data_cfg(cfg: DataConfig, tasks: list[str] | None = None) -> DataConfig:
    """``data.config.smoke`` made even cheaper (single rollout, short follow-up, task-object pool)."""
    c = smoke(cfg)
    col = dataclasses.replace(c.collect, tasks=tasks or ["put_mug_in_bin"], num_envs=3, max_episode_steps=240,
                              record_every_ticks=6, episodes={"train": 1, "val": 1, "test": 1})
    br = dataclasses.replace(c.branch, rollouts=1, follow_up_horizon=20, max_pool=6)
    return dataclasses.replace(c, collect=col, branch=br)


def build_tiny_dataset(root: str | Path, backend: str, library: SkillLibrary, cfg: DataConfig,
                       states_per_split: int = 2, branch_envs: int = 24,
                       log: Callable[[str], None] = lambda s: None) -> dict[str, Any]:
    """collect -> branch a few states per split -> label. For smoke runs only (backend=mock locally)."""
    from cove.data.backends import make_sim
    from cove.data.branch import Brancher
    from cove.data.collect import Collector
    from cove.data.label import Labeler

    root = str(root)
    sim = make_sim(backend, cfg.collect.num_envs, cfg.collect.scene, cfg.collect.render_hw)
    Collector(sim, library, cfg, root, log=log).run()
    items = sorted(iter_states(root), key=lambda x: x[0].state_id)
    pick = []
    for split in ("train", "val", "test"):
        sp = [it for it in items if it[0].split == split]
        rng = np.random.default_rng(0)
        pick += [sp[i] for i in sorted(rng.permutation(len(sp))[:states_per_split])]
    bsim = make_sim(backend, branch_envs, cfg.collect.scene, cfg.collect.render_hw)
    Brancher(bsim, library, cfg, root, log=log).branch(pick)
    lab = Labeler(library, cfg, root).run(pick)
    return {"root": root, "states": [r.state_id for r, _ in pick], "labels": lab}


def labels_file(root: str | Path, split: str = "test", version: int | None = None) -> Path | None:
    lay = Layout(root)
    d = lay.p("labels")
    if not d.exists():
        return None
    if version is None:
        vs = sorted(int(p.name[1:]) for p in d.glob("v*") if p.name[1:].isdigit())
        if not vs:
            return None
        version = vs[-1]
    p = lay.labels_file(version, split)
    return p if p.exists() else None
