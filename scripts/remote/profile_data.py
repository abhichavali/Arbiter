"""Profile the data engine on Isaac (REMOTE ONLY). One stage per process (camera flag is per process).

    $COVE_PY scripts/remote/profile_data.py --stage collect --root /workspace/data/prof --num-envs 16 --episodes 16
    $COVE_PY scripts/remote/profile_data.py --stage branch  --root /workspace/data/prof --num-envs 512 --max-states 32
"""
from __future__ import annotations

import argparse
import cProfile
import dataclasses
import io
import json
import pstats
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("collect", "branch"), required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--max-states", type=int, default=32)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set-branch", default="{}", help="json overrides of BranchConfig")
    ap.add_argument("--set-collect", default="{}", help="json overrides of CollectConfig")
    ap.add_argument("--top", type=int, default=45)
    ap.add_argument("--no-profile", action="store_true")
    a = ap.parse_args()
    from cove.data.backends import make_sim
    from cove.data.cli import load_library
    from cove.data.config import load_config

    cfg = load_config(a.config)
    cfg = dataclasses.replace(cfg, collect=dataclasses.replace(cfg.collect, num_envs=a.num_envs,
                                                               **json.loads(a.set_collect)),
                              branch=dataclasses.replace(cfg.branch, **json.loads(a.set_branch)))
    lib = load_library(cfg.library, cfg.privileged_skills)
    t0 = time.perf_counter()
    if a.stage == "collect":
        sim = make_sim("isaac", a.num_envs, cfg.collect.scene, cfg.collect.render_hw)
    else:
        sim = make_sim("isaac", a.num_envs, cfg.collect.scene, None, cameras=False)
    print(f"[prof] sim built in {time.perf_counter() - t0:.1f}s", flush=True)
    pr = cProfile.Profile()
    t0 = time.perf_counter()
    if not a.no_profile:
        pr.enable()
    if a.stage == "collect":
        from cove.data.collect import Collector, episode_specs

        specs = [s for s in episode_specs(cfg) if s.split == "train"][: a.episodes]
        out = Collector(sim, lib, cfg, a.root).run(specs)
    else:
        from cove.data.branch import Brancher
        from cove.data.storage import iter_states

        items = list(iter_states(a.root))[: a.max_states]
        out = Brancher(sim, lib, cfg, a.root).branch(items)
    pr.disable()
    wall = time.perf_counter() - t0
    print(json.dumps({"stage": a.stage, "wall_s": wall, **{k: v for k, v in out.items() if not isinstance(v, dict)}},
                     default=str), flush=True)
    if not a.no_profile:
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(a.top)
        print(s.getvalue())
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(a.top)
        print(s.getvalue(), flush=True)
    return 0


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
    sys.exit(0)
