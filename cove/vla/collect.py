"""Collect closed-loop demonstrations for the VLA baselines on TRAIN-split seeds.

The demonstrator is any method of the eval config run through the unchanged eval loop (cove.eval.loop.run_episodes),
e.g. the r2b Arbiter stack served by cove.eval.arbiter_server with the MockPlanner and the TRACKED (privileged)
planner stage: privileged information may be used to GENERATE demos; the baseline never sees it at run time.
Episodes come from cove.eval.experiments.make_episodes with ``eval_split=train`` (seed base train + 100000 +
episode_offset; the seed guard refuses val/test seeds), crossed design over the kinds given (``none`` included).
Resumable per batch (a batch whose outcomes file exists is skipped).

    $COVE_PY -m cove.vla.collect --config configs/round2/eval_upright_trained.yaml --out /workspace/data/vla/demos \
        --method cove_arbiter --n 1200 --offset 10000 --set methods.cove_arbiter.remote=127.0.0.1:6201 ...
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

from cove.core.io import to_jsonable
from cove.data.backends import descriptions
from cove.data.tasks import task_context
from cove.eval.experiments import load_eval_config, make_env, make_episodes
from cove.eval.loop import run_episodes
from cove.eval.methods import build_method
from cove.eval.run import parse_set

from .demo_record import DemoSim

KINDS = ["none", "slip", "push", "tip", "move_target", "ee_bump"]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--backend", default="isaac", choices=("mock", "isaac"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="cove_arbiter")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--offset", type=int, default=10000)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--img-every", type=int, default=1)
    ap.add_argument("--failure-images", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args(argv)
    over = parse_set(a.set)
    over.update(eval_split="train", episode_offset=a.offset)
    cfg = load_eval_config(a.config, a.smoke, over)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = make_env(cfg, a.backend, out / f"_eval_off{a.offset}")
    kinds = [k for k in a.kinds.split(",") if k]
    eps = make_episodes(env, "test", n=a.n, kinds=kinds)
    assert all(100_000 <= e.seed < 1_000_000 for e in eps), "demo seeds must be TRAIN-range seeds"
    lc = env.loop_cfg()
    spec = dict(env.cfg["methods"][a.method])
    m = build_method(a.method, spec, env.bc, lc)
    sim = DemoSim(env.sim, img_every=a.img_every)
    meta: dict[str, dict] = {}
    orig = m.make_arbiter

    def make(e, ep):
        ctx = task_context(env.data_cfg, ep.task, sim.scene_info().scene)
        meta[ep.episode_id] = {"instruction": ctx.task.format(descriptions(sim, e)).goal,
                               "demonstrator": a.method, "demonstrator_spec": spec,
                               "planner": env.cfg.get("planner"),
                               "planner_stage": (env.cfg.get("loop") or {}).get("planner_stage")}
        return orig(e, ep)

    import dataclasses

    m = dataclasses.replace(m, make_arbiter=make)
    B = env.sim.num_envs
    step = B - 1 if a.backend == "isaac" and B > 1 else B
    (out / f"collect_config_off{a.offset}.json").write_text(json.dumps(to_jsonable({"argv": list(argv or []), "cfg": cfg,
                                                                     "n": a.n, "offset": a.offset, "kinds": kinds,
                                                                     "loop": dataclasses.asdict(lc)}), default=str))
    t_all = time.perf_counter()
    for bi, i in enumerate(range(0, len(eps), step)):
        f = out / "outcomes" / f"eps{a.offset + i:06d}.jsonl"
        if f.exists():
            continue
        chunk = eps[i:i + step]
        t0 = time.perf_counter()
        res = run_episodes(sim, env.library, chunk, m, lc, env.data_cfg, None, log=print)
        sim.write(out / "episodes", res, meta, images_for_failures=a.failure_images)
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "w") as fh:
            for r in res:
                fh.write(json.dumps(to_jsonable(r.outcome), default=str) + "\n")
        ok = sum(r.outcome["success"] for r in res)
        print(f"[collect] batch {bi} eps {i}..{i + len(chunk) - 1}: {ok}/{len(res)} success, "
              f"{time.perf_counter() - t0:.0f}s (total {time.perf_counter() - t_all:.0f}s)", flush=True)
    print("[collect] DONE", flush=True)
    return 0


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
