"""CLI: ``python -m cove.eval.run --exp <name|id|all> --backend mock|isaac [--smoke] [--out DIR]``.

Experiments: fidelity (0), disturbance_recovery (1), contingency_ablation (2), generalization (3),
calibration (4), scaling (5), seam_gap (6), latency (7), abstraction (8); comma lists allowed.
``--level coarse|mid|fine`` runs any experiment on that skill-abstraction level (cove.skills.levels). Offline experiments
(3, 4) read ``--data-root`` (labels/v*/test.jsonl). With ``--smoke`` and no data root a tiny dataset
is built under ``<out>/smoke_data`` first. backend=mock results are stamped NOT A FINDING.

Examples::

    python -m cove.eval.run --exp all --backend mock --smoke --out /tmp/eval_smoke
    python -m cove.eval.run --exp disturbance_recovery --backend isaac --data-root /persist/data/v1 \
        --set methods.cove_arbiter.checkpoint=/persist/runs/arbiter/lora_r16_v1/final --out /persist/eval/m5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import yaml

from .experiments import RUNNERS, load_eval_config, make_env, resolve

OFFLINE = {"generalization", "calibration"}


def parse_set(items: Sequence[str]) -> dict[str, Any]:
    """``a.b.c=value`` (value parsed as YAML) -> nested dict."""
    out: dict[str, Any] = {}
    for it in items:
        k, _, v = it.partition("=")
        cur = out
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(v)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--backend", choices=("mock", "isaac"), default="mock")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--planner", choices=("mock", "sonnet", "sonnet_stage", "ember_stage"), default=None)
    ap.add_argument("--level", default=None, help="skill abstraction level (coarse|mid|fine; default mid)")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. loop.max_steps=600")
    ap.add_argument("--sweep", default=None, help="configs/sweeps/<gate>.yaml: tune on VALIDATION, then one test run")
    a = ap.parse_args(argv)
    over = parse_set(a.set)
    if a.data_root:
        over["data_root"] = a.data_root
    if a.planner:
        over["planner"] = a.planner
    if a.level:
        over["level"] = a.level
    cfg = load_eval_config(a.config, a.smoke, over)
    from .provenance import require, require_v2

    # pre-declared n=200 test block (test seeds offset >= 100): refuse unless the skills/envs code md5 is pinned + equal
    if a.backend == "isaac" and cfg.get("eval_split", "test") == "test" and int(cfg.get("episode_offset", 0) or 0) >= 100:
        if not cfg.get("require_code_md5"):
            raise SystemExit("[provenance] REFUSING TO RUN: test block offset>=100 needs --set require_code_md5=<md5> "
                             "(see runs/eval/test200/PREDECLARED_TEST200.json)")
    # envs 2/3: ANY test-split run on Isaac (every offset) needs the environment pin (no test episode before the go)
    if a.backend == "isaac" and cfg.get("env_id") and cfg.get("eval_split", "test") == "test":
        if not cfg.get("require_code_md5_env"):
            raise SystemExit(f"[provenance] REFUSING TO RUN: {cfg.get('env_id')} test split needs "
                             "--set require_code_md5_env=<md5> (pre-declared test only)")
    require(cfg.get("require_code_md5"))
    require_v2(cfg.get("require_code_md5_v2"))  # round 2: also pins data engine / planner / eval configs
    from .provenance import require_env

    require_env(cfg.get("env_id"), cfg.get("require_code_md5_env"))  # envs 2/3: per-environment pin
    exps = resolve(a.exp)
    lvl = f"_{a.level}" if a.level else ""
    out = Path(a.out or f"runs/eval/{a.backend}{lvl}{'_smoke' if a.smoke else ''}/{time.strftime('%Y%m%d_%H%M%S')}")
    env = make_env(cfg, a.backend, out)
    if a.backend == "mock":
        print("[eval] backend=mock: outputs are pipeline checks only and are stamped NOT A FINDING.")
    if a.smoke and not cfg.get("data_root") and (OFFLINE & set(exps) or a.sweep):
        from .data_utils import build_tiny_dataset, tiny_data_cfg

        root = out / "smoke_data"
        if not (root / "labels").exists():
            print(f"[eval] building a tiny labeled dataset in {root} (smoke)")
            build_tiny_dataset(root, a.backend, env.library, tiny_data_cfg(env.data_cfg, cfg.get("tasks")[:1]))
        env.cfg["data_root"] = str(root)
    if a.sweep:
        from .experiments import make_env as _mk
        from .sweep import run_sweep

        p = run_sweep(a.sweep, env.cfg, a.backend, out, _mk, RUNNERS)
        print(json.dumps({"sweep": str(p), "out": str(out)}))
        return 0
    paths = []
    for e in exps:
        t0 = time.perf_counter()
        paths.append(str(RUNNERS[e](env)))
        print(f"[eval] {e} done in {time.perf_counter() - t0:.1f}s")
    print(json.dumps({"results": paths, "out": str(out)}))
    return 0


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
