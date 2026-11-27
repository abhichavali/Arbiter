"""Shared CLI plumbing for ``python -m cove.data.{collect,branch,label,relabel,stats}``."""
from __future__ import annotations

import argparse
import importlib
import inspect
import sys
from pathlib import Path
from typing import Any

from cove.data.config import DataConfig, load_config, smoke
from cove.skills.library import SkillLibrary


def isaac_launched() -> bool:
    """True if this process started the Kit app (cove.envs.isaac imported and launched)."""
    mod = sys.modules.get("cove.envs.isaac")
    return bool(mod is not None and getattr(mod, "_APP_LAUNCHER", None) is not None)


def run_entry(main_fn: Any, *args: Any) -> None:
    """Run a CLI ``main`` and end the process. If an Isaac sim was built in this process, ALWAYS end
    through ``cove.envs.isaac.hard_exit`` (Kit's shutdown hangs on the box, DECISIONS #20), also on an
    exception (traceback printed and stdio flushed first). Exit code: main's int return, 0, or 1 on error."""
    import traceback

    code = 0
    try:
        r = main_fn(*args)
        code = r if isinstance(r, int) and not isinstance(r, bool) else 0
    except SystemExit as e:  # argparse / explicit sys.exit
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        code = 1
    if isaac_launched():
        from cove.envs.isaac import hard_exit

        hard_exit(code)
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(code)


def base_parser(desc: str, sim: bool = True) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--root", required=True, help="dataset root directory")
    ap.add_argument("--config", default=None, help="configs/data.yaml (default)")
    ap.add_argument("--smoke", action="store_true", help="tiny settings for a quick end-to-end check")
    ap.add_argument("--library", default=None, help="module:function returning a SkillLibrary "
                                                    "(default: config 'library')")
    ap.add_argument("--level", default=None, choices=("coarse", "mid", "fine"),
                    help="skill abstraction level (default: config 'level')")
    if sim:
        ap.add_argument("--backend", choices=("mock", "isaac"), default="mock")
        ap.add_argument("--num-envs", type=int, default=None)
    return ap


def load_library(spec: str, privileged: bool = True) -> SkillLibrary:
    mod_name, _, fn_name = spec.partition(":")
    if Path("tests").is_dir() and "tests" not in sys.path:
        sys.path.append("tests")  # allows --library data_fixtures:make_library in smoke runs
    fn = getattr(importlib.import_module(mod_name), fn_name or "default_library")
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    return fn(privileged=privileged) if "privileged" in params else fn()


def load_cfg(args: argparse.Namespace) -> DataConfig:
    cfg = load_config(args.config)
    if getattr(args, "level", None):
        from cove.data.config import apply_level
        cfg = apply_level(cfg, args.level)
    if args.smoke:
        cfg = smoke(cfg)
    if getattr(args, "num_envs", None):
        import dataclasses
        cfg = dataclasses.replace(cfg, collect=dataclasses.replace(cfg.collect, num_envs=args.num_envs))
    return cfg


def setup(args: argparse.Namespace, sim: bool = True, cameras: bool = True) -> tuple[DataConfig, Any, SkillLibrary]:
    """``cameras=False`` (branch/relabel never render) builds IsaacSim without cameras; MockSim ignores it."""
    from cove.data.backends import make_sim

    cfg = load_cfg(args)
    lib = load_library(args.library or cfg.library, cfg.privileged_skills)
    kw = {"cameras": False} if (args.backend == "isaac" and not cameras) else {}
    s = make_sim(args.backend, cfg.collect.num_envs, cfg.collect.scene, cfg.collect.render_hw, **kw) if sim else None
    return cfg, s, lib
