"""Code provenance for eval / collect results.

``code_md5()`` is one md5 over the files that decide closed-loop behaviour outside the Arbiter:
cove/skills/*.py, cove/envs/*.py, configs/skills.yaml, configs/data.yaml (sorted relative paths, each
path + bytes). ``git_head()`` is ``git rev-parse HEAD`` where a .git exists, else the REVISION file that
scripts/remote/sync.sh writes on the box.

``code_md5_v2()`` (round 2) is a SECOND md5 over ``PATTERNS + PATTERNS_V2_EXTRA``: additionally the data engine
(collect / tasks / label / branch / config), the shared episode design, the MockPlanner and the eval configs
(configs/eval.yaml, configs/round2/*.yaml). ``code_md5`` and ``require`` are unchanged (bit-identical values on
the pre-round-2 tree), so a pinned ``require_code_md5`` keeps working; ``require_code_md5_v2`` pins the wider set.
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PATTERNS = ("cove/skills/*.py", "cove/envs/*.py", "configs/skills.yaml", "configs/data.yaml")
PATTERNS_V2_EXTRA = ("cove/data/collect.py", "cove/data/tasks.py", "cove/data/label.py", "cove/data/branch.py",
                     "cove/data/config.py", "cove/core/design.py", "cove/planner/planner.py", "configs/eval.yaml",
                     "configs/round2/*.yaml")
PATTERNS_V2 = PATTERNS + PATTERNS_V2_EXTRA


def code_files(root: Path = REPO, patterns: tuple[str, ...] = PATTERNS) -> list[Path]:
    out: set[Path] = set()
    for p in patterns:
        out.update(x for x in root.glob(p) if x.is_file())
    return sorted(out, key=lambda x: x.relative_to(root).as_posix())


def code_md5(root: Path = REPO, patterns: tuple[str, ...] = PATTERNS) -> str:
    h = hashlib.md5()
    for f in code_files(root, patterns):
        h.update(f.relative_to(root).as_posix().encode() + b"\0")
        h.update(f.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def git_head(root: Path = REPO) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    rev = root / "REVISION"
    return rev.read_text().strip() if rev.exists() else None


def code_md5_v2(root: Path = REPO) -> str:
    return code_md5(root, PATTERNS_V2)


# Environments 2 and 3 (branch envs): one pin PER ENVIRONMENT = the round-two file set + that environment's configs.
ENV_CONFIG_DIRS = {"env2": "configs/env2/*.yaml", "env3": "configs/env3/*.yaml"}


def code_md5_env(env: str, root: Path = REPO) -> str:
    return code_md5(root, PATTERNS_V2 + (ENV_CONFIG_DIRS[env],))


def provenance(root: Path = REPO) -> dict:
    out = {"git_head": git_head(root), "code_md5": code_md5(root), "code_md5_files": list(PATTERNS),
           "code_md5_v2": code_md5_v2(root), "code_md5_v2_files": list(PATTERNS_V2)}
    for env in ENV_CONFIG_DIRS:
        if any(root.glob(ENV_CONFIG_DIRS[env])):
            out[f"code_md5_{env}"] = code_md5_env(env, root)
    return out


def require_env(env: str | None, expected: str | None, root: Path = REPO) -> None:
    """Same as ``require_v2`` for an environment pin (``code_md5_env``)."""
    if expected:
        if env not in ENV_CONFIG_DIRS:
            raise SystemExit(f"[provenance] REFUSING TO RUN: require_code_md5_env set but env id {env!r} unknown")
        got = code_md5_env(env, root)
        if got != expected:
            raise SystemExit(f"[provenance] REFUSING TO RUN: code md5 {env} {got} != required {expected}")


def require(expected: str | None, root: Path = REPO) -> None:
    """Refuse to run if ``expected`` is set and differs from the current code md5."""
    if expected:
        got = code_md5(root)
        if got != expected:
            raise SystemExit(f"[provenance] REFUSING TO RUN: code md5 {got} != required {expected} "
                             f"(files {PATTERNS}); the skills/envs code differs from the pre-declared tree")


def require_v2(expected: str | None, root: Path = REPO) -> None:
    """Same as ``require`` for ``code_md5_v2`` (skills/envs + data engine + planner + eval configs)."""
    if expected:
        got = code_md5_v2(root)
        if got != expected:
            raise SystemExit(f"[provenance] REFUSING TO RUN: code md5 v2 {got} != required {expected} "
                             f"(files {PATTERNS_V2})")


if __name__ == "__main__":
    import json

    print(json.dumps(provenance()))
