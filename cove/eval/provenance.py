"""Code provenance for eval / collect results.

``code_md5()`` is one md5 over the files that decide closed-loop behaviour outside the Arbiter:
cove/skills/*.py, cove/envs/*.py, configs/skills.yaml, configs/data.yaml (sorted relative paths, each
path + bytes). ``git_head()`` is ``git rev-parse HEAD`` where a .git exists, else the REVISION file that
scripts/remote/sync.sh writes on the box.
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PATTERNS = ("cove/skills/*.py", "cove/envs/*.py", "configs/skills.yaml", "configs/data.yaml")


def code_files(root: Path = REPO) -> list[Path]:
    out: set[Path] = set()
    for p in PATTERNS:
        out.update(x for x in root.glob(p) if x.is_file())
    return sorted(out, key=lambda x: x.relative_to(root).as_posix())


def code_md5(root: Path = REPO) -> str:
    h = hashlib.md5()
    for f in code_files(root):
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


def provenance(root: Path = REPO) -> dict:
    return {"git_head": git_head(root), "code_md5": code_md5(root), "code_md5_files": list(PATTERNS)}


def require(expected: str | None, root: Path = REPO) -> None:
    """Refuse to run if ``expected`` is set and differs from the current code md5."""
    if expected:
        got = code_md5(root)
        if got != expected:
            raise SystemExit(f"[provenance] REFUSING TO RUN: code md5 {got} != required {expected} "
                             f"(files {PATTERNS}); the skills/envs code differs from the pre-declared tree")


if __name__ == "__main__":
    import json

    print(json.dumps(provenance()))
