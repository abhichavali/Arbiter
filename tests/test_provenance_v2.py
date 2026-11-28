"""code_md5 is unchanged by round 2 (pinned value on the pre-round-2 tree); code_md5_v2 covers the wider set."""
from __future__ import annotations

import subprocess
import tarfile
import io
from pathlib import Path

import pytest

from cove.eval import provenance as pv

REPO = Path(__file__).resolve().parents[1]
BASE = "6ad5d6f"  # origin/overnight-bringup at the round-2 branch point
PINNED = "091f9b49365f80ddbb54b40de8c206af"  # tonight's require_code_md5 on that tree


def _export(rev: str, dest: Path) -> Path:
    try:
        data = subprocess.run(["git", "-C", str(REPO), "archive", rev], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git archive {rev} unavailable")
    tarfile.open(fileobj=io.BytesIO(data)).extractall(dest, filter="data")
    return dest


def test_old_field_bit_identical_on_base_tree(tmp_path):
    root = _export(BASE, tmp_path / "base")
    assert pv.code_md5(root) == PINNED
    assert pv.code_md5(root, pv.PATTERNS) == PINNED
    assert [f.relative_to(root).as_posix() for f in pv.code_files(root)] == \
        [f.relative_to(root).as_posix() for f in pv.code_files(root, pv.PATTERNS)]


def _copy_tree(dest: Path) -> Path:
    import shutil

    for f in pv.code_files(REPO, pv.PATTERNS_V2):
        t = dest / f.relative_to(REPO)
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, t)
    return dest


def test_v2_covers_extra_files_and_changes_with_them(tmp_path):
    root = _copy_tree(tmp_path / "head")
    names = {f.relative_to(root).as_posix() for f in pv.code_files(root, pv.PATTERNS_V2)}
    for f in ("cove/data/collect.py", "cove/data/tasks.py", "cove/data/label.py", "cove/data/branch.py",
              "cove/data/config.py", "cove/core/design.py", "cove/planner/planner.py", "configs/eval.yaml",
              "configs/round2/data.yaml", "configs/round2/eval.yaml"):
        assert f in names
    v1, v2 = pv.code_md5(root), pv.code_md5_v2(root)
    (root / "cove/data/label.py").write_text((root / "cove/data/label.py").read_text() + "\n# touched\n")
    assert pv.code_md5(root) == v1 and pv.code_md5_v2(root) != v2  # label code: only v2 sees it
    p = pv.provenance(root)
    assert p["code_md5"] == v1 and p["code_md5_v2"] == pv.code_md5_v2(root)


def test_require_v2(tmp_path):
    root = _copy_tree(tmp_path / "head")
    pv.require_v2(None, root)
    pv.require_v2(pv.code_md5_v2(root), root)
    with pytest.raises(SystemExit):
        pv.require_v2("0" * 32, root)
