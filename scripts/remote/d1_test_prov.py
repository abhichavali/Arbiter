"""Arbiter provenance for one d1-test arm (REMOTE; run with the arm's SERVER python, no secrets read or written).

    python scripts/remote/d1_test_prov.py --arm d1_lora_b12 --model d1_lora --config configs/d1/arbiter_d1_b12.yaml \
        [--checkpoint DIR] [--out FILE]

Prints / writes one JSON: the arbiter code md5 (cat of cove/arbiter/*.py, cove/eval/arbiter_server.py,
cove/eval/methods.py and the arm's arbiter config, sorted, same idea as round two's pin), the config md5, the base
model repo + pinned revision and whether that snapshot is in the local HF cache (and its resolved commit), the
adapter.safetensors / temperatures.json md5 (+ temperatures), the eval-tree REVISION, code_md5 / code_md5_v2, the
server venv's package versions and the GPU / driver. Used by scripts/remote/d1_test.sh (stage pins, and before
every block); the test refuses a block whose code/adapter md5 differs from the FINAL pre-declaration's pins.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARB_FILES = ("cove/arbiter/*.py", "cove/eval/arbiter_server.py", "cove/eval/methods.py")


def md5_file(p: Path) -> str | None:
    return hashlib.md5(p.read_bytes()).hexdigest() if p.is_file() else None


def arbiter_code_md5(config: str) -> tuple[str, list[str]]:
    files: set[Path] = set()
    for pat in ARB_FILES:
        files.update(x for x in REPO.glob(pat) if x.is_file())
    fl = sorted(files, key=lambda x: x.relative_to(REPO).as_posix()) + [REPO / config]
    h = hashlib.md5()
    for f in fl:
        h.update(f.relative_to(REPO).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest(), [f.relative_to(REPO).as_posix() for f in fl]


def ver(p: str) -> str:
    try:
        return md.version(p)
    except md.PackageNotFoundError:
        return "n/a"


def snapshot(repo: str | None, revision: str | None) -> dict:
    if not repo:
        return {"repo": None}
    out: dict = {"repo": repo, "revision_pinned": revision}
    try:
        from huggingface_hub import snapshot_download

        p = Path(snapshot_download(repo, revision=revision, local_files_only=True))
        out.update(cached=True, snapshot_commit=p.name, snapshot_matches_pin=(revision is None or p.name == revision))
    except Exception as e:  # noqa: BLE001 - not cached / offline: report, the server will download at start
        out.update(cached=False, note=f"{type(e).__name__}: {str(e)[:200]}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import yaml

    cfg = yaml.safe_load((REPO / a.config).read_text()) or {}
    mc = cfg.get("model") or {}
    code, files = arbiter_code_md5(a.config)
    rec: dict = {"arm": a.arm, "model": a.model, "config": a.config, "config_md5": md5_file(REPO / a.config),
                 "arbiter_code_md5": code, "arbiter_code_files": files, "base": snapshot(mc.get("repo"), mc.get("revision")),
                 "model_cfg": {k: mc.get(k) for k in ("kind", "repo", "revision", "readout", "readout_mode", "q_mode",
                                                      "calibration", "readout_dtype", "fast", "flash", "compile",
                                                      "fuse_projections")},
                 "checkpoint": a.checkpoint, "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if a.checkpoint:
        ck = Path(a.checkpoint)
        rec["adapter_md5"] = md5_file(ck / "adapter.safetensors")
        t = ck / "temperatures.json"
        rec["temperatures_md5"] = md5_file(t)
        rec["temperatures"] = json.loads(t.read_text()) if t.is_file() else None
        rec["adapter_config_md5"] = md5_file(ck / "adapter_config.json")
    rev = REPO / "REVISION"
    rec["tree_revision"] = rev.read_text().strip() if rev.exists() else None
    try:
        from cove.eval.provenance import code_md5, code_md5_v2

        rec["code_md5"], rec["code_md5_v2"] = code_md5(), code_md5_v2()
    except Exception as e:  # noqa: BLE001
        rec["code_md5_error"] = f"{type(e).__name__}: {e}"
    rec["server_python"] = sys.executable
    rec["server_packages"] = {p: ver(p) for p in ("torch", "transformers", "peft", "accelerate", "safetensors",
                                                  "huggingface_hub", "flash-linear-attention", "pillow")}
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20).stdout.strip()
        rec["gpu"] = g
    except (OSError, subprocess.SubprocessError):
        rec["gpu"] = None
    s = json.dumps(rec, indent=1)
    if a.out:
        Path(a.out).write_text(s + "\n")
    print(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
