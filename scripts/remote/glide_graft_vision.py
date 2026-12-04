"""Build the GLiDE-2B model directories used by the Arbiter (REMOTE ONLY: downloads weights).

GLiDE-2B as released has NO vision weights (0 ``model.visual.*`` tensors; its card: "This model has no vision encoder;
requests with images are rejected"), although its config.json carries Qwen3.5-2B's vision_config and its own
``glide/model.py`` loads a vision tower whenever ``model.visual.*`` tensors are present. Qwen/Qwen3.5-2B (Apache-2.0),
the base GLiDE was made from, has the identical vision_config. This script writes

    OUT/  = every file of fastino/GLiDE-2B@GLIDE_REV (symlinks into the HF cache, untouched)
            + visual.safetensors   (the 297 model.visual.* tensors of Qwen/Qwen3.5-2B@QWEN_REV, copied bit for bit)
            + model.safetensors.index.json (GLiDE's index + the visual keys -> visual.safetensors)
            + graft_meta.json      (revisions, tensor count, sha256)

So ``glide.Glide.from_pretrained(OUT)`` (the vendor's own loader) builds "GLiDE-2B + grafted Qwen3.5-2B vision tower"
(NOT a vendor configuration), and ``Glide.from_pretrained(OUT, vision=False)`` is GLiDE-2B as released (same
language-model and readout files).

    python scripts/remote/glide_graft_vision.py --out /workspace/models/glide2b_qwen35vis
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

GLIDE_REPO, GLIDE_REV = "fastino/GLiDE-2B", "742ba093a930f229c0e01622aa1c421dc9e2b70b"
QWEN_REPO, QWEN_REV = "Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"
VIS = "model.visual."


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    from huggingface_hub import hf_hub_download, snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    out = Path(args.out)
    meta_path = out / "graft_meta.json"
    if meta_path.exists():
        print(f"present: {meta_path}\n{meta_path.read_text()}")
        return 0
    g = Path(snapshot_download(GLIDE_REPO, revision=GLIDE_REV))
    qcfg = json.loads(Path(hf_hub_download(QWEN_REPO, "config.json", revision=QWEN_REV)).read_text())
    gcfg = json.loads((g / "config.json").read_text())
    if qcfg.get("vision_config") != gcfg.get("vision_config"):
        raise SystemExit("vision_config of Qwen3.5-2B and GLiDE-2B differ: refusing to graft")
    for k in ("image_token_id", "vision_start_token_id", "vision_end_token_id"):
        if qcfg.get(k) != gcfg.get(k):
            raise SystemExit(f"{k} differs: {qcfg.get(k)} vs {gcfg.get(k)}")
    gidx = json.loads((g / "model.safetensors.index.json").read_text())
    if any(k.startswith(VIS) for k in gidx["weight_map"]):
        raise SystemExit("GLiDE checkpoint already has visual tensors: nothing to graft")
    qidx = json.loads(Path(hf_hub_download(QWEN_REPO, "model.safetensors.index.json", revision=QWEN_REV)).read_text())
    shards = sorted({f for k, f in qidx["weight_map"].items() if k.startswith(VIS)})
    tensors = {}
    for sh in shards:
        p = hf_hub_download(QWEN_REPO, sh, revision=QWEN_REV)
        with safe_open(p, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(VIS):
                    tensors[k] = f.get_tensor(k).contiguous()
    out.mkdir(parents=True, exist_ok=True)
    for src in g.rglob("*"):
        if src.is_dir():
            continue
        rel = src.relative_to(g)
        if rel.name == "model.safetensors.index.json":
            continue
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.symlink(src.resolve(), dst)
    save_file(tensors, str(out / "visual.safetensors"), metadata={"source": f"{QWEN_REPO}@{QWEN_REV}"})
    wm = dict(gidx["weight_map"])
    wm.update({k: "visual.safetensors" for k in tensors})
    size = sum(t.numel() * t.element_size() for t in tensors.values())
    idx = {"metadata": {**gidx.get("metadata", {}), "total_size": gidx.get("metadata", {}).get("total_size", 0) + size},
           "weight_map": wm}
    (out / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))
    meta = {"glide": {"repo": GLIDE_REPO, "revision": GLIDE_REV, "snapshot": str(g)},
            "vision_from": {"repo": QWEN_REPO, "revision": QWEN_REV, "license": "apache-2.0", "shards": shards},
            "n_visual_tensors": len(tensors), "visual_bytes": size,
            "visual_sha256": sha256(out / "visual.safetensors"),
            "glide_lm_sha256": {f: sha256(g / f) for f in sorted(set(gidx["weight_map"].values()))},
            "readout_sha256": sha256(g / "readout.safetensors"),
            "note": "GLiDE-2B + grafted Qwen3.5-2B vision tower: NOT a vendor configuration. vision=False = GLiDE as released."}
    meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
