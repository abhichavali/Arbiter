"""Training-time frame augmentation (cove.envs.corruptions) and clean-vs-corrupted eval sets.

One corruption (kind, severity, seed) is applied identically to every image of an
example (all N instants, both eyes) so stereo and temporal consistency are kept.

CLI: ``python -m cove.data.augment --root DATA --version V --split test``
     builds ``eval/v<V>/<split>/{clean,<kind>_s<sev>}.jsonl`` (+ corrupted frames).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from cove.core.types import Frames
from cove.data.storage import Layout, load_arrays, read_jsonl, save_arrays
from cove.envs.corruptions import KINDS, corrupt_array


@dataclass
class AugmentConfig:
    prob: float = 0.5  # chance an example is corrupted at all
    kinds: tuple[str, ...] = KINDS
    severities: tuple[int, ...] = (1, 2, 3)  # training uses mild-moderate; eval sweeps 1-5


def sample_corruption(rng: np.random.Generator, cfg: AugmentConfig) -> tuple[str, int, int] | None:
    if rng.random() >= cfg.prob:
        return None
    return (cfg.kinds[int(rng.integers(len(cfg.kinds)))], int(cfg.severities[int(rng.integers(len(cfg.severities)))]),
            int(rng.integers(2**31)))


def augment_images(images: Sequence[np.ndarray], rng: np.random.Generator, cfg: AugmentConfig = AugmentConfig()
                   ) -> tuple[list[np.ndarray], tuple[str, int, int] | None]:
    """Images (each (H,W,3) or (B,H,W,3) uint8) -> same list, one shared corruption or none."""
    c = sample_corruption(rng, cfg)
    if c is None:
        return list(images), None
    kind, sev, seed = c
    return [corrupt_array(np.asarray(im, dtype=np.uint8), kind, sev, seed) for im in images], c


def augment_frames(frames: Sequence[Frames], rng: np.random.Generator, cfg: AugmentConfig = AugmentConfig()
                   ) -> tuple[list[Frames], tuple[str, int, int] | None]:
    c = sample_corruption(rng, cfg)
    if c is None:
        return list(frames), None
    kind, sev, seed = c
    f = lambda x: None if x is None else corrupt_array(x, kind, sev, seed)  # noqa: E731
    return [replace(fr, head_left=f(fr.head_left), head_right=f(fr.head_right), wrist=f(fr.wrist))
            for fr in frames], c


class AugmentedFrames:
    """Wraps any frames loader ``path -> list[Frames]`` with seeded training-time augmentation."""

    def __init__(self, loader, cfg: AugmentConfig = AugmentConfig(), seed: int = 0):
        self.loader, self.cfg = loader, cfg
        self.rng = np.random.default_rng(seed)

    def __call__(self, path: str | Path) -> list[Frames]:
        return augment_frames(self.loader(path), self.rng, self.cfg)[0]


def corrupt_frames_file(src: Path, dst: Path, kind: str, severity: int, seed: int) -> None:
    d = load_arrays(src)
    for k in ("head_left", "head_right", "wrist"):
        if k in d:
            d[k] = corrupt_array(d[k], kind, severity, seed)
    save_arrays(dst, d)


def build_corruption_eval_set(labels_jsonl: str | Path, out_dir: str | Path,
                              kinds: Sequence[str] = KINDS, severities: Sequence[int] = (1, 3, 5),
                              seed: int = 0) -> dict[str, Any]:
    """Clean + per-(kind, severity) copies of a LabeledExample JSONL with corrupted frames.
    Same examples and labels in every file, so accuracy differences are due to the frames only."""
    src = Path(labels_jsonl)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(src)
    files = {}
    clean = []
    for r in rows:
        fp = Path(r["frames_path"])
        absf = fp if fp.is_absolute() else (src.parent / fp)
        clean.append(dict(r, frames_path=os.path.relpath(absf, out)))
    (out / "clean.jsonl").write_text("".join(json.dumps(r) + "\n" for r in clean))
    files["clean"] = str(out / "clean.jsonl")
    for kind in kinds:
        for sev in severities:
            name = f"{kind}_s{sev}"
            lines, done = [], {}
            for i, r in enumerate(rows):
                fp = Path(r["frames_path"])
                absf = (fp if fp.is_absolute() else (src.parent / fp)).resolve()
                if absf not in done:
                    dst = out / "frames" / name / f"{len(done):06d}.npz"
                    corrupt_frames_file(absf, dst, kind, sev, seed + len(done))
                    done[absf] = dst
                # no extra keys: the Arbiter loader builds LabeledExample(**row)
                lines.append(json.dumps(dict(r, frames_path=os.path.relpath(done[absf], out))))
            (out / f"{name}.jsonl").write_text("".join(x + "\n" for x in lines))
            files[name] = str(out / f"{name}.jsonl")
    manifest = {"n_examples": len(rows), "source": str(src), "files": files,
                "corruptions": {f"{k}_s{s}": {"kind": k, "severity": s} for k in kinds for s in severities}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    import argparse

    ap = argparse.ArgumentParser(description="Build clean-vs-corrupted eval sets from labeled examples.")
    ap.add_argument("--root", required=True)
    ap.add_argument("--version", type=int, required=True, help="library version of the labels")
    ap.add_argument("--split", default="test")
    ap.add_argument("--severities", default="1,3,5")
    args = ap.parse_args(argv)
    lay = Layout(args.root)
    out = build_corruption_eval_set(lay.labels_file(args.version, args.split),
                                    lay.p(f"eval/v{args.version}/{args.split}"),
                                    severities=[int(s) for s in args.severities.split(",")])
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
