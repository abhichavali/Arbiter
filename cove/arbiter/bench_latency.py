"""Arbiter latency benchmark: p50/p95 of one decide() vs readout mode, N instants, stereo/mono, resolution, K.

Gate (README): p95 <= ~80 ms per decision (the Arbiter tick is ~120 ms at 8.3 Hz).
Timed region = exactly ``VLMArbiter.decide``: prompt build (resize) + tokenize + pixels + vision + backbone +
readout + probabilities -> CPU (the ``.cpu()`` copy synchronises CUDA; decide also syncs explicitly).

Scenarios
---------
- ``stream`` (deployment): a rolling window of instants. Each tick one NEW instant (1 or 2 new images) enters,
  the older N-1 instants repeat, options stay fixed (they change only at planner refresh, ~1 Hz). With the exact
  caches (vision features per image, pixels per image, tokenized text) only the newest images are encoded.
- ``refresh``: like stream, but the option set changes every tick (worst case: every tick is a planner refresh).
- ``cold``: caches off; every image encoded every tick (the pre-cache behaviour; upper bound).

Remote::

    python -m cove.arbiter.bench_latency --model vllm-sr/d3-mini --out $COVE_RUNS/arbiter/latency.json
CPU smoke::

    python -m cove.arbiter.bench_latency --tiny-qwen --iters 3 --n-frames 1 --image-hw 64 --K 8
d1-2B (d1 venv; deployed setting N=2 mono 256 px K=16)::

    python -m cove.arbiter.bench_latency --kind d1 --config configs/d1/arbiter_d1_b1.yaml [--lora RUN/final] \
        --readout-modes packed --n-frames 2 --stereo 0 --image-hw 256 --K 16 --scenarios stream refresh
"""
from __future__ import annotations

import argparse
import itertools
import json
import os as _os
import subprocess
import time
from pathlib import Path

import numpy as np

from cove.core.types import ESCALATE_SKILL, SAFE_SKILL, ArbiterInput, Frames, Option

from .prompt import PromptConfig

# a typical v4b Robot line (cove.data.proprio.proprio_text format), only with --proprio
PROPRIO_EXAMPLE = "robot: t-6 w4.0 ee(52,-3,101); t-3 w4.0 ee(52,-3,99); now w1.2 ee(52,-3,97) cmd=close"
_OBJS = ["red mug", "blue block", "green bowl", "yellow cup", "white plate", "black can"]
_VERBS = ["Grasp", "Push", "Place", "Reach above", "Regrasp", "Lift"]


def synthetic_options(K: int, variant: int = 0) -> list[Option]:
    opts = []
    for k in range(K - 2):
        o = _OBJS[k % len(_OBJS)]
        verb = _VERBS[(k // len(_OBJS) + variant) % 6]  # unique texts up to K=38
        opts.append(Option(f"o{k:02d}", "grasp", "progress" if k % 2 else "recovery", {"obj": o},
                           f"{verb} the {o} from above", f"holding({o.replace(' ', '_')})"))
    opts.append(Option(f"o{K-2:02d}", SAFE_SKILL, "recovery", {}, "Retreat and hold position", "true"))
    opts.append(Option(f"o{K-1:02d}", ESCALATE_SKILL, "escalate", {}, "Ask the planner for new options", "true"))
    return opts


def synthetic_input(n_frames: int, hw: tuple[int, int], K: int, seed: int = 0) -> ArbiterInput:
    rng = np.random.default_rng(seed)
    frames = [Frames(rng.integers(0, 255, (1, *hw, 3), dtype=np.uint8),
                     rng.integers(0, 255, (1, *hw, 3), dtype=np.uint8)) for _ in range(n_frames)]
    return ArbiterInput("Put the red mug in the bin", "Pick up the red mug", frames, synthetic_options(K),
                        current_option_id="o00")


class FrameStream:
    """Rolling window over a pool of random camera frames: tick t shows instants t-N+1..t."""

    def __init__(self, hw: tuple[int, int], pool: int = 64, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.pool = [Frames(rng.integers(0, 255, (1, *hw, 3), dtype=np.uint8),
                            rng.integers(0, 255, (1, *hw, 3), dtype=np.uint8)) for _ in range(pool)]
        self.t = 0

    def window(self, n: int) -> list[Frames]:
        self.t += 1
        return [self.pool[(self.t - n + 1 + i) % len(self.pool)] for i in range(n)]


def gpu_sharing() -> dict:
    """Other processes on the GPU right now (Isaac Sim shares the 5090)."""
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout
        util = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout
        return {"apps": [a.strip() for a in apps.splitlines() if a.strip()], "util_mem": util.strip()}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def _set_cache(arbiter, on: bool) -> None:
    m = arbiter.model
    if not hasattr(m, "enable_feature_cache"):
        return
    if on:
        m.enable_feature_cache()
    else:
        m.feature_cache = None
        m.encoder.use_cache = False


def bench_one(arbiter, n: int, stereo: bool, ihw, K: int, scenario: str, iters: int, warmup: int,
              src_hw=(480, 640), stages: int = 5) -> dict:
    from .prompt import build_prompt

    arbiter.prompt_cfg = PromptConfig(**{**arbiter.prompt_cfg.__dict__, "n_frames": n, "stereo": stereo,
                                         "image_hw": tuple(ihw), "max_options": max(K, 32)})
    _set_cache(arbiter, scenario != "cold")
    stream = FrameStream(tuple(src_hw), seed=n * 1000 + K)
    opts = [synthetic_options(K, v) for v in range(2)]

    def make(i: int) -> ArbiterInput:
        o = opts[i % 2] if scenario == "refresh" else opts[0]
        return ArbiterInput("Put the red mug in the bin", "Pick up the red mug", stream.window(n), o,
                            current_option_id="o00", proprio=PROPRIO_EXAMPLE if arbiter.prompt_cfg.proprio else None)

    for i in range(warmup):
        arbiter.decide(make(i))
    share0 = gpu_sharing()
    ts = []
    for i in range(iters):
        x = make(i)
        t0 = time.perf_counter()
        arbiter.decide(x)
        ts.append((time.perf_counter() - t0) * 1000)
    # stage breakdown (adds syncs, so measured separately)
    st = {}
    if stages and hasattr(arbiter.model, "stage_ms"):
        arbiter.model.stage_ms = {}
        for i in range(stages):
            arbiter.decide(make(i))
        st = {k: round(v / stages, 2) for k, v in arbiter.model.stage_ms.items()}
        arbiter.model.stage_ms = None
    a = np.asarray(ts)
    b = arbiter.model.encode([build_prompt(make(0), arbiter.prompt_cfg)])
    n_tok = int(getattr(b, "n_tokens", 0))
    padded = int(np.prod(b.input_ids.shape)) if hasattr(b, "input_ids") else 0
    row = {"scenario": scenario, "readout_mode": getattr(getattr(arbiter.model, "encoder", None), "readout_mode", "n/a"),
           "n_frames": n, "stereo": stereo, "image_hw": list(ihw), "K": K,
           "n_images": n * (2 if stereo else 1), "tokens": n_tok, "padded_tokens": padded,
           "p50_ms": round(float(np.percentile(a, 50)), 2), "p95_ms": round(float(np.percentile(a, 95)), 2),
           "mean_ms": round(float(a.mean()), 2), "max_ms": round(float(a.max()), 2), "stages_ms": st,
           "ts_ms": [round(float(t), 1) for t in ts],
           "other_gpu_procs": len({x.split(",")[0] for x in share0.get("apps", [])} - {str(_os.getpid())}),
           "gpu_util_before": share0.get("util_mem")}
    print(json.dumps(row), flush=True)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--tiny-qwen", action="store_true")
    ap.add_argument("--readout-modes", nargs="+", default=["per_question", "packed"])
    ap.add_argument("--scenarios", nargs="+", default=["stream"], choices=["stream", "refresh", "cold"])
    ap.add_argument("--n-frames", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--stereo", type=int, nargs="+", default=[1, 0], help="1 = stereo pair per instant, 0 = mono")
    ap.add_argument("--src-hw", type=int, nargs=2, default=[480, 640], help="camera H W")
    ap.add_argument("--image-hw", type=int, nargs="+", default=[256, 384, 448], help="square model input sizes")
    ap.add_argument("--K", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--stages", type=int, default=3, help="extra iters for the per-stage breakdown (0 = off)")
    ap.add_argument("--gate-ms", type=float, default=80.0)
    ap.add_argument("--compile", action="store_true", help="torch.compile the text decoder layers")
    ap.add_argument("--no-fast", action="store_true", help="disable the CUDA-graph fast path (cove/arbiter/fast.py)")
    ap.add_argument("--fp8", default="none", choices=["none", "all", "nodown"],
                    help="FP8 base linears (inference only; changes numerics, see notes)")
    ap.add_argument("--packed-style", default="full", choices=["full", "terse"])
    ap.add_argument("--cpu-threads", type=int, default=None,
                    help="torch.set_num_threads (default: torch's, = all cores; 128 on the 5090 box)")
    ap.add_argument("--gc-freeze", action="store_true", help="gc.collect(); gc.freeze() after model load")
    ap.add_argument("--no-done-when", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--proprio", action="store_true", help="add a representative Robot line (v4b prompts)")
    ap.add_argument("--kind", default="d3", choices=["d3", "d1", "glide"],
                    help="d1 = LiquidAI d1-2B (cove/arbiter/model_d1.py); glide = fastino GLiDE-2B (model_glide.py)")
    ap.add_argument("--config", default=None, help="d1: arbiter yaml (model.* settings); --model/--revision override")
    ap.add_argument("--d1-compile", action="store_true", help="d1: merge LoRA, then the runtime's torch.compile")
    ap.add_argument("--choice-permutations", type=int, default=None, help="d1, N1: M copies of the choice question")
    ap.add_argument("--permutation-mean", default="prob", choices=["prob", "logit"], help="d1, N1")
    ap.add_argument("--d1-calibration", default="raw", choices=["raw", "shipped"])
    ap.add_argument("--tiny-d1", nargs=2, metavar=("SRC_DIR", "TOKENIZER_DIR"), default=None, help=argparse.SUPPRESS)
    ap.add_argument("--glide-merge", action="store_true", help="glide: merge the LoRA into the base weights")
    ap.add_argument("--tiny-glide", default=None, metavar="SRC_DIR", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    from .model import VLMArbiter

    if args.cpu_threads:
        import torch

        torch.set_num_threads(args.cpu_threads)
    sharing_before = gpu_sharing()
    all_rows = []
    model = None
    for mode in args.readout_modes:
        if args.tiny:
            from .model import TinyArbiter

            model = TinyArbiter()
        elif args.tiny_qwen:
            from .model import tiny_qwen_adapter

            model = tiny_qwen_adapter(readout_mode=mode)
        elif args.kind == "d1" and model is None:
            if args.tiny_d1:
                from .model_d1 import tiny_d1_adapter

                model = tiny_d1_adapter(*args.tiny_d1)
            else:
                import yaml

                from .model_d1 import d1_from_config

                cfg = yaml.safe_load(open(args.config).read()) if args.config else {"model": {"kind": "d1"}}
                over = {k: v for k, v in (("repo", args.model), ("revision", args.revision)) if v}
                model = d1_from_config(cfg, lora_dir=args.lora, calibration=args.d1_calibration,
                                       compile=args.d1_compile, **over)
                if args.choice_permutations:
                    model.set_choice_permutations(args.choice_permutations, args.permutation_mean)
        elif args.kind == "d1":
            pass  # one layout (packed); the same model for every --readout-modes entry
        elif args.kind == "glide" and model is None:
            if args.tiny_glide:
                from .model_glide import tiny_glide_adapter

                model = tiny_glide_adapter(args.tiny_glide)
            else:
                import yaml

                from .model_glide import glide_from_config

                cfg = yaml.safe_load(open(args.config).read()) if args.config else {"model": {"kind": "glide"}}
                model = glide_from_config(cfg, lora_dir=args.lora, calibration="raw")
                if args.lora and args.glide_merge:
                    model.merge_lora()
        elif args.kind == "glide":
            pass  # one layout (per question); the same model for every --readout-modes entry
        elif model is None:
            from .model import D3MiniAdapter

            model = D3MiniAdapter.from_pretrained(args.model, revision=args.revision, lora_dir=args.lora,
                                                  readout_mode=mode)
            if args.compile:
                model.compile_layers()
            if args.fp8 != "none":
                from .fp8 import FP8_TARGETS_NODOWN, DEFAULT_FP8_TARGETS, quantize_linears_fp8

                n8 = quantize_linears_fp8(model.backbone.language_model,
                                          DEFAULT_FP8_TARGETS if args.fp8 == "all" else FP8_TARGETS_NODOWN)
                print(f"fp8 linears: {n8}")
        else:  # same weights, switch the prompt layout only
            model.encoder.readout_mode = mode
        if args.gc_freeze:
            import gc

            gc.collect()
            gc.freeze()
        arb = VLMArbiter(model, PromptConfig(packed_style=args.packed_style, proprio=args.proprio,
                                             include_done_when=not args.no_done_when), fast=not args.no_fast)
        for sc, n, st, hw, K in itertools.product(args.scenarios, args.n_frames, args.stereo, args.image_hw, args.K):
            all_rows.append(bench_one(arb, n, bool(st), (hw, hw), K, sc, args.iters, args.warmup,
                                      tuple(args.src_hw), args.stages))
            if args.out:  # partial results survive a timeout
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).with_suffix(".partial.jsonl").open("a").write(json.dumps(all_rows[-1]) + "\n")
    for r in all_rows:
        r["gate_ok"] = r["p95_ms"] <= args.gate_ms
    summary = {"gate_ms": args.gate_ms, "compile": args.compile, "fast": not args.no_fast, "fp8": args.fp8,
               "cpu_threads": args.cpu_threads, "gc_freeze": args.gc_freeze,
               "packed_style": args.packed_style, "done_when": not args.no_done_when, "gpu_sharing_before": sharing_before,
               "gpu_sharing_after": gpu_sharing(), "rows": all_rows,
               "passing_configs": [r for r in all_rows if r["gate_ok"]]}
    if args.kind == "d1":
        summary.update(kind="d1", d1_compile=args.d1_compile, lora=args.lora, d1_meta=getattr(model, "meta", None))
    if args.kind == "glide":
        summary.update(kind="glide", glide_merge=args.glide_merge, lora=args.lora,
                       glide_meta=getattr(model, "meta", None))
    if args.proprio:
        summary["proprio"] = True
    try:
        import torch

        if torch.cuda.is_available():
            summary["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2**30
            summary["gpu"] = torch.cuda.get_device_name()
    except Exception:  # noqa: BLE001
        pass
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"{len(summary['passing_configs'])}/{len(all_rows)} configs meet p95 <= {args.gate_ms} ms")


if __name__ == "__main__":
    main()
