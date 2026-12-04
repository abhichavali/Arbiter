"""Gradient + parity check for the GLiDE-2B Arbiter (the GLiDE counterpart of ``grad_check_d1``).

Checks (exit 0 only if all pass):

1. vendor parity: our forward (``GlideAdapter``, zero-shot, no LoRA) vs the checkpoint's own ``Glide.decide`` on the
   SAME loaded weights (the adapter wraps the vendor's ``Glide`` object without changing it before LoRA), on the
   same requests (state, 4 questions, frames): choice probabilities (softmax over K) and the three nouls' P(true),
   max |ours - vendor|. Reported for readout fp32 / model dtype, frames encoded once per batch (dedup) or per
   sequence (as ``Glide._logits``), autograd off / on. GATE: the zero-shot config's path (model-dtype readout,
   per-sequence frames, no grad) at ``--parity-tol``.
2. per-question gradient flow into LoRA (choice, on_track, goal_reached, no_option separately).
3. overfit: ``--steps`` AdamW steps on ``--n`` rows lower the Brier to <= ``--ratio`` x its start.

Remote (glide venv)::

    python -m cove.arbiter.grad_check_glide --config configs/glide/arbiter_glide_b1.yaml \\
        --data /workspace/data/r2/labels/v13_k1_proprio/train.jsonl --out $COVE_RUNS/glide/check/grad_check_vis.json
CPU (tiny random Qwen3.5 + the GLiDE SOURCE files, no weights)::

    python -m cove.arbiter.grad_check_glide --tiny SRC_DIR --steps 10
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from .dataset import LabeledDataset, make_synthetic
from .grad_check import _finish, run
from .prompt import PromptConfig

REPO = Path(__file__).resolve().parents[2]
YN = ("on_track", "goal_reached", "no_option")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, np.float64), -60, 60)))


def _softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


def parity_prompts(args, pcfg: PromptConfig, n: int) -> list:
    if args.data:
        ds = LabeledDataset(args.data, pcfg)
        step = max(1, len(ds) // n)  # spread over the file (different tasks / K)
        return [ds.get(i)[0] for i in range(0, len(ds), step)][:n]
    tmp = tempfile.mkdtemp(prefix="cove_glide_parity_")
    ds = LabeledDataset(make_synthetic(tmp, n, seed=3, K=6), pcfg)
    return [ds.get(i)[0] for i in range(min(n, len(ds)))]


def our_reads(model, prompts, grad: bool) -> list[dict]:
    import torch

    model.eval()
    out = []
    with (torch.enable_grad() if grad else torch.no_grad()):
        for p in prompts:
            h = model(model.encode([p]))
            out.append({"choice": _softmax(h.choice_logits[0, :p.K].detach().float().cpu().numpy() / model.temperature),
                        "noul": _sigmoid(h.yesno_logits[0].detach().float().cpu().numpy() / model.temperature)})
    return out


def vendor_answers(glide, prompts, option_list: str, include_done_when: bool) -> list[dict]:
    """The checkpoint's own ``Glide.decide`` on exactly our requests."""
    from .model_glide import glide_request

    out = []
    for p in prompts:
        state, qs, media = glide_request(p, option_list, include_done_when)
        ans = glide.decide(state, qs, images=media or None)
        out.append({"choice": np.asarray(list(ans["answers"]["choice"]["probabilities"].values()), np.float64),
                    "noul": np.asarray([ans["answers"][k]["noul"] for k in YN], np.float64),
                    "input_tokens": ans["usage"]["input_tokens"]})
    return out


def compare(mine: list[dict], ref: list[dict], tol: float) -> dict:
    errs = {"choice": [], "noul": []}
    agree = 0
    for a, r in zip(mine, ref):
        for k in errs:
            errs[k].append(float(np.abs(a[k] - r[k]).max()))
        agree += int(np.argmax(a["choice"]) == np.argmax(r["choice"]))
    worst = max(max(v) for v in errs.values())
    return {"ok": worst <= tol, "max_abs_err": worst, "per_question_max": {k: max(v) for k, v in errs.items()},
            "per_prompt": errs, "top1_agreement": agree / len(ref)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs/glide/arbiter_glide_b1.yaml"))
    ap.add_argument("--tiny", default=None, metavar="SRC_DIR")
    ap.add_argument("--tiny-vision", type=int, default=1)
    ap.add_argument("--data", default=None, help="JSONL of real LabeledExamples (parity prompts + overfit rows)")
    ap.add_argument("--n", type=int, default=8, help="overfit rows")
    ap.add_argument("--n-parity", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--parity-tol", type=float, default=0.005)
    ap.add_argument("--gate", default="model_perseq_nograd",
                    help="the parity entry that gates (logic parity; the linpatch rows show the Linear patch-embed drift)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    import torch
    import yaml

    from .model_glide import GLIDE_LORA_TARGETS, glide_from_config, tiny_glide_adapter
    from .train_lora import prompt_config

    cfg = yaml.safe_load(Path(args.config).read_text()) if Path(args.config).exists() else {}
    report: dict = {"config": args.config, "checks": {}}
    t0 = time.time()
    if args.tiny:
        model = tiny_glide_adapter(args.tiny, vision=bool(args.tiny_vision), linear_patch_embed=False)
        pcfg = PromptConfig(n_frames=2 if args.tiny_vision else 0, stereo=False, image_hw=(32, 32), proprio=False)
        targets, lr, amp, r = GLIDE_LORA_TARGETS, args.lr or 1e-2, False, 8
    else:
        model = glide_from_config(cfg, calibration="raw", q_mode="softmax", linear_patch_embed=False)
        pcfg = prompt_config(cfg)
        lcfg = cfg.get("lora", {})
        targets, lr, amp, r = lcfg.get("target_modules", GLIDE_LORA_TARGETS), args.lr or 2e-4, True, lcfg.get("r", 16)
    report["load_seconds"] = time.time() - t0
    report["model"] = {"meta": model.meta, "model_dir": getattr(model, "model_dir", None)}
    prompts = parity_prompts(args, pcfg, args.n_parity)
    report["parity_prompts"] = [{"K": p.K, "n_images": len(p.images), "n_tokens": model.encode([p]).n_tokens}
                                for p in prompts]
    # 1. vendor parity on the same weights (before LoRA)
    t1 = time.time()
    ref = vendor_answers(model.glide, prompts, model.meta["option_list"], model.meta["include_done_when"])
    report["reference_seconds"] = time.time() - t1
    report["vendor_input_tokens"] = [x["input_tokens"] for x in ref]
    keep = (model.readout_dtype, model.dedup_images)
    par = {}
    for dtype in ("model", "float32"):
        for dedup in (True, False):
            model.readout_dtype, model.dedup_images = dtype, dedup
            for grad in (False, True):
                par[f"{dtype}_{'dedup' if dedup else 'perseq'}_{'grad' if grad else 'nograd'}"] = compare(
                    our_reads(model, prompts, grad), ref, args.parity_tol)
    # the configs' path: patch embedding as a Linear (the vendor's Conv3d runs a ~7 s/state fallback on the 5090),
    # compared with the vendor's UNMODIFIED conv path (ref above, computed before linearizing)
    if model.network.visual is not None:
        model.linearize_patch_embed()
        for dtype in ("model", "float32"):
            model.readout_dtype, model.dedup_images = dtype, False
            for grad in (False, True):
                par[f"{dtype}_perseq_linpatch_{'grad' if grad else 'nograd'}"] = compare(
                    our_reads(model, prompts, grad), ref, args.parity_tol)
    model.readout_dtype, model.dedup_images = keep
    report["runtime_parity"] = par
    report["runtime_parity_gate"] = {"key": args.gate, "tol": args.parity_tol}
    report["checks"]["runtime_parity"] = par[args.gate]["ok"]
    print(json.dumps({k: {"max": v["max_abs_err"], "per": v["per_question_max"], "top1": v["top1_agreement"]}
                      for k, v in par.items()}, indent=1), flush=True)

    # 2./3. gradient flow + overfit (LoRA, training settings)
    model.add_lora(r=r, alpha=2 * r, dropout=0.0, target_modules=targets)
    report["n_lora_modules"] = model.n_lora_modules
    report["n_lora_params"] = model.n_lora_params
    model.q_mode = "sigmoid"
    model.choice_affine.requires_grad_(True)
    model.enable_gradient_checkpointing()
    if args.data:
        ds = LabeledDataset(args.data, pcfg)
    else:
        tmp = tempfile.mkdtemp(prefix="cove_gradcheck_glide_")
        ds = LabeledDataset(make_synthetic(tmp, args.n, seed=0, K=6), pcfg)
    ds.items = ds.items[: args.n]
    t2 = time.time()
    sub = run(model, ds, steps=args.steps, lr=lr, ratio=args.ratio, amp=amp and torch.cuda.is_available())
    checks = {**report["checks"], **sub.pop("checks")}
    sub.pop("passed", None)
    report.update(sub)
    report["checks"] = checks
    report["passed"] = all(checks.values())
    report["grad_check_seconds"] = time.time() - t2
    _finish(report, args)


if __name__ == "__main__":
    main()
