"""Gradient + parity check for the d1-2B Arbiter (the d1 counterpart of ``grad_check --parity``).

Checks (exit 0 only if all pass):

1. runtime parity: our forward (``D1Adapter``, zero-shot, no LoRA) vs the shipped ``model.system_one`` of a SECOND,
   untouched copy of the checkpoint (it fuses its projections, as served), on the same requests:
   - ``multiple_raw``: per-option P(yes) before the table (``engine.probabilities``),
   - ``multiple_shipped``: after the ``multiple`` table (``system_one`` answers),
   - ``noul``: on_track / goal_reached / no_option P(yes) (shipped temperature),
   - ``softmax``: the plain-choice readout (separate request, shipped temperature),
   each as max |ours - shipped|, for our fp32 readout (default) and our model-dtype readout, with autograd off (the
   runtime's inference kernels) and on (the training path: torch conv instead of the Triton conv kernel).
2. per-question gradient flow into LoRA (choice, on_track, goal_reached, no_option separately).
3. overfit: ``--steps`` AdamW steps on ``--n`` rows lower the Brier to <= ``--ratio`` x its start.

Remote (d1 venv)::

    python -m cove.arbiter.grad_check_d1 --config configs/d1/arbiter_d1_b1.yaml \\
        --data /workspace/data/r2/labels/v13_k1_proprio/val.jsonl --out $COVE_RUNS/d1/check/grad_check_d1.json
CPU (tiny random LFM3 text model + the d1 SOURCE files, no weights)::

    python -m cove.arbiter.grad_check_d1 --tiny SRC_DIR TOKENIZER_DIR --steps 10
"""
from __future__ import annotations

import argparse
import gc
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from .dataset import LabeledDataset, make_synthetic
from .grad_check import _finish, run
from .prompt import PromptConfig

REPO = Path(__file__).resolve().parents[2]


def _np_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, np.float64), -60, 60)))


def parity_prompts(args, pcfg: PromptConfig, n: int) -> list:
    if args.data:
        ds = LabeledDataset(args.data, pcfg)
        step = max(1, len(ds) // n)  # spread over the file (different tasks / K)
        return [ds.get(i)[0] for i in range(0, len(ds), step)][:n]
    from .bench_latency import synthetic_input
    from .prompt import build_prompt

    return [build_prompt(synthetic_input(pcfg.n_frames, (480, 640), K, seed=i), pcfg)
            for i, K in zip(range(n), [16, 8, 12, 4, 16, 6, 10, 14] * (n // 8 + 1))]


def our_reads(model, prompts, readout: str, grad: bool) -> list[dict]:
    """Raw logits per prompt: choice (K,) and yes/no (3,), with autograd off (inference) or on (training path)."""
    import torch

    model.encoder.readout = readout
    model.q_mode = "softmax" if readout == "softmax" else "sigmoid"
    model.eval()
    out = []
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        for p in prompts:
            h = model(model.encode([p]))
            out.append({"choice": h.choice_logits[0, :p.K].detach().float().cpu().numpy(),
                        "yesno": h.yesno_logits[0].detach().float().cpu().numpy()})
    model.encoder.readout = "multiple"
    model.q_mode = "sigmoid"
    return out


def shipped_answers(engine, prompts, option_list: str, include_done_when: bool) -> list[dict]:
    """The checkpoint's own System One on exactly our requests."""
    from .model_d1 import d1_request

    out = []
    for p in prompts:
        state, qs, media = d1_request(p, "multiple", option_list, include_done_when)
        full = engine.system_one(state, qs, media)
        ans = full["answers"]
        raw = engine.probabilities(state, list(qs.values()), media)
        # the SAME 4-question request our softmax readout sends: under `set` attention the state reads every
        # packed question, so a choice asked alone answers differently (0.08 on real weights, fp32)
        s_state, s_qs, _ = d1_request(p, "softmax", option_list, include_done_when)
        soft = engine.system_one(s_state, s_qs, media)["answers"]["choice"]
        out.append({"multiple_raw": np.asarray(raw[0], np.float64),
                    "multiple_shipped": np.asarray(list(ans["choice"]["probabilities"].values()), np.float64),
                    "noul": np.asarray([ans[k]["noul"] for k in ("on_track", "goal_reached", "no_option")]),
                    "softmax": np.asarray(list(soft["probabilities"].values()), np.float64),
                    "input_tokens": full["usage"]["input_tokens"]})
    return out


def compare(model, mine_multi: list[dict], mine_soft: list[dict], ref: list[dict], tol: float) -> dict:
    sc = model.shipped
    errs = {"multiple_raw": [], "multiple_shipped": [], "noul": [], "softmax": []}
    agree = {"multiple": 0, "softmax": 0}
    for a, s, r in zip(mine_multi, mine_soft, ref):
        ours = {"multiple_raw": _np_sigmoid(a["choice"]), "multiple_shipped": sc.multiple_probs(a["choice"]),
                "noul": sc.yesno_probs(a["yesno"])}
        z = s["choice"] / sc.temperature
        e = np.exp(z - z.max())
        ours["softmax"] = e / e.sum()
        for k in errs:
            errs[k].append(float(np.abs(ours[k] - r[k]).max()))
        agree["multiple"] += int(np.argmax(ours["multiple_raw"]) == np.argmax(r["multiple_raw"]))
        agree["softmax"] += int(np.argmax(ours["softmax"]) == np.argmax(r["softmax"]))
    worst = max(max(v) for v in errs.values())
    return {"ok": worst <= tol, "max_abs_err": worst, "per_readout_max": {k: max(v) for k, v in errs.items()},
            "per_prompt": errs, "top1_agreement": {k: v / len(ref) for k, v in agree.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs/d1/arbiter_d1_b1.yaml"))
    ap.add_argument("--tiny", nargs=2, metavar=("SRC_DIR", "TOKENIZER_DIR"), default=None)
    ap.add_argument("--data", default=None, help="JSONL of real LabeledExamples (parity prompts + overfit rows)")
    ap.add_argument("--n", type=int, default=8, help="overfit rows")
    ap.add_argument("--n-parity", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--parity-tol", type=float, default=0.005,
                    help="gate on the zero-shot path (fused projections, model-dtype head) vs system_one")
    ap.add_argument("--skip-reference", action="store_true", help="no second model copy (no runtime parity)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    import torch
    import yaml

    from .model_d1 import D1_LORA_TARGETS, d1_from_config, tiny_d1_adapter
    from .train_lora import prompt_config

    cfg = yaml.safe_load(Path(args.config).read_text()) if Path(args.config).exists() else {}
    report: dict = {"config": args.config, "checks": {}}
    t0 = time.time()
    def load(fuse: bool):
        if args.tiny:
            return tiny_d1_adapter(*args.tiny, calibration_mode="raw", fuse_projections=fuse)
        return d1_from_config(cfg, calibration="raw", readout="multiple", q_mode="sigmoid", compile=False,
                              fuse_projections=fuse)

    if args.tiny:
        pcfg = PromptConfig(n_frames=0, proprio=False)
        targets, lr, amp, r = r".*\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj|w1|w2|w3)$", args.lr or 1e-2, False, 8
    else:
        pcfg = prompt_config(cfg)
        lcfg = cfg.get("lora", {})
        targets, lr, amp, r = lcfg.get("target_modules", D1_LORA_TARGETS), args.lr or 2e-4, True, lcfg.get("r", 16)
    # 1. zero-shot path: fused projections (as served), head in the model dtype -> the parity GATE
    fused = load(True)
    prompts = parity_prompts(args, pcfg, args.n_parity)
    reads = {("fused", "model", False): (None, None)}
    fused.readout_dtype = "model"
    reads[("fused", "model", False)] = (our_reads(fused, prompts, "multiple", False),
                                        our_reads(fused, prompts, "softmax", False))
    del fused
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    # 2. training path: unfused (LoRA), reported per head dtype and autograd on/off (not gated: bf16 numerics)
    model = load(False)
    report["load_seconds"] = time.time() - t0
    report["model"] = {"meta": model.meta, "attention": model.engine.attention, "set_size": model.engine.set_size,
                       "shipped_temperature": model.shipped.temperature,
                       "multiple_table_knots": len(model.shipped.multiple_table or [])}

    report["parity_prompts"] = [{"K": p.K, "n_images": len(p.images),
                                 "n_tokens": model.encode([p]).n_tokens} for p in prompts]
    for dtype in ("float32", "model"):
        model.readout_dtype = dtype
        for grad in (False, True):
            reads[("unfused", dtype, grad)] = (our_reads(model, prompts, "multiple", grad),
                                               our_reads(model, prompts, "softmax", grad))
    model.readout_dtype = model.meta["readout_dtype"]
    if not args.skip_reference:
        t1 = time.time()
        opts = (model.meta["option_list"], model.meta["include_done_when"])
        if args.tiny:  # same weights, the runtime's own engine (logic parity only)
            ref = shipped_answers(model.engine, prompts, *opts)
        else:
            from transformers import AutoModel

            mc = cfg.get("model", {})
            other = AutoModel.from_pretrained(mc.get("repo"), revision=mc.get("revision"), trust_remote_code=True,
                                              dtype=torch.bfloat16).to(mc.get("device", "cuda:0"))
            try:
                ref = shipped_answers(other.engine, prompts, *opts)  # .engine fuses projections, as shipped
            finally:
                del other
                gc.collect()
                torch.cuda.empty_cache()
        report["reference_seconds"] = time.time() - t1
        report["runtime_parity"] = {f"{fz}_{dtype}_{'grad' if grad else 'nograd'}": compare(model, m, s, ref,
                                                                                           args.parity_tol)
                                    for (fz, dtype, grad), (m, s) in reads.items()}
        # gate: the zero-shot path must reproduce system_one. The unfused training path differs only by bf16
        # rounding of the unfused GEMMs (fp32: 2.6e-6, docs/D1_NOTES.md) and is reported, not gated.
        report["runtime_parity_gate"] = {"key": "fused_model_nograd", "tol": args.parity_tol}
        report["checks"]["runtime_parity"] = report["runtime_parity"]["fused_model_nograd"]["ok"]
        print(json.dumps({k: {"max": v["max_abs_err"], "per": v["per_readout_max"]}
                          for k, v in report["runtime_parity"].items()}, indent=1), flush=True)

    # gradient flow + overfit (LoRA, training settings)
    model.add_lora(r=r, alpha=2 * r, dropout=0.0, target_modules=targets)
    report["n_lora_modules"] = model.n_lora_modules
    model.q_mode = "sigmoid"
    model.choice_affine.requires_grad_(True)
    model.enable_gradient_checkpointing()
    if args.data:
        ds = LabeledDataset(args.data, pcfg)
    else:
        tmp = tempfile.mkdtemp(prefix="cove_gradcheck_d1_")
        ds = LabeledDataset(make_synthetic(tmp, args.n, seed=0, K=6), pcfg)
    ds.items = ds.items[: args.n]
    t2 = time.time()
    sub = run(model, ds, steps=args.steps, lr=lr, ratio=args.ratio, amp=amp)
    checks = {**report["checks"], **sub.pop("checks")}
    sub.pop("passed", None)
    report.update(sub)
    report["checks"] = checks
    report["passed"] = all(checks.values())
    report["grad_check_seconds"] = time.time() - t2
    _finish(report, args)


if __name__ == "__main__":
    main()
