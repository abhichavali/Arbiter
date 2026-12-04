""""Gradient check first" (README fine-tuning recipe; risk "d3-mini readout not differentiable").

Checks, in order (exit code 0 only if all pass):

1. encoder parity (real model only): our placeholder expansion == the HF
   processor's ``input_ids`` for the same prompt.
2. zero-shot parity (real model only, ``--parity``): our autograd forward gives the
   same choice probabilities as the shipped runtime (``model.system_one``) on one
   prompt, within ``--parity-tol``. Loads the trust_remote_code model a second time
   (VRAM ~15 GB more), so it is opt-in.
3. per-question gradient flow: for EACH question (choice, on_track, goal_reached,
   no_option) separately, backward of its Brier term gives a nonzero gradient on
   LoRA parameters. At init LoRA B = 0, so only ``lora_B`` grads are nonzero at
   step 0; after one optimizer step ``lora_A`` grads must be nonzero too.
4. overfit: ``--steps`` (20) AdamW steps on ``--n`` (8) synthetic examples must
   drive total Brier down to <= ``--ratio`` (0.5) x its initial value.

Remote::

    python -m cove.arbiter.grad_check --model vllm-sr/d3-mini --out /persist/runs/arbiter/grad_check.json
CPU::

    python -m cove.arbiter.grad_check --tiny-qwen
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .dataset import LabeledDataset, make_synthetic
from .heads import QUESTIONS
from .losses import LossWeights, brier_loss, brier_terms
from .prompt import PromptConfig


def _lora_grads(model) -> dict[str, float]:
    out = {"lora_A": 0.0, "lora_B": 0.0, "n_A_nonzero": 0, "n_B_nonzero": 0, "other": 0.0}
    for n, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        g = float(p.grad.detach().float().abs().sum())
        if "lora_A" in n:
            out["lora_A"] += g
            out["n_A_nonzero"] += int(g > 0)
        elif "lora_B" in n:
            out["lora_B"] += g
            out["n_B_nonzero"] += int(g > 0)
        else:
            out["other"] += g
    return out


def run(model, ds: LabeledDataset, steps: int = 20, lr: float = 1e-3, ratio: float = 0.5,
        amp: bool = False) -> dict:
    import torch

    report: dict = {"checks": {}}
    q_mode = getattr(model, "q_mode", "sigmoid")
    prompts, tgt = next(ds.batches(len(ds), None, shuffle=False, augment=False))
    ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if amp else (lambda: torch.autocast("cpu", enabled=False))
    is_lora = any("lora_" in n for n, _ in model.named_parameters())

    # 3. per-question gradient flow
    model.train()
    per_q = {}
    batch = model.encode(prompts[:2])
    k2 = max(p.K for p in prompts[:2])  # heads pad to the batch's own max K (collate_targets does the same)
    sub = type(tgt)(q=tgt.q[:2, :k2], mask=tgt.mask[:2, :k2], yesno=tgt.yesno[:2],
                    yesno_valid=None if tgt.yesno_valid is None else torch.ones_like(tgt.yesno_valid[:2]))
    for qname in QUESTIONS:
        t_q = time.time()
        model.zero_grad(set_to_none=True)
        with ctx():
            head = model(batch)
        print(f"[grad_check] {qname}: forward {time.time() - t_q:.1f}s", flush=True)
        term = brier_terms(head, sub, q_mode)[qname]
        term.backward()
        g = _lora_grads(model) if is_lora else {"other": sum(float(p.grad.abs().sum()) for p in model.parameters()
                                                             if p.grad is not None)}
        ok = (g["lora_B"] > 0) if is_lora else (g["other"] > 0)
        per_q[qname] = {"ok": bool(ok), **g, "loss": float(term.detach()), "seconds": time.time() - t_q}
        print(f"[grad_check] {qname}: {per_q[qname]}", flush=True)
    report["checks"]["grad_flow_per_question"] = all(v["ok"] for v in per_q.values())
    report["per_question"] = per_q

    # 4. overfit
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    hist = []
    t0 = time.time()
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        with ctx():
            head = model(model.encode(prompts))
        lo = brier_loss(head, tgt, q_mode, LossWeights())
        lo.total.backward()
        if s == 1 and is_lora:
            report["after_one_step"] = _lora_grads(model)
            report["checks"]["lora_A_grads_after_step"] = report["after_one_step"]["n_A_nonzero"] > 0
        opt.step()
        hist.append(float(lo.total.detach()))
        print(f"[grad_check] overfit step {s}: brier {hist[-1]:.4f} ({time.time() - t0:.1f}s)", flush=True)
    report["overfit"] = {"brier": hist, "first": hist[0], "last": hist[-1], "seconds": time.time() - t0,
                         "ratio": hist[-1] / max(hist[0], 1e-9)}
    report["checks"]["overfit"] = hist[-1] <= ratio * hist[0]
    report["passed"] = all(report["checks"].values())
    return report


def encoder_parity(model, prompt) -> dict:
    """Our token expansion vs the HF processor's, for every question row (real checkpoint only)."""
    from PIL import Image

    from .prompt import d3_messages

    enc = model.encoder
    ours = model.encode([prompt])
    ok, n = True, []
    for r, q in enumerate(prompt.questions):
        text = enc.render(d3_messages(q, len(prompt.images), enc.codes))
        if prompt.images:
            ref = enc.processor(text=[text], images=[Image.fromarray(im) for im in prompt.images],
                                return_tensors="pt")["input_ids"][0].tolist()
        else:
            ref = enc.tok(text, add_special_tokens=False)["input_ids"]
        row = ours.input_ids[r][ours.attention_mask[r].bool()].tolist()
        ok &= row == ref
        n.append(len(row))
    return {"ok": bool(ok), "n_tokens": n}


def _d3_question(q) -> dict:
    """Our Question -> the d3 System One question that renders to the same bytes."""
    if q.kind == "choice":
        # d3 renders "key" when the description is None: key == our option text gives byte equality
        return {"type": "choice", "instructions": q.instructions, "criteria": {t: None for t in q.option_texts}}
    return {"type": "noul", "instructions": q.instructions,
            "criteria": {"false": q.option_texts[0], "true": q.option_texts[1]}}


def reference_answers(repo: str, revision: str | None, prompts) -> list[dict]:
    """Shipped runtime (trust_remote_code D3Model.system_one) on every question of every prompt.

    All questions of one prompt go in one request, so the runtime pads them into one batch exactly
    as our per_question mode does. The reference model is freed before returning.
    """
    import torch
    from PIL import Image
    from transformers import AutoModel

    ref = AutoModel.from_pretrained(repo, trust_remote_code=True, revision=revision)
    out = []
    try:
        for p in prompts:
            # all our questions of one prompt share the choice state except no_option (option list); d3 takes
            # ONE state per request, so send one request per distinct state
            res: dict = {}
            by_state: dict[str, list] = {}
            for q in p.questions:
                by_state.setdefault(q.state, []).append(q)
            for state, qs in by_state.items():
                r = ref.system_one(state=state, questions={q.key: _d3_question(q) for q in qs},
                                   images=[Image.fromarray(im) for im in p.images] or None)
                res.update(r["answers"])
            ans = {}
            for q in p.questions:
                a = res[q.key]
                if "error" in a:
                    raise RuntimeError(f"reference runtime error on {q.key}: {a}")
                ans[q.key] = ([a["probabilities"][t] for t in q.option_texts] if q.kind == "choice"
                              else [1.0 - a["noul"], a["noul"]])
            out.append(ans)
        out_info = {"kernels": getattr(ref.runtime, "kernels", {}),
                    "fast": getattr(ref.runtime, "fast_report", lambda: {})()}
    finally:
        del ref
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    return out, out_info


def our_answers(model, prompts) -> list[dict]:
    import torch

    from .heads import YESNO

    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for p in prompts:
            head = model(model.encode([p]))
            ans = {"choice": torch.softmax(head.choice_logits[0, : p.K].float(), -1).cpu().tolist()}
            for j, k in enumerate(YESNO):
                py = float(torch.sigmoid(head.yesno_logits[0, j].float()))
                ans[k] = [1.0 - py, py]
            out.append(ans)
    return out


def compare_answers(ref: list[dict], ours: list[dict], tol: float) -> dict:
    per, worst = [], 0.0
    top1_agree, n = 0, 0
    for a, b in zip(ref, ours):
        row = {}
        for k in a:
            e = float(np.abs(np.asarray(a[k]) - np.asarray(b[k])).max())
            row[k] = e
            worst = max(worst, e)
            top1_agree += int(np.argmax(a[k]) == np.argmax(b[k]))
            n += 1
        per.append(row)
    return {"ok": worst <= tol, "max_abs_err": worst, "top1_agreement": top1_agree / max(1, n),
            "per_prompt": per, "ref": ref, "ours": ours}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="HF repo or local dir of d3-mini (REMOTE ONLY)")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tiny-qwen", action="store_true")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--readout-mode", default="per_question", choices=["per_question", "packed"])
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--parity-tol", type=float, default=0.02)
    ap.add_argument("--data", default=None, help="JSONL of real LabeledExamples (else synthetic)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--parity-only", action="store_true", help="stop after the parity checks")
    args = ap.parse_args(argv)
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid> dumps stacks to stderr
    report: dict = {"model": args.model or ("tiny_qwen" if args.tiny_qwen else "tiny")}
    tmp = tempfile.mkdtemp(prefix="cove_gradcheck_")
    synth = args.data or make_synthetic(tmp, args.n, seed=0, K=6)

    parity_prompts = []
    if args.model:
        # a mix of shapes: 2 stereo instants, 1 mono instant, text only, and K=16 at 384 px
        from .bench_latency import synthetic_input
        from .prompt import build_prompt

        for cfg, i in ((PromptConfig(n_frames=2), 0), (PromptConfig(n_frames=2), 1),
                       (PromptConfig(n_frames=1, stereo=False), 2), (PromptConfig(n_frames=0), 3)):
            parity_prompts.append(LabeledDataset(synth, cfg).get(i)[0])
        parity_prompts.append(build_prompt(synthetic_input(2, (480, 640), 16, seed=1),
                                           PromptConfig(n_frames=2, image_hw=(384, 384))))
        # d3 choice criteria are a dict keyed by option text: duplicate texts would merge options
        for p in parity_prompts:
            for q in p.questions:
                seen: dict[str, int] = {}
                for j, t in enumerate(q.option_texts):
                    seen[t] = seen.get(t, 0) + 1
                    if seen[t] > 1:
                        q.option_texts[j] = f"{t} (variant {seen[t]})"
            for q in p.questions:
                if q.key == "no_option":  # keep the option list in its state consistent with the choice texts
                    q.state = q.state.split("Available options:")[0] + "Available options:\n" + "\n".join(
                        f"- {t}" for t in p.question("choice").option_texts) if "Available options:" in q.state else q.state
    if args.model and args.parity:
        t0 = time.time()
        ref_ans, info = reference_answers(args.model, args.revision, parity_prompts)
        report["reference_runtime"] = {**info, "seconds": time.time() - t0}

    if args.tiny:
        from .model import TinyArbiter

        model, hw, lr, amp = TinyArbiter(), (64, 64), args.lr or 3e-3, False
    elif args.tiny_qwen:
        from .model import tiny_qwen_adapter

        model = tiny_qwen_adapter(readout_mode=args.readout_mode).add_lora(r=8, alpha=16, dropout=0.0)
        hw, lr, amp = (64, 64), args.lr or 3e-3, False
    else:
        if not args.model:
            ap.error("--model, --tiny or --tiny-qwen required")
        from .model import D3MiniAdapter

        # zero-shot (softmax, per_question, no LoRA) for parity; then switch to the training setup
        model = D3MiniAdapter.from_pretrained(args.model, revision=args.revision, readout_mode="per_question",
                                              q_mode="softmax")
        report["encoder_parity"] = {f"p{i}": encoder_parity(model, p) for i, p in enumerate(parity_prompts)}
        report["encoder_parity"]["ok"] = all(v["ok"] for v in report["encoder_parity"].values())
        if args.parity:
            report["runtime_parity"] = compare_answers(ref_ans, our_answers(model, parity_prompts), args.parity_tol)
            print(json.dumps({k: report["runtime_parity"][k] for k in ("ok", "max_abs_err", "top1_agreement",
                                                                        "per_prompt")}, indent=1))
        if args.parity_only:
            report["checks"] = {"encoder_parity": report["encoder_parity"]["ok"]}
            if "runtime_parity" in report:
                report["checks"]["runtime_parity"] = report["runtime_parity"]["ok"]
            report["passed"] = all(report["checks"].values())
            _finish(report, args)
        model.encoder.readout_mode = args.readout_mode
        model.q_mode = "sigmoid"
        model.choice_affine.requires_grad_(True)
        model.add_lora(r=args.lora_r, alpha=2 * args.lora_r, dropout=0.0)
        model.enable_gradient_checkpointing()
        hw, lr, amp = (256, 256), args.lr or 2e-4, True
    pcfg = PromptConfig(image_hw=hw, n_frames=2)
    ds = LabeledDataset(synth, pcfg)
    ds.items = ds.items[: args.n]
    t0 = time.time()
    report.update(run(model, ds, steps=args.steps, lr=lr, ratio=args.ratio, amp=amp))
    report["grad_check_seconds"] = time.time() - t0
    if "encoder_parity" in report:
        report["checks"]["encoder_parity"] = report["encoder_parity"]["ok"]
    if "runtime_parity" in report:
        report["checks"]["runtime_parity"] = report["runtime_parity"]["ok"]
    report["passed"] = all(report["checks"].values())
    _finish(report, args)


def _finish(report: dict, args) -> None:
    try:
        import torch

        if torch.cuda.is_available():
            report["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2**30
    except Exception:  # noqa: BLE001
        pass
    s = json.dumps(report, indent=2, default=float)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(s)
    summ = {"passed": report["passed"], "checks": report["checks"]}
    if "overfit" in report:
        summ["overfit"] = {k: report["overfit"][k] for k in ("first", "last", "ratio")}
    print(json.dumps(summ, indent=2))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
