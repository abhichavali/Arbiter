"""Resumable LoRA fine-tune of the Arbiter (Brier on soft labels).

Remote (RTX 5090)::

    python -m cove.arbiter.train_lora --config configs/arbiter.yaml \
        --train /persist/data/arbiter/train.jsonl --val /persist/data/arbiter/val.jsonl \
        --out /persist/runs/arbiter/lora_r16_v1 --smoke        # a few steps; measures s/example
    python -m cove.arbiter.train_lora ... (same args, no --smoke)  # full run; resumes if --out has checkpoints

CPU (tests / dry runs): add ``--tiny`` (TinyArbiter) or ``--tiny-qwen`` (random tiny Qwen3.5).

Cost discipline
---------------
- Before starting, the planned run time = examples * epochs * s/example (from
  ``<out>/smoke.json`` if a smoke run measured it, else ``train.est_sec_per_example``).
  If it exceeds ``gpu.max_hours_per_run`` (configs/budget.yaml, 12 h) the script
  REFUSES (exit 3): README says stop and ask the user.
- During the run, cumulative GPU-hours (including previous resumed segments) are
  checked every step; the run checkpoints and stops at the cap.
- Every checkpoint/end appends a line to the GPU ledger (``gpu.ledger_path``).
- Checkpoints every ``gpu.checkpoint_minutes`` (30) wall-clock minutes, on SIGTERM/SIGINT
  and at the end, to ``<out>/ckpt/step_XXXXXXX``. Put ``--out`` on the persistent volume.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .calibration import collect_logits, fit_temperatures, apply_temperatures, save_temperatures
from .dataset import LabeledDataset
from .losses import LOSSES, LossWeights, decision_loss, order_consistency, split_head
from .prompt import PromptConfig

REPO = Path(__file__).resolve().parents[2]


class BudgetExceeded(SystemExit):
    def __init__(self, msg: str):
        print(f"[train_lora] REFUSING: {msg}", file=sys.stderr)
        super().__init__(3)


def load_yaml(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text()) or {}


def prompt_config(cfg: dict) -> PromptConfig:
    p = dict(cfg.get("prompt", {}))
    if "image_hw" in p:
        p["image_hw"] = tuple(p["image_hw"])
    return PromptConfig(**p)


# --------------------------------------------------------------------------
class GpuLedger:
    def __init__(self, path: str | Path, run_id: str, job: str = "arbiter_lora"):
        self.path = Path(path)
        if not self.path.is_absolute():
            self.path = REPO / self.path
        self.run_id, self.job = run_id, job

    def append(self, event: str, gpu_hours_delta: float, gpu_hours_total: float, **extra) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "run_id": self.run_id, "job": self.job, "event": event,
               "gpu_hours_delta": round(gpu_hours_delta, 5), "gpu_hours_total": round(gpu_hours_total, 5),
               "host": socket.gethostname(), **extra}
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")


def plan_hours(n_examples: int, epochs: float, sec_per_example: float, max_steps: int | None = None,
               examples_per_step: int = 1) -> float:
    n = n_examples * epochs
    if max_steps is not None:
        n = min(n, max_steps * examples_per_step)
    return n * sec_per_example / 3600.0


def check_plan(hours: float, cap: float) -> None:
    if hours > cap:
        raise BudgetExceeded(f"planned {hours:.2f} GPU-h > cap {cap} GPU-h per run (configs/budget.yaml). "
                             "Stop and ask the user (README invariant); reduce epochs/examples or get approval.")


# --------------------------------------------------------------------------
def build_model(cfg: dict, args) -> Any:
    m = cfg.get("model", {})
    lcfg = cfg.get("lora", {})
    if args.tiny:
        from .model import TinyArbiter

        # same shapes as baselines.cnn_arbiter (TinyArbiter defaults); the CNN resizes to its own image_hw
        return TinyArbiter(q_mode="sigmoid", seed=cfg.get("train", {}).get("seed", 0))
    if args.tiny_qwen:
        from .model import tiny_qwen_adapter

        model = tiny_qwen_adapter(readout_mode=m.get("readout_mode", "per_question"), q_mode=m.get("q_mode", "sigmoid"))
    elif m.get("kind", "d3") == "d1":  # LiquidAI d1-2B (cove/arbiter/model_d1.py); its LoRA targets come from lora:
        from .model_d1 import d1_from_config

        if cfg.get("aux", {}).get("targets"):
            raise ValueError("model.kind d1 has no aux readout")
        model = d1_from_config(cfg)
    elif m.get("kind", "d3") == "glide":  # fastino GLiDE-2B (cove/arbiter/model_glide.py); LoRA targets from lora:
        from .model_glide import glide_from_config

        if cfg.get("aux", {}).get("targets"):
            raise ValueError("model.kind glide has no aux readout")
        if m.get("happening_question"):
            raise NotImplementedError("model.happening_question is implemented for model.kind d1 only")
        model = glide_from_config(cfg)
    elif m.get("kind", "d3") != "d3":
        raise ValueError(f"unknown model.kind {m.get('kind')!r} (d3 | d1 | glide)")
    else:
        from .model import D3MiniAdapter

        model = D3MiniAdapter.from_pretrained(m.get("repo", "vllm-sr/d3-mini"), revision=m.get("revision"),
                                              device=m.get("device", "cuda:0"),
                                              readout_mode=m.get("readout_mode", "per_question"),
                                              q_mode=m.get("q_mode", "sigmoid"), cache_dir=m.get("cache_dir"))
    model.add_lora(r=lcfg.get("r", 16), alpha=lcfg.get("alpha", 32), dropout=lcfg.get("dropout", 0.05),
                   **({"target_modules": lcfg["target_modules"]} if "target_modules" in lcfg else {}))
    aux_names = cfg.get("aux", {}).get("targets", [])
    if aux_names:  # v4a: training-only privileged readout rows
        model.add_aux_head(len(aux_names))
    return model


def aux_eval(model, ds: LabeledDataset, batch_size: int) -> dict:
    """v4a: per-target val accuracy / Brier / base rate of the training-only aux readout."""
    import torch

    if not ds.aux_names or getattr(model, "aux_head", None) is None:
        return {}
    was = model.training
    model.eval()
    P, Y, V = [], [], []
    with torch.no_grad():
        for prompts, tgt in ds.batches(batch_size, None, shuffle=False, augment=False):
            head = model(model.encode(prompts))
            P.append(torch.sigmoid(head.aux_logits.float()).cpu().numpy())
            Y.append(tgt.aux.numpy())
            V.append(tgt.aux_valid.numpy())
    model.train(was)
    P, Y, V = np.concatenate(P), np.concatenate(Y), np.concatenate(V)
    out = {}
    for j, k in enumerate(ds.aux_names):
        v = V[:, j]
        if v.sum() == 0:
            continue
        p, y = P[v, j], Y[v, j]
        pos, neg = p[y > 0.5], p[y <= 0.5]
        auc = float("nan")
        if len(pos) and len(neg):  # Mann-Whitney AUC (ties count half)
            auc = float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))
        out[k] = {"n": int(v.sum()), "acc": float(((p > 0.5) == (y > 0.5)).mean()), "auc": auc,
                  "brier": float(((p - y) ** 2).mean()),
                  "base_rate": float(y.mean()), "majority_acc": float(max(y.mean(), 1 - y.mean()))}
    return out


def happening_eval(model, ds: LabeledDataset, batch_size: int) -> dict:
    """LFM3 option: val accuracy / confusion of the "what is happening" readout vs the majority class."""
    import torch

    was = model.training
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for prompts, tgt in ds.batches(batch_size, None, shuffle=False, augment=False):
            head = model(model.encode(prompts))
            P.append(head.happening_logits.float().argmax(-1).cpu().numpy())
            Y.append(tgt.happening.numpy())
    model.train(was)
    P, Y = np.concatenate(P), np.concatenate(Y)
    v = Y >= 0
    if not v.any():
        return {"n": 0}
    C = int(max(P.max(), Y.max())) + 1
    conf = np.zeros((C, C), int)
    for y, p in zip(Y[v], P[v]):
        conf[y, p] += 1
    maj = np.bincount(Y[v]).max() / v.sum()
    return {"n": int(v.sum()), "acc": float((P[v] == Y[v]).mean()), "majority_acc": float(maj),
            "confusion_true_by_pred": conf.tolist()}


@dataclass
class TrainState:
    step: int = 0  # optimizer steps
    epoch: int = 0
    batch_in_epoch: int = 0
    gpu_seconds: float = 0.0  # cumulative over resumed segments
    best_val: float = float("inf")
    history: list = field(default_factory=list)


def _ckpt_dir(out: Path) -> Path:
    return out / "ckpt"


def save_checkpoint(out: Path, model, opt, sched, st: TrainState, rng: np.random.Generator, keep: int = 2) -> Path:
    import torch

    d = _ckpt_dir(out) / f"step_{st.step:07d}"
    tmp = d.with_name(d.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    model.save_lora(tmp)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict() if sched else None,
                "state": st.__dict__, "rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state()}, tmp / "trainer.pt")
    if d.exists():
        import shutil

        shutil.rmtree(d)
    tmp.rename(d)
    (_ckpt_dir(out) / "LATEST").write_text(d.name)
    olds = sorted(p for p in _ckpt_dir(out).glob("step_*") if p.is_dir() and not p.name.endswith(".tmp"))
    for p in olds[:-keep]:
        import shutil

        shutil.rmtree(p, ignore_errors=True)
    return d


def load_checkpoint(out: Path, model, opt, sched) -> tuple[TrainState, dict] | None:
    import torch

    latest = _ckpt_dir(out) / "LATEST"
    if not latest.exists():
        return None
    d = _ckpt_dir(out) / latest.read_text().strip()
    model.load_lora(d)
    ck = torch.load(d / "trainer.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(ck["opt"])
    if sched is not None and ck.get("sched"):
        sched.load_state_dict(ck["sched"])
    torch.set_rng_state(ck["torch_rng"])
    return TrainState(**ck["state"]), ck["rng"]


def evaluate(model, ds: LabeledDataset, batch_size: int, q_mode: str, temps=None) -> dict:
    from cove.eval.metrics import arbiter_metrics

    ls = collect_logits(model, ds.batches(batch_size, None, shuffle=False, augment=False), q_mode)
    q, yn = apply_temperatures(ls, temps or {})
    met = arbiter_metrics(q, ls.q, ls.mask, yn, ls.yesno_y, ls.yesno_valid)
    met["brier_total"] = float(np.mean([met["choice"]["brier"]] + [met[k]["brier"] for k in
                                       ("on_track", "goal_reached", "no_option") if np.isfinite(met[k]["brier"])]))
    return met, ls


def train(cfg: dict, budget: dict, args, model=None) -> dict:
    import torch

    t_cfg = cfg.get("train", {})
    gpu_cfg = budget.get("gpu", {})
    cap_h = float(gpu_cfg.get("max_hours_per_run", 12))
    ckpt_min = float(gpu_cfg.get("checkpoint_minutes", 30))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(t_cfg.get("seed", 0))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pcfg = prompt_config(cfg)
    aux_names = cfg.get("aux", {}).get("targets", [])
    rrw = float(t_cfg.get("recovery_row_weight", 1.0))  # 1 = the v4b recipe (validation sweep knob)
    if str(t_cfg.get("loss", "brier")) not in LOSSES:
        raise ValueError(f"train.loss must be one of {LOSSES}, not {t_cfg.get('loss')!r}")
    hap = bool(cfg.get("model", {}).get("happening_question", False))  # LFM3 option (model_d1 / model_glide)
    dkw = {"happening": True} if hap else {}
    train_ds = (LabeledDataset(args.train, pcfg, aux_names=aux_names, recovery_row_weight=rrw, **dkw) if rrw != 1.0
                else LabeledDataset(args.train, pcfg, aux_names=aux_names, **dkw))
    val_ds = LabeledDataset(args.val, pcfg, aux_names=aux_names, **dkw) if args.val else None
    bs, accum = int(t_cfg.get("batch_size", 2)), int(t_cfg.get("grad_accum", 4))
    epochs = float(t_cfg.get("epochs", 1))
    max_steps = t_cfg.get("max_steps")
    if args.smoke:
        max_steps = int(t_cfg.get("smoke_steps", 5))
    if args.max_steps is not None:
        max_steps = args.max_steps

    # ---- plan & refuse over cap ----
    mode = cfg.get("model", {}).get("readout_mode", "per_question")
    spe = float(t_cfg.get(f"est_sec_per_example_{mode}", t_cfg.get("est_sec_per_example", 1.2)))
    smoke_file = out / "smoke.json"
    if smoke_file.exists() and not args.smoke:
        spe = float(json.loads(smoke_file.read_text())["sec_per_example"])
    planned = plan_hours(len(train_ds), epochs, spe, max_steps, bs * accum)
    print(f"[train_lora] {len(train_ds)} train examples, plan {planned:.2f} GPU-h at {spe:.2f} s/example "
          f"(cap {cap_h} h)")
    check_plan(planned, cap_h)

    model = model if model is not None else build_model(cfg, args)
    if t_cfg.get("init_adapter"):  # continue from a finished adapter (LoRA + choice affine); optimizer starts fresh
        model.load_lora(t_cfg["init_adapter"])
        print(f"[train_lora] initialised from adapter {t_cfg['init_adapter']}")
    oc_w = float(t_cfg.get("order_consistency", 0.0))  # 0 = off (the v4b recipe)
    dev = model.device
    on_cuda = getattr(dev, "type", "cpu") == "cuda"
    if t_cfg.get("gradient_checkpointing", True):
        model.enable_gradient_checkpointing()
    params = [p for n, p in model.named_parameters()
              if p.requires_grad and "choice_affine" not in n and not n.startswith("aux_head.")]
    groups = [{"params": params, "lr": float(t_cfg.get("lr", 1e-4)),
               "weight_decay": float(t_cfg.get("weight_decay", 0.0))}]
    if getattr(model, "aux_head", None) is not None:
        groups.append({"params": list(model.aux_head.parameters()), "lr": float(t_cfg.get("aux_lr", 1e-3)),
                       "weight_decay": 0.0})
    if getattr(model, "choice_affine", None) is not None and model.choice_affine.requires_grad:
        groups.append({"params": [model.choice_affine], "lr": float(t_cfg.get("affine_lr", 1e-2)), "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    steps_per_epoch = max(1, math.ceil(len(train_ds) / bs / accum))
    total_steps = int(max_steps) if max_steps is not None else int(math.ceil(epochs * steps_per_epoch))
    warm = int(t_cfg.get("warmup_steps", 0))
    def lr_lambda(s: int) -> float:  # linear warmup, cosine decay to 0
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total_steps - warm))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    st = TrainState()
    resumed = None if args.smoke else load_checkpoint(out, model, opt, sched)
    if resumed:
        st, rng_state = resumed
        rng.bit_generator.state = rng_state
        print(f"[train_lora] resumed at step {st.step} (epoch {st.epoch}, {st.gpu_seconds / 3600:.2f} GPU-h so far)")
    ledger = GpuLedger(args.ledger or gpu_cfg.get("ledger_path", "runs/gpu_ledger.jsonl"), run_id=out.name)
    weights = LossWeights(**cfg.get("loss_weights", {}))
    loss_kind = str(t_cfg.get("loss", "brier"))  # brier = the v4b recipe; ce = LFM3's cross-entropy (losses.ce_terms)
    q_mode = getattr(model, "q_mode", "sigmoid")
    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=on_cuda and bool(t_cfg.get("bf16", True)))

    stop = {"flag": False}

    def _sig(signum, frame):
        stop["flag"] = True

    old = {s: signal.signal(s, _sig) for s in (signal.SIGTERM, signal.SIGINT)}
    seg_start = time.time()
    last_ckpt = time.time()
    last_ledger_secs = st.gpu_seconds
    n_examples_seen = 0
    log_f = (out / "train_log.jsonl").open("a")
    model.train()
    clip = float(t_cfg.get("grad_clip", 1.0))
    all_params = [p for g in groups for p in g["params"]]

    def _lookahead(it):
        """yield (item, is_last) so a partial accumulation can be flushed at the epoch end."""
        it = iter(it)
        prev = next(it, None)
        while prev is not None:
            nxt = next(it, None)
            yield prev, nxt is None
            prev = nxt

    try:
        while st.step < total_steps and not stop["flag"]:
            batches = (train_ds.pair_batches(bs, rng) if oc_w > 0
                       else train_ds.batches(bs, rng, shuffle=True, augment=True))
            for _ in range(st.batch_in_epoch):  # skip consumed micro-batches when resuming mid-epoch
                next(batches, None)
            # micro-batches accumulated since the last optimizer step. Checkpoints are written right after a
            # step, so a resumed run starts at 0. An epoch shorter than grad_accum (or its tail) is flushed at
            # the epoch end, so the optimizer always steps and no gradient leaks into the next epoch.
            pending = 0
            n_micro = 0
            for item, last in _lookahead(batches):
                if oc_w > 0:  # order-consistency: both views in one forward (2B rows)
                    prompts, tgt, tgt2, pis = item
                    with amp:
                        head = model(model.encode(prompts))
                    h1, h2 = split_head(head, len(pis))
                    lo = decision_loss(h1, tgt, q_mode, weights, kind=loss_kind)
                    lo2 = decision_loss(h2, tgt2, q_mode, weights, kind=loss_kind)
                    oc_c, oc_y = order_consistency(h1, h2, pis, q_mode)
                    lo.total = 0.5 * (lo.total + lo2.total) + oc_w * (oc_c + oc_y)
                    lo.per_question.update(oc_choice=float(oc_c.detach()), oc_yesno=float(oc_y.detach()))
                    prompts = prompts[: len(pis)]
                else:
                    prompts, tgt = item
                    with amp:
                        head = model(model.encode(prompts))
                    lo = decision_loss(head, tgt, q_mode, weights, kind=loss_kind)
                (lo.total / accum).backward()
                pending += 1
                n_micro += 1
                st.batch_in_epoch += 1
                n_examples_seen += len(prompts)
                if pending < accum and not last:
                    continue
                if pending < accum:  # partial accumulation: rescale to a mean over the micro-batches seen
                    for p_ in all_params:
                        if p_.grad is not None:
                            p_.grad.mul_(accum / pending)
                pending = 0
                gn = torch.nn.utils.clip_grad_norm_(all_params, clip)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                st.step += 1
                now = time.time()
                st.gpu_seconds += now - seg_start
                seg_start = now
                if st.step % int(t_cfg.get("log_every", 10)) == 0 or args.smoke:
                    rec = {"step": st.step, "loss": float(lo.total.detach()), **lo.per_question,
                           "grad_norm": float(gn), "lr": sched.get_last_lr()[0], "gpu_h": st.gpu_seconds / 3600}
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    print(f"[train_lora] {rec}")
                if val_ds is not None and not args.smoke and st.step % int(t_cfg.get("eval_every", 200)) == 0:
                    met, _ = evaluate(model, val_ds, bs, q_mode)
                    model.train()
                    st.history.append({"step": st.step, "val_brier": met["brier_total"],
                                       "val_top1": met["choice"]["top1"]})
                    if aux_names:
                        st.history[-1]["aux"] = {k: {"acc": round(v["acc"], 3), "auc": round(v["auc"], 3),
                                                     "base": round(v["majority_acc"], 3)}
                                                 for k, v in aux_eval(model, val_ds, bs).items()}
                    print(f"[train_lora] val {st.history[-1]}")
                    log_f.write(json.dumps({"val": True, **st.history[-1]}) + "\n")  # val curve in train_log.jsonl
                    log_f.flush()
                    best = min((h["val_brier"] for h in st.history[:-1]), default=float("inf"))
                    if st.history[-1]["val_brier"] < best:  # keep the best-on-val adapter (selection, not training)
                        model.save_lora(out / "best")
                        (out / "best" / "best_step.json").write_text(json.dumps(st.history[-1]))
                if st.gpu_seconds / 3600 >= cap_h:
                    print(f"[train_lora] hit GPU-hour cap {cap_h}; checkpointing and stopping (ask the user).")
                    stop["flag"] = True
                if now - last_ckpt >= ckpt_min * 60 or stop["flag"]:
                    save_checkpoint(out, model, opt, sched, st, rng, int(t_cfg.get("keep_checkpoints", 2)))
                    ledger.append("checkpoint", (st.gpu_seconds - last_ledger_secs) / 3600, st.gpu_seconds / 3600,
                                  step=st.step)
                    last_ledger_secs = st.gpu_seconds
                    last_ckpt = now
                if st.step >= total_steps or stop["flag"]:
                    break
            else:
                st.epoch += 1
                st.batch_in_epoch = 0
                if n_micro == 0:  # empty dataset (or resumed exactly at an epoch end of an empty skip)
                    if len(train_ds) == 0:
                        raise ValueError("training set is empty")
                continue
            break
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        log_f.close()
    st.gpu_seconds += time.time() - seg_start
    result: dict = {"steps": st.step, "gpu_hours": st.gpu_seconds / 3600, "examples_seen": n_examples_seen}
    if args.smoke:
        spe_meas = st.gpu_seconds / max(1, n_examples_seen)
        smoke_file.write_text(json.dumps({"sec_per_example": spe_meas, "steps": st.step,
                                          "examples": n_examples_seen, "gpu_seconds": st.gpu_seconds,
                                          "peak_vram_gb": (torch.cuda.max_memory_allocated() / 2**30) if on_cuda else 0.0}))
        result["sec_per_example"] = spe_meas
        full_plan = plan_hours(len(train_ds), epochs, spe_meas)
        result["full_run_plan_gpu_h"] = full_plan
        print(f"[train_lora] smoke: {spe_meas:.3f} s/example -> full run plan {full_plan:.2f} GPU-h "
              f"({'OK' if full_plan <= cap_h else 'OVER CAP: ask user'})")
        ledger.append("smoke", (st.gpu_seconds - last_ledger_secs) / 3600, st.gpu_seconds / 3600, step=st.step)
        return result
    final = save_checkpoint(out, model, opt, sched, st, rng, int(t_cfg.get("keep_checkpoints", 2)))
    ledger.append("end", (st.gpu_seconds - last_ledger_secs) / 3600, st.gpu_seconds / 3600, step=st.step)
    model.save_lora(out / "final")
    if val_ds is not None and len(val_ds) > 0:
        met0, ls = evaluate(model, val_ds, bs, q_mode)
        temps = fit_temperatures(ls, cfg.get("calibration", {}).get("objective", "nll"))
        save_temperatures(temps, out / "final" / "temperatures.json", {"val": str(args.val), "step": st.step})
        q, yn = apply_temperatures(ls, temps)
        from cove.eval.metrics import arbiter_metrics

        met1 = arbiter_metrics(q, ls.q, ls.mask, yn, ls.yesno_y, ls.yesno_valid)
        (out / "final" / "val_metrics.json").write_text(json.dumps({"uncalibrated": met0, "calibrated": met1,
                                                                     "temperatures": temps}, indent=2))
        result.update(val_uncal=met0["brier_total"], val_top1=met1["choice"]["top1"], temps=temps,
                      val_ece_choice=met1["choice"]["ece"])
        if hap:
            hm = happening_eval(model, val_ds, bs)
            (out / "final" / "happening_val_metrics.json").write_text(json.dumps(hm, indent=2))
            result["happening_val"] = hm
        if aux_names:
            aux_met = aux_eval(model, val_ds, bs)
            (out / "final" / "aux_val_metrics.json").write_text(json.dumps(aux_met, indent=2))
            result["aux_val"] = aux_met
    result["checkpoint"] = str(final)
    print(f"[train_lora] done {result}")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs/arbiter.yaml"))
    ap.add_argument("--budget", default=str(REPO / "configs/budget.yaml"))
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--out", required=True, help="run dir on the PERSISTENT volume")
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--smoke", action="store_true", help="run train.smoke_steps steps, measure s/example, exit")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--tiny", action="store_true", help="CPU TinyArbiter stand-in")
    ap.add_argument("--tiny-qwen", action="store_true", help="CPU random tiny Qwen3.5 + LoRA")
    args = ap.parse_args(argv)
    res = train(load_yaml(args.config), load_yaml(args.budget), args)
    print(json.dumps(res, default=str))


if __name__ == "__main__":
    main()
