"""Per-question temperature refit on a validation set (README: "Per-question temperature refit").

One scalar temperature per question (choice, on_track, goal_reached, no_option)
fitted with LBFGS on log T, minimising NLL (binary cross-entropy on soft labels;
soft cross-entropy for the softmax choice readout) or Brier. Fitted on raw
logits collected once from the frozen model, so a refit costs milliseconds.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numpy as np

from .heads import QUESTIONS, YESNO, HeadOutput, QMode, TargetBatch, choice_scores

Objective = Literal["nll", "brier"]


@dataclass
class LogitSet:
    """Raw scores collected over a val set (numpy)."""

    choice: np.ndarray  # (N, Kmax) pre-temperature choice scores (choice_scores output)
    mask: np.ndarray  # (N, Kmax) bool
    q: np.ndarray  # (N, Kmax) soft labels
    yesno: np.ndarray  # (N, 3) log-odds
    yesno_y: np.ndarray  # (N, 3) soft labels
    yesno_valid: np.ndarray  # (N, 3) bool
    q_mode: str = "sigmoid"

    @staticmethod
    def concat(parts: list["LogitSet"]) -> "LogitSet":
        K = max(p.choice.shape[1] for p in parts)

        def pad(a, fill):
            out = np.full((a.shape[0], K), fill, dtype=a.dtype)
            out[:, : a.shape[1]] = a
            return out

        return LogitSet(
            choice=np.concatenate([pad(p.choice, 0.0) for p in parts]),
            mask=np.concatenate([pad(p.mask, False) for p in parts]),
            q=np.concatenate([pad(p.q, 0.0) for p in parts]),
            yesno=np.concatenate([p.yesno for p in parts]),
            yesno_y=np.concatenate([p.yesno_y for p in parts]),
            yesno_valid=np.concatenate([p.yesno_valid for p in parts]),
            q_mode=parts[0].q_mode,
        )


def logits_from_head(head: HeadOutput, tgt: TargetBatch, q_mode: QMode) -> LogitSet:
    s = choice_scores(head, q_mode).detach().float().cpu().numpy()
    mask = head.choice_mask.cpu().numpy()
    s = np.where(mask, s, 0.0)
    yv = tgt.yesno_valid.cpu().numpy() if tgt.yesno_valid is not None else np.ones_like(tgt.yesno.numpy(), bool)
    return LogitSet(choice=s, mask=mask, q=tgt.q.cpu().numpy(), yesno=head.yesno_logits.detach().float().cpu().numpy(),
                    yesno_y=tgt.yesno.cpu().numpy(), yesno_valid=yv, q_mode=q_mode)


def _fit_one(loss_fn, init: float = 1.0, max_iter: int = 100) -> float:
    import torch

    log_t = torch.tensor([float(np.log(init))], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = loss_fn(torch.exp(log_t).clamp(1e-2, 1e2))
        loss.backward()
        return loss

    opt.step(closure)
    t = float(torch.exp(log_t.detach()).clamp(1e-2, 1e2))
    return t if np.isfinite(t) else 1.0


def _binary(z, y, objective):
    import torch

    def f(T):
        p = torch.sigmoid(z / T)
        if objective == "brier":
            return ((p - y) ** 2).mean()
        return torch.nn.functional.binary_cross_entropy_with_logits(z / T, y)

    return f


def fit_temperatures(ls: LogitSet, objective: Objective = "nll") -> dict[str, float]:
    import torch

    temps: dict[str, float] = {}
    m = torch.from_numpy(ls.mask)
    z = torch.from_numpy(ls.choice).double()
    y = torch.from_numpy(ls.q).double()
    if m.any():
        if ls.q_mode == "softmax":
            def f(T):
                s = (z / T).masked_fill(~m, -1e30)
                logp = torch.log_softmax(s, -1)
                if objective == "brier":
                    p = torch.softmax(s, -1)
                    return (((p - y) ** 2) * m).sum() / m.sum()
                tgt = (y * m) / (y * m).sum(-1, keepdim=True).clamp(min=1e-9)
                return -(tgt * logp.masked_fill(~m, 0.0)).sum(-1).mean()

            temps["choice"] = _fit_one(f)
        else:
            temps["choice"] = _fit_one(_binary(z[m], y[m], objective))
    for j, k in enumerate(YESNO):
        v = torch.from_numpy(ls.yesno_valid[:, j])
        if v.sum() >= 2:
            temps[k] = _fit_one(_binary(torch.from_numpy(ls.yesno[:, j]).double()[v],
                                        torch.from_numpy(ls.yesno_y[:, j]).double()[v], objective))
        else:
            temps[k] = 1.0
    return temps


def apply_temperatures(ls: LogitSet, temps: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """-> (q (N,Kmax) zeros outside mask, yesno probs (N,3))."""
    from .heads import np_sigmoid

    s = ls.choice / temps.get("choice", 1.0)
    if ls.q_mode == "softmax":
        s = np.where(ls.mask, s, -np.inf)
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        q = e / e.sum(-1, keepdims=True)
    else:
        q = np_sigmoid(s)
    q = np.where(ls.mask, q, 0.0)
    t = np.array([temps.get(k, 1.0) for k in YESNO])
    return q, np_sigmoid(ls.yesno / t)


def save_temperatures(temps: dict[str, float], path: str | Path, meta: dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"temperatures": {k: float(temps.get(k, 1.0)) for k in QUESTIONS}, "meta": meta or {}},
                            indent=2))


def load_temperatures(path: str | Path) -> dict[str, float]:
    return {k: float(v) for k, v in json.loads(Path(path).read_text())["temperatures"].items()}


def collect_logits(model, batches: Iterable, q_mode: QMode) -> LogitSet:
    """Run ``model`` over (prompts, TargetBatch) pairs without grad and collect raw scores."""
    import torch

    parts = []
    model.eval()
    with torch.no_grad():
        for prompts, tgt in batches:
            head = model(model.encode(prompts))
            parts.append(logits_from_head(head, tgt, q_mode))
    return LogitSet.concat(parts)
