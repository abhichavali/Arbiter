"""Brier loss on soft labels, per question, with masking for variable K.

Brier = mean over valid entries of (p - y)^2 with y the soft label in [0, 1]
(Q_hat from branching for options, soft yes/no labels for the others). The
choice term averages over each prompt's K presented options, then over prompts,
so prompts with many options do not dominate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .heads import YESNO, HeadOutput, QMode, TargetBatch, to_probs


@dataclass
class LossWeights:
    choice: float = 1.0
    on_track: float = 0.5
    goal_reached: float = 0.5
    no_option: float = 0.5
    aux: float = 0.0  # training-only privileged auxiliary targets (v4a); Brier like the others

    def as_dict(self) -> dict[str, float]:
        return {"choice": self.choice, "on_track": self.on_track, "goal_reached": self.goal_reached,
                "no_option": self.no_option, "aux": self.aux}


@dataclass
class LossOut:
    total: "object"  # torch scalar
    per_question: dict[str, float] = field(default_factory=dict)  # detached floats (Brier per question)


def brier_terms(head: HeadOutput, tgt: TargetBatch, q_mode: QMode, temps: dict[str, float] | None = None):
    """Per-question Brier as torch scalars (differentiable). Questions with no valid entry -> None."""
    import torch

    q, yn = to_probs(head, q_mode, temps)
    m = tgt.mask.to(q.device).float()
    se = (q - tgt.q.to(q.device).float()) ** 2 * m
    per_prompt = se.sum(-1) / m.sum(-1).clamp(min=1)
    has = (m.sum(-1) > 0).float()
    if tgt.row_weight is not None:  # optional row weights (validation sweep); None keeps the recipe's plain mean
        has = has * tgt.row_weight.to(q.device).float()
    out = {"choice": (per_prompt * has).sum() / has.sum().clamp(min=1e-9 if tgt.row_weight is not None else 1)
           if has.sum() > 0 else None}
    yv = (tgt.yesno_valid if tgt.yesno_valid is not None else torch.ones_like(tgt.yesno, dtype=torch.bool))
    yv = yv.to(yn.device).float()
    yse = (yn - tgt.yesno.to(yn.device).float()) ** 2 * yv
    for j, k in enumerate(YESNO):
        n = yv[:, j].sum()
        out[k] = yse[:, j].sum() / n if n > 0 else None
    if head.aux_logits is not None and tgt.aux is not None:
        av = tgt.aux_valid.to(yn.device).float()
        pa = torch.sigmoid(head.aux_logits.float())
        n = av.sum()
        out["aux"] = (((pa - tgt.aux.to(yn.device).float()) ** 2) * av).sum() / n if n > 0 else None
    return out


def brier_loss(head: HeadOutput, tgt: TargetBatch, q_mode: QMode, weights: LossWeights = LossWeights(),
               temps: dict[str, float] | None = None) -> LossOut:
    terms = brier_terms(head, tgt, q_mode, temps)
    w = weights.as_dict()
    total = None
    for k, v in terms.items():
        if v is None or w[k] == 0:
            continue
        total = w[k] * v if total is None else total + w[k] * v
    if total is None:
        import torch

        total = head.choice_logits.sum() * 0.0
    return LossOut(total=total, per_question={k: float(v.detach()) for k, v in terms.items() if v is not None})


def collate_targets(targets, Kmax: int | None = None) -> TargetBatch:
    """list[PromptTargets] -> padded TargetBatch."""
    import numpy as np
    import torch

    Kmax = Kmax or max(len(t.q) for t in targets)
    q = np.zeros((len(targets), Kmax), np.float32)
    mask = np.zeros((len(targets), Kmax), bool)
    for i, t in enumerate(targets):
        q[i, : len(t.q)] = t.q
        mask[i, : len(t.q)] = True
    yn = np.stack([t.yesno for t in targets]).astype(np.float32)
    yv = np.stack([t.yesno_valid for t in targets])
    aux = aux_v = None
    if targets and all(t.aux is not None for t in targets):
        aux = torch.from_numpy(np.stack([t.aux for t in targets]).astype(np.float32))
        aux_v = torch.from_numpy(np.stack([t.aux_valid for t in targets]))
    rw = None
    if any(getattr(t, "row_weight", 1.0) != 1.0 for t in targets):
        rw = torch.tensor([float(getattr(t, "row_weight", 1.0)) for t in targets])
    return TargetBatch(q=torch.from_numpy(q), mask=torch.from_numpy(mask), yesno=torch.from_numpy(yn),
                       yesno_valid=torch.from_numpy(yv), aux=aux, aux_valid=aux_v, row_weight=rw)
