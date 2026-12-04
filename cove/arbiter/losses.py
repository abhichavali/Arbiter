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
    happening: float = 0.0  # LFM3 option: the "what is happening" choice question (cross-entropy over its classes)

    def as_dict(self) -> dict[str, float]:
        return {"choice": self.choice, "on_track": self.on_track, "goal_reached": self.goal_reached,
                "no_option": self.no_option, "aux": self.aux, "happening": self.happening}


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


def ce_terms(head: HeadOutput, tgt: TargetBatch, q_mode: QMode, temps: dict[str, float] | None = None):
    """LFM3 option (``train.loss: ce``): cross-entropy of the answer read at each position, on the SAME readouts and
    soft targets as :func:`brier_terms` (same masks, per-prompt averaging and row weights).

    - choice, sigmoid modes: per-option binary cross-entropy -[y log q + (1 - y) log(1 - q)], q = sigmoid(score),
      averaged over each prompt's K presented options, then over prompts (d1's ``multiple`` answer is one yes/no read
      per option, so this is the cross-entropy of each read). softmax mode: cross-entropy against the soft targets
      normalised to sum 1 (rows whose targets are all 0 are skipped).
    - on_track / goal_reached / no_option: binary cross-entropy of P(yes) against the soft label.
    - aux (v4a rows): binary cross-entropy. Temperatures (if given) divide the scores exactly as in ``to_probs``.
    """
    import torch
    import torch.nn.functional as F

    from .heads import choice_scores

    temps = temps or {}
    s = choice_scores(head, q_mode) / float(temps.get("choice", 1.0))
    m = tgt.mask.to(s.device).float()
    y = tgt.q.to(s.device).float()
    if q_mode == "softmax":
        ys = y * m
        tot = ys.sum(-1, keepdim=True)
        logp = torch.log_softmax(s, dim=-1).masked_fill(m == 0, 0.0)
        per_prompt = -(ys / tot.clamp(min=1e-9) * logp).sum(-1)
        has = ((m.sum(-1) > 0) & (tot[:, 0] > 0)).float()
    else:
        bce = F.binary_cross_entropy_with_logits(s, y, reduction="none") * m
        per_prompt = bce.sum(-1) / m.sum(-1).clamp(min=1)
        has = (m.sum(-1) > 0).float()
    if tgt.row_weight is not None:
        has = has * tgt.row_weight.to(s.device).float()
    out = {"choice": (per_prompt * has).sum() / has.sum().clamp(min=1e-9 if tgt.row_weight is not None else 1)
           if has.sum() > 0 else None}
    t = torch.tensor([float(temps.get(k, 1.0)) for k in YESNO], device=head.yesno_logits.device)
    z = head.yesno_logits.float() / t
    yv = (tgt.yesno_valid if tgt.yesno_valid is not None else torch.ones_like(tgt.yesno, dtype=torch.bool))
    yv = yv.to(z.device).float()
    ybce = F.binary_cross_entropy_with_logits(z, tgt.yesno.to(z.device).float(), reduction="none") * yv
    for j, k in enumerate(YESNO):
        n = yv[:, j].sum()
        out[k] = ybce[:, j].sum() / n if n > 0 else None
    if head.aux_logits is not None and tgt.aux is not None:
        av = tgt.aux_valid.to(z.device).float()
        n = av.sum()
        abce = F.binary_cross_entropy_with_logits(head.aux_logits.float(), tgt.aux.to(z.device).float(),
                                                  reduction="none") * av
        out["aux"] = abce.sum() / n if n > 0 else None
    return out


def happening_term(head: HeadOutput, tgt: TargetBatch):
    """Cross-entropy of the "what is happening" choice (class-index targets, -1 = unlabeled); None if absent."""
    import torch.nn.functional as F

    hl, hy = head.happening_logits, tgt.happening
    if hl is None or hy is None:
        return None
    hy = hy.to(hl.device).long()
    if int((hy >= 0).sum()) == 0:
        return None
    return F.cross_entropy(hl.float(), hy, ignore_index=-1)


LOSSES = ("brier", "ce")


def decision_loss(head: HeadOutput, tgt: TargetBatch, q_mode: QMode, weights: LossWeights = LossWeights(),
                  temps: dict[str, float] | None = None, kind: str = "brier") -> LossOut:
    """``kind`` = ``brier`` (the v4b recipe; identical to :func:`brier_loss`) or ``ce`` (LFM3's cross-entropy,
    :func:`ce_terms`). A "what is happening" readout, when present, adds its cross-entropy (``weights.happening``)."""
    if kind not in LOSSES:
        raise ValueError(f"train.loss must be one of {LOSSES}, not {kind!r}")
    terms = brier_terms(head, tgt, q_mode, temps) if kind == "brier" else ce_terms(head, tgt, q_mode, temps)
    h = happening_term(head, tgt)
    if h is not None:
        terms["happening"] = h
    return _combine(terms, weights, head)


def _combine(terms: dict, weights: LossWeights, head: HeadOutput) -> LossOut:
    w = weights.as_dict()
    total = None
    for k, v in terms.items():
        if v is None or w[k] == 0:
            continue
        total = w[k] * v if total is None else total + w[k] * v
    if total is None:
        total = head.choice_logits.sum() * 0.0
    return LossOut(total=total, per_question={k: float(v.detach()) for k, v in terms.items() if v is not None})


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
    hap = None
    if targets and any(getattr(t, "happening", None) is not None for t in targets):
        hap = torch.tensor([-1 if getattr(t, "happening", None) is None else int(t.happening) for t in targets],
                           dtype=torch.long)
    return TargetBatch(q=torch.from_numpy(q), mask=torch.from_numpy(mask), yesno=torch.from_numpy(yn),
                       yesno_valid=torch.from_numpy(yv), aux=aux, aux_valid=aux_v, row_weight=rw, happening=hap)


def split_head(head: HeadOutput, B: int) -> tuple[HeadOutput, HeadOutput]:
    """A head over 2B rows (view 1 then view 2) -> two heads of B rows."""
    def part(sl):
        return HeadOutput(choice_logits=head.choice_logits[sl], choice_mask=head.choice_mask[sl],
                          yesno_logits=head.yesno_logits[sl], choice_affine=head.choice_affine,
                          aux_logits=None if head.aux_logits is None else head.aux_logits[sl],
                          happening_logits=None if head.happening_logits is None else head.happening_logits[sl])
    return part(slice(0, B)), part(slice(B, 2 * B))


def order_consistency(h1: HeadOutput, h2: HeadOutput, pis, q_mode: QMode):
    """Symmetric KL between the per-option Bernoulli reads of two option orders, after un-permuting view 2, plus
    the same for the three yes/no reads: SKL(p, q) = KL(p||q) + KL(q||p) = (p - q) * (logit p - logit q).
    Choice term: mean over each prompt's options, then over prompts. Returns (choice term, yes/no term)."""
    import torch

    from .heads import choice_scores

    s1, s2 = choice_scores(h1, q_mode), choice_scores(h2, q_mode)
    B, Kmax = s1.shape
    inv = torch.zeros(B, Kmax, dtype=torch.long, device=s1.device)
    for i, pi in enumerate(pis):
        for j, k in enumerate(pi):
            inv[i, k] = j  # view-1 option k sits at view-2 position j
    s2u = s2.gather(1, inv)
    m = h1.choice_mask.float()
    skl = (torch.sigmoid(s1) - torch.sigmoid(s2u)) * (s1 - s2u) * m
    c = (skl.sum(-1) / m.sum(-1).clamp(min=1)).mean()
    z1, z2 = h1.yesno_logits.float(), h2.yesno_logits.float()
    y = ((torch.sigmoid(z1) - torch.sigmoid(z2)) * (z1 - z2)).mean()
    return c, y
