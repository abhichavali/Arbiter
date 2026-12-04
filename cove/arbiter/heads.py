"""Model-agnostic head outputs and the logits -> probabilities map.

Every Arbiter head model (the d3-mini adapter, the TinyArbiter CPU stand-in, the
CNN baseline) returns a :class:`HeadOutput`; losses, calibration and inference
all go through :func:`to_probs` so there is exactly one definition of how a
logit becomes a probability.

Questions
---------
- ``choice``: one logit per presented option (``choice_logits``, padded to
  ``Kmax`` with ``choice_mask``).
- ``on_track``, ``goal_reached``, ``no_option``: one log-odds each
  (``yesno_logits[:, j]`` in :data:`YESNO` order).

q modes (how per-option logits become ``q``)
-------------------------------------------
- ``softmax``: q = softmax(z / T) over valid options. Sums to 1. This is the
  d3-mini native readout ("which option is right"), used zero-shot.
- ``sigmoid``: q_k = sigmoid((a * z_k + b) / T), independent per option (what
  ``ArbiterOutput.q`` and the soft labels Q_hat(s, k) mean). ``a, b`` are a
  learnable affine (``choice_affine``), trained with the LoRA.
- ``sigmoid_lognorm``: like ``sigmoid`` on ``log_softmax(z)``; starts out close
  to the softmax readout, useful as an init for fine-tuning from zero-shot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

QMode = Literal["softmax", "sigmoid", "sigmoid_lognorm"]
YESNO = ("on_track", "goal_reached", "no_option")
QUESTIONS = ("choice",) + YESNO


@dataclass
class HeadOutput:
    """Raw (uncalibrated) logits from one batched forward pass over B prompts."""

    choice_logits: "torch.Tensor"  # (B, Kmax) float32, arbitrary values where ~mask  # noqa: F821
    choice_mask: "torch.Tensor"  # (B, Kmax) bool
    yesno_logits: "torch.Tensor"  # (B, 3) float32 log-odds in YESNO order
    choice_affine: "torch.Tensor | None" = None  # (2,) [a, b] for sigmoid modes
    aux_logits: "torch.Tensor | None" = None  # (B, A) training-only auxiliary log-odds (v4a); never used at deploy
    happening_logits: "torch.Tensor | None" = None  # (B, C) "what is happening" class scores (LFM3 option); not used by the Switcher


@dataclass
class TargetBatch:
    """Soft labels aligned with a HeadOutput (presented option order)."""

    q: "torch.Tensor"  # (B, Kmax) in [0, 1]; ignored where ~mask
    mask: "torch.Tensor"  # (B, Kmax) bool
    yesno: "torch.Tensor"  # (B, 3) in [0, 1]
    yesno_valid: "torch.Tensor | None" = None  # (B, 3) bool; e.g. on_track undefined if nothing runs
    aux: "torch.Tensor | None" = None  # (B, A) privileged auxiliary targets in {0, 1} (training only)
    aux_valid: "torch.Tensor | None" = None  # (B, A) bool
    row_weight: "torch.Tensor | None" = None  # (B,) choice-loss row weights; None = all 1 (the v4b recipe)
    happening: "torch.Tensor | None" = None  # (B,) long class index of the "what is happening" label, -1 = none


def choice_scores(head: HeadOutput, q_mode: QMode):
    """Pre-temperature per-option scores (B, Kmax) with -inf outside the mask (softmax mode)."""
    import torch

    z = head.choice_logits.float()
    neg = torch.finfo(z.dtype).min
    if q_mode == "softmax":
        return z.masked_fill(~head.choice_mask, neg)
    if q_mode == "sigmoid_lognorm":
        z = torch.log_softmax(z.masked_fill(~head.choice_mask, neg), dim=-1)
    elif q_mode != "sigmoid":
        raise ValueError(f"unknown q_mode {q_mode!r}")
    if head.choice_affine is not None:
        a, b = head.choice_affine[0], head.choice_affine[1]
        z = a * z + b
    return z.masked_fill(~head.choice_mask, 0.0)


def to_probs(head: HeadOutput, q_mode: QMode, temps: "dict[str, float] | None" = None):
    """Torch probabilities: q (B, Kmax) (0 outside mask) and yesno (B, 3).

    ``temps`` maps question name -> temperature (default 1). Differentiable.
    """
    import torch

    temps = temps or {}
    s = choice_scores(head, q_mode) / float(temps.get("choice", 1.0))
    if q_mode == "softmax":
        q = torch.softmax(s, dim=-1)
    else:
        q = torch.sigmoid(s)
    q = q * head.choice_mask
    t = torch.tensor([float(temps.get(k, 1.0)) for k in YESNO], device=head.yesno_logits.device)
    yn = torch.sigmoid(head.yesno_logits.float() / t)
    return q, yn


def np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
