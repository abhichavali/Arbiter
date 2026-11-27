"""Baselines implementing the same ``Arbiter`` protocol (README "Baselines").

Ready here:
- :func:`cnn_arbiter`        small CNN over stereo frames + option text embeddings (CPU-trainable).
- :class:`SigLIPFeatureHead` frozen SigLIP image features + small head (lazy import; REMOTE: downloads SigLIP).
- :func:`zero_shot_d3_mini`  the d3-mini adapter without LoRA, native softmax readout.

Re-exported from cove/eval/baselines.py (need the simulator / planner):
- :class:`GreedyForesightArbiter`, :class:`OracleSwitchingArbiter`, :class:`VLMOnly1HzArbiter`.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from cove.core.types import ArbiterInput, ArbiterOutput

from .model import TINY_CNN_EMB, TINY_CNN_IMAGE_HW, TINY_CNN_WIDTH, TinyArbiter, VLMArbiter
from .prompt import PromptConfig


def cnn_arbiter(width: int = TINY_CNN_WIDTH, emb: int = TINY_CNN_EMB, image_hw: tuple[int, int] = TINY_CNN_IMAGE_HW,
                seed: int = 0,
                prompt_cfg: PromptConfig | None = None, temps: dict | None = None) -> VLMArbiter:
    """Small CNN classifier baseline. Train with ``train_lora --tiny`` (same loss, data and calibration)."""
    model = TinyArbiter(width=width, emb=emb, image_hw=image_hw, seed=seed)
    return VLMArbiter(model, prompt_cfg or PromptConfig(image_hw=image_hw), temps, name="cnn_classifier",
                      amp_dtype=None)


def _torch_module():
    import torch

    return torch.nn.Module


class SigLIPFeatureHead(_torch_module()):
    """Frozen SigLIP vision features (mean-pooled per image) + TinyArbiter-style text/option head.

    Same head interface as TinyArbiter. ``siglip`` defaults to
    ``google/siglip-base-patch16-224``; loading it downloads ~400 MB, so build
    this on the remote only. Features can be pre-computed and cached per state.
    """

    def __init__(self, siglip: str = "google/siglip-base-patch16-224", emb: int = 128, device: str = "cuda:0",
                 q_mode: str = "sigmoid"):
        super().__init__()
        import torch
        from transformers import AutoImageProcessor, SiglipVisionModel

        self.vision = SiglipVisionModel.from_pretrained(siglip, dtype=torch.bfloat16).to(device).eval()
        self.vision.requires_grad_(False)
        self.proc = AutoImageProcessor.from_pretrained(siglip)
        d = self.vision.config.hidden_size
        self.text = TinyArbiter(emb=emb, q_mode=q_mode)  # emb default = TINY_CNN_EMB  # reuse its tokenizer/embeddings/heads
        self.proj = torch.nn.Linear(d, emb)
        self.q_mode = q_mode
        self.choice_affine = None
        self.to(device)

    @property
    def device(self):
        return self.proj.weight.device

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def encode(self, prompts):
        import torch
        from PIL import Image

        tb = self.text.encode(prompts)
        feats = []
        with torch.no_grad():
            for p in prompts:
                px = self.proc(images=[Image.fromarray(im) for im in p.images], return_tensors="pt")["pixel_values"]
                h = self.vision(pixel_values=px.to(self.device, torch.bfloat16)).pooler_output.float()
                feats.append(h.mean(0))
        return tb, torch.stack(feats)

    def forward(self, batch):
        import torch

        from .heads import HeadOutput

        tb, img = batch
        t = self.text
        st = t.tok(tb.state_tok.to(self.device))
        ctx = t.ctx(torch.cat([self.proj(img), st], -1))
        B, Kmax = tb.opt_tok.shape[:2]
        ot = t.tok(tb.opt_tok.to(self.device).flatten(0, 1)).view(B, Kmax, -1)
        c = ctx.unsqueeze(1).expand(-1, Kmax, -1)
        z = t.opt_head(torch.cat([c, ot, c * ot], -1)).squeeze(-1)
        yn = t.yn_head(torch.cat([ctx, st], -1))
        mask = torch.arange(Kmax, device=self.device)[None] < torch.tensor(tb.K, device=self.device)[:, None]
        return HeadOutput(choice_logits=z, choice_mask=mask, yesno_logits=yn)

    def save_lora(self, out_dir):
        import torch
        from pathlib import Path

        Path(out_dir).mkdir(parents=True, exist_ok=True)
        torch.save({k: v for k, v in self.state_dict().items() if not k.startswith("vision.")},
                   Path(out_dir) / "siglip_head.pt")

    def load_lora(self, in_dir):
        import torch
        from pathlib import Path

        self.load_state_dict(torch.load(Path(in_dir) / "siglip_head.pt", map_location=self.device), strict=False)

    def enable_gradient_checkpointing(self):
        pass


def zero_shot_d3_mini(repo: str = "vllm-sr/d3-mini", revision: str | None = None, device: str = "cuda:0",
                      prompt_cfg: PromptConfig | None = None, temps: dict | None = None) -> VLMArbiter:
    """d3-mini with no LoRA, per-question prompts, native softmax choice readout. REMOTE ONLY.

    ``q`` sums to 1 over options here (it is the model's "which option" distribution,
    not independent success probabilities); calibration refit still applies per question.
    """
    from .model import D3MiniAdapter

    m = D3MiniAdapter.from_pretrained(repo, revision=revision, device=device, readout_mode="per_question",
                                      q_mode="softmax")
    return VLMArbiter(m, prompt_cfg or PromptConfig(), temps, name="zero_shot_d3_mini")


# --------------------------------------------------------------------------
# Simulator / planner baselines: implemented in cove/eval/baselines.py (they need the eval loop's
# privileged context). Thin lazy re-exports so ``from cove.arbiter.baselines import X`` keeps working
# without an import cycle (cove.eval imports cove.arbiter).
# --------------------------------------------------------------------------
_EVAL_BASELINES = ("GreedyForesightArbiter", "OracleSwitchingArbiter", "VLMOnly1HzArbiter")


def __getattr__(name):
    if name in _EVAL_BASELINES:
        from cove.eval import baselines as _b

        return getattr(_b, name)
    raise AttributeError(name)


__all__: Sequence[str] = ("cnn_arbiter", "SigLIPFeatureHead", "zero_shot_d3_mini", "GreedyForesightArbiter",
                          "OracleSwitchingArbiter", "VLMOnly1HzArbiter")
