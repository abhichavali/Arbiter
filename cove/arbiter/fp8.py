"""FP8 (e4m3) inference linears for the frozen d3-mini text stack (CUDA sm_89+ only; inference only).

Weights: per-output-channel scale, quantised once. Activations: per-token dynamic scale. GEMM via
``torch._scaled_mm`` (rowwise scales, BF16 out). Measured on the 5090 (torch 2.9.1): a 2048x2560x9216
GEMM runs at 448 TFLOPS in FP8 rowwise vs 202 in BF16. Accuracy is checked against the BF16 model by
``scripts/remote/arbiter_latency_opts.py`` (max |dp| on the parity prompts) before it is used.

LoRA: peft keeps the base layer as ``lora_layer.base_layer``; this replaces nn.Linear modules wherever they
are, so a LoRA adapter on top still runs in BF16 on its own path (only the frozen base GEMM is FP8).
"""
from __future__ import annotations

import re


def _torch():
    import torch

    return torch


E4M3_MAX = 448.0


def _module_base():
    return _torch().nn.Module


class FP8Linear(_module_base()):
    def __init__(self, lin):
        super().__init__()
        torch = _torch()
        w = lin.weight.detach()
        amax = w.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12)
        scale = amax / E4M3_MAX  # (N, 1)
        self.register_buffer("w8", (w.float() / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn))
        self.register_buffer("w_scale", scale.view(1, -1).contiguous())  # (1, N) fp32
        self.bias = None if lin.bias is None else lin.bias.detach()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.out_dtype = w.dtype

    @property
    def weight(self):  # for code that inspects .weight.dtype/.device (e.g. peft); dequantised view
        return (self.w8.float() * self.w_scale.view(-1, 1)).to(self.out_dtype)

    def forward(self, x):
        torch = _torch()
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        M = x2.shape[0]
        pad = (-M) % 16
        if pad:
            x2 = torch.nn.functional.pad(x2, (0, 0, 0, pad))
        amax = x2.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12)
        sx = amax / E4M3_MAX
        x8 = (x2.float() / sx).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(x8, self.w8.t(), scale_a=sx, scale_b=self.w_scale, out_dtype=self.out_dtype,
                               bias=None if self.bias is None else self.bias.to(self.out_dtype))
        if pad:
            out = out[:M]
        return out.reshape(*shp[:-1], self.out_features)


DEFAULT_FP8_TARGETS = r".*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)$"
# down_proj inputs carry the largest activation outliers; keeping it BF16 cut the max |dp| vs BF16 from 0.087 to
# 0.054 (packed, zero-shot, 3 synthetic prompts; measured on the 5090)
FP8_TARGETS_NODOWN = r".*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj)$"


def quantize_linears_fp8(root, pattern: str = DEFAULT_FP8_TARGETS, min_features: int = 1024) -> int:
    """Replace matching nn.Linear modules under ``root`` (and peft ``base_layer``s) by FP8Linear. Returns count.
    If the model already captured CUDA graphs (ReadoutVLM.enable_fast), call ``model.reset_fast()`` afterwards.
    Small projections (in_proj_a/b, < ``min_features``) stay BF16: no speedup and more relative error."""
    torch = _torch()
    rx = re.compile(pattern)
    todo = []
    for name, mod in root.named_modules():
        for cname, child in mod.named_children():
            full = f"{name}.{cname}" if name else cname
            if not isinstance(child, torch.nn.Linear):
                continue
            target = full[: -len(".base_layer")] if cname == "base_layer" else full
            if rx.match(target) and min(child.in_features, child.out_features) >= min_features \
                    and child.in_features % 16 == 0 and child.out_features % 16 == 0:
                todo.append((mod, cname, child))
    for mod, cname, child in todo:
        setattr(mod, cname, FP8Linear(child))
    torch.cuda.empty_cache()
    return len(todo)
