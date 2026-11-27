"""Deployed-case latency/accuracy with a LoRA attached (remote only).

A random nonzero LoRA (r=16, B ~ N(0, 0.02)) stands in for a trained adapter. Variants, cumulative:
  lora_unmerged (BF16) -> lora_merged (BF16, W += sBA) -> lora_merged_fp8 (nodown).
Reports max |dp| vs lora_unmerged on fixed prompts and p50/p95 on the configured packed setting.
"""
import json
import sys

import numpy as np
import torch

from cove.arbiter.bench_latency import bench_one, synthetic_input
from cove.arbiter.heads import to_probs
from cove.arbiter.model import D3MiniAdapter, VLMArbiter
from cove.arbiter.prompt import PromptConfig, build_prompt

REV = "df99bf4ca4418bc6908ee68e9b7479af1f3b8800"
out = sys.argv[1] if len(sys.argv) > 1 else None
torch.set_num_threads(8)
m = D3MiniAdapter.from_pretrained("vllm-sr/d3-mini", revision=REV, readout_mode="packed", q_mode="sigmoid")
m.add_lora(r=16, alpha=32, dropout=0.0)
g = torch.Generator(device="cpu").manual_seed(0)
with torch.no_grad():
    for n, p in m.backbone.named_parameters():
        if "lora_B" in n:
            p.copy_(torch.randn(p.shape, generator=g) * 0.02)
m.eval()
cfg = PromptConfig(n_frames=2, stereo=False, image_hw=(256, 256), max_options=16, packed_style="terse")
CHECK = [build_prompt(synthetic_input(2, (480, 640), 16, seed=s), cfg) for s in range(3)]


def probs():
    res = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for p in CHECK:
            q, yn = to_probs(m(m.encode([p])), "sigmoid")
            res.append(np.concatenate([q[0, :p.K].float().cpu().numpy(), yn[0].float().cpu().numpy()]))
    return res


ref = probs()
arb = VLMArbiter(m, cfg)
rows = []
for var in ("lora_unmerged", "lora_merged", "lora_merged_fp8"):
    if var == "lora_merged":
        print("merged", m.merge_lora(), flush=True)
    elif var == "lora_merged_fp8":
        from cove.arbiter.fp8 import FP8_TARGETS_NODOWN, quantize_linears_fp8

        print("fp8", quantize_linears_fp8(m.backbone.language_model, FP8_TARGETS_NODOWN), flush=True)
        m.reset_fast()
    err = float(max(np.abs(a - b).max() for a, b in zip(probs(), ref)))
    for n, st, K in ((2, 0, 16), (2, 1, 8), (2, 1, 16)):
        r = bench_one(arb, n, bool(st), (256, 256), K, "stream", 20, 4, stages=2)
        r.update(variant=var, max_abs_dp_vs_unmerged=err)
        r.pop("ts_ms", None)
        rows.append(r)
        print(var, n, st, K, "p50", r["p50_ms"], "p95", r["p95_ms"], "dp", round(err, 4), "others",
              r["other_gpu_procs"], flush=True)
if out:
    json.dump(rows, open(out, "w"), indent=1)
