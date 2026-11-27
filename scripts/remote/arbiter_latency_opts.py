"""Latency experiments on one loaded d3-mini (remote only): kernel profile + optimisation variants.

python scripts/remote/arbiter_latency_opts.py profile            # top CUDA kernels of one decide()
python scripts/remote/arbiter_latency_opts.py variants --out X   # p50/p95 per variant on fixed configs
"""
import argparse, json, sys, time
import numpy as np
import torch
from cove.arbiter.model import D3MiniAdapter, VLMArbiter
from cove.arbiter.bench_latency import bench_one, gpu_sharing
from cove.arbiter.prompt import PromptConfig

REV = "df99bf4ca4418bc6908ee68e9b7479af1f3b8800"
ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["profile", "variants"])
ap.add_argument("--variants", nargs="+", default=["eager"])
ap.add_argument("--modes", nargs="+", default=["packed", "per_question"])
ap.add_argument("--configs", default="1,1,256,16;2,1,256,16;2,0,256,16;4,1,256,16")
ap.add_argument("--iters", type=int, default=15)
ap.add_argument("--packed-style", default="full", choices=["full", "terse"])
ap.add_argument("--no-done-when", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()
configs = [tuple(int(v) for v in c.split(",")) for c in args.configs.split(";")]

m = D3MiniAdapter.from_pretrained("vllm-sr/d3-mini", revision=REV)
BASE = dict(packed_style=args.packed_style, include_done_when=not args.no_done_when)
arb = VLMArbiter(m, PromptConfig(**BASE))

if args.what == "profile":
    from torch.profiler import profile, ProfilerActivity
    for mode in args.modes:
        m.encoder.readout_mode = mode
        n, st, hw, K = configs[1]
        bench_one(arb, n, bool(st), (hw, hw), K, "stream", 5, 3, stages=0)
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            bench_one(arb, n, bool(st), (hw, hw), K, "stream", 3, 0, stages=0)
        print(f"==== {mode} N={n} stereo={st} hw={hw} K={K} (3 decides)")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=70))
    sys.exit(0)

def check_prompts():
    from cove.arbiter.bench_latency import synthetic_input
    from cove.arbiter.prompt import build_prompt
    out = []
    for n, st, hw, K, seed in ((2, 1, 256, 16, 1), (1, 0, 384, 8, 2), (4, 1, 256, 32, 3)):
        out.append(build_prompt(synthetic_input(n, (480, 640), K, seed=seed),
                                PromptConfig(n_frames=n, stereo=bool(st), image_hw=(hw, hw), max_options=32, **BASE)))
    return out


def probs(mode):
    from cove.arbiter.heads import to_probs
    m.encoder.readout_mode = mode
    res = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for p in CHECK:
            q, yn = to_probs(m(m.encode([p])), "softmax")
            res.append(np.concatenate([q[0, :p.K].float().cpu().numpy(), yn[0].float().cpu().numpy()]))
    return res


CHECK = check_prompts()
REF = {mode: probs(mode) for mode in args.modes}
rows = []
for var in args.variants:
    if var == "fast_vision":
        m.enable_fast(vision=True, text_graph=False, vision_graph=False)
    elif var == "fast":
        m.enable_fast(vision=True, text_graph=True, vision_graph=True)
    elif var in ("fast_fp8", "fast_fp8_nodown"):
        from cove.arbiter.fp8 import quantize_linears_fp8
        m.enable_fast(vision=True, text_graph=True, vision_graph=True)
        pat = (r".*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj)$"
               if var == "fast_fp8_nodown" else r".*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)$")
        print("fp8 linears:", quantize_linears_fp8(m.backbone.language_model, pat), flush=True)
    elif var == "compile":
        m.compile_layers(vision=False)
    for mode in args.modes:
        err = float(max(np.abs(a - b).max() for a, b in zip(probs(mode), REF[mode])))
        print(f"[{var}/{mode}] max |dp| vs eager = {err:.4f}", flush=True)
        for n, st, hw, K in configs:
            r = bench_one(arb, n, bool(st), (hw, hw), K, "stream", args.iters, 4, stages=3)
            r["variant"] = var
            r["packed_style"] = args.packed_style
            r["done_when"] = not args.no_done_when
            r["max_abs_dp_vs_eager"] = err
            rows.append(r)
            if args.out:
                with open(args.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
print(json.dumps(gpu_sharing()))
