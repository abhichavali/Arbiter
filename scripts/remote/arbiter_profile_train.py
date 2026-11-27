"""Profile D3MiniAdapter forwards (remote only): per-stage times + cProfile of one slow forward."""
import cProfile, pstats, sys, time, tempfile
import torch
from cove.arbiter.model import D3MiniAdapter
from cove.arbiter.dataset import LabeledDataset, make_synthetic
from cove.arbiter.prompt import PromptConfig

REV = "df99bf4ca4418bc6908ee68e9b7479af1f3b8800"
m = D3MiniAdapter.from_pretrained("vllm-sr/d3-mini", revision=REV, q_mode="sigmoid")
ds = LabeledDataset(make_synthetic(tempfile.mkdtemp(), 4, K=6), PromptConfig(n_frames=2))
m.eval()
for nb in (1, 2):
    b = m.encode([ds.get(i)[0] for i in range(nb)])
    for rep in range(2):
        m.stage_ms = {}
        t = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            m(b)
        torch.cuda.synchronize()
        print(f"prompts={nb} rep={rep}: {time.perf_counter() - t:.2f}s stages={m.stage_ms}", flush=True)
m.stage_ms = None
pr = cProfile.Profile()
pr.enable()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    m(b)
torch.cuda.synchronize()
pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(30)
