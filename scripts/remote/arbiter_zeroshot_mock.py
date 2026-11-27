"""MOCK-ONLY zero-shot sanity of d3-mini on MockSim frames (remote only). NOT a result.

Checks that the native readout gives sensible, non-degenerate distributions and that permuting the option
order changes the answer consistently (the probability follows the option, not the code letter).

    python scripts/remote/arbiter_zeroshot_mock.py --data DATA/labels/v1/train.jsonl --n 16 --out X.json
"""
import argparse
import json

import numpy as np
import torch

from cove.arbiter.dataset import LabeledDataset
from cove.arbiter.heads import to_probs
from cove.arbiter.model import D3MiniAdapter
from cove.arbiter.prompt import PromptConfig, build_prompt_from_parts

REV = "df99bf4ca4418bc6908ee68e9b7479af1f3b8800"
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--configs", default="2,1,256;1,1,256;1,0,256;2,1,384", help="n_frames,stereo,hw;...")
ap.add_argument("--out", default=None)
args = ap.parse_args()

m = D3MiniAdapter.from_pretrained("vllm-sr/d3-mini", revision=REV, readout_mode="per_question", q_mode="softmax")
m.eval()


def run(prompt):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        q, yn = to_probs(m(m.encode([prompt])), "softmax")
    return q[0, : prompt.K].float().cpu().numpy(), yn[0].float().cpu().numpy()


report = {"label": "MOCK-ONLY sanity, not a result", "configs": {}}
rng = np.random.default_rng(0)
for spec in args.configs.split(";"):
    n, st, hw = (int(v) for v in spec.split(","))
    cfg = PromptConfig(n_frames=n, stereo=bool(st), image_hw=(hw, hw), max_options=32)
    ds = LabeledDataset(args.data, cfg)
    rows = []
    for i in range(min(args.n, len(ds))):
        ex, cur = ds.items[i]
        opts = list(ex.options)[:32]
        qh = np.asarray(ex.q_hat)[: len(opts)]
        ims = ds.images(ex)
        orders = {"id": list(range(len(opts))), "rev": list(range(len(opts)))[::-1],
                  "rand": list(rng.permutation(len(opts)))}
        per = {}
        for name, order in orders.items():
            p = build_prompt_from_parts(ex.goal, ex.subgoal, ims, [opts[j] for j in order], cur, cfg, None)
            q, yn = run(p)
            back = np.zeros(len(opts))
            back[order] = q  # probability per ORIGINAL option index
            per[name] = (back, yn, int(np.argmax(q)))
        q0 = per["id"][0]
        K = len(opts)
        ent = float(-(q0 * np.log(q0 + 1e-12)).sum() / np.log(K))
        rows.append({
            "K": K, "entropy_norm": ent, "max_p": float(q0.max()),
            "top1_id": int(np.argmax(q0)), "top1_rev": int(np.argmax(per["rev"][0])),
            "top1_rand": int(np.argmax(per["rand"][0])),
            "code_pos_id": per["id"][2], "code_pos_rev": per["rev"][2],
            "mean_abs_dp_rev": float(np.abs(q0 - per["rev"][0]).mean()),
            "corr_rev": float(np.corrcoef(q0, per["rev"][0])[0, 1]) if K > 2 else float("nan"),
            "corr_rand": float(np.corrcoef(q0, per["rand"][0])[0, 1]) if K > 2 else float("nan"),
            "yn_id": per["id"][1].tolist(), "yn_rev": per["rev"][1].tolist(),
            "label_best": int(np.argmax(qh)), "label_q_of_top1": float(qh[int(np.argmax(q0))]),
            "label_q_best": float(qh.max()), "label_q_mean": float(qh.mean()),
        })
    a = lambda k: float(np.nanmean([r[k] for r in rows]))  # noqa: E731
    summ = {
        "n": len(rows), "mean_K": a("K"), "entropy_norm": a("entropy_norm"), "max_p": a("max_p"),
        "top1_same_under_reverse": float(np.mean([r["top1_id"] == r["top1_rev"] for r in rows])),
        "top1_same_under_random": float(np.mean([r["top1_id"] == r["top1_rand"] for r in rows])),
        "corr_rev": a("corr_rev"), "corr_rand": a("corr_rand"), "mean_abs_dp_rev": a("mean_abs_dp_rev"),
        "picked_code_A_frac": float(np.mean([r["code_pos_id"] == 0 for r in rows])),
        "picked_first_code_after_reverse_frac": float(np.mean([r["code_pos_rev"] == 0 for r in rows])),
        "yesno_mean": np.mean([r["yn_id"] for r in rows], 0).tolist(),
        "yesno_std": np.std([r["yn_id"] for r in rows], 0).tolist(),
        "mock_top1_matches_label_best": float(np.mean([r["top1_id"] == r["label_best"] for r in rows])),
        "mock_regret": float(np.mean([r["label_q_best"] - r["label_q_of_top1"] for r in rows])),
        "mock_regret_uniform_pick": float(np.mean([r["label_q_best"] - r["label_q_mean"] for r in rows])),
    }
    report["configs"][spec] = {"summary": summ, "rows": rows}
    print(spec, json.dumps(summ), flush=True)
if args.out:
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
