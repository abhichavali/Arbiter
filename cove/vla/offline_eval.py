"""Held-out action-prediction check (5% of demo episodes by seed hash, train seeds; cove.vla.to_lerobot.heldout).

For every ``--every``-th step of each held-out successful demo: the policy gets the stored observation (same JPEG
images, state, instruction the runtime would pass) and predicts a chunk; compared with the recorded actions
a[t : t + H]. Reports mean |error| per action dim and over horizons 1 / 10 / 50, gripper sign agreement, against two
trivial predictors (zero motion + last action held; previous action repeated). Runs in /workspace/venv_vla.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import features as F
from .demo_record import load_demo
from .to_lerobot import episode_list


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demos", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--state-mode", default="full")
    ap.add_argument("--split", default="heldout", help="heldout (the check) | train (pipeline smoke only)")
    a = ap.parse_args(argv)
    from .lerobot_policy import LeRobotChunkPolicy

    pol = LeRobotChunkPolicy(a.checkpoint, a.device, a.state_mode)
    eps = episode_list(a.demos, a.split)
    if a.max_episodes:
        eps = eps[: a.max_episodes]
    hs = (1, 10, 50)
    errs = {h: [] for h in hs}
    zero = {h: [] for h in hs}
    prev = {h: [] for h in hs}
    grip_ok = []
    for p in eps:
        d = load_demo(p)
        A, S = d["action"], d["state"]
        T = len(A)
        ts = list(range(0, T - 1, a.every))
        obs = [{"images": {c: d[c][t] for c in F.CAMERAS}, "state": S[t], "instruction": d["meta"]["instruction"],
                "task": d["meta"]["task"]} for t in ts]
        for i in range(0, len(obs), 32):
            ch, _ = pol.act(obs[i:i + 32])
            for k, t in enumerate(ts[i:i + 32]):
                for h in hs:
                    n = min(h, T - t, ch.shape[1])
                    gt = A[t:t + n]
                    errs[h].append(np.abs(ch[k, :n] - gt).mean(0))
                    z = np.zeros_like(gt)
                    z[:, 6] = np.clip(S[t, 7] / 0.04 - 1.0, -1, 1)
                    zero[h].append(np.abs(z - gt).mean(0))
                    pa = A[t - 1] if t > 0 else z[0]
                    prev[h].append(np.abs(pa[None] - gt).mean(0))
                grip_ok.append(float(np.sign(ch[k, 0, 6]) == np.sign(A[t, 6])))
    res = {"checkpoint": a.checkpoint, "episodes": len(eps), "samples": len(grip_ok), "every": a.every,
           "action_names": F.ACTION_NAMES,
           "gripper_sign_agreement_h1": float(np.mean(grip_ok)) if grip_ok else None}
    for name, src in (("policy", errs), ("zero_hold", zero), ("repeat_prev", prev)):
        res[name] = {f"h{h}": {"mean_abs": float(np.mean(src[h])) if src[h] else None,
                               "per_dim": np.mean(src[h], 0).round(4).tolist() if src[h] else None} for h in hs}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("episodes", "samples", "gripper_sign_agreement_h1")}),
          {n: {h: round(res[n][h]["mean_abs"] or -1, 4) for h in res[n]} for n in ("policy", "zero_hold", "repeat_prev")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
