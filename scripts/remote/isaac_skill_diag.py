#!/usr/bin/env python
"""Trace scripted skills on IsaacSim (REMOTE 5090 ONLY): per-step phase, TCP, finger width, object
pose and the done_when predicates of env 0..k, plus optional frames.

    $COVE_PY scripts/remote/isaac_skill_diag.py --chain grasp:mug_0 lift:mug_0 --num_envs 8 --out $COVE_RUNS/diag
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--chain", nargs="+", default=["grasp:mug_0"], help="skill:obj[:dest]")
    p.add_argument("--num_envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--noisy", action="store_true")
    p.add_argument("--cameras", action="store_true")
    p.add_argument("--frame_every", type=int, default=10)
    p.add_argument("--trace_envs", type=int, default=3)
    p.add_argument("--out", default=str(ROOT / "runs" / "skill_diag"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from cove.core.predicates import check_batch
    from cove.envs.isaac import IsaacSim, IsaacSimCfg, launch_app
    from cove.envs.scenes import get_scene

    launch_app(headless=True, enable_cameras=a.cameras)
    from cove.skills.defaults import default_library
    from cove.skills.runner import run_skill

    B = a.num_envs
    sim = IsaacSim(get_scene("counter"), num_envs=B, cfg=IsaacSimCfg(cameras=a.cameras))
    info = sim.scene_info()
    seeds = [a.seed + k for k in range(B)]
    sim.reset(seeds)
    lib = default_library(not a.noisy)
    per = None
    if a.noisy:
        from cove.envs.perception import PerceptionModel

        per = PerceptionModel(B, len(info.objects), seeds=seeds)
    frames = []
    summary = []
    for item in a.chain:
        parts = item.split(":")
        name = parts[0]
        params = {}
        if len(parts) > 1:
            params["obj"] = parts[1]
        if len(parts) > 2:
            params["base" if name == "stack_on" else "dest"] = parts[2]
        sk = lib.make(name)
        objs = [params["obj"]] if "obj" in params else []
        js = [info.index(o) for o in objs]
        trace = []

        def on_step(t, s, act_ids, acts):
            st = s.state()
            row = {"t": t}
            ph = sk.phase(list(range(min(a.trace_envs, B)))) if hasattr(sk, "phase") else None
            for e in range(min(a.trace_envs, B)):
                r = {"ph": int(ph[e]) if ph is not None else None, "ee": np.round(st.ee_pos[e], 4).tolist(),
                     "w": round(float(st.gripper_width[e]), 4), "a": np.round(acts[e], 2).tolist()}
                for o, j in zip(objs, js):
                    r[o] = np.round(st.obj_pos[e, j], 4).tolist()
                    r["hold"] = bool(check_batch(f"holding({o})", st.select([e]), info)[0])
                row[e] = r
            trace.append(row)
            if a.cameras and t % a.frame_every == 0:
                frames.append((name, t, s.render([0]).head_left[0]))

        res = run_skill(s := sim, sk, list(range(B)), params, perception=per, on_step=on_step)
        reasons = {}
        for x in res.terminated_reason:
            reasons[x] = reasons.get(x, 0) + 1
        summ = {"skill": name, "params": params, "success": float(res.success.mean()), "steps_mean": float(res.steps.mean()),
                "reasons": reasons, "final_phase": sk.phase(list(range(B))).tolist() if hasattr(sk, "phase") else None,
                "retries": sk.S["retries"][:B].tolist() if hasattr(sk, "S") else None}
        print("DIAG", json.dumps(summ), flush=True)
        summary.append(summ)
        (out / f"trace_{name}.json").write_text(json.dumps(trace, default=str))
        # compact transitions for env 0
        last = None
        for row in trace:
            r0 = row[0]
            if r0["ph"] != last:
                print(f"  t={row['t']:3d} ph={r0['ph']} ee={r0['ee']} w={r0['w']} " +
                      " ".join(f"{o}={r0.get(o)}" for o in objs) + f" hold={r0.get('hold')} a={r0['a']}", flush=True)
                last = r0["ph"]
        r0 = trace[-1][0] if trace else {}
        print(f"  END t={trace[-1]['t'] if trace else -1} {r0}", flush=True)
    if frames:
        from PIL import Image

        tiles = [f for _, _, f in frames][:40]
        rows = [np.concatenate(tiles[k:k + 5], 1) for k in range(0, len(tiles) - len(tiles) % 5 or 5, 5) if len(tiles[k:k + 5]) == 5]
        if rows:
            Image.fromarray(np.concatenate(rows, 0)).save(out / "frames.png")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        os._exit(code)
