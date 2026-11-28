"""Per-step trace of the upright chunk after a tip (job 2: why does the lying mug roll / drift?).

Reset -> tip(obj, magnitude U(0.5,1.5)) -> settle 10 -> one upright chunk (runner semantics: ends at
done_when or max_steps), then a 30-step idle hold to see if the result is stable. Slot 0 idles.
Saves an .npz with per-step arrays for every env + a JSON summary.

  $COVE_PY scripts/skillfix/trace_upright.py --n 128 --mode noisy --out _out/tr_noisy [--obj mug_0]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from cove.core.geometry import quat_to_mat, up_alignment
from cove.core.predicates import check_batch
from cove.core.types import Disturbance
from cove.data.rollout import hold_action
from cove.skills.levels import library_for


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1_800_000)
    ap.add_argument("--mode", default="noisy")
    ap.add_argument("--obj", default="mug_0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="isaac")
    ap.add_argument("--hold", type=int, default=30)
    a = ap.parse_args(argv)
    assert 1_000_000 <= a.seed and a.seed + a.n < 2_000_000
    B = a.n + 1
    if a.backend == "mock":
        from cove.envs.mock import MockSim
        sim = MockSim(B, seeds=range(B))
        hard_exit = lambda c: None  # noqa: E731
    else:
        from cove.envs.isaac import IsaacSim, IsaacSimCfg, hard_exit
        from cove.envs.scenes import get_scene
        sim = IsaacSim(get_scene("counter"), num_envs=B, cfg=IsaacSimCfg(cameras=False))
    try:
        from cove.envs.perception import PerceptionModel
        scene = sim.scene_info()
        j = scene.index(a.obj)
        ids = list(range(1, B))
        seeds = [a.seed + k for k in range(B)]
        sim.reset(seeds)
        priv = a.mode == "priv"
        per = None if priv else PerceptionModel(B, len(scene.objects), seeds=seeds)
        rng = np.random.default_rng(a.seed)
        for e in ids:  # per-env magnitude like the eval (direction drawn by the backend)
            sim.disturb(Disturbance("tip", a.obj, float(rng.uniform(0.5, 1.5))), [e])
        for _ in range(10):
            sim.step(hold_action(sim.state()))
        lib = library_for("mid", priv)
        sk = lib.make("upright")
        card = sk.card
        done_expr = card.done_when.replace("{obj}", a.obj)
        sk.begin(ids, [{"obj": a.obj}] * len(ids), scene)
        T = card.max_steps
        keys = ("phase", "obj_p", "up", "v", "w_ang", "ee", "ee_down", "grip", "active")
        rec = {k: [] for k in keys}
        active = np.ones(len(ids), bool)
        end_step = np.full(len(ids), T)
        reason = np.array(["timeout"] * len(ids), dtype=object)
        st = sim.state()
        p_start = st.obj_pos[ids, j].copy()
        for t in range(T + a.hold):
            obs = st if priv else per.observe(st)
            act = hold_action(st)
            if t < T and active.any():
                rows = np.nonzero(active)[0]
                sub = np.asarray(ids)[rows]
                from cove.data.rollout import select
                act[sub] = sk.act(list(sub), select(obs, sub))
            sim.step(act)
            st = sim.state()
            if t < T:
                ok = check_batch(done_expr, st, scene)[ids] & active
                end_step[ok], reason[ok] = t + 1, "done"
                active &= ~ok
                fin = np.asarray(sk.failed(ids), bool) & active
                end_step[fin], reason[fin] = t + 1, "failed"
                active &= ~fin
            R = quat_to_mat(st.ee_quat[ids])
            rec["phase"].append(sk.phase(ids))
            rec["obj_p"].append(st.obj_pos[ids, j])
            rec["up"].append(up_alignment(st.obj_quat[ids, j]))
            rec["v"].append(np.linalg.norm(st.obj_lin_vel[ids, j], axis=1))
            rec["w_ang"].append(np.linalg.norm(st.obj_ang_vel[ids, j], axis=1))
            rec["ee"].append(st.ee_pos[ids])
            rec["ee_down"].append(-R[:, 2, 2])
            rec["grip"].append(st.gripper_width[ids])
            rec["active"].append(active.copy())
        arr = {k: np.stack(v, 1) for k, v in rec.items()}
        arr["end_step"], arr["p_start"] = end_step, p_start
        np.savez_compressed(a.out + ".npz", **arr)
        up_end = check_batch(f"upright({a.obj})", st, scene)[ids]
        on_counter = st.obj_pos[ids, j, 2] > scene.table_z - 0.05
        held = check_batch(f"holding({a.obj})", st, scene)[ids]
        summ = {"mode": a.mode, "n": len(ids), "done": float(np.mean(reason == "done")),
                "reasons": {r: int(np.sum(reason == r)) for r in set(reason)},
                "real_success": float(np.mean((reason == "done") & up_end & on_counter & ~held)),
                "upright_after_hold": float(up_end.mean()), "off_counter": float(1 - on_counter.mean()),
                "drift_mean_m": float(np.linalg.norm(st.obj_pos[ids, j, :2] - p_start[:, :2], axis=1).mean())}
        json.dump(summ, open(a.out + ".json", "w"))
        print("SUMMARY", json.dumps(summ), flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
    finally:
        hard_exit(0)


if __name__ == "__main__":
    main()
