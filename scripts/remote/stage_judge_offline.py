"""Offline accuracy of the sonnet_stage judge on stored VAL states (paid API; run inside a tmux session that holds
ANTHROPIC_API_KEY). The true stage (privileged checkpoint level from the branch eval files) is used ONLY for scoring.

    $COVE_PY scripts/remote/stage_judge_offline.py --root /workspace/data/v1 --n 200 --out stage_offline.json \
        [--split val] [--upsample 384] [--prev true|none]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--upsample", type=int, default=0)
    ap.add_argument("--prev", default="none", choices=("none", "prior"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--frames-dir", default=None, help="re-rendered <state_id>.npz (rerender_states.py)")
    ap.add_argument("--crop", default=None, help="y0,x0,y1,x1 fractions: extra workspace crop image")
    ap.add_argument("--earlier", action="store_true", help="also the left eye of the earliest stored instant")
    ap.add_argument("--gripper", action="store_true", help="VARIANT: give the judge the robot's finger width (text)")
    ap.add_argument("--ids-from", default=None, help="score exactly the states of a previous run's JSON")
    a = ap.parse_args()
    from cove.data.branch import BranchCache
    from cove.data.config import load_config
    from cove.data.storage import Layout, iter_states, load_state_frames
    from cove.data.tasks import task_context
    from cove.eval.stage_judge import StageJudge, subgoal_spec

    cfg = load_config()
    lay = Layout(a.root)
    cache = BranchCache(a.root)
    rows = []
    for rec, meta in iter_states(a.root, [a.split]):
        ev = cache.eval(rec)
        if ev is None:
            continue
        rows.append((rec, meta, ev))
    rng = np.random.default_rng(a.seed)
    dist = [r for r in rows if r[0].disturbance]
    rest = [r for r in rows if not r[0].disturbance]
    k = min(len(dist), a.n // 2)
    pick = [dist[i] for i in rng.permutation(len(dist))[:k]] + [rest[i] for i in rng.permutation(len(rest))[:a.n - k]]
    if a.ids_from:
        ids = {r["state_id"] for r in json.loads(Path(a.ids_from).read_text())["rows"]}
        pick = [r for r in rows if r[0].state_id in ids]
    from cove.planner import PlannerConfig

    pc = PlannerConfig.from_yaml(max_tokens=4000, **({"effort": a.effort} if a.effort else {}))
    judge = StageJudge(cfg=pc, upsample_to=a.upsample or None,
                       crop=tuple(float(v) for v in a.crop.split(",")) if a.crop else None)
    conf = Counter()
    out = []
    by_ep_prev: dict[str, int] = {}
    for rec, meta, ev in sorted(pick, key=lambda r: (r[0].episode_id, r[0].step)):
        ctx = task_context(cfg, meta["task"])
        from cove.core.io import load_snapshot
        from cove.envs.isaac_scene import spec_from_config
        from cove.envs.scenes import get_scene

        spec = spec_from_config(get_scene(cfg.collect.scene))
        snap_payload = load_snapshot(lay.p(rec.snapshot_path)).payload
        ci = snap_payload["color_idx"]
        gw = float(np.asarray(snap_payload["joint_pos"], float)[7:9].sum()) if a.gripper else None
        desc = {o.name: o.describe(int(ci[i])) for i, o in enumerate(spec.objects)}  # episode colours (as in eval)
        try:
            ft = ctx.task.format(desc)
            subs = [s.text for s in ft.subgoals]
        except Exception:  # noqa: BLE001
            subs = [f"stage {i}" for i in range(len(ctx.checkpoints))]
        spec_sg = subgoal_spec(ctx, subs)
        from cove.eval.stage_judge import _describe

        spec_sg = [(t, _describe(c, desc)) for t, c in spec_sg]
        n = len(spec_sg)
        true = n if ev["task_success"] else int(min(n - 1, round(ev["progress"] * n)))
        all_fr = load_state_frames(lay.p(rec.frames_path))
        fr = all_fr[-1]
        early = all_fr[0] if a.earlier else None
        if a.frames_dir:
            from cove.core.types import Frames

            z = np.load(Path(a.frames_dir) / f"{rec.state_id}.npz")
            fr = Frames(z["head_left"], z["head_right"], None, None)
        prev = by_ep_prev.get(rec.episode_id) if a.prev == "prior" else None
        pred, c, m = judge.judge(fr, rec.goal, spec_sg, prev, rec.current_skill, tag="offline", earlier=early,
                                  gripper_width=gw)
        by_ep_prev[rec.episode_id] = pred if pred is not None else (prev or 0)
        conf[(true, pred)] += 1
        out.append({"state_id": rec.state_id, "task": meta["task"], "disturbance": rec.disturbance, "true": true,
                    "pred": pred, "conf": c, "latency_s": m.get("latency_s"), "usd": m.get("usd")})
        print(json.dumps(out[-1]), flush=True)
    ok = [r for r in out if r["pred"] is not None]
    acc = float(np.mean([r["pred"] == r["true"] for r in ok])) if ok else float("nan")
    acc_d = float(np.mean([r["pred"] == r["true"] for r in ok if r["disturbance"]] or [np.nan]))
    summ = {"n": len(out), "valid": len(ok), "accuracy": acc, "accuracy_disturbed": acc_d,
            "confusion_true_pred": {f"{t}->{p}": v for (t, p), v in sorted(conf.items(), key=lambda x: -x[1])},
            "by_task": {t: float(np.mean([r["pred"] == r["true"] for r in ok if r["task"] == t]))
                        for t in sorted({r["task"] for r in ok})},
            "judge": judge.stats.as_dict(), "upsample": a.upsample, "prev": a.prev, "effort": pc.effort, "frames_dir": a.frames_dir, "crop": a.crop, "earlier": a.earlier}
    Path(a.out).write_text(json.dumps({"summary": summ, "rows": out}, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
