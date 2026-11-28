"""Offline image ablation of a trained Arbiter on a labeled VAL set: does it use the images?

Conditions (text, options and labels always unchanged):
  normal   the stored frames
  grey     every image replaced by uniform grey (128)
  swap     frames of a different val state from a different task AND a different subgoal (fixed random pairing)
  earlier  frames of the same episode ~1-2 s earlier (a stored state 50-100 control steps before; skipped if none)

Per condition: choice top-1, mean regret; Brier and AUC (label > 0.5) of on_track, goal_reached, no_option;
overall and split by disturbed / undisturbed state. Plus text-only priors on the same set.

usage (Arbiter venv, GPU): image_ablation.py --checkpoint CK --config CFG --val VAL.jsonl --out OUT.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def auc(p: np.ndarray, y: np.ndarray) -> float:
    pos, neg = p[y], p[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    from scipy.stats import rankdata

    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def state_meta(roots: set[Path]) -> dict[str, dict]:
    out = {}
    for root in roots:
        for f in sorted((root / "states").glob("*/shard_*.jsonl")):
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    out[r["state_id"]] = {"disturbance": r.get("disturbance"), "task": r.get("meta", {}).get("task"),
                                          "step": r["step"], "episode_id": r["episode_id"]}
    return out


def metrics(preds: list, rows: list[dict], idx: np.ndarray) -> dict:
    from cove.eval import metrics as M

    if len(idx) == 0:
        return {"n": 0}
    K = max(len(rows[i]["q_hat"]) for i in idx)
    qp, qh, m = np.zeros((len(idx), K)), np.zeros((len(idx), K)), np.zeros((len(idx), K), bool)
    out = {"n": int(len(idx))}
    yn = {k: ([], []) for k in ("on_track", "goal_reached", "no_option")}
    for a, i in enumerate(idx):
        o, r = preds[i], rows[i]
        k = len(r["q_hat"])
        qp[a, :k], qh[a, :k], m[a, :k] = o.q, r["q_hat"], True
        for key in yn:
            y = r.get(key)
            if y is None or not np.isfinite(y) or (key == "on_track" and r.get("current_option_id") is None):
                continue
            yn[key][0].append(getattr(o, key))
            yn[key][1].append(float(y))
    out["top1"] = M.top1_accuracy(qp, qh, m)
    out["regret"] = float(np.mean(M.regret(qp, qh, m)))
    for key, (p, y) in yn.items():
        p, y = np.asarray(p), np.asarray(y)
        out[key] = {"n": int(len(p)), "brier": float(np.mean((p - y) ** 2)) if len(p) else float("nan"),
                    "auc": auc(p, y > 0.5), "pos_rate": float(np.mean(y > 0.5)) if len(p) else float("nan")}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--train", default=None, help="for the majority-skill prior")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="d3_lora", help="tiny + --backend mock: CPU dry run of the pipeline")
    ap.add_argument("--backend", default="isaac")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conditions", default="normal,grey,swap,earlier")
    ap.add_argument("--save-rows", default=None, help="npz with per-row outputs (calibrated q, on_track, goal, no_option)")
    ap.add_argument("--remote", default=None, help="host:port of a running arbiter_server (shares its GPU memory)")
    a = ap.parse_args()
    import yaml

    from cove.arbiter.dataset import example_from_json, load_frames
    from cove.core.types import ArbiterInput, Frames
    from cove.data.config import load_config
    from cove.eval.methods import BuildContext, build_vlm_arbiter

    lines = [l for l in Path(a.val).read_text().splitlines() if l.strip()]
    lines = lines[:: max(1, len(lines) // a.limit)][: a.limit] if a.limit else lines
    rows = [json.loads(l) for l in lines]
    items = [example_from_json(l) for l in lines]
    roots = {Path(r["frames_path"]).parents[2] for r in rows}
    meta = state_meta(roots)
    base_id = [r["state_id"].split("#")[0] for r in rows]
    mt = [meta.get(s, {}) for s in base_id]
    disturbed = np.array([bool(m.get("disturbance")) for m in mt])
    n = len(rows)
    rng = np.random.default_rng(a.seed)
    # swap partner: different task and different subgoal
    swap = []
    for i in range(n):
        cand = [j for j in range(n) if mt[j].get("task") != mt[i].get("task") and rows[j]["subgoal"] != rows[i]["subgoal"]]
        cand = cand or [j for j in range(n) if rows[j]["goal"] != rows[i]["goal"]] or [j for j in range(n) if j != i]
        swap.append(int(rng.choice(cand)))
    # earlier: stored frames of the same episode 50-100 steps before
    earlier = []
    for i in range(n):
        fp = Path(rows[i]["frames_path"])
        step = mt[i].get("step")
        best = None
        if step is not None:
            for g in fp.parent.glob("*.npz"):
                try:
                    s = int(g.stem.rsplit("_t", 1)[1])
                except (IndexError, ValueError):
                    continue
                if 50 <= step - s <= 100 and (best is None or abs(step - s - 75) < abs(step - best[0] - 75)):
                    best = (s, g)
        earlier.append(None if best is None else best[1])

    cfg = yaml.safe_load(open(a.config).read()) or {}
    bc = BuildContext(a.backend, None, load_config(), cfg)  # type: ignore[arg-type]
    if a.remote:
        from cove.eval.arbiter_server import RemoteArbiter

        arb = RemoteArbiter(a.remote, "ablation")
    else:
        arb, _ = build_vlm_arbiter(a.model, {"checkpoint": a.checkpoint, "name": "ablation"}, bc)
    from cove.data.proprio import proprio_text

    ptxt = [proprio_text(r["proprio"]["w"], r["proprio"]["ee"], r["proprio"]["lags"]) if r.get("proprio") else None
            for r in rows]  # v4b rows: robot readings kept in every condition (only the images are ablated)

    def frames_of(i: int) -> list:
        return load_frames(rows[i]["frames_path"])

    def grey(fr: list) -> list:
        return [Frames(np.full_like(f.head_left, 128), np.full_like(f.head_right, 128), None, f.step) for f in fr]

    conds = {
        "normal": lambda i: frames_of(i),
        "grey": lambda i: grey(frames_of(i)),
        "swap": lambda i: frames_of(swap[i]),
        "earlier": lambda i: load_frames(earlier[i]) if earlier[i] is not None else None,
    }
    res: dict = {"checkpoint": a.checkpoint, "val": a.val, "n": n, "n_disturbed": int(disturbed.sum()),
                 "n_with_earlier": int(sum(e is not None for e in earlier)), "conditions": {}}
    conds = {k: v for k, v in conds.items() if k in a.conditions.split(",")}
    rowdump: dict = {}
    for name, fn in conds.items():
        preds: list = [None] * n
        todo = []
        for i in range(n):
            fr = fn(i)
            if fr is None:
                continue
            ex, cur = items[i]
            todo.append((i, ArbiterInput(ex.goal, ex.subgoal, fr, list(ex.options), cur, proprio=ptxt[i])))
        for s in range(0, len(todo), a.batch):
            ch = todo[s:s + a.batch]
            for (i, _), o in zip(ch, arb.decide_batch([x for _, x in ch])):
                preds[i] = o
        have = np.array([p is not None for p in preds])
        K = max(len(r["q_hat"]) for r in rows)
        qa = np.full((n, K), np.nan)
        yna = np.full((n, 3), np.nan)
        for i, o in enumerate(preds):
            if o is not None:
                qa[i, :len(o.q)] = o.q
                yna[i] = (o.on_track, o.goal_reached, o.no_option)
        rowdump[f"{name}_q"], rowdump[f"{name}_yn"] = qa, yna
        sets = {"all": have, "disturbed": have & disturbed, "undisturbed": have & ~disturbed}
        res["conditions"][name] = {k: metrics(preds, rows, np.flatnonzero(v)) for k, v in sets.items()}
        if name == "earlier":  # same subset under normal frames, for a like-for-like comparison
            res["conditions"]["normal_on_earlier_subset"] = {
                k: metrics(res["_normal_preds"], rows, np.flatnonzero(v)) for k, v in sets.items()}
        if name == "normal":
            res["_normal_preds"] = preds
        print(name, json.dumps(res["conditions"][name]["all"]), flush=True)
    res.pop("_normal_preds", None)

    # text-only priors (no model): continue the running option if any, else the majority best skill in train
    from collections import Counter

    tr_rows = [json.loads(l) for l in Path(a.train).read_text().splitlines() if l.strip()] if a.train else rows
    maj = Counter(r["options"][int(np.argmax(r["q_hat"]))]["skill"] for r in tr_rows).most_common(1)[0][0]

    def prior_top1(use_continue: bool, idx) -> float:
        hits = []
        for i in idx:
            r = rows[i]
            q = np.asarray(r["q_hat"])
            skills = [o["skill"] for o in r["options"]]
            ids = [o["id"] for o in r["options"]]
            if use_continue and r.get("current_option_id") in ids:
                k = ids.index(r["current_option_id"])
            elif maj in skills:
                k = skills.index(maj)
            else:
                k = 0
            hits.append(float(q[k] >= q.max() - 1e-9))
        return float(np.mean(hits)) if hits else float("nan")

    res["text_only_priors"] = {"majority_skill": maj}
    for k, v in {"all": np.ones(n, bool), "disturbed": disturbed, "undisturbed": ~disturbed}.items():
        idx = np.flatnonzero(v)
        res["text_only_priors"][k] = {"continue_else_majority_top1": prior_top1(True, idx),
                                      "majority_skill_top1": prior_top1(False, idx),
                                      "uniform_random_top1_expected": float(np.mean(
                                          [np.mean(np.asarray(rows[i]["q_hat"]) >= max(rows[i]["q_hat"]) - 1e-9)
                                           for i in idx]))}
    Path(a.out).write_text(json.dumps(res, indent=2))
    if a.save_rows:
        np.savez(a.save_rows, disturbed=disturbed, state_id=np.array([r["state_id"] for r in rows]), **rowdump)
    print(json.dumps(res["text_only_priors"]), flush=True)
    return 0


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
