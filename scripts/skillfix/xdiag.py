"""Task x disturbance crossing of the scripted mid-level plan (skill-limited cells), any backend.

Every env runs its own episode concurrently (cove.data.rollout.OptionRunner): when an env is idle, the
scripted greedy chooser (cove.data.tasks.GreedyPlan, privileged choice like levels.execute_plan) picks the
latest step of ``plan_for("mid", task) + [upright(obj)]`` whose precondition holds and done_when does not.
Skills run on noisy state (PerceptionModel) or privileged state. Disturbances follow the eval harness's
``disturbance_event`` timing (cove/eval/experiments.py): push/tip at a step in [40, 160); slip /
move_target / ee_bump once ``holding(obj)`` has held for a random 10-40 steps (deadline max_steps // 2,
then fired anyway). Success latches at the first step the task's success predicate holds.

Isaac env slot 0 idles (known bug, DECISIONS #42); episodes use slots 1..B-1. Validation-range seeds only.

  $COVE_PY scripts/skillfix/xdiag.py --tasks all --kinds none,slip,push,tip,move_target,ee_bump \
      --n 64 --modes noisy --batch 256 --json out.json [--shuffle 1] [--backend mock]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from cove.core.predicates import check_batch
from cove.core.types import Disturbance
from cove.data.rollout import OptionRunner, hold_action
from cove.data.tasks import GreedyPlan
from cove.skills.levels import TASK_ARGS, library_for, plan_for

TASKS = ("put_mug_in_bin", "stack_blocks", "mug_on_plate", "block_to_shelf")
KINDS = ("none", "slip", "push", "tip", "move_target", "ee_bump")
VAL_LO, VAL_HI = 1_000_000, 2_000_000


def task_success(scene_name: str, task: str) -> str:
    from cove.envs.scenes import get_scene
    return get_scene(scene_name).task(task).success


def make_event(kind: str, task: str, seed: int, max_steps: int) -> dict | None:
    """Same draws as experiments.disturbance_event (rng([seed, 99]): magnitude, then timing)."""
    if kind == "none":
        return None
    obj, dest, _ = TASK_ARGS[task]
    rng = np.random.default_rng([seed, 99])
    mag = float(rng.uniform(0.5, 1.5))
    dl = max_steps // 2
    if kind == "slip":
        return {"d": Disturbance("slip", obj, mag), "when": f"holding({obj})", "after": int(rng.integers(15, 40)), "deadline": dl}
    if kind in ("push", "tip"):
        return {"d": Disturbance(kind, obj, mag), "at": int(rng.integers(40, 160))}
    if kind == "move_target":
        return {"d": Disturbance("move_target", dest, mag), "when": f"holding({obj})", "after": int(rng.integers(10, 30)), "deadline": dl}
    if kind == "ee_bump":
        return {"d": Disturbance("ee_bump", None, mag), "when": f"holding({obj})", "after": int(rng.integers(10, 40)), "deadline": dl}
    raise ValueError(kind)


def run_batch(sim, eps: list[dict], privileged: bool, max_steps: int, log, upright: str = "all") -> list[dict]:
    """eps[k] runs in env slot k + 1 (slot 0 idles)."""
    from cove.envs.perception import PerceptionModel

    B = sim.num_envs
    scene = sim.scene_info()
    seeds = [eps[0]["seed"] - 1] + [e["seed"] for e in eps] + [eps[0]["seed"] - 2] * (B - 1 - len(eps))
    sim.reset(seeds)
    lib = library_for("mid", privileged)
    per = None if privileged else PerceptionModel(B, len(scene.objects), seeds=seeds)
    runner = OptionRunner(sim, lib, perception=per, stop_on_skill_end=True)
    slots = np.arange(1, len(eps) + 1)
    plans, succ_expr = {}, {}
    for e in eps:
        t = e["task"]
        if t not in plans:
            obj = TASK_ARGS[t][0]
            succ_expr[t] = task_success(scene.scene, t)
            # upright policy: all = every task may stand a tipped object up; needed = only tasks whose success
            # predicate requires upright(...); none = plan only
            use = upright == "all" or (upright == "needed" and "upright(" in succ_expr[t])
            plans[t] = GreedyPlan(plan_for("mid", t) + ([("upright", {"obj": obj})] if use else []), lib)
    task_of = np.array([e["task"] for e in eps])
    ev = [make_event(e["kind"], e["task"], e["seed"], max_steps) for e in eps]
    fired = np.array([x is None for x in ev])
    fired_step = np.full(len(eps), -1)
    cond_n = np.zeros(len(eps), np.int64)
    success = np.zeros(len(eps), bool)
    success_step = np.full(len(eps), -1)
    lvl_before = np.full(len(eps), np.nan)
    hist: list[dict[str, int]] = [{} for _ in eps]
    st = sim.state()
    for t in range(max_steps):
        # disturbances
        todo = [k for k in range(len(eps)) if not fired[k]]
        if todo:
            groups: dict[str, list[int]] = {}
            for k in todo:
                x = ev[k]
                if "at" in x:
                    go = t >= x["at"]
                else:
                    h = bool(check_batch(x["when"], st, scene)[slots[k]])
                    cond_n[k] = cond_n[k] + 1 if h else 0
                    go = cond_n[k] >= x["after"] or t >= x["deadline"]
                if go:
                    groups.setdefault(repr(x["d"]), []).append(k)
            for _, ks in groups.items():
                sim.disturb(ev[ks[0]]["d"], [int(slots[k]) for k in ks])
                for k in ks:
                    fired[k], fired_step[k] = True, t
            if groups:
                st = sim.state()
        # success latch
        for tk in set(task_of[~success]):
            ks = np.nonzero((task_of == tk) & ~success)[0]
            ok = check_batch(succ_expr[tk], st, scene)[slots[ks]]
            for k in ks[ok]:
                success[k], success_step[k] = True, t
                runner.release([int(slots[k])])
        # assign idle envs
        items = []
        for tk, gp in plans.items():
            ks = [k for k in np.nonzero((task_of == tk) & ~success)[0] if runner.current(int(slots[k])) is None]
            if not ks:
                continue
            ch = gp.choose(st, scene)
            for k in ks:
                c = ch[int(slots[k])]
                if c is not None:
                    items.append((int(slots[k]), c[0], c[1]))
                    hist[k][c[0]] = hist[k].get(c[0], 0) + 1
        if items:
            runner.assign_many(items)
        if not (runner.env_group >= 0).any() and fired.all():
            break
        _, _, st = runner.step(st)
    out = []
    obj_idx = {t: scene.index(TASK_ARGS[t][0]) for t in plans}
    for k, e in enumerate(eps):
        s = int(slots[k])
        j = obj_idx[e["task"]]
        o = TASK_ARGS[e["task"]][0]
        fin = {p: bool(check_batch(f"{p}({o})", st, scene)[s]) for p in ("upright", "tipped", "holding")}
        out.append({**e, "privileged": privileged, "upright_policy": upright, "success": bool(success[k]), "success_step": int(success_step[k]),
                    "fired_step": int(fired_step[k]), "chunks": hist[k],
                    "final": {**fin, "obj_z": float(st.obj_pos[s, j, 2]),
                              "off_counter": bool(st.obj_pos[s, j, 2] < scene.table_z - 0.05)}})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--n", type=int, default=64, help="episodes per (task, kind) cell")
    ap.add_argument("--seed", type=int, default=1_700_000)
    ap.add_argument("--modes", default="noisy")
    ap.add_argument("--batch", type=int, default=256, help="episodes per sim batch (envs = batch + 1)")
    ap.add_argument("--max_steps", type=int, default=900)
    ap.add_argument("--shuffle", type=int, default=0, help="nonzero: permute episode -> slot/batch (noise check)")
    ap.add_argument("--backend", default="isaac")
    ap.add_argument("--upright", default="all", choices=("all", "needed", "none"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    tasks = TASKS if a.tasks == "all" else tuple(a.tasks.split(","))
    kinds = tuple(a.kinds.split(","))
    eps = []
    for ti, t in enumerate(TASKS):
        for ki, kd in enumerate(KINDS):
            if t in tasks and kd in kinds:
                for i in range(a.n):
                    seed = a.seed + 10_000 * ti + 1_000 * ki + i
                    assert VAL_LO <= seed < VAL_HI, "validation-range seeds only"
                    eps.append({"task": t, "kind": kd, "seed": seed})
    if a.shuffle:
        np.random.default_rng(a.shuffle).shuffle(eps)
    pr = lambda m: print(m, flush=True)  # noqa: E731
    if a.backend == "mock":
        from cove.envs.mock import MockSim
        sim = MockSim(a.batch + 1, seeds=range(a.batch + 1))
        hard_exit = lambda c: None  # noqa: E731
    else:
        from cove.envs.isaac import IsaacSim, IsaacSimCfg, hard_exit
        from cove.envs.scenes import get_scene
        sim = IsaacSim(get_scene("counter"), num_envs=a.batch + 1, cfg=IsaacSimCfg(cameras=False))
    res: list[dict] = []

    def dump():
        if a.json:
            open(a.json, "w").write(json.dumps(res))
    t0 = time.time()
    try:
        for mode in a.modes.split(","):
            for b0 in range(0, len(eps), a.batch):
                chunk = eps[b0:b0 + a.batch]
                r = run_batch(sim, chunk, mode == "priv", a.max_steps, pr, upright=a.upright)
                res.extend(r)
                dump()
                pr(f"[{mode}] batch {b0 // a.batch} ({len(chunk)} eps) success {np.mean([x['success'] for x in r]):.2f} "
                   f"t={time.time() - t0:.0f}s")
        pr(table(res))
        pr(f"done in {time.time() - t0:.0f}s")
    except BaseException:
        import traceback
        traceback.print_exc()
    finally:
        dump()
        hard_exit(0)


def table(res: list[dict]) -> str:
    lines = []
    for mode in sorted({r["privileged"] for r in res}):
        lines.append(f"== {'privileged' if mode else 'noisy'} (success / n) ==")
        ks = [k for k in KINDS if any(r["kind"] == k for r in res)]
        lines.append(f"{'task':16s} " + " ".join(f"{k:>12s}" for k in ks))
        for t in TASKS:
            row = []
            for k in ks:
                c = [r["success"] for r in res if r["task"] == t and r["kind"] == k and r["privileged"] == mode]
                row.append(f"{sum(c):>5d}/{len(c):<6d}" if c else f"{'-':>12s}")
            lines.append(f"{t:16s} " + " ".join(row))
    return "\n".join(lines)


if __name__ == "__main__":
    main()
