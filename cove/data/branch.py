"""Counterfactual branching: Q-hat(s, k) from stored states.

For a stored state and a pool of grounded options (skill, params), the snapshot is
restored into ``rollouts`` envs per option (units are packed across options AND
states to fill ``sim.num_envs``); each env runs the skill for its variable-length
chunk (``done_when`` after >= ``min_chunk_steps``, or ``card.max_steps``), then a
greedy scripted-plan continuation for ``follow_up_horizon`` steps so the outcome
reflects downstream value. Rollouts differ through per-rollout perception seeds,
action noise and dynamics noise (``backends.perturb_snapshot``).

Per (state, option) a ``BranchResult`` is cached under
``branches/<episode>/<state>.jsonl`` keyed by (state_id, skill, skill_version,
params hash); a library change therefore only branches new/changed skills.

Failure taxonomy (chunk outcome; first match wins, "" = success):
``dropped`` (something was held at start/during the chunk and nothing is held at
its end), ``tipped`` (an upright object ended tipped), ``out_of_workspace`` (an
object fell off the counter / left the workspace), ``collision`` (a movable object
not named in the params moved > 3 cm), ``wrong_object`` (holding an object not
named in the params), ``precondition_unmet`` (card precondition false at t0),
``timeout``.

CLI: ``python -m cove.data.branch --root DATA [--backend mock|isaac] [--smoke]``
     ``python -m cove.data.branch --root DATA --fidelity``  (README gate)
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from cove.core.geometry import up_alignment
from cove.core.io import from_dict, load_snapshot, to_jsonable
from cove.core.predicates import format_template
from cove.core.types import ARBITER_EVERY, ESCALATE_SKILL, SAFE_SKILL, BranchResult, Disturbance, SimBackend, Snapshot, StateRecord
from cove.data.backends import make_perception, perturb_snapshot, reseed_perception_state
from cove.data.config import DataConfig
from cove.data.rollout import OptionRunner, select
from cove.data.storage import Layout, append_jsonl, iter_states, load_arrays, read_jsonl, write_json
from cove.data.tasks import GreedyPlan, TaskContext, safe_check, task_context
from cove.data.throughput import Throughput
from cove.planner import VocabEntry, enumerate_candidates
from cove.skills.library import SkillLibrary

FAILURE_LABELS = ("", "timeout", "dropped", "tipped", "wrong_object", "precondition_unmet", "collision",
                  "out_of_workspace")
COLLISION_DISP = 0.03
Step = tuple[str, dict[str, Any]]


def params_hash(params: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(to_jsonable(params), sort_keys=True).encode()).hexdigest()[:12]


def branch_key(skill: str, version: int, params: dict[str, Any]) -> str:
    """Cache key within a state: (skill, skill_version, params hash)."""
    return f"{skill}|v{version}|{params_hash(params)}"


def _seed(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha1("|".join(map(str, parts)).encode()).digest()[:8], "little")


def param_objects(params: dict[str, Any], names: Iterable[str]) -> set[str]:
    ns = set(names)
    return {v for v in params.values() if isinstance(v, str) and v in ns}


# ------------------------------------------------------------------ cache
class BranchCache:
    def __init__(self, root: str):
        self.lay = Layout(root)
        self._mem: dict[str, dict[str, BranchResult]] = {}

    def results(self, rec: StateRecord) -> dict[str, BranchResult]:
        if rec.state_id not in self._mem:
            d = {}
            for row in read_jsonl(self.lay.branch_file(rec.episode_id, rec.state_id)):
                d[row["key"]] = from_dict(BranchResult, row["result"])
            self._mem[rec.state_id] = d
        return self._mem[rec.state_id]

    def put(self, rec: StateRecord, key: str, res: BranchResult) -> None:
        append_jsonl(self.lay.branch_file(rec.episode_id, rec.state_id),
                     [json.dumps({"key": key, "result": to_jsonable(res)})])
        self.results(rec)[key] = res

    def eval(self, rec: StateRecord) -> dict[str, Any] | None:
        p = self.lay.eval_file(rec.episode_id, rec.state_id)
        return json.loads(p.read_text()) if p.exists() else None

    def put_eval(self, rec: StateRecord, ev: dict[str, Any]) -> None:
        write_json(self.lay.eval_file(rec.episode_id, rec.state_id), ev)


# ------------------------------------------------------------ option pool
def option_pool(library: SkillLibrary, rec: StateRecord, meta: dict[str, Any], ev: dict[str, Any],
                ctx: TaskContext, cfg: DataConfig, scene_objects: Sequence[Any]) -> list[Step]:
    """Deterministic set of grounded options branched for a state: library x present
    objects (``candidates.enumerate_candidates``), plus the task's scripted plan and
    recovery steps and the running option. Stable under library growth (unless the
    ``max_pool`` cap binds), so relabeling only branches new skills."""
    bc = cfg.branch
    present = list(ev["present"])
    if bc.pool_objects == "task":
        keep = [o for o in present if o in ctx.objects()]
        rest = sorted(o for o in present if o not in keep)
        rng = np.random.default_rng(_seed(rec.state_id, "distractors"))
        keep += [rest[i] for i in rng.permutation(len(rest))[:bc.pool_distractors]]
    else:
        keep = present
    vocab = [VocabEntry(o.name, o.category, o.graspable, o.container, o.static) for o in scene_objects
             if o.name in keep]
    cards = library.cards()
    cs = enumerate_candidates(cards, vocab, max_candidates=bc.max_pool + 2)
    out: list[Step] = []
    seen: set[str] = set()

    def add(skill: str, params: dict[str, Any]) -> None:
        if skill == ESCALATE_SKILL or skill not in library:
            return
        if not param_objects(params, [o.name for o in scene_objects]) <= set(present) and params:
            return
        k = f"{skill}|{params_hash(params)}"
        if k not in seen:
            seen.add(k)
            out.append((skill, dict(params)))

    for c in cs.candidates:
        add(c.skill, c.params)
    for s, p in ctx.plan + ctx.recovery:
        add(s, p)
    if rec.current_skill:
        add(rec.current_skill, rec.current_params or {})
    return out


# ---------------------------------------------------------------- jobs
@dataclass
class _Job:
    rec: StateRecord
    meta: dict[str, Any]
    snap: Snapshot
    perc: dict[str, np.ndarray] | None
    ctx: TaskContext
    skill: str
    params: dict[str, Any]
    version: int
    key: str
    n: int
    outs: list[dict[str, Any]] = field(default_factory=list)


class Brancher:
    def __init__(self, sim: SimBackend, library: SkillLibrary, cfg: DataConfig, root: str,
                 log: Callable[[str], None] = print):
        self.sim, self.lib, self.cfg = sim, library, cfg
        self.root = root
        self.lay = Layout(root)
        self.cache = BranchCache(root)
        self.scene = sim.scene_info()
        self.log = log
        self.tp = Throughput(self.lay.p("logs/throughput.jsonl"), "branch")
        self.perc = make_perception(sim) if cfg.collect.perception else None
        self._greedy: dict[str, GreedyPlan] = {}
        self._ctx: dict[str, TaskContext] = {}
        self.n_branched = 0  # BranchResults computed (not cached) by this instance
        self.branched_keys: list[tuple[str, str]] = []

    # ------------------------------------------------------------ helpers
    def ctx(self, task: str) -> TaskContext:
        if task not in self._ctx:
            self._ctx[task] = task_context(self.cfg, task, self.scene.scene)
        return self._ctx[task]

    def greedy(self, task: str) -> GreedyPlan:
        if task not in self._greedy:
            self._greedy[task] = GreedyPlan(self.ctx(task).plan, self.lib)
        return self._greedy[task]

    def load_snapshot(self, rec: StateRecord) -> Snapshot:
        return load_snapshot(self.lay.p(rec.snapshot_path))

    def load_perception(self, meta: dict[str, Any]) -> dict[str, np.ndarray] | None:
        p = meta.get("perception_path")
        return load_arrays(self.lay.p(p)) if (p and self.perc is not None) else None

    def state_eval(self, rec: StateRecord, meta: dict[str, Any], snap: Snapshot | None = None) -> dict[str, Any]:
        """Privileged summary of the stored state (cached): present objects, checkpoint truth, progress."""
        ev = self.cache.eval(rec)
        if ev is not None:
            return ev
        snap = snap or self.load_snapshot(rec)
        self.sim.restore(snap, [0])
        st = select(self.sim.state(), [0])
        ctx = self.ctx(meta["task"])
        names = [o.name for o in self.scene.objects]
        present = [n for n in names if safe_check(f"present({n})", st, self.scene)[0]]
        sub_cp = meta.get("subgoal_checkpoint") or ""
        ev = {"present": present,
              "checkpoints": {c: bool(safe_check(c, st, self.scene)[0]) for c in ctx.checkpoints},
              "progress": float(ctx.progress(st, self.scene)[0]),
              "subgoal_checkpoint": sub_cp,
              "subgoal_reached": bool(safe_check(sub_cp, st, self.scene)[0]) if sub_cp else False,
              "task_success": bool(ctx.success(st, self.scene)[0]),
              "n_stages": len(ctx.checkpoints)}
        self.cache.put_eval(rec, ev)
        return ev

    def pool(self, rec: StateRecord, meta: dict[str, Any], ev: dict[str, Any] | None = None) -> list[Step]:
        ev = ev or self.state_eval(rec, meta)
        return option_pool(self.lib, rec, meta, ev, self.ctx(meta["task"]), self.cfg, self.scene.objects)

    def missing(self, rec: StateRecord, meta: dict[str, Any], options: Sequence[Step] | None = None) -> list[Step]:
        opts = self.pool(rec, meta) if options is None else options
        have = self.cache.results(rec)
        return [(s, p) for s, p in opts if branch_key(s, self.lib.card(s).version, p) not in have]

    # ---------------------------------------------------------------- run
    def branch(self, items: Iterable[tuple[StateRecord, dict[str, Any]]],
               options: dict[str, Sequence[Step]] | None = None) -> dict[str, Any]:
        """Branch every missing (state, option) for the given states; returns counts."""
        jobs: list[_Job] = []
        n_states, n_cached = 0, 0
        for rec, meta in items:
            n_states += 1
            snap = self.load_snapshot(rec)
            ev = self.state_eval(rec, meta, snap)
            opts = options.get(rec.state_id) if options else None
            pool = self.pool(rec, meta, ev) if opts is None else list(opts)
            miss = self.missing(rec, meta, pool)
            n_cached += len(pool) - len(miss)
            if not miss:
                continue
            perc = self.load_perception(meta)
            ctx = self.ctx(meta["task"])
            for s, p in miss:
                v = self.lib.card(s).version
                jobs.append(_Job(rec, meta, snap, perc, ctx, s, p, v, branch_key(s, v, p), self.cfg.branch.rollouts))
            if not self.cfg.branch.batch_across_states:
                self._run_jobs(jobs)
                jobs = []
        self._run_jobs(jobs)
        self.tp.flush()
        return {"states": n_states, "branched": self.n_branched, "cached": n_cached, **self.tp.summary()}

    def _run_jobs(self, jobs: list[_Job]) -> None:
        units = [(j, r) for j in jobs for r in range(j.n)]
        B = self.sim.num_envs
        for i in range(0, len(units), B):
            t0 = time.perf_counter()
            batch = units[i:i + B]
            steps = self._run_units(batch)
            fin = []
            for j in {id(j): j for j, _ in batch}.values():
                if len(j.outs) == j.n:
                    fin.append(j)
                    res = self._result(j)
                    self.cache.put(j.rec, j.key, res)
                    self.n_branched += 1
                    self.branched_keys.append((j.rec.state_id, j.key))
                    j.outs = []
            self.tp.add(seconds=time.perf_counter() - t0, branches=len(fin), rollouts=len(batch),
                        env_steps=steps)
        if units:
            self.log(self.tp.line())

    def _run_units(self, units: list[tuple[_Job, int]]) -> int:
        sim, bc, B = self.sim, self.cfg.branch, self.sim.num_envs
        n = len(units)
        rngs, snaps, groups = [], [], []
        for k, (j, r) in enumerate(units):
            rng = np.random.default_rng(_seed(j.rec.state_id, j.key, r))
            snaps.append(perturb_snapshot(j.snap, rng, bc.dynamics_noise))
            groups.append([k])
            if self.perc is not None and j.perc is not None:
                ps = reseed_perception_state(j.perc, int(rng.integers(2**31))) if bc.perception_reseed else j.perc
                self.perc.set_state(ps, [k])
            rngs.append(rng)
        if n < B:  # fill unused envs with a copy (they idle)
            snaps.append(units[0][0].snap)
            groups.append(list(range(n, B)))
            rngs += [np.random.default_rng(0)] * (B - n)
        restore_many = getattr(sim, "restore_many", None)
        if callable(restore_many):  # one sim write (IsaacSim)
            restore_many(snaps, groups)
        else:
            for s, g in zip(snaps, groups):
                sim.restore(s, g)
        st0 = sim.state()
        runner = OptionRunner(sim, self.lib, self.perc, bc.min_chunk_steps, bc.action_noise_std, rngs)
        runner.set_noise(range(n))
        by_job: dict[int, list[int]] = defaultdict(list)
        for k, (j, _) in enumerate(units):
            by_job[id(j)].append(k)
        jobs = {id(j): j for j, _ in units}
        names = [o.name for o in self.scene.objects]
        movable = [o.name for o in self.scene.objects if o.graspable and not o.static]
        lvl0 = np.zeros(B)
        pre = np.zeros(B, dtype=bool)
        for jid, ks in by_job.items():
            j = jobs[jid]
            sub = select(st0, ks)
            lvl0[ks] = j.ctx.progress(sub, self.scene)
            try:
                pre[ks] = safe_check(format_template(self.lib.card(j.skill).precondition, j.params), sub, self.scene)
            except KeyError:
                pre[ks] = False
            runner.assign(ks, j.skill, j.params)
        hold_seen = safe_check("holding(any)", st0, self.scene)
        up0 = up_alignment(st0.obj_quat)
        phase = np.where(np.arange(B) < n, 0, 2)
        chunk_steps = np.zeros(B, dtype=int)
        success = np.zeros(B, dtype=bool)
        follow_left = np.full(B, bc.follow_up_horizon)
        level, t_level = lvl0.copy(), np.zeros(B, dtype=int)
        chunk_info: dict[int, dict[str, Any]] = {}
        t = 0
        hard_cap = max(self.lib.card(j.skill).max_steps for j in jobs.values()) + bc.follow_up_horizon + 10
        while (phase < 2).any() and t < hard_cap:
            st = sim.state()
            idle = [k for k in range(n) if phase[k] == 1 and runner.env_group[k] < 0]
            if idle:
                items = []
                by_task: dict[str, list[int]] = defaultdict(list)
                for k in idle:
                    by_task[units[k][0].meta["task"]].append(k)
                for task, ks in by_task.items():
                    ch = self.greedy(task).choose(select(st, ks), self.scene)
                    items += [(k,) + c for k, c in zip(ks, ch) if c is not None]
                runner.assign_many(items)
            was = phase.copy()
            done, timeout, new = runner.step(st)
            t += 1
            end = (was == 0) & (done | timeout)
            in_chunk = was == 0
            if in_chunk.any():
                hold_seen[in_chunk] |= safe_check("holding(any)", select(new, np.nonzero(in_chunk)[0]), self.scene)
            tick = t % ARBITER_EVERY == 0
            check = np.nonzero((was < 2) & (tick | end))[0]
            for jid, ks in by_job.items():
                ks = [k for k in ks if k in set(check)]
                if not ks:
                    continue
                j = jobs[jid]
                lv = j.ctx.progress(select(new, ks), self.scene)
                for k, l in zip(ks, lv):
                    if abs(l - level[k]) > 1e-9:
                        level[k], t_level[k] = l, t
            for k in np.nonzero(end)[0]:
                j = units[k][0]
                chunk_steps[k], success[k] = t, done[k]
                chunk_info[k] = self._chunk_end(j, k, new, st0, up0, hold_seen[k], pre[k], names, movable, level[k])
                phase[k] = 1 if bc.follow_up_horizon > 0 else 2
                runner.release([k])
            fol = (was == 1)
            follow_left[fol] -= 1
            if fol.any():
                for jid, ks in by_job.items():
                    ks = [k for k in ks if fol[k]]
                    if ks:
                        okk = jobs[jid].ctx.success(select(new, ks), self.scene)
                        for k, o in zip(ks, okk):
                            if o or follow_left[k] <= 0:
                                phase[k] = 2
                                runner.release([k])
        stf = sim.state()
        for k in range(n):
            j = units[k][0]
            if k not in chunk_info:  # hard cap hit inside the chunk
                chunk_steps[k] = t
                chunk_info[k] = self._chunk_end(j, k, stf, st0, up0, hold_seen[k], pre[k], names, movable, level[k])
            lv_end = float(j.ctx.progress(select(stf, [k]), self.scene)[0])
            if abs(lv_end - level[k]) > 1e-9:
                level[k], t_level[k] = lv_end, t
            ci = chunk_info[k]
            j.outs.append({**ci, "success": bool(success[k]), "steps": int(chunk_steps[k]),
                           "progress": float(np.clip(lv_end - lvl0[k], -1, 1)),
                           "chunk_progress": float(np.clip(ci["chunk_level"] - lvl0[k], -1, 1)),
                           "t_end": int(t_level[k]), "follow_up_steps": int(t - chunk_steps[k]),
                           "task_success": bool(j.ctx.success(select(stf, [k]), self.scene)[0]),
                           "precondition": bool(pre[k])})
            j.outs[-1]["failure"] = "" if success[k] else ci["failure"]
        return runner.env_steps

    def _chunk_end(self, j: _Job, k: int, st, st0, up0, hold_seen: bool, pre: bool, names, movable,
                   level: float) -> dict[str, Any]:
        sub = select(st, [k])
        held = [o for o in movable if safe_check(f"holding({o})", sub, self.scene)[0]]
        pobj = param_objects(j.params, names)
        disp = np.linalg.norm(st.obj_pos[k, :, :2] - st0.obj_pos[k, :, :2], axis=-1)
        up1 = up_alignment(st.obj_quat[k])
        tipped = [names[i] for i in range(len(names)) if up0[k, i] > 0.94 and up1[i] < 0.5]
        lo, hi = np.array(self.scene.workspace_lo), np.array(self.scene.workspace_hi)
        tz = self.scene.table_z
        present0 = st0.obj_pos[k, :, 2] > tz - 0.5
        off = present0 & ((st.obj_pos[k, :, 2] < tz - 0.05) | (st.obj_pos[k, :, 0] < lo[0] - 0.05) |
                          (st.obj_pos[k, :, 0] > hi[0] + 0.05) | (np.abs(st.obj_pos[k, :, 1]) > max(abs(lo[1]), hi[1]) + 0.05))
        bumped = [n for i, n in enumerate(names) if n in movable and n not in pobj and disp[i] > COLLISION_DISP]
        sub_cp = j.meta.get("subgoal_checkpoint") or ""
        if hold_seen and not held:
            fail = "dropped"
        elif tipped:
            fail = "tipped"
        elif off.any():
            fail = "out_of_workspace"
        elif bumped:
            fail = "collision"
        elif held and not set(held) <= pobj:
            fail = "wrong_object"
        elif not pre:
            fail = "precondition_unmet"
        else:
            fail = "timeout"
        return {"failure": fail, "held_end": held[0] if held else "", "tipped": tipped, "bumped": bumped,
                "disp": {n: float(disp[i]) for i, n in enumerate(names) if disp[i] > 1e-3},
                "subgoal_reached": bool(safe_check(sub_cp, sub, self.scene)[0]) if sub_cp else False,
                "chunk_level": float(level)}

    def _result(self, j: _Job) -> BranchResult:
        o = j.outs
        disp: dict[str, list[float]] = defaultdict(list)
        for x in o:
            for name, d in x["disp"].items():
                disp[name].append(d)
        tipped = defaultdict(int)
        for x in o:
            for name in x["tipped"]:
                tipped[name] += 1
        effects = {
            "chunk_progress": np.array([x["chunk_progress"] for x in o]),
            "t_end": np.array([x["t_end"] for x in o]),
            "follow_up_steps": np.array([x["follow_up_steps"] for x in o]),
            "task_success": np.array([x["task_success"] for x in o]),
            "precondition": bool(o[0]["precondition"]),
            "held_end": [x["held_end"] for x in o],
            "displacement": {k: float(np.sum(v) / len(o)) for k, v in disp.items()},
            "tipped": {k: v / len(o) for k, v in tipped.items()},
            "bumped": sorted({b for x in o for b in x["bumped"]}),
            "n_stages": len(j.ctx.checkpoints),
            "follow_up_horizon": self.cfg.branch.follow_up_horizon,
        }
        return BranchResult(
            state_id=j.rec.state_id, skill=j.skill, skill_version=j.version, params=dict(j.params), n_rollouts=len(o),
            success=np.array([x["success"] for x in o]), subgoal_reached=np.array([x["subgoal_reached"] for x in o]),
            steps=np.array([x["steps"] for x in o]), progress=np.array([x["progress"] for x in o]),
            failure=[x["failure"] for x in o], effects=effects)


# ------------------------------------------------------- branching fidelity
def replay_divergence(sim: SimBackend, snap: Snapshot, actions: np.ndarray, ref: dict[str, np.ndarray],
                      events: Sequence[tuple[int, Disturbance]] = (), env_ids: Sequence[int] | None = None,
                      t0: int | None = None) -> dict[str, float]:
    """Restore ``snap`` into ``env_ids`` (default: all), replay ``actions`` ((T,7), for global steps
    t0..t0+T-1, other envs idle), re-inject ``events`` (global step, Disturbance) and return the max
    deviation from the recorded trace ``ref`` (keys ee_pos (T,3), obj_pos (T,M,3), grip (T,))."""
    ids = list(range(sim.num_envs)) if env_ids is None else [int(e) for e in env_ids]
    t0 = snap.step if t0 is None else t0
    sim.restore(snap, ids)
    ev = defaultdict(list)
    for s, d in events:
        ev[int(s)].append(d)
    out = {"ee": 0.0, "obj": 0.0, "grip": 0.0}
    for i, a in enumerate(actions):
        s = t0 + i
        if i > 0:
            for d in ev.get(s, []):
                sim.disturb(d, ids)
        full = np.zeros((sim.num_envs, actions.shape[1]))
        full[:, 6] = np.clip(sim.state().gripper_width / 0.04 - 1, -1, 1)
        full[ids] = a
        sim.step(full)
        st = sim.state()
        out["ee"] = max(out["ee"], float(np.abs(st.ee_pos[ids] - ref["ee_pos"][i]).max()))
        out["obj"] = max(out["obj"], float(np.abs(st.obj_pos[ids] - ref["obj_pos"][i]).max()))
        out["grip"] = max(out["grip"], float(np.abs(st.gripper_width[ids] - ref["grip"][i]).max()))
    out["max"] = max(out.values())
    return out


def fidelity_check(sim: SimBackend, root: str, n_states: int = 4, horizon: int = 60, tol: float = 0.0,
                   seed: int = 0) -> dict[str, Any]:
    """README gate: replay recorded episode segments from their stored snapshots (on-disk round
    trip included) and report the max state divergence vs the recorded trace. Exact (0.0) on MockSim;
    ``tol`` (metres) is the pass threshold, e.g. ~1e-3 on Isaac."""
    lay = Layout(root)
    recs = [(r, m) for r, m in iter_states(root) if lay.trace_path(r.episode_id).exists()]
    rng = np.random.default_rng(seed)
    pick = [recs[i] for i in rng.permutation(len(recs))[:n_states]]
    per = []
    for rec, _ in pick:
        tr = load_arrays(lay.trace_path(rec.episode_id))
        snap = load_snapshot(lay.p(rec.snapshot_path))
        t0 = snap.step
        T = min(horizon, len(tr["actions"]) - t0)
        if T <= 0:
            continue
        events = [(int(s), from_dict(Disturbance, json.loads(str(js))))
                  for s, js in zip(tr["event_steps"], tr["event_json"])]
        ref = {k: tr[k][t0:t0 + T] for k in ("ee_pos", "obj_pos", "grip")}
        d = replay_divergence(sim, snap, tr["actions"][t0:t0 + T], ref, events, t0=t0)
        per.append({"state_id": rec.state_id, "steps": T, **d})
    mx = max((p["max"] for p in per), default=float("nan"))
    return {"max_divergence": mx, "tol": tol, "pass": bool(per) and mx <= tol, "per_state": per,
            "backend": sim.name}


# ---------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    from cove.data.cli import base_parser, setup

    ap = base_parser("Counterfactual branching over stored states (cached).")
    ap.add_argument("--split", action="append", default=None)
    ap.add_argument("--max-states", type=int, default=None)
    ap.add_argument("--fidelity", action="store_true", help="run the branching-fidelity check instead")
    args = ap.parse_args(argv)
    cfg, sim, lib = setup(args, cameras=False)
    if args.fidelity:
        out = fidelity_check(sim, args.root, horizon=cfg.branch.fidelity_horizon, tol=cfg.branch.fidelity_tol)
    else:
        items = list(iter_states(args.root, args.split or ("train", "val", "test")))[:args.max_states]
        out = Brancher(sim, lib, cfg, args.root).branch(items)
    print(json.dumps(to_jsonable(out)))
    return out


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
