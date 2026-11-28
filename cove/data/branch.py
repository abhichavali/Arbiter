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

import dataclasses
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


def keep_state(rec: StateRecord, bc: Any) -> bool:
    """Deterministic per-state subsample for branching (``keep_prob`` / ``keep_prob_disturbed``)."""
    p = float(bc.keep_prob_disturbed if rec.source == "disturbed" else bc.keep_prob)
    if p >= 1.0:
        return True
    return (_seed(rec.state_id, "keep") % 10_000) / 10_000.0 < p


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

    held_ok = rec.split in tuple(getattr(bc, "held_out_splits", ("test",)))

    def add(skill: str, params: dict[str, Any]) -> None:
        if skill == ESCALATE_SKILL or skill not in library:
            return
        if not ctx.allows(skill, params):  # option-set rule (DataConfig.upright_policy)
            return
        if library.card(skill).held_out and not held_ok:
            return  # never labeled outside held_out_splits (label.py drops them): do not pay for branching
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

    def _eval_from_state(self, st: Any, k: int, meta: dict[str, Any]) -> dict[str, Any]:
        ctx = self.ctx(meta["task"])
        names = [o.name for o in self.scene.objects]
        sub_cp = meta.get("subgoal_checkpoint") or ""
        return {"present": [n for n in names if safe_check(f"present({n})", st, self.scene)[k]],
                "checkpoints": {c: bool(safe_check(c, st, self.scene)[k]) for c in ctx.checkpoints},
                "progress": float(ctx.progress(st, self.scene)[k]),
                "subgoal_checkpoint": sub_cp,
                "subgoal_reached": bool(safe_check(sub_cp, st, self.scene)[k]) if sub_cp else False,
                "task_success": bool(ctx.success(st, self.scene)[k]),
                "n_stages": len(ctx.checkpoints)}

    def state_eval(self, rec: StateRecord, meta: dict[str, Any], snap: Snapshot | None = None) -> dict[str, Any]:
        """Privileged summary of the stored state (cached): present objects, checkpoint truth, progress."""
        ev = self.cache.eval(rec)
        if ev is not None:
            return ev
        snap = snap or self.load_snapshot(rec)
        self.sim.restore(snap, [0])
        ev = self._eval_from_state(self.sim.state(), 0, meta)
        self.cache.put_eval(rec, ev)
        return ev

    def state_evals(self, items: Sequence[tuple[StateRecord, dict[str, Any]]]) -> None:
        """Compute missing state evals in batches of ``num_envs`` (one restore_many + one state() per batch;
        a per-state restore costs a full-sim flush substep, ~0.4 s at 2048 envs)."""
        todo = [(r, m) for r, m in items if self.cache.eval(r) is None]
        B = self.sim.num_envs
        rm = getattr(self.sim, "restore_many", None)
        for i in range(0, len(todo), B):
            chunk = todo[i:i + B]
            snaps = [self.load_snapshot(r) for r, _ in chunk]
            groups = [[k] for k in range(len(chunk))]
            if callable(rm):
                rm(snaps, groups)
            else:
                for s_, g_ in zip(snaps, groups):
                    self.sim.restore(s_, g_)
            st = self.sim.state()
            for k, (r, m) in enumerate(chunk):
                self.cache.put_eval(r, self._eval_from_state(st, k, m))
        if todo:
            self.log(f"[branch] state evals: {len(todo)} computed")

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
        items = list(items)
        self.state_evals(items)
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
        if not units:
            return
        t0 = time.perf_counter()
        done_jobs: list[_Job] = []

        def on_unit(j: _Job) -> None:
            if len(j.outs) == j.n:
                res = self._result(j)
                self.cache.put(j.rec, j.key, res)
                self.n_branched += 1
                self.branched_keys.append((j.rec.state_id, j.key))
                j.outs = []
                done_jobs.append(j)

        def progress(n_done: int, steps: int) -> None:
            dt = time.perf_counter() - t0
            self.log(f"[branch] {n_done}/{len(units)} rollouts, {len(done_jobs)} branches, {steps} env-steps "
                     f"{dt:.0f}s ({steps / max(dt, 1e-9):.0f} env-steps/s, "
                     f"{n_done / max(dt, 1e-9):.1f} rollouts/s)")

        steps = self._run_units(units, on_unit, progress)
        self.tp.add(seconds=time.perf_counter() - t0, branches=len(done_jobs), rollouts=len(units), env_steps=steps)
        self.log(self.tp.line())

    def _run_units(self, units: list[tuple[_Job, int]], on_unit: Callable[[_Job], None] | None = None,
                   progress: Callable[[int, int], None] | None = None) -> int:
        """Run rollouts STREAMING through the sim's envs: a slot whose rollout finished (chunk + follow-up)
        is refilled with the next queued rollout (batched restore of >= ``refill_min`` free slots), so long
        chunks no longer idle the whole batch. Each rollout's clock starts at its own restore; its outcome is
        measured the step it finishes. Returns env-steps simulated (B per control step)."""
        sim, bc, B = self.sim, self.cfg.branch, self.sim.num_envs
        names = [o.name for o in self.scene.objects]
        movable = [o.name for o in self.scene.objects if o.graspable and not o.static]
        queue = list(range(len(units)))[::-1]  # pop() from the end = original order
        slot_u = np.full(B, -1, dtype=np.int64)  # unit index per env slot
        phase = np.full(B, 2, dtype=np.int64)  # 0 chunk, 1 follow-up, 2 free
        start = np.zeros(B, dtype=np.int64)
        chunk_steps = np.zeros(B, dtype=np.int64)
        success = np.zeros(B, dtype=bool)
        follow_left = np.zeros(B, dtype=np.int64)
        level, t_level = np.zeros(B), np.zeros(B, dtype=np.int64)
        lvl0 = np.zeros(B)
        pre = np.zeros(B, dtype=bool)
        hold_seen = np.zeros(B, dtype=bool)
        cap = np.zeros(B, dtype=np.int64)
        chunk_info: dict[int, dict[str, Any]] = {}
        rngs = [np.random.default_rng(0) for _ in range(B)]
        runner = OptionRunner(sim, self.lib, self.perc, bc.min_chunk_steps, bc.action_noise_std, rngs)
        restore_many = getattr(sim, "restore_many", None)
        refill_min = max(1, min(B, int(getattr(bc, "refill_min", 0) or max(16, B // 8))))
        st0: Any = None
        up0 = None
        gstep = 0
        n_done = 0
        last_log = time.perf_counter()

        def fill(slots: np.ndarray) -> Any:
            nonlocal st0, up0
            snaps, groups, ks = [], [], []
            if B > 1 and self.sim.name == "isaac":
                # Isaac env slot 0 is NOT used for rollouts: measured 2026-11-27, after earlier replays in the same
                # process an object restored onto the counter in env 0 (only) can fall through it (fidelity replays:
                # 1 of 8 copies off by 1.0 m in 71% of replays; envs 1..7 within mm). Root cause in cove/envs/isaac.py
                # is open; slot 0 just idles on a parked copy.
                slots = [k for k in slots if int(k) != 0]
            for k in slots:
                if not queue:
                    break
                ui = queue.pop()
                j, r = units[ui]
                rng = np.random.default_rng(_seed(j.rec.state_id, j.key, r))
                snaps.append(perturb_snapshot(j.snap, rng, bc.dynamics_noise))
                groups.append([int(k)])
                if self.perc is not None and j.perc is not None:
                    ps = reseed_perception_state(j.perc, int(rng.integers(2**31))) if bc.perception_reseed else j.perc
                    self.perc.set_state(ps, [int(k)])
                runner.noise_rngs[int(k)] = rng
                slot_u[k] = ui
                ks.append(int(k))
            if not ks:
                return None
            if st0 is None and len(ks) < B:  # first fill: park unused envs on a copy (they idle)
                rest = [k for k in range(B) if k not in set(ks)]
                snaps.append(units[slot_u[ks[0]]][0].snap)
                groups.append(rest)
            if callable(restore_many):  # one sim write (IsaacSim); others keep their state
                restore_many(snaps, groups)
            else:
                for s_, g_ in zip(snaps, groups):
                    sim.restore(s_, g_)
            stn = sim.state()
            ks_a = np.asarray(ks, dtype=np.int64)
            if st0 is None:
                st0 = select(stn, np.arange(B))
                up0 = up_alignment(st0.obj_quat)
            else:
                for f in dataclasses.fields(st0):
                    getattr(st0, f.name)[ks_a] = getattr(stn, f.name)[ks_a]
                up0[ks_a] = up_alignment(stn.obj_quat[ks_a])
            hs = safe_check("holding(any)", stn, self.scene)
            by_job: dict[int, list[int]] = defaultdict(list)
            for k in ks:
                by_job[id(units[slot_u[k]][0])].append(k)
            for ks_j in by_job.values():
                j = units[slot_u[ks_j[0]]][0]
                lv = j.ctx.progress(stn, self.scene)[ks_j]
                lvl0[ks_j] = lv
                try:
                    pre[ks_j] = safe_check(format_template(self.lib.card(j.skill).precondition, j.params), stn,
                                           self.scene)[ks_j]
                except KeyError:
                    pre[ks_j] = False
                runner.assign(ks_j, j.skill, j.params)
                cap[ks_j] = self.lib.card(j.skill).max_steps + bc.follow_up_horizon + 10
            level[ks_a], t_level[ks_a] = lvl0[ks_a], 0
            hold_seen[ks_a] = hs[ks_a]
            phase[ks_a] = 0
            start[ks_a] = gstep
            chunk_steps[ks_a] = 0
            success[ks_a] = False
            follow_left[ks_a] = bc.follow_up_horizon
            for k in ks:
                chunk_info.pop(k, None)
            runner.set_noise(ks_a, True)
            return stn

        def finish(k: int, stf: Any) -> None:
            nonlocal n_done
            j = units[slot_u[k]][0]
            t = int(gstep - start[k])
            if k not in chunk_info:  # hard cap hit inside the chunk
                chunk_steps[k] = t
                chunk_info[k] = self._chunk_end(j, k, stf, st0, up0, hold_seen[k], pre[k], names, movable, level[k])
            lv_end = float(j.ctx.progress(stf, self.scene)[k])
            if abs(lv_end - level[k]) > 1e-9:
                level[k], t_level[k] = lv_end, t
            ci = chunk_info[k]
            j.outs.append({**ci, "success": bool(success[k]), "steps": int(chunk_steps[k]),
                           "progress": float(np.clip(lv_end - lvl0[k], -1, 1)),
                           "chunk_progress": float(np.clip(ci["chunk_level"] - lvl0[k], -1, 1)),
                           "t_end": int(t_level[k]), "follow_up_steps": int(t - chunk_steps[k]),
                           "task_success": bool(j.ctx.success(stf, self.scene)[k]),
                           "precondition": bool(pre[k])})
            j.outs[-1]["failure"] = "" if success[k] else ci["failure"]
            runner.release([k])
            runner.set_noise([k], False)
            phase[k] = 2
            slot_u[k] = -1
            n_done += 1
            if on_unit is not None:
                on_unit(j)

        st = fill(np.arange(B))
        task_of = np.array([""] * B, dtype=object)
        while st is not None:
            busy = phase < 2
            task_of[busy] = [units[slot_u[k]][0].meta["task"] for k in np.nonzero(busy)[0]]
            idle = [int(k) for k in np.nonzero((phase == 1) & (runner.env_group < 0))[0]]
            if idle:
                items = []
                by_task: dict[str, list[int]] = defaultdict(list)
                for k in idle:
                    by_task[task_of[k]].append(k)
                for task, ks in by_task.items():
                    ch = self.greedy(task).choose(select(st, ks), self.scene)
                    items += [(k,) + c for k, c in zip(ks, ch) if c is not None]
                runner.assign_many(items)
            was = phase.copy()
            done, timeout, new = runner.step(st)
            st = new
            gstep += 1
            tl = gstep - start  # per-slot local time
            end = (was == 0) & (done | timeout)
            in_chunk = was == 0
            if in_chunk.any():
                hold_seen[in_chunk] |= safe_check("holding(any)", new, self.scene)[in_chunk]
            chk = (was < 2) & ((tl % ARBITER_EVERY == 0) | end)
            tasks_now = {task_of[k] for k in np.nonzero(was < 2)[0]}
            if chk.any():
                for task in tasks_now:  # progress is a task-level function: one call per task
                    ks = np.nonzero(chk & (task_of == task))[0]
                    if not len(ks):
                        continue
                    lv = self.ctx(task).progress(new, self.scene)[ks]
                    moved = np.abs(lv - level[ks]) > 1e-9
                    level[ks[moved]], t_level[ks[moved]] = lv[moved], tl[ks[moved]]
            for k in np.nonzero(end)[0]:
                j = units[slot_u[k]][0]
                chunk_steps[k], success[k] = tl[k], done[k]
                chunk_info[int(k)] = self._chunk_end(j, int(k), new, st0, up0, hold_seen[k], pre[k], names, movable,
                                                     level[k])
                runner.release([int(k)])
                if bc.follow_up_horizon > 0:
                    phase[k] = 1
                else:
                    finish(int(k), new)
            fol = (was == 1) & (phase == 1)
            follow_left[fol] -= 1
            if fol.any():
                for task in tasks_now:
                    ks = np.nonzero(fol & (task_of == task))[0]
                    if len(ks):
                        okk = self.ctx(task).success(new, self.scene)[ks]
                        for k in ks[okk | (follow_left[ks] <= 0)]:
                            finish(int(k), new)
            for k in np.nonzero((phase < 2) & (tl >= cap))[0]:  # per-rollout hard cap
                finish(int(k), new)
            free = np.nonzero(phase == 2)[0]
            if queue and (len(free) >= min(refill_min, len(queue)) or not (phase < 2).any()):
                stn = fill(free)
                if stn is not None:
                    st = stn
            elif not queue and not (phase < 2).any():
                break
            if progress is not None and time.perf_counter() - last_log > 60:
                progress(n_done, runner.env_steps)
                last_log = time.perf_counter()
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
    if env_ids is None:  # Isaac env 0 is excluded (see Brancher._run_units: slot-0 restore bug)
        env_ids = list(range(1, sim.num_envs)) if (sim.name == "isaac" and sim.num_envs > 1) else range(sim.num_envs)
    ids = [int(e) for e in env_ids]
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
        items = [x for x in iter_states(args.root, args.split or ("train", "val", "test"))
                 if keep_state(x[0], cfg.branch)][:args.max_states]
        out = Brancher(sim, lib, cfg, args.root).branch(items)
    print(json.dumps(to_jsonable(out)))
    return out


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
