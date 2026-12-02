"""State collection: roll behaviour-policy episodes and store decision STATES (never labels).

Behaviour policy (privileged; collection only): at each chunk boundary, with prob
1-epsilon follow the task's scripted plan greedily (``tasks.GreedyPlan``), else pick
a random option from the current MockPlanner option set; random interruptions
(``interrupt_prob`` per Arbiter tick) and one injected ``Disturbance`` per episode
with prob ``disturb_prob``. The MockPlanner refreshes the option set / subgoal every
``planner_period_ticks`` (stale subgoals are realistic and give goal_reached positives).

At Arbiter ticks (every ``ARBITER_EVERY`` steps; every ``record_every_ticks``-th one)
a ``StateRecord`` is written: snapshot npz (+ perception state), last-N stereo frames
(rendered at the Arbiter rate), goal/subgoal, running skill/params, source tag.

Splits are per EPISODE: each split draws seeds from a disjoint range (``seed_base``),
plus an extra held-out-layout test set from ``heldout_seed_base``. Resumable: finished
episodes are listed in ``episodes/<split>.jsonl`` and skipped on re-run.

CLI: ``python -m cove.data.collect --root DATA [--backend mock|isaac] [--smoke]``.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from cove.core.design import episode_cell
from cove.core.io import save_snapshot, to_jsonable
from cove.core.predicates import check_batch
from cove.core.types import ARBITER_EVERY, ESCALATE_SKILL, Disturbance, Frames, OptionSet, SimBackend, StateRecord
from cove.data.backends import descriptions, make_perception
from cove.data.config import DataConfig
from cove.data.rollout import OptionRunner, select
from cove.data.storage import SPLITS, Layout, append_jsonl, done_episodes, save_arrays, save_state_frames, state_line, write_json
from cove.data.tasks import GreedyPlan, TaskContext, make_planner, task_context
from cove.data.throughput import Throughput
from cove.planner import PlanRequest, vocab_from_scene
from cove.skills.library import SkillLibrary


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: str
    seed: int
    split: str
    task: str
    eval_set: str
    index: int  # within its split (for sharding)
    kind: str | None = None  # crossed design: this episode's disturbance kind ("none" = undisturbed)


def episode_specs(cfg: DataConfig) -> list[EpisodeSpec]:
    c = cfg.collect
    tasks = [t for t in c.tasks if t in cfg.plans] or list(c.tasks)
    if c.design not in ("random", "crossed"):
        raise ValueError(f"collect.design must be random | crossed, got {c.design!r}")
    kinds = (["none"] if c.crossed_none else []) + list(c.disturb_kinds)

    def pick(seed: int, i: int) -> tuple[str, str | None]:
        if c.design == "crossed":
            ti, ki = episode_cell(i, len(tasks), len(kinds))
            return tasks[ti], kinds[ki]
        return tasks[seed % len(tasks)], None

    out: list[EpisodeSpec] = []
    for split in SPLITS:
        for i in range(int(c.episodes.get(split, 0))):
            seed = int(c.seed_base[split]) + i
            t, k = pick(seed, i)
            out.append(EpisodeSpec(f"{split}-{seed:08d}", seed, split, t, split, i, k))
    n_test = int(c.episodes.get("test", 0))
    for i in range(c.heldout_layout_episodes):
        seed = c.heldout_seed_base + i
        t, k = pick(seed, i)
        out.append(EpisodeSpec(f"testho-{seed:08d}", seed, "test", t, "test_heldout_layout", n_test + i, k))
    seeds = [s.seed for s in out]
    assert len(seeds) == len(set(seeds)), "episode seeds overlap across splits"
    return out


@dataclass
class _Ep:
    spec: EpisodeSpec
    ctx: TaskContext
    goal: str
    subgoals: list[str]
    planner: Any
    holder: list[int]
    rng: np.random.Generator
    frames: deque
    optset: OptionSet | None = None
    disturb_tick: int | None = None
    disturb_kind: str | None = None
    disturbed_until: int = -1
    disturbance: str | None = None
    behaviour: str | None = None
    success_tick: int | None = None
    ended: bool = False
    records: list[str] = field(default_factory=list)
    trace: dict[str, list] = field(default_factory=lambda: {"actions": [], "ee_pos": [], "obj_pos": [], "grip": []})
    events: list[tuple[int, dict]] = field(default_factory=list)
    n_random: int = 0
    n_interrupts: int = 0


class Collector:
    def __init__(self, sim: SimBackend, library: SkillLibrary, cfg: DataConfig, root: str,
                 log: Callable[[str], None] = print):
        self.sim, self.lib, self.cfg = sim, library, cfg
        self.lay = Layout(root)
        self.scene = sim.scene_info()
        self.vocab = vocab_from_scene(self.scene)
        self.log = log
        self.tp = Throughput(self.lay.p("logs/throughput.jsonl"), "collect")
        self.perc = make_perception(sim) if cfg.collect.perception else None

    def write_manifest(self) -> None:
        path = self.lay.p("manifest.json")
        if not path.exists():
            write_json(path, {"backend": self.sim.name, "scene": self.scene.scene, "config": self.cfg.to_dict(),
                              "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                              "library_version_at_collect": self.lib.version,
                              "provenance": __import__("cove.eval.provenance", fromlist=["provenance"]).provenance()})

    def run(self, specs: Sequence[EpisodeSpec] | None = None, max_episodes: int | None = None) -> dict[str, Any]:
        self.write_manifest()
        specs = list(episode_specs(self.cfg) if specs is None else specs)
        done = done_episodes(self.lay.root)
        todo = [s for s in specs if s.episode_id not in done]
        if max_episodes is not None:
            todo = todo[:max_episodes]
        self.log(f"[collect] {len(specs)} episodes, {len(specs) - len(todo)} already done, {len(todo)} to run")
        B = self.sim.num_envs
        n_states = 0
        for i in range(0, len(todo), B):
            n_states += self._run_batch(todo[i:i + B])
            self.log(self.tp.line())
        self.tp.flush()
        return {"episodes": len(todo), "states": n_states, **self.tp.summary()}

    # ------------------------------------------------------------ episode batch
    def _run_batch(self, specs: Sequence[EpisodeSpec]) -> int:
        c, sim, B = self.cfg.collect, self.sim, self.sim.num_envs
        n = len(specs)
        seeds = [s.seed for s in specs] + [10**9 + k for k in range(B - n)]
        sim.reset(seeds)
        if self.perc is not None:
            self.perc.reset(seeds)
        runner = OptionRunner(sim, self.lib, self.perc, min_steps=self.cfg.branch.min_chunk_steps)
        eps: list[_Ep] = []
        for e, s in enumerate(specs):
            ctx = task_context(self.cfg, s.task, self.scene.scene)
            ft = ctx.task.format(descriptions(sim, e))
            subgoals = [sg.text for sg in ft.subgoals]
            planner, holder = make_planner(self.lib, ctx, ft.goal, subgoals, self.vocab, s.seed, c.target_options)
            rng = np.random.default_rng([s.seed, 11])
            ep = _Ep(s, ctx, ft.goal, subgoals, planner, holder, rng, deque(maxlen=c.n_frames))
            if s.kind is not None:  # crossed design: the kind is fixed by the episode's cell
                if s.kind != "none":
                    ep.disturb_tick = int(rng.integers(c.disturb_tick_range[0], c.disturb_tick_range[1] + 1))
                    ep.disturb_kind = s.kind
            elif rng.random() < c.disturb_prob and c.disturb_kinds:
                ep.disturb_tick = int(rng.integers(c.disturb_tick_range[0], c.disturb_tick_range[1] + 1))
                ep.disturb_kind = str(c.disturb_kinds[int(rng.integers(len(c.disturb_kinds)))])
            eps.append(ep)
        greedy = {s.task: GreedyPlan(eps[e].ctx.plan, self.lib) for e, s in enumerate(specs)}
        n_rec = 0
        t0 = time.perf_counter()
        new = sim.state()
        for t in range(c.max_episode_steps + 1):
            active = [e for e in range(n) if not eps[e].ended]
            if not active:
                break
            st = new  # state after the previous step (one state() per control step)
            if t % ARBITER_EVERY == 0:
                tick = t // ARBITER_EVERY
                if self._disturb(eps, active, tick, t, st):
                    st = sim.state()
                fr = sim.render(active)
                for k, e in enumerate(active):
                    eps[e].frames.append(Frames(fr.head_left[k:k + 1], fr.head_right[k:k + 1],
                                                None if fr.wrist is None else fr.wrist[k:k + 1],
                                                np.array([t])))
                for e in active:
                    ep = eps[e]
                    sub = select(st, [e])
                    if ep.success_tick is None and ep.ctx.success(sub, self.scene)[0]:
                        ep.success_tick = tick
                    if tick % c.planner_period_ticks == 0 or ep.optset is None:
                        ep.holder[0] = int(ep.ctx.stage(sub, self.scene)[0])
                        ep.optset = ep.planner.plan(PlanRequest(None, t, ep.optset, "periodic", env_index=e))
                    in_win = ep.disturbance is not None and tick <= ep.disturbed_until
                    every = c.record_every_ticks_disturbed if (in_win and c.record_every_ticks_disturbed > 0) \
                        else c.record_every_ticks
                    if tick % every == 0 and ep.rng.random() < c.record_prob:
                        self._record(ep, e, t, tick, runner)
                        n_rec += 1
                    if runner.current(e) is not None and ep.rng.random() < c.interrupt_prob:
                        runner.release([e])
                        ep.n_interrupts += 1
                    if (ep.success_tick is not None and tick - ep.success_tick >= c.post_success_ticks) \
                            or t >= c.max_episode_steps:
                        ep.ended = True
                        runner.release([e])
                active = [e for e in range(n) if not eps[e].ended]
                if not active:
                    break
            self._choose(eps, active, runner, st, greedy)
            _, _, new = runner.step(st)
            if c.store_trace:
                for e in range(n):
                    tr = eps[e].trace
                    tr["actions"].append(runner.last_actions[e].copy())
                    tr["ee_pos"].append(new.ee_pos[e].copy())
                    tr["obj_pos"].append(new.obj_pos[e].copy())
                    tr["grip"].append(float(new.gripper_width[e]))
        dt = time.perf_counter() - t0
        for ep in eps:
            self._finish(ep)
        self.tp.add(states=n_rec, env_steps=runner.env_steps, episodes=n, seconds=dt)
        return n_rec

    def _choose(self, eps: list[_Ep], active: list[int], runner: OptionRunner, st, greedy) -> None:
        idle = [e for e in active if runner.env_group[e] < 0 and eps[e].success_tick is None]
        if not idle:
            return
        choices: dict[str, list] = {}
        items = []
        for e in idle:
            ep = eps[e]
            pick = None
            if ep.rng.random() >= self.cfg.collect.epsilon:
                task = ep.spec.task
                if task not in choices:
                    choices[task] = greedy[task].choose(st, self.scene)
                pick = choices[task][e]
                ep.behaviour = "greedy"
            if pick is None and ep.optset is not None:
                opts = [o for o in ep.optset.options if o.skill != ESCALATE_SKILL and o.skill in self.lib]
                if opts:
                    o = opts[int(ep.rng.integers(len(opts)))]
                    pick = (o.skill, dict(o.params))
                    ep.behaviour = "random"
                    ep.n_random += 1
            if pick is not None:
                items.append((e, pick[0], pick[1]))
        runner.assign_many(items)

    def _disturb(self, eps: list[_Ep], active: list[int], tick: int, t: int, st) -> bool:
        c, any_ = self.cfg.collect, False
        for e in active:
            ep = eps[e]
            if ep.disturb_tick is None or tick < ep.disturb_tick or ep.disturbance is not None:
                continue
            sub = select(st, [e])
            holding = bool(check_batch("holding(any)", sub, self.scene)[0])
            kind = ep.disturb_kind
            if kind == "slip" and not holding:
                if tick - ep.disturb_tick < 60:
                    continue  # wait until something is held
                kind = "push"
            if kind == "push_after_hover":  # env-3 Arbiter stage: push the task object once the open hand hovers over it
                tobj = next((p.get("obj") for _, p in ep.ctx.plan if p.get("obj")), None)
                over = tobj is not None and bool(check_batch(f"above(ee,{tobj},0.02)", sub, self.scene)[0])
                if (not over or holding) and tick - ep.disturb_tick < 60:
                    continue
                d = Disturbance("push", tobj, float(ep.rng.uniform(0.5, 1.5)))
                self.sim.disturb(d, [e])
                ep.events.append((t, to_jsonable(d)))
                ep.disturbance = kind
                ep.disturbed_until = tick + c.disturbed_window_ticks
                any_ = True
                continue
            d = self._sample_disturbance(ep, kind, sub)
            self.sim.disturb(d, [e])
            ep.events.append((t, to_jsonable(d)))
            ep.disturbance = kind
            ep.disturbed_until = tick + c.disturbed_window_ticks
            any_ = True
        return any_

    def _sample_disturbance(self, ep: _Ep, kind: str, sub) -> Disturbance:
        rng, info = ep.rng, self.scene
        objs = ep.ctx.objects()
        present = [o.name for o in info.objects if check_batch(f"present({o.name})", sub, info)[0]]
        movable = [o.name for o in info.objects if o.graspable and not o.static and o.name in present]
        containers = [o.name for o in info.objects if o.static and o.container and o.name in present]
        mag = float(rng.uniform(0.5, 1.5))

        def pick(pool: list[str]) -> str | None:
            pref = [p for p in pool if p in objs]
            pool = pref if (pref and rng.random() < 0.7) else pool
            return pool[int(rng.integers(len(pool)))] if pool else None

        if kind in ("push", "tip"):
            return Disturbance(kind, pick(movable), mag)
        if kind == "move_target":
            return Disturbance(kind, pick(containers), mag)
        return Disturbance(kind, None, mag)  # slip / ee_bump

    def _record(self, ep: _Ep, e: int, t: int, tick: int, runner: OptionRunner) -> None:
        s = ep.spec
        g = runner.current(e)
        disturbed = tick <= ep.disturbed_until
        rec, meta = write_state(
            self.lay.root, self.sim, e, s.episode_id, t, ep.goal, ep.optset.subgoal if ep.optset else "",
            list(ep.frames), self.cfg.collect.n_frames, s.task,
            (ep.optset.checkpoints or [""])[0] if ep.optset else "",
            current=(g.skill, g.params) if g else None, source="disturbed" if disturbed else "scripted",
            disturbance=ep.disturbance if disturbed else None, split=s.split, perception=self.perc,
            extra={"seed": s.seed, "eval_set": s.eval_set, "tick": tick, "stage": ep.holder[0],
                   "behaviour": ep.behaviour if g else None, "chunk_elapsed": int(runner.elapsed[e]) if g else 0,
                   "success_seen": ep.success_tick is not None})
        ep.records.append(state_line(rec, meta))

    def _finish(self, ep: _Ep) -> None:
        s = ep.spec
        if self.cfg.collect.store_trace:
            tr = ep.trace
            save_arrays(self.lay.trace_path(s.episode_id), {
                "actions": np.asarray(tr["actions"]), "ee_pos": np.asarray(tr["ee_pos"]),
                "obj_pos": np.asarray(tr["obj_pos"]), "grip": np.asarray(tr["grip"]),
                "event_steps": np.array([ev[0] for ev in ep.events], dtype=np.int64),
                "event_json": np.array([json.dumps(ev[1]) for ev in ep.events], dtype=str)})
        shard = s.index // self.cfg.collect.episodes_per_shard
        append_jsonl(self.lay.states_shard(s.split, shard), ep.records)
        append_jsonl(self.lay.episodes_file(s.split), [json.dumps({
            "episode_id": s.episode_id, "seed": s.seed, "split": s.split, "task": s.task, "eval_set": s.eval_set,
            "n_states": len(ep.records), "success": ep.success_tick is not None, "disturbance": ep.disturbance,
            "n_random": ep.n_random, "n_interrupts": ep.n_interrupts})])


def write_state(root: str, sim: SimBackend, env_id: int, episode_id: str, step: int, goal: str, subgoal: str,
                frames: Sequence[Frames], n_frames: int, task: str, subgoal_checkpoint: str,
                current: tuple[str, dict[str, Any]] | None = None, source: str = "scripted",
                disturbance: str | None = None, split: str = "train", perception: Any = None,
                extra: dict[str, Any] | None = None, state_id: str | None = None) -> tuple[StateRecord, dict[str, Any]]:
    """Write one decision state's files (snapshot, perception state, last-N frames) and return
    (StateRecord, meta). The caller appends ``state_line(rec, meta)`` to a shard."""
    lay = Layout(root)
    sid = state_id or f"{episode_id}_t{step:05d}"
    snap_p = lay.p(Layout.snapshot_rel(episode_id, sid))
    snap_p.parent.mkdir(parents=True, exist_ok=True)
    save_snapshot(snap_p, sim.snapshot(env_id))
    if perception is not None:
        save_arrays(lay.p(Layout.perception_rel(episode_id, sid)), perception.get_state(env_id))
    fr = list(frames)
    fr = [fr[0]] * (n_frames - len(fr)) + fr  # pad at episode start
    save_state_frames(lay.p(Layout.frames_rel(episode_id, sid)), fr[-n_frames:])
    rec = StateRecord(
        state_id=sid, episode_id=episode_id, step=int(step), scene=sim.scene_info().scene, goal=goal,
        subgoal=subgoal, snapshot_path=Layout.snapshot_rel(episode_id, sid),
        frames_path=Layout.frames_rel(episode_id, sid), current_skill=current[0] if current else None,
        current_params=dict(current[1]) if current else None, source=source,  # type: ignore[arg-type]
        disturbance=disturbance, split=split)  # type: ignore[arg-type]
    meta = {"task": task, "subgoal_checkpoint": subgoal_checkpoint,
            "perception_path": Layout.perception_rel(episode_id, sid) if perception is not None else None,
            "backend": sim.name, **(extra or {})}
    return rec, meta


# ---------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    from cove.data.cli import base_parser, setup

    ap = base_parser("Collect decision states (stores states, not labels).")
    ap.add_argument("--max-episodes", type=int, default=None)
    args = ap.parse_args(argv)
    cfg, sim, lib = setup(args)
    out = Collector(sim, lib, cfg, args.root).run(max_episodes=args.max_episodes)
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
