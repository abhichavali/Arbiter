"""The closed three-layer loop for one batch of envs (backend-agnostic, ``SimBackend``).

Per control step (50 Hz): pending switches are applied, scheduled disturbances fire, the
running skills act (``cove.data.rollout.OptionRunner``: variable-length chunks ending at their
grounded ``done_when`` / ``max_steps`` / the skill giving up), the sim steps.

- Frames: rendered every ``frame_every`` steps (8 Hz) into a rolling buffer of the last
  ``n_frames`` instants per env, optionally corrupted (``cove.envs.corruptions``).
- Layer 1 planner: ``planner_mode="sim_time"`` (default, reproducible): a request issued at step t
  (periodic every ``planner_period_steps``, or early on no_option / subgoal_reached) is computed
  synchronously but its OptionSet only becomes visible at ``t + planner_latency_steps`` (fixed),
  or ``t + ceil(measured latency / dt)`` with ``planner_latency_mode="measured"``.
  ``planner_mode="async"`` uses the real ``AsyncPlannerLoop`` (wall clock; for latency studies).
- Layer 2 tick every ``arbiter_every`` steps (6 = 8.3 Hz; 12 = 4 Hz; 25 = 2 Hz): ArbiterInput
  (goal, subgoal, last-N Frames, options, current option) -> Arbiter -> Switcher -> Decision.
  ``switching="direct"`` (greedy foresight, VLM-only) skips hysteresis: start the argmax when the
  controller marks its output ``params["fresh"]``. Compute latency is an ACTION DELAY: a switch
  decided at step t takes effect at ``t + arbiter_delay_steps`` (fixed) or
  ``t + ceil(latency_ms / 20 ms)`` (``arbiter_delay_mode="measured"``); the old chunk keeps running.
- escalate / no_option -> ``retreat_and_hold`` + early planner refresh; ``done`` -> refresh
  ("subgoal_reached"; MockPlanner advances its stage on it).
- INVARIANT: for non-privileged methods every PlanRequest and ArbiterInput passes
  ``guard.assert_non_privileged`` (frames + text only). Privileged controllers get the live
  sim through ``bind(PrivilegedContext)`` and are labeled privileged in outputs.
- Scoring only (never an input): task success = final checkpoint predicate on SimState; time to
  completion; per disturbance: progress level before/after, recovered (progress later exceeds
  the pre-disturbance level, or task success) and time-to-recover.
"""
from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Sequence

import numpy as np

from cove.arbiter.switching import SwitchConfig, Switcher
from cove.core.io import to_jsonable
from cove.core.types import (ARBITER_EVERY, CONTROL_DT, ESCALATE_SKILL, SAFE_SKILL, ArbiterInput, ArbiterOutput,
                             Decision, Disturbance, Frames, Option, OptionSet, SimBackend)
from cove.data.backends import descriptions, make_perception
from cove.data.config import DataConfig
from cove.data.rollout import OptionRunner, select
from cove.data.tasks import TaskContext, safe_check, task_context
from cove.envs.corruptions import corrupt
from cove.planner import AsyncPlannerLoop, MockPlanner, PlanRequest, ScriptStage, safe_option_set, vocab_from_scene
from cove.skills.library import SkillLibrary

from .baselines import PrivilegedContext
from .guard import assert_non_privileged


# --------------------------------------------------------------------------
# Specs
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DisturbanceEvent:
    """Fires at ``at_step``, or ``after`` steps once predicate ``when`` first holds (checked at
    Arbiter ticks); a ``when`` event that never triggers fires at ``deadline`` if given."""

    disturbance: Disturbance
    at_step: int | None = None
    when: str | None = None
    after: int = 0
    deadline: int | None = None


@dataclass(frozen=True)
class EvalEpisode:
    episode_id: str
    seed: int
    task: str
    eval_set: str = "test"
    disturbances: tuple[DisturbanceEvent, ...] = ()


@dataclass
class LoopConfig:
    arbiter_every: int = ARBITER_EVERY
    frame_every: int = ARBITER_EVERY
    n_frames: int = 2
    max_steps: int = 700
    post_success_steps: int = 12
    planner_mode: str = "sim_time"  # sim_time | async
    planner_period_steps: int = 75  # 1.5 s
    planner_latency_steps: int = 0
    planner_latency_mode: str = "fixed"  # fixed | measured
    arbiter_delay_steps: int = 3  # ~60 ms of compute
    arbiter_delay_mode: str = "fixed"  # fixed | measured
    corruption: tuple[str, int] | None = None  # (kind, severity)
    perception: bool = True
    target_options: int = 30
    contingency_mode: str = "free"
    switch: SwitchConfig = field(default_factory=SwitchConfig)
    record_q: bool = True
    guard: bool = True
    decompose: bool = False  # oracle Q-hat at every option start (needs a Foresight)
    decompose_max: int = 12  # per episode
    good_thresh: float = 0.5
    # DIAGNOSTIC (never for reported method results): where goal_reached comes from. "method" (default),
    # "privileged" (true subgoal checkpoint), or "remote:host:port" (a served Arbiter's goal_reached head).
    goal_source: str = "method"
    # MockPlanner subgoal stage: "arbiter" (advances only on the controller's goal_reached -> "done" refresh) or
    # "tracked" (= data collection: at each planner refresh the stage is the task's current checkpoint level; a
    # stand-in for the VLM planner judging subgoal completion from frames at ~1 Hz, same for every method).
    planner_stage: str = "arbiter"
    # DAgger: write the visited states (snapshot + perception + last-N frames) into a cove/data root (train split)
    record_root: str | None = None
    record_every_ticks: int = 3
    record_every_ticks_disturbed: int = 1
    record_disturbed_window_ticks: int = 10
    # Lack-of-progress trigger (round 2, VALIDATION variant, default OFF = lop_k 0). Non-privileged inputs only: the
    # Switcher's own start history and the planner's observed (judged) stage. If the same skill was started lop_k times
    # in a row with no advance in the observed stage since the first of those starts, that skill is masked from the
    # option set for lop_m Arbiter ticks (the Arbiter picks its next best); if it triggers again for the same skill
    # after the mask expired, the decision becomes an escalation (planner refresh). Every firing is in the trace.
    lop_k: int = 0
    lop_m: int = 10


@dataclass
class MethodRuntime:
    """Everything the loop needs to run one method."""

    name: str
    make_arbiter: Callable[[int, EvalEpisode], Any]  # (env index, episode) -> Arbiter
    privileged: bool = False
    switching: str = "switcher"  # switcher | direct
    planner_factory: Callable[..., Any] | None = None  # (lib, ctx, goal, subgoals, vocab, seed, mode, n) -> Planner
    contingency_mode: str | None = None  # overrides LoopConfig.contingency_mode
    labels: dict[str, Any] = field(default_factory=dict)  # extra privileged flags / notes for outputs
    stats_fn: Callable[[list[Any]], dict[str, Any]] | None = None


def mock_planner_factory(lib: SkillLibrary, ctx: TaskContext, goal: str, subgoals: Sequence[str], vocab,
                         seed: int, mode: str = "free", target_options: int = 30) -> MockPlanner:
    """MockPlanner scripted from the task plan; stage advances only on ``subgoal_reached``
    refreshes (driven by the Arbiter's goal_reached) -> no privileged stage selection."""
    names = {c.name for c in lib.cards()}
    allow = getattr(ctx, "allows", None)
    prog = [s for s in ctx.plan if s[0] in names and (allow is None or allow(*s))]
    rec = [s for s in ctx.recovery if s[0] in names and (allow is None or allow(*s))]
    script = [ScriptStage(sg, progress=list(prog), recovery=list(rec), checkpoints=[cp])
              for sg, cp in zip(subgoals, ctx.checkpoints)]
    _mixed_order(lib, ctx, script)
    p = MockPlanner(lib.cards(), script, mode=mode, target_options=target_options, seed=seed, allow=allow)
    p.reset(goal, vocab)
    return p


# --------------------------------------------------------------------------
# Planner handle (sim-time or async)
# --------------------------------------------------------------------------
class PlannerHandle:
    def __init__(self, planner: Any, cfg: LoopConfig, goal: str, cards, guard: bool):
        self.p, self.cfg, self.guard = planner, cfg, guard
        self.current: OptionSet = safe_option_set(goal, cards, 0, "no plan yet")
        self.version = 0
        self.pending: tuple[int, OptionSet] | None = None
        self.last_issue = -10**9
        self.reason: str | None = "start"
        self.latencies_s: list[float] = []
        self.usd = 0.0
        self.tokens = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                       "cache_creation_input_tokens": 0}
        self.calls = 0
        self.reasons: dict[str, int] = {}
        self.loop: AsyncPlannerLoop | None = None
        self._seen_async = 0
        if cfg.planner_mode == "async":
            self.loop = AsyncPlannerLoop(planner, period_s=cfg.planner_period_steps * CONTROL_DT,
                                         initial=self.current).start()

    def request(self, reason: str) -> None:
        if self.loop is not None:
            self.loop.request_refresh(reason)
        elif self.reason is None or self.reason == "periodic":
            self.reason = reason

    def update(self, t: int, frames: Frames | None) -> bool:
        """Advance planner time; returns True if a new OptionSet became visible."""
        if self.loop is not None:
            if frames is not None:
                self.loop.submit(frames, t)
            if self.loop.version != self._seen_async and self.loop.current() is not None:
                self._seen_async = self.loop.version
                os_ = self.loop.current()
                if os_ is not self.current:
                    self.current, self.version = os_, self.version + 1
                    return True
            return False
        changed = False
        if self.pending is not None and t >= self.pending[0]:
            self.current, self.pending = self.pending[1], None
            self.version += 1
            changed = True
        if self.pending is None and frames is not None:
            if self.reason is None and t - self.last_issue >= self.cfg.planner_period_steps:
                self.reason = "periodic"
            if self.reason is not None:
                req = PlanRequest(frames=frames, step=t, previous=self.current, reason=self.reason)
                if self.guard:
                    assert_non_privileged(req, "PlanRequest")
                self.reasons[self.reason] = self.reasons.get(self.reason, 0) + 1
                self.reason = None
                self.last_issue = t
                t0 = time.perf_counter()
                os_ = self.p.plan(req)
                wall = time.perf_counter() - t0
                lat = float(os_.planner_meta.get("latency_s", 0.0) or wall)
                self.latencies_s.append(lat)
                self.usd += float(os_.planner_meta.get("usd", 0.0) or 0.0)
                for k in self.tokens:
                    self.tokens[k] += int(os_.planner_meta.get(k, 0) or 0)
                self.calls += 1
                d = (self.cfg.planner_latency_steps if self.cfg.planner_latency_mode == "fixed"
                     else int(math.ceil(lat / CONTROL_DT)))
                if os_.planner_meta.get("valid", True) is False:
                    os_ = self.current  # malformed output keeps the previous set
                if d <= 0:
                    if os_ is not self.current:
                        self.current, self.version = os_, self.version + 1
                        changed = True
                else:
                    self.pending = (t + d, os_)
        return changed

    def close(self) -> None:
        if self.loop is not None:
            self.loop.stop()


# --------------------------------------------------------------------------
# Per-env state
# --------------------------------------------------------------------------
def _okey(o: Option) -> tuple[str, str]:
    return (o.skill, json.dumps(o.params, sort_keys=True, default=str))


@dataclass
class _Env:
    spec: EvalEpisode
    ctx: TaskContext
    goal: str
    subgoals: list[str]
    planner: PlannerHandle
    arbiter: Any
    switcher: Switcher
    frames: deque
    events: list[DisturbanceEvent]
    trigger_at: dict[int, int] = field(default_factory=dict)  # event index -> fire step
    running: Option | None = None
    pending: tuple[int, Option] | None = None
    success_step: int | None = None
    ended: bool = False
    end_step: int = 0
    ticks: list[dict[str, Any]] = field(default_factory=list)
    option_sets: list[dict[str, Any]] = field(default_factory=list)
    disturb: list[dict[str, Any]] = field(default_factory=list)
    n_switch: int = 0
    n_escalate: int = 0
    n_done: int = 0
    n_no_option: int = 0
    n_chunks_done: int = 0
    arb_ms: list[float] = field(default_factory=list)
    n_decomp: int = 0
    level: float = 0.0
    lop_starts: list = field(default_factory=list)  # (skill, observed stage) per start, lack-of-progress trigger
    lop_mask: dict = field(default_factory=dict)  # skill -> tick index until which it is masked
    lop_fired: dict = field(default_factory=dict)  # skill -> number of mask firings
    levels: dict = field(default_factory=dict)  # abstraction experiment: skill -> level of a mixed library
    tipped: dict = field(default_factory=dict)  # PRIVILEGED, trace-only (round 2): tipped(obj) of the task's orientable objects
    chunk_start: int | None = None
    chunk_steps: list[int] = field(default_factory=list)  # durations of finished / interrupted chunks
    starts: list[tuple[int, tuple]] = field(default_factory=list)  # (step, option key) per start
    n_options: list[int] = field(default_factory=list)
    proprio_hist: deque = field(default_factory=lambda: deque(maxlen=16))  # (t, ee_pos, gripper_width) per frame


PROPRIO_LAGS = (36, 18, 0)  # control steps before now (6 and 3 Arbiter ticks earlier, and now) -- v4b


def proprio_for(env: "_Env", t: int) -> str | None:
    """v4b: the robot's own readings (gripper width, TCP position) as coarse noisy text; see cove.data.proprio."""
    from cove.data.proprio import proprio_text

    h = list(env.proprio_hist)
    if not h:
        return None
    ws, ps, lags = [], [], []
    for lag in PROPRIO_LAGS:
        cand = [x for x in h if x[0] <= t - lag] or [h[0]]
        s, p, w = cand[-1]
        ws.append(w), ps.append(p), lags.append(t - s)
    rng = np.random.default_rng((int(env.spec.seed) * 1000003 + int(t)) % (2 ** 32))
    return proprio_text(ws, ps, [int(round(x / 6)) * 6 for x in lags], rng=rng)


@dataclass
class EpisodeResult:
    outcome: dict[str, Any]
    trace: dict[str, Any]


class _Timed:
    """Times ``step`` / ``render`` of a SimBackend (to split layer-3 time from sim time)."""

    def __init__(self, sim: SimBackend):
        self._sim = sim
        self.step_s: list[float] = []
        self.render_s: list[float] = []

    def __getattr__(self, k):
        return getattr(self._sim, k)

    def step(self, a):
        t0 = time.perf_counter()
        self._sim.step(a)
        self.step_s.append(time.perf_counter() - t0)

    def render(self, env_ids=None):
        t0 = time.perf_counter()
        f = self._sim.render(env_ids)
        self.render_s.append(time.perf_counter() - t0)
        return f


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------
def run_batch(sim: SimBackend, library: SkillLibrary, episodes: Sequence[EvalEpisode], method: MethodRuntime,
              cfg: LoopConfig, data_cfg: DataConfig, decomposer: Any = None,
              log: Callable[[str], None] | None = None) -> list[EpisodeResult]:
    """Run ``len(episodes) <= sim.num_envs`` episodes in parallel; returns one result per episode."""
    B = sim.num_envs
    n = len(episodes)
    if n > B:
        raise ValueError(f"{n} episodes for {B} envs")
    timed = _Timed(sim)
    scene = sim.scene_info()
    vocab = vocab_from_scene(scene)
    idle0 = n > 0 and episodes[0] is None  # Isaac slot 0 idles (env-0 fall-through bug, see run_episodes)
    if idle0:
        episodes = [replace(episodes[1], episode_id="__idle_slot0__")] + list(episodes[1:])
    seeds = [e.seed for e in episodes] + [10**9 + k for k in range(B - n)]
    sim.reset(seeds)
    perc = make_perception(sim) if cfg.perception else None
    if perc is not None:
        perc.reset(seeds)
    runner = OptionRunner(timed, library, perc, min_steps=data_cfg.branch.min_chunk_steps)
    mode = method.contingency_mode or cfg.contingency_mode
    pfac = method.planner_factory or mock_planner_factory
    guard = cfg.guard and not method.privileged
    envs: list[_Env] = []
    for e, ep in enumerate(episodes):
        ctx = task_context(data_cfg, ep.task, scene.scene)
        ft = ctx.task.format(descriptions(sim, e))
        subgoals = [s.text for s in ft.subgoals]
        planner = pfac(library, ctx, ft.goal, subgoals, vocab, ep.seed, mode, cfg.target_options)
        if hasattr(planner, "set_descriptions"):
            planner.set_descriptions(descriptions(sim, e))
        if cfg.planner_stage == "tracked" and isinstance(planner, MockPlanner):
            holder = [0]
            planner.stage_fn = lambda req, h=holder: h[0]
            planner._cove_stage_holder = holder
        ph = PlannerHandle(planner, cfg, ft.goal, library.cards(), guard)
        envs.append(_Env(ep, ctx, ft.goal, subgoals, ph, method.make_arbiter(e, ep), Switcher(cfg.switch),
                         deque(maxlen=cfg.n_frames), list(ep.disturbances)))
        envs[-1].levels = dict(getattr(library, "mixed_levels", None) or {})
    if idle0:
        envs[0].ended, envs[0].end_step = True, 0
    timing = {"arbiter_ms": [], "planner_s": [], "control_step_ms": [], "sim_step_ms": [], "render_ms": []}
    t_wall0 = time.perf_counter()
    t = 0
    new = timed.state()
    while t <= cfg.max_steps:
        active = [e for e in range(n) if not envs[e].ended]
        if not active:
            break
        st = new  # state after the previous step (one state() per control step)
        if log is not None and t % 150 == 0 and t:
            log(f"[loop] {method.name} t={t} active={len(active)}/{n} succ={sum(v.success_step is not None for v in envs)} "
                f"wall={time.perf_counter() - t_wall0:.0f}s")
        # ---- disturbances (exact steps) ----
        fired = False
        for e in active:
            fired |= _fire_disturbances(timed, envs[e], e, t, st)
        if fired:
            st = timed.state()
        # ---- frames ----
        if t % cfg.frame_every == 0:
            fr = timed.render(active)
            for k, e in enumerate(active):
                f = Frames(fr.head_left[k:k + 1], fr.head_right[k:k + 1],
                           None if fr.wrist is None else fr.wrist[k:k + 1], np.array([t]))
                if cfg.corruption is not None:
                    f = corrupt(f, cfg.corruption[0], int(cfg.corruption[1]), seed=envs[e].spec.seed * 7919 + t)
                envs[e].frames.append(f)
                envs[e].proprio_hist.append((t, np.asarray(st.ee_pos[e], float).copy(), float(st.gripper_width[e])))
        # ---- DAgger state recording (visited states of the acting policy) ----
        if cfg.record_root and t % cfg.arbiter_every == 0:
            _record_states(timed, envs, active, t, cfg, perc)
        # ---- planner ----
        for e in active:
            env = envs[e]
            if hasattr(env.planner.p, "running_skill"):  # sonnet_stage judge context (non-privileged text)
                env.planner.p.running_skill = env.running.skill if env.running is not None else None
            hold = getattr(env.planner.p, "_cove_stage_holder", None)
            if hold is not None:
                hold[0] = int(env.ctx.stage(select(st, [e]), scene)[0])
            if env.planner.update(t, env.frames[-1] if env.frames else None):
                _on_new_option_set(env, t)
        # ---- arbiter tick ----
        if t % cfg.arbiter_every == 0:
            tick = t // cfg.arbiter_every
            _tick(timed, envs, active, t, tick, st, method, cfg, runner, perc, scene, guard, decomposer, timing)
        # ---- apply pending switches ----
        for e in active:
            env = envs[e]
            if env.pending is not None and t >= env.pending[0]:
                _start(runner, env, e, env.pending[1], t)
                env.pending = None
        t0 = time.perf_counter()
        ns = len(timed.step_s)
        _, _, new = runner.step(st)
        timing["control_step_ms"].append((time.perf_counter() - t0) * 1e3)
        timing["sim_step_ms"].append(sum(timed.step_s[ns:]) * 1e3)
        for e in active:
            env = envs[e]
            if env.running is not None and runner.current(e) is None:
                env.n_chunks_done += 1
                if env.chunk_start is not None:
                    env.chunk_steps.append(t + 1 - env.chunk_start)
                    env.chunk_start = None
                env.running = None
                env.switcher.notify_chunk_finished()
        t += 1
    for env in envs:
        env.planner.close()
        if not env.ended:
            env.end_step = min(t, cfg.max_steps)
        for p in env.planner.latencies_s:
            timing["planner_s"].append(p)
    timing["render_ms"] = [x * 1e3 for x in timed.render_s]
    wall = time.perf_counter() - t_wall0
    if cfg.record_root:
        import json as _json

        from cove.data.storage import Layout, append_jsonl
        lay = Layout(cfg.record_root)
        for k, env in enumerate(envs):
            if idle0 and k == 0:
                continue
            lines = env.__dict__.get("_rec_lines", [])
            epi = f"dagger-{env.spec.episode_id}"
            append_jsonl(lay.states_shard("train", 900 + sum(map(ord, method.name)) % 50), lines)
            append_jsonl(lay.episodes_file("train"), [_json.dumps({
                "episode_id": epi, "seed": env.spec.seed, "split": "train", "task": env.spec.task,
                "eval_set": "dagger", "n_states": len(lines), "success": env.success_step is not None,
                "disturbance": env.disturb[0]["kind"] if env.disturb else None, "method": method.name})])
    out = []
    for k, env in enumerate(envs):
        if idle0 and k == 0:
            continue
        r = _result(env, method, cfg, timing, wall, n)
        r.outcome["env_slot"] = k
        out.append(r)
    return out


def _mixed_order(lib: SkillLibrary, ctx: TaskContext, script: list) -> None:
    """Abstraction experiment: a mixed-level library gets the per-stage interleaved order
    (cove.skills.abstraction_library.mixed_stage_order); other libraries are untouched."""
    if getattr(lib, "mixed_levels", None) is None:
        return
    from cove.skills.abstraction_library import mixed_stage_order

    names = {c.name for c in lib.cards()}
    for s, st in enumerate(script):
        st.ordered = [(sk, p, k) for sk, p, k, _ in mixed_stage_order(ctx.task.name, s, len(script), ctx.allows)
                      if sk in names]


def _observed_stage(env: "_Env"):
    """The planner's observed stage (Sonnet stage judge / MockPlanner own-head stage): non-privileged."""
    try:
        return env.planner.current.planner_meta.get("stage")
    except AttributeError:
        return None


def _lack_of_progress(env: "_Env", d: Decision, x: ArbiterInput, t: int, cfg: LoopConfig) -> dict | None:
    """Lack-of-progress trigger (LoopConfig.lop_k > 0): see LoopConfig. Returns the firing record, or None."""
    if d.action != "interrupt" or d.option_id is None:
        return None
    skill = next((o.skill for o in x.options if o.id == d.option_id), None)
    if skill is None:
        return None
    stage = _observed_stage(env)
    env.lop_starts.append((skill, stage))
    last = env.lop_starts[-cfg.lop_k:]
    if len(last) < cfg.lop_k or any(s != skill for s, _ in last) or any(g != last[0][1] for _, g in last):
        return None
    env.lop_starts = []
    tick = t // cfg.arbiter_every
    n = env.lop_fired.get(skill, 0)
    if n >= 1 and tick >= env.lop_mask.get(skill, -1):
        env.lop_fired[skill] = n + 1
        return {"action": "escalate", "skill": skill, "stage": stage,
                "why": f"lack of progress: {skill} started {cfg.lop_k}x at observed stage {stage} again after its mask"}
    env.lop_fired[skill] = n + 1
    env.lop_mask[skill] = tick + cfg.lop_m
    return {"action": "mask", "skill": skill, "stage": stage, "until_tick": tick + cfg.lop_m}


def _orientable_task_objects(ctx: TaskContext) -> list[str]:
    """Orientable objects (mugs) the task's checkpoints mention; empty for older TaskContexts."""
    from cove.core.predicates import object_names

    orient = getattr(ctx, "orientable_objects", frozenset()) or frozenset()
    names = set().union(*(object_names(c) for c in ctx.checkpoints)) if ctx.checkpoints else set()
    return sorted(orient & names)


def _fire_disturbances(sim, env: _Env, e: int, t: int, st) -> bool:
    fired = False
    for i, ev in enumerate(env.events):
        if i in env.trigger_at and env.trigger_at[i] < 0:
            continue
        due = (ev.at_step is not None and t == ev.at_step) or env.trigger_at.get(i) == t or \
              (ev.when is not None and ev.deadline is not None and t == ev.deadline and i not in env.trigger_at)
        if not due:
            continue
        # record-only (round 2): did a conditional disturbance (when=...) fire because its condition was met, or at its
        # deadline without it (e.g. a slip with nothing held)? Firing rule unchanged.
        via_trigger = env.trigger_at.get(i) == t
        at_deadline = ev.when is not None and not via_trigger
        sub = select(st, [e])
        lvl = float(env.ctx.progress(sub, sim.scene_info())[0])
        sim.disturb(ev.disturbance, [e])
        lvl2 = float(env.ctx.progress(select(sim.state(), [e]), sim.scene_info())[0])
        env.disturb.append({"step": t, "kind": ev.disturbance.kind, "target": ev.disturbance.target,
                            "magnitude": ev.disturbance.magnitude, "level_before": lvl, "level_after": lvl2,
                            "recovered": None, "recover_step": None,
                            "condition_met": ev.when is None or via_trigger, "fired_at_deadline": at_deadline})
        env.trigger_at[i] = -1
        fired = True
    return fired


def _check_triggers(env: _Env, t: int, sub, scene) -> None:
    for i, ev in enumerate(env.events):
        if ev.when is None or i in env.trigger_at:
            continue
        if safe_check(ev.when, sub, scene)[0]:
            env.trigger_at[i] = t + max(1, int(ev.after))


def _on_new_option_set(env: _Env, t: int) -> None:
    os_ = env.planner.current
    env.option_sets.append({"version": env.planner.version, "step": t, "subgoal": os_.subgoal,
                            "checkpoints": list(os_.checkpoints),
                            "options": [[o.id, o.skill, o.kind, o.params] for o in os_.options],
                            **({"levels": [env.levels.get(o.skill, "?") for o in os_.options]} if env.levels else {}),
                            "planner": {k: os_.planner_meta.get(k) for k in ("planner", "mode", "stage", "reason",
                                                                            "latency_s", "usd", "valid")}})
    # re-map the running option onto its id in the new set (ids are positional)
    cur = env.running if env.pending is None else env.pending[1]
    sw = env.switcher
    if cur is not None:
        match = next((o for o in os_.options if _okey(o) == _okey(cur)), None)
        sw.state = replace(sw.state, current_id=match.id if match else None)
        if env.pending is not None and match is not None:
            env.pending = (env.pending[0], match)
        elif match is not None:
            env.running = match
    else:
        sw.state = replace(sw.state, current_id=None)


def _start(runner: OptionRunner, env: _Env, e: int, opt: Option, t: int = 0) -> None:
    if env.running is not None and env.chunk_start is not None:
        env.chunk_steps.append(t - env.chunk_start)  # interrupted chunk
    runner.assign([e], opt.skill, dict(opt.params))
    env.running = opt
    env.chunk_start = t
    env.starts.append((t, _okey(opt)))
    env.n_switch += 1


def flapping_rate(starts: Sequence[tuple[int, tuple]], window_steps: int) -> float:
    """Fraction of switches that return to the option run two switches earlier within ``window_steps``
    of the previous switch (A -> B -> A)."""
    if len(starts) < 3:
        return 0.0
    flaps = sum(1 for i in range(2, len(starts))
                if starts[i][1] == starts[i - 2][1] and starts[i][0] - starts[i - 1][0] <= window_steps)
    return flaps / (len(starts) - 1)


def _subgoal_cp(env: _Env) -> str:
    cps = env.planner.current.checkpoints
    return cps[0] if cps else ""


def _tick(sim, envs: list[_Env], active: list[int], t: int, tick: int, st, method: MethodRuntime, cfg: LoopConfig,
          runner: OptionRunner, perc, scene, guard: bool, decomposer, timing) -> None:
    xs: dict[int, ArbiterInput] = {}
    for e in active:
        env = envs[e]
        sub = select(st, [e])
        _check_triggers(env, t, sub, scene)
        lvl = float(env.ctx.progress(sub, scene)[0])
        env.level = lvl
        env.tipped = {o: bool(safe_check(f"tipped({o})", sub, scene)[0]) for o in _orientable_task_objects(env.ctx)}
        for d in env.disturb:  # recovery bookkeeping (scoring only)
            if d["recovered"] is None and (lvl > d["level_before"] + 1e-9 or bool(env.ctx.success(sub, scene)[0])):
                d["recovered"], d["recover_step"] = True, t
        if env.success_step is None and env.ctx.success(sub, scene)[0]:
            env.success_step = t
        if env.success_step is not None and t - env.success_step >= cfg.post_success_steps:
            env.ended, env.end_step = True, t
            runner.release([e])
            env.running, env.pending = None, None
            continue
        if t >= cfg.max_steps:
            env.ended, env.end_step = True, t
            continue
        os_ = env.planner.current
        cur = env.switcher.state.current_id if (env.running is not None or env.pending is not None) else None
        opts = list(os_.options)
        if cfg.lop_k > 0:
            masked = {sk for sk, until in env.lop_mask.items() if t // cfg.arbiter_every < until}
            if masked:
                keep = [o for o in opts if o.skill not in masked]
                if keep:
                    opts = keep
                    if cur is not None and cur not in {o.id for o in opts}:
                        cur = None
        xs[e] = ArbiterInput(env.goal, os_.subgoal, list(env.frames), opts, cur,
                             proprio=proprio_for(env, t))
        env.n_options.append(len(os_.options))
    # ---- decide (batched where the arbiter supports it and is shared) ----
    outs: dict[int, ArbiterOutput] = {}
    walls: dict[int, float] = {}
    groups: dict[int, list[int]] = {}
    for e in xs:
        a_ = envs[e].arbiter  # privileged foresight controllers (one per env) group by their shared Foresight
        gk = id(a_.fs) if getattr(a_, "privileged", False) and getattr(a_, "fs", None) is not None else id(a_)
        groups.setdefault(gk, []).append(e)
    for _, es in groups.items():
        arb = envs[es[0]].arbiter
        for e in es:
            if guard:
                assert_non_privileged(xs[e], "ArbiterInput")
        if getattr(arb, "privileged", False):
            for e in es:
                env = envs[e]
                env.arbiter.bind(PrivilegedContext(sim, e, env.spec.task, env.ctx, tick, t, _subgoal_cp(env), perc,
                                                   env.running))
            if len(es) > 1 and hasattr(envs[es[0]].arbiter, "_request"):  # batch branching across envs
                from .baselines import prefetch_many

                t0 = time.perf_counter()
                prefetch_many([(envs[e].arbiter, xs[e]) for e in es])
                pre_ms = (time.perf_counter() - t0) * 1e3 / len(es)
            else:
                pre_ms = 0.0
            for e in es:
                arb = envs[e].arbiter
                t0 = time.perf_counter()
                outs[e] = arb.decide(xs[e])
                walls[e] = (time.perf_counter() - t0) * 1e3 + pre_ms
        elif len(es) > 1 and hasattr(arb, "decide_batch"):
            t0 = time.perf_counter()
            res = arb.decide_batch([xs[e] for e in es])
            w = (time.perf_counter() - t0) * 1e3
            for e, o in zip(es, res):
                outs[e], walls[e] = o, w
        else:
            for e in es:
                t0 = time.perf_counter()
                outs[e] = envs[e].arbiter.decide(xs[e])
                walls[e] = (time.perf_counter() - t0) * 1e3
    if cfg.goal_source != "method" and outs:
        _override_goal(cfg.goal_source, outs, xs, envs, st, scene)
    for e, out in outs.items():
        env, x = envs[e], xs[e]
        lat = float(out.latency_ms) if out.latency_ms else walls[e]
        env.arb_ms.append(lat)
        timing["arbiter_ms"].append(lat)
        if method.switching == "direct":
            d = _direct(out, x)
        else:
            d = env.switcher.step(out, x.options)
        lop_event = _lack_of_progress(env, d, x, t, cfg) if cfg.lop_k > 0 else None
        if lop_event is not None and lop_event["action"] == "escalate":
            d = Decision("escalate", None, lop_event["why"])
            env.switcher.reset()
        rec: dict[str, Any] = {"t": t, "a": d.action, "o": d.option_id, "cur": x.current_option_id,
                               "ver": env.planner.version, "ot": round(float(out.on_track), 3),
                               "gr": round(float(out.goal_reached), 3), "no": round(float(out.no_option), 3),
                               "ms": round(lat, 2), "lvl": round(env.level, 3)}
        if env.tipped:  # privileged, record-only (never an input)
            rec["tip"] = dict(env.tipped)
        if d.reason:
            rec["why"] = d.reason
        if lop_event is not None:
            rec["lop"] = lop_event
        if env.levels:  # mixed library: options offered per level at this decision
            cnt: dict[str, int] = {}
            for o in x.options:
                lv = env.levels.get(o.skill, "?")
                cnt[lv] = cnt.get(lv, 0) + 1
            rec["lv"] = cnt
        if cfg.record_q:
            rec["q"] = [round(float(v), 3) for v in np.asarray(out.q)]
        if out.no_option >= cfg.switch.no_option_threshold:
            env.n_no_option += 1
        _apply(env, e, d, x, t, out, lat, cfg, runner)
        if d.option_id is not None:
            ids = [o.id for o in x.options]
            rec["k"] = ids.index(d.option_id) if d.option_id in ids else None
        if d.action in ("interrupt", "escalate") and decomposer is not None and cfg.decompose \
                and env.n_decomp < cfg.decompose_max:
            rec["skills"] = [o.skill for o in x.options]
            rec["oracle_q"] = _oracle_q(decomposer, sim, env, e, x, t, perc, method, out)
            env.n_decomp += 1
        env.ticks.append(rec)


def _record_states(sim, envs: list, active: list[int], t: int, cfg: LoopConfig, perc) -> None:
    from cove.data.collect import write_state
    from cove.data.storage import state_line

    tick = t // cfg.arbiter_every
    for e in active:
        env = envs[e]
        if not env.frames or env.ended:
            continue
        last_d = max((d["step"] for d in env.disturb), default=None)
        disturbed = last_d is not None and (t - last_d) <= cfg.record_disturbed_window_ticks * cfg.arbiter_every
        # goal_reached positives: dense window after each checkpoint (stage level increase)
        prev = env.__dict__.get("_rec_prev_level", 0.0)
        if env.level > prev + 1e-9:
            env.__dict__["_rec_level_t"] = t
        env.__dict__["_rec_prev_level"] = env.level
        lt = env.__dict__.get("_rec_level_t")
        after_cp = lt is not None and (t - lt) <= cfg.record_disturbed_window_ticks * cfg.arbiter_every
        every = cfg.record_every_ticks_disturbed if (disturbed or after_cp) else cfg.record_every_ticks
        if tick % max(1, every):
            continue
        os_ = env.planner.current
        cur = env.running
        epi = f"dagger-{env.spec.episode_id}"
        rec, meta = write_state(cfg.record_root, sim, e, epi, t, env.goal, os_.subgoal, list(env.frames),
                                cfg.n_frames, env.spec.task, (os_.checkpoints or [""])[0],
                                current=(cur.skill, dict(cur.params)) if cur is not None else None,
                                source="disturbed" if disturbed else "on_policy",
                                disturbance=(env.disturb[-1]["kind"] if disturbed else None), split="train",
                                perception=perc, extra={"seed": env.spec.seed, "tick": tick, "dagger": True,
                                                        "level": env.level})
        env.__dict__.setdefault("_rec_lines", []).append(state_line(rec, meta))


_GOAL_REMOTE: dict[str, Any] = {}


def _override_goal(src: str, outs: dict, xs: dict, envs: list, st, scene) -> None:
    """Diagnostic swap of the goal_reached signal (LoopConfig.goal_source)."""
    es = list(outs)
    if src == "privileged":
        for e in es:
            cp = _subgoal_cp(envs[e])
            outs[e].goal_reached = float(safe_check(cp, select(st, [e]), scene)[0]) if cp else 0.0
        return
    if src.startswith("remote:"):
        addr = src.split(":", 1)[1]
        if addr not in _GOAL_REMOTE:
            from .arbiter_server import RemoteArbiter

            _GOAL_REMOTE[addr] = RemoteArbiter(addr, "goal_source")
        res = _GOAL_REMOTE[addr].decide_batch([xs[e] for e in es])
        for e, r in zip(es, res):
            outs[e].goal_reached = float(r.goal_reached)
        return
    raise ValueError(f"unknown goal_source {src!r}")


def _oracle_q(decomposer, sim, env: _Env, e: int, x: ArbiterInput, t: int, perc, method, out) -> list[float]:
    if method.labels.get("oracle_q_is_output"):
        return [round(float(v), 3) for v in np.asarray(out.q)]
    snap = sim.snapshot(e)
    ps = perc.get_state(e) if perc is not None else None
    res = decomposer.evaluate(snap, ps, env.spec.task, [(o.skill, o.params) for o in x.options], _subgoal_cp(env),
                              tag=f"dec{e}t{t}")
    q, _ = decomposer.scores(res, [o.skill for o in x.options])
    return [round(float(v), 3) for v in q]


def _direct(out: ArbiterOutput, x: ArbiterInput) -> Decision:
    ids = list(out.option_ids)
    if not ids:
        return Decision("escalate", None, "empty option set")
    if not out.params.get("fresh", False):
        return Decision("continue", x.current_option_id, "")
    best = ids[int(np.argmax(np.asarray(out.q)))]
    if best == x.current_option_id:
        return Decision("continue", best, "")
    return Decision("interrupt", best, "direct argmax")


def _apply(env: _Env, e: int, d: Decision, x: ArbiterInput, t: int, out: ArbiterOutput, lat_ms: float,
           cfg: LoopConfig, runner: OptionRunner) -> None:
    delay = (cfg.arbiter_delay_steps if cfg.arbiter_delay_mode == "fixed"
             else int(math.ceil(lat_ms / (CONTROL_DT * 1000.0))))
    by_id = {o.id: o for o in x.options}
    opt = by_id.get(d.option_id) if d.option_id else None
    if d.action == "interrupt" and opt is not None and opt.skill == ESCALATE_SKILL:
        d = Decision("escalate", None, "chose escalate_replan")
    if d.action == "interrupt" and opt is not None:
        if env.running is not None and _okey(env.running) == _okey(opt) and env.pending is None:
            return  # already running this option
        env.pending = (t + delay, opt)  # delay 0: applied before this step's sim.step
        if env.switcher.state.current_id != opt.id:  # direct mode: the Switcher did not record it
            env.switcher.state = replace(env.switcher.state, current_id=opt.id, dwell=0)
    elif d.action == "escalate":
        env.n_escalate += 1
        env.planner.request("no_option")
        safe = next((o for o in x.options if o.skill == SAFE_SKILL), None)
        if safe is not None:
            env.switcher.state = replace(env.switcher.state, current_id=safe.id, dwell=0)
            if env.running is None or _okey(env.running) != _okey(safe):
                env.pending = (t + delay, safe)
    elif d.action == "done":
        env.n_done += 1
        env.planner.request("subgoal_reached")


def _summ(x: Sequence[float]) -> dict[str, float]:
    a = np.asarray(list(x), float)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95))}


def _result(env: _Env, method: MethodRuntime, cfg: LoopConfig, timing: dict, wall: float, n_batch: int
            ) -> EpisodeResult:
    sp = env.spec
    ok = env.success_step is not None
    for d in env.disturb:
        if d["recovered"] is None:
            d["recovered"] = False
        d["time_to_recover_s"] = ((d["recover_step"] - d["step"]) * CONTROL_DT) if d["recovered"] else None
    outcome = {
        "episode_id": sp.episode_id, "seed": sp.seed, "task": sp.task, "eval_set": sp.eval_set,
        "method": method.name, "privileged": bool(method.privileged),
        "success": bool(ok), "success_step": env.success_step,
        "time_to_completion_s": env.success_step * CONTROL_DT if ok else None,
        "steps": int(env.end_step), "final_level": float(env.level),
        "disturbances": env.disturb,
        "n_ticks": len(env.ticks), "n_starts": env.n_switch, "n_escalations": env.n_escalate,
        "n_done": env.n_done, "n_no_option": env.n_no_option, "n_chunks_finished": env.n_chunks_done,
        "planner": {"calls": env.planner.calls, "usd": env.planner.usd, "reasons": env.planner.reasons,
                    "latency_s": _summ(env.planner.latencies_s), "tokens": env.planner.tokens,
                    "n_candidates": len(getattr(env.planner.p, "cands", None) or [])
                    if hasattr(env.planner.p, "cands") else None},
        "missing_option_rate": env.n_no_option / max(1, len(env.ticks)),
        "chunk_steps": _summ(env.chunk_steps),
        "chunk_ticks_mean": (float(np.mean(env.chunk_steps)) / cfg.arbiter_every) if env.chunk_steps else None,
        "flapping_rate": flapping_rate(env.starts, 4 * cfg.arbiter_every),
        "option_set_size": float(np.mean(env.n_options)) if env.n_options else None,
        "arbiter_ms": _summ(env.arb_ms),
    }
    trace = {"episode_id": sp.episode_id, "method": method.name, "goal": env.goal,
             "stage_judge": getattr(env.planner.p, "history", None), "loop_cfg": to_jsonable(asdict(cfg)),
             "ticks": env.ticks, "option_sets": env.option_sets,
             "disturbances": env.disturb, "timing": {k: _summ(v) for k, v in timing.items()},
             "batch_wall_s": wall, "batch_size": n_batch, "spec": to_jsonable(asdict(sp))}
    return EpisodeResult(outcome, trace)


def run_episodes(sim: SimBackend, library: SkillLibrary, episodes: Sequence[EvalEpisode], method: MethodRuntime,
                 cfg: LoopConfig, data_cfg: DataConfig, decomposer: Any = None,
                 log: Callable[[str], None] = lambda s: None) -> list[EpisodeResult]:
    out: list[EpisodeResult] = []
    B = sim.num_envs
    # Isaac env slot 0: an object parked (absent) and later re-placed near its spawn xy falls through the counter in
    # slot 0 only (measured 2026-11-27, root cause in cove/envs/isaac.py open) -> slot 0 idles, B-1 episodes per batch.
    skip0 = getattr(sim, "name", "") == "isaac" and B > 1
    step = B - 1 if skip0 else B
    for i in range(0, len(episodes), step):
        chunk = list(episodes[i:i + step])
        out += run_batch(sim, library, ([None] + chunk) if skip0 else chunk, method, cfg, data_cfg, decomposer,
                         log=log)
        log(f"[eval] {method.name}: {len(out)}/{len(episodes)} episodes")
    return out
