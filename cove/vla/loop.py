"""Closed loop for an end-to-end action-chunking policy (method kind ``vla_chunk``), inside the eval harness.

Same episode setup as cove.eval.loop.run_batch: same reset seeds, Isaac slot-0 idling, task contexts, instruction
text (the task goal string the Arbiter also gets), disturbance schedule (``_fire_disturbances`` / ``_check_triggers``
from cove.eval.loop, triggers checked at the same ``arbiter_every`` ticks), success predicate checked at those same
ticks, ``post_success_steps``, ``max_steps`` (900) and recovery bookkeeping. No planner, no skills, no privileged
state: the policy gets the two head cameras (rendered at the eval render size, resized bilinearly to 256 px like
the Arbiter's), the robot's own 17-D state (cove.vla.features) and the instruction.

Timing (sim time, the sim is never slowed for the policy): the policy is queried every ``infer_every`` control steps
on the observation at step t; its chunk starts being executed at ``t + delay_steps`` (fixed, or
``ceil(server compute ms / 20 ms)`` with ``delay_mode: measured``); until then the previous chunk keeps running
(open loop), and before the first chunk the robot holds. ``exec``: ``latest`` executes the newest started chunk
open-loop; ``ensemble`` averages every started chunk covering step t with ACT's temporal-ensembling weights
w_i = exp(-m * i), i = 0 for the OLDEST prediction (``ensemble_m``)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Sequence

import numpy as np

from cove.core.types import CONTROL_DT
from cove.data.backends import descriptions
from cove.data.rollout import hold_action, select
from cove.data.tasks import TaskContext, task_context
from cove.eval.loop import (DisturbanceEvent, EpisodeResult, EvalEpisode, LoopConfig, MethodRuntime, _check_triggers,
                            _fire_disturbances, _summ, _Timed)

from . import features as F


@dataclass
class VLAParams:
    infer_every: int = 10  # control steps between policy queries
    delay_steps: int = 4  # = the harness's fixed action delay for every method (arbiter_delay_steps)
    delay_mode: str = "fixed"  # fixed | measured
    exec: str = "latest"  # latest | ensemble
    ensemble_m: float = 0.01
    max_exec: int | None = None  # execute at most this many steps of a chunk (then hold) - None = whole chunk
    jpeg_quality: int | None = 95  # JPEG round trip at run time = the demos' storage (None = raw frames)
    image_hw: tuple[int, int] = F.IMAGE_HW
    # True: a chunk predicted from the observation at t and available at t + d is executed from its element d on
    # (element k is meant for step t + k; the d actions that elapsed during inference are skipped, as in real-time
    # chunking). False (v1 runs): element 0 is executed at t + d.
    align_delay: bool = False

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> "VLAParams":
        kw = {k: spec[k] for k in cls.__dataclass_fields__ if k in spec}
        if "image_hw" in kw:
            kw["image_hw"] = tuple(kw["image_hw"])
        return cls(**kw)


@dataclass
class _VEnv:
    spec: EvalEpisode
    ctx: TaskContext
    goal: str
    events: list[DisturbanceEvent]
    trigger_at: dict[int, int] = field(default_factory=dict)
    disturb: list[dict[str, Any]] = field(default_factory=list)
    chunks: list[tuple[int, np.ndarray, int]] = field(default_factory=list)  # (index-0 step, (H, 7), first usable step)
    success_step: int | None = None
    ended: bool = False
    end_step: int = 0
    level: float = 0.0
    n_infer: int = 0
    lat_ms: list[float] = field(default_factory=list)
    delays: list[int] = field(default_factory=list)
    track: list = field(default_factory=list)  # every 10 steps: [t, ee xyz (cm), gripper width (mm), level] (diagnostic)


def _action(env: _VEnv, t: int, p: VLAParams) -> np.ndarray | None:
    cov = []
    for s, ch, avail in env.chunks:
        k = t - s
        lim = len(ch) if p.max_exec is None else min(len(ch), int(p.max_exec) + (avail - s))
        if t >= avail and 0 <= k < lim:
            cov.append(ch[k])
    if not cov:
        return None
    if p.exec == "latest":
        return np.asarray(cov[-1], float)
    w = np.exp(-p.ensemble_m * np.arange(len(cov)))  # i = 0 oldest (ACT)
    return (np.asarray(cov, float) * w[:, None]).sum(0) / w.sum()


def run_batch_vla(sim, library, episodes: Sequence[EvalEpisode], method: MethodRuntime, cfg: LoopConfig, data_cfg,
                  decomposer: Any = None, log: Callable[[str], None] | None = None) -> list[EpisodeResult]:
    p: VLAParams = method.labels["vla_params_obj"]
    B = sim.num_envs
    n = len(episodes)
    if n > B:
        raise ValueError(f"{n} episodes for {B} envs")
    timed = _Timed(sim)
    scene = sim.scene_info()
    idle0 = n > 0 and episodes[0] is None
    if idle0:
        episodes = [replace(episodes[1], episode_id="__idle_slot0__")] + list(episodes[1:])
    seeds = [e.seed for e in episodes] + [10**9 + k for k in range(B - n)]
    sim.reset(seeds)
    envs: list[_VEnv] = []
    policy = None
    for e, ep in enumerate(episodes):
        policy = method.make_arbiter(e, ep)  # same client for every env (per-env call keeps EpisodeRecorder bindings)
        ctx = task_context(data_cfg, ep.task, scene.scene)
        envs.append(_VEnv(ep, ctx, ctx.task.format(descriptions(sim, e)).goal, list(ep.disturbances)))
    if idle0:
        envs[0].ended, envs[0].end_step = True, 0
    timing = {"policy_ms": [], "policy_wall_ms": [], "sim_step_ms": [], "render_ms": []}
    t_wall0 = time.perf_counter()
    t = 0
    new = timed.state()
    while t <= cfg.max_steps:
        active = [e for e in range(n) if not envs[e].ended]
        if not active:
            break
        st = new
        if log is not None and t % 150 == 0 and t:
            log(f"[vla] {method.name} t={t} active={len(active)}/{n} succ={sum(v.success_step is not None for v in envs)} "
                f"wall={time.perf_counter() - t_wall0:.0f}s")
        fired = False
        for e in active:
            fired |= _fire_disturbances(timed, envs[e], e, t, st)
        if fired:
            st = timed.state()
        # ---- scoring tick (same cadence and predicates as cove.eval.loop._tick) ----
        if t % cfg.arbiter_every == 0:
            for e in list(active):
                env = envs[e]
                sub = select(st, [e])
                _check_triggers(env, t, sub, scene)
                lvl = float(env.ctx.progress(sub, scene)[0])
                env.level = lvl
                for d in env.disturb:
                    if d["recovered"] is None and (lvl > d["level_before"] + 1e-9 or bool(env.ctx.success(sub, scene)[0])):
                        d["recovered"], d["recover_step"] = True, t
                if env.success_step is None and env.ctx.success(sub, scene)[0]:
                    env.success_step = t
                if env.success_step is not None and t - env.success_step >= cfg.post_success_steps:
                    env.ended, env.end_step = True, t
                    env.chunks = []
                elif t >= cfg.max_steps:
                    env.ended, env.end_step = True, t
            active = [e for e in active if not envs[e].ended]
        # ---- policy query ----
        if active and t % p.infer_every == 0:
            fr = timed.render(active)
            sv = F.state_vector(st, active)
            obs = []
            for k, e in enumerate(active):
                ims = {}
                for cam, arr in (("head_left", fr.head_left), ("head_right", fr.head_right)):
                    im = F.resize(arr[k], p.image_hw)
                    ims[cam] = F.jpeg_roundtrip(im, p.jpeg_quality) if p.jpeg_quality else im
                obs.append({"images": ims, "state": sv[k], "instruction": envs[e].goal, "task": envs[e].spec.task})
            t0 = time.perf_counter()
            chunks, comp_ms = policy.act(obs)
            wall = (time.perf_counter() - t0) * 1e3
            timing["policy_ms"].append(comp_ms)
            timing["policy_wall_ms"].append(wall)
            d = p.delay_steps if p.delay_mode == "fixed" else int(math.ceil(comp_ms / (CONTROL_DT * 1000.0)))
            for k, e in enumerate(active):
                env = envs[e]
                ch = np.clip(np.asarray(chunks[k], float), -1.0, 1.0)
                env.chunks.append((t if p.align_delay else t + d, ch, t + d))
                env.chunks = [c for c in env.chunks if t - c[0] < len(c[1]) + p.infer_every][-64:]
                env.n_infer += 1
                env.lat_ms.append(comp_ms)
                env.delays.append(d)
        a = hold_action(st)
        for e in active:
            u = _action(envs[e], t, p)
            if u is not None:
                a[e] = u
            if t % 10 == 0:
                envs[e].track.append([t, *np.round(np.asarray(st.ee_pos[e]) * 100, 1).tolist(),
                                      round(float(st.gripper_width[e]) * 1000, 1), round(envs[e].level, 2),
                                      *np.round(a[e], 2).tolist()])
        a = np.clip(a, -1.0, 1.0)
        ns = len(timed.step_s)
        timed.step(a)
        timing["sim_step_ms"].append(sum(timed.step_s[ns:]) * 1e3)
        new = timed.state()
        t += 1
    for env in envs:
        if not env.ended:
            env.end_step = min(t, cfg.max_steps)
    timing["render_ms"] = [x * 1e3 for x in timed.render_s]
    wall = time.perf_counter() - t_wall0
    out = []
    for k, env in enumerate(envs):
        if idle0 and k == 0:
            continue
        r = _vresult(env, method, cfg, p, timing, wall, n)
        r.outcome["env_slot"] = k
        out.append(r)
    return out


def _vresult(env: _VEnv, method: MethodRuntime, cfg: LoopConfig, p: VLAParams, timing, wall: float, n_batch: int):
    from dataclasses import asdict

    from cove.core.io import to_jsonable

    sp = env.spec
    ok = env.success_step is not None
    for d in env.disturb:
        if d["recovered"] is None:
            d["recovered"] = False
        d["time_to_recover_s"] = ((d["recover_step"] - d["step"]) * CONTROL_DT) if d["recovered"] else None
    outcome = {
        "episode_id": sp.episode_id, "seed": sp.seed, "task": sp.task, "eval_set": sp.eval_set,
        "method": method.name, "privileged": False, "success": bool(ok), "success_step": env.success_step,
        "time_to_completion_s": env.success_step * CONTROL_DT if ok else None,
        "steps": int(env.end_step), "final_level": float(env.level), "disturbances": env.disturb,
        "n_ticks": env.n_infer, "n_starts": env.n_infer, "n_escalations": 0, "n_done": 0, "n_no_option": 0,
        "n_chunks_finished": 0,
        "planner": {"calls": 0, "usd": 0.0, "reasons": {}, "latency_s": {"n": 0}, "tokens": {}, "n_candidates": None},
        "missing_option_rate": None, "chunk_steps": {"n": 0}, "chunk_ticks_mean": None, "flapping_rate": None,
        "option_set_size": None, "arbiter_ms": _summ(env.lat_ms), "instruction": env.goal,
        "vla": {"infer_every": p.infer_every, "delay_steps_mean": float(np.mean(env.delays)) if env.delays else None,
                "exec": p.exec, "control_rate_hz_policy_queries": 1.0 / (p.infer_every * CONTROL_DT)},
    }
    trace = {"episode_id": sp.episode_id, "method": method.name, "goal": env.goal, "loop_cfg": to_jsonable(asdict(cfg)),
             "vla_params": to_jsonable(asdict(p)), "disturbances": env.disturb,
             "timing": {k: _summ(v) for k, v in timing.items()}, "batch_wall_s": wall, "batch_size": n_batch,
             "spec": to_jsonable(asdict(sp)), "ticks": [], "option_sets": [], "track": env.track}
    return EpisodeResult(outcome, trace)
