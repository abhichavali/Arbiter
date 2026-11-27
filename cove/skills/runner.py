"""Generic skill executor used by tests, the data engine and eval.

``run_skill`` binds one ``Skill`` instance to ``env_ids`` of a ``SimBackend``,
steps it until the card's grounded ``done_when`` holds (evaluated on PRIVILEGED
``SimState`` - for labeling only, never shown to layers 1-2 or to the skill),
the skill's own phase machine finishes/fails (optional), or ``max_steps``.
Envs not in ``env_ids`` get a hold-still action that keeps their gripper width.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from cove.core.predicates import check_batch, format_template
from cove.core.types import ACTION_DIM, NoisyState, SimBackend, SimState, Skill
from cove.skills.scripted import grip_keep, select_obs

TerminatedReason = str  # "done" | "timeout" | "skill_finished" | "skill_failed" | "interrupted"


@dataclass
class SkillRunResult:
    env_ids: np.ndarray
    success: np.ndarray  # (n,) bool: done_when reached
    steps: np.ndarray  # (n,) control steps used
    terminated_reason: list[TerminatedReason]
    competence_min: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (n,) over the chunk
    competence_last: np.ndarray = field(default_factory=lambda: np.zeros(0))
    done_when: list[str] = field(default_factory=list)  # grounded predicate per env

    def __iter__(self):  # allows ``success, steps, reason = run_skill(...)``
        return iter((self.success, self.steps, self.terminated_reason))

    @property
    def rate(self) -> float:
        return float(np.mean(self.success)) if len(self.success) else 0.0


def idle_actions(state: SimState) -> np.ndarray:
    """(B, 7) zero motion, gripper width held."""
    a = np.zeros((len(state.ee_pos), ACTION_DIM))
    a[:, 6] = grip_keep(state.gripper_width)
    return a


def ground_done_when(skill: Skill, params: Sequence[dict[str, Any]]) -> list[str]:
    return [format_template(skill.card.done_when, p) for p in params]


def run_skill(sim: SimBackend, skill: Skill, env_ids: Sequence[int], params: dict | Sequence[dict[str, Any]],
              perception: Any = None, max_steps: int | None = None,
              on_step: Callable[[int, SimBackend, np.ndarray, np.ndarray], Any] | None = None,
              stop_on_done: bool = True, stop_on_skill_end: bool = False,
              begin: bool = True) -> SkillRunResult:
    """Run ``skill`` on ``env_ids`` and return per-env (success, steps, terminated_reason).

    - ``params``: one dict (broadcast) or one per env.
    - ``perception``: an object with ``observe(SimState) -> NoisyState`` (e.g.
      ``cove.envs.perception.PerceptionModel``). Required when ``skill.privileged`` is False;
      it is advanced once per control step for all envs. Privileged skills get ``SimState``.
    - ``stop_on_done``: stop an env when its grounded done_when holds (privileged check).
      If False, run to ``max_steps`` (success = done_when held at the end).
    - ``stop_on_skill_end``: also stop when the skill reports ``finished``/``failed``
      (only for skills exposing those optional methods, e.g. scripted ones).
    - ``on_step(t, sim, active_env_ids, full_actions)`` is called after each ``sim.step``;
      returning ``False`` interrupts all envs (reason ``interrupted``).
    - ``begin=False`` continues a skill that was already begun on these envs.
    """
    ids = np.asarray(list(env_ids), dtype=np.int64)
    n = len(ids)
    plist = [dict(params)] * n if isinstance(params, dict) else [dict(p) for p in params]
    if len(plist) != n:
        raise ValueError(f"{len(plist)} param dicts for {n} envs")
    if not skill.privileged and perception is None:
        raise ValueError(f"skill {skill.card.name} is not privileged: pass a perception model")
    scene = sim.scene_info()
    T = int(max_steps if max_steps is not None else skill.card.max_steps)
    exprs = ground_done_when(skill, plist)
    if begin:
        skill.begin(list(ids), plist, scene)

    success = np.zeros(n, bool)
    steps = np.zeros(n, np.int64)
    reason: list[str] = ["timeout"] * n
    active = np.ones(n, bool)
    cmin, clast = np.ones(n), np.ones(n)

    def check(st: SimState, rows: np.ndarray) -> np.ndarray:
        out = np.zeros(len(rows), bool)
        sub = st.select(ids[rows])
        groups: dict[str, list[int]] = {}
        for k, r in enumerate(rows):
            groups.setdefault(exprs[r], []).append(k)
        for e, ks in groups.items():
            ks = np.asarray(ks)
            out[ks] = check_batch(e, sub.select(ks), scene)
        return out

    for t in range(T + 1):
        st = sim.state()
        obs_all: NoisyState | SimState = st if skill.privileged else perception.observe(st)
        rows = np.nonzero(active)[0]
        if stop_on_done and len(rows):
            ok = check(st, rows)
            for r in rows[ok]:
                success[r], active[r], reason[r], steps[r] = True, False, "done", t
            rows = np.nonzero(active)[0]
        if stop_on_skill_end and len(rows):
            fin = getattr(skill, "finished", None)
            fail = getattr(skill, "failed", None)
            if fin is not None:
                f = np.asarray(fin(list(ids[rows])), bool)
                for r in rows[f]:
                    active[r], reason[r], steps[r] = False, "skill_finished", t
            if fail is not None:
                rows = np.nonzero(active)[0]
                f = np.asarray(fail(list(ids[rows])), bool)
                for r in rows[f]:
                    active[r], reason[r], steps[r] = False, "skill_failed", t
            rows = np.nonzero(active)[0]
        if t == T or not len(rows):
            break
        act_ids = ids[rows]
        obs = select_obs(obs_all, act_ids)
        a_sk = np.asarray(skill.act(list(act_ids), obs), dtype=float)
        comp = np.asarray(skill.competence(list(act_ids), obs), dtype=float)
        cmin[rows] = np.minimum(cmin[rows], comp)
        clast[rows] = comp
        acts = idle_actions(st)
        acts[act_ids] = a_sk
        sim.step(acts)
        steps[rows] = t + 1
        if on_step is not None and on_step(t, sim, act_ids, acts) is False:
            for r in np.nonzero(active)[0]:
                active[r], reason[r] = False, "interrupted"
            break
    if not stop_on_done:
        st = sim.state()
        success = check(st, np.arange(n))
        for r in range(n):
            if success[r] and reason[r] == "timeout":
                reason[r] = "done"
    return SkillRunResult(ids, success, steps, reason, cmin, clast, exprs)


def run_chain(sim: SimBackend, library, chain: Sequence[tuple[str, dict[str, Any]]], env_ids: Sequence[int],
              privileged: bool = True, perception: Any = None, max_steps_scale: float = 1.0,
              ) -> list[SkillRunResult]:
    """Run a sequence of (skill name, params) on env_ids; each chunk stops at its done_when or
    timeout and the next one starts regardless (later chunks see whatever state results)."""
    out = []
    for name, p in chain:
        sk = library.make(name)
        T = int(sk.card.max_steps * max_steps_scale)
        out.append(run_skill(sim, sk, env_ids, p, perception=None if sk.privileged else perception, max_steps=T))
    return out
