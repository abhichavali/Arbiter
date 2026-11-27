"""Batched, backend-agnostic option executor shared by collection and branching.

Each group of envs runs one fresh ``Skill`` instance (``library.make``) with one
(skill, params); envs not in a group hold still (gripper width kept). A chunk ends
when its grounded ``done_when`` holds (after at least ``min_steps``), at
``card.max_steps``, or (``stop_on_skill_end``) when a skill exposing optional
``failed(env_ids)`` / ``finished(env_ids)`` reports it gave up / ended without
``done_when`` (reported as not-done, i.e. a failed chunk). Privileged skills get ``SimState``; others the perception
model's ``NoisyState`` (``observe`` is called every control step for all envs).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from cove.core.predicates import PredicateError, check_batch, format_template, parse
from cove.core.types import ACTION_DIM, SimBackend, SimState
from cove.envs.perception import PerceptionModel
from cove.skills.library import SkillLibrary


def select(obs: Any, ids: Sequence[int]) -> Any:
    ids = np.asarray(ids)
    return type(obs)(**{f.name: getattr(obs, f.name)[ids] for f in dataclasses.fields(obs)})


def hold_action(state: SimState) -> np.ndarray:
    """Zero motion, gripper command that keeps the current finger opening."""
    a = np.zeros((len(state.ee_pos), ACTION_DIM))
    a[:, 6] = np.clip(state.gripper_width / 0.04 - 1.0, -1.0, 1.0)
    return a


@dataclass
class Group:
    gid: int
    skill: str
    params: dict[str, Any]
    env_ids: np.ndarray
    inst: Any
    done_expr: str | None
    max_steps: int


class OptionRunner:
    def __init__(self, sim: SimBackend, library: SkillLibrary, perception: PerceptionModel | None = None,
                 min_steps: int = 1, action_noise_std: float = 0.0,
                 noise_rngs: Sequence[np.random.Generator] | None = None, stop_on_skill_end: bool = True):
        self.sim, self.lib, self.perc = sim, library, perception
        self.stop_on_skill_end = stop_on_skill_end
        self.scene = sim.scene_info()
        self.B = sim.num_envs
        self.min_steps = int(min_steps)
        self.noise_std = float(action_noise_std)
        self.noise_rngs = list(noise_rngs) if noise_rngs is not None else None
        self.groups: dict[int, Group] = {}
        self.env_group = np.full(self.B, -1, dtype=np.int64)
        self.elapsed = np.zeros(self.B, dtype=np.int64)
        self.noise_on = np.zeros(self.B, dtype=bool)
        self._next = 0
        self.env_steps = 0  # total env-steps simulated (B per step)
        self.last_actions = np.zeros((self.B, ACTION_DIM))
        self._inst: dict[str, Any] = {}

    # --------------------------------------------------------- assignment
    def assign(self, env_ids: Sequence[int], skill: str, params: dict[str, Any]) -> Group:
        ids = np.asarray([int(e) for e in env_ids], dtype=np.int64)
        card = self.lib.card(skill)
        inst = self._inst.get(skill)
        if inst is None:  # ONE instance per skill name, shared by every group running it (per-env params / state)
            inst = self._inst[skill] = self.lib.make(skill)
        inst.begin(list(ids), [dict(params) for _ in ids], self.scene)
        try:
            expr = format_template(card.done_when, params)
            parse(expr)
        except (KeyError, PredicateError):
            expr = None  # unparseable done_when: chunk only ends at max_steps
        g = Group(self._next, skill, dict(params), ids, inst, expr, int(card.max_steps))
        self._next += 1
        self.release(ids)
        self.groups[g.gid] = g
        self.env_group[ids] = g.gid
        self.elapsed[ids] = 0
        return g

    def assign_many(self, items: Sequence[tuple[int, str, dict[str, Any]]]) -> None:
        """Assign (env, skill, params) items, sharing one instance per identical (skill, params)."""
        by: dict[tuple, list[int]] = {}
        keep: dict[tuple, tuple[str, dict]] = {}
        for e, s, p in items:
            k = (s, repr(sorted(p.items())))
            by.setdefault(k, []).append(e)
            keep[k] = (s, p)
        for k, envs in by.items():
            self.assign(envs, *keep[k])

    def release(self, env_ids: Sequence[int]) -> None:
        ids = np.asarray(env_ids, dtype=np.int64)
        if not len(ids):
            return
        self.env_group[ids] = -1
        live = set(self.env_group[self.env_group >= 0].tolist())
        for gid in [g for g in self.groups if g not in live]:
            del self.groups[gid]

    def current(self, e: int) -> Group | None:
        gid = int(self.env_group[e])
        return self.groups.get(gid) if gid >= 0 else None

    def set_noise(self, env_ids: Sequence[int], on: bool = True) -> None:
        self.noise_on[np.asarray(env_ids, dtype=np.int64)] = on

    # ---------------------------------------------------------------- step
    def _live(self) -> dict[str, list[tuple[Group, np.ndarray]]]:
        """skill name -> [(group, its envs still assigned to it)]"""
        out: dict[str, list[tuple[Group, np.ndarray]]] = {}
        for g in self.groups.values():
            mine = g.env_ids[self.env_group[g.env_ids] == g.gid]
            if len(mine):
                out.setdefault(g.skill, []).append((g, mine))
        return out

    def step(self, state: SimState | None = None) -> tuple[np.ndarray, np.ndarray, SimState]:
        """One control step. Returns (done (B,), timeout (B,), state after the step).
        Envs that finished are released (idle) before returning.

        Batched: one ``act`` per SKILL (all its groups' envs at once; skills take per-env params), one
        ``check_batch`` per distinct grounded done_when, one ``failed``/``finished`` call per skill."""
        st = self.sim.state() if state is None else state
        noisy = self.perc.observe(st) if self.perc is not None else None
        a = hold_action(st)
        live = self._live()
        for skill, parts in live.items():
            inst = self._inst[skill]
            ids = np.concatenate([m for _, m in parts])
            obs = st if (getattr(inst, "privileged", True) or noisy is None) else noisy
            a[ids] = np.asarray(inst.act(list(ids), select(obs, ids)), dtype=float)
        if self.noise_std > 0 and self.noise_on.any():
            for e in np.nonzero(self.noise_on & (self.env_group >= 0))[0]:
                r = self.noise_rngs[e] if self.noise_rngs else np.random.default_rng()
                a[e, :6] += r.normal(0.0, self.noise_std, 6)
        a = np.clip(a, -1.0, 1.0)
        self.sim.step(a)
        self.last_actions = a
        self.env_steps += self.B
        active = self.env_group >= 0
        self.elapsed[active] += 1
        new = self.sim.state()
        done = np.zeros(self.B, dtype=bool)
        timeout = np.zeros(self.B, dtype=bool)
        by_expr: dict[str, list[np.ndarray]] = {}
        for skill, parts in live.items():
            for g, mine in parts:
                if g.done_expr is not None:
                    by_expr.setdefault(g.done_expr, []).append(mine)
        for expr, ms in by_expr.items():
            ids = np.concatenate(ms)
            # evaluated on the FULL state (one cached predicate context per state) and indexed
            done[ids] = check_batch(expr, new, self.scene)[ids] & (self.elapsed[ids] >= self.min_steps)
        for skill, parts in live.items():
            for g, mine in parts:
                timeout[mine] = ~done[mine] & (self.elapsed[mine] >= g.max_steps)
            if self.stop_on_skill_end:  # optional skill methods (scripted skills): gave up / reached its end
                inst = self._inst[skill]
                ids = np.concatenate([m for _, m in parts])
                m = ids[~done[ids]]
                if len(m):
                    for name in ("failed", "finished"):
                        fn = getattr(inst, name, None)
                        if callable(fn):
                            timeout[m] |= np.asarray(fn(list(m)), dtype=bool) & (self.elapsed[m] >= self.min_steps)
        fin = np.nonzero(done | timeout)[0]
        self.release(fin)
        return done, timeout, new
