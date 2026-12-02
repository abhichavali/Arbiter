"""One skill (or a set of skills, goal-conditioned) as a vectorized RL task over a ``SimBackend``.

Observation groups (torch, on ``device``):
- ``teacher``: features from privileged ``SimState`` (teacher actor input)
- ``student``: stack of the last ``history`` feature frames from noisy perception
  (``TorchPerception``: noise, drifting bias, latency, dropped readings, outliers)
- ``critic``: teacher features (asymmetric critic; privileged is fine for the critic)

Skill-specific inputs come from one ``cove.skills.spec.SkillSpec`` per skill and nothing else: success
predicate (termination + success bonus), reward terms (``rewards.compile_reward``), terminate predicates +
timeout, the init-sampler mix (case weights, fresh-reset probability). Without explicit ``specs`` each card is
wrapped as its seed spec (legacy shaping: identical rewards to the previous per-skill ``potential``).

Resets restore start snapshots from a ``StartBank`` (other skills' terminal, interrupted and
disturbed states, all with the backend's dynamics randomization baked into the snapshot) or,
for precondition-free cases, fresh randomized resets.

Performance: ``SimBackend`` is numpy. When the backend has ``state_torch()`` / ``step_torch(a)``
/ ``restore_many(snaps, groups)`` (IsaacSim does), the env uses them: actions and observations
stay on the device, resets are one batched sim write. The shaped reward and the done_when
predicate still run in numpy on one GPU->CPU copy of the state per step (port predicates to
torch if the probe shows that copy matters).
"""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
import torch

from cove.core.predicates import format_template
from cove.core.types import ACTION_DIM, SimBackend, SimState, SkillCard
from cove.envs.perception import PerceptionConfig
from cove.skills.rl.bank import StartBank
from cove.skills.static_check import geometry_record
from cove.skills.rl.features import ObsSpec, SlotCtx, build_features, state_to_torch
from cove.skills.rl.noise import TorchPerception
from cove.skills.rl.rewards import CompiledReward, RewardConfig, compile_reward, success


def slot_indices(card: SkillCard, params: dict[str, Any], names: Sequence[str]) -> tuple[int, int, float]:
    """(obj index, dest index or -1, float param) for a card + params."""
    objs = [p for p in card.params if p.type == "object"]
    floats = [p for p in card.params if p.type == "float"]
    oi = names.index(params[objs[0].name]) if objs else 0
    di = names.index(params[objs[1].name]) if len(objs) > 1 else -1
    fp = 0.0
    if floats:
        f = floats[0]
        fp = float(params.get(f.name, 0.5 * (f.lo + f.hi)))
    return oi, di, fp


from dataclasses import dataclass


@dataclass
class RobustConfig:
    """Recipe-wide robustness (docs/SKILL_RL_RECIPE_ENV3.md). Defaults = off (the env-1 recipe)."""

    max_delay: int = 0  # actions delayed by U{0..max_delay} control steps, sampled per episode
    perturb_prob: float = 0.0  # per env and step: push the skill's object or bump the end effector (50/50)
    push_mag: tuple[float, float] = (0.35, 0.8)  # x 6 cm (IsaacSim push)
    bump_mag: tuple[float, float] = (0.35, 0.65)  # x 3 cm (IsaacSim ee_bump)

    # EVAL-only corrections (boss 2026-11-30, docs/SKILL_RL_RECIPE_ENV3.md "correction"): every perturbed eval
    # episode gets >= 1 perturbation while the skill is active, and success must survive a settle window
    forced_perturb: bool = False  # one extra perturbation at a random step inside the skill's typical duration
    settle_steps: int = 0  # success counts only if the predicate still holds after this many idle steps
    # SECONDARY eval variant eval_v3_noslip (boss 2026-12-02; never the official score): no scripted slip. A push
    # drawn while the skill's object is held becomes an EE bump (magnitude from bump_mag); EE bumps never start the
    # backend's slip; pushes on a non-held object are unchanged. Off by default.
    noslip: bool = False

    @classmethod
    def recipe_env3(cls) -> "RobustConfig":  # TRAINING (settle window added 2026-12-01, boss decision)
        return cls(max_delay=2, perturb_prob=1.0 / 150.0, settle_steps=25)

    @classmethod
    def eval_nominal_env3(cls) -> "RobustConfig":
        return cls(settle_steps=25)

    @classmethod
    def eval_perturbed_env3(cls) -> "RobustConfig":
        return cls(max_delay=2, perturb_prob=1.0 / 150.0, forced_perturb=True, settle_steps=25)

    @classmethod
    def eval_perturbed_noslip(cls) -> "RobustConfig":  # secondary variant eval_v3_noslip (see ``noslip``)
        return cls(max_delay=2, perturb_prob=1.0 / 150.0, forced_perturb=True, settle_steps=25, noslip=True)


class SkillRLEnv:
    def __init__(self, sim: SimBackend, cards: dict[str, SkillCard], bank: StartBank, spec: ObsSpec,
                 device: str = "cpu", history: int = 8, perception: PerceptionConfig | None = None,
                 reward: RewardConfig | None = None, seed: int = 0, reset_prob: float = 0.3,
                 noise_scale: float = 1.0, max_restores_per_step: int | None = None,
                 specs: dict[str, Any] | None = None, robust: "RobustConfig | None" = None):
        from cove.skills.spec import default_reward, seed_spec

        self.rcfg = reward or RewardConfig()
        explicit = specs is not None
        specs = dict(specs or {})
        for s in spec.skills:
            if s not in specs:
                c = cards[s]
                specs[s] = seed_spec(c, reward=default_reward(c, self.rcfg.success_bonus, self.rcfg.step_cost,
                                                              self.rcfg.action_cost))
        self.skill_specs = specs
        cards = {**cards, **{s: specs[s].to_card() for s in spec.skills}}
        self.sim, self.cards, self.bank, self.spec = sim, cards, bank, spec
        self.device, self.history = device, history
        self.num_envs = B = sim.num_envs
        self.num_actions = ACTION_DIM
        self.rng = np.random.default_rng(seed)
        self.reset_prob = reset_prob
        self.reset_p = np.array([specs[s].init_sampler.reset_prob if explicit else reset_prob for s in spec.skills])
        self.rewards: list[CompiledReward] = [compile_reward(specs[s].reward, specs[s].object_params(),
                                                             specs[s].float_params()) for s in spec.skills]
        self.max_restores = max_restores_per_step  # Isaac: each restore call is a sim write; cap distinct snapshots
        self.scene = sim.scene_info()
        self.names = list(self.scene.names)
        self.sizes_t = torch.tensor(spec.sizes, dtype=torch.float32, device=device)
        self.noise = TorchPerception(B, len(self.names), perception, device=device, seed=seed, scale=noise_scale)
        # recipe-wide robustness (docs/SKILL_RL_RECIPE_ENV3.md); default off = previous behaviour
        self.robust = robust or RobustConfig()
        self._abuf = torch.zeros(self.robust.max_delay + 1, B, ACTION_DIM, device=device)  # [0] = newest
        self._delay = np.zeros(B, np.int64)
        self.n_perturb = 0
        self._np_ep = np.zeros(B, np.int64)  # perturbations this episode
        self._np_push = np.zeros(B, np.int64)  # of which pushes (per-episode diagnosis log only)
        self._np_bump = np.zeros(B, np.int64)  # of which EE bumps
        self._np_repl = np.zeros(B, np.int64)  # eval_v3_noslip: pushes on the held object replaced by EE bumps
        self._held_hit = np.zeros(B, bool)  # a perturbation hit while the skill's object was held
        self._forced_at = np.full(B, -1, np.int64)
        self._settle = np.full(B, -1, np.int64)  # >= 0: settling (idle) steps left
        usable = [i for i, c in enumerate(bank.cases) if c.skill in spec.skills and
                  (len(bank.snaps[i]) > 0 or self._fresh_ok(c))]
        if not usable:
            raise ValueError(f"no usable start cases for skills {spec.skills}")
        self.case_ids = np.array(usable)
        bw = list(getattr(bank, "weights", None) or [])
        w = np.array([bw[i] if i < len(bw) else 1.0 for i in usable], float)
        self.case_p = (w / w.sum()) if (len(w) and w.sum() > 0 and not np.allclose(w, w[0])) else None
        self.max_steps = np.array([cards[s].max_steps for s in spec.skills])
        self.max_episode_length = int(self.max_steps.max()) + int(self.robust.settle_steps)
        self.episode_length_buf = torch.zeros(B, dtype=torch.long, device=device)
        self.cfg: dict[str, Any] = {}
        # per-env task context (numpy for rewards, torch for obs)
        self.case = np.zeros(B, np.int64)
        self.skill_i = np.zeros(B, np.int64)
        self.obj = np.zeros(B, np.int64)
        self.dest = np.full(B, -1, np.int64)
        self.param = np.zeros(B)
        self.done_when: list[str] = [""] * B
        self.failure: list[tuple[str, ...]] = [()] * B
        self.oidx = np.zeros((B, 4), np.int64)  # object indices of the skill's object params (in order)
        self.fval = np.zeros((B, 4))  # values of the skill's float params (in order)
        self.gates: list[dict[str, str]] = [{} for _ in range(B)]  # gate template -> grounded expr
        self.T = np.ones(B, np.int64)
        self.prev_a = torch.zeros(B, ACTION_DIM, device=device)
        self.hist = torch.zeros(B, history, spec.dim, device=device)
        self.phi = np.zeros(B)
        self.timing: dict[str, float] = defaultdict(float)
        self.ep_stats: dict[str, list[float]] = defaultdict(list)
        self.ep_log: list[dict] | None = None  # per-episode records (diagnosis only; None = off, no effect)
        self._st: SimState | None = None
        self._stt: dict[str, torch.Tensor] | None = None
        self.reset_envs(np.arange(B))

    @staticmethod
    def _fresh_ok(case) -> bool:
        return not case.prefix and case.disturb is None

    # ---------------------------------------------------------------- resets
    def reset_envs(self, ids: np.ndarray) -> None:
        if not len(ids):
            return
        t0 = time.perf_counter()
        ids = np.asarray(ids, np.int64)
        cases = (self.case_ids[self.rng.integers(len(self.case_ids), size=len(ids))] if self.case_p is None else
                 self.case_ids[self.rng.choice(len(self.case_ids), size=len(ids), p=self.case_p)])
        fresh = np.array([self._fresh_ok(self.bank.cases[c]) and
                          (len(self.bank.snaps[c]) == 0 or
                           self.rng.random() < self.reset_p[self.spec.skills.index(self.bank.cases[c].skill)])
                          for c in cases])
        if fresh.any():
            self.sim.reset(list(self.rng.integers(0, 2**31 - 1, size=int(fresh.sum()))), env_ids=list(ids[fresh]))
        groups: dict[int, list[int]] = defaultdict(list)
        for e, c, f in zip(ids, cases, fresh):
            if not f:
                k = int(self.rng.integers(len(self.bank.snaps[c])))
                groups[(int(c), k)].append(int(e))
        if self.max_restores is not None and len(groups) > self.max_restores:
            keys = list(groups)
            keep = [keys[i] for i in self.rng.choice(len(keys), self.max_restores, replace=False)]
            merged: dict = {k: list(groups[k]) for k in keep}
            for k in keys:
                if k not in merged:  # reassign to a kept snapshot (case changes accordingly)
                    tgt = keep[int(self.rng.integers(len(keep)))]
                    merged[tgt] += groups[k]
                    for e in groups[k]:
                        cases[np.nonzero(ids == e)[0][0]] = tgt[0]
            groups = merged
        if groups and hasattr(self.sim, "restore_many"):  # Isaac: one batched write for all groups
            keys = list(groups)
            self.sim.restore_many([self.bank.snaps[c][k] for c, k in keys], [groups[k] for k in keys])
        else:
            for (c, k), es in groups.items():  # one restore call per distinct snapshot
                self.sim.restore(self.bank.snaps[c][k], es)
        for e, c in zip(ids, cases):
            case = self.bank.cases[c]
            card = self.cards[case.skill]
            self.case[e] = c
            self.skill_i[e] = self.spec.skills.index(case.skill)
            self.obj[e], self.dest[e], self.param[e] = slot_indices(card, case.params, self.names)
            sp = self.skill_specs[case.skill]
            cp = {**{k: v for k, v in getattr(sp, "param_defaults", {}).items()}, **case.params}  # defaults fill gaps
            self.done_when[e] = format_template(sp.success, cp)
            self.failure[e] = tuple(format_template(f, cp) for f in sp.terminate.failure)
            self.T[e] = sp.max_steps
            for k, pn in enumerate(sp.object_params()[:4]):
                self.oidx[e, k] = self.names.index(case.params[pn])
            for k, p in enumerate([p for p in sp.params if p.type == "float"][:4]):
                self.fval[e, k] = float(case.params.get(p.name, sp.param_defaults.get(
                    p.name, 0.5 * (p.lo + p.hi) if p.lo is not None and p.hi is not None else 0.0)))
            self.gates[e] = {t.gate: format_template(t.gate, cp) for t in sp.reward if t.gate}
        tid = torch.as_tensor(ids, device=self.device)
        if hasattr(self, "_abuf"):
            self._abuf[:, tid] = 0.0
            self._delay[ids] = self.rng.integers(0, self.robust.max_delay + 1, size=len(ids))
            self._np_ep[ids] = 0
            self._np_push[ids] = 0
            self._np_bump[ids] = 0
            self._np_repl[ids] = 0
            self._held_hit[ids] = False
            self._settle[ids] = -1
            if self.robust.forced_perturb:
                for e in ids:
                    sp = self.skill_specs[self.spec.skills[self.skill_i[e]]] if hasattr(self, "skill_i") else None
                    hi = int(min(self.T[e] - 1, max(6, (sp.duration_s[1] if sp else 2.0) * 50)))
                    self._forced_at[e] = int(self.rng.integers(3, max(hi, 4)))
        self.episode_length_buf[tid] = 0
        self.prev_a[tid] = 0.0
        self.noise.reset(tid)
        self._fresh_hist = getattr(self, "_fresh_hist", np.zeros(self.num_envs, bool))
        self._fresh_hist[ids] = True
        self.timing["reset"] += time.perf_counter() - t0
        st, self._stt = self._read_state()
        self._st = st
        self.phi[ids] = self._potential(st, ids)

    def _potential(self, st: SimState, ids: np.ndarray) -> np.ndarray:
        """Spec reward potential (phi) per env, skill by skill."""
        out = np.zeros(len(ids))
        for si, name in enumerate(self.spec.skills):
            m = self.skill_i[ids] == si
            if m.any():
                e = ids[m]
                sub = st.select(e)
                gates = {}
                for g in {t.gate for t in self.rewards[si].potential if t.gate}:
                    gates[g] = success([self.gates[k].get(g, "false") for k in e], sub, self.scene)
                out[m] = self.rewards[si].phi(sub, self.scene, self.oidx[e], self.fval[e], gates)
        return out

    def _failed(self, st: SimState) -> np.ndarray:
        out = np.zeros(self.num_envs, bool)
        if not any(self.failure):
            return out
        k = max(len(f) for f in self.failure)
        for j in range(k):
            out |= success([f[j] if j < len(f) else "false" for f in self.failure], st, self.scene)
        return out

    # ---------------------------------------------------------------- obs
    def _ctx(self) -> SlotCtx:
        d = self.device
        return SlotCtx(torch.as_tensor(self.skill_i, device=d), torch.as_tensor(self.obj, device=d),
                       torch.as_tensor(self.dest, device=d), torch.as_tensor(self.param, dtype=torch.float32, device=d),
                       self.episode_length_buf.float() / torch.as_tensor(self.T, dtype=torch.float32, device=d),
                       self.prev_a)

    def _read_state(self) -> tuple[SimState, dict[str, torch.Tensor] | None]:
        """(numpy SimState for rewards/predicates, torch dict for obs or None). With
        ``state_torch`` the obs path stays on the device; the numpy copy is made from it once."""
        if hasattr(self.sim, "state_torch"):
            stt = self.sim.state_torch()
            np_ = lambda x: x.detach().cpu().numpy()  # noqa: E731
            st = SimState(**{k: (np_(stt[k]).astype(np.float64) if k != "step" else np_(stt[k]))
                             for k in SimState.__dataclass_fields__})
            stt = {k: (v.to(self.device, torch.float32) if k != "obj_valid" else v.to(self.device))
                   for k, v in stt.items() if k in ("ee_pos", "ee_quat", "gripper_width", "obj_pos", "obj_quat",
                                                    "obj_valid")}
            return st, stt
        return self.sim.state(), None

    def _observe(self, st: SimState, stt: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        t0 = time.perf_counter()
        stt = stt if stt is not None else state_to_torch(st, self.device)
        ctx = self._ctx()
        teacher = build_features(stt, ctx, self.spec, self.sizes_t)
        noisy = build_features(self.noise.observe(stt), ctx, self.spec, self.sizes_t)
        fh = torch.as_tensor(self._fresh_hist, device=self.device)
        self.hist = torch.roll(self.hist, -1, dims=1)
        self.hist[:, -1] = noisy
        if fh.any():
            self.hist[fh] = noisy[fh][:, None].expand(-1, self.history, -1)
            self._fresh_hist[:] = False
        self.timing["obs"] += time.perf_counter() - t0
        return {"teacher": teacher, "student": self.hist.reshape(self.num_envs, -1), "critic": teacher,
                "student_frame": noisy}

    def get_observations(self) -> dict[str, torch.Tensor]:
        if self._st is None:
            self._st, self._stt = self._read_state()
        return self._observe(self._st, self._stt)

    # ---------------------------------------------------------------- step
    def step(self, actions: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict]:
        t0 = time.perf_counter()
        a = actions.detach().clamp(-1.0, 1.0)
        a_np = a.cpu().numpy().astype(np.float64)
        a_exec = a
        if self.robust.max_delay > 0:  # action delay jitter: each env executes its action from d steps ago
            self._abuf = torch.roll(self._abuf, 1, dims=0)
            self._abuf[0] = a
            d = torch.as_tensor(self._delay, device=self.device)
            a_exec = self._abuf[d, torch.arange(self.num_envs, device=self.device)]
        # settle window: the POLICY keeps acting (deployment-faithful: in the Arbiter loop a finished skill keeps
        # running until the Switcher changes it, switching.done_keeps_current = true); train and eval identical
        if self.robust.perturb_prob > 0 or self.robust.forced_perturb:
            self._perturb()
        if hasattr(self.sim, "step_torch"):
            self.sim.step_torch(a_exec)
        else:
            self.sim.step(a_exec.cpu().numpy().astype(np.float64))
        t1 = time.perf_counter()
        st, stt = self._read_state()
        t2 = time.perf_counter()
        self.timing["sim_step"] += t1 - t0
        self.timing["sim_state"] += t2 - t1
        ids = np.arange(self.num_envs)
        phi = self._potential(st, ids)
        ok = success(self.done_when, st, self.scene)
        failed = self._failed(st) & ~ok
        t_np_pre = self.episode_length_buf.cpu().numpy() + 1
        ok, failed, timeout, done = self._settle_logic(ok, failed, t_np_pre)
        a2 = (a_np ** 2).sum(-1)
        step_r = np.zeros(self.num_envs)
        for si in range(len(self.spec.skills)):
            m = self.skill_i == si
            if m.any():
                step_r[m] = self.rewards[si].step_reward(ok[m], failed[m], a2[m])
        r = self.rcfg.shaping * (phi - self.phi) + step_r
        self.phi = phi
        self.episode_length_buf += 1
        t_np = self.episode_length_buf.cpu().numpy()
        self.timing["reward"] += time.perf_counter() - t2
        self.prev_a = a.clone()
        extras: dict[str, Any] = {"time_outs": torch.as_tensor(timeout, device=self.device),
                                  "success": torch.as_tensor(ok, device=self.device),
                                  "failed": torch.as_tensor(failed, device=self.device), "log": {}}
        d_ids = np.nonzero(done)[0]
        if len(d_ids):
            for e in d_ids:
                sk = self.spec.skills[self.skill_i[e]]
                self.ep_stats[f"success/{sk}"].append(float(ok[e]))
                self.ep_stats[f"length/{sk}"].append(float(t_np[e]))
                self.ep_stats[f"failed/{sk}"].append(float(failed[e]))
                if self.robust.perturb_prob > 0 or self.robust.forced_perturb:
                    self.ep_stats[f"perturbations/{sk}"].append(float(self._np_ep[e]))
                    self.ep_stats[f"fail_released/{sk}"].append(float((not ok[e]) and self._held_hit[e]))
                if self.ep_log is not None:
                    o = self.names[int(self.obj[e])]
                    sub = st.subset([int(e)]) if hasattr(st, "subset") else None
                    def _q(expr, _sub=sub, _e=int(e)):
                        try:
                            if _sub is not None:
                                return bool(success([expr], _sub, self.scene)[0])
                            return bool(success([expr] * self.num_envs, st, self.scene)[_e])
                        except Exception:  # noqa: BLE001
                            return None
                    case = self.bank.cases[int(self.case[e])]
                    self.ep_log.append({
                        "skill": sk, "ok": bool(ok[e]), "failed": bool(failed[e]), "timeout": bool(timeout[e]),
                        "length": int(t_np[e]), "n_perturb": int(self._np_ep[e]) if hasattr(self, "_np_ep") else 0,
                        "n_push": int(self._np_push[e]) if hasattr(self, "_np_push") else 0,
                        "n_bump": int(self._np_bump[e]) if hasattr(self, "_np_bump") else 0,
                        "n_push_on_held_replaced": int(self._np_repl[e]) if hasattr(self, "_np_repl") else 0,
                        "delay": int(self._delay[e]) if hasattr(self, "_delay") else 0,
                        "held_hit": bool(self._held_hit[e]) if hasattr(self, "_held_hit") else False,
                        "case": int(self.case[e]), "case_disturb": getattr(case.disturb, "kind", None),
                        "end_holding": _q(f"holding({o})"), "end_tipped": _q(f"tipped({o})"),
                        "end_present": _q(f"present({o})"),
                        "failure_fired": [f for f in self.failure[e] if _q(f)] if failed[e] else [],
                        # positions (boss 2026-12-02: kept in every eval's episode records)
                        **geometry_record(st, self.scene, int(e), o,
                                          self.names[int(self.dest[e])] if self.dest[e] >= 0 else None)})
            self.reset_envs(d_ids)
            st, stt = self._st, self._stt
        self._st, self._stt = st, stt
        obs = self._observe(st, stt)
        return (obs, torch.as_tensor(r, dtype=torch.float32, device=self.device),
                torch.as_tensor(done, device=self.device), extras)

    def _settle_logic(self, ok: np.ndarray, failed: np.ndarray, t_np: np.ndarray):
        """(ok, failed, timeout, done) after the forced-perturbation rule and the settle window
        (docs/SKILL_RL_RECIPE_ENV3.md). Success = the predicate holds at the END of a ``settle_steps`` window that
        starts when it first holds (the policy keeps acting); it is the step on which the success bonus is paid.
        Episodes that fail or time out before any perturbation are failures like any other (counted, not dropped)."""
        if self.robust.forced_perturb:  # >= 1 perturbation while the skill is active: if it would finish
            # unperturbed, perturb it now and let it continue (it must re-achieve its end state)
            unp = ok & (self._settle < 0) & (self._np_ep == 0)
            if unp.any():
                self._force_now = unp
                self._perturb()
                self._force_now = None
                ok = ok & ~unp
        if self.robust.settle_steps <= 0:
            timeout = (t_np >= self.T) & ~ok & ~failed
            return ok, failed, timeout, ok | timeout | failed
        start = ok & (self._settle < 0)
        self._settle[start] = self.robust.settle_steps
        cont = self._settle > 0
        self._settle[cont] -= 1
        fin = self._settle == 0
        ok = fin & ok
        settling_now = self._settle > 0
        failed = failed & ~settling_now & ~fin
        # the window may run past the skill's timeout by at most settle_steps
        timeout = (t_np >= self.T + self.robust.settle_steps) & ~ok & ~failed & ~fin | \
                  ((t_np >= self.T) & ~settling_now & ~ok & ~failed & ~fin)
        return ok, failed, timeout, ok | timeout | failed | (fin & ~ok)

    def _perturb(self) -> None:
        """Mid-skill perturbations: with probability ``perturb_prob`` per env and step, push the skill's object
        or bump the end effector (backend ``disturb``; the same events the evaluation disturbances use)."""
        from cove.core.types import Disturbance

        m = self.rng.random(self.num_envs) < self.robust.perturb_prob
        if self.robust.forced_perturb:
            m |= self.episode_length_buf.cpu().numpy() == self._forced_at
        if getattr(self, "_force_now", None) is not None:
            m = np.asarray(self._force_now, bool).copy()
        m &= self._settle < 0  # never during the settle window
        hit = np.nonzero(m)[0]
        if not len(hit):
            return
        st = self._st if self._st is not None else self.sim.state()
        held = success([f"holding({self.names[int(self.obj[e])]})" for e in range(self.num_envs)], st, self.scene)
        kinds = self.rng.random(len(hit)) < 0.5
        noslip = bool(getattr(self.robust, "noslip", False))
        if noslip:
            self.sim.no_bump_slip = True  # backend: EE bumps never start a slip (reset below)
        for e, push in zip(hit, kinds):
            if push and noslip and bool(held[e]):  # eval_v3_noslip: a push on the held object becomes an EE bump
                push = False
                self._np_repl[e] += 1
            if push:
                mag = float(self.rng.uniform(*self.robust.push_mag))
                d = Disturbance("push", self.names[int(self.obj[e])], mag)
            else:
                d = Disturbance("ee_bump", None, float(self.rng.uniform(*self.robust.bump_mag)))
            self.sim.disturb(d, [int(e)])
            self._np_ep[e] += 1
            if push:
                self._np_push[e] += 1
            else:
                self._np_bump[e] += 1
            self._held_hit[e] |= bool(held[e])
        self.n_perturb += len(hit)
        if noslip:
            self.sim.no_bump_slip = False

    def pop_stats(self) -> dict[str, float]:
        out = {k: float(np.mean(v)) for k, v in self.ep_stats.items() if v}
        out.update({f"time/{k}": v for k, v in self.timing.items()})
        self.ep_stats.clear()
        self.timing.clear()
        return out


class RslRlVecEnv:
    """Adapter to ``rsl_rl.env.VecEnv`` (rsl-rl-lib==3.1.2, pinned by Isaac Lab v2.3.2):
    observations as a ``tensordict.TensorDict`` of groups, ``step -> (obs, rew, dones, extras)``
    with ``extras["time_outs"]`` for truncations; auto-resets (the runner never calls reset).
    Use ``obs_groups={"policy": ["teacher"], "critic": ["critic"]}`` for PPO and
    ``{"policy": ["student"], "teacher": ["teacher"]}`` for rsl_rl's ``DistillationRunner``."""

    def __init__(self, env: SkillRLEnv):
        from rsl_rl.env import VecEnv  # noqa: F401  (import check; rsl_rl is remote-only)
        self.env = env
        self.num_envs, self.num_actions = env.num_envs, env.num_actions
        self.max_episode_length = env.max_episode_length
        self.device = env.device
        self.cfg = {}

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, v: torch.Tensor) -> None:  # init_at_random_ep_len writes this
        self.env.episode_length_buf = v.to(self.env.episode_length_buf.device).long()

    def _td(self, obs: dict[str, torch.Tensor]):
        from tensordict import TensorDict
        return TensorDict({k: v for k, v in obs.items() if k != "student_frame"}, batch_size=[self.num_envs])

    def get_observations(self):
        return self._td(self.env.get_observations())

    def step(self, actions: torch.Tensor):
        obs, r, d, ex = self.env.step(actions)
        ex["log"] = {f"/{k}": v for k, v in self.env.pop_stats().items()} if self.env.ep_stats else {}
        return self._td(obs), r, d.long(), ex
