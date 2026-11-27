"""Live counterfactual branching from the CURRENT simulator state (privileged, sim-only).

Shared by the greedy-foresight baseline, the oracle-switching upper bound and the
error decomposition. It restores a live env snapshot (+ perception state) into a
separate *branch* ``SimBackend`` and runs each offered option exactly the way the
data engine labels stored states (``cove.data.branch.Brancher``), so the oracle's
Q-hat is the training-label definition (``cove.data.label.q_value``).

Compute cost per evaluation (reported in ``Foresight.stats``):
    env-steps ~= n_options * rollouts * (chunk_len <= horizon_steps [+ follow_up_horizon])
e.g. greedy foresight with 28 options x 2 rollouts x 60 steps ~= 3.4k env-steps per Arbiter
tick, i.e. at 8.3 Hz ~28k simulated env-steps per second of robot time. This is only
possible because the simulator can be snapshotted; it is NOT a deployable controller.

Integration note: this uses ``Brancher._run_units`` / ``Brancher._result`` (private) to stay
bit-identical with the label pipeline; a public ``branch_snapshot`` API in cove/data would
remove that coupling (see the eval worker report).
"""
from __future__ import annotations

import dataclasses
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from cove.core.types import ESCALATE_SKILL, BranchResult, SimBackend, Snapshot, StateRecord
from cove.data.branch import Brancher, _Job, branch_key
from cove.data.config import DataConfig
from cove.data.label import no_option_value, q_value
from cove.skills.library import SkillLibrary

Step = tuple[str, dict[str, Any]]


def capped_library(lib: SkillLibrary, horizon: int) -> SkillLibrary:
    """Same factories, cards with ``max_steps <= horizon`` (greedy foresight's short look-ahead)."""
    out = SkillLibrary()
    for c in lib.cards():
        out.admit(dataclasses.replace(c, max_steps=min(c.max_steps, int(horizon))),
                  (lambda n=c.name: lib.make(n)))
    out.version = lib.version
    return out


@dataclass
class ForesightConfig:
    rollouts: int = 2
    horizon_steps: int | None = None  # cap on the chunk length (None: card.max_steps)
    follow_up_horizon: int = 0  # greedy scripted continuation after the chunk (oracle: ~150)
    action_noise_std: float = 0.05
    dynamics_noise: float = 0.05
    min_chunk_steps: int = 6
    score: str = "qhat"  # qhat (label formula) | success (chunk done_when rate)


@dataclass
class ForesightStats:
    calls: int = 0
    options: int = 0
    env_steps: int = 0
    seconds: float = 0.0
    batches: int = 0

    def as_dict(self) -> dict[str, float]:
        c = max(self.calls, 1)
        return {"calls": self.calls, "options_per_call": self.options / c, "env_steps": self.env_steps,
                "env_steps_per_call": self.env_steps / c, "seconds": self.seconds,
                "seconds_per_call": self.seconds / c, "batches": self.batches,
                "env_steps_per_s": self.env_steps / max(self.seconds, 1e-9)}


class Foresight:
    """Branch (skill, params) options from a live snapshot. PRIVILEGED (uses the simulator)."""

    privileged = True

    def __init__(self, branch_sim: SimBackend, library: SkillLibrary, data_cfg: DataConfig,
                 cfg: ForesightConfig | None = None, seed: int = 0):
        self.cfg = cfg or ForesightConfig()
        c = self.cfg
        lib = capped_library(library, c.horizon_steps) if c.horizon_steps else library
        self.lib = lib
        bc = dataclasses.replace(data_cfg.branch, rollouts=c.rollouts, follow_up_horizon=c.follow_up_horizon,
                                 action_noise_std=c.action_noise_std, dynamics_noise=c.dynamics_noise,
                                 min_chunk_steps=c.min_chunk_steps)
        self.data_cfg = dataclasses.replace(data_cfg, branch=bc)
        self._tmp = tempfile.TemporaryDirectory(prefix="cove_foresight_")  # Brancher needs a root; nothing is written
        self.br = Brancher(branch_sim, lib, self.data_cfg, self._tmp.name, log=lambda s: None)
        self.sim = branch_sim
        self.seed = seed
        self.stats = ForesightStats()
        self._n = 0

    def evaluate(self, snap: Snapshot, perception_state: dict[str, np.ndarray] | None, task: str,
                 options: Sequence[Step], subgoal_checkpoint: str = "", tag: str = "") -> list[BranchResult | None]:
        """One BranchResult per option (None for escalate_replan / unknown skills)."""
        return self.evaluate_many([(snap, perception_state, task, options, subgoal_checkpoint, tag)])[0]

    def evaluate_many(self, requests: Sequence[tuple]) -> list[list[BranchResult | None]]:
        """Batched ``evaluate`` over several live states (e.g. all envs of an eval batch at one tick):
        rollouts of every (state, option) are packed together into the branch sim's envs.
        Each request: (snap, perception_state, task, options, subgoal_checkpoint, tag)."""
        t0 = time.perf_counter()
        all_jobs: list[list[_Job | None]] = []
        n_opt = 0
        for snap, perception_state, task, options, subgoal_checkpoint, tag in requests:
            self._n += 1
            rec = StateRecord(state_id=f"live{self.seed}_{self._n}_{tag}", episode_id="live", step=int(snap.step),
                              scene=snap.scene, goal="", subgoal="", snapshot_path="", frames_path="",
                              current_skill=None, current_params=None, source="on_policy", split="test")
            meta = {"task": task, "subgoal_checkpoint": subgoal_checkpoint}
            ctx = self.br.ctx(task)
            jobs: list[_Job | None] = []
            for s, p in options:
                if s == ESCALATE_SKILL or s not in self.lib:
                    jobs.append(None)
                    continue
                v = self.lib.card(s).version
                jobs.append(_Job(rec, meta, snap, perception_state, ctx, s, dict(p), v, branch_key(s, v, p),
                                 self.cfg.rollouts))
            all_jobs.append(jobs)
            n_opt += len(options)
        units = [(j, r) for jobs in all_jobs for j in jobs if j is not None for r in range(j.n)]
        B = self.sim.num_envs
        steps = 0
        for i in range(0, len(units), B):
            steps += self.br._run_units(units[i:i + B])
        out = [[self.br._result(j) if j is not None else None for j in jobs] for jobs in all_jobs]
        self.stats.calls += len(requests)
        self.stats.options += n_opt
        self.stats.env_steps += int(steps)
        self.stats.seconds += time.perf_counter() - t0
        self.stats.batches += 1
        return out

    def scores(self, results: Sequence[BranchResult | None], skills: Sequence[str]) -> tuple[np.ndarray, float]:
        """(q (K,), no_option) from branch results; escalate_replan gets q = no_option."""
        lc = self.data_cfg.label
        q = np.zeros(len(results), np.float32)
        for k, br in enumerate(results):
            if br is None:
                continue
            q[k] = float(np.mean(br.success)) if self.cfg.score == "success" else q_value(br, lc)
        no = no_option_value(q, list(skills), lc)
        for k, s in enumerate(skills):
            if s == ESCALATE_SKILL:
                q[k] = no
        return q, float(no)


@dataclass
class ForesightCache:
    """Re-evaluate only every ``every_ticks`` ticks or when the option set changes."""

    every_ticks: int = 1
    tick: int = -10**9
    key: Any = None
    value: Any = None
    hits: int = field(default=0)

    def get(self, tick: int, key: Any):
        if self.value is not None and key == self.key and tick - self.tick < self.every_ticks:
            self.hits += 1
            return self.value
        return None

    def put(self, tick: int, key: Any, value: Any) -> None:
        self.tick, self.key, self.value = tick, key, value
