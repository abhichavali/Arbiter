"""Arbiter-compatible baseline controllers (README "Baselines").

All implement ``decide(ArbiterInput) -> ArbiterOutput``. PRIVILEGED ones additionally
expose ``privileged = True`` and ``bind(PrivilegedContext)``: the eval loop calls
``bind`` right before ``decide`` with the live simulator handle. Their results are
always labeled ``privileged`` in result JSONs. Non-privileged controllers never get
``bind`` and only ever see ``ArbiterInput`` (frames + text), which the loop checks with
``cove.eval.guard.assert_non_privileged``.

- :class:`GreedyForesightArbiter` (PRIVILEGED, sim-only): every tick, branch every offered
  option from the current snapshot for a short horizon (``horizon_steps``, ``rollouts``) and
  score it; the loop runs it with ``switching="direct"`` (argmax, no hysteresis). Compute:
  K x rollouts x horizon env-steps per tick (see cove/eval/foresight.py). Kill-test baseline.
- :class:`OracleSwitchingArbiter` (PRIVILEGED): full branching Q-hat (label definition:
  chunk + greedy follow-up, ``data.label.q_value``) -> Switcher. Upper bound.
- :class:`VLMOnly1HzArbiter`: no Layer 2. A chooser (the planner VLM, or a mock) picks one
  option per refresh (~1 Hz of sim time) and the loop commits to it until the next refresh.
- :class:`RandomArbiter`: uniform random q (sanity floor).
- :class:`ScriptChooser`: mock VLM-only chooser (open-loop: next scripted plan step per refresh).
- :class:`SonnetChooser`: the planner model picks an option ID (paid API, budget ledger).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from cove.core.types import ESCALATE_SKILL, SAFE_SKILL, ArbiterInput, ArbiterOutput, Option, SimBackend
from cove.data.tasks import TaskContext, safe_check

from .foresight import Foresight, ForesightCache


@dataclass
class PrivilegedContext:
    """Live, privileged handle passed to privileged controllers only."""

    sim: SimBackend
    env_id: int
    task: str
    ctx: TaskContext
    tick: int
    step: int
    subgoal_checkpoint: str = ""
    perception: Any = None  # PerceptionModel (state is snapshotted with the sim)
    running: Option | None = None


def _option_key(options: Sequence[Option]) -> tuple:
    return tuple((o.skill, json.dumps(o.params, sort_keys=True, default=str)) for o in options)


class _ForesightArbiter:
    privileged = True
    name = "foresight"

    def __init__(self, foresight: Foresight, every_ticks: int = 1):
        self.fs = foresight
        self.cache = ForesightCache(every_ticks)
        self._pc: PrivilegedContext | None = None

    def bind(self, pc: PrivilegedContext) -> None:
        self._pc = pc

    def _request(self, x: ArbiterInput) -> tuple | None:
        """The branching request this decide() would issue (None on a cache hit)."""
        pc = self._pc
        key = (_option_key(x.options), pc.subgoal_checkpoint)
        if self.cache.value is not None and key == self.cache.key and pc.tick - self.cache.tick < self.cache.every_ticks:
            return None
        snap = pc.sim.snapshot(pc.env_id)
        perc = pc.perception.get_state(pc.env_id) if pc.perception is not None else None
        return (snap, perc, pc.task, [(o.skill, o.params) for o in x.options], pc.subgoal_checkpoint,
                f"e{pc.env_id}t{pc.step}")

    def _put(self, x: ArbiterInput, res) -> None:
        pc = self._pc
        key = (_option_key(x.options), pc.subgoal_checkpoint)
        self.cache.put(pc.tick, key, self.fs.scores(res, [o.skill for o in x.options]))

    def _q(self, x: ArbiterInput) -> tuple[np.ndarray, float]:
        pc = self._pc
        if pc is None:
            raise RuntimeError(f"{self.name}: privileged controller used without bind()")
        key = (_option_key(x.options), pc.subgoal_checkpoint)
        hit = self.cache.get(pc.tick, key)
        if hit is not None:
            return hit
        snap = pc.sim.snapshot(pc.env_id)
        perc = pc.perception.get_state(pc.env_id) if pc.perception is not None else None
        res = self.fs.evaluate(snap, perc, pc.task, [(o.skill, o.params) for o in x.options],
                               pc.subgoal_checkpoint, tag=f"e{pc.env_id}t{pc.step}")
        val = self.fs.scores(res, [o.skill for o in x.options])
        self.cache.put(pc.tick, key, val)
        return val

    def _goal(self) -> float:
        pc = self._pc
        if not pc.subgoal_checkpoint:
            return 0.0
        st = pc.sim.state().select([pc.env_id])
        return float(safe_check(pc.subgoal_checkpoint, st, pc.sim.scene_info())[0])

    def decide(self, x: ArbiterInput) -> ArbiterOutput:
        q, no = self._q(x)
        ids = [o.id for o in x.options]
        cur = ids.index(x.current_option_id) if x.current_option_id in ids else None
        if cur is None:
            ot = 1.0
        else:
            from cove.data.label import on_track_value  # same on_track definition as the training labels

            ot = on_track_value(np.asarray(q), [o.skill for o in x.options], cur, self.fs.data_cfg.label)
        return ArbiterOutput(ids, q, on_track=ot, goal_reached=self._goal(), no_option=no,
                             params={"fresh": True})

    def compute_stats(self) -> dict[str, Any]:
        return {**self.fs.stats.as_dict(), "cache_hits": self.cache.hits, "every_ticks": self.cache.every_ticks,
                "rollouts": self.fs.cfg.rollouts, "horizon_steps": self.fs.cfg.horizon_steps,
                "follow_up_horizon": self.fs.cfg.follow_up_horizon}


def prefetch_many(pairs: Sequence[tuple[Any, ArbiterInput]]) -> None:
    """Batch the branching of several bound foresight controllers (one env each) that share a Foresight:
    one ``evaluate_many`` call packs every env's (option x rollout) units into the branch sim together.
    Afterwards each controller's ``decide`` is a cache hit."""
    by_fs: dict[int, list[tuple[Any, ArbiterInput, tuple]]] = {}
    for arb, x in pairs:
        if getattr(arb, "fs", None) is None or getattr(arb, "_pc", None) is None:
            continue
        r = arb._request(x)
        if r is not None:
            by_fs.setdefault(id(arb.fs), []).append((arb, x, r))
    for items in by_fs.values():
        fs = items[0][0].fs
        outs = fs.evaluate_many([r for _, _, r in items]) if hasattr(fs, "evaluate_many") else \
            [fs.evaluate(*r) for _, _, r in items]
        for (arb, x, _), res in zip(items, outs):
            arb._put(x, res)


class GreedyForesightArbiter(_ForesightArbiter):
    """Kill-test baseline (PRIVILEGED, sim-only): short-horizon branching of every offered option
    from the live snapshot, pick the best. ``Foresight`` built with ``horizon_steps`` /
    ``rollouts`` / ``follow_up_horizon=0``. Run with ``switching="direct"``."""

    name = "greedy_foresight"

    def decide(self, x: ArbiterInput) -> ArbiterOutput:
        out = super().decide(x)
        q = np.asarray(out.q, np.float32).copy()
        for k, o in enumerate(x.options):  # a replan cannot be foreseen: never "pick" escalate
            if o.skill == ESCALATE_SKILL:
                q[k] = 0.0
        out.q = q
        # Myopia must not masquerade as "nothing fits": a 60-step look-ahead sees no progress for most long chunks,
        # so its no_option (label formula) would read ~1 and the Switcher would escalate/retreat constantly
        # (measured on Isaac val: 62 escalations per episode). Greedy never escalates and, when nothing looks
        # useful within its horizon, the running chunk stays on track (default continue).
        out.no_option = 0.0
        if q.max() <= 1e-6:
            out.on_track = 1.0
        # nothing looks useful within the horizon -> keep whatever is running (no restart loop)
        out.params = {"fresh": bool(q.max() > 0.0) or x.current_option_id is None}
        return out


class OracleSwitchingArbiter(_ForesightArbiter):
    """Upper bound (PRIVILEGED): q = full branching Q-hat of the current state (training-label
    definition), switching through the normal Switcher. ``label_fn(x) -> (q, on_track,
    goal_reached, no_option)`` may replace live branching (e.g. look-up of stored labels)."""

    name = "oracle_switching"

    def __init__(self, foresight: Foresight | None = None, every_ticks: int = 1,
                 label_fn: Callable[[ArbiterInput], tuple[np.ndarray, float, float, float]] | None = None):
        self.label_fn = label_fn
        if foresight is not None:
            super().__init__(foresight, every_ticks)
        else:
            self.fs, self.cache, self._pc = None, ForesightCache(every_ticks), None
        if foresight is None and label_fn is None:
            raise ValueError("OracleSwitchingArbiter needs a Foresight or a label_fn")

    def decide(self, x: ArbiterInput) -> ArbiterOutput:
        if self.label_fn is not None:
            q, ot, gr, no = self.label_fn(x)
            return ArbiterOutput([o.id for o in x.options], np.asarray(q, np.float32), ot, gr, no)
        return super().decide(x)

    def compute_stats(self) -> dict[str, Any]:
        return super().compute_stats() if self.fs is not None else {}


class RandomArbiter:
    """Uniform random q each tick (sanity floor). Seeded; not privileged."""

    privileged = False
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def decide(self, x: ArbiterInput) -> ArbiterOutput:
        q = self.rng.random(len(x.options)).astype(np.float32)
        for k, o in enumerate(x.options):
            if o.skill == ESCALATE_SKILL:
                q[k] = 0.0
        return ArbiterOutput([o.id for o in x.options], q, on_track=1.0, goal_reached=0.0, no_option=0.0,
                             params={"fresh": x.current_option_id is None})


# --------------------------------------------------------------------------
# VLM-only at 1 Hz
# --------------------------------------------------------------------------
class VLMOnly1HzArbiter:
    """No Layer 2: ``planner_choose(x) -> option_id`` is called once per refresh period of SIM
    time (``period_steps``, default 50 = 1 Hz) and the choice is committed (q one-hot,
    on_track 1, no fast reaction). Run with ``switching="direct"``: the loop starts the choice
    only on refresh ticks (``params["fresh"]``), otherwise it keeps (or idles after) the chunk."""

    privileged = False
    name = "vlm_only_1hz"

    def __init__(self, planner_choose: Callable[[ArbiterInput], str] | None = None, period_steps: int = 50,
                 period_ticks: int | None = None):
        if planner_choose is None:
            raise ValueError("VLMOnly1HzArbiter needs planner_choose")
        self.planner_choose, self.period_steps = planner_choose, int(period_steps)
        self.period_ticks = period_ticks  # legacy (tick-count) rate limit if given
        self._tick, self._held, self._last = 0, None, None
        self.calls = 0

    def _due(self, x: ArbiterInput) -> bool:
        if self._held is None or self._held not in [o.id for o in x.options]:
            return True
        if self.period_ticks is not None:
            return self._tick % self.period_ticks == 0
        st = x.frames[-1].step if x.frames else None
        step = int(np.asarray(st).reshape(-1)[0]) if st is not None else self._tick
        return self._last is None or step - self._last >= self.period_steps

    def decide(self, x: ArbiterInput) -> ArbiterOutput:
        fresh = self._due(x)
        if fresh:
            self._held = self.planner_choose(x)
            self.calls += 1
            st = x.frames[-1].step if x.frames else None
            self._last = int(np.asarray(st).reshape(-1)[0]) if st is not None else self._tick
        self._tick += 1
        ids = [o.id for o in x.options]
        q = np.zeros(len(ids), np.float32)
        if self._held in ids:
            q[ids.index(self._held)] = 1.0
        return ArbiterOutput(ids, q, on_track=1.0, goal_reached=0.0, no_option=0.0, params={"fresh": fresh})


class PlanChainArbiter:
    """No-recovery chain (env-3 Arbiter stage, boss 2026-12-02): runs the task's plan steps IN ORDER, open-loop,
    starting the next step as soon as the previous chunk has ended (finished or failed), never a recovery option.
    Sees only option text and whether a chunk is running. When a chunk ends it reports goal_reached (its own claim,
    like every controller: the planner refreshes and offers the next subgoal's options) and waits for the next plan
    step to be offered (at most ``wait_ticks``, then that step is skipped). Plan exhausted: retreat_and_hold once."""

    privileged = False
    name = "plan_chain"

    def __init__(self, plan: Sequence[tuple[str, dict[str, Any]]], wait_ticks: int = 60):
        self.plan = [(s, json.dumps(p, sort_keys=True, default=str)) for s, p in plan]
        self.i, self._started, self._held, self._safe_done = 0, False, None, False
        self.wait_ticks, self._waited = int(wait_ticks), 0

    def decide(self, x: ArbiterInput) -> ArbiterOutput:
        ids = [o.id for o in x.options]
        keyed = {(o.skill, json.dumps(o.params, sort_keys=True, default=str)): o.id for o in x.options}
        fresh, gr = False, 0.0
        if x.current_option_id is None:  # idle: the previous chunk ended
            if self._started:
                self.i += 1
                self._started, self._waited = False, 0
                gr = 1.0  # "my step is over": the planner refreshes (next subgoal's options)
            if self.i < len(self.plan) and self.plan[self.i] not in keyed:
                self._waited += 1
                if self._waited > self.wait_ticks:  # never offered: skip it (open loop)
                    self.i, self._waited = self.i + 1, 0
            if self.i < len(self.plan) and self.plan[self.i] in keyed:
                self._held, self._started, fresh = keyed[self.plan[self.i]], True, True
            elif self.i >= len(self.plan) and not self._safe_done:
                safe = [o.id for o in x.options if o.skill == SAFE_SKILL]
                if safe:
                    self._held, fresh, self._safe_done = safe[0], True, True
        q = np.zeros(len(ids), np.float32)
        if self._held in ids:
            q[ids.index(self._held)] = 1.0
        return ArbiterOutput(ids, q, on_track=1.0, goal_reached=gr, no_option=0.0, params={"fresh": fresh})


class ScriptChooser:
    """Mock VLM chooser (no API): commits to the scripted plan open-loop, one step per refresh:
    the step after the last committed one that is in the offered set (cycling to the first
    when the plan is exhausted). Sees only option text, never state."""

    def __init__(self, plan: Sequence[tuple[str, dict[str, Any]]]):
        self.plan = [(s, json.dumps(p, sort_keys=True, default=str)) for s, p in plan]
        self.i = -1

    def __call__(self, x: ArbiterInput) -> str:
        keyed = {(o.skill, json.dumps(o.params, sort_keys=True, default=str)): o.id for o in x.options}
        for k in range(1, len(self.plan) + 1):
            j = (self.i + k) % len(self.plan)
            if self.plan[j] in keyed:
                self.i = j
                return keyed[self.plan[j]]
        prog = [o for o in x.options if o.kind == "progress"]
        return (prog or [o for o in x.options if o.skill == SAFE_SKILL] or x.options)[0].id


CHOOSER_SCHEMA_NOTE = "Reply with JSON only: {\"option_id\": \"oNN\"}."


class SonnetChooser:
    """VLM-only baseline: the planner model itself picks one option ID from the current set,
    given the egocentric frames + goal/subgoal + option cards (no state). One paid call per
    refresh; every call goes through the shared budget ledger (``PlannerClient``)."""

    SYSTEM = ("You control a single Franka arm at a table from its egocentric stereo head-camera images. "
              "Given the goal, the current subgoal and a list of options (skills with parameters and a "
              "'done when' condition), pick the ONE option to execute now. It will run until it finishes or "
              "until you are asked again in about one second. " + CHOOSER_SCHEMA_NOTE)

    def __init__(self, cfg: Any = None, ledger: Any = None, client: Any = None, effort: str = "low"):
        from cove.planner import BudgetLedger, PlannerClient, PlannerConfig

        self.cfg = cfg or PlannerConfig.from_yaml(effort=effort)
        self.api = PlannerClient(self.cfg, ledger or BudgetLedger(), client=client, purpose="vlm_only_chooser")
        self.calls: list[dict[str, Any]] = []

    def _content(self, x: ArbiterInput) -> list[dict[str, Any]]:
        from cove.planner import encode_image

        lines = [f"Goal: {x.goal}", f"Subgoal: {x.subgoal}", "Options:"]
        lines += [f"{o.id}: {o.skill} {json.dumps(o.params, sort_keys=True)} - {o.card} (done when {o.done_when})"
                  for o in x.options]
        content: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(lines)}]
        if x.frames:
            f = x.frames[-1]
            content.append(encode_image(f.head_left[0], self.cfg.image_max_side, self.cfg.jpeg_quality))
            if self.cfg.stereo == "both":
                content.append(encode_image(f.head_right[0], self.cfg.image_max_side, self.cfg.jpeg_quality))
        return content

    def __call__(self, x: ArbiterInput) -> str:
        ids = [o.id for o in x.options]
        schema = {"type": "object", "properties": {"option_id": {"type": "string", "enum": ids}},
                  "required": ["option_id"], "additionalProperties": False}
        res = self.api.call([{"type": "text", "text": self.SYSTEM}], self._content(x), schema, tag="vlm_only")
        self.calls.append({"latency_s": res.latency_s, "usd": res.usd, "ok": res.ok})
        if res.ok:
            try:
                oid = json.loads(res.text.strip()).get("option_id")
                if oid in ids:
                    return oid
            except (ValueError, AttributeError):
                pass
        safe = [o.id for o in x.options if o.skill == SAFE_SKILL]  # malformed/refused: hold safely
        return safe[0] if safe else ids[0]

