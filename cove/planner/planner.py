"""Layer 1 planners and the async refresh loop.

``Planner.plan`` is synchronous and may take seconds; the Arbiter never calls
it directly. It reads ``AsyncPlannerLoop.current()``, which never blocks.
"""
from __future__ import annotations

import random
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

from pydantic import BaseModel, ConfigDict, ValidationError

from cove.core.types import ESCALATE_SKILL, SAFE_SKILL, Frames, Option, OptionKind, OptionSet, SkillCard
from cove.planner import prompts
from cove.planner.budget import BudgetExceeded, BudgetLedger
from cove.planner.candidates import (
    MANDATORY_IDS,
    Candidate,
    CandidateSet,
    VocabEntry,
    assemble_option_set,
    enumerate_candidates,
    ground,
    mandatory_candidates,
    mix_counts,
)
from cove.planner.client import PlannerClient, encode_image, parse_json_text
from cove.planner.config import CONTINGENCY_MODES, BudgetConfig, PlannerConfig


@dataclass
class PlanRequest:
    frames: Frames | None  # egocentric only; env ``env_index`` is used
    step: int = 0
    previous: OptionSet | None = None
    reason: str = "periodic"  # periodic | no_option | subgoal_reached | escalate | start
    env_index: int = 0


@runtime_checkable
class Planner(Protocol):
    name: str

    def reset(self, goal: str, vocab: Sequence[VocabEntry]) -> None:
        """New episode: goal text + non-privileged scene vocabulary."""

    def plan(self, req: PlanRequest) -> OptionSet:
        """Always returns an OptionSet (falls back to ``req.previous`` or a safe set). May raise BudgetExceeded."""


def safe_option_set(goal: str, skills: Sequence[SkillCard], step: int = 0, reason: str = "") -> OptionSet:
    """Only retreat_and_hold + escalate_replan. Used before the first valid plan."""
    return assemble_option_set(goal, "hold safely and wait for a plan", [], mandatory_candidates(skills),
                               created_step=step, meta={"planner": "safe", "fallback_reason": reason})


def _fallback(req: PlanRequest, goal: str, skills: Sequence[SkillCard], reason: str, meta: dict) -> OptionSet:
    if req.previous is not None:
        prev = req.previous
        out = OptionSet(prev.goal, prev.subgoal, list(prev.options), list(prev.checkpoints),
                        prev.created_step, dict(prev.planner_meta))
    else:
        out = safe_option_set(goal, skills, req.step)
    out.planner_meta.update(meta)
    out.planner_meta.update({"valid": False, "fallback_reason": reason, "stale_fallback": True})
    return out


# --------------------------------------------------------------------------
# Output parsing (no repair: anything malformed is rejected wholesale)
# --------------------------------------------------------------------------
class _IdsOut(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    subgoal: str
    checkpoints: list[str]
    progress: list[str]
    recovery: list[str]


class _Param(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str
    value: str


class _FullOpt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    skill: str
    kind: str
    params: list[_Param]


class _FullOut(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    subgoal: str
    checkpoints: list[str]
    options: list[_FullOpt]


class PlanParseError(ValueError):
    pass


def _enforce_mode(chosen: list[tuple[Candidate, OptionKind]], mode: str, n_total: int
                  ) -> list[tuple[Candidate, OptionKind]]:
    if mode == "progress_only":
        return [c for c in chosen if c[1] == "progress"]
    if mode == "forced_5050":
        half = n_total // 2
        p = [c for c in chosen if c[1] == "progress"]
        r = [c for c in chosen if c[1] == "recovery"]
        k = min(half, len(p), len(r))
        return p[:k] + r[:k]
    return chosen


def parse_ids_output(data: Any, cands: CandidateSet) -> tuple[_IdsOut, list[tuple[Candidate, OptionKind]], dict]:
    try:
        out = _IdsOut.model_validate(data)
    except ValidationError as e:
        raise PlanParseError(f"schema: {e.error_count()} errors") from None
    chosen: list[tuple[Candidate, OptionKind]] = []
    stats = Counter()
    for kind, ids in (("progress", out.progress), ("recovery", out.recovery)):
        for cid in ids:
            cid = cid.strip()
            if cid in MANDATORY_IDS:
                stats["mandatory_listed"] += 1
                continue
            c = cands.by_id.get(cid)
            if c is None:
                stats["unknown_id"] += 1
            elif kind not in c.kinds:
                stats["bad_role"] += 1
            else:
                chosen.append((c, kind))  # type: ignore[arg-type]
    return out, chosen, dict(stats)


def _coerce(spec: Any, raw: str, vocab_names: set[str]) -> Any:
    if spec.type == "object":
        if raw not in vocab_names:
            raise PlanParseError(f"unknown object {raw!r}")
        return raw
    if spec.type == "enum":
        if raw not in spec.choices:
            raise PlanParseError(f"bad enum {raw!r}")
        return raw
    if spec.type == "float":
        v = float(raw)
        if (spec.lo is not None and v < spec.lo) or (spec.hi is not None and v > spec.hi):
            raise PlanParseError(f"{spec.name} out of range")
        return v
    if spec.type == "vec3":
        v = parse_json_text(raw) if raw.strip().startswith("[") else [float(x) for x in raw.replace(",", " ").split()]
        if len(v) != 3:
            raise PlanParseError("vec3 needs 3 numbers")
        return [float(x) for x in v]
    raise PlanParseError(f"unsupported param type {spec.type}")


def parse_full_output(data: Any, skills: Sequence[SkillCard], vocab: Sequence[VocabEntry]
                      ) -> tuple[_FullOut, list[tuple[Candidate, OptionKind]], dict]:
    try:
        out = _FullOut.model_validate(data)
    except ValidationError as e:
        raise PlanParseError(f"schema: {e.error_count()} errors") from None
    lib = {s.name: s for s in skills}
    names = {v.name for v in vocab}
    chosen: list[tuple[Candidate, OptionKind]] = []
    stats = Counter()
    for i, o in enumerate(out.options):
        s = lib.get(o.skill)
        if o.skill in (ESCALATE_SKILL, SAFE_SKILL):  # always appended by code
            stats["mandatory_listed"] += 1
            continue
        if s is None:
            stats["unknown_skill"] += 1
            continue
        if o.kind not in s.kinds:
            stats["bad_role"] += 1
            continue
        specs = {p.name: p for p in s.params}
        try:
            params = {}
            for p in o.params:
                if p.name not in specs:
                    raise PlanParseError(f"unknown param {p.name}")
                params[p.name] = _coerce(specs[p.name], p.value, names)
        except (PlanParseError, ValueError):
            stats["bad_params"] += 1
            continue
        chosen.append((ground(s, params, f"f{i:02d}"), o.kind))  # type: ignore[arg-type]
    return out, chosen, dict(stats)


# --------------------------------------------------------------------------
# Sonnet planner
# --------------------------------------------------------------------------
class SonnetPlanner:
    name = "sonnet"

    def __init__(self, skills: Sequence[SkillCard], cfg: PlannerConfig | None = None,
                 ledger: BudgetLedger | None = None, client: Any = None):
        self.cfg = cfg or PlannerConfig.from_yaml()
        self.skills = list(skills)
        self.ledger = ledger or BudgetLedger(BudgetConfig.from_yaml())
        self.api = PlannerClient(self.cfg, self.ledger, client=client)
        self._mandatory = mandatory_candidates(self.skills)
        self._system = prompts.system_blocks(self.skills, self.cfg.contingency_mode, self.cfg.output_mode,
                                             self.cfg.target_options, self.cfg.cache_ttl)
        self._schema = prompts.IDS_SCHEMA if self.cfg.output_mode == "ids" else prompts.FULL_SCHEMA
        self.goal = ""
        self.vocab: tuple[VocabEntry, ...] = ()
        self.cands = CandidateSet([])
        self._episode: dict[str, Any] | None = None

    def set_contingency_mode(self, mode: str) -> None:
        if mode not in CONTINGENCY_MODES:
            raise ValueError(mode)
        self.cfg.contingency_mode = mode  # type: ignore[assignment]
        self._system = prompts.system_blocks(self.skills, mode, self.cfg.output_mode,
                                             self.cfg.target_options, self.cfg.cache_ttl)

    def reset(self, goal: str, vocab: Sequence[VocabEntry]) -> None:
        self.goal = goal
        self.vocab = tuple(vocab)
        self.cands = enumerate_candidates(self.skills, self.vocab, self.cfg.max_candidates,
                                          self.cfg.include_held_out)
        self._episode = prompts.episode_block(goal, self.vocab, self.cands, self.cfg.cache_ttl)

    def build_content(self, req: PlanRequest) -> list[dict[str, Any]]:
        if self._episode is None:
            raise RuntimeError("call reset(goal, vocab) first")
        prev = req.previous
        prev_ids = list(prev.planner_meta.get("candidate_ids", {}).values()) if prev else []
        prev_ids = [c for c in prev_ids if c not in MANDATORY_IDS]
        content = [self._episode, prompts.call_block(req.reason, prev.subgoal if prev else None, prev_ids)]
        if req.frames is not None:
            i = req.env_index
            content.append(encode_image(req.frames.head_left[i], self.cfg.image_max_side, self.cfg.jpeg_quality))
            if self.cfg.stereo == "both":
                content.append(encode_image(req.frames.head_right[i], self.cfg.image_max_side,
                                            self.cfg.jpeg_quality))
        return content

    def plan(self, req: PlanRequest) -> OptionSet:
        content = self.build_content(req)
        res = self.api.call(self._system, content, self._schema, tag=req.reason)  # may raise BudgetExceeded
        meta = {"planner": self.name, "model": res.model, "latency_s": res.latency_s, "usd": res.usd,
                "mode": self.cfg.contingency_mode, "output_mode": self.cfg.output_mode,
                "effort": self.cfg.effort, "reason": req.reason, "request_step": req.step, **res.usage}
        if not res.ok:
            return _fallback(req, self.goal, self.skills, res.error, meta)
        try:
            data = parse_json_text(res.text)
            if self.cfg.output_mode == "ids":
                out, chosen, stats = parse_ids_output(data, self.cands)
            else:
                out, chosen, stats = parse_full_output(data, self.skills, self.vocab)
        except (ValueError, PlanParseError) as e:
            return _fallback(req, self.goal, self.skills, f"parse: {type(e).__name__}", meta)
        chosen = _enforce_mode(chosen, self.cfg.contingency_mode, prompts.n_free(self.cfg.target_options))
        meta["parse_stats"] = stats
        if len(chosen) < self.cfg.min_valid_options:
            return _fallback(req, self.goal, self.skills, "too_few_valid_options", meta)
        meta["valid"] = True
        return assemble_option_set(self.goal, out.subgoal, chosen, self._mandatory, out.checkpoints,
                                   req.step, self.cfg.max_options, meta)


# --------------------------------------------------------------------------
# Mock planner (no API)
# --------------------------------------------------------------------------
@dataclass
class ScriptStage:
    subgoal: str
    progress: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    recovery: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    checkpoints: list[str] = field(default_factory=list)
    # abstraction experiment (mixed library): explicit scripted order [(skill, params, kind)]; when set it replaces
    # progress + recovery (kept in this order, first n_free), fillers only if it is shorter than n_free
    ordered: list[tuple[str, dict[str, Any], str]] = field(default_factory=list)


class MockPlanner:
    """Deterministic planner for tests and API-free data generation.

    Scripted options for the current stage come first, then the set is filled
    from the enumerated candidates (seeded shuffle, stable within a stage).
    Stage selection: ``stage_fn(req)`` if given (it must not read privileged
    state when used at evaluation time), else an internal index advanced by
    ``advance()`` or a request with ``reason == "subgoal_reached"``.
    """

    name = "mock"

    def __init__(self, skills: Sequence[SkillCard], script: Sequence[ScriptStage],
                 mode: str = "free", target_options: int = 30, max_options: int = 40,
                 max_candidates: int = 240, seed: int = 0,
                 stage_fn: Callable[[PlanRequest], int] | None = None, latency_s: float = 0.0,
                 allow: Callable[[str, dict[str, Any]], bool] | None = None):
        if mode not in CONTINGENCY_MODES:
            raise ValueError(mode)
        self.skills = list(skills)
        self._lib = {s.name: s for s in self.skills}
        self.script = list(script)
        self.mode = mode
        self.target_options = target_options
        self.max_options = max_options
        self.max_candidates = max_candidates
        self.seed = seed
        self.stage_fn = stage_fn
        self.latency_s = latency_s
        self.allow = allow  # option-set rule (skill, params) -> offered? (e.g. TaskContext.allows)
        self._mandatory = mandatory_candidates(self.skills)
        self.stage = 0
        self.goal = ""
        self.cands = CandidateSet([])

    def reset(self, goal: str, vocab: Sequence[VocabEntry]) -> None:
        self.goal = goal
        self.cands = enumerate_candidates(self.skills, vocab, self.max_candidates)
        if self.allow is not None:
            self.cands = CandidateSet([c for c in self.cands.candidates if self.allow(c.skill, c.params)],
                                      self.cands.truncated)
        self.stage = 0

    def advance(self) -> None:
        self.stage = min(self.stage + 1, len(self.script) - 1)

    def _scripted(self, entries: Sequence[tuple[str, dict[str, Any]]], kind: OptionKind
                  ) -> list[tuple[Candidate, OptionKind]]:
        out = []
        for skill, params in entries:
            c = self.cands.by_key.get(ground(self._lib[skill], params).key()) if skill in self._lib else None
            if c is None:
                if skill not in self._lib:
                    raise KeyError(f"scripted skill {skill!r} not in library")
                c = ground(self._lib[skill], params)
            out.append((c, kind))
        return out

    def plan(self, req: PlanRequest) -> OptionSet:
        if self.latency_s:
            time.sleep(self.latency_s)
        if not self.script:
            return safe_option_set(self.goal, self.skills, req.step, "empty script")
        if self.stage_fn is not None:
            self.stage = max(0, min(int(self.stage_fn(req)), len(self.script) - 1))
        elif req.reason == "subgoal_reached":
            self.advance()
        st = self.script[self.stage]
        n = prompts.n_free(self.target_options)
        rng = random.Random(self.seed * 1000003 + self.stage)
        pool = [c for c in self.cands.candidates if c.id not in MANDATORY_IDS]
        rng.shuffle(pool)
        prog = self._scripted(st.progress, "progress")
        rec = [] if self.mode == "progress_only" else self._scripted(st.recovery, "recovery")
        used = {c.key() for c, _ in prog + rec}
        fill_p = [(c, "progress") for c in pool if "progress" in c.kinds and c.key() not in used]
        fill_r = [(c, "recovery") for c in pool if "recovery" in c.kinds and c.key() not in used]
        if self.mode == "progress_only":
            chosen = (prog + fill_p)[:n]
        elif self.mode == "forced_5050":
            half = n // 2
            chosen = (prog + fill_p)[:half] + (rec + fill_r)[:half]
        elif st.ordered:  # mixed-level rule: the explicit order, then fillers if short
            chosen = []
            for skill, params, kind in st.ordered:
                chosen += self._scripted([(skill, params)], kind)  # type: ignore[arg-type]
            used = {c.key() for c, _ in chosen}
            for c in pool:
                if len(chosen) >= n:
                    break
                if c.key() not in used and c.kinds and c.kinds[0] in ("progress", "recovery"):
                    chosen.append((c, c.kinds[0]))
                    used.add(c.key())
            chosen = chosen[:n]
        else:  # free: scripted first, then candidates in shuffled order with their first listed role
            chosen = prog + rec
            for c in pool:
                if len(chosen) >= n:
                    break
                if c.key() not in used and c.kinds and c.kinds[0] in ("progress", "recovery"):
                    chosen.append((c, c.kinds[0]))
                    used.add(c.key())
            chosen = chosen[:n]
        meta = {"planner": self.name, "mode": self.mode, "stage": self.stage, "latency_s": self.latency_s,
                "usd": 0.0, "valid": True, "reason": req.reason}
        return assemble_option_set(self.goal, st.subgoal, chosen, self._mandatory, st.checkpoints,  # type: ignore[arg-type]
                                   req.step, self.max_options, meta)


# --------------------------------------------------------------------------
# Async loop
# --------------------------------------------------------------------------
class AsyncPlannerLoop:
    """Background thread: latest frames in -> latest OptionSet out.

    ``current()`` and ``submit()`` never block on the planner. The thread
    replans every ``period_s`` (wall clock) or immediately on ``request_refresh``.
    BudgetExceeded stops the loop (``error`` is set); the last OptionSet stays available.
    """

    def __init__(self, planner: Planner, period_s: float = 1.5, initial: OptionSet | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.planner = planner
        self.period_s = period_s
        self._clock = clock
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._updated = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._frames: Frames | None = None
        self._frames_step = 0
        self._current = initial
        self._current_t = clock() if initial is not None else None
        self._version = 0
        self._pending_reason: str | None = "start"
        self.error: BaseException | None = None
        # stats
        self._calls = 0
        self._invalid = 0
        self._exceptions = 0
        self._latencies: list[float] = []
        self._usd = 0.0
        self._reasons: Counter[str] = Counter()
        self._mix_p: list[int] = []
        self._mix_r: list[int] = []
        self._decisions = 0
        self._escalations = 0
        self._no_option = 0

    # -- lifecycle --
    def start(self) -> "AsyncPlannerLoop":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="planner-loop", daemon=True)
            self._thread.start()
        return self

    def stop(self, timeout: float | None = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def __enter__(self) -> "AsyncPlannerLoop":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- producer/consumer API (non-blocking) --
    def submit(self, frames: Frames, step: int) -> None:
        with self._lock:
            first = self._frames is None
            self._frames = frames
            self._frames_step = step
        if first:
            self._wake.set()

    def current(self) -> OptionSet | None:
        return self._current  # single reference read; atomic under the GIL

    @property
    def version(self) -> int:
        return self._version

    def request_refresh(self, reason: str = "no_option") -> None:
        with self._lock:
            self._pending_reason = reason
        self._wake.set()

    def record_decision(self, option: Option | None, no_option: bool = False) -> None:
        """Arbiter feedback, one call per Arbiter decision; feeds escalation / missing-option rates."""
        with self._lock:
            self._decisions += 1
            if option is not None and option.kind == "escalate":
                self._escalations += 1
            if no_option:
                self._no_option += 1

    def wait_for_version(self, version: int, timeout: float | None = None) -> bool:
        """Block until ``self.version > version`` (for warm-up / tests; never call from the Arbiter tick)."""
        with self._updated:
            return self._updated.wait_for(lambda: self._version > version or self.error is not None, timeout)

    # -- worker --
    def _run(self) -> None:
        last_call = -float("inf")
        while not self._stop.is_set():
            with self._lock:
                reason = self._pending_reason
                frames, fstep = self._frames, self._frames_step
            due = self._clock() - last_call >= self.period_s
            if frames is None or (reason is None and not due):
                wait = self.period_s - (self._clock() - last_call) if frames is not None else self.period_s
                self._wake.wait(timeout=max(0.001, min(wait, self.period_s)))
                self._wake.clear()
                continue
            with self._lock:
                self._pending_reason = None
            reason = reason or "periodic"
            last_call = self._clock()
            req = PlanRequest(frames=frames, step=fstep, previous=self._current, reason=reason)
            try:
                os_ = self.planner.plan(req)
            except BudgetExceeded as e:
                with self._updated:
                    self.error = e
                    self._updated.notify_all()
                return
            except Exception:
                with self._lock:
                    self._exceptions += 1
                continue
            m = os_.planner_meta
            with self._updated:
                self._calls += 1
                self._reasons[reason] += 1
                self._latencies.append(float(m.get("latency_s", 0.0)))
                self._usd += float(m.get("usd", 0.0))
                if m.get("valid", True) is False:
                    self._invalid += 1
                else:
                    p, r = mix_counts(os_)
                    self._mix_p.append(p)
                    self._mix_r.append(r)
                    self._current = os_
                    self._current_t = self._clock()
                self._version += 1
                self._updated.notify_all()

    def stats(self, step: int | None = None) -> dict[str, Any]:
        with self._lock:
            lat = sorted(self._latencies)
            n_sets = len(self._mix_p)
            step = self._frames_step if step is None else step
            cur = self._current
            tot_p, tot_r = sum(self._mix_p), sum(self._mix_r)
            return {
                "calls": self._calls,
                "invalid": self._invalid,
                "exceptions": self._exceptions,
                "refresh_reasons": dict(self._reasons),
                "latency_mean_s": sum(lat) / len(lat) if lat else 0.0,
                "latency_p95_s": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else 0.0,
                "usd": self._usd,
                "staleness_s": (self._clock() - self._current_t) if self._current_t is not None else None,
                "staleness_steps": (step - cur.created_step) if cur is not None else None,
                "decisions": self._decisions,
                "escalation_rate": self._escalations / self._decisions if self._decisions else 0.0,
                "missing_option_rate": self._no_option / self._decisions if self._decisions else 0.0,
                "mix_progress_mean": tot_p / n_sets if n_sets else 0.0,
                "mix_recovery_mean": tot_r / n_sets if n_sets else 0.0,
                "mix_recovery_frac": tot_r / (tot_p + tot_r) if (tot_p + tot_r) else 0.0,
                "error": type(self.error).__name__ if self.error else None,
            }
