"""``SkillSpec``: the one interface every skill has (docs/SKILL_LIBRARY_BUILD.md, Rule 1).

A skill = a spec + a policy trained from it (or a scripted controller that implements it). The spec is
plain data (JSON), so language models can write it and code can check it; nothing in it is executable:

- ``params``          object-relative parameters (``ParamSpec``)
- ``init_sampler``    initiation set: ``condition`` (predicate DSL, = the card's precondition) plus a
                      declarative mix of start states (fresh resets, terminal states of named predecessor
                      skills, those chunks interrupted at a random step, disturbed states) - the seam condition
- ``success``         postcondition (predicate DSL on privileged sim state, = the card's done_when). For
                      authored skills it is written by the VERIFIER, never by the author (Rule 2)
- ``reward``          dense shaping: weighted terms from the fixed vocabulary ``cove.skills.rl.rewards.TERMS``
- ``terminate``       failure predicates (DSL) + timeout in control steps (= the card's max_steps)
- ``card``            the sentence the planner and Arbiter read
- ``duration_s``      expected duration range (s)
- ``provenance``      who wrote which field (identity, role, model id, timestamp)

``SkillCard`` (cove/core/types.py, boss-owned) is DERIVED: ``spec.to_card()``. Every scripted skill at every
level gets a seed spec that wraps its existing card exactly (``seed_spec``), so nothing downstream changes.
The fixed RL recipe (cove/skills/rl) consumes a SkillSpec and nothing else skill-specific.

``validate_spec`` catches mistakes before any GPU time is spent (unknown predicate / term names, unused
params, vacuous or unsatisfiable success, success/terminate overlap, durations out of range, reward terms
referencing missing params).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import numpy as np

from cove.core.predicates import PredicateError, check_batch, format_template, object_names, parse
from cove.core.types import CONTROL_DT, ESCALATE_SKILL, ParamSpec, SceneInfo, SimState, SkillCard
from cove.skills.rl.rewards import POTENTIAL_ALIAS, TERMS

SPEC_FORMAT = "cove-skillspec-v1"
KINDS = ("progress", "recovery", "escalate")
PARAM_TYPES = ("object", "float", "vec3", "enum")
DISTURBANCE_KINDS = ("slip", "push", "tip", "move_target", "ee_bump", "none")
# Fields written by the skill's author; ``success`` is the verifier's (Rule 2).
AUTHOR_FIELDS = ("card", "params", "reward", "init_sampler", "terminate", "duration_s")
VERIFIER_FIELDS = ("success",)
SEED_WRITER = "seed:skills-worker"
SEED_NOTE = ("hand-written seed, same author: card and done_when (= success) were written by the same previous "
             "worker; success NOT independently verified (see python -m cove.coevolve.verify_seeds)")
SEED_DATE = "2026-11-26"
_PH = re.compile(r"\{(\w+)\}")


# --------------------------------------------------------------------------- schema
@dataclass
class RewardTerm:
    term: str  # name in cove.skills.rl.rewards.TERMS
    weight: float
    args: dict[str, Any] = field(default_factory=dict)  # object arg -> object param name; float arg -> number | float param
    gate: str = ""  # optional predicate DSL template: the term counts only where it holds


@dataclass
class InitCase:
    """One source of start states: ground the skill with ``params``; run the predecessor chain ``after``
    (privileged scripted teacher) from a fresh randomized reset (empty = the reset itself); then apply
    ``disturb`` (``Disturbance`` fields) and idle ``settle`` steps. Kept only where ``condition`` holds."""

    params: dict[str, Any]
    after: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    disturb: dict[str, Any] | None = None
    settle: int = 0
    weight: float = 1.0

    @property
    def kind(self) -> str:
        return "disturbed" if self.disturb else ("after" if self.after else "reset")


@dataclass
class InitSampler:
    """Initiation set + start-state mix (matches cove.skills.rl.bank / env): per case, the last predecessor
    chunk is interrupted at a random step with ``interrupt_prob`` and a random disturbance is added with
    ``disturb_prob``; precondition-free reset cases are drawn as fresh resets with ``reset_prob``."""

    condition: str
    cases: list[InitCase] = field(default_factory=list)
    reset_prob: float = 0.3
    interrupt_prob: float = 0.3
    disturb_prob: float = 0.3

    def start_cases(self, skill: str) -> list:
        from cove.core.types import Disturbance
        from cove.skills.evaluate import StartCase

        out = []
        for c in self.cases:
            d = Disturbance(**{**c.disturb, "direction": tuple(c.disturb["direction"]) if c.disturb.get("direction")
                               else None}) if c.disturb else None
            out.append(StartCase(skill, dict(c.params), [(s, dict(p)) for s, p in c.after], d, int(c.settle)))
        return out

    def mix(self) -> dict[str, float]:
        w = {"reset": 0.0, "after": 0.0, "disturbed": 0.0}
        for c in self.cases:
            w[c.kind] += c.weight
        tot = sum(w.values()) or 1.0
        return {**{k: v / tot for k, v in w.items()}, "interrupt_prob": self.interrupt_prob,
                "disturb_prob": self.disturb_prob, "reset_prob": self.reset_prob}


@dataclass
class Terminate:
    failure: list[str] = field(default_factory=list)  # predicate DSL templates: episode fails when any holds
    timeout_steps: int = 100  # control steps (50 Hz); = the card's max_steps


@dataclass
class FieldProvenance:
    """``writer`` is the identity compared for independence: model id + a per-context id (e.g.
    "author:meta/muse-ember#ctx-3f2a", "verifier:claude-sonnet-5-5#ctx-91bc"). When author and verifier are
    the same MODEL (no OpenRouter key: Sonnet authors, a fresh Sonnet context verifies) the writers still
    differ by context id, and ``SkillSpec.same_model_verification()`` flags the spec for reports."""

    writer: str
    role: Literal["author", "verifier", "seed", "perturbation", "boss"] = "author"
    model: str | None = None
    at: str = ""
    note: str = ""
    context: str = ""  # conversation / context id the field was written in


@dataclass
class SkillSpec:
    name: str
    card: str
    params: list[ParamSpec]
    kinds: list[str]
    init_sampler: InitSampler
    success: str
    reward: list[RewardTerm]
    terminate: Terminate
    duration_s: tuple[float, float]
    level: str = "mid"
    source: Literal["scripted", "rl", "authored"] = "scripted"
    version: int = 1
    held_out: bool = False
    controller: str | None = None  # scripted controller this spec is implemented by / synthesized from
    param_defaults: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, FieldProvenance] = field(default_factory=dict)
    notes: str = ""  # author's notes; never shown to the verifier

    # ------------------------------------------------------------ derived
    @property
    def precondition(self) -> str:
        return self.init_sampler.condition

    @property
    def max_steps(self) -> int:
        return int(self.terminate.timeout_steps)

    def object_params(self) -> list[str]:
        return [p.name for p in self.params if p.type == "object"]

    def float_params(self) -> list[str]:
        return [p.name for p in self.params if p.type == "float"]

    def to_card(self) -> SkillCard:
        return SkillCard(self.name, self.card, tuple(self.params), tuple(self.kinds), self.precondition,
                         self.success, self.max_steps, version=int(self.version), source=self.source,
                         held_out=bool(self.held_out))

    def test_params(self) -> dict[str, Any]:
        return dict(self.init_sampler.cases[0].params) if self.init_sampler.cases else {}

    # ------------------------------------------------------------ provenance
    def writers(self, fields: Iterable[str]) -> set[str]:
        return {self.provenance[f].writer for f in fields if f in self.provenance}

    def success_independent(self) -> bool:
        """True iff the success predicate was written by a verifier whose identity differs from every
        writer of the author fields (Rule 2)."""
        p = self.provenance.get("success")
        if p is None or p.role != "verifier":
            return False
        return p.writer not in self.writers(AUTHOR_FIELDS) and bool(p.writer)

    def same_model_verification(self) -> bool:
        """True when the success predicate's model also wrote an author field (independent only by context)."""
        p = self.provenance.get("success")
        models = {self.provenance[f].model for f in AUTHOR_FIELDS if f in self.provenance}
        return bool(p is not None and p.model and p.model in models)

    def provenance_issues(self) -> list[str]:
        p = self.provenance.get("success")
        if p is None:
            return ["success has no provenance"]
        out = []
        if p.role != "verifier":
            out.append(f"success written by role {p.role!r} (not an independent verifier)")
        clash = self.writers(AUTHOR_FIELDS) & {p.writer}
        if clash:
            out.append(f"success writer {p.writer!r} also wrote author fields")
        ctx = {self.provenance[f].context for f in AUTHOR_FIELDS if f in self.provenance} - {""}
        if p.context and p.context in ctx:
            out.append(f"success written in the author's context {p.context!r}")
        return out

    # ------------------------------------------------------------ io
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["format"] = SPEC_FORMAT
        d["duration_s"] = list(self.duration_s)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "SkillSpec":
        d = {k: v for k, v in d.items() if k != "format"}
        d["params"] = [p if isinstance(p, ParamSpec) else
                       ParamSpec(**{**p, "choices": tuple(p.get("choices", ()) or ())}) for p in d["params"]]
        ini = dict(d["init_sampler"])
        ini["cases"] = [c if isinstance(c, InitCase) else
                        InitCase(**{**c, "after": [(s, dict(p)) for s, p in c.get("after", [])]})
                        for c in ini.get("cases", [])]
        d["init_sampler"] = InitSampler(**ini)
        d["reward"] = [r if isinstance(r, RewardTerm) else RewardTerm(**r) for r in d.get("reward", [])]
        d["terminate"] = d["terminate"] if isinstance(d["terminate"], Terminate) else Terminate(**d["terminate"])
        d["duration_s"] = tuple(float(x) for x in d["duration_s"])
        d["provenance"] = {k: v if isinstance(v, FieldProvenance) else FieldProvenance(**v)
                           for k, v in (d.get("provenance") or {}).items()}
        return SkillSpec(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1, sort_keys=True, default=float)

    @staticmethod
    def from_json(s: str) -> "SkillSpec":
        return SkillSpec.from_dict(json.loads(s))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json())
        return p

    @staticmethod
    def load(path: str | Path) -> "SkillSpec":
        return SkillSpec.from_json(Path(path).read_text())


# --------------------------------------------------------------------------- seed specs
# Legacy hand-written shaping (cove/skills/rl/rewards.py ``potential``) expressed in the term vocabulary.
# "$o0"/"$o1" = first/second object param, "$f0" = first float param (0.0 if none): exactly what the legacy
# env fed ``potential`` (``slot_indices``). Equality is tested (tests/test_skills_spec.py).
_HOLD, _FREE = "holding({$o0})", "~holding({$o0})"
LEGACY_TERMS: dict[str, list[tuple[str, float, dict[str, Any], str]]] = {
    "reach_above": [("ee_to_above", 1.0, {"obj": "$o0", "height": "$f0"}, ""), ("gripper_closed", -0.02, {}, "")],
    "grasp": [("grasp_approach", 1.0, {"obj": "$o0"}, _FREE), ("const", 0.1, {}, _HOLD),
              ("obj_lift", 2.0, {"obj": "$o0", "max": 0.06, "min": 0.0}, _HOLD)],
    "lift": [("obj_lift", 1.0, {"obj": "$o0", "max": "$f0", "min": -1.0}, _HOLD), ("const", -0.1, {}, _FREE)],
    "carry_above": [("obj_xy_to", 1.0, {"obj": "$o0", "dest": "$o1"}, _HOLD),
                    ("obj_height_over", 0.5, {"obj": "$o0", "dest": "$o1", "dz": 0.05}, _HOLD),
                    ("const", -0.2, {}, _FREE)],
    "place_in": [("obj_to_support", 1.0, {"obj": "$o0", "dest": "$o1"}, ""),
                 ("released_near_support", 0.05, {"obj": "$o0", "dest": "$o1", "tol": 0.03}, "")],
    "release": [("gripper_open", 1.0, {}, "")],
    "retreat_and_hold": [("ee_height", 1.0, {"max": 0.25}, "")],
    "back_off": [("ee_away", 1.0, {"obj": "$o0", "max": 0.15}, "")],
    "push_to": [("obj_xy_to", 1.0, {"obj": "$o0", "dest": "$o1"}, ""), ("ee_dist", 0.3, {"obj": "$o0"}, "")],
    "upright": [("uprightness", 0.2, {"obj": "$o0"}, ""), ("ee_xy_to", 0.3, {"obj": "$o0"}, _FREE)],
}
LEGACY_TERMS["regrasp"] = LEGACY_TERMS["grasp"]
LEGACY_TERMS["stack_on"] = LEGACY_TERMS["place_in"]
# recipe constants of the legacy RewardConfig (success_bonus / step_cost / action_cost)
LEGACY_STEP = (("success_bonus", 5.0), ("step_cost", 0.005), ("action_penalty", 0.005))


def default_reward(card: SkillCard, success_bonus: float = 5.0, step_cost: float = 0.005,
                   action_cost: float = 0.005) -> list[RewardTerm]:
    """The legacy shaping of ``card`` (by name / POTENTIAL_ALIAS) as reward terms + the step terms."""
    objs = [p.name for p in card.params if p.type == "object"]
    floats = [p.name for p in card.params if p.type == "float"]
    sub = {"$o0": objs[0] if objs else None, "$o1": objs[1] if len(objs) > 1 else None,
           "$f0": floats[0] if floats else 0.0}
    out = []
    for term, w, args, gate in LEGACY_TERMS.get(POTENTIAL_ALIAS.get(card.name, card.name), []):
        a = {k: (sub[v] if isinstance(v, str) and v.startswith("$") else v) for k, v in args.items()}
        if any(v is None for v in a.values()):
            continue
        out.append(RewardTerm(term, w, a, gate.replace("{$o0}", "{%s}" % sub["$o0"]) if gate else ""))
    out += [RewardTerm(n, w) for n, w in (("success_bonus", success_bonus), ("step_cost", step_cost),
                                         ("action_penalty", action_cost))]
    return out


def _default_grounding(card: SkillCard) -> dict[str, Any]:
    g = {}
    for p in card.params:
        if p.type == "object":
            g[p.name] = {"dest": "bin_0", "base": "block_1"}.get(p.name, "mug_0")
    return g


def init_case_from_start(case: Any) -> InitCase:
    d = asdict(case.disturb) if case.disturb is not None else None
    return InitCase(dict(case.params), [(s, dict(p)) for s, p in case.prefix], d, int(case.settle))


def seed_spec(card: SkillCard, level: str = "mid", cases: Sequence[Any] = (), controller: str | None = None,
              reward: list[RewardTerm] | None = None) -> SkillSpec:
    """Wrap an existing hand-written card (scripted seed) as a SkillSpec; ``to_card()`` returns ``card``
    unchanged. ``cases``: ``StartCase``s for this skill (bank / evaluate / LEVEL_CASES)."""
    ic = [init_case_from_start(c) for c in cases if c.skill == card.name]
    if not ic:
        ic = [InitCase(_default_grounding(card))]
    T = int(card.max_steps)
    dur = (round(min(0.1 * T * CONTROL_DT, T * CONTROL_DT), 3), round(T * CONTROL_DT, 3))
    prov_all = FieldProvenance(SEED_WRITER, "seed", None, SEED_DATE, SEED_NOTE)
    derived = FieldProvenance(SEED_WRITER, "seed", None, SEED_DATE,
                              "derived from the seed card + legacy shaping (cove/skills/rl/rewards.py potential), "
                              "RL start cases (cove/skills/rl/bank.py, cove/skills/levels.py) and max_steps")
    prov = {f: prov_all for f in ("card", "params", "success")}
    prov.update({f: derived for f in ("reward", "init_sampler", "terminate", "duration_s")})
    return SkillSpec(card.name, card.card, list(card.params), list(card.kinds),
                     InitSampler(card.precondition, ic), card.done_when,
                     reward if reward is not None else default_reward(card), Terminate([], T), dur, level=level,
                     source=card.source, version=card.version, held_out=card.held_out,
                     controller=controller or card.name, provenance=prov)


# --------------------------------------------------------------------------- validation
@dataclass
class SpecValidationConfig:
    duration_range_s: dict[str, tuple[float, float]] = field(default_factory=lambda: {
        "coarse": (0.01, 90.0), "mid": (0.01, 15.0), "fine": (0.01, 3.0)})
    max_timeout_steps: int = 5000
    vacuous_max: float = 0.5  # success may hold on at most this fraction of typical init states
    min_satisfiable: float = 0.05  # success must hold on at least this fraction of reference end states

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "SpecValidationConfig":
        d = dict(d or {})
        if "duration_range_s" in d:
            d["duration_range_s"] = {k: tuple(v) for k, v in d["duration_range_s"].items()}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Issue:
    level: Literal["error", "warning"]
    code: str
    msg: str

    def __str__(self) -> str:
        return f"{self.level}:{self.code}: {self.msg}"


StateSet = Sequence[tuple[dict[str, Any], SimState]]  # (grounding params, batched SimState)


def placeholders(template: str) -> set[str]:
    return set(_PH.findall(template or ""))


def _check_template(what: str, tmpl: str, spec: SkillSpec, scene: SceneInfo | None, out: list[Issue]) -> None:
    pnames = {p.name for p in spec.params}
    miss = placeholders(tmpl) - pnames
    if miss:
        out.append(Issue("error", "unknown_param", f"{what} uses {sorted(miss)} which are not params"))
        return
    dummy = {p.name: ("ee" if p.type == "object" else 0.1) for p in spec.params}
    try:
        expr = format_template(tmpl, dummy)
        parse(expr)
    except PredicateError as e:
        code = "unknown_predicate" if "unknown predicate" in str(e) else "bad_predicate"
        out.append(Issue("error", code, f"{what}: {e}"))
        return
    except (KeyError, ValueError) as e:
        out.append(Issue("error", "bad_predicate", f"{what}: {e}"))
        return
    if scene is not None:
        lit = object_names(expr) - {"ee"}
        unknown = lit - set(scene.names)
        if unknown:
            out.append(Issue("error", "unknown_object", f"{what} names unknown objects {sorted(unknown)}"))


def static_issues(spec: SkillSpec, scene: SceneInfo | None = None, existing: set[str] | None = None,
                  cfg: SpecValidationConfig | None = None, require_success: bool = True) -> list[Issue]:
    cfg = cfg or SpecValidationConfig()
    out: list[Issue] = []
    err = lambda code, msg: out.append(Issue("error", code, msg))  # noqa: E731
    if not spec.name.isidentifier():
        err("bad_name", f"bad name {spec.name!r}")
    if not spec.kinds or any(k not in KINDS for k in spec.kinds):
        err("bad_kinds", f"kinds must be a non-empty subset of {KINDS}")
    if not spec.card.strip():
        err("empty_card", "card text is empty")
    names = [p.name for p in spec.params]
    if len(set(names)) != len(names):
        err("duplicate_param", "duplicate param names")
    for p in spec.params:
        if p.type not in PARAM_TYPES:
            err("bad_param_type", f"param {p.name}: bad type {p.type!r}")
        if p.type == "float" and p.lo is not None and p.hi is not None and p.lo > p.hi:
            err("bad_param_range", f"param {p.name}: lo > hi")
    # predicates
    _check_template("init_sampler.condition", spec.init_sampler.condition, spec, scene, out)
    if spec.success.strip():
        _check_template("success", spec.success, spec, scene, out)
    elif require_success:
        err("success_missing", "no success predicate")
    for k, f in enumerate(spec.terminate.failure):
        _check_template(f"terminate.failure[{k}]", f, spec, scene, out)
        if f.replace(" ", "") == spec.success.replace(" ", "") and f.strip():
            err("success_terminate_overlap", f"terminate.failure[{k}] equals the success predicate")
    # reward
    objp, fltp = set(spec.object_params()), set(spec.float_params())
    used_by_reward: set[str] = set()
    for k, t in enumerate(spec.reward):
        td = TERMS.get(t.term)
        if td is None:
            err("unknown_term", f"reward[{k}]: unknown term {t.term!r} (vocabulary: {sorted(TERMS)})")
            continue
        if not isinstance(t.weight, (int, float)) or not math.isfinite(float(t.weight)):
            err("bad_weight", f"reward[{k}] {t.term}: weight must be a finite number")
        allowed = set(td.objects) | {a for a, _ in td.floats}
        extra = set(t.args) - allowed
        if extra:
            err("reward_bad_arg", f"reward[{k}] {t.term}: unknown args {sorted(extra)} (takes {sorted(allowed)})")
        for a in td.objects:
            v = t.args.get(a)
            if v not in objp:
                err("reward_missing_param", f"reward[{k}] {t.term}.{a} = {v!r} is not an object param")
            else:
                used_by_reward.add(v)
        for a, default in td.floats:
            v = t.args.get(a, default)
            if v is None:
                err("reward_missing_param", f"reward[{k}] {t.term}.{a} is required")
            elif isinstance(v, str):
                if v not in fltp:
                    err("reward_missing_param", f"reward[{k}] {t.term}.{a} = {v!r} is not a float param")
                else:
                    used_by_reward.add(v)
            elif not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                err("reward_bad_arg", f"reward[{k}] {t.term}.{a} must be a number or a float param")
        if t.gate:
            _check_template(f"reward[{k}].gate", t.gate, spec, scene, out)
            used_by_reward |= placeholders(t.gate)
    if not any(TERMS.get(t.term) and TERMS[t.term].mode == "potential" for t in spec.reward):
        out.append(Issue("warning", "sparse_reward", "no potential (dense) reward term: sparse success only"))
    # params used somewhere the recipe can see them
    used = (placeholders(spec.init_sampler.condition) | placeholders(spec.success) | used_by_reward
            | set().union(*[placeholders(f) for f in spec.terminate.failure] or [set()]))
    for p in spec.params:
        if p.name not in used:
            lvl = "warning" if spec.source == "scripted" else "error"
            out.append(Issue(lvl, "param_unused", f"param {p.name!r} is not used by condition / success / "
                             "terminate / reward" + (" (scripted: may be read by the controller)"
                                                     if lvl == "warning" else "")))
    # durations
    T = spec.terminate.timeout_steps
    if not (1 <= int(T) <= cfg.max_timeout_steps):
        err("bad_timeout", f"terminate.timeout_steps {T} not in [1, {cfg.max_timeout_steps}]")
    lo, hi = (float(x) for x in spec.duration_s)
    rlo, rhi = cfg.duration_range_s.get(spec.level, (0.0, float("inf")))
    if not (0 < lo <= hi):
        err("duration_range", f"duration_s {spec.duration_s} must satisfy 0 < lo <= hi")
    elif hi > T * CONTROL_DT + 1e-6:
        err("duration_range", f"duration_s hi {hi} s exceeds the timeout {T * CONTROL_DT:.2f} s")
    elif lo < rlo or hi > rhi:
        err("duration_range", f"duration_s {spec.duration_s} outside the {spec.level} range [{rlo}, {rhi}] s")
    # init sampler
    ini = spec.init_sampler
    for nm in ("reset_prob", "interrupt_prob", "disturb_prob"):
        v = getattr(ini, nm)
        if not (0.0 <= float(v) <= 1.0):
            err("bad_init_mix", f"init_sampler.{nm} = {v} not in [0, 1]")
    if not ini.cases:
        err("init_empty", "init_sampler has no cases")
    for k, c in enumerate(ini.cases):
        miss = [n for n in spec.object_params() if n not in c.params]
        if miss:
            err("init_missing_param", f"init case {k}: params missing object params {miss}")
        if c.weight < 0:
            err("bad_init_mix", f"init case {k}: negative weight")
        if existing is not None:
            bad = [s for s, _ in c.after if s not in existing]
            if bad:
                err("init_unknown_skill", f"init case {k}: predecessor skills {bad} not in the teacher library")
        if c.disturb is not None and c.disturb.get("kind") not in DISTURBANCE_KINDS:
            err("bad_disturbance", f"init case {k}: disturbance kind {c.disturb.get('kind')!r}")
        if scene is not None:
            bad = [v for n, v in c.params.items() if n in objp and v not in scene.names]
            if bad:
                err("unknown_object", f"init case {k}: unknown objects {bad}")
    return out


def _rate(tmpl: str, states: StateSet, scene: SceneInfo) -> tuple[float, int]:
    n = hits = 0
    for params, st in states:
        try:
            v = check_batch(format_template(tmpl, params), st, scene)
        except (PredicateError, KeyError):
            continue
        n += len(v)
        hits += int(v.sum())
    return (hits / n if n else float("nan")), n


def state_issues(spec: SkillSpec, scene: SceneInfo, init_states: StateSet = (), reference_states: StateSet = (),
                 cfg: SpecValidationConfig | None = None) -> tuple[list[Issue], dict[str, float]]:
    """Checks that need states: vacuity on typical init states, satisfiability on reference end states
    (terminal states of a scripted reference or rollouts), success/terminate overlap on both."""
    cfg = cfg or SpecValidationConfig()
    out, stats = [], {}
    if not spec.success.strip():
        return out, stats
    escalate = spec.name == ESCALATE_SKILL or "escalate" in spec.kinds
    if init_states:
        r, n = _rate(spec.success, init_states, scene)
        stats["success_at_init"] = r
        if n and r > cfg.vacuous_max and not escalate:
            out.append(Issue("error", "success_vacuous",
                             f"success holds on {r:.2f} > {cfg.vacuous_max} of {n} typical init states"))
        for k, f in enumerate(spec.terminate.failure):
            fr, _ = _rate(f, init_states, scene)
            if fr and fr > 0.5:
                out.append(Issue("warning", "terminate_at_init", f"terminate.failure[{k}] holds on {fr:.2f} of init states"))
    if reference_states:
        r, n = _rate(spec.success, reference_states, scene)
        stats["success_at_reference"] = r
        if n and r < cfg.min_satisfiable:
            out.append(Issue("error", "success_unsatisfiable",
                             f"success holds on {r:.2f} < {cfg.min_satisfiable} of {n} reference end states"))
    for k, f in enumerate(spec.terminate.failure):
        both = f"({spec.success}) & ({f})"
        r, n = _rate(both, list(init_states) + list(reference_states), scene)
        if n and r > 0:
            out.append(Issue("error", "success_terminate_overlap",
                             f"success and terminate.failure[{k}] both hold on {r:.2f} of {n} states"))
    return out, stats


def validate_spec(spec: SkillSpec, scene: SceneInfo | None = None, existing: set[str] | None = None,
                  init_states: StateSet = (), reference_states: StateSet = (),
                  cfg: SpecValidationConfig | None = None, require_success: bool = True) -> list[Issue]:
    out = static_issues(spec, scene, existing, cfg, require_success)
    if scene is not None and not any(i.level == "error" for i in out):
        out += state_issues(spec, scene, init_states, reference_states, cfg)[0]
    return out


def errors(issues: Sequence[Issue]) -> list[str]:
    return [str(i) for i in issues if i.level == "error"]


def with_success(spec: SkillSpec, success: str, prov: FieldProvenance) -> SkillSpec:
    return replace(spec, success=success, provenance={**spec.provenance, "success": prov})


def load_validation_config(path: str | Path | None = None) -> SpecValidationConfig:
    import yaml

    p = Path(path) if path else Path(__file__).resolve().parents[2] / "configs" / "skills.yaml"
    conf = (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}
    return SpecValidationConfig.from_dict(conf.get("spec"))


def states_from_cases(sim: Any, teacher: Any, spec: SkillSpec, n_per_case: int = 1, seed0: int = 7_000_000,
                      run_reference: bool = False, reference: Any = None) -> tuple[list, list]:
    """(init_states, reference_states) for ``state_issues``: drive ``sim`` to each init case (scripted
    teacher prefixes), keep envs where the condition holds; with ``run_reference`` also run ``reference``
    (a Skill factory; default: the teacher's skill named ``spec.controller``) and keep its end states."""
    from cove.skills.evaluate import prepare
    from cove.skills.runner import run_skill

    scene = sim.scene_info()
    init, ref = [], []
    ids = list(range(sim.num_envs))
    for k, case in enumerate(spec.init_sampler.start_cases(spec.name)):
        try:
            prepare(sim, case, teacher, ids, [seed0 + 1000 * k + i for i in ids])
        except (KeyError, ValueError):
            continue
        st = sim.state()
        ok = check_batch(format_template(spec.precondition, case.params), st, scene)
        keep = list(np.nonzero(ok)[0][: max(n_per_case, 1) * sim.num_envs])
        if not keep:
            continue
        init.append((dict(case.params), st.select(keep)))
        if run_reference:
            mk = reference or ((lambda: teacher.make(spec.controller)) if spec.controller in teacher else None)
            if mk is None:
                continue
            sk = mk()
            if not sk.privileged:
                continue
            params = {**spec.param_defaults, **case.params}
            run_skill(sim, sk, keep, params, stop_on_done=False)
            ref.append((dict(case.params), sim.state().select(keep)))
    return init, ref
