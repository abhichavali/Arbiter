"""Independent success-predicate verifier (docs/SKILL_LIBRARY_BUILD.md Rule 2, roles as swapped by the user):
the skill's AUTHOR (Muse Ember, or Sonnet in its own context) never writes ``success``; the VERIFIER
(Sonnet 5.5, a FRESH context per skill) writes it from the card/description + params + the predicate DSL
reference only.

Enforced in code:
- the verifier request is built by :func:`build_verifier_request` from an explicit WHITELIST
  (``REQUEST_SKILL_FIELDS``: name, card, kinds, params; scene objects; the DSL reference; validation feedback
  about the predicate itself). Reward, terminate, init sampler, controller and author notes never enter it
  (and :func:`assert_no_author_leak` re-checks the serialized request);
- the verifier identity must differ from every author-field writer (:func:`write_success` raises); the
  provenance records writer / role / model / context / timestamp; same-model verification (Sonnet authored
  for lack of an OpenRouter key) is allowed only from a separate context and is flagged;
- the verifier's output always goes through validation (:func:`check_success`: parses in the DSL, only
  known params/objects, not vacuous on sampled init states, satisfiable on reference end states) with a
  bounded retry; nothing it writes skips verification.

:func:`spot_check` scores a verifier-written predicate against hand-labeled rollout states (labels: a seed
skill's own hand-written done_when on scripted rollouts). ``python -m cove.coevolve.verify_seeds`` runs it
live for the seed library.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import numpy as np

from cove.core.predicates import PredicateError, check_batch, format_template
from cove.core.types import SceneInfo, SimState
from cove.skills.spec import (FieldProvenance, Issue, SkillSpec, SpecValidationConfig, StateSet, state_issues,
                              static_issues, with_success)

DSL_REFERENCE = """Predicate DSL over the final simulator state (no other syntax, no code):
expr := or;  '|' = or, '&' = and, '~' = not, parentheses, true, false.
Predicates (a, b may be the end effector 'ee' where marked):
  holding(obj|any)   obj sits between closed fingers at the gripper (any = some object)
  on(a,b)            a rests on top of b
  in(a,c)            a's centre is inside c's footprint, a's bottom within c's height
  near(a,b,d)        3-D centre-to-centre distance < d metres, INCLUDING the vertical gap  (a, b may be ee)
                     (e.g. an object resting on b is at least half its height + half b's height from b's
                     centre; an object above b by h is further still)
  near_xy(a,b,d)     horizontal centre-to-centre distance < d metres (height ignored)      (a, b may be ee)
  above(a,b,dz)      a over b's footprint, a's bottom >= b's top + dz   (a, b may be ee)
  lifted(a,dz)       a's bottom >= counter top + dz                     (a may be ee)
  upright(obj)       body z within ~20 deg of world z
  tipped(obj)        body z more than 60 deg from world z
  present(obj)       object is in the episode
  open_gripper()     finger opening > 7 cm
Geometry: scene_objects give each object's half extents (m) and the height of its top above the counter top when
resting (movable objects: standing upright on the counter); the hand 'ee' is a 0.02 m half-extent box at the
fingertip centre. Check that every near/near_xy distance is achievable together with the other terms.
Write a TEMPLATE: refer to the skill's object/float params as {param}, e.g. holding({obj}) & lifted({obj},0.08).
Numbers are metres."""

REQUEST_SKILL_FIELDS = ("name", "card", "kinds", "params")
PARAM_FIELDS = ("name", "type", "doc", "lo", "hi", "choices")
SCENE_FIELDS = ("name", "category", "static", "container")


def _rest_tops(scene: SceneInfo) -> dict[str, float]:
    """Top height above the counter when resting: static fixtures from the scene layout, movable objects standing
    on the counter (= their height)."""
    try:
        from cove.envs.scenes import get_scene

        sc = get_scene(scene.scene)
        return {o.name: round(float(o.pos[2] + o.size[2] / 2 - sc.table_z), 4) if o.static
                else round(float(o.size[2]), 4) for o in sc.objects}
    except Exception:  # noqa: BLE001 (unknown scene: sizes only)
        return {}


def build_verifier_request(spec: SkillSpec, scene: SceneInfo, feedback: Sequence[str] = ()) -> dict[str, Any]:
    """The ONLY input a verifier gets. Built field by field from the whitelist (never ``asdict(spec)``)."""
    skill = {"name": str(spec.name), "card": str(spec.card), "kinds": [str(k) for k in spec.kinds],
             "params": [{k: (list(getattr(p, k)) if k == "choices" else getattr(p, k)) for k in PARAM_FIELDS}
                        for p in spec.params]}
    assert tuple(skill) == REQUEST_SKILL_FIELDS
    objs = [{k: getattr(o, k) for k in SCENE_FIELDS} for o in scene.objects]
    # geometry (boss 2026-12-02, after the near() audit): half extents + resting top height above the counter
    rest = _rest_tops(scene)
    for d_, o in zip(objs, scene.objects):
        d_["half_extents_m"] = [round(float(x) / 2, 4) for x in o.size]
        d_["rest_top_above_counter_m"] = rest.get(o.name, round(float(o.size[2]), 4))
    return {"skill": skill, "scene_objects": objs, "dsl": DSL_REFERENCE, "feedback": [str(f) for f in feedback]}


def author_only_strings(spec: SkillSpec) -> list[str]:
    """Texts only the author wrote (must never reach the verifier)."""
    out = [spec.notes] + list(spec.terminate.failure) + [t.gate for t in spec.reward]
    out += [json.dumps(t.args, sort_keys=True) for t in spec.reward if t.args]
    out += [c.after and json.dumps(c.after) or "" for c in spec.init_sampler.cases]
    out.append(spec.init_sampler.condition)
    return [s for s in out if s and len(s) >= 8 and s not in (spec.card, spec.name)]


def assert_no_author_leak(request: dict[str, Any], spec: SkillSpec) -> None:
    # dsl: fixed text; feedback: the verifier's OWN rejected predicate + validation messages about it
    blob = json.dumps({k: v for k, v in request.items() if k not in ("dsl", "feedback")}, sort_keys=True)
    assert request.get("dsl") == DSL_REFERENCE
    for s in author_only_strings(spec):
        if s in blob:
            raise AssertionError(f"author-only text leaked into the verifier request: {s[:60]!r}")


@runtime_checkable
class SuccessWriter(Protocol):
    """Writes a success-predicate template from a verifier request. ``identity()`` is unique per context."""

    name: str
    model: str

    def write(self, request: dict[str, Any], context: str) -> tuple[str, dict[str, Any]]: ...


def new_context() -> str:
    return "ctx-" + uuid.uuid4().hex[:10]


def writer_identity(role: str, model: str, context: str) -> str:
    return f"{role}:{model}#{context}"


class MockSuccessWriter:
    """No API: a table (skill name -> template) or a function of the request. Records every request."""

    def __init__(self, table: dict[str, str] | Callable[[dict[str, Any]], str], name: str = "mock-verifier",
                 model: str = "mock-sonnet"):
        self.table, self.name, self.model = table, name, model
        self.seen: list[dict[str, Any]] = []

    def write(self, request, context):
        self.seen.append(request)
        t = self.table(request) if callable(self.table) else self.table.get(request["skill"]["name"], "")
        return t, {"usd": 0.0}


class SonnetVerifier:
    """Claude Sonnet 5.5 as the independent verifier: one fresh request per attempt (system prompt + the
    whitelisted request; no conversation history, no author output). Paid; through the shared API ledger."""

    SYSTEM = (
        "You are an independent test writer for robot skills (a Franka arm at a kitchen counter). You did NOT "
        "design the skill and you will not see how it is rewarded or trained. From ONLY the skill's name, its "
        "one-sentence description and its parameters, write the success predicate that must hold in the FINAL "
        "simulator state if and only if the skill did what its description says. Be specific enough that doing "
        "nothing (or the typical starting situation) does not satisfy it, but do not demand more than the "
        "description promises.\n\n" + DSL_REFERENCE +
        "\n\nIf feedback about an earlier attempt is given, fix exactly those problems. Reply with JSON only: "
        "{\"success\": \"<template>\", \"rationale\": \"<one sentence>\"}.")
    SCHEMA = {"type": "object", "additionalProperties": False, "required": ["success", "rationale"],
              "properties": {"success": {"type": "string"}, "rationale": {"type": "string"}}}

    def __init__(self, cfg: Any = None, ledger: Any = None, client: Any = None, name: str = "sonnet-verifier"):
        from cove.planner import BudgetLedger, PlannerClient, PlannerConfig

        self.cfg = cfg or PlannerConfig.from_yaml(effort="medium", max_tokens=4000)
        self.api = PlannerClient(self.cfg, ledger or BudgetLedger(), client=client, purpose="skill_verifier")
        self.name, self.model = name, self.cfg.model
        self.seen: list[dict[str, Any]] = []

    def write(self, request, context):
        self.seen.append(request)
        res = self.api.call([{"type": "text", "text": self.SYSTEM}],
                            [{"type": "text", "text": json.dumps(request, sort_keys=True)}], self.SCHEMA,
                            tag=f"verify:{request['skill']['name']}:{context}")
        meta = {"usd": res.usd, "ok": res.ok, "error": res.error, "latency_s": res.latency_s}
        if not res.ok:
            return "", meta
        try:
            d = json.loads(res.text.strip())
            meta["rationale"] = str(d.get("rationale", ""))[:300]
            return str(d.get("success", "")), meta
        except ValueError:
            return "", {**meta, "error": "unparseable"}


# ------------------------------------------------------------------ validation of the verifier's output
SUCCESS_CODES = ("unknown_param", "unknown_predicate", "bad_predicate", "unknown_object", "success_missing",
                 "success_terminate_overlap", "success_vacuous", "success_unsatisfiable")


def check_success(spec: SkillSpec, success: str, scene: SceneInfo, init_states: StateSet = (),
                  reference_states: StateSet = (), cfg: SpecValidationConfig | None = None
                  ) -> tuple[list[Issue], dict[str, float]]:
    """Issues about ``success`` only (author-field problems are the author's): parse, params/objects,
    vacuity on init states, satisfiability on reference states, overlap with terminate."""
    s = with_success(spec, success, FieldProvenance("check", "verifier"))
    iss = [i for i in static_issues(s, scene, None, cfg) if i.code in SUCCESS_CODES and "success" in i.msg]
    stats: dict[str, float] = {}
    if not any(i.level == "error" for i in iss):
        more, stats = state_issues(s, scene, init_states, reference_states, cfg)
        iss += more
    return iss, stats


@dataclass
class VerifyResult:
    spec: SkillSpec | None  # with the verifier's success + provenance, or None (all attempts failed)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    same_model: bool = False
    usd: float = 0.0


def write_success(spec: SkillSpec, writer: SuccessWriter, scene: SceneInfo, init_states: StateSet = (),
                  reference_states: StateSet = (), max_retries: int = 2,
                  cfg: SpecValidationConfig | None = None) -> VerifyResult:
    """Ask ``writer`` for the success predicate of ``spec`` (whose ``success`` is ignored and never shown),
    validate it, retry with the validation feedback at most ``max_retries`` times."""
    ctx = new_context()
    ident = writer_identity("verifier", writer.model, ctx)
    authors = spec.writers(("card", "params", "reward", "init_sampler", "terminate", "duration_s"))
    if ident in authors or getattr(writer, "name", None) in authors:
        raise ValueError(f"verifier identity {ident!r} equals the skill author's (invariant)")
    author_models = {spec.provenance[f].model for f in ("card", "reward") if f in spec.provenance}
    same_model = writer.model in author_models
    blind = with_success(spec, "", FieldProvenance("", "verifier"))  # the verifier never sees any success text
    out = VerifyResult(None, same_model=same_model)
    feedback: list[str] = []
    for attempt in range(max_retries + 1):
        req = build_verifier_request(blind, scene, feedback)
        assert_no_author_leak(req, spec)
        text, meta = writer.write(req, ctx)
        out.usd += float(meta.get("usd", 0.0) or 0.0)
        iss, stats = check_success(spec, text, scene, init_states, reference_states, cfg) if text.strip() else \
            ([Issue("error", "success_missing", "empty reply")], {})
        errs = [str(i) for i in iss if i.level == "error"]
        out.attempts.append({"attempt": attempt, "success": text, "errors": errs, "stats": stats,
                             "meta": {k: v for k, v in meta.items() if k != "usd"}})
        if not errs:
            note = "same model as the author, separate context" if same_model else "independent model"
            prov = FieldProvenance(ident, "verifier", writer.model, time.strftime("%Y-%m-%dT%H:%M:%S"),
                                   f"{writer.name}; attempt {attempt}; {note}", ctx)
            out.spec = with_success(spec, text.strip(), prov)
            return out
        feedback = [f"your previous predicate {text!r} was rejected: " + "; ".join(errs)]
    return out


# ------------------------------------------------------------------ spot check against labeled rollouts
@dataclass
class LabeledState:
    params: dict[str, Any]
    state: SimState  # B = 1
    label: bool
    tag: str = ""  # start | mid | end + case name


@dataclass
class SpotCheck:
    n: int
    agreement: float
    tp: int
    fp: int
    fn: int
    tn: int
    errors: int = 0
    disagreements: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("n", "agreement", "tp", "fp", "fn", "tn", "errors", "disagreements")}


def spot_check(template: str, labeled: Sequence[LabeledState], scene: SceneInfo, max_listed: int = 12) -> SpotCheck:
    """Agreement of a predicate template with hand labels (evaluation errors count as disagreement)."""
    tp = fp = fn = tn = err = 0
    dis = []
    for k, x in enumerate(labeled):
        try:
            v = bool(check_batch(format_template(template, x.params), x.state, scene)[0])
        except (PredicateError, KeyError, ValueError):
            v, err = (not x.label), err + 1
        tp, fp = tp + (v and x.label), fp + (v and not x.label)
        fn, tn = fn + (not v and x.label), tn + (not v and not x.label)
        if v != x.label and len(dis) < max_listed:
            dis.append({"index": k, "tag": x.tag, "params": x.params, "label": x.label, "predicted": v})
    n = len(labeled)
    return SpotCheck(n, (tp + tn) / n if n else float("nan"), tp, fp, fn, tn, err, dis)


def labeled_states(sim: Any, teacher: Any, spec: SkillSpec, label_template: str, seed0: int = 8_000_000,
                   max_cases: int = 4, mid_frac: float = 0.4) -> list[LabeledState]:
    """Start / mid-chunk / end states of scripted rollouts of ``spec`` (privileged teacher controller named
    ``spec.controller``) from its init cases, labeled by ``label_template`` (the seed's hand-written done_when)."""
    from cove.skills.evaluate import prepare
    from cove.skills.runner import run_skill

    scene = sim.scene_info()
    ids = list(range(sim.num_envs))
    out: list[LabeledState] = []
    if spec.controller not in teacher:
        return out
    for k, case in enumerate(spec.init_sampler.start_cases(spec.name)[:max_cases]):
        params = {**spec.param_defaults, **case.params}
        for phase in ("mid", "end"):
            try:
                prepare(sim, case, teacher, ids, [seed0 + 1000 * k + i for i in ids])
            except (KeyError, ValueError):
                break
            st0 = sim.state()
            if phase == "mid":
                for e in ids:
                    out.append(_lab(params, st0, e, label_template, scene, f"start:{case.name}"))
            sk = teacher.make(spec.controller)
            T = max(1, int(spec.max_steps * mid_frac)) if phase == "mid" else spec.max_steps
            run_skill(sim, sk, ids, params, max_steps=T, stop_on_done=False)
            st = sim.state()
            for e in ids:
                out.append(_lab(params, st, e, label_template, scene, f"{phase}:{case.name}"))
    return out


def _lab(params, st, e, tmpl, scene, tag) -> LabeledState:
    s1 = st.select([e])
    return LabeledState(dict(params), s1, bool(check_batch(format_template(tmpl, params), s1, scene)[0]), tag)


def label_balance(labeled: Sequence[LabeledState]) -> float:
    return float(np.mean([x.label for x in labeled])) if labeled else float("nan")
