"""Skill AUTHORS (COVE step 2). Roles (user decision, supersedes the design note's assignment):

- AUTHOR = Muse Ember (``meta/muse-ember`` on OpenRouter, :class:`EmberAuthor`) when ``$OPENROUTER_API_KEY`` is
  set, else Claude Sonnet 5.5 in its own context (:class:`SonnetAuthor`). The author writes card, params,
  reward terms, init sampler and terminate - NOT ``success``: drafts come back with ``success = ""`` and any
  success / done_when text an author volunteers is discarded (recorded in ``last``).
- VERIFIER = Sonnet 5.5 in a fresh context (cove/coevolve/verifier.py) writes ``success``.

Ember is the weaker model, so every draft goes through schema parsing + ``cove.skills.spec.static_issues``
with a bounded retry (errors fed back); invalid drafts are dropped, never trained. Every paid call goes through
the shared budget ledger. ``MockAuthor``: no API (tests).
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from typing import Any, Protocol, Sequence, runtime_checkable

from cove.core.types import ParamSpec, SceneInfo, SkillCard
from cove.skills.rl.rewards import TERMS
from cove.skills.spec import (AUTHOR_FIELDS, DISTURBANCE_KINDS, FieldProvenance, InitCase, InitSampler, RewardTerm,
                              SkillSpec, Terminate, static_issues)

from .verifier import DSL_REFERENCE, new_context, writer_identity

DSL_DOC = DSL_REFERENCE  # backwards-compatible name


@runtime_checkable
class Author(Protocol):
    name: str
    model: str

    def propose(self, report: dict[str, Any], cards: Sequence[SkillCard], controllers: dict[str, SkillCard],
                n: int, **kw: Any) -> list[SkillSpec]: ...


def term_vocabulary_text() -> str:
    lines = []
    for t in TERMS.values():
        args = [f"{o}=<object param>" for o in t.objects] + \
               [f"{a}=<number or float param>{'' if d is None else f' (default {d})'}" for a, d in t.floats]
        lines.append(f"  {t.name}({', '.join(args)}) [{t.mode}]: {t.doc}")
    return "\n".join(lines)


def _val(v: Any) -> Any:
    if not isinstance(v, str):
        return v
    try:
        return float(v) if v.strip() and v.strip().lstrip("-").replace(".", "", 1).isdigit() else v
    except ValueError:
        return v


def _nv(xs: Any) -> dict[str, Any]:
    if isinstance(xs, dict):
        return {k: _val(v) for k, v in xs.items()}
    return {x["name"]: _val(x["value"]) for x in xs or []}


def draft_from_json(d: dict[str, Any], level: str, prov: dict[str, FieldProvenance]) -> tuple[SkillSpec, list[str]]:
    """Author JSON -> draft SkillSpec (success empty). Returns (draft, notes about discarded fields)."""
    notes = [f"discarded author-written {k!r} (the verifier writes success)" for k in ("success", "done_when")
             if d.get(k)]
    params = [ParamSpec(p["name"], p["type"], p.get("doc", ""), tuple(p.get("choices", ()) or ()),
                        p.get("lo"), p.get("hi")) for p in d["params"]]
    cases = []
    for c in d.get("init_cases", []):
        dist = c.get("disturb") or None
        if dist:
            dist = {"kind": dist["kind"], "target": dist.get("target") or None,
                    "magnitude": float(dist.get("magnitude", 1.0)), "direction": None}
        cases.append(InitCase(_nv(c.get("params", [])), [(a["skill"], _nv(a.get("params", []))) for a in c.get("after", [])],
                              dist, int(c.get("settle", 0) or 0), float(c.get("weight", 1.0) or 1.0)))
    mix = d.get("init_mix") or {}
    ini = InitSampler(d["precondition"], cases, float(mix.get("reset_prob", 0.3)),
                      float(mix.get("interrupt_prob", 0.3)), float(mix.get("disturb_prob", 0.3)))
    reward = [RewardTerm(r["term"], float(r["weight"]), _nv(r.get("args", [])), r.get("gate", "") or "")
              for r in d.get("reward", [])]
    term = d.get("terminate") or {}
    ctrl = d.get("controller") or None
    spec = SkillSpec(d["name"], d["card"], params, list(d["kinds"]), ini, "", reward,
                     Terminate(list(term.get("failure", [])), int(term.get("timeout_steps", 100))),
                     tuple(float(x) for x in d["duration_s"]), level=level, source="authored",
                     controller=None if ctrl in (None, "", "none") else ctrl,
                     param_defaults={k: float(v) for k, v in _nv(d.get("param_defaults", [])).items()
                                     if isinstance(v, float)},
                     provenance=dict(prov), notes=str(d.get("notes", "")))
    return spec, notes


_NVS = {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["name", "value"],
                                   "properties": {"name": {"type": "string"}, "value": {"type": "string"}}}}
AUTHOR_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["skills"],
    "properties": {"skills": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["name", "card", "kinds", "params", "precondition", "init_cases", "init_mix", "reward",
                     "terminate", "duration_s", "controller", "param_defaults", "notes"],
        "properties": {
            "name": {"type": "string"}, "card": {"type": "string"},
            "kinds": {"type": "array", "items": {"type": "string", "enum": ["progress", "recovery"]}},
            "params": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["name", "type", "doc"],
                "properties": {"name": {"type": "string"}, "type": {"type": "string", "enum": ["object", "float"]},
                               "doc": {"type": "string"}, "lo": {"type": "number"}, "hi": {"type": "number"}}}},
            "precondition": {"type": "string"},
            "init_cases": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["params", "after", "settle"],
                "properties": {"params": _NVS, "settle": {"type": "integer"},
                               "after": {"type": "array", "items": {
                                   "type": "object", "additionalProperties": False, "required": ["skill", "params"],
                                   "properties": {"skill": {"type": "string"}, "params": _NVS}}},
                               "disturb": {"type": "object", "additionalProperties": False, "required": ["kind"],
                                           "properties": {"kind": {"type": "string", "enum": list(DISTURBANCE_KINDS)},
                                                          "target": {"type": "string"},
                                                          "magnitude": {"type": "number"}}}}}},
            "init_mix": {"type": "object", "additionalProperties": False,
                         "required": ["reset_prob", "interrupt_prob", "disturb_prob"],
                         "properties": {k: {"type": "number"} for k in ("reset_prob", "interrupt_prob", "disturb_prob")}},
            "reward": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["term", "weight", "args", "gate"],
                "properties": {"term": {"type": "string", "enum": sorted(TERMS)}, "weight": {"type": "number"},
                               "args": _NVS, "gate": {"type": "string"}}}},
            "terminate": {"type": "object", "additionalProperties": False, "required": ["failure", "timeout_steps"],
                          "properties": {"failure": {"type": "array", "items": {"type": "string"}},
                                         "timeout_steps": {"type": "integer"}}},
            "duration_s": {"type": "array", "items": {"type": "number"}},
            "controller": {"type": "string"}, "param_defaults": _NVS, "notes": {"type": "string"},
        }}}},
}


def _card_line(c: SkillCard) -> str:
    ps = ", ".join(f"{p.name}:{p.type}" for p in c.params)
    return f"- {c.name}({ps}) [{'/'.join(c.kinds)}]: {c.card} | pre: {c.precondition}"


class _LLMAuthor:
    """Shared prompt, parsing, validation and bounded retry. Subclasses implement ``_ask``."""

    SYSTEM = (
        "You design new robot skills for a skill library used by a Franka arm at a kitchen counter. A fast "
        "decision model picks among grounded skill options using only each skill's one-sentence card, so cards "
        "must be concrete and distinguishable. Propose skills that close the vocabulary gaps described in the "
        "diagnosis (states where no existing option succeeds), not near-duplicates of existing skills.\n\n"
        "You write the SPEC; a fixed RL recipe trains it. You do NOT write the success check: an independent "
        "verifier writes it later from your card and params alone, so the card must say exactly what is true "
        "when the skill has succeeded. Never include a success / done_when field.\n\n"
        "For each skill give: name (snake_case), card, kinds (progress/recovery), params (object params refer to "
        "scene objects; float params need lo/hi), precondition (predicate DSL template: the initiation set), "
        "init_cases (start states: params grounding + 'after' = existing skills to run first from a reset, "
        "optional disturbance + settle steps), init_mix probabilities, reward (weighted terms from the fixed "
        "vocabulary only; object args name an object param, float args a number or a float param; optional "
        "gate = DSL template), terminate (failure DSL templates + timeout_steps at 50 Hz), duration_s [lo, hi] "
        "seconds (hi <= timeout), controller (an existing scripted controller name to adapt, or 'none' for RL), "
        "param_defaults, notes.\n\nReward term vocabulary:\n{terms}\n\n" + DSL_REFERENCE +
        "\n\nReply with JSON only: {{\"skills\": [...]}}; params/args/param_defaults are lists of "
        "{{\"name\": ..., \"value\": \"...\"}} pairs.")

    name = "llm-author"
    model = "?"
    role_note = ""

    def __init__(self, level: str = "mid", max_retries: int = 2):
        self.level, self.max_retries = level, int(max_retries)
        self.last: dict[str, Any] = {}

    def system(self) -> str:
        return self.SYSTEM.replace("{terms}", term_vocabulary_text()).replace("{{", "{").replace("}}", "}")

    def build_content(self, report: dict[str, Any], cards: Sequence[SkillCard], controllers: dict[str, SkillCard],
                      n: int, scene_objects: Sequence[str] = ()) -> str:
        diag = {"summary": report.get("summary", []), "vocab_gap": {
            "frac": report.get("vocab_gap", {}).get("frac"), "by": report.get("vocab_gap", {}).get("by"),
            "examples": report.get("vocab_gap", {}).get("examples", [])[:8]},
            "skills": report.get("skills", {}), "confusable_pairs": report.get("confusable_pairs", [])[:8]}
        return "\n".join([
            f"Propose up to {n} new skills.", "", "Current library:", *[_card_line(c) for c in cards], "",
            "Scripted controllers available as controller:", *[_card_line(c) for c in controllers.values()], "",
            f"Scene objects: {', '.join(scene_objects)}", "", "Diagnosis (JSON):", json.dumps(diag, default=str)[:20000]])

    def _ask(self, system: str, text: str, tag: str) -> tuple[str, dict[str, Any]]:
        raise NotImplementedError

    def propose(self, report, cards, controllers, n, scene_objects: Sequence[str] = (),
                scene: SceneInfo | None = None, existing: set[str] | None = None) -> list[SkillSpec]:
        ctx = new_context()
        ident = writer_identity("author", self.model, ctx)
        base = self.build_content(report, cards, controllers, n, scene_objects)
        names = {c.name for c in cards}
        good: dict[str, SkillSpec] = {}
        attempts, feedback, usd = [], "", 0.0
        for attempt in range(self.max_retries + 1):
            text = base + (f"\n\nYour previous reply had problems; fix them and resend ALL skills:\n{feedback}"
                           if feedback else "")
            raw, meta = self._ask(self.system(), text, f"propose:{attempt}")
            usd += float(meta.get("usd", 0.0) or 0.0)
            rec: dict[str, Any] = {"attempt": attempt, "ok": meta.get("ok", True), "error": meta.get("error"),
                                   "drafts": []}
            from .muse import parse_json

            data = parse_json(raw) if raw else None
            if not isinstance(data, dict) or not isinstance(data.get("skills"), list):
                rec["error"] = rec["error"] or "reply is not {\"skills\": [...]}"
                attempts.append(rec)
                feedback = "- the reply was not JSON of the form {\"skills\": [...]}"
                continue
            probs = []
            now = time.strftime("%Y-%m-%dT%H:%M:%S")
            prov = {f: FieldProvenance(ident, "author", self.model, now, self.role_note, ctx) for f in AUTHOR_FIELDS}
            for d in data["skills"][:n]:
                try:
                    spec, notes = draft_from_json(d, self.level, prov)
                except (KeyError, TypeError, ValueError, AttributeError) as e:  # off-schema -> rejected, logged
                    probs.append(f"- {d.get('name', '?') if isinstance(d, dict) else '?'}: malformed ({type(e).__name__}: {e})")
                    rec["drafts"].append({"name": d.get("name") if isinstance(d, dict) else None, "parse_error": str(e)})
                    continue
                errs = [str(i) for i in static_issues(spec, scene, existing, require_success=False)
                        if i.level == "error"]
                if spec.name in names:
                    errs.append(f"error:name_taken: {spec.name!r} already in the library")
                rec["drafts"].append({"name": spec.name, "errors": errs, "discarded": notes})
                if errs:
                    probs.append(f"- {spec.name}: " + "; ".join(errs))
                elif spec.name not in good:
                    good[spec.name] = spec
            attempts.append(rec)
            if not probs or len(good) >= n:
                break
            feedback = "\n".join(probs)
        self.last = {"author": self.name, "model": self.model, "identity": ident, "attempts": attempts, "usd": usd}
        return list(good.values())[:n]


class EmberAuthor(_LLMAuthor):
    """Muse Ember on OpenRouter (cheap, high volume). Key from $OPENROUTER_API_KEY only (OpenRouterClient)."""

    role_note = "author: Muse Ember (OpenRouter)"

    def __init__(self, client: Any = None, cfg: Any = None, ledger: Any = None, transport: Any = None,
                 name: str = "ember-author", level: str = "mid", max_retries: int = 2):
        from .muse import MuseConfig, OpenRouterClient

        super().__init__(level, max_retries)
        if client is None:
            c = cfg or MuseConfig.from_yaml()
            c = replace(c, max_tokens=max(c.max_tokens, 8000))
            client = OpenRouterClient(c, ledger, transport, purpose="skill_author")
        self.client, self.name, self.model = client, name, client.cfg.model

    def _ask(self, system, text, tag):
        res = self.client.chat([{"role": "system", "content": system}, {"role": "user", "content": text}], tag=tag)
        return res.text, {"usd": res.usd, "ok": res.ok, "error": res.error}


class SonnetAuthor(_LLMAuthor):
    """Claude Sonnet 5.5 author (fallback without an OpenRouter key; its own context)."""

    role_note = "author: Sonnet 5.5 (no OpenRouter key; verifier is a separate Sonnet context)"

    def __init__(self, cfg: Any = None, ledger: Any = None, client: Any = None, name: str = "sonnet-author",
                 level: str = "mid", max_retries: int = 2):
        from cove.planner import BudgetLedger, PlannerClient, PlannerConfig

        super().__init__(level, max_retries)
        self.cfg = cfg or PlannerConfig.from_yaml(effort="medium", max_tokens=16000)
        self.api = PlannerClient(self.cfg, ledger or BudgetLedger(), client=client, purpose="skill_author")
        self.name, self.model = name, self.cfg.model

    def _ask(self, system, text, tag):
        res = self.api.call([{"type": "text", "text": system}], [{"type": "text", "text": text}], AUTHOR_SCHEMA,
                            tag=tag)
        return (res.text if res.ok else ""), {"usd": res.usd, "ok": res.ok, "error": res.error}


def make_author(level: str = "mid", ledger: Any = None, muse_cfg: Any = None) -> _LLMAuthor:
    """Ember when $OPENROUTER_API_KEY is set (config ``coevolve.author: auto|ember|sonnet``), else Sonnet."""
    import os

    import yaml
    from pathlib import Path

    from .muse import MuseConfig

    mc = muse_cfg or MuseConfig.from_yaml()
    conf = (yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/eval.yaml").read_text()) or {})
    choice = (conf.get("coevolve") or {}).get("author", "auto")
    retries = int((conf.get("coevolve") or {}).get("author_max_retries", 2))
    if choice == "ember" or (choice == "auto" and os.environ.get(mc.api_key_env)):
        return EmberAuthor(cfg=mc, ledger=ledger, level=level, max_retries=retries)
    return SonnetAuthor(ledger=ledger, level=level, max_retries=retries)


class MockAuthor:
    """Returns pre-baked drafts (tests). Any success text on them is discarded (author never writes success)."""

    def __init__(self, specs: Sequence[SkillSpec], name: str = "mock-author", model: str = "mock-ember"):
        self.specs, self.name, self.model = list(specs), name, model
        self.last: dict[str, Any] = {}

    def propose(self, report, cards, controllers, n, **kw) -> list[SkillSpec]:
        ctx = new_context()
        ident = writer_identity("author", self.model, ctx)
        prov = {f: FieldProvenance(ident, "author", self.model, time.strftime("%Y-%m-%dT%H:%M:%S"), "mock", ctx)
                for f in AUTHOR_FIELDS}
        out = []
        for s in self.specs[:n]:
            s = SkillSpec.from_dict(s.to_dict())
            out.append(replace(s, success="", source="authored", provenance=dict(prov)))
        self.last = {"author": self.name, "identity": ident,
                     "discarded_success": [s.name for s in self.specs[:n] if s.success]}
        return out


class MockVerifierAuthor:
    """Back-compat test helper: a fixed table of success templates written from card text only."""

    def __init__(self, checks: dict[str, str], name: str = "mock-verifier", model: str = "mock-sonnet"):
        from .verifier import MockSuccessWriter

        self._w = MockSuccessWriter(checks, name, model)
        self.name, self.model = name, model

    @property
    def seen(self) -> list[dict[str, Any]]:
        return self._w.seen

    def write(self, request, context):
        return self._w.write(request, context)
