"""Code-side enumeration of grounded candidate options; the planner only curates.

Layers 1-2 must not receive privileged state, so the scene vocabulary carries
object *names, categories and static affordance flags only* (no poses, no
sizes). Enumeration is deterministic and precondition-agnostic: whether a
candidate makes sense right now is the planner's call.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from cove.core.types import (
    ESCALATE_SKILL,
    SAFE_SKILL,
    Option,
    OptionKind,
    OptionSet,
    ParamSpec,
    SceneInfo,
    SkillCard,
)

ESCALATE_ID = "c000"
SAFE_ID = "c001"
MANDATORY_IDS = (ESCALATE_ID, SAFE_ID)

# Object-typed params whose name marks them as a destination/container slot.
DEST_PARAM_NAMES = frozenset({"dest", "destination", "target", "container", "into", "on", "place_on", "support"})

ESCALATE_CARD = "Stop and ask the planner for a new plan; use when no offered option fits the situation."
SAFE_CARD_DEFAULT = "Lift the gripper clear of everything and hold still until a new plan arrives."


@dataclass(frozen=True)
class VocabEntry:
    """Non-privileged scene vocabulary: what the planner may know about an object."""

    name: str
    category: str
    graspable: bool = True
    container: bool = False
    static: bool = False


def vocab_from_scene(scene: SceneInfo) -> tuple[VocabEntry, ...]:
    """Strip a SceneInfo down to names/categories/flags (drops sizes; SceneInfo has no poses)."""
    return tuple(
        VocabEntry(o.name, o.category, graspable=o.graspable, container=o.container, static=o.static)
        for o in scene.objects
    )


@dataclass(frozen=True, eq=False)
class Candidate:
    id: str
    skill: str
    params: dict[str, Any]
    kinds: tuple[OptionKind, ...]
    card: str
    done_when: str

    def key(self) -> tuple[str, str]:
        return (self.skill, _params_key(self.params))

    def prompt_line(self) -> str:
        args = ",".join(f"{k}={_fmt(v)}" for k, v in self.params.items())
        tag = "/".join(k[0] for k in self.kinds)  # p, r, p/r
        return f"{self.id} {self.skill}({args}) [{tag}]"

    def to_option(self, option_id: str, kind: OptionKind) -> Option:
        return Option(
            id=option_id, skill=self.skill, kind=kind, params=dict(self.params),
            card=self.card, done_when=self.done_when,
        )


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _params_key(params: dict[str, Any]) -> str:
    return ",".join(f"{k}={_fmt(params[k])}" for k in sorted(params))


_TEMPLATE_RE = re.compile(r"\{(\w+)\}")


def fill_template(template: str, params: dict[str, Any]) -> str:
    """Replace ``{name}`` slots with param values; unknown slots are left as-is."""
    return _TEMPLATE_RE.sub(lambda m: _fmt(params[m.group(1)]) if m.group(1) in params else m.group(0), template)


def ground(skill: SkillCard, params: dict[str, Any], cid: str = "") -> Candidate:
    args = ", ".join(f"{k}={_fmt(v)}" for k, v in params.items())
    card = f"{skill.card} ({args})" if args else skill.card
    return Candidate(cid, skill.name, dict(params), tuple(skill.kinds), card, fill_template(skill.done_when, params))


def _object_pool(spec: ParamSpec, vocab: Sequence[VocabEntry]) -> list[str]:
    doc = spec.doc.lower()
    if spec.name in DEST_PARAM_NAMES or "container" in doc or "destination" in doc:
        pool = [v.name for v in vocab if v.container]
    else:
        pool = [v.name for v in vocab if v.graspable and not v.static]
    return sorted(pool or [v.name for v in vocab])


def _param_values(spec: ParamSpec, vocab: Sequence[VocabEntry]) -> list[Any] | None:
    """Values to enumerate for one param; None => leave to the skill default."""
    if spec.type == "object":
        return _object_pool(spec, vocab)
    if spec.type == "enum":
        return list(spec.choices) or None
    if spec.type == "float" and spec.lo is not None and spec.hi is not None:
        return [round((spec.lo + spec.hi) / 2.0, 4)]
    return None  # vec3 / unbounded float: skill default (full-JSON mode may set them)


def enumerate_skill(skill: SkillCard, vocab: Sequence[VocabEntry]) -> list[dict[str, Any]]:
    names, value_lists = [], []
    for spec in skill.params:
        vals = _param_values(spec, vocab)
        if vals is None:
            continue
        names.append(spec.name)
        value_lists.append(vals)
    out = []
    obj_slots = [i for i, n in enumerate(names) if any(s.name == n and s.type == "object" for s in skill.params)]
    for combo in itertools.product(*value_lists):
        objs = [combo[i] for i in obj_slots]
        if len(set(objs)) != len(objs):  # same object in two slots
            continue
        out.append(dict(zip(names, combo)))
    return out


def mandatory_candidates(skills: Iterable[SkillCard]) -> tuple[Candidate, Candidate]:
    lib = {s.name: s for s in skills}
    esc = Candidate(ESCALATE_ID, ESCALATE_SKILL, {}, ("escalate",), ESCALATE_CARD, "true")
    safe_card = lib.get(SAFE_SKILL)
    safe = Candidate(
        SAFE_ID, SAFE_SKILL, {}, ("recovery",),
        safe_card.card if safe_card else SAFE_CARD_DEFAULT,
        fill_template(safe_card.done_when, {}) if safe_card else "~holding(any)",
    )
    return esc, safe


@dataclass
class CandidateSet:
    candidates: list[Candidate]
    truncated: int = 0  # how many were dropped by the cap
    by_id: dict[str, Candidate] = field(init=False)
    by_key: dict[tuple[str, str], Candidate] = field(init=False)

    def __post_init__(self) -> None:
        self.by_id = {c.id: c for c in self.candidates}
        self.by_key = {c.key(): c for c in self.candidates}

    def __len__(self) -> int:
        return len(self.candidates)

    def prompt_text(self) -> str:
        return "\n".join(c.prompt_line() for c in self.candidates if c.id not in MANDATORY_IDS)


def enumerate_candidates(
    skills: Sequence[SkillCard],
    vocab: Sequence[VocabEntry],
    max_candidates: int = 240,
    include_held_out: bool = True,
) -> CandidateSet:
    """Skill library x scene vocabulary -> deterministic, capped candidate list.

    Order: the two mandatory options (c000 escalate, c001 retreat), then a
    round-robin over skills sorted by name, each skill's groundings sorted by
    params, so that a cap keeps every skill represented.
    """
    vocab = sorted(vocab, key=lambda v: v.name)
    esc, safe = mandatory_candidates(skills)
    per_skill: list[tuple[SkillCard, list[dict[str, Any]]]] = []
    for s in sorted(skills, key=lambda s: s.name):
        if s.name in (ESCALATE_SKILL, SAFE_SKILL) or (s.held_out and not include_held_out):
            continue
        groundings = sorted(enumerate_skill(s, vocab), key=_params_key)
        if groundings:
            per_skill.append((s, groundings))
    ordered: list[tuple[SkillCard, dict[str, Any]]] = []
    for row in itertools.zip_longest(*[[(s, p) for p in g] for s, g in per_skill]):
        ordered.extend(x for x in row if x is not None)
    budget = max(0, max_candidates - 2)
    kept, truncated = ordered[:budget], max(0, len(ordered) - budget)
    # Re-sort kept ones by skill then params for a readable, stable prompt.
    kept.sort(key=lambda sp: (sp[0].name, _params_key(sp[1])))
    cands = [esc, safe] + [ground(s, p, f"c{i + 2:03d}") for i, (s, p) in enumerate(kept)]
    return CandidateSet(cands, truncated)


def assemble_option_set(
    goal: str,
    subgoal: str,
    chosen: Sequence[tuple[Candidate, OptionKind]],
    mandatory: tuple[Candidate, Candidate],
    checkpoints: Sequence[str] = (),
    created_step: int = 0,
    max_options: int = 40,
    meta: dict[str, Any] | None = None,
) -> OptionSet:
    """Dedupe, cap, append retreat_and_hold + escalate_replan, assign o-IDs."""
    seen: set[tuple[str, str]] = set()
    picked: list[tuple[Candidate, OptionKind]] = []
    for cand, kind in chosen:
        if cand.skill in (ESCALATE_SKILL, SAFE_SKILL) or cand.key() in seen:
            continue
        seen.add(cand.key())
        picked.append((cand, kind))
    picked = picked[: max(0, max_options - 2)]
    esc, safe = mandatory
    picked += [(safe, "recovery"), (esc, "escalate")]
    options = [c.to_option(f"o{i:02d}", k) for i, (c, k) in enumerate(picked)]
    m = dict(meta or {})
    m["candidate_ids"] = {o.id: c.id for o, (c, _) in zip(options, picked) if c.id}
    m["n_progress"] = sum(1 for o in options if o.kind == "progress")
    m["n_recovery"] = sum(1 for o in options if o.kind == "recovery" and o.skill != SAFE_SKILL)
    return OptionSet(goal=goal, subgoal=subgoal, options=options, checkpoints=list(checkpoints),
                     created_step=created_step, planner_meta=m)


def mix_counts(os_: OptionSet) -> tuple[int, int]:
    """(progress, recovery) counts excluding the two mandatory options."""
    p = sum(1 for o in os_.options if o.kind == "progress")
    r = sum(1 for o in os_.options if o.kind == "recovery" and o.skill != SAFE_SKILL)
    return p, r
