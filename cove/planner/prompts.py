"""Planner prompts. Ordering is cache-friendly:

  system  [static instructions + mode text + schema notes][skill cards]  <- breakpoint 1 (per run)
  user    [goal + scene vocabulary + candidate list]                     <- breakpoint 2 (per episode)
          [refresh context][left image][right image]                     (per call, uncached)

Nothing volatile (time, step, IDs that change per call) may appear before a breakpoint.
"""
from __future__ import annotations

from typing import Any, Sequence

from cove.core.types import SkillCard

from cove.planner.candidates import CandidateSet, VocabEntry

SYSTEM_CORE = """\
You are the task planner for a single Franka arm working at a table. You see only the robot's \
egocentric stereo head-camera images (left and right, ~6.5 cm baseline) and a text goal; you get no \
object poses. You are called every 1-2 s.

Each call you return the option set for the next 1-2 s: the current subgoal, checkpoints, and about \
{n_options} options. A fast local decision model (the Arbiter) runs at 8 Hz and chooses among your \
options; it cannot ask you anything until your next refresh. So pre-load options for what could happen \
in the next few seconds, not only the next step:
- progress options advance the current subgoal (and possibly the step after it);
- recovery options handle likely failures from the current state: missed or slipping grasps, drops, \
tipped or pushed objects, a moved target, the arm bumped off course.

{mix}

Rules:
- Choose options only from the CANDIDATES list.{id_rule}
- escalate_replan and retreat_and_hold are always added for you; do not list them.
- Prefer options that fit what you see now. Do not offer a skill whose preconditions clearly cannot \
become true within a few seconds.
- subgoal: one short sentence. checkpoints: 1-4 predicates in the same DSL as the skills' \
"done when" conditions (e.g. holding(mug_0)), in the order they should become true.
- Reply with JSON only, matching the schema."""

MIX_TEXT = {
    "free": "Choose the progress/recovery mix yourself. Roughly half and half is a loose hint, not a rule: "
            "lean towards recovery when the situation looks fragile, towards progress when it looks stable.",
    "progress_only": "Offer progress options only (no recovery options).",
    "forced_5050": "Offer exactly {half} progress options and exactly {half} recovery options.",
}

IDS_RULE = " Refer to them by ID (e.g. c012) and put each ID in the list of the role it plays here."
FULL_RULE = (" Write each option as skill + params. Object params must name objects from the SCENE list; "
             "numeric params must stay in the skill's range. Tagged roles: [p] progress, [r] recovery.")

IDS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "subgoal": {"type": "string"},
        "checkpoints": {"type": "array", "items": {"type": "string"}},
        "progress": {"type": "array", "items": {"type": "string"}},
        "recovery": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["subgoal", "checkpoints", "progress", "recovery"],
    "additionalProperties": False,
}

FULL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "subgoal": {"type": "string"},
        "checkpoints": {"type": "array", "items": {"type": "string"}},
        "options": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string"},
                    "kind": {"type": "string", "enum": ["progress", "recovery"]},
                    "params": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"name": {"type": "string"}, "value": {"type": "string"}},
                            "required": ["name", "value"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["skill", "kind", "params"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["subgoal", "checkpoints", "options"],
    "additionalProperties": False,
}

SCHEMA_HINT = {
    "ids": 'Schema: {"subgoal": str, "checkpoints": [str], "progress": [candidate_id], "recovery": [candidate_id]}',
    "full": 'Schema: {"subgoal": str, "checkpoints": [str], "options": [{"skill": str, "kind": "progress"|"recovery", '
            '"params": [{"name": str, "value": str}]}]}',
}


def n_free(target_options: int) -> int:
    return max(1, target_options - 2)


def mix_text(mode: str, target_options: int) -> str:
    return MIX_TEXT[mode].format(half=n_free(target_options) // 2)


def skill_card_text(skills: Sequence[SkillCard]) -> str:
    lines = ["SKILL LIBRARY"]
    for s in sorted(skills, key=lambda s: s.name):
        params = ", ".join(_param_sig(p) for p in s.params)
        lines.append(f"- {s.name}({params}) roles={'/'.join(s.kinds)}: {s.card} "
                     f"Needs: {s.precondition}. Done when: {s.done_when}.")
    return "\n".join(lines)


def _param_sig(p: Any) -> str:
    if p.type == "enum":
        return f"{p.name}:{'|'.join(p.choices)}"
    if p.type == "float" and p.lo is not None and p.hi is not None:
        return f"{p.name}:float[{p.lo:g},{p.hi:g}]"
    return f"{p.name}:{p.type}"


def system_blocks(skills: Sequence[SkillCard], mode: str, output_mode: str, target_options: int,
                  cache_ttl: str = "5m") -> list[dict[str, Any]]:
    core = SYSTEM_CORE.format(
        n_options=n_free(target_options), mix=mix_text(mode, target_options),
        id_rule=IDS_RULE if output_mode == "ids" else FULL_RULE,
    ) + "\n" + SCHEMA_HINT[output_mode]
    cc: dict[str, Any] = {"type": "ephemeral"}
    if cache_ttl == "1h":
        cc["ttl"] = "1h"
    return [
        {"type": "text", "text": core},
        {"type": "text", "text": skill_card_text(skills), "cache_control": cc},
    ]


def episode_block(goal: str, vocab: Sequence[VocabEntry], cands: CandidateSet,
                  cache_ttl: str = "5m") -> dict[str, Any]:
    scene = ", ".join(f"{v.name} ({v.category})" for v in sorted(vocab, key=lambda v: v.name))
    text = (f"GOAL: {goal}\nSCENE: {scene}\n"
            f"CANDIDATES (id skill(params) [roles: p=progress r=recovery]):\n{cands.prompt_text()}")
    cc: dict[str, Any] = {"type": "ephemeral"}
    if cache_ttl == "1h":
        cc["ttl"] = "1h"
    return {"type": "text", "text": text, "cache_control": cc}


def call_block(reason: str, previous_subgoal: str | None, previous_ids: Sequence[str] = ()) -> dict[str, Any]:
    lines = [f"Refresh reason: {reason}."]
    if previous_subgoal:
        lines.append(f"Previous subgoal: {previous_subgoal}")
    if previous_ids:
        lines.append(f"Previous options: {' '.join(previous_ids)}")
    lines.append("Current head-camera images follow (left, then right).")
    return {"type": "text", "text": "\n".join(lines)}
