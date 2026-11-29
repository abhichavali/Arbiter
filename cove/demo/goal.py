"""Free-text prompt -> a goal the stack can actually run, over the scene's objects and the skill library.

Three honest outcomes (shown in the UI as-is):

- ``trained``    the prompt is one of the 4 task families the Arbiter was trained on (put_mug_in_bin,
                 stack_blocks, mug_on_plate, block_to_shelf) with exactly that task's objects.
- ``outside``    expressible as "move <graspable object> into / onto <target>" with the existing skills
                 (reach_above, grasp, lift, carry_above, place_in / stack_on, recovery skills) but NOT one of
                 the trained families (other object, other target): runs best-effort, labelled
                 "outside trained tasks".
- ``impossible`` not expressible with this scene's objects and these skills (the reason is shown).

The parse uses ONE Sonnet call (text only: the prompt, the object list with their colour/noun descriptions,
the skill names; no images, no simulator state) through ``cove.planner.PlannerClient`` (budget ledger). Without
an API key / for the CPU mock test a keyword parser is used instead (``parser="rules"``) and says so.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from cove.envs.scenes import Subgoal, TaskSpec

TRAINED = {
    "put_mug_in_bin": ("mug_0", "bin_0", "in"),
    "stack_blocks": ("block_0", "block_1", "stack"),
    "mug_on_plate": ("mug_0", "plate_0", "on"),
    "block_to_shelf": ("block_1", "shelf_zone_0", "in"),
}
CUSTOM_PREFIX = "demo__"


@dataclass
class ParsedGoal:
    status: str  # trained | outside | impossible
    task: str | None = None  # task name to run (trained family or demo__<obj>__<rel>__<dest>)
    obj: str | None = None
    dest: str | None = None
    relation: str | None = None
    goal_text: str = ""
    explanation: str = ""
    parser: str = "rules"
    usd: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, "task": self.task, "obj": self.obj, "dest": self.dest,
                "relation": self.relation, "goal_text": self.goal_text, "explanation": self.explanation,
                "parser": self.parser, "usd": round(self.usd, 5),
                "label": {"trained": "trained task family", "outside": "outside trained tasks (best-effort)",
                          "impossible": "cannot be expressed with this scene + skill library"}[self.status]}


# --------------------------------------------------------------------------
# Custom (outside-trained) tasks: same template as the trained families
# --------------------------------------------------------------------------
def custom_name(obj: str, rel: str, dest: str) -> str:
    return f"{CUSTOM_PREFIX}{obj}__{rel}__{dest}"


def parse_custom_name(name: str) -> tuple[str, str, str] | None:
    if not name.startswith(CUSTOM_PREFIX):
        return None
    parts = name[len(CUSTOM_PREFIX):].split("__")
    return (parts[0], parts[1], parts[2]) if len(parts) == 3 else None


def relation_for(dest_category: str) -> str:
    if dest_category == "block":
        return "stack"
    if dest_category in ("plate",):
        return "on"
    return "in"  # bin, zone, bowl


def custom_task(obj: str, rel: str, dest: str, orientable: bool) -> tuple[TaskSpec, list, list]:
    """(TaskSpec, plan steps, recovery steps) for "move obj into/onto dest", mirroring the trained families."""
    g0 = f"holding({obj})" + (f" & ~tipped({obj})" if orientable else "")
    if rel == "stack":
        final = f"on({obj},{dest}) & ~holding(any)"
        sg = (Subgoal(f"Grasp the {{{obj}}}.", f"holding({obj})"),
              Subgoal(f"Hold the {{{obj}}} above the {{{dest}}}.", f"holding({obj}) & above({obj},{dest},0.005)"),
              Subgoal(f"Place the {{{obj}}} on the {{{dest}}}.", final))
        goal = f"Stack the {{{obj}}} on the {{{dest}}}."
        place = ["stack_on", {"obj": obj, "base": dest}]
    else:
        final = (f"on({obj},{dest}) & upright({obj}) & ~holding(any)" if rel == "on" and orientable else
                 f"on({obj},{dest}) & ~holding(any)" if rel == "on" else f"in({obj},{dest}) & ~holding(any)")
        verb = "on" if rel == "on" else "in"
        sg = (Subgoal(f"Grasp the {{{obj}}}.", g0),
              Subgoal(f"Carry the {{{obj}}} over the {{{dest}}}.", f"holding({obj}) & above({obj},{dest},0.0)"),
              Subgoal(f"Release the {{{obj}}} {verb} the {{{dest}}}.", final))
        goal = f"Put the {{{obj}}} {verb} the {{{dest}}}."
        place = ["place_in", {"obj": obj, "dest": dest}]
    steps = [["reach_above", {"obj": obj}], ["grasp", {"obj": obj}], ["lift", {"obj": obj}],
             ["carry_above", {"obj": obj, "dest": dest}], place]
    rec = [["regrasp", {"obj": obj}]] + ([["upright", {"obj": obj}]] if orientable else []) + \
          [["back_off", {"obj": obj}], ["retreat_and_hold", {}]]
    return TaskSpec(custom_name(obj, rel, dest), goal, sg), [tuple(s) for s in steps], [tuple(s) for s in rec]


def install_custom_tasks() -> None:
    """Make ``cove.eval.loop.task_context`` (and cove.data.tasks.task_context) accept ``demo__*`` task names.
    In-process wrapper only (no file edits); trained task names go through the original function unchanged."""
    import cove.data.tasks as dt
    import cove.eval.loop as lp

    if getattr(lp.task_context, "_cove_demo", False):
        return
    orig = dt.task_context

    def task_context(cfg, task_name, scene=None):
        p = parse_custom_name(task_name)
        if p is None:
            return orig(cfg, task_name, scene)
        from cove.envs.scenes import get_scene

        obj, rel, dest = p
        sc = get_scene(scene or cfg.collect.scene)
        orient = frozenset(o.name for o in sc.objects if o.category in dt.ORIENTABLE_CATEGORIES)
        spec, steps, rec = custom_task(obj, rel, dest, obj in orient)
        pol = getattr(cfg, "upright_policy", "all")
        return dt.TaskContext(spec, [(s, dict(q)) for s, q in steps], [(s, dict(q)) for s, q in rec], pol, orient)

    task_context._cove_demo = True
    lp.task_context = task_context
    dt.task_context = task_context


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
def scene_objects(scene_info: Any, desc: dict[str, str]) -> list[dict[str, Any]]:
    out = []
    for o in scene_info.objects:
        out.append({"name": o.name, "category": o.category, "description": desc.get(o.name, o.category),
                    "graspable": bool(o.graspable and not o.static), "target": bool(o.container) or o.category == "block"})
    return out


def _finish(p: ParsedGoal, objs: list[dict[str, Any]], desc: dict[str, str]) -> ParsedGoal:
    """Validate obj/dest against the scene and classify trained / outside; fills goal_text."""
    by = {o["name"]: o for o in objs}
    if p.status == "impossible":
        return p
    if p.obj not in by or p.dest not in by:
        return ParsedGoal("impossible", explanation=f"unknown object(s): {p.obj!r} / {p.dest!r}. " + p.explanation,
                          parser=p.parser, usd=p.usd, raw=p.raw)
    if not by[p.obj]["graspable"]:
        return ParsedGoal("impossible", explanation=f"{desc.get(p.obj, p.obj)} is a fixture; the skills cannot move it.",
                          parser=p.parser, usd=p.usd, raw=p.raw)
    if p.obj == p.dest or not by[p.dest]["target"]:
        return ParsedGoal("impossible", explanation=f"{desc.get(p.dest, p.dest)} is not a place the skills can put "
                          "things into or onto.", parser=p.parser, usd=p.usd, raw=p.raw)
    rel = relation_for(by[p.dest]["category"])
    p.relation = rel
    for t, (o, d, r) in TRAINED.items():
        if (o, d) == (p.obj, p.dest):
            p.status, p.task = "trained", t
            break
    else:
        p.status, p.task = "outside", custom_name(p.obj, rel, p.dest)
    from cove.envs.scenes import fill, get_scene

    if p.status == "trained":
        p.goal_text = fill(get_scene("counter").task(p.task).goal, desc)
    else:
        spec, _, _ = custom_task(p.obj, rel, p.dest, by[p.obj]["category"] == "mug")
        p.goal_text = fill(spec.goal, desc)
    return p


_SYN = {"cup": "mug", "cube": "block", "box": "block", "basket": "bin", "trash": "bin", "container": "bin",
        "dish": "plate", "shelf": "shelf", "zone": "shelf"}


def parse_rules(prompt: str, objs: list[dict[str, Any]], desc: dict[str, str]) -> ParsedGoal:
    """Keyword parser (fallback / CPU tests): finds "<colour?> <noun>" mentions in order: first = object,
    last = target."""
    text = prompt.lower()
    for a, b in _SYN.items():
        text = re.sub(rf"\b{a}s?\b", b, text)
    hits: list[tuple[int, str]] = []
    for o in objs:
        d = desc.get(o["name"], o["category"]).lower()
        noun = o["category"] if o["category"] != "zone" else "shelf"
        words = d.split()
        color = words[0] if len(words) > 1 else None
        for m in re.finditer(rf"\b{re.escape(noun)}\b", text):
            pre = text[max(0, m.start() - 12):m.start()]
            score = 2 if color and color in pre else 1
            hits.append((m.start() * 10 - score, o["name"]))
    if len(hits) < 2 and re.search(r"\bstack\b", text) and re.search(r"\bblocks\b", text):
        return _finish(ParsedGoal("outside", obj="block_0", dest="block_1", parser="rules",
                                  explanation="keyword parse (no language model): 'stack the blocks'"), objs, desc)
    if len(hits) < 2:
        return ParsedGoal("impossible", explanation="rule parser: need an object and a target named in the prompt "
                          "(e.g. 'put the red mug in the bin')", parser="rules")
    hits.sort()
    first_pos = hits[0][0] // 10
    # best-scoring object at the first mention position, best target at the last mention position
    obj = sorted([h for h in hits if h[0] // 10 == first_pos])[0][1]
    last_pos = hits[-1][0] // 10
    dest = sorted([h for h in hits if h[0] // 10 == last_pos])[0][1]
    return _finish(ParsedGoal("outside", obj=obj, dest=dest, parser="rules",
                              explanation="keyword parse (no language model)"), objs, desc)


PARSE_SYSTEM = (
    "You translate a user's request for a robot arm at a kitchen counter into a pick-and-place goal over the "
    "objects that are actually in the scene. The robot's skills can only: pick up ONE graspable object and put "
    "it INTO or ONTO one target (a bin, a plate, a shelf zone, a bowl, or on top of a block). It cannot open, pour, "
    "wipe, hand things to people, move fixtures, or handle objects that are not listed. Map colours and nouns to "
    "the listed object names (a 'cup' is a mug, a 'cube' is a block). If the request asks for several moves, "
    "return only the FIRST one and say so in the explanation. If the request cannot be expressed as one such move "
    "over the listed objects, set expressible=false and explain briefly why. Reply with JSON only."
)


def parse_sonnet(prompt: str, objs: list[dict[str, Any]], desc: dict[str, str], ledger: Any,
                 client: Any = None) -> ParsedGoal:
    from cove.planner import PlannerClient, PlannerConfig

    cfg = PlannerConfig.from_yaml(max_tokens=1500, effort="low")
    api = PlannerClient(cfg, ledger, client=client, purpose="demo_goal_parse")
    names = [o["name"] for o in objs]
    lines = ["Objects in the scene (name: description, role):"]
    for o in objs:
        role = "graspable" if o["graspable"] else ("target fixture" if o["target"] else "fixture")
        if o["graspable"] and o["target"]:
            role = "graspable, can also be a target"
        lines.append(f"- {o['name']}: {o['description']} ({role})")
    lines.append(f"User request: {prompt.strip()[:500]}")
    schema = {"type": "object", "additionalProperties": False,
              "required": ["expressible", "obj", "dest", "explanation"],
              "properties": {"expressible": {"type": "boolean"},
                             "obj": {"type": "string", "enum": names + [""]},
                             "dest": {"type": "string", "enum": names + [""]},
                             "explanation": {"type": "string"}}}
    system = [{"type": "text", "text": PARSE_SYSTEM}]
    res = api.call(system, [{"type": "text", "text": "\n".join(lines)}], schema, tag="demo_parse")
    if not res.ok:
        p = parse_rules(prompt, objs, desc)
        p.explanation = f"Sonnet parse failed ({res.error}); keyword parse used. " + p.explanation
        p.usd = float(res.usd or 0.0)
        return p
    try:
        d = json.loads(res.text.strip())
    except ValueError:
        p = parse_rules(prompt, objs, desc)
        p.explanation = "Sonnet reply not JSON; keyword parse used. " + p.explanation
        return p
    if not d.get("expressible"):
        return ParsedGoal("impossible", explanation=str(d.get("explanation", "")), parser="sonnet",
                          usd=float(res.usd or 0.0), raw=d)
    p = ParsedGoal("outside", obj=d.get("obj") or None, dest=d.get("dest") or None,
                   explanation=str(d.get("explanation", "")), parser="sonnet", usd=float(res.usd or 0.0), raw=d)
    return _finish(p, objs, desc)


def parse(prompt: str, scene_info: Any, desc: dict[str, str], parser: str = "sonnet", ledger: Any = None,
          client: Any = None) -> ParsedGoal:
    objs = scene_objects(scene_info, desc)
    if parser == "sonnet":
        return parse_sonnet(prompt, objs, desc, ledger, client)
    return parse_rules(prompt, objs, desc)
