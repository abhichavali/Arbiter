"""Sonnet 5.5 review of an Ember-authored skill list (split/merge decisions stay with Sonnet / the boss, never Ember):
duplicates / merges, drops (physically infeasible or redundant), and a training ORDER by usefulness to the four
kitchen tasks and their recoveries. Sonnet sees cards, params, kinds and durations only (no reward / init sampler).

    python scripts/envs/sonnet_review.py --specs /workspace/runs/envs/skills/lib1/specs --existing <pilot verified dir> \
        --out /workspace/runs/envs/skills/lib1/review.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SYSTEM = (
    "You review a proposed library of robot skills for a Galbot humanoid (base pinned, LEFT arm with a parallel-jaw "
    "gripper) at a kitchen counter. Each skill will be trained by RL with a fixed budget; only ~15-25 can be trained, "
    "so the training queue order matters. The four tasks: cup_0 into sink_0; glass_0 upright onto the drying rack "
    "rack_0; bottle_0 onto the wall-cabinet shelf shelf_0 (24 cm above the counter); lunchbox_0 stacked on "
    "lunchbox_1. Disturbances during tasks: held object slips/falls, object pushed several cm, object tipped over, "
    "destination moved 8 cm, end effector bumped. A decision model chooses among skills by their one-sentence cards, "
    "so near-duplicates hurt it.\n"
    "Return JSON only: {\"merge\": [{\"keep\": name, \"absorb\": [names], \"reason\": str}], "
    "\"drop\": [{\"name\": name, \"reason\": str}], \"order\": [names, most useful first, excluding dropped/absorbed "
    "and excluding the already-trained skills], \"notes\": str}. Prefer keeping skills that (1) complete the four "
    "tasks with the already-trained skills, (2) recover from the listed disturbances (regrasp after slip, "
    "re-approach after push / moved destination, upright after tip, recover after a bump, retreat), (3) add a "
    "distinct granularity. Drop skills whose card is vague or not checkable from the final state.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["merge", "drop", "order", "notes"],
          "properties": {
              "merge": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                   "required": ["keep", "absorb", "reason"],
                                                   "properties": {"keep": {"type": "string"},
                                                                  "absorb": {"type": "array", "items": {"type": "string"}},
                                                                  "reason": {"type": "string"}}}},
              "drop": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                  "required": ["name", "reason"],
                                                  "properties": {"name": {"type": "string"},
                                                                 "reason": {"type": "string"}}}},
              "order": {"type": "array", "items": {"type": "string"}}, "notes": {"type": "string"}}}


def line(spec) -> dict:
    return {"name": spec.name, "card": spec.card, "kinds": list(spec.kinds),
            "params": [f"{p.name}:{p.type}" for p in spec.params], "precondition": spec.precondition,
            "duration_s": list(spec.duration_s)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True)
    ap.add_argument("--existing", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--round2", action="store_true", help="order by (likelihood to pass) x (usefulness to the chain)")
    a = ap.parse_args(argv)
    from cove.planner import BudgetLedger, PlannerClient, PlannerConfig
    from cove.skills.spec import SkillSpec

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY missing")
    props = [line(SkillSpec.load(f)) for f in sorted(Path(a.specs).glob("*.json"))]
    trained = [line(SkillSpec.load(f)) for f in sorted(Path(a.existing).glob("*.json"))] if a.existing else []
    system = SYSTEM
    if a.round2:
        system = SYSTEM + (
            " ROUND 2: 'already_trained' lists only the PASSED skills; near-duplicates of them do not count and must be "
            "dropped or merged. Order the remaining skills by (likelihood to pass the fixed recipe: short, single phase, "
            "simple end state, start states producible) x (usefulness to completing the four tasks and their recoveries "
            "as a chain with the passed skills). Include every non-dropped skill in 'order'.")
    cfg = PlannerConfig.from_yaml(effort="medium", max_tokens=8000)
    api = PlannerClient(cfg, BudgetLedger(), purpose="skill_list_review")
    text = json.dumps({"already_trained": trained, "proposed": props}, indent=0)
    res = api.call([{"type": "text", "text": system}], [{"type": "text", "text": text}], SCHEMA,
                   tag="review:round2" if a.round2 else "review:lib1")
    out = {"ok": res.ok, "usd": res.usd, "error": res.error, "n_proposed": len(props), "model": cfg.model}
    if res.ok:
        out["review"] = json.loads(res.text)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("ok", "usd", "n_proposed")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
