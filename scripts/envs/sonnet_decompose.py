"""Second authoring round, step 1 (boss 2026-12-01): Sonnet decides the SPLITS. Given the factual ledger (passed /
failed specs, tiers, preflight results, diagnoses), Sonnet decomposes the failing composites into short single-phase
skills and lists the gaps the four tasks and their recoveries need. Ember then authors one spec per request.

    python scripts/envs/sonnet_decompose.py --context ctx.md --out requests.json --n 15
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SYSTEM = (
    "You plan the next authoring round of an RL skill library for a Galbot humanoid (base pinned, LEFT arm, "
    "parallel-jaw gripper 0-8 cm, 7-D end-effector deltas at 50 Hz) at a kitchen counter. Tasks: cup_0 into sink_0; "
    "glass_0 upright onto rack_0 (drying rack); jar_0 onto shelf_0 (cabinet shelf 24 cm above the counter); "
    "lunchbox_0 stacked on lunchbox_1. Disturbances: held object slips/falls, object pushed, object tipped, "
    "destination moved 8 cm, end effector bumped. Every skill is trained by one fixed PPO recipe and must keep its "
    "success predicate true for 25 steps; it passes if >= 60% succeed under perturbation. Short single-phase skills "
    "with simple, checkable end states pass; long composites and strict multi-condition end states failed.\n"
    "Using the ledger, (1) decompose the failing composites into phases (e.g. close_on_obj_from_hover, lift_held_obj, "
    "carry_held_to_above_dest, lower_held_onto_dest, release_and_open, retreat, regrasp = existing reapproach + close + "
    "lift, reorient_lying_obj_upright), (2) add other single-phase skills the tasks and recoveries need, (3) exclude "
    "near-duplicates of the PASSED skills. Each request: a snake_case name hint, a precise one-sentence description of "
    "the start situation and the end state (checkable from object/gripper poses), the predecessor skill(s) that "
    "produce its start states (passed RL skills or scripted reach_above/grasp/lift/carry_above/place_in/release/"
    "back_off/retreat_and_hold/upright/regrasp), and why it is needed. Reply JSON only: {\"requests\": [{\"name_hint\": "
    "str, \"description\": str, \"start_from\": str, \"why\": str}]}")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["requests"],
          "properties": {"requests": {"type": "array", "items": {
              "type": "object", "additionalProperties": False, "required": ["name_hint", "description", "start_from", "why"],
              "properties": {k: {"type": "string"} for k in ("name_hint", "description", "start_from", "why")}}}}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=15)
    a = ap.parse_args(argv)
    from cove.planner import BudgetLedger, PlannerClient, PlannerConfig

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY missing")
    cfg = PlannerConfig.from_yaml(effort="medium", max_tokens=8000)
    api = PlannerClient(cfg, BudgetLedger(), purpose="skill_decomposition")
    txt = Path(a.context).read_text() + f"\n\nGive about {a.n} requests."
    res = api.call([{"type": "text", "text": SYSTEM}], [{"type": "text", "text": txt}], SCHEMA, tag="decompose:round2")
    out = {"ok": res.ok, "usd": res.usd, "model": cfg.model, "role": "split/decomposition (Sonnet; not Ember)",
           "requests": json.loads(res.text)["requests"] if res.ok else None, "error": res.error}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"ok": res.ok, "usd": res.usd, "n": len(out["requests"] or [])}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
