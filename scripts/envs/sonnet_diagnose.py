"""Sonnet 5.5 DIAGNOSIS of a skill that would not train (boss 2026-12-01). A separate role call from verification:
here Sonnet may see the FULL spec (incl. reward, start states, termination), the success predicate, the training /
termination statistics and the preflight output. Its diagnosis is the input to Ember's single re-author.

    python scripts/envs/sonnet_diagnose.py --spec verified.json --train_dir train/<skill> --preflight preflight.json \
        --eval eval.json --out diagnosis.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SYSTEM = (
    "You diagnose why a robot skill failed to train. The robot is a Galbot humanoid (base pinned) using its LEFT arm "
    "with a parallel-jaw gripper (0-8 cm opening) at a kitchen counter, controlled by 7-D end-effector deltas at 50 Hz. "
    "A fixed PPO recipe trained the skill from the spec below (450 iterations x 512 envs; success counts only if the "
    "success predicate still holds after a 25-step window; mid-skill pushes / end-effector bumps; perception noise). "
    "You get the full spec (card, params, start states, reward terms, termination), the training statistics and a "
    "preflight check of the start states. Identify the most likely cause(s) and give concrete changes to the SPEC "
    "(start states, termination, reward terms/weights, params, duration, or the card's scope) that an author can apply. "
    "Do not suggest changing the training recipe. Reply with JSON only: {\"cause\": str, \"evidence\": str, "
    "\"spec_changes\": [str], \"feasible\": true|false}")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["cause", "evidence", "spec_changes", "feasible"],
          "properties": {"cause": {"type": "string"}, "evidence": {"type": "string"},
                         "spec_changes": {"type": "array", "items": {"type": "string"}}, "feasible": {"type": "boolean"}}}


def train_stats(d: Path, name: str) -> dict:
    L = [json.loads(x) for x in (d / "log.jsonl").read_text().splitlines() if x.strip()] if (d / "log.jsonl").exists() else []
    T = [x for x in L if x.get("stage") == "teacher"]
    pick = lambda i: {k.split("/")[0]: round(v, 3) for k, v in T[i].items() if k.endswith("/" + name)}  # noqa: E731
    return {"teacher_iterations": len(T), "first": pick(min(5, len(T) - 1)) if T else {},
            "middle": pick(len(T) // 2) if T else {}, "last": pick(-1) if T else {}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--preflight", required=True)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from cove.planner import BudgetLedger, PlannerClient, PlannerConfig

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY missing")
    spec = json.loads(Path(a.spec).read_text())
    spec.pop("provenance", None)
    name = spec["name"]
    payload = {"spec": spec, "training": train_stats(Path(a.train_dir), name),
               "preflight": json.loads(Path(a.preflight).read_text()) if Path(a.preflight).exists() else None,
               "eval": json.loads(Path(a.eval).read_text()) if a.eval and Path(a.eval).exists() else None}
    cfg = PlannerConfig.from_yaml(effort="medium", max_tokens=4000)
    api = PlannerClient(cfg, BudgetLedger(), purpose="skill_diagnosis")
    res = api.call([{"type": "text", "text": SYSTEM}], [{"type": "text", "text": json.dumps(payload, default=str)}],
                   SCHEMA, tag=f"diagnose:{name}")
    out = {"skill": name, "role": "diagnosis (sees the full spec incl. reward; separate from the verifier role)",
           "ok": res.ok, "usd": res.usd, "model": cfg.model, "diagnosis": json.loads(res.text) if res.ok else None,
           "error": res.error}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"skill": name, "ok": res.ok, "usd": res.usd}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
