"""Ember as the VERIFIER (boss 2026-12-01 20:50 UTC: Anthropic credits exhausted). Runs LOCALLY only.

Each spec gets a FRESH Ember context with a verifier system prompt distinct from the author's; the request is the
whitelisted verifier request (name, description, kinds, params, scene objects, DSL: never the reward / start states /
termination / notes; assert_no_author_leak enforces it). The reply must be exactly {"success", "rationale"}; anything
off-schema is rejected (logged) and retried with the validation feedback (write_success, max 2 retries). Nothing
Ember writes is executed: the predicate is parsed by the DSL checker only.

An _r1 whose description (card) and params are unchanged from a Sonnet-verified parent keeps the parent's Sonnet
predicate (no call). Output:
  Ember predicate      -> <dir>/verified_pending/<name>.json   (needs boss sign-off before training)
  inherited (Sonnet)   -> <dir>/verified/<name>.json
Every result row (with verifier_model) -> <dir>/verify_ledger.jsonl. Key read from ~/.config/cove/openrouter.env
INSIDE this process (never printed / written).

    python scripts/envs/ember_verify.py --dir runs/envs/skills/round2 --only a b [--parent a_r1=a ...]
        [--parent_verified DIR]
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ember_author import JOB_CAP_USD, job_spend, load_key  # noqa: E402

SYSTEM = (
    "ROLE: verifier. You check robot skills written by someone else; you have not seen how the skill is built, "
    "trained or rewarded, and you must not guess at it. The robot is a humanoid's left arm with a parallel-jaw "
    "gripper working at a kitchen counter. Input: a skill's name, its one-sentence description and its parameters, "
    "plus the scene objects. Output: ONE success predicate (a template in the DSL below, parameters in braces) that "
    "is true in the FINAL simulator state exactly when the description has been carried out. It must be false in the "
    "situation the skill typically starts from and when the robot does nothing; it must not require anything the "
    "description does not promise.\n\n{dsl}\n\nWhen feedback on a previous attempt is given, correct exactly the "
    "problems it names. Reply with ONE JSON object and nothing else, with exactly two keys: "
    "{{\"success\": \"<template>\", \"rationale\": \"<one sentence>\"}}.")


class EmberVerifier:
    def __init__(self, ledger, name: str = "ember-verifier"):
        from cove.coevolve.muse import MuseConfig, OpenRouterClient
        from cove.coevolve.verifier import DSL_REFERENCE

        c = dc.replace(MuseConfig.from_yaml(), max_tokens=12000)  # 3000 truncated (reasoning used it all; empty replies, logged)
        self.client = OpenRouterClient(c, ledger, purpose="skill_verifier")
        self.name, self.model = name, self.client.cfg.model
        self.system = SYSTEM.format(dsl=DSL_REFERENCE)
        self.rejected: list[dict] = []

    def write(self, request, context):
        from cove.coevolve.muse import parse_json

        res = self.client.chat([{"role": "system", "content": self.system},
                                {"role": "user", "content": json.dumps(request, sort_keys=True)}],
                               tag=f"verify:{request['skill']['name']}:{context}")
        meta = {"usd": res.usd, "ok": res.ok, "error": res.error, "latency_s": res.latency_s}
        if not res.ok:
            return "", meta
        try:
            d = parse_json(res.text)
        except Exception:  # noqa: BLE001
            d = None
        if not isinstance(d, dict) or set(d) != {"success", "rationale"} or not isinstance(d.get("success"), str):
            self.rejected.append({"skill": request["skill"]["name"], "reply": res.text[:400]})
            return "", {**meta, "error": "off-schema reply rejected"}
        meta["rationale"] = str(d.get("rationale", ""))[:300]
        return d["success"], meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--only", nargs="+", required=True)
    ap.add_argument("--parent", nargs="*", default=[], help="child=parent (default: name without _r1)")
    ap.add_argument("--parent_verified", nargs="*", default=[], help="dirs holding Sonnet-verified parent specs")
    ap.add_argument("--note", default="", help="note stored on every ledger row")
    a = ap.parse_args(argv)
    from cove.coevolve.verifier import write_success
    from cove.envs.scenes import get_scene
    from cove.planner import BudgetLedger
    from cove.skills.spec import FieldProvenance, SkillSpec, with_success

    load_key()
    d = Path(a.dir)
    (d / "verified_pending").mkdir(exist_ok=True)
    (d / "verified").mkdir(exist_ok=True)
    ledger = BudgetLedger()
    lp = Path(ledger.cfg.ledger_path)
    info = get_scene("kitchen").scene_info()
    parents = dict(x.split("=", 1) for x in a.parent)
    for name in a.only:
        spec = SkillSpec.load(d / "specs" / f"{name}.json")
        row = {"skill": name, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": spec.card}
        if a.note:
            row["note"] = a.note
        par = parents.get(name, name[:-3] if name.endswith("_r1") else None)
        pv = next((Path(p) / f"{par}.json" for p in a.parent_verified if par and (Path(p) / f"{par}.json").exists()),
                  None)
        if pv is not None:
            ps = SkillSpec.load(pv)
            pprov = ps.provenance.get("success")
            if ps.card == spec.card and [p.name for p in ps.params] == [p.name for p in spec.params] and \
                    "claude" in str(getattr(pprov, "model", "")):
                prov = dc.replace(pprov, note=f"{pprov.note}; inherited from Sonnet-verified parent {par} "
                                              f"(description and params unchanged)")
                with_success(spec, ps.success, prov).save(d / "verified" / f"{name}.json")
                row.update(outcome="inherited_sonnet", verifier_model=pprov.model, success=ps.success, parent=par)
                print(json.dumps(row), flush=True)
                with open(d / "verify_ledger.jsonl", "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                continue
        spent = job_spend(lp)
        if spent >= JOB_CAP_USD:
            print("OpenRouter job cap reached", spent, flush=True)
            return 1
        w = EmberVerifier(ledger)
        res = write_success(spec, w, info, max_retries=2)
        row.update(verifier_model=w.model, usd=round(res.usd, 5), attempts=res.attempts, rejected=w.rejected,
                   same_model_as_author=res.same_model)
        if res.spec is None:
            row["outcome"] = "unverified"
        else:
            res.spec.save(d / "verified_pending" / f"{name}.json")
            row.update(outcome="ember_predicate_pending_signoff", success=res.spec.success)
        print(json.dumps({k: row[k] for k in ("skill", "outcome", "verifier_model", "usd")} |
                         {"success": row.get("success")}), flush=True)
        with open(d / "verify_ledger.jsonl", "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
    print("JOB_OPENROUTER_USD", round(job_spend(lp), 4))
    return 0


if __name__ == "__main__":
    sys.exit(main())
