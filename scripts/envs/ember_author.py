"""Env-3 skill AUTHORING with Muse Ember (runs on the LOCAL machine; docs/SKILL_LIBRARY_BUILD.md,
docs/SKILL_RL_RECIPE_ENV3.md).

Ember writes structured spec data only (card, params, reward terms from the fixed vocabulary, init sampler,
terminate, duration); drafts are parsed + schema/statically validated with bounded retries
(cove.coevolve.author); nothing Ember writes is executed. ``success`` is left empty for the Sonnet verifier.

The OpenRouter key is read from ~/.config/cove/openrouter.env INSIDE this process (never printed, never written).
Every call is ledgered (runs/api_ledger.jsonl, purpose skill_author); this job stops before $7 of OpenRouter spend.

    python scripts/envs/ember_author.py --requests pilot --out runs/envs/skills/pilot
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

JOB_CAP_USD = 7.0  # boss: hard $8, stop at $7
JOB_TAG = "env3_skill_library"

ROBOT_TEXT = (
    "a Galbot One Charlie humanoid upper body (base pinned, no locomotion) using its LEFT arm with a parallel-jaw "
    "gripper (opening 0-8 cm in the units the skills use), standing at a kitchen counter; the arm is controlled "
    "through 7-D end-effector deltas (position, rotation, gripper opening) at 50 Hz, and the gripper normally points "
    "down")

PILOT = [
    ("approach", "A reach / approach skill: move the open gripper from wherever it is to hover above a graspable "
     "object (cup, glass, bottle or lunchbox), aligned to grasp it, without touching anything."),
    ("grasp_lift", "A grasp-and-lift skill: from near a graspable object (cup, glass, bottle or lunchbox), close the "
     "gripper on it and lift it clear of the counter, holding it."),
    ("place", "A place skill: carry a HELD object to a destination (the sink, the drying rack, the cabinet shelf or "
     "on top of the other lunchbox) and set it down there, releasing it, with the gripper open afterwards."),
]


EXAMPLE = {"skills": [{
    "name": "example_nudge_left", "card": "Slide the open gripper 3 cm left above the counter (example only).",
    "kinds": ["progress"],
    "params": [{"name": "obj", "type": "object", "doc": "object near the gripper"},
               {"name": "dist", "type": "float", "doc": "distance (m)", "lo": 0.01, "hi": 0.05}],
    "precondition": "present({obj}) & ~holding(any)",
    "init_cases": [{"params": [{"name": "obj", "value": "cup_0"}], "after": [{"skill": "reach_above",
                    "params": [{"name": "obj", "value": "cup_0"}]}], "settle": 0}],
    "init_mix": {"reset_prob": 0.3, "interrupt_prob": 0.3, "disturb_prob": 0.3},
    "reward": [{"term": "<a term name from the vocabulary>", "weight": 1.0,
                "args": [{"name": "<arg>", "value": "obj"}], "gate": ""}],
    "terminate": {"failure": ["~present({obj})"], "timeout_steps": 150},
    "duration_s": [0.3, 2.0], "controller": "none", "param_defaults": [{"name": "dist", "value": "0.03"}],
    "notes": ""}]}


def load_key() -> None:
    p = Path.home() / ".config" / "cove" / "openrouter.env"
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            k = k.replace("export", "").strip()
            if k == "OPENROUTER_API_KEY":
                os.environ[k] = v.strip().strip('"').strip("'")


def job_spend(ledger_path: Path) -> float:
    if not ledger_path.exists():
        return 0.0
    tot = 0.0
    for line in ledger_path.read_text().splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("job") == JOB_TAG or "openrouter" in str(e.get("provider", "")).lower() or \
                "muse" in str(e.get("model", "")).lower():
            tot += float(e.get("usd", 0.0) or 0.0)
    return tot


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", choices=["pilot"], default="pilot")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_retries", type=int, default=2)
    a = ap.parse_args(argv)
    from cove.coevolve.author import EmberAuthor
    from cove.data.cli import load_library
    from cove.envs.scenes import get_scene
    from cove.planner import BudgetLedger

    load_key()
    out = Path(a.out)
    (out / "specs").mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger()
    lp = Path(ledger.cfg.ledger_path)
    sc = get_scene("kitchen")
    info = sc.scene_info()
    lib = load_library("cove.skills.round2_library:library_upright_trained", True)
    cards = lib.cards()
    author = EmberAuthor(ledger=ledger, level="mid", max_retries=a.max_retries)
    from cove.coevolve.author import AUTHOR_SCHEMA

    author.SYSTEM = (author.SYSTEM.replace("a Franka arm at a kitchen counter", ROBOT_TEXT) +
                     "\n\nThe reply must be ONE JSON object valid against this JSON schema (no prose, no markdown, "
                     "keep it short: only the skills asked for):\n" + json.dumps(AUTHOR_SCHEMA).replace("{", "{{").replace("}", "}}") +
                     "\n\nShape example (field layout only; do not copy its content):\n" +
                     json.dumps(EXAMPLE).replace("{", "{{").replace("}", "}}"))
    _chat = author.client.chat

    def _ask(system, text, tag):  # JSON mode on OpenRouter; parsing/validation stay in cove.coevolve.author
        res = _chat([{"role": "system", "content": system}, {"role": "user", "content": text}], tag=tag,
                    json_mode=True)
        return res.text, {"usd": res.usd, "ok": res.ok, "error": res.error}

    author._ask = _ask
    objs = [o.name for o in sc.objects]
    rows = []
    existing = {c.name for c in cards}
    for tag, req in PILOT:
        spent = job_spend(lp)
        if spent >= JOB_CAP_USD:
            print(f"STOP: OpenRouter spend {spent:.3f} >= {JOB_CAP_USD}")
            break
        report = {"summary": [f"AUTHOR EXACTLY ONE SKILL for this request: {req} Use the scene object names "
                              "as object params. Start states may run existing library skills first ('after'). "
                              "The skill will be trained by RL with robustness randomisation; keep the card "
                              "concrete about the end state."]}
        t0 = time.time()
        specs = author.propose(report, cards, {}, 1, scene_objects=objs, scene=info, existing=existing)
        meta = dict(author.last)
        row = {"request": tag, "text": req, "usd": meta.get("usd", 0.0), "seconds": round(time.time() - t0, 1),
               "attempts": [{k: v for k, v in at.items() if k != "drafts"} | {"drafts": at.get("drafts")}
                            for at in meta.get("attempts", [])],
               "spec": None, "model": meta.get("model"), "author_identity": meta.get("identity")}
        if specs:
            p = specs[0].save(out / "specs" / f"{specs[0].name}.json")
            row["spec"] = str(p)
            existing.add(specs[0].name)
        rows.append(row)
        print(json.dumps({"request": tag, "spec": row["spec"], "usd": row["usd"],
                          "attempts": len(row["attempts"])}), flush=True)
    with open(out / "author_ledger.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print("JOB_OPENROUTER_USD", round(job_spend(lp), 4))
    return 0


if __name__ == "__main__":
    sys.exit(main())
