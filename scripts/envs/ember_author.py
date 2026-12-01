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


TASKS_TEXT = ("The four kitchen tasks: put the cup in the sink (cup_0 -> sink_0), put the glass upright on the drying rack "
              "(glass_0 -> rack_0), put the bottle on the wall-cabinet shelf 24 cm above the counter (bottle_0 -> "
              "shelf_0), stack the small lunchbox on the large one (lunchbox_0 -> lunchbox_1). Disturbances during "
              "tasks: the held object slips out, the object is pushed several cm, the object is tipped over, the "
              "destination is moved 8 cm, the end effector is bumped. Distractors: apple, sponge, dish soap, stove, "
              "cutting board.")
LIST = [
    ("approach", "approach / reach skills at several granularities: e.g. approach an object from above, hover over a "
     "destination, re-approach an object after it was pushed, re-approach after the destination moved, align the "
     "gripper yaw to an object"),
    ("grasp", "grasp skills: grasp tall cylinders (bottle, glass), short cylinders (cup), boxes (lunchbox); regrasp "
     "an object that slipped and fell, regrasp after a push; grasp a lying (tipped) object"),
    ("transport", "transport skills for a HELD object: lift to a height, carry above a destination, carry high "
     "enough for the cabinet shelf, carry while avoiding the faucet / cabinet sides, hold steady"),
    ("place", "place skills for a HELD object: lower into the sink, set upright on the rack, set on the shelf, stack "
     "on the other lunchbox, release and back away; fine-grained lower-until-contact and open-gripper steps"),
    ("recovery", "recovery skills: retreat and hold, back off from an object, stand a tipped object upright, recover "
     "after an end-effector bump (re-centre over the object), re-open a stuck gripper, push an object back into the "
     "workspace, abort and lift clear"),
    ("coarse", "coarse composite skills that do one whole task step (e.g. pick an object and put it into or onto a "
     "destination) for the case where fine control is not needed"),
]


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
    ap.add_argument("--requests", choices=["pilot", "list", "recovery3", "reauthor", "fromfile"], default="pilot")
    ap.add_argument("--reauthor", nargs="*", default=[], help="spec.json::failure summary (one Ember re-author each)")
    ap.add_argument("--requests_file", default=None, help="fromfile: Sonnet's request list (sonnet_decompose.py)")
    ap.add_argument("--context_file", default=None, help="fromfile: factual ledger given to Ember as context")
    ap.add_argument("--per_category", type=int, default=6)
    ap.add_argument("--extra_existing", default=None, help="dir of spec JSONs to show as existing (pilot skills)")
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
    import dataclasses as _dc

    author.client.cfg = _dc.replace(author.client.cfg, max_tokens=16000)  # 6-skill replies hit the 8000 cap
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
    if a.extra_existing:
        from cove.skills.spec import SkillSpec

        for f in sorted(Path(a.extra_existing).glob("*.json")):
            cards.append(SkillSpec.load(f).to_card())
    existing = {c.name for c in cards}
    REC3 = [("recovery3a", "recovery skills: (1) regrasp an object that slipped out of the gripper and now lies or stands "
             "on the counter, ending with it held and lifted; (2) retreat: move the gripper up and away to a safe "
             "pose above the counter, holding nothing"),
            ("recovery3b", "recovery skills: (1) stand a tipped-over (lying) cup, glass or bottle back upright on the "
             "counter and let go of it; (2) after an end-effector bump while holding an object, re-centre the held "
             "object over its destination and hold it steady")]
    REA = []
    for item in a.reauthor:
        f, summ = item.split("::", 1)
        from cove.skills.spec import SkillSpec

        sp0 = SkillSpec.load(f)
        REA.append((f"reauthor:{sp0.name}", f"RE-AUTHOR the skill below after it FAILED training under the fixed recipe. "
                    f"Keep its intent, give it a NEW name ending in _r1, and change what you think caused the failure "
                    f"(card, params, reward terms/weights, start states, termination, duration). Failure summary: {summ}. "
                    f"Previous spec (author fields only): " + json.dumps({k: v for k, v in json.loads(sp0.to_json()).items()
                                                                          if k not in ("success", "provenance")})))
    FF = []
    if a.requests == "fromfile":
        ctx = Path(a.context_file).read_text() if a.context_file else ""
        for r in json.loads(Path(a.requests_file).read_text())["requests"]:
            FF.append((r["name_hint"], f"{TASKS_TEXT}\n\nFACTUAL LEDGER of the library so far (what passed / failed and why):\n"
                       f"{ctx}\n\nAUTHOR EXACTLY ONE NEW SKILL named {r['name_hint']} (or a close variant): "
                       f"{r['description']} Its start states should come from: {r['start_from']}. In init_cases "
                       f"'after', use ONLY these existing skills: scripted reach_above, grasp, lift, carry_above, "
                       f"place_in, stack_on, release, back_off, retreat_and_hold, upright, regrasp, or the passed RL "
                       f"skills hover_aligned_for_grasp, hover_over_dest, reapproach_pushed_obj_mid, "
                       f"grasp_lying_obj_and_lift. Short single phase; simple checkable end state; timeout long enough "
                       f"for the motion plus a 25-step hold."))
    reqs = PILOT if a.requests == "pilot" else REC3 if a.requests == "recovery3" else REA if a.requests == "reauthor" else FF if a.requests == "fromfile" else LIST + [(t + "_2", r + " (second batch: different skills from the "
                                                                           "ones already in the library)")
                                                       for t, r in LIST]
    nper = 1 if a.requests in ("pilot", "reauthor", "fromfile") else 2 if a.requests == "recovery3" else a.per_category
    for tag, req in reqs:
        spent = job_spend(lp)
        if spent >= JOB_CAP_USD:
            print(f"STOP: OpenRouter spend {spent:.3f} >= {JOB_CAP_USD}")
            break
        if a.requests in ("reauthor", "fromfile"):
            summ = req
        elif a.requests == "pilot":
            summ = (f"AUTHOR EXACTLY ONE SKILL for this request: {req} Use the scene object names as object params. "
                    "Start states may run existing library skills first ('after'). The skill will be trained by RL "
                    "with robustness randomisation; keep the card concrete about the end state.")
        else:
            summ = (f"{TASKS_TEXT} AUTHOR UP TO {nper} DISTINCT NEW SKILLS in this category: {req}. Parameterise over "
                    "object / destination where it makes sense (object params name scene objects), do not duplicate "
                    "the current library, make each card concrete about the end state (a separate verifier writes "
                    "the success check from the card alone), keep durations 0.4-3 s for fine/mid skills and <= 15 s "
                    "for coarse ones. Start states may run existing library skills first ('after').")
        report = {"summary": [summ]}
        t0 = time.time()
        specs = author.propose(report, cards, {}, nper, scene_objects=objs, scene=info, existing=existing)
        meta = dict(author.last)
        row = {"request": tag, "text": req, "usd": meta.get("usd", 0.0), "seconds": round(time.time() - t0, 1),
               "attempts": [{k: v for k, v in at.items() if k != "drafts"} | {"drafts": at.get("drafts")}
                            for at in meta.get("attempts", [])],
               "spec": None, "model": meta.get("model"), "author_identity": meta.get("identity")}
        row["specs"] = []
        for sp in specs:
            p = sp.save(out / "specs" / f"{sp.name}.json")
            row["specs"].append(str(p))
            existing.add(sp.name)
            cards.append(sp.to_card())
        row["spec"] = row["specs"][0] if row["specs"] else None
        rows.append(row)
        print(json.dumps({"request": tag, "specs": [Path(x).stem for x in row["specs"]], "usd": row["usd"],
                          "attempts": len(row["attempts"])}), flush=True)
    with open(out / "author_ledger.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print("JOB_OPENROUTER_USD", round(job_spend(lp), 4))
    return 0


if __name__ == "__main__":
    sys.exit(main())
