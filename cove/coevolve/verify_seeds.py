"""Independent re-verification of the hand-written SEED skills (their card and done_when were written by the
same previous worker, so their success checks are not independent; provenance says so).

For every seed skill (all levels by default) the VERIFIER (Sonnet 5.5, a fresh context per skill) writes a
success predicate from the card + params + DSL reference only (``cove.coevolve.verifier``); it is validated
(bounded retry) and then spot-checked against labeled states from scripted rollouts (start, mid-chunk and end
states; label = the seed's existing done_when). Disagreements are LISTED for the boss to adjudicate; nothing
is replaced automatically.

    python -m cove.coevolve.verify_seeds                                  # live Sonnet, MockSim, all levels
    python -m cove.coevolve.verify_seeds --levels mid --skills grasp,lift --backend isaac --num-envs 16
    python -m cove.coevolve.verify_seeds --dry-run                        # print the verifier requests, no API
    python -m cove.coevolve.verify_seeds --predicate "grasp=holding({obj}) & lifted({obj},0.01)"  # spot check only

MockSim agreement numbers check plumbing / predicate semantics only (DECISIONS #3); run on Isaac for the
record. Output: ``--out`` JSON (default runs/verify_seeds/<timestamp>.json) + a printed table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from cove.core.types import ESCALATE_SKILL

from .verifier import (SuccessWriter, check_success, label_balance, labeled_states,
                       spot_check, write_success)

LEVELS = ("coarse", "mid", "fine")


def _teacher(level: str):
    if level == "mid":
        from cove.skills.defaults import default_library

        return default_library(True)
    from cove.skills.levels import prefix_library

    return prefix_library(level)


def _specs(level: str) -> dict[str, Any]:
    from cove.skills.levels import specs_for

    return specs_for(level)


def verify_seed(spec: Any, sim: Any, teacher: Any, writer: SuccessWriter | None, predicate: str | None = None,
                max_retries: int = 2, max_cases: int = 4, seed0: int = 8_000_000) -> dict[str, Any]:
    """One seed skill: verifier predicate (or the given ``predicate``) + spot check vs the seed done_when."""
    from cove.skills.spec import states_from_cases

    scene = sim.scene_info()
    row: dict[str, Any] = {"skill": spec.name, "level": spec.level, "seed_success": spec.success,
                           "seed_provenance": spec.provenance["success"].note}
    if spec.success.strip() in ("true", "false"):
        row["note"] = f"seed done_when is the constant {spec.success.strip()!r} (labels are one class)"
    labeled = labeled_states(sim, teacher, spec, spec.success, seed0=seed0, max_cases=max_cases)
    row["n_labeled"], row["label_positive_frac"] = len(labeled), label_balance(labeled)
    if predicate is not None:
        iss, stats = check_success(spec, predicate, scene)
        row.update({"verifier_success": predicate, "source": "given", "errors": [str(i) for i in iss
                                                                                 if i.level == "error"]})
    else:
        init, ref = states_from_cases(sim, teacher, spec, 1, seed0=seed0 + 500_000, run_reference=True)
        res = write_success(spec, writer, scene, init, ref, max_retries)
        row.update({"attempts": res.attempts, "usd": res.usd, "source": getattr(writer, "name", "?")})
        if res.spec is None:
            row.update({"verifier_success": None, "status": "verifier_failed"})
            return row
        row["verifier_success"] = res.spec.success
        row["verifier_provenance"] = res.spec.provenance["success"].__dict__
    sc = spot_check(row["verifier_success"], labeled, scene)
    row["spot_check"] = sc.to_dict()
    row["status"] = "agree" if sc.n and sc.agreement == 1.0 else ("disagree" if sc.n else "no_labels")
    return row


def verify_seeds(levels: Sequence[str], sim: Any, writer: SuccessWriter | None, skills: Sequence[str] | None = None,
                 predicates: dict[str, str] | None = None, max_retries: int = 2, max_cases: int = 4,
                 log=print) -> dict[str, Any]:
    rows = []
    for lv in levels:
        teacher = _teacher(lv)
        for name, spec in _specs(lv).items():
            if (skills and name not in skills) or name == ESCALATE_SKILL:
                continue
            if predicates is not None and name not in predicates:
                continue
            r = verify_seed(spec, sim, teacher, writer, (predicates or {}).get(name), max_retries, max_cases)
            rows.append(r)
            sc = r.get("spot_check") or {}
            log(f"[verify_seeds] {lv:6s} {name:18s} {r['status']:15s} agreement "
                f"{sc.get('agreement', float('nan')):.2f} (n={sc.get('n', 0)})  seed: {r['seed_success']}  "
                f"verifier: {r.get('verifier_success')}")
    dis = [{"level": r["level"], "skill": r["skill"], "seed_success": r["seed_success"],
            "verifier_success": r.get("verifier_success"), "agreement": (r.get("spot_check") or {}).get("agreement"),
            "examples": (r.get("spot_check") or {}).get("disagreements", [])[:4]}
           for r in rows if r["status"] in ("disagree", "verifier_failed")]
    return {"backend": getattr(sim, "name", "?"), "finding": getattr(sim, "name", "") != "mock",
            "verifier": getattr(writer, "name", "given predicates"), "verifier_model": getattr(writer, "model", None),
            "rows": rows, "for_boss_adjudication": dis,
            "policy": "nothing is replaced automatically; the boss decides per disagreement",
            "summary": {"n": len(rows), "agree": sum(r["status"] == "agree" for r in rows),
                        "disagree": sum(r["status"] == "disagree" for r in rows),
                        "verifier_failed": sum(r["status"] == "verifier_failed" for r in rows)}}


class _DryRun:
    name, model = "dry-run", "none"

    def __init__(self):
        self.seen = []

    def write(self, request, context):
        self.seen.append(request)
        print(json.dumps(request, indent=1))
        return "", {}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--skills", default=None, help="comma list (default: all seed skills)")
    ap.add_argument("--backend", choices=("mock", "isaac"), default="mock")
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--max-cases", type=int, default=4)
    ap.add_argument("--predicate", action="append", default=None, help="SKILL=TEMPLATE: spot-check a given "
                    "predicate instead of asking the verifier (repeatable; no API)")
    ap.add_argument("--dry-run", action="store_true", help="print the whitelisted verifier requests; no API")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    code = 1
    try:
        code = _run(a)
    except BaseException:  # noqa: BLE001 - print before the hard exit below
        import traceback

        traceback.print_exc()
        raise
    finally:
        if a.backend == "isaac":  # Kit hangs on graceful shutdown (cove.envs.isaac.hard_exit)
            from cove.envs.isaac import hard_exit

            hard_exit(code)
    return code


def _run(a: argparse.Namespace) -> int:
    from cove.data.backends import make_sim

    kw = {"cameras": False} if a.backend == "isaac" else {"render_hw": (32, 40)}
    sim = make_sim(a.backend, a.num_envs, **kw)
    preds = dict(p.split("=", 1) for p in a.predicate) if a.predicate else None
    if preds is not None:
        writer = None
    elif a.dry_run:
        writer = _DryRun()
    else:
        from .verifier import SonnetVerifier

        writer = SonnetVerifier()
    skills = [s.strip() for s in a.skills.split(",")] if a.skills else None
    rep = verify_seeds([x.strip() for x in a.levels.split(",")], sim, writer, skills, preds, a.max_retries,
                       a.max_cases)
    out = Path(a.out or Path("runs") / "verify_seeds" / f"{time.strftime('%Y%m%d_%H%M%S')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str))
    print(f"[verify_seeds] {rep['summary']} -> {out}  ({len(rep['for_boss_adjudication'])} for boss adjudication)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
