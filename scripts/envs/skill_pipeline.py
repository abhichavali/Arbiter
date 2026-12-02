"""Env-3 skill pipeline on the box: (VERIFIED spec required; since 2026-12-01 20:50 UTC no verifier call is made
here: Sonnet predicates were written earlier, Ember predicates are written locally and signed off by the boss) ->
TRAIN (the fixed recipe, docs/SKILL_RL_RECIPE_ENV3.md) -> SCORE (verifier predicate, nominal + perturbed, tiers).
Every spec, verdict and outcome is appended to <dir>/ledger.jsonl (passed / failed / unverified / error).

    python scripts/envs/skill_pipeline.py --dir /workspace/runs/envs/skills/pilot [--only name ...]

ANTHROPIC_API_KEY comes from the process environment only (tmux global env on the box); never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RECIPE_PILOT = ["--scene", "kitchen", "--teacher_library", "cove.skills.round2_library:library_upright_trained",
                "--robust", "recipe_env3", "--num_envs", "512", "--rollout_steps", "32", "--teacher_iters", "600",
                "--student_iters", "150", "--eval_episodes", "256"]
# post-pilot uniform rule (boss 2026-11-30; docs/SKILL_RL_RECIPE_ENV3.md): early stop at rolling-20 >= 0.85, cap 450,
# student 100; eval and tiers unchanged
RECIPE = ["--scene", "kitchen", "--teacher_library", "cove.skills.round2_library:library_upright_trained",
          "--robust", "recipe_env3", "--num_envs", "512", "--rollout_steps", "32", "--teacher_iters", "450",
          "--early_stop", "0.85", "--student_iters", "100", "--eval_episodes", "256"]
ANTHROPIC_JOB_CAP = 7.0


def anthropic_spend(lp: Path) -> float:
    tot = 0.0
    if lp.exists():
        for line in lp.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if "claude" in str(e.get("model", "")):
                tot += float(e.get("usd", 0.0) or 0.0)
    return tot


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--preflight_only", action="store_true", help="preflight only, no training (Ember predicates "
                    "awaiting boss sign-off)")
    ap.add_argument("--verified_dir", default=None, help="where verified specs are read (default <dir>/verified)")
    ap.add_argument("--recipe_extra", default="", help="smoke only, one string (e.g. \"--teacher_iters 2\")")
    a = ap.parse_args(argv)
    from cove.envs.scenes import get_scene
    from cove.skills.spec import SkillSpec

    d = Path(a.dir)
    (d / "verified").mkdir(parents=True, exist_ok=True)
    (d / "train").mkdir(parents=True, exist_ok=True)
    info = get_scene("kitchen").scene_info()
    vdir = Path(a.verified_dir) if a.verified_dir else d / "verified"
    for f in sorted((d / "specs").glob("*.json")):
        spec = SkillSpec.load(f)
        if a.only and spec.name not in a.only:
            continue
        row = {"skill": spec.name, "spec": str(f), "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": spec.card}
        vf = vdir / f"{spec.name}.json"
        if not vf.exists():
            # boss 2026-12-01 20:50 UTC: Anthropic credits exhausted -> NO verifier call from the box. Predicates are
            # written locally (Sonnet earlier, Ember now) and an Ember predicate trains only after boss sign-off.
            row["outcome"] = "held_no_verified_predicate"
            with open(d / "ledger.jsonl", "a") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
            print("HELD (no verified predicate; no verifier call made)", spec.name, flush=True)
            continue
        vspec = SkillSpec.load(vf)
        row["success_predicate"] = vspec.success
        _pv = vspec.provenance.get("success") if isinstance(vspec.provenance, dict) else None
        _vm = str(getattr(_pv, "model", "") or "")
        row["verifier_model"] = _vm or "claude-sonnet-5-5"
        row["verified_file"] = str(vf)
        print("VERIFIED", spec.name, "->", vspec.success, flush=True)
        if a.skip_train:
            continue
        # PREFLIGHT (pipeline check, never edits the spec; docs/SKILL_RL_RECIPE_ENV3.md): no learning, 64 envs
        pf_dir = d / "preflight" / spec.name
        pf_dir.mkdir(parents=True, exist_ok=True)
        pcmd = [sys.executable, "-m", "cove.skills.rl.train", "--spec", str(vf), "--out", str(pf_dir), *RECIPE,
                *a.recipe_extra.split(), "--preflight", "--num_envs", "64"]
        with open(pf_dir / "preflight.log", "w") as logf:
            subprocess.run(pcmd, stdout=logf, stderr=subprocess.STDOUT)
        pf = json.loads((pf_dir / "preflight.json").read_text()) if (pf_dir / "preflight.json").exists() else \
            {"pass": False, "reasons": ["iv: preflight crashed (see preflight.log)"]}
        row["preflight"] = pf
        if not pf.get("pass"):
            row["outcome"] = "failed_preflight"
            with open(d / "ledger.jsonl", "a") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
            print("FAILED_PREFLIGHT", spec.name, pf.get("reasons"), flush=True)
            continue
        if a.preflight_only:  # Ember predicate awaiting boss sign-off: preflight result only, no training
            row["outcome"] = "preflight_passed_pending_signoff"
            with open(d / "ledger.jsonl", "a") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
            print("PREFLIGHT_PASSED (pending sign-off)", spec.name, flush=True)
            continue
        out = d / "train" / spec.name
        t0 = time.time()
        cmd = [sys.executable, "-m", "cove.skills.rl.train", "--spec", str(vf), "--out", str(out), *RECIPE,
               *a.recipe_extra.split()]
        with open(out.with_suffix(".log"), "w") as logf:
            rc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT).returncode
        row["train"] = {"rc": rc, "wall_min": round((time.time() - t0) / 60.0, 2), "cmd": " ".join(cmd[2:])}
        evp = out / "eval.json"
        if evp.exists():
            ev = json.loads(evp.read_text())
            row["eval"] = ev.get("tiers", {}).get(spec.name, ev)
            t = row["eval"]
            row["outcome"] = "robust" if t.get("robust") else ("passed" if t.get("pass") else "failed")
            v3p = out / "eval_v3_noslip.json"  # secondary variant, recorded alongside (never the outcome)
            if v3p.exists():
                v3 = json.loads(v3p.read_text())
                row["eval_v3_noslip"] = {**v3.get("tiers", {}).get(spec.name, {}),
                                         "perturbation_mix": v3.get("perturbed", {}).get("perturbation_mix")}
        else:
            row["outcome"] = "error"
        with open(d / "ledger.jsonl", "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        print("RESULT", json.dumps({k: row.get(k) for k in ("skill", "outcome", "eval", "train")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
