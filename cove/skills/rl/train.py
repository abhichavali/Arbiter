"""Resumable PPO teacher -> DAgger student training for micro-policies.

    python -m cove.skills.rl.train --skills grasp --backend isaac --num_envs 2048 --out runs/rl/grasp
    python -m cove.skills.rl.train --skills reach_above,grasp,lift,... --out runs/rl/gc   # goal-conditioned
    python -m cove.skills.rl.train --skills grasp --backend mock --smoke                  # plumbing only
    python -m cove.skills.rl.train --spec runs/x/specs/pull_along.json --out runs/rl/pull_along  # authored spec

The recipe is fixed (PPO teacher with perception noise + the backend's dynamics randomization, then DAgger
teacher -> student); everything skill-specific comes from ``cove.skills.spec.SkillSpec`` (the library's seed
specs for ``--skills``, or JSON files for ``--spec``): success, reward terms, terminate, init sampler.
At the end the student is evaluated (no exploration noise) on a FRESH start bank (other seeds) with noisy
perception: ``eval.success`` per skill is measured with the spec's success predicate (``<out>/eval.json``).

- Checkpoints ``<out>/ckpt_latest.pt`` every ``gpu.checkpoint_minutes`` (configs/budget.yaml),
  at stage ends and on SIGTERM/SIGINT; ``--resume`` (default on) continues from it.
- GPU-hour ledger: appends JSON lines to ``gpu.ledger_path`` (delta hours per checkpoint).
  Refuses to run past ``gpu.max_hours_per_run`` (README: stop and ask above ~12 GPU-hours).
- ``<out>/log.jsonl``: per-iteration stats incl. the time breakdown (sim_step / sim_state /
  obs / reward / reset / learn) to decide whether the numpy SimBackend round trip needs the
  torch fast path.
- Final artefacts: ``<out>/policy.pt`` (format cove-rl-v1: teacher + student + spec + cards),
  loadable with ``cove.skills.rl.skill.RLSkill``.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from cove.skills.defaults import default_library
from cove.skills.rl.bank import RL_CASES, StartBank, bank_for_specs, build_bank
from cove.skills.rl.distill import DAgger, DAggerConfig, StudentPolicy
from cove.skills.rl.env import SkillRLEnv
from cove.skills.rl.features import ObsSpec
from cove.skills.rl.ppo import PPO, ActorCritic, PPOConfig
from cove.skills.rl.skill import CKPT_FORMAT

ROOT = Path(__file__).resolve().parents[3]


def load_yaml(p: Path) -> dict:
    return yaml.safe_load(open(p)) if p.exists() else {}


class GpuLedger:
    def __init__(self, path: Path, job: str, gpus: float, smoke: bool):
        self.path, self.job, self.gpus, self.smoke = path, job, gpus, smoke
        self.last = time.time()

    def tick(self, event: str, **kw: Any) -> float:
        now = time.time()
        dh = (now - self.last) / 3600 * self.gpus
        self.last = now
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps({"ts": now, "job": self.job, "event": event, "gpu_hours": dh, "smoke": self.smoke,
                                "host": socket.gethostname(), **kw}) + "\n")
        return dh


def make_sim(backend: str, num_envs: int, device: str, seed: int, scene: str = "counter"):
    if backend == "mock":
        from cove.envs.mock import MockSim, RenderConfig
        return MockSim(num_envs, render_cfg=RenderConfig(32, 32, randomize=False), seeds=range(seed, seed + num_envs))
    from cove.envs.isaac import IsaacSim, IsaacSimCfg  # remote only (lazy)
    from cove.envs.scenes import get_scene
    cfg = IsaacSimCfg(device=device, randomize_render=False, enhanced_determinism=False)
    return IsaacSim(get_scene(scene), num_envs=num_envs, cfg=cfg, cameras=False)  # RL never renders


def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skills", default=None, help="comma list; >1 => goal-conditioned policy")
    ap.add_argument("--spec", default=None, help="comma list of SkillSpec JSON files (instead of / in addition "
                    "to --skills; predecessor skills must be in the level's teacher library)")
    ap.add_argument("--eval_episodes", type=int, default=None, help="student evaluation episodes (0 = skip)")
    ap.add_argument("--stage", choices=["teacher", "student", "both"], default="both")
    ap.add_argument("--level", choices=["coarse", "mid", "fine"], default="mid",
                    help="skill abstraction level (cove.skills.levels)")
    ap.add_argument("--backend", choices=["mock", "isaac"], default="isaac")
    ap.add_argument("--num_envs", type=int, default=None)
    ap.add_argument("--teacher_iters", type=int, default=None)
    ap.add_argument("--student_iters", type=int, default=None)
    ap.add_argument("--rollout_steps", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny run that exercises every code path")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bank_per_case", type=int, default=None)
    ap.add_argument("--bank_path", default=None)
    ap.add_argument("--history", type=int, default=None)
    ap.add_argument("--gru", action="store_true")
    ap.add_argument("--hidden", default=None, help="e.g. 256,256,128")
    ap.add_argument("--max_restores_per_step", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scene", default="counter", help="cove.envs.scenes name (env 3: kitchen)")
    ap.add_argument("--teacher_library", default=None,
                    help="module:function SkillLibrary for start-state prefixes (default: the level's library)")
    ap.add_argument("--rl_prefix", default="",
                    help="comma list scripted=rl_skill:policy.pt: start-bank prefixes run the PASSED RL student "
                         "instead of the scripted skill (boss rule 3); recorded in <out>/bank_source.json")
    ap.add_argument("--preflight", action="store_true", help="pipeline check only (no learning): preflight.json")
    ap.add_argument("--preflight_per_case", type=int, default=16)
    ap.add_argument("--preflight_steps", type=int, default=300)
    ap.add_argument("--preflight_ref", default=None,
                    help="comma list overriding the check-(iii) scripted reference (boss ruling 2026-12-02: the keyword "
                         "reference was wrong for some cards); recorded in preflight.json")
    ap.add_argument("--episode_log", default="auto", help="per-episode eval records -> this JSON ('auto' = "
                    "<out>/episodes.json, or episodes_v2.json with --rescore; 'off' disables). Boss 2026-12-01: on "
                    "for every eval from now on (diagnosis only, no effect on scores)")
    ap.add_argument("--eval_variant", choices=["v2", "noslip"], default="v2",
                    help="with --rescore: 'noslip' runs ONLY the secondary eval_v3_noslip variant (writes "
                         "eval_v3_noslip.json + episodes_v3_noslip.json; never eval.json / eval_v2.json). Training runs "
                         "write eval_v3_noslip.json alongside the official eval automatically")
    ap.add_argument("--variant_tag", default="v3", help="secondary eval file tag: eval_<tag>_{noslip,control}.json")
    ap.add_argument("--variant_seed_base", type=int, default=40_000, help="start-bank seed base of the variant draw")
    ap.add_argument("--with_control", action="store_true", help="with --eval_variant noslip: also eval_v3_control")
    ap.add_argument("--control_only", action="store_true", help="with --with_control: skip the noslip run")
    ap.add_argument("--rescore", action="store_true",
                    help="no training: load <out>/policy.pt's student and re-run the evaluation into eval_v2.json")
    ap.add_argument("--early_stop", type=float, default=0.0,
                    help="stop the teacher when the 20-iteration rolling success reaches this (0 = off)")
    ap.add_argument("--robust", choices=["off", "recipe_env3"], default="off",
                    help="recipe-wide robustness (docs/SKILL_RL_RECIPE_ENV3.md); also evaluates nominal+perturbed")
    ap.add_argument("--gpus", type=float, default=1.0)
    ap.add_argument("--max_hours", type=float, default=None, help="override budget.yaml max_hours_per_run")
    ap.add_argument("--checkpoint_minutes", type=float, default=None)
    ap.add_argument("--config", default=str(ROOT / "configs" / "skills.yaml"))
    ap.add_argument("--budget", default=str(ROOT / "configs" / "budget.yaml"))
    return ap.parse_args(argv)


def main(argv=None) -> dict[str, Any]:
    a = parse(argv)
    conf = load_yaml(Path(a.config)).get("rl", {})
    budget = load_yaml(Path(a.budget)).get("gpu", {})
    from cove.skills.spec import SkillSpec, seed_spec

    file_specs = [SkillSpec.load(x.strip()) for x in (a.spec or "").split(",") if x.strip()]
    skills = tuple(s.strip() for s in (a.skills or "").split(",") if s.strip())
    skills = tuple(dict.fromkeys(skills + tuple(s.name for s in file_specs)))
    if not skills:
        raise SystemExit("give --skills and/or --spec")
    smoke = a.smoke
    N = a.num_envs or (8 if smoke else conf.get("num_envs", 2048))
    t_iters = a.teacher_iters if a.teacher_iters is not None else (2 if smoke else conf.get("teacher_iterations", 1500))
    s_iters = a.student_iters if a.student_iters is not None else (2 if smoke else conf.get("student_iterations", 400))
    T = a.rollout_steps or (8 if smoke else conf.get("rollout_steps", 32))
    H = a.history or conf.get("history", 8)
    gru = a.gru or bool(conf.get("gru", False))
    hidden = [int(x) for x in a.hidden.split(",")] if a.hidden else ([32, 32] if smoke else conf.get("hidden", [256, 256, 128]))
    per_case = a.bank_per_case or (4 if smoke else conf.get("start_bank", {}).get("size", 512))
    ck_min = a.checkpoint_minutes or budget.get("checkpoint_minutes", 30)
    max_h = a.max_hours if a.max_hours is not None else budget.get("max_hours_per_run", 12)
    name = ("" if a.level == "mid" else f"{a.level}_") + ("+".join(skills) if len(skills) <= 3 else f"gc{len(skills)}")
    out = Path(a.out or ROOT / "runs" / "rl" / (name + ("_smoke" if smoke else "")))
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device
    torch.manual_seed(a.seed)
    lp = Path(budget.get("ledger_path", "runs/gpu_ledger.jsonl"))
    if not lp.is_absolute():  # remote: runs/ lives at $COVE_RUNS (persistent volume)
        lp = Path(os.environ["COVE_RUNS"]) / lp.relative_to("runs") if os.environ.get("COVE_RUNS") and \
            lp.parts[0] == "runs" else ROOT / lp
    ledger = GpuLedger(lp, f"rl:{name}", a.gpus if dev != "cpu" else 0.0, smoke)

    sc0 = None
    if a.preflight and file_specs:
        # check (0), static, BEFORE the simulator starts (boss 2026-12-02, after the near() audit): a success predicate
        # whose near() term is geometrically impossible for any init binding fails preflight with the numbers;
        # marginal (< 1 cm slack) is reported, not failed
        from cove.skills.static_check import check_spec, scene_geometry, spec_bindings

        sp0 = file_specs[0]
        geo, tz_ = scene_geometry(a.scene)
        sc0 = check_spec(sp0.success, spec_bindings(sp0), geo, tz_)
        if sc0["unsat"]:
            out.mkdir(parents=True, exist_ok=True)
            res = {"skill": sp0.name, "success": sp0.success, "pass": False, "static_check_0": sc0,
                   "reasons": ["0: success predicate unsatisfiable for " + "; ".join(
                       f"{r['binding']}: {r['text']}" for r in sc0["unsat"])]}
            (out / "preflight.json").write_text(json.dumps(res, indent=1, default=str))
            print("PREFLIGHT " + json.dumps({k: res[k] for k in ("pass", "reasons")}, default=str), flush=True)
            return {"status": "preflight", "preflight": res}
    sim = make_sim(a.backend, N, dev, a.seed, a.scene)
    from cove.skills.rl.env import RobustConfig

    robust = RobustConfig.recipe_env3() if a.robust == "recipe_env3" else RobustConfig()
    if a.teacher_library:
        from cove.data.cli import load_library

        teacher_lib = load_library(a.teacher_library, True)
        case_table = RL_CASES
    elif a.level == "mid":
        teacher_lib = default_library(True)
        case_table = RL_CASES
    else:
        from cove.skills.levels import LEVEL_CASES, prefix_library
        teacher_lib = prefix_library(a.level)
        case_table = {}
        for c in LEVEL_CASES[a.level]:
            case_table.setdefault(c.skill, []).append(c)
    cards = {c.name: c for c in teacher_lib.cards()}
    specs: dict[str, Any] = {s.name: s for s in file_specs}
    for s in skills:
        if s not in specs:
            if s not in cards:
                raise SystemExit(f"skill {s!r} is not in the {a.level} library and no --spec was given")
            specs[s] = teacher_lib.spec(s) or seed_spec(cards[s], a.level, case_table.get(s, []))
    missing = [s for s in skills if not specs[s].init_sampler.cases or
               (s not in case_table and s not in {x.name for x in file_specs})]
    if missing:
        raise SystemExit(f"no RL start cases for {missing} at level {a.level}")
    if a.rl_prefix:  # replace scripted predecessors by passed RL students wherever one exists
        import dataclasses as _dc

        from cove.skills.rl.skill import RLSkill

        mapping, rl_defaults = {}, {}
        for item in a.rl_prefix.split(","):
            src, rest = item.split("=", 1)
            rl_name, ck = rest.split(":", 1)
            mapping[src.strip()] = rl_name.strip()
            rs = RLSkill(ck, rl_name.strip(), device=dev)
            teacher_lib.admit(rs.card, (lambda c=ck, n=rl_name.strip(): RLSkill(c, n, device=dev)))
            # the RL skill's own param defaults (from its spec next to the checkpoint, else the ParamSpec midpoint)
            # fill params the scripted predecessor's step did not carry (e.g. hover 'height')
            dfl = {}
            spf = Path(ck).parent.parent.parent / "specs" / f"{rl_name.strip()}.json"
            if spf.exists():
                dfl = dict(json.loads(spf.read_text()).get("param_defaults") or {})
            for ps in rs.card.params:
                if ps.type == "float" and ps.name not in dfl and ps.lo is not None and ps.hi is not None:
                    dfl[ps.name] = 0.5 * (ps.lo + ps.hi)
            rl_defaults[rl_name.strip()] = dfl
        for s_ in skills:
            ini = specs[s_].init_sampler
            cases = [_dc.replace(c, after=[(mapping.get(n, n), {**rl_defaults.get(mapping.get(n, n), {}), **p})
                                           for n, p in c.after]) for c in ini.cases]
            specs[s_] = _dc.replace(specs[s_], init_sampler=_dc.replace(ini, cases=cases))
        src_rec = {s_: [[n for n, _ in c.after] for c in specs[s_].init_sampler.cases] for s_ in skills}
        (out / "bank_source.json").write_text(json.dumps({"mapping": mapping, "case_prefixes": src_rec}, indent=1))
    # predecessors an author referenced that have no PASSED version available (failed / dropped / not yet trained):
    # replaced by their scripted equivalents, uniformly, and recorded (boss rule 3: scripted only where no passed RL
    # predecessor exists)
    SUBST = {"grasp_and_lift": [("grasp", "obj"), ("lift", "obj")],
             "hover_aligned_for_grasp": [("reach_above", "obj")],
             "place_at_destination": [("carry_above", "obj+dest"), ("place_in", "obj+dest")],
             "grasp_low_cup_or_box_and_lift": [("grasp", "obj"), ("lift", "obj")],
             "grasp_tall_cylinder_and_lift": [("grasp", "obj"), ("lift", "obj")],
             "grasp_box_by_long_sides_and_lift": [("grasp", "obj"), ("lift", "obj")],
             "descend_around_obj": [("reach_above", "obj")], "coarse_reapproach_obj": [("reach_above", "obj")],
             "align_gripper_yaw_over_obj": [("reach_above", "obj")]}
    import dataclasses as _dc2

    substituted = []
    for s_ in skills:
        ini = specs[s_].init_sampler
        new_cases = []
        for c in ini.cases:
            after = []
            for n, p in c.after:
                if n in teacher_lib:
                    after.append((n, p))
                    continue
                if n not in SUBST:  # dropped / merged / failed skill with no scripted equivalent listed: removed
                    substituted.append(f"{n}->removed")
                    continue
                for sn, keys in SUBST[n]:
                    pp = {"obj": p.get("obj")} if keys == "obj" else {"obj": p.get("obj"), "dest": p.get("dest")}
                    after.append((sn, {k: v for k, v in pp.items() if v is not None}))
                substituted.append(n)
            new_cases.append(_dc2.replace(c, after=after))
        specs[s_] = _dc2.replace(specs[s_], init_sampler=_dc2.replace(ini, cases=new_cases))
    if substituted:
        (out / "prefix_substitutions.json").write_text(json.dumps(sorted(set(substituted))))
    cards.update({s: specs[s].to_card() for s in skills})
    bank_path = Path(a.bank_path) if a.bank_path else out / "start_bank.pkl"
    t0 = time.time()
    dprob = conf.get("start_bank", {}).get("from_disturbed", 0.3)

    def make_bank(seed0: int, n: int) -> StartBank:
        legacy = all(specs[s].init_sampler.interrupt_prob == 0.3 and specs[s].init_sampler.disturb_prob == 0.3
                     and all(c.weight == 1.0 for c in specs[s].init_sampler.cases) for s in skills)
        if legacy:  # seed specs: one bank over all cases, as before
            cases = [c for s in skills for c in specs[s].init_sampler.start_cases(s)]
            return build_bank(sim, teacher_lib, cases, n, seed0=seed0, disturb_prob=dprob,
                              preconditions={s: specs[s].precondition for s in skills})
        return bank_for_specs(sim, teacher_lib, [specs[s] for s in skills], n, seed0=seed0)

    if a.preflight:
        res = preflight(sim, teacher_lib, specs[skills[0]], make_bank(30_000 + a.seed, a.preflight_per_case),
                        a.preflight_steps,
                        ref=[x.strip() for x in a.preflight_ref.split(",")] if a.preflight_ref else None)
        res["static_check_0"] = sc0
        if sc0 and sc0["marginal"]:
            res["warnings"] = ["0: marginal near() slack < 1 cm for " + "; ".join(
                f"{r['binding']}: {r['text']}" for r in sc0["marginal"])]
        res["substitutions"] = json.loads((out / "prefix_substitutions.json").read_text()) \
            if (out / "prefix_substitutions.json").exists() else []
        (out / "preflight.json").write_text(json.dumps(res, indent=1, default=str))
        print("PREFLIGHT " + json.dumps({k: res[k] for k in ("pass", "reasons")}), flush=True)
        return {"status": "preflight", "preflight": res}
    if bank_path.exists():
        bank = StartBank.load(bank_path)
    else:
        bank = make_bank(10_000 + a.seed, per_case)
        bank.save(bank_path)
    bank_s = time.time() - t0
    spec = ObsSpec.from_scene(sim.scene_info(), skills)
    env = SkillRLEnv(sim, cards, bank, spec, device=dev, history=H, seed=a.seed,
                     max_restores_per_step=a.max_restores_per_step, specs={s: specs[s] for s in skills},
                     robust=robust)
    pcfg = PPOConfig(rollout_steps=T, hidden=hidden)
    ac = ActorCritic(spec.dim, spec.dim, hidden)
    ppo = PPO(ac, pcfg, dev)
    student = StudentPolicy(spec.dim, H, hidden, gru=gru)
    dcfg = DAggerConfig(rollout_steps=T, beta_decay_iters=max(s_iters // 2, 1))
    dag = None

    ck_path = out / "ckpt_latest.pt"
    state = {"teacher_it": 0, "student_it": 0, "elapsed_s": 0.0}
    if ck_path.exists() and not a.no_resume:
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        ppo.load_state_dict(ck["ppo_state"])
        state.update(ck["progress"])
        if "dagger_state" in ck:
            dag = DAgger(ac, student, dcfg, dev)
            dag.load_state_dict(ck["dagger_state"])
        print(f"resumed from {ck_path}: {state}")

    def payload(final: bool = False) -> dict[str, Any]:
        d = {"format": CKPT_FORMAT, "spec": spec.to_dict(), "cards": {s: asdict(cards[s]) for s in skills},
             "skill_specs": {s: specs[s].to_dict() for s in skills},
             "teacher": ac.state_dict(), "teacher_dims": ac.dims, "ppo_cfg": pcfg.to_dict(), "ppo_state": ppo.state_dict(),
             "progress": dict(state), "backend": a.backend, "smoke": smoke, "version": 1}
        if dag is not None:
            d.update({"student": student.state_dict(), "student_dims": student.dims, "dagger_cfg": dcfg.to_dict(),
                      "dagger_state": dag.state_dict()})
        return d

    run_start, last_ck = time.time(), time.time()
    stop = {"flag": False}

    def save(event: str) -> None:
        state["elapsed_s"] += time.time() - save.t
        save.t = time.time()
        torch.save(payload(), ck_path.with_suffix(".tmp"))
        os.replace(ck_path.with_suffix(".tmp"), ck_path)
        ledger.tick(event, skills=list(skills), stage_progress=dict(state), backend=a.backend, num_envs=N)
    save.t = time.time()

    def on_signal(sig, frame):  # preemption: checkpoint and exit cleanly
        stop["flag"] = True
    signal.signal(signal.SIGTERM, on_signal)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, on_signal)

    logf = open(out / "log.jsonl", "a")

    def log(rec: dict) -> None:
        rec.update(env.pop_stats())
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        if smoke or rec.get("it", 0) % 10 == 0:
            keys = [k for k in rec if k.startswith(("success/", "reward", "loss", "beta", "time/"))]
            print(json.dumps({k: rec[k] for k in ["stage", "it"] + keys}, default=float))

    def over_budget() -> bool:
        hours = (state["elapsed_s"] + time.time() - save.t) / 3600 * (a.gpus if dev != "cpu" else 0.0)
        return hours > max_h

    def maybe_ck() -> None:
        nonlocal last_ck
        if time.time() - last_ck > ck_min * 60:
            save("checkpoint")
            last_ck = time.time()

    obs = env.get_observations()
    status = "done"
    if a.episode_log == "off":
        a.episode_log = None
    elif a.episode_log == "auto":
        a.episode_log = str(out / ("episodes_v2.json" if a.rescore else "episodes.json"))
    if a.rescore:
        ck0 = torch.load(out / "policy.pt", map_location=dev, weights_only=False)
        student.load_state_dict(ck0["student"])
        student.to(dev)
        dag = True  # evaluation below only needs a student
    try:
        if a.stage in ("teacher", "both") and not a.rescore:
            while state["teacher_it"] < t_iters and not stop["flag"]:
                if over_budget():
                    status = "stopped_budget"
                    break
                obs, buf = ppo.collect(env, obs, "teacher")
                tl = time.perf_counter()
                st = ppo.update(buf)
                env.timing["learn"] += time.perf_counter() - tl
                state["teacher_it"] += 1
                log({"stage": "teacher", "it": state["teacher_it"], **st})
                maybe_ck()
                if a.early_stop:  # post-pilot uniform rule (docs/SKILL_RL_RECIPE_ENV3.md)
                    hist = state.setdefault("succ_hist", [])
                    hist.append(float(np.mean([v for k, v in st.items() if k.startswith("success/")] or [0.0])))
                    if len(hist) >= 20 and float(np.mean(hist[-20:])) >= a.early_stop:
                        state["early_stopped_at"] = state["teacher_it"]
                        print(f"[train] early stop: rolling-20 teacher success {np.mean(hist[-20:]):.3f} >= "
                              f"{a.early_stop} at iteration {state['teacher_it']}", flush=True)
                        break
        if a.stage in ("student", "both") and not stop["flag"] and status == "done" and not a.rescore:
            ac.obs_norm.frozen = True
            if dag is None:
                dag = DAgger(ac, student, dcfg, dev)
            while state["student_it"] < s_iters and not stop["flag"]:
                if over_budget():
                    status = "stopped_budget"
                    break
                obs, _ = dag.collect(env, obs)
                tl = time.perf_counter()
                st = dag.update()
                env.timing["learn"] += time.perf_counter() - tl
                state["student_it"] = dag.it
                log({"stage": "student", "it": state["student_it"], **st})
                maybe_ck()
    finally:
        if stop["flag"]:
            status = "preempted"
        if not a.rescore:
            save("end" if status == "done" else status)
        logf.close()
    ev: dict[str, Any] = {}
    if status == "done":
        if not a.rescore:
            torch.save(payload(final=True), out / "policy.pt")
        n_ev = a.eval_episodes if a.eval_episodes is not None else (8 if smoke else conf.get("eval_episodes", 512))
        if n_ev > 0 and dag is not None:
            def run_eval(bank_seed: int, seed_off: int, pert_robust, log_path, ev_bank=None):
                """Nominal + perturbed eval on one fresh bank; returns the eval dict (tiers on the fixed bars)."""
                t_ev = time.time()
                if ev_bank is None:
                    ev_bank = make_bank(bank_seed, max(2, per_case // 4))
                ev: dict[str, Any] = {}
                if ev_bank.nonempty().any():
                    ev_env = SkillRLEnv(sim, cards, ev_bank, spec, device=dev, history=H, seed=a.seed + seed_off,
                                        max_restores_per_step=a.max_restores_per_step,
                                        specs={s: specs[s] for s in skills},
                                        robust=RobustConfig.eval_nominal_env3() if a.robust != "off" else None)
                    if log_path:
                        ev_env.ep_log = []
                    ev = evaluate_student(ev_env, student, n_ev)
                    if a.robust != "off":  # same held-out bank, perturbed condition (corrected eval, recipe doc)
                        ev_p = SkillRLEnv(sim, cards, ev_bank, spec, device=dev, history=H,
                                          seed=a.seed + seed_off + 1, max_restores_per_step=a.max_restores_per_step,
                                          specs={s: specs[s] for s in skills}, robust=pert_robust)
                        if log_path:
                            ev_p.ep_log = []
                        evp = evaluate_student(ev_p, student, n_ev)
                        if log_path:  # per-episode records, no effect on scores
                            Path(log_path).write_text(json.dumps({"nominal": ev_env.ep_log,
                                                                  "perturbed": ev_p.ep_log}))
                            evp["perturbation_mix"] = {
                                k: int(sum(r.get(k, 0) for r in ev_p.ep_log))
                                for k in ("n_perturb", "n_push", "n_bump", "n_push_on_held_replaced")}
                        ev = {"nominal": ev, "perturbed": evp, "tiers": {}}
                        for sk in skills:  # fixed bars (docs/SKILL_RL_RECIPE_ENV3.md)
                            nom = ev["nominal"]["success"].get(sk, float("nan"))
                            per = evp["success"].get(sk, float("nan"))
                            ev["tiers"][sk] = {"nominal": nom, "perturbed": per, "pass": bool(per >= 0.60),
                                               "robust": bool(per >= 0.80 and nom >= 0.90)}
                ev["seconds"] = time.time() - t_ev
                ledger.tick("eval", skills=list(skills), backend=a.backend, num_envs=N)
                return ev

            if not (a.rescore and a.eval_variant == "noslip"):  # the OFFICIAL eval (eval.json / eval_v2.json)
                ev = run_eval(20_000 + a.seed, 1, RobustConfig.eval_perturbed_env3(), a.episode_log)
                (out / ("eval_v2.json" if a.rescore else "eval.json")).write_text(json.dumps(ev, indent=1))
            if a.robust != "off" and (a.eval_variant == "noslip" or not a.rescore):
                # SECONDARY variant eval_v3_noslip (boss 2026-12-02; never the official score): fresh seeds, same
                # episode count / settle / magnitudes / noise / delay; only the scripted slip removed
                # the variant bank is saved so the control (and any re-run) uses exactly the same start states
                tag, vbase = a.variant_tag, a.variant_seed_base
                soff = 11 if vbase == 40_000 else vbase // 1000  # env seed offset (v3 = 11; v4 draws 50 / 60)
                vb_path = out / f"eval_{tag}_bank.pkl"
                if vb_path.exists():
                    v3_bank = StartBank.load(vb_path)
                else:
                    v3_bank = make_bank(vbase + a.seed, max(2, per_case // 4))
                    v3_bank.save(vb_path)
                if not (a.rescore and a.eval_variant == "noslip" and a.control_only):
                    ev3 = run_eval(vbase + a.seed, soff, RobustConfig.eval_perturbed_noslip(),
                                   str(out / f"episodes_{tag}_noslip.json"), ev_bank=v3_bank)
                    ev3["variant"] = f"eval_{tag}_noslip (secondary; official score is eval.json / eval_v2.json)"
                    ev3["bank_seed"] = vbase + a.seed
                    (out / f"eval_{tag}_noslip.json").write_text(json.dumps(ev3, indent=1))
                if a.rescore and a.with_control:
                    # CONTROL (boss 2026-12-02): eval_v2 protocol (slip on) on the SAME bank and seeds as v3_noslip;
                    # the slip effect is read only from noslip vs control
                    evc = run_eval(vbase + a.seed, soff, RobustConfig.eval_perturbed_env3(),
                                   str(out / f"episodes_{tag}_control.json"), ev_bank=v3_bank)
                    evc["variant"] = f"eval_{tag}_control (secondary; eval_v2 protocol on the eval_{tag} bank/seeds)"
                    evc["bank_seed"] = vbase + a.seed
                    (out / f"eval_{tag}_control.json").write_text(json.dumps(evc, indent=1))
                    if a.control_only:
                        ev3 = evc
                if a.rescore and a.eval_variant == "noslip":
                    ev = ev3
    summary = {"status": status, "out": str(out), "skills": list(skills), "num_envs": N, "progress": state,
               "bank_build_s": bank_s, "wall_s": time.time() - run_start,
               "bank_sizes": [len(s) for s in bank.snaps], "eval": ev}
    if status == "stopped_budget":
        print(f"STOP AND ASK: GPU-hour cap {max_h} h reached (configs/budget.yaml)")
    print("TRAIN_RESULT " + json.dumps(summary))
    return summary


# scripted equivalents for preflight check (iii): closest scripted sequence by skill-name keyword (first match)
# (fixed 2026-12-01 after the retro preflight: "lift_clear_of_placed_obj" matched "place" first, and
# "recover_tipped_and_place..." mapped to upright alone; keyword order is now specific-before-generic)
SCRIPTED_EQUIV = [("close_on", ["grasp"]), ("retreat", ["retreat_and_hold"]), ("reapproach", ["reach_above"]),
                  ("hover", ["reach_above"]),
                  ("approach", ["reach_above"]), ("regrasp", ["regrasp"]), ("lift_clear", ["release", "back_off"]),
                  ("release_and_open", ["release"]), ("lower_held", ["place_in"]),
                  ("regain_grip", ["regrasp", "lift"]),
                  ("recover_tipped_and_place", ["upright", "grasp", "lift", "carry_above", "place_in"]),
                  ("lying", ["grasp", "lift"]),
                  ("tipped", ["upright"]), ("pick_and_place", ["grasp", "lift", "carry_above", "place_in"]),
                  ("grasp", ["grasp", "lift"]), ("carry", ["carry_above"]), ("recenter", ["carry_above"]),
                  ("place", ["carry_above", "place_in"]), ("lift_clear", ["release", "back_off"]),
                  ("lift", ["lift"])]


def _top_conjuncts(expr: str) -> list[str]:
    """Top-level '&' terms of a grounded predicate (for the term-by-term report)."""
    out, depth, cur = [], 0, ""
    for ch in expr:
        depth += ch == "("
        depth -= ch == ")"
        if ch == "&" and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    out.append(cur.strip())
    return [x for x in out if x]


def preflight(sim, teacher_lib, sp, bank, steps: int, ref: list[str] | None = None) -> dict[str, Any]:
    """Pipeline check before any training (never edits the spec; docs/SKILL_RL_RECIPE_ENV3.md):
    (i) start states already satisfying success / a failure predicate; (ii) failure within 10 steps under zero
    action; (iii) the closest scripted sequence ever satisfies the success predicate through the 25-step settle
    window; (iv) references resolve (start bank built, templates format with param defaults)."""
    from cove.core.predicates import check_batch, format_template
    from cove.envs.perception import PerceptionModel
    from cove.skills.runner import idle_actions, run_skill

    out: dict[str, Any] = {"skill": sp.name, "success": sp.success, "failure": list(sp.terminate.failure),
                           "bank_states": int(sum(len(x) for x in bank.snaps)), "reasons": []}
    scene = sim.scene_info()
    B = sim.num_envs
    if out["bank_states"] == 0:
        out["reasons"].append("iv: no start state could be built (prefixes / precondition never hold)")
        out["pass"] = False
        return out
    snaps, params = [], []
    for c, ss in zip(bank.cases, bank.snaps):
        for snp in ss:
            snaps.append(snp)
            params.append({**sp.param_defaults, **c.params})
    k = min(B, len(snaps))
    idx = np.random.default_rng(0).choice(len(snaps), k, replace=len(snaps) < k)
    ids = list(range(k))

    def restore():
        if hasattr(sim, "restore_many"):
            sim.restore_many([snaps[i] for i in idx], [[e] for e in ids])
        else:
            for e, i in zip(ids, idx):
                sim.restore(snaps[i], [e])

    try:
        succ_t = [format_template(sp.success, params[i]) for i in idx]
        fail_t = [[format_template(f, params[i]) for f in sp.terminate.failure] for i in idx]
    except KeyError as e:
        out["reasons"].append(f"iv: template parameter does not resolve: {e}")
        out["pass"] = False
        return out

    def check(exprs, st):
        return np.array([bool(check_batch(x, st.select(np.array([e])), scene)[0]) for e, x in zip(ids, exprs)])

    def failed(st):
        f = np.zeros(k, bool)
        for j in range(max((len(x) for x in fail_t), default=0)):
            f |= check([x[j] if j < len(x) else "false" for x in fail_t], st)
        return f

    restore()
    st = sim.state()
    out["i_success_at_start"] = float(check(succ_t, st).mean())
    out["i_failure_at_start"] = float(failed(st).mean())
    ended = np.zeros(k, bool)
    for _ in range(10):
        sim.step(idle_actions(sim.state()))
        ended |= failed(sim.state())
    out["ii_failure_within_10_idle_steps"] = float(ended.mean())
    seq = next((v for kw, v in SCRIPTED_EQUIV if kw in sp.name), None)
    if ref:
        out["iii_reference_override"] = {"keyword_default": seq, "used": ref}
        seq = ref
    out["iii_scripted_sequence"] = seq
    if seq is not None:
        restore()
        per = PerceptionModel(sim.num_envs, len(scene.objects), seeds=list(range(sim.num_envs)))
        hit = np.zeros(k, bool)
        skipped = []
        for name in seq:
            if name in teacher_lib:
                sk = teacher_lib.make(name)
            else:  # fine scripted primitives (e.g. lower_into: lower without letting go) are not in the mid library
                from cove.skills.fine import FINE_SKILLS

                if name not in FINE_SKILLS:
                    skipped.append(name)  # recorded (was silently skipped before 2026-12-02)
                    continue
                sk = FINE_SKILLS[name](True)
            pp = []
            for i in idx:
                d = {kk: vv for kk, vv in params[i].items()}
                pp.append({p.name: d[p.name] for p in sk.card.params if p.name in d})
            # stop_on_done=False: each scripted skill runs to its own target (its done_when may sit below the Sonnet
            # predicate's thresholds, e.g. lift's lifted(obj,0.08) vs lifted(obj,0.10); fixed 2026-12-01)
            rr = run_skill(sim, sk, ids, pp, perception=None if sk.privileged else per,
                           max_steps=min(steps, sk.card.max_steps), stop_on_done=False, stop_on_skill_end=True)
            stp = np.asarray(rr.steps)
            out.setdefault("iii_reference_steps", []).append(
                {"skill": name, "max_steps_allowed": int(min(steps, sk.card.max_steps)), "min": int(stp.min()),
                 "median": float(np.median(stp)), "max": int(stp.max()),
                 "done_frac": float(np.mean(rr.success))})
        out["iii_skipped_unknown_skills"] = skipped
        # term-by-term truth at the end of the reference (before the settle window): fraction of start states per
        # top-level '&' term, plus the first start state's terms
        st_end = sim.state()
        terms0 = _top_conjuncts(succ_t[0])
        frac = {}
        for j, t0 in enumerate(terms0):
            try:
                tj = [_top_conjuncts(x)[j] for x in succ_t]
                frac[t0] = float(check(tj, st_end).mean())
            except (IndexError, Exception):  # noqa: BLE001
                frac[t0] = None
        out["iii_term_truth_end_of_reference"] = frac
        from cove.skills.static_check import geometry_record

        out["iii_geometry_end_of_reference"] = [geometry_record(st_end, scene, e, params[i].get("obj"),
                                                                params[i].get("dest")) for e, i in zip(ids, idx)]
        out["iii_term_truth_first_state"] = {t0: bool(check([t0] + ["false"] * (k - 1), st_end)[0]) for t0 in terms0}
        held = check(succ_t, sim.state())
        for _ in range(25):  # settle window
            sim.step(idle_actions(sim.state()))
            held &= check(succ_t, sim.state())
        hit |= held
        out["iii_scripted_success_through_settle"] = float(hit.mean())
    r = out["reasons"]
    if out["i_success_at_start"] >= 0.5:
        r.append(f"i: success already true at start in {out['i_success_at_start']:.2f} of start states")
    if out["i_failure_at_start"] >= 0.5:
        r.append(f"i: a failure predicate is true at start in {out['i_failure_at_start']:.2f} of start states")
    if out["ii_failure_within_10_idle_steps"] >= 0.5:
        r.append(f"ii: {out['ii_failure_within_10_idle_steps']:.2f} of episodes hit a failure predicate within 10 idle steps")
    if seq is not None and out.get("iii_scripted_success_through_settle", 0.0) == 0.0:
        r.append(f"iii: the scripted sequence {seq} never satisfies the success predicate through the settle window")
    out["pass"] = not r
    return out


@torch.no_grad()
def evaluate_student(env: SkillRLEnv, student: StudentPolicy, episodes: int, max_steps: int | None = None
                     ) -> dict[str, Any]:
    """Deterministic student rollouts (noisy perception, bank start states) until ``episodes`` episodes
    finished; success per skill = the spec's success predicate (what admission and the fallback score)."""
    student.eval()
    env.pop_stats()
    obs = env.get_observations()
    h = None
    cap = max_steps or (episodes // max(env.num_envs, 1) + 2) * env.max_episode_length + env.max_episode_length
    succ: dict[str, list[float]] = {}
    other: dict[str, list[float]] = {}
    for _ in range(int(cap)):
        if student.gru_on:
            mu, _, h = student(obs["student_frame"][None], h)
            a = mu[0]
        else:
            a, _, _ = student(obs["student"])
        obs, _, done, _ = env.step(a.clamp(-1, 1))
        if student.gru_on and h is not None:
            h = h * (1.0 - done.float())[None, :, None]
        for k, v in env.ep_stats.items():
            if k.startswith("success/"):
                succ.setdefault(k[8:], []).extend(v)
            elif k.startswith(("perturbations/", "fail_released/")):
                other.setdefault(k, []).extend(v)
        env.ep_stats.clear()
        if sum(len(v) for v in succ.values()) >= episodes:
            break
    extra = {}
    for key in ("perturbations", "fail_released"):
        if any(k.startswith(key + "/") for k in other):
            extra[key] = {k.split("/", 1)[1]: float(np.mean(v)) for k, v in other.items() if k.startswith(key + "/")}
            extra[key + "_n"] = {k.split("/", 1)[1]: float(np.sum(v)) for k, v in other.items()
                                 if k.startswith(key + "/")}
    if "perturbations" in extra:
        extra["min_perturbations_per_episode"] = {k.split("/", 1)[1]: float(np.min(v)) for k, v in other.items()
                                                  if k.startswith("perturbations/")}
    return {"success": {k: float(np.mean(v)) for k, v in succ.items()},
            "episodes": {k: len(v) for k, v in succ.items()}, **extra,
            "metric": "spec success predicate (privileged check), student on noisy perception, fresh start bank"}


if __name__ == "__main__":
    main()
