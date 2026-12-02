"""The README experiments (+ the branching-fidelity gate run). Held-out evaluation only.

    0 fidelity              branching fidelity (replay stored segments from snapshots)
    1 disturbance_recovery  methods x disturbance schedules: success, time, recovery, decomposition
    2 contingency_ablation  planner mix free / progress_only / forced_5050
    3 generalization        held-out layouts (closed loop), held-out skills (from card alone, offline),
                            corrupted frames kind x severity (offline top-1; optional closed loop)
    4 calibration           ECE / Brier per question + reliability data (offline, test labels)
    5 scaling               closed-loop success vs library size
    6 seam_gap              skill success from clean starts vs other skills' terminal / perturbed states
    7 latency               p50/p95 per layer, success vs Arbiter rate (2/4/8 Hz)
    8 abstraction           skill abstraction level coarse / mid / fine: full pipeline per level
                            (collect -> branch -> label -> train Arbiter -> closed loop), paired across levels

Every experiment writes ``<out>/<name>.json``: config, seeds, git hash, backend, n, means and
bootstrap 95% CIs, and paired comparisons on IDENTICAL seeds / disturbance schedules. Episode
traces go to ``<out>/traces/<name>/<method>[__<cond>].jsonl``. Results with backend=mock carry
``"finding": false`` and a "NOT A FINDING" stamp; cove.eval.report refuses them.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import yaml

from cove.arbiter.switching import SwitchConfig
from cove.core.io import to_jsonable
from cove.core.design import episode_cell, legacy_eval_cell  # noqa: F401 (episode_cell re-exported)
from cove.core.types import ARBITER_EVERY, CONTROL_DT, ESCALATE_SKILL, SAFE_SKILL, ArbiterInput, Disturbance
from cove.data.config import DataConfig, load_config
from cove.data.tasks import task_context
from cove.skills.library import SkillLibrary

from . import metrics as M
from .loop import DisturbanceEvent, EvalEpisode, LoopConfig, run_episodes
from .methods import BuildContext, build_method, build_vlm_arbiter, method_available

REPO = Path(__file__).resolve().parents[2]


def _code_sha1() -> dict[str, str]:
    import hashlib

    out = {}
    for rel in ("cove/skills/scripted.py", "cove/envs/isaac.py", "cove/eval/loop.py", "cove/data/branch.py"):
        try:
            out[rel] = hashlib.sha1((REPO / rel).read_bytes()).hexdigest()
        except OSError:
            out[rel] = "missing"
    return out


CODE_SHA1_AT_START = _code_sha1()  # code state this process loaded (box copy has no git)
from .provenance import provenance as _provenance  # noqa: E402

PROVENANCE_AT_START = _provenance()  # git HEAD (or synced REVISION) + md5 over skills/envs code and configs
SCHEMA = "cove.eval.result/v1"
EXPERIMENTS = ("fidelity", "disturbance_recovery", "contingency_ablation", "generalization", "calibration",
               "scaling", "seam_gap", "latency", "abstraction")
EXP_IDS = {name: i for i, name in enumerate(EXPERIMENTS)}
MOCK_STAMP = "backend=mock: pipeline check only, NOT A FINDING (DECISIONS.md #3)"
_REPLACE_KEYS = {"sizes"}


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in _REPLACE_KEYS:
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_eval_config(path: str | Path | None = None, smoke: bool = False, overrides: dict | None = None) -> dict:
    p = Path(path) if path else REPO / "configs" / "eval.yaml"
    if not p.is_absolute() and not p.exists():
        p = REPO / p  # e.g. configs/round2/eval.yaml from any working directory
    cfg = yaml.safe_load(p.read_text()) or {}
    sm = cfg.pop("smoke", {})
    if smoke:
        cfg = deep_merge(cfg, sm)
    cfg["smoke"] = bool(smoke)
    return deep_merge(cfg, overrides or {})


def git_info() -> dict[str, Any]:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    return {"hash": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain"))}


@dataclasses.dataclass
class Env:
    """Everything an experiment needs (built once per CLI run)."""

    cfg: dict
    backend: str
    out: Path
    data_cfg: DataConfig
    library: SkillLibrary
    sim: Any
    bc: BuildContext
    arbiter_cfg: dict
    log: Callable[[str], None] = print
    level: str | None = None

    def loop_cfg(self, **kw) -> LoopConfig:
        lc = dict(self.cfg.get("loop", {}))
        lc.update(kw)
        sw = dict(self.arbiter_cfg.get("switching", {}))
        fields = {f.name for f in dataclasses.fields(LoopConfig)}
        args = {k: v for k, v in lc.items() if k in fields}
        if "corruption" in args and args["corruption"] is not None:
            args["corruption"] = tuple(args["corruption"])
        return LoopConfig(switch=SwitchConfig(**sw) if sw else SwitchConfig(), **args)


class _LazySim:
    """Builds the episode simulator on first use: offline experiments (calibration on stored labels) then never
    start Kit or allocate camera buffers next to the served Arbiter models."""

    def __init__(self, factory: Callable[[], Any]):
        self._factory = factory
        self._sim = None

    def __getattr__(self, k):
        if k.startswith("_"):
            raise AttributeError(k)
        if self._sim is None:
            self._sim = self._factory()
        return getattr(self._sim, k)


def make_env(cfg: dict, backend: str, out: str | Path, log: Callable[[str], None] = print,
             library: SkillLibrary | None = None) -> Env:
    from cove.data.backends import make_sim
    from cove.data.cli import load_library

    from .levels import data_cfg_for, library_for

    level = cfg.get("level")
    data_cfg = data_cfg_for(load_config(cfg.get("data_config")), level)  # round 2: configs/round2/data.yaml
    if cfg.get("privileged_skills") is not None:
        data_cfg = dataclasses.replace(data_cfg, privileged_skills=bool(cfg["privileged_skills"]))
    if cfg.get("label_overrides"):  # sweep knob: q-hat label formula (cove/data LabelConfig fields)
        data_cfg = dataclasses.replace(data_cfg, label=dataclasses.replace(data_cfg.label, **cfg["label_overrides"]))
    if library is None:
        fb = load_library(data_cfg.library, data_cfg.privileged_skills) if level in (None, "mid") else None
        library = library_for(level, data_cfg.privileged_skills, fallback=fb) if level else fb
    lib = library
    arb_cfg = deep_merge(yaml.safe_load((REPO / "configs" / "arbiter.yaml").read_text()) or {},
                         cfg.get("arbiter_overrides") or {})  # sweep knobs: prompt / model / switching / train
    hw = tuple(cfg.get("render_hw", (240, 320)))
    sim = _LazySim(lambda: make_sim(backend, int(cfg.get("num_envs", 8)), data_cfg.collect.scene, render_hw=hw))
    bc = BuildContext(backend, lib, data_cfg, arb_cfg, cfg.get("planner", "mock"), int(cfg.get("branch_envs", 32)),
                      hw, data_cfg.collect.scene, branch_remote=cfg.get("branch_remote"))
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    return Env(cfg, backend, o, data_cfg, lib, sim, bc, arb_cfg, log, level)


# --------------------------------------------------------------------------
# Episodes (held-out seeds only)
# --------------------------------------------------------------------------
def _task_objects(data_cfg: DataConfig, task: str) -> tuple[str | None, str | None]:
    plan = data_cfg.plans.get(task)
    obj = dest = None
    for _, p in (plan.steps if plan else []):
        obj = obj or p.get("obj")
        dest = dest or p.get("dest") or p.get("base")
    return obj, dest


def disturbance_event(kind: str, obj: str | None, dest: str | None, mag: float, rng: np.random.Generator,
                      max_steps: int) -> DisturbanceEvent | None:
    hold = f"holding({obj})" if obj else "holding(any)"
    dl = max_steps // 2
    if kind == "none":
        return None
    if kind == "slip":
        return DisturbanceEvent(Disturbance("slip", obj, mag), when=hold, after=int(rng.integers(15, 40)), deadline=dl)
    if kind in ("push", "tip"):
        return DisturbanceEvent(Disturbance(kind, obj, mag), at_step=int(rng.integers(40, 160)))
    if kind == "move_target":
        return DisturbanceEvent(Disturbance("move_target", dest, mag), when=hold, after=int(rng.integers(10, 30)),
                                deadline=dl)
    if kind == "ee_bump":
        return DisturbanceEvent(Disturbance("ee_bump", None, mag), when=hold, after=int(rng.integers(10, 40)),
                                deadline=dl)
    if kind == "push_after_hover":  # env 3 (boss 2026-12-02): object pushed once the open hand hovers over it
        return DisturbanceEvent(Disturbance("push", obj, mag), when=f"above(ee,{obj},0.02) & ~holding(any)",
                                after=int(rng.integers(3, 12)), deadline=dl)
    raise ValueError(kind)


def make_episodes(env: Env, eval_set: str = "test", n: int | None = None, kinds: Sequence[str] | None = None,
                  tasks: Sequence[str] | None = None) -> list[EvalEpisode]:
    """Deterministic held-out episodes: seeds from the TEST ranges of configs/data.yaml (never train/val)."""
    c = env.data_cfg.collect
    n = int(env.cfg.get("episodes", {}).get(eval_set, 8) if n is None else n)
    base = c.seed_base["test"] if eval_set == "test" else c.heldout_seed_base
    if env.cfg.get("eval_split", "test") == "val":  # sweeps tune on VALIDATION seeds only
        base = c.seed_base["val"] + (0 if eval_set == "test" else 500_000)
        eval_set = f"val_{eval_set}"
    if env.cfg.get("eval_split", "test") == "train":  # DAgger collection on TRAIN-range seeds (beyond collect's)
        base = c.seed_base["train"] + 100_000
        eval_set = f"train_{eval_set}"
    tr = [(c.seed_base["train"], c.seed_base["val"]), (c.seed_base["val"], c.seed_base["test"])]
    test_lo = min(c.seed_base["test"], c.heldout_seed_base)
    tasks = [t for t in (tasks or env.cfg.get("tasks") or c.tasks) if t in env.data_cfg.plans]
    kinds = list(kinds if kinds is not None else env.cfg.get("disturbance_kinds", ["none"]))
    lo, hi = env.cfg.get("disturbance_magnitude", [0.5, 1.5])
    max_steps = int(env.cfg.get("loop", {}).get("max_steps", 900))
    # episode_design: "crossed" (round 2: every task x kind cell equally often, configs/eval.yaml) or "legacy"
    # (the old rotation, the code default so pre-round-2 configs/results reproduce)
    design = str(env.cfg.get("episode_design", "legacy"))
    cell = {"crossed": episode_cell, "legacy": legacy_eval_cell}[design]
    out = []
    off = int(env.cfg.get("episode_offset", 0) or 0)  # extend a paired design with NEW seeds (never re-run/drop)
    for i in range(off, off + n):
        seed = int(base) + i
        # test split: never a train/val seed; val split (sweeps): never a train seed and never a TEST seed
        split_ = env.cfg.get("eval_split", "test")
        bad = (tr[:1] + [(test_lo, 10**12)] if split_ == "val" else
               [(c.seed_base["val"], 10**12)] if split_ == "train" else tr)
        assert not any(a <= seed < b for a, b in bad), "eval seed inside a forbidden seed range"
        ti, ki = cell(i, len(tasks), max(len(kinds), 1))
        task = tasks[ti]
        rng = np.random.default_rng([seed, 99])
        kind = kinds[ki] if kinds else "none"
        obj, dest = _task_objects(env.data_cfg, task)
        ev = disturbance_event(kind, obj, dest, float(rng.uniform(lo, hi)), rng, max_steps)
        out.append(EvalEpisode(f"{eval_set}-{seed:08d}-{kind}", seed, task, eval_set, (ev,) if ev else ()))
    return out


# --------------------------------------------------------------------------
# Running + summarizing
# --------------------------------------------------------------------------
def _decomposer(env: Env):
    from .foresight import Foresight, ForesightConfig

    d = env.cfg.get("decomposer", {})
    return env.bc.foresight(ForesightConfig(rollouts=int(d.get("rollouts", 2)),
                                     follow_up_horizon=int(d.get("follow_up_horizon", 120))))


def run_method(env: Env, name: str, episodes: Sequence[EvalEpisode], loop_cfg: LoopConfig, exp: str,
               cond: str = "", library: SkillLibrary | None = None, spec_override: dict | None = None,
               decomposer: Any = None) -> dict[str, Any]:
    spec = dict(env.cfg["methods"][name])
    spec.update(spec_override or {})
    ok, note = method_available(spec, env.backend)
    if not ok:
        return {"available": False, "note": note, "privileged": spec.get("kind") in ("oracle", "greedy_foresight")}
    lib = library or env.library
    bc = dataclasses.replace(env.bc, library=lib) if library is not None else env.bc
    m = build_method(name, spec, bc, loop_cfg)
    rec = None
    if env.cfg.get("record_frames"):  # opt-in demo frames (cove.eval.video); RAM holds one batch
        from .video import EpisodeRecorder
        rec = EpisodeRecorder(env.data_cfg, loop_cfg, env.out / "frames" / exp / f"{name}{'__' + cond if cond else ''}",
                              name)
        m = rec.wrap_method(m)
    sj = env.bc._stage_judge
    sj0 = (sj.stats.calls, sj.stats.usd, len(sj.stats.latency_s), dict(sj.stats.tokens)) if sj is not None else None
    t0 = time.perf_counter()
    res = run_episodes(rec.wrap_sim(env.sim) if rec else env.sim, lib, episodes, m, loop_cfg, env.data_cfg, decomposer,
                       log=lambda s: env.log(f"[{exp}{'/' + cond if cond else ''}] {s}"))
    wall = time.perf_counter() - t0
    if rec is not None:
        rec.save(res)
    tdir = env.out / "traces" / exp
    tdir.mkdir(parents=True, exist_ok=True)
    with open(tdir / f"{name}{'__' + cond if cond else ''}.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(to_jsonable({"outcome": r.outcome, "trace": r.trace})) + "\n")
    compute = m.stats_fn([]) if m.stats_fn else {}
    sj = env.bc._stage_judge if sj0 is None else sj
    if sj is not None and sj0 is not None:
        lat = np.asarray(sj.stats.latency_s[sj0[2]:] or [np.nan])
        n_ep = max(len(res), 1)
        compute = {**(compute or {}), "stage_judge": {
            "calls": sj.stats.calls - sj0[0], "calls_per_episode": (sj.stats.calls - sj0[0]) / n_ep,
            "usd": sj.stats.usd - sj0[1], "usd_per_call": (sj.stats.usd - sj0[1]) / max(sj.stats.calls - sj0[0], 1),
            "latency_p50_s": float(np.nanpercentile(lat, 50)), "latency_p95_s": float(np.nanpercentile(lat, 95)),
            "tokens": {k: sj.stats.tokens[k] - sj0[3].get(k, 0) for k in sj.stats.tokens}}}
    return {"available": True, "privileged": m.privileged, "labels": m.labels, "spec": spec,
            "outcomes": [r.outcome for r in res], "traces": [r.trace for r in res], "wall_s": wall,
            "compute": compute}


def episode_arrays(outcomes: Sequence[dict]) -> dict[str, list]:
    succ = [float(o["success"]) for o in outcomes]
    ttc = [o["time_to_completion_s"] for o in outcomes]
    rec, ttr = [], []
    for o in outcomes:
        ds = o["disturbances"]
        rec.append(float(np.mean([d["recovered"] for d in ds])) if ds else None)
        t = [d["time_to_recover_s"] for d in ds if d["recovered"]]
        ttr.append(float(np.mean(t)) if t else None)
    return {"success": succ, "time_to_completion_s": ttc, "recovery": rec, "time_to_recover_s": ttr,
            "escalations": [o["n_escalations"] for o in outcomes], "starts": [o["n_starts"] for o in outcomes],
            "flapping_rate": [o.get("flapping_rate") for o in outcomes],
            "chunk_ticks": [o.get("chunk_ticks_mean") for o in outcomes],
            "option_set_size": [o.get("option_set_size") for o in outcomes],
            "n_candidates": [(o.get("planner") or {}).get("n_candidates") for o in outcomes],
            "missing_option_rate": [o.get("missing_option_rate") for o in outcomes],
            "planner_output_tokens": [((o.get("planner") or {}).get("tokens") or {}).get("output_tokens")
                                      for o in outcomes],
            "planner_input_tokens": [sum(((o.get("planner") or {}).get("tokens") or {}).get(k, 0) for k in
                                         ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
                                     for o in outcomes]}


def summarize_outcomes(outcomes: Sequence[dict], n_boot: int, seed: int = 0) -> dict[str, Any]:
    arr = episode_arrays(outcomes)
    out = {k: M.summarize(v, n_boot, seed) for k, v in arr.items()}
    by: dict[str, list[dict]] = {}
    for o in outcomes:
        k = o["disturbances"][0]["kind"] if o["disturbances"] else (o["episode_id"].rsplit("-", 1)[-1])
        by.setdefault(k, []).append(o)
    out_by = {k: {"success": M.summarize(episode_arrays(v)["success"], n_boot, seed),
                  "recovery": M.summarize(episode_arrays(v)["recovery"], n_boot, seed)} for k, v in sorted(by.items())}
    return {"metrics": out, "by_disturbance": out_by, "n": len(outcomes)}


def paired(outcomes_a: Sequence[dict], outcomes_b: Sequence[dict], n_boot: int, seed: int = 0) -> dict[str, Any]:
    ea = [o["episode_id"] for o in outcomes_a]
    eb = [o["episode_id"] for o in outcomes_b]
    if ea != eb:
        raise ValueError("paired comparison on different episode lists")
    a, b = episode_arrays(outcomes_a), episode_arrays(outcomes_b)
    return {k: M.paired_diff(a[k], b[k], n_boot, seed) for k in ("success", "recovery", "time_to_completion_s",
                                                                 "time_to_recover_s")}


def write_result(env: Env, exp: str, body: dict[str, Any], seeds: Sequence[int] = (),
                 extra_cfg: dict | None = None) -> Path:
    mock = env.backend == "mock"
    from .levels import skill_sources

    res = {"schema": SCHEMA, "experiment": exp, "exp_id": EXP_IDS.get(exp), "backend": env.backend,
           "level": env.level or "mid", "skill_sources": skill_sources(env.library),
           "split": env.cfg.get("eval_split", "test"), "variant": env.cfg.get("variant"),
           "privileged_skills": bool(env.data_cfg.privileged_skills),
           "finding": not mock and not env.cfg.get("smoke"), "smoke": bool(env.cfg.get("smoke")),
           "stamp": MOCK_STAMP if mock else ("smoke run: not a finding" if env.cfg.get("smoke") else ""),
           "git": git_info(), "code_sha1_at_start": CODE_SHA1_AT_START,
           "provenance": PROVENANCE_AT_START, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "isaac_slot0_idle": env.backend == "isaac",
           "planner_stage": ("tracked (PRIVILEGED mock-planner stage: diagnostic/secondary condition)"
                             if (env.cfg.get("loop") or {}).get("planner_stage") == "tracked" else
                             "arbiter (stage advances on the controller's own goal_reached; non-privileged)"),
           "goal_source": (env.cfg.get("loop") or {}).get("goal_source", "method"),
           "config": {"eval": env.cfg, "data_privileged_skills": env.data_cfg.privileged_skills,
                      "library_version": env.library.version, "library": [c.name for c in env.library.cards()],
                      **(extra_cfg or {})},
           "seeds": [int(s) for s in seeds], **body}
    path = env.out / f"{exp}{'__' + env.cfg['variant'] if env.cfg.get('variant') else ''}.json"
    path.write_text(json.dumps(to_jsonable(res), indent=1, default=str))
    env.log(f"[{exp}] wrote {path}")
    return path


def _method_block(r: dict, n_boot: int, good: float) -> dict[str, Any]:
    from .gates import decompose

    if not r.get("available"):
        return {k: v for k, v in r.items() if k in ("available", "note", "privileged")}
    s = summarize_outcomes(r["outcomes"], n_boot)
    return {"available": True, "privileged": r["privileged"], "labels": r["labels"], "spec": r["spec"],
            **s, "decomposition": decompose(r["outcomes"], r["traces"], good), "compute": r["compute"],
            "wall_s": r["wall_s"], "episodes": [o["episode_id"] for o in r["outcomes"]]}


# --------------------------------------------------------------------------
# 0. Branching fidelity
# --------------------------------------------------------------------------
def exp_fidelity(env: Env) -> Path:
    import tempfile

    from cove.data.branch import fidelity_check
    from cove.data.collect import Collector, episode_specs

    e = env.cfg["experiments"]["fidelity"]
    dc = dataclasses.replace(env.data_cfg, collect=dataclasses.replace(
        env.data_cfg.collect, render_hw=tuple(env.cfg.get("render_hw", (240, 320))), num_envs=env.sim.num_envs,
        store_trace=True, disturb_prob=1.0))
    specs = [s for s in episode_specs(dc) if s.split == "test"][: int(e.get("episodes", 4))]
    with tempfile.TemporaryDirectory(prefix="cove_fid_") as root:
        Collector(env.sim, env.library, dc, root, log=lambda s: None).run(specs)
        tol = float(env.cfg.get("gates", {}).get("fidelity_tol_m", 1e-3)) if env.backend != "mock" else 0.0
        out = fidelity_check(env.sim, root, n_states=8, horizon=int(e.get("horizon", 60)), tol=tol)
    return write_result(env, "fidelity", {"summary": {"max_divergence": out["max_divergence"], "tol": out["tol"],
                                                      "pass": out["pass"], "n_states": len(out["per_state"])},
                                          "per_state": out["per_state"]}, [s.seed for s in specs])


# --------------------------------------------------------------------------
# 1. Disturbance recovery
# --------------------------------------------------------------------------
def exp_disturbance_recovery(env: Env) -> Path:
    e = env.cfg["experiments"]["disturbance_recovery"]
    n_boot = int(env.cfg.get("n_boot", 2000))
    lc = env.loop_cfg()
    eps = make_episodes(env, "test")
    dec = _decomposer(env) if lc.decompose else None
    runs = {}
    for name in e["methods"]:
        runs[name] = run_method(env, name, eps, lc, "disturbance_recovery", decomposer=dec)
    ref = e.get("reference", "cove_arbiter")
    methods = {k: _method_block(r, n_boot, lc.good_thresh) for k, r in runs.items()}
    pairs = {}
    if runs.get(ref, {}).get("available"):
        for k, r in runs.items():
            if k != ref and r.get("available"):
                pairs[f"{ref} - {k}"] = paired(runs[ref]["outcomes"], r["outcomes"], n_boot)
    return write_result(env, "disturbance_recovery", {
        "reference": ref, "methods": methods, "paired": pairs,
        "privileged_methods": [k for k, m in methods.items() if m.get("privileged")],
        "decomposer": dec.stats.as_dict() if dec else None}, [x.seed for x in eps],
        {"loop": dataclasses.asdict(lc), "episodes": [dataclasses.asdict(x) for x in eps]})


# --------------------------------------------------------------------------
# 2. Contingency ablation
# --------------------------------------------------------------------------
def exp_contingency_ablation(env: Env) -> Path:
    e = env.cfg["experiments"]["contingency_ablation"]
    n_boot = int(env.cfg.get("n_boot", 2000))
    lc = env.loop_cfg(decompose=False)
    eps = make_episodes(env, "test")
    name = e.get("method", "cove_arbiter")
    runs = {mode: run_method(env, name, eps, lc, "contingency_ablation", mode, spec_override={"planner_mode": mode})
            for mode in e.get("modes", ["free", "progress_only", "forced_5050"])}
    conds = {k: _method_block(r, n_boot, lc.good_thresh) for k, r in runs.items()}
    mix = {}
    for k, r in runs.items():
        if r.get("available"):
            p = [ops for tr in r["traces"] for ops in tr["option_sets"]]
            nr = [sum(1 for o in s["options"] if o[2] == "recovery" and o[1] != SAFE_SKILL) for s in p]
            npg = [sum(1 for o in s["options"] if o[2] == "progress") for s in p]
            mix[k] = {"recovery_frac": float(np.sum(nr) / max(1, np.sum(nr) + np.sum(npg))), "n_sets": len(p)}
    pairs = {}
    if runs.get("free", {}).get("available"):
        for k, r in runs.items():
            if k != "free" and r.get("available"):
                pairs[f"free - {k}"] = paired(runs["free"]["outcomes"], r["outcomes"], n_boot)
    return write_result(env, "contingency_ablation", {"method": name, "conditions": conds, "paired": pairs,
                                                      "option_mix": mix}, [x.seed for x in eps],
                        {"loop": dataclasses.asdict(lc)})


# --------------------------------------------------------------------------
# Offline evaluation on held-out (test) labels
# --------------------------------------------------------------------------
def _test_labels(env: Env) -> Path | None:
    from .data_utils import labels_file

    root = env.cfg.get("data_root")
    return labels_file(root, env.cfg.get("eval_split", "test"), env.cfg.get("label_version")) if root else None


def offline_predict(arbiter, jsonl: Path, corruption: tuple[str, int] | None = None, batch: int = 4
                    ) -> dict[str, np.ndarray]:
    """Run an Arbiter over a labeled JSONL (test split). Returns aligned arrays for metrics."""
    from cove.arbiter.dataset import example_from_json, load_frames
    from cove.envs.corruptions import corrupt

    from cove.data.proprio import proprio_text

    lines = [l for l in Path(jsonl).read_text().splitlines() if l.strip()]
    items = [example_from_json(l) for l in lines]
    props = [json.loads(l).get("proprio") for l in lines]  # v4b (rendered only if the Arbiter's prompt uses it)
    xs, exs = [], []
    for i, (ex, cur) in enumerate(items):
        p = Path(ex.frames_path)
        p = p if p.is_absolute() else Path(jsonl).parent / p
        fr = load_frames(p)
        if corruption is not None:
            fr = [corrupt(f, corruption[0], int(corruption[1]), seed=i * 31 + k) for k, f in enumerate(fr)]
        pr = props[i]
        xs.append(ArbiterInput(ex.goal, ex.subgoal, fr, list(ex.options), cur,
                               proprio=proprio_text(pr["w"], pr["ee"], pr["lags"]) if pr else None))
        exs.append(ex)
    outs = []
    for s in range(0, len(xs), batch):
        chunk = xs[s:s + batch]
        outs += arbiter.decide_batch(chunk) if hasattr(arbiter, "decide_batch") else [arbiter.decide(x) for x in chunk]
    K = max((len(ex.options) for ex in exs), default=1)
    N = len(exs)
    qp, qh, mask = np.zeros((N, K)), np.zeros((N, K)), np.zeros((N, K), bool)
    yp, yy = np.zeros((N, 3)), np.full((N, 3), np.nan)
    skills = []
    for i, (ex, o) in enumerate(zip(exs, outs)):
        k = len(ex.options)
        qp[i, :k], qh[i, :k], mask[i, :k] = o.q, ex.q_hat, True
        yp[i] = (o.on_track, o.goal_reached, o.no_option)
        yy[i] = (ex.on_track, ex.goal_reached, ex.no_option)
        skills.append([op.skill for op in ex.options])
    return {"q_pred": qp, "q_hat": qh, "mask": mask, "yesno_pred": yp, "yesno_y": yy,
            "yesno_valid": np.isfinite(yy), "skills": skills, "n": N}


def _top1_vec(d: dict) -> np.ndarray:
    qp, qh, m = d["q_pred"], d["q_hat"], d["mask"]
    if len(qp) == 0:
        return np.zeros(0)
    ch = np.argmax(np.where(m, qp, -np.inf), -1)
    best = np.where(m, qh, -np.inf).max(-1)
    return (np.take_along_axis(qh, ch[:, None], 1)[:, 0] >= best - 1e-9).astype(float)


def _regret_vec(d: dict) -> np.ndarray:
    return M.regret(d["q_pred"], d["q_hat"], d["mask"]) if d["n"] else np.zeros(0)


def offline_metrics(d: dict, n_boot: int, n_bins: int = 10) -> dict[str, Any]:
    if d["n"] == 0:
        return {"n": 0}
    met = M.arbiter_metrics(d["q_pred"], d["q_hat"], d["mask"], d["yesno_pred"], d["yesno_y"], d["yesno_valid"],
                            n_bins)
    met["top1_ci"] = M.summarize(_top1_vec(d), n_boot)
    met["regret_ci"] = M.summarize(_regret_vec(d), n_boot)
    nb = max(50, n_boot // 4)
    met["choice"]["ece_ci"] = M.metric_bootstrap(lambda p, y, m: M.ece(p, y, m, n_bins),
                                                 [d["q_pred"], d["q_hat"], d["mask"]], nb)
    for j, k in enumerate(("on_track", "goal_reached", "no_option")):
        met[k]["ece_ci"] = M.metric_bootstrap(lambda p, y, v: M.ece(p, y, v, n_bins),
                                              [d["yesno_pred"][:, j], d["yesno_y"][:, j], d["yesno_valid"][:, j]], nb)
    return met


def _offline_arbiter(env: Env, name: str):
    spec = dict(env.cfg["methods"][name])
    if spec.get("kind") != "arbiter":
        return None, {"available": False, "note": f"{spec.get('kind')} is not an offline-evaluable Arbiter"}
    ok, note = method_available(spec, env.backend)
    if not ok:
        return None, {"available": False, "note": note}
    if spec.get("remote"):
        from .arbiter_server import RemoteArbiter

        return RemoteArbiter(spec["remote"], name), {"available": True, "labels": {"remote": spec["remote"]},
                                                     "spec": spec}
    arb, labels = build_vlm_arbiter(spec.get("model", "d3_lora"), {**spec, "name": name}, env.bc)
    return arb, {"available": True, "labels": labels, "spec": spec}


def _subset(d: dict, idx: np.ndarray) -> dict:
    out = {k: (v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx]) for k, v in d.items() if k != "n"}
    out["n"] = len(idx)
    return out


# --------------------------------------------------------------------------
# 3. Generalization
# --------------------------------------------------------------------------
def exp_generalization(env: Env) -> Path:
    e = env.cfg["experiments"]["generalization"]
    n_boot = int(env.cfg.get("n_boot", 2000))
    lc = env.loop_cfg(decompose=False)
    name = e.get("method", "cove_arbiter")
    body: dict[str, Any] = {"method": name}
    # --- held-out layouts (closed loop): test seeds vs held-out-layout seeds ---
    eps_t = make_episodes(env, "test", kinds=["none"])
    eps_h = make_episodes(env, "test_heldout_layout", kinds=["none"])
    rt = run_method(env, name, eps_t, lc, "generalization", "layout_test")
    rh = run_method(env, name, eps_h, lc, "generalization", "layout_heldout")
    body["layouts"] = {"test": _method_block(rt, n_boot, lc.good_thresh),
                       "heldout_layout": _method_block(rh, n_boot, lc.good_thresh)}
    body["objects"] = {"status": "not_run", "note": "scene config has no held-out object set yet (milestone 8)"}
    cc = e.get("closed_loop_corruption")
    if cc:
        rc = run_method(env, name, eps_t, env.loop_cfg(decompose=False, corruption=(cc["kind"], cc["severity"])),
                        "generalization", f"corrupt_{cc['kind']}{cc['severity']}")
        body["closed_loop_corruption"] = {"kind": cc["kind"], "severity": cc["severity"],
                                          **_method_block(rc, n_boot, lc.good_thresh)}
        if rt.get("available") and rc.get("available"):
            body["closed_loop_corruption"]["paired_clean_minus_corrupt"] = paired(rt["outcomes"], rc["outcomes"],
                                                                                  n_boot)
    # --- offline: held-out skills + corrupted frames ---
    jsonl = _test_labels(env)
    held = {c.name for c in env.library.cards() if c.held_out}
    off: dict[str, Any] = {}
    summary_corr: dict[str, Any] = {}
    if jsonl is None:
        body["offline"] = {"status": "not_run", "note": "no data_root with labels/v*/test.jsonl"}
    else:
        max_sev = int(env.cfg.get("gates", {}).get("corrupted_max_severity", 3))
        for m in e.get("offline_methods", [name]):
            arb, info = _offline_arbiter(env, m)
            if arb is None:
                off[m] = info
                continue
            clean = offline_predict(arb, jsonl)
            best_skill = [sk[int(np.argmax(np.where(clean["mask"][i, :len(sk)], clean["q_hat"][i, :len(sk)], -1)))]
                          for i, sk in enumerate(clean["skills"])]
            ho = np.array([s in held for s in best_skill], bool)
            res = {**info, "clean": offline_metrics(clean, n_boot),
                   "heldout_skills": {"skills": sorted(held),
                                      "best_is_heldout": offline_metrics(_subset(clean, np.nonzero(ho)[0]), n_boot),
                                      "best_is_trained": offline_metrics(_subset(clean, np.nonzero(~ho)[0]), n_boot)},
                   "corrupted": {}}
            t_clean = _top1_vec(clean)
            drops = []
            for kind in e.get("corruption_kinds", []):
                for sev in e.get("severities", [3]):
                    d = offline_predict(arb, jsonl, (kind, int(sev)))
                    pd = M.paired_diff(t_clean, _top1_vec(d), n_boot)
                    res["corrupted"][f"{kind}@{sev}"] = {"top1": M.summarize(_top1_vec(d), n_boot),
                                                         "clean_minus_corrupt_top1": pd,
                                                         "regret": M.summarize(_regret_vec(d), n_boot)}
                    if int(sev) <= max_sev:
                        drops.append((pd["mean"], f"{kind}@{sev}"))
            worst = max(drops) if drops else (float("nan"), None)
            summary_corr[m] = {"clean_top1": float(t_clean.mean()) if len(t_clean) else float("nan"),
                               "worst_drop": worst[0], "worst": worst[1], "max_severity": max_sev,
                               "n": int(clean["n"])}
            off[m] = res
        body["offline"] = {"labels": str(jsonl), "methods": off}
    body["summary"] = {"corruption": summary_corr}
    seeds = [x.seed for x in eps_t + eps_h]
    return write_result(env, "generalization", body, seeds, {"loop": dataclasses.asdict(lc)})


# --------------------------------------------------------------------------
# 4. Calibration
# --------------------------------------------------------------------------
def exp_calibration(env: Env) -> Path:
    e = env.cfg["experiments"]["calibration"]
    n_boot = int(env.cfg.get("n_boot", 2000))
    jsonl = _test_labels(env)
    if jsonl is None:
        return write_result(env, "calibration", {"status": "not_run",
                                                 "note": "no data_root with labels/v*/test.jsonl", "summary": {}})
    methods, top1, ece, preds = {}, {}, {}, {}
    for m in e.get("methods", []):
        arb, info = _offline_arbiter(env, m)
        if arb is None:
            methods[m] = info
            continue
        d = offline_predict(arb, jsonl)
        preds[m] = d
        np.savez(env.out / f"offline_preds_{m}_{env.cfg.get('eval_split', 'test')}.npz",  # post-hoc calibration studies
                 **{k: v for k, v in d.items() if isinstance(v, np.ndarray)})
        met = offline_metrics(d, n_boot, int(e.get("n_bins", 10)))
        methods[m] = {**info, **met}
        top1[m] = met.get("top1_ci")
        ece[m] = {"choice": met["choice"]["ece"], **{k: met[k]["ece"] for k in ("on_track", "goal_reached",
                                                                              "no_option")}}
    paired_top1 = {}
    g = env.cfg.get("gates", {}).get("method", "cove_arbiter")
    for m in preds:
        if m != g and g in preds:
            paired_top1[f"{g} - {m}"] = M.paired_diff(_top1_vec(preds[g]), _top1_vec(preds[m]), n_boot)
            paired_top1[f"{g} - {m} (regret, lower is better)"] = M.paired_diff(_regret_vec(preds[g]),
                                                                                _regret_vec(preds[m]), n_boot)
    return write_result(env, "calibration", {"labels": str(jsonl), "methods": methods,
                                             "summary": {"top1": top1, "ece": ece, "paired_top1": paired_top1}})


# --------------------------------------------------------------------------
# 5. Scaling over library size
# --------------------------------------------------------------------------
def exp_scaling(env: Env) -> Path:
    from cove.skills.defaults import default_library

    e = env.cfg["experiments"]["scaling"]
    n_boot = int(env.cfg.get("n_boot", 2000))
    lc = env.loop_cfg(decompose=False)
    eps = make_episodes(env, "test")
    name = e.get("method", "cove_arbiter")
    sizes, rows = {}, {}
    for sname, include in e.get("sizes", {}).items():
        lib = default_library(env.data_cfg.privileged_skills, include=include)
        ck = (e.get("checkpoints") or {}).get(sname)
        r = run_method(env, name, eps, lc, "scaling", sname, library=lib,
                       spec_override={"checkpoint": ck} if ck else None)
        rows[sname] = r
        sizes[sname] = {"n_skills": len(lib), "skills": [c.name for c in lib.cards()], "checkpoint": ck,
                        **_method_block(r, n_boot, lc.good_thresh)}
    curve = [{"size": v["n_skills"], "name": k, "success": v.get("metrics", {}).get("success")}
             for k, v in sizes.items()]
    return write_result(env, "scaling", {"method": name, "sizes": sizes, "curve": sorted(curve, key=lambda r: r["size"])},
                        [x.seed for x in eps], {"loop": dataclasses.asdict(lc)})


# --------------------------------------------------------------------------
# 6. Seam gap
# --------------------------------------------------------------------------
def exp_seam_gap(env: Env) -> Path:
    from cove.core.predicates import check_batch, format_template
    from cove.envs.perception import PerceptionModel
    from cove.skills.defaults import default_library
    from cove.skills.runner import run_skill

    e = env.cfg["experiments"]["seam_gap"]
    n_boot = int(env.cfg.get("n_boot", 2000))
    teacher = default_library(True)
    ev_priv = bool(e.get("evaluated_privileged", False))
    lib = default_library(ev_priv)
    sim = env.sim
    B = sim.num_envs
    scene = sim.scene_info()
    n_starts = int(e.get("n_starts", 32))
    pert = e.get("perturb", {"kind": "ee_bump", "magnitude": 0.5})
    split = env.cfg.get("eval_split", "test")  # sweeps: validation range (never test seeds for tuning)
    base = env.data_cfg.collect.seed_base[split] + 500_000  # inside the split's range, disjoint from episodes
    rows: dict[str, Any] = {}
    seeds_used = []

    def run_chain(L, chain, ids, per):
        for s, p in chain:
            sk = L.make(s)
            run_skill(sim, sk, ids, p, perception=None if sk.privileged else per)

    for task in e.get("tasks") or env.cfg.get("tasks", []):
        plan = env.data_cfg.plans.get(task)
        if not plan:
            continue
        steps = [(s, p) for s, p in plan.steps if s in lib]
        for k in range(1, min(len(steps), 1 + int(e.get("max_steps_per_task") or len(steps)))):
            skill, params = steps[k]
            key = f"{task}:{k}:{skill}"
            res = {c: [] for c in ("clean", "seam", "perturbed")}
            pre = {c: [] for c in res}
            for c0 in range(0, n_starts, B):
                seeds = [base + c0 + j for j in range(B)]
                seeds_used += seeds
                for cond in res:
                    sim.reset(seeds)
                    ids = list(range(B))
                    per = PerceptionModel(B, len(scene.objects), seeds=seeds)
                    run_chain(teacher if cond == "clean" else lib, steps[:k], ids, per)
                    if cond == "perturbed":
                        sim.disturb(Disturbance(pert["kind"], pert.get("target"), float(pert["magnitude"])), ids)
                    st = sim.state()
                    pr = check_batch(format_template(lib.card(skill).precondition, params), st, scene)
                    sk = lib.make(skill)
                    r = run_skill(sim, sk, ids, params, perception=None if sk.privileged else per)
                    n = min(B, n_starts - c0)
                    res[cond] += [float(x) for x in r.success[:n]]
                    pre[cond] += [bool(x) for x in pr[:n]]
            row = {}
            for cond in res:
                s = np.asarray(res[cond])
                p = np.asarray(pre[cond])
                row[cond] = {"success": M.summarize(s, n_boot), "precondition_rate": float(p.mean()),
                             "success_given_pre": M.summarize(s[p], n_boot)}
            row["gap_clean_minus_seam"] = M.paired_diff(res["clean"], res["seam"], n_boot)
            row["gap_clean_minus_perturbed"] = M.paired_diff(res["clean"], res["perturbed"], n_boot)
            rows[key] = row
    gaps = [r["gap_clean_minus_seam"]["mean"] for r in rows.values()]
    return write_result(env, "seam_gap", {"evaluated_privileged": ev_priv, "rows": rows,
                                          "summary": {"mean_gap_clean_minus_seam": float(np.mean(gaps)) if gaps
                                                      else float("nan")}}, sorted(set(seeds_used)))


# --------------------------------------------------------------------------
# 7. Latency
# --------------------------------------------------------------------------
def _p(a: Sequence[float]) -> dict[str, float]:
    x = np.asarray([v for v in a if v is not None], float)
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), "p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)),
            "mean": float(x.mean())}


def exp_latency(env: Env) -> Path:
    e = env.cfg["experiments"]["latency"]
    n_boot = int(env.cfg.get("n_boot", 2000))
    name = e.get("method", "cove_arbiter")
    eps = make_episodes(env, "test")
    rates, layer_rows = {}, {}
    p95 = None
    for hz in e.get("rates_hz", [8]):
        every = max(1, int(round(50 / float(hz)))) if float(hz) != 8 else ARBITER_EVERY
        lc = env.loop_cfg(decompose=False, arbiter_every=every,
                          arbiter_delay_mode=e.get("arbiter_delay_mode", "measured"),
                          planner_latency_mode=e.get("planner_latency_mode", "measured"))
        r = run_method(env, name, eps, lc, "latency", f"{hz}hz")
        blk = _method_block(r, n_boot, lc.good_thresh)
        if r.get("available"):
            arb = [k["ms"] for tr in r["traces"] for k in tr["ticks"]]
            pl = [o["planner"]["latency_s"].get("p50") for o in r["outcomes"]]
            raw_pl = [tr for tr in r["traces"]]
            ctl = [tr["timing"]["control_step_ms"] for tr in raw_pl]
            layers = {"arbiter_ms": _p(arb),
                      "planner_ms_episode_p50": _p([None if v is None else v * 1e3 for v in pl]),
                      "control_step_ms_batch_p50": _p([c.get("p50") for c in ctl]),
                      "sim_step_ms_batch_p50": _p([tr["timing"]["sim_step_ms"].get("p50") for tr in raw_pl]),
                      "render_ms_batch_p50": _p([tr["timing"]["render_ms"].get("p50") for tr in raw_pl])}
            l3 = [c.get("p50", 0) - tr["timing"]["sim_step_ms"].get("p50", 0) for c, tr in zip(ctl, raw_pl)]
            layers["layer3_ms_batch_p50"] = _p(l3)
            layer_rows[f"{hz}hz"] = layers
            if float(hz) == max(map(float, e.get("rates_hz", [8]))):
                p95 = layers["arbiter_ms"].get("p95")
        rates[f"{hz}hz"] = {"arbiter_every": every, **blk}
    return write_result(env, "latency", {"method": name, "rates": rates, "layers": layer_rows,
                                         "summary": {"arbiter_p95_ms": {name: p95}, "note":
                                                     "arbiter_ms = decide() wall/latency per tick at the fastest rate"}},
                        [x.seed for x in eps])


# --------------------------------------------------------------------------
# 8. Skill abstraction level
# --------------------------------------------------------------------------
HYPOTHESIS_8 = ("UNDER TEST (not assumed): coarse leaves the Arbiter little to decide and recovery is "
                "all-or-nothing; fine makes options visually indistinguishable and turns the Arbiter into a slow "
                "controller; mid is the sweet spot at 3 <~ T_k/T_A <~ 15.")


def _branch_cost(root: Path) -> dict[str, Any]:
    from cove.data.storage import read_jsonl

    rows = [r for r in read_jsonl(root / "logs" / "throughput.jsonl") if r.get("stage") == "branch"]
    env_steps = float(sum(r.get("env_steps", 0) for r in rows))
    seconds = float(sum(r.get("seconds", 0) for r in rows))
    n_states = len(list((root / "branches").glob("*/*.eval.json"))) if (root / "branches").exists() else 0
    return {"branch_env_steps": env_steps, "branch_seconds": seconds, "labeled_states": n_states,
            "env_steps_per_labeled_state": env_steps / n_states if n_states else float("nan")}


def _label_counts(root: Path) -> dict[str, Any]:
    from .data_utils import labels_file

    p = labels_file(root, "train")
    if p is None:
        return {}
    meta = p.parent / "meta.json"
    return json.loads(meta.read_text()).get("counts", {}) if meta.exists() else {}


def _distinguishability(lib: SkillLibrary, dcfg: DataConfig, root: Path, delta: float) -> dict[str, Any]:
    from cove.data.stats import dataset_report

    try:
        rep = dataset_report(lib, dcfg, str(root), delta=delta)
    except Exception as ex:
        return {"error": f"{type(ex).__name__}: {ex}"}
    pairs = rep.get("confusable_pairs", [])
    under = [p for p in pairs if p["mean_abs_diff"] < delta]
    return {"delta": delta, "n_pairs_both_good": len(pairs), "pairs_under_delta_frac":
            len(under) / len(pairs) if pairs else float("nan"),
            "vocab_gap_frac": rep.get("vocab_gap", {}).get("frac"), "n_states": rep.get("n_states")}


def _gpu_hours(ckpt: str | None) -> float | None:
    if not ckpt:
        return None
    log = Path(ckpt).parent / "train_log.jsonl"
    if not log.exists():
        return None
    last = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
    return float(last[-1].get("gpu_h", 0.0)) if last else None


def exp_abstraction(env: Env) -> Path:
    from .levels import (available_levels, data_cfg_for, level_available, level_stats, library_for, skill_sources,
                         static_level_stats)

    e = env.cfg["experiments"]["abstraction"]
    n_boot = int(env.cfg.get("n_boot", 2000))
    lc = env.loop_cfg()
    eps = make_episodes(env, "test")  # IDENTICAL seeds + disturbance schedules for every level
    priv = bool(e.get("privileged_skills", False))
    smoke = bool(env.cfg.get("smoke"))
    levels, runs = {}, {}
    for level in e.get("levels", ["coarse", "mid", "fine"]):
        if not level_available(level):
            levels[level] = {"status": "not_run", "note": "cove.skills.levels not available (only mid)"}
            continue
        dcfg = dataclasses.replace(data_cfg_for(env.data_cfg, level), privileged_skills=priv)
        lib = library_for(level, priv)
        lenv = dataclasses.replace(env, library=lib, data_cfg=dcfg, level=level,
                                   bc=dataclasses.replace(env.bc, library=lib, data_cfg=dcfg))
        ldir = env.out / "abstraction" / level
        root = (e.get("data_roots") or {}).get(level)
        ck = (e.get("checkpoints") or {}).get(level)
        train_info: dict[str, Any] = {}
        if root is None and smoke:
            from .data_utils import build_tiny_dataset, tiny_data_cfg

            root = str(ldir / "data")
            if not (Path(root) / "labels").exists():
                build_tiny_dataset(root, env.backend, lib, tiny_data_cfg(dcfg, (env.cfg.get("tasks") or [])[:1]))
        if ck is None and smoke and root is not None:
            from cove.coevolve.trainers import LoraArbiterTrainer

            from .data_utils import labels_file

            tr, va = labels_file(root, "train"), labels_file(root, "val")
            if tr is not None and tr.read_text().strip():
                train_info = LoraArbiterTrainer(tiny=True, max_steps=int(e.get("smoke_train_steps", 3)),
                                                overrides={"prompt": {"image_hw": [64, 64]}}).train(
                    tr, va if va is not None and va.read_text().strip() else None, ldir / "arbiter")
                ck = train_info.get("final_dir")
        # level_stats "full" rolls every LEVEL_CASE on a separate MockSim (CPU, tens of s per level, mock-only
        # numbers); "static" is simulation-free (smoke default).
        if e.get("level_stats", "static" if smoke else "full") == "full":
            lstats = level_stats(level, None)
        else:
            lstats = static_level_stats(level, lib, env.sim.scene_info())
        row: dict[str, Any] = {"status": "run", "n_skills": len(lib), "skills": [c.name for c in lib.cards()],
                               "skill_sources": skill_sources(lib), "privileged_skills": priv, "data_root": root,
                               "checkpoint": ck, "train": train_info or None, "level_stats": lstats, "methods": {}}
        lruns = {}
        rem = (e.get("remotes") or {}).get(level)  # level's Arbiter served from the Arbiter venv
        for name in e.get("methods", ["cove_arbiter", "greedy_foresight", "oracle"]):
            spec = env.cfg["methods"][name]
            over = ({"checkpoint": ck, **({"remote": rem} if rem and name == e.get("reference", "cove_arbiter")
                                          else {})} if spec.get("kind") == "arbiter" else None)
            dec = _decomposer(lenv) if lc.decompose else None
            r = run_method(lenv, name, eps, lc, "abstraction", f"{level}__{name}", library=lib,
                           spec_override=over, decomposer=dec)
            lruns[name] = r
            row["methods"][name] = _method_block(r, n_boot, lc.good_thresh)
        runs[level] = lruns
        # offline Arbiter quality + cost
        cost: dict[str, Any] = {"arbiter_train_examples": None, "arbiter_gpu_hours": None}
        if root is not None:
            rp = Path(root)
            cost.update(_branch_cost(rp))
            cnt = _label_counts(rp)
            cost["arbiter_train_examples"] = cnt.get("train")
            row["distinguishability"] = _distinguishability(lib, dcfg, rp, float(e.get("delta", 0.1)))
            jsonl = None
            from .data_utils import labels_file

            jsonl = labels_file(rp, "test")
            gm = env.cfg.get("gates", {}).get("method", "cove_arbiter")
            if jsonl is not None and env.cfg["methods"].get(gm, {}).get("kind") == "arbiter":
                if rem:
                    from .arbiter_server import RemoteArbiter

                    arb = RemoteArbiter(rem, gm)
                else:
                    arb, _ = build_vlm_arbiter(env.cfg["methods"][gm].get("model", "d3_lora"),
                                               {**env.cfg["methods"][gm], "checkpoint": ck, "name": gm}, lenv.bc)
                d = offline_predict(arb, jsonl)
                met = offline_metrics(d, n_boot)
                row["offline"] = {"top1": met.get("top1_ci"), "regret": met.get("regret_ci"),
                                  "ece": {q: met.get(q, {}).get("ece") for q in ("choice", "on_track", "goal_reached",
                                                                                 "no_option")} if met.get("n") != 0
                                  else None, "n": d["n"]}
        cost["arbiter_gpu_hours"] = train_info.get("gpu_hours", _gpu_hours(ck))
        ref = lruns.get(e.get("reference", "cove_arbiter"))
        if ref and ref.get("available"):
            ar = episode_arrays(ref["outcomes"])
            cost["planner_input_tokens_per_episode"] = M.summarize(ar["planner_input_tokens"], n_boot)
            cost["planner_output_tokens_per_episode"] = M.summarize(ar["planner_output_tokens"], n_boot)
        row["cost"] = cost
        levels[level] = row
    # paired across levels (same episodes), per method
    pairs: dict[str, Any] = {}
    names = [lv for lv in levels if lv in runs]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for m in runs[a]:
                if runs[a][m].get("available") and runs[b].get(m, {}).get("available"):
                    pairs[f"{a} - {b} [{m}]"] = paired(runs[a][m]["outcomes"], runs[b][m]["outcomes"], n_boot)
    # Arbiter headroom per level: oracle - arbiter, arbiter - greedy
    head = {}
    for lv in names:
        r = runs[lv]
        for hi_, lo_ in (("oracle", "cove_arbiter"), ("cove_arbiter", "greedy_foresight")):
            if r.get(hi_, {}).get("available") and r.get(lo_, {}).get("available"):
                head[f"{lv}: {hi_} - {lo_}"] = paired(r[hi_]["outcomes"], r[lo_]["outcomes"], n_boot)["success"]
    return write_result(env, "abstraction", {"hypothesis": HYPOTHESIS_8, "levels": levels, "paired_levels": pairs,
                                             "headroom": head, "available_levels": list(available_levels()),
                                             "skill_source_note": "plan of record: noisy-state scripted skills at "
                                             "every level first; RL for mid (label = skill_sources per row)"},
                        [x.seed for x in eps], {"loop": dataclasses.asdict(lc),
                                                "episodes": [dataclasses.asdict(x) for x in eps]})


RUNNERS: dict[str, Callable[[Env], Path]] = {
    "fidelity": exp_fidelity, "disturbance_recovery": exp_disturbance_recovery,
    "contingency_ablation": exp_contingency_ablation, "generalization": exp_generalization,
    "calibration": exp_calibration, "scaling": exp_scaling, "seam_gap": exp_seam_gap, "latency": exp_latency,
    "abstraction": exp_abstraction,
}


def resolve(names: str) -> list[str]:
    if names == "all":
        return list(EXPERIMENTS)
    out = []
    for n in names.split(","):
        n = n.strip()
        if n.isdigit():
            n = EXPERIMENTS[int(n)]
        if n not in RUNNERS:
            raise SystemExit(f"unknown experiment {n!r}; choose from {', '.join(EXPERIMENTS)} or 0-8 or all")
        out.append(n)
    return out
