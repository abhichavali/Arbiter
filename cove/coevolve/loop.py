"""COVE co-evolution loop (README "Data engine and COVE co-evolution loop", steps 1-7) as a
resumable state machine over a run directory. Step 2 is split into ``propose`` (the AUTHOR - Muse Ember, or
Sonnet without an OpenRouter key - writes card, params, reward, init sampler, terminate; never success) and
``verify`` (the VERIFIER - Sonnet 5.5 in a fresh context - writes ``success`` from the whitelisted request;
validated with a bounded retry; see cove/coevolve/verifier.py and docs/SKILL_LIBRARY_BUILD.md).

    <run>/run.json                 skill abstraction level, library state across rounds: base library spec, admitted specs (in order),
                                   frozen flag, per-round summaries, author hit rate
    <run>/round_<k>/state.json     completed steps of round k (resume skips them)
    <run>/round_<k>/<step>.json    step outputs: diagnose (data.stats report), propose (author drafts + validation),
                                   verify (verifier success predicates, attempts, provenance, same-model flag),
                                   train_skills, admit (AdmissionReports + verifier checks), relabel,
                                   train_arbiter (checkpoint), evaluate (eval result + decomposition)
    <run>/round_<k>/specs/*.json   authored specs

Invariants enforced here:
- the verifier is a different identity (model + context) than the author and only sees the whitelisted
  request; every spec records field provenance; ``skills.admit.admission_test(spec=...)`` refuses a spec whose
  success provenance is the author's; same-model (Sonnet/Sonnet, separate contexts) specs are flagged;
- optional overseer (``muse_mode`` add|replace, cove.coevolve.muse.MuseVerifier, OFF by default): Muse Ember
  judges the rollouts from the card + outcome summaries; its identity (model id) must differ from the author;
- the data cfg's branch/label settings must match the data root's manifest (else relabel re-branches all);
- held-out skills are never in Arbiter train/val labels (checked before training; raises);
- every paid author/verifier call goes through the shared budget ledger (BudgetExceeded stops the run);
- once ``frozen`` (``freeze_after_round``), propose/train/admit are skipped (library fixed).

CLI: ``python -m cove.coevolve.loop --run runs/coevolve/r1 --data-root DATA --backend mock|isaac
     [--rounds 1] [--level coarse|mid|fine] [--muse-verifier config|off|add|replace] [--tiny-arbiter] [--smoke]``
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from cove.core.io import to_jsonable
from cove.core.types import SkillCard
from cove.data.config import DataConfig
from cove.skills.library import SkillLibrary

from cove.skills.spec import SkillSpec, static_issues

from .author import Author
from .verifier import SuccessWriter, write_success
from .trainers import ArbiterTrainer, SkillTrainer, heldout_leak

STEPS = ("diagnose", "propose", "verify", "train_skills", "admit", "relabel", "train_arbiter", "evaluate")


@dataclass
class CoevolveConfig:
    proposals_per_round: int = 4
    freeze_after_round: int | None = 3  # rounds >= this one keep the library fixed
    held_out: tuple[str, ...] = ()  # authored skill names to mark held-out (never trained on)
    admission: dict[str, Any] = field(default_factory=dict)  # cove.skills.admit.AdmissionConfig fields
    n_starts: int = 16
    start_seed: int = 4_000_000  # admission start states: outside train/val/test episode ranges
    base_library: str = "cove.skills.defaults:default_library"
    base_include: list[str] | None = None
    privileged_skills: bool = True
    level: str | None = None  # skill abstraction level (cove.skills.levels); None = mid / base library
    allow_data_cfg_mismatch: bool = False  # branch/label settings must match the data root's manifest
    verifier_max_retries: int = 2  # bounded retry of the verifier's success predicate
    verify_envs_per_case: int = 1  # init / reference states per init case for vacuity / satisfiability


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(to_jsonable(obj), indent=1, default=str))
    tmp.replace(path)


def _read(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text()) if path.exists() else default


# Branch / label settings that define the cached BranchResults and labels of a data root. Relabeling a root
# with different values silently re-branches (and mixes) everything: e.g. the full configs/data.yaml pool
# (max_pool 64, 4 rollouts, 150-step follow-up) on a smoke root re-branches every state x option.
_BRANCH_KEYS = ("rollouts", "follow_up_horizon", "min_chunk_steps", "action_noise_std", "dynamics_noise",
                "perception_reseed", "pool_objects", "pool_distractors", "max_pool")


def dataset_config(data_root: str | Path) -> DataConfig | None:
    """The DataConfig a data root was collected with (``manifest.json``), or None."""
    from cove.data.config import config_from_dict

    m = _read(Path(data_root) / "manifest.json")
    return config_from_dict(m["config"]) if m and m.get("config") else None


def data_cfg_mismatch(data_root: str | Path, cfg: DataConfig) -> dict[str, tuple[Any, Any]]:
    """{field: (dataset value, given value)} for branch / label settings that differ from the root's manifest."""
    ds = dataset_config(data_root)
    if ds is None:
        return {}
    out = {}
    for k in _BRANCH_KEYS:
        a, b = getattr(ds.branch, k, None), getattr(cfg.branch, k, None)
        if a != b:
            out[f"branch.{k}"] = (a, b)
    for f in dataclasses.fields(ds.label):
        a, b = getattr(ds.label, f.name), getattr(cfg.label, f.name, None)
        if a != b:
            out[f"label.{f.name}"] = (a, b)
    return out


class CoevolveRun:
    def __init__(self, run_dir: str | Path, data_root: str | Path, data_cfg: DataConfig, sim: Any, branch_sim: Any,
                 author: Author, verifier: SuccessWriter, skill_trainer: SkillTrainer,
                 arbiter_trainer: ArbiterTrainer, cfg: CoevolveConfig | None = None,
                 evaluate_fn: Callable[[SkillLibrary, str | None, Path], dict[str, Any]] | None = None,
                 log: Callable[[str], None] = print, muse_verifier: Any = None, muse_mode: str = "off"):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.data_root = str(data_root)
        self.data_cfg, self.sim, self.bsim = data_cfg, sim, branch_sim
        self.author, self.verifier = author, verifier
        self.trainer, self.arb_trainer = skill_trainer, arbiter_trainer
        self.cfg = cfg or CoevolveConfig()
        self.evaluate_fn = evaluate_fn
        self.log = log
        if author.name == verifier.name:
            raise ValueError("verifier author must differ from the skill author (invariant)")
        # optional overseer VLM (cove.coevolve.muse.MuseVerifier): "add" = AND with the predicate verifier,
        # "replace" = Muse alone. Off by default; never required.
        if muse_mode not in ("off", "add", "replace"):
            raise ValueError(f"muse_mode must be off|add|replace, got {muse_mode!r}")
        if muse_mode != "off" and muse_verifier is None:
            raise ValueError(f"muse_mode={muse_mode!r} needs a muse_verifier")
        self.muse, self.muse_mode = (muse_verifier, muse_mode) if muse_mode != "off" else (None, "off")
        if self.muse is not None and self.muse.author in (author.name, getattr(author, "model", None)):
            raise ValueError("Muse verifier identity must differ from the skill author (invariant): with Ember as "
                             "the author, the Muse rollout judge is not independent - leave muse.verifier off")
        bad = data_cfg_mismatch(self.data_root, data_cfg)
        if bad and not self.cfg.allow_data_cfg_mismatch:
            raise ValueError(f"data_cfg differs from {self.data_root}/manifest.json on {bad}: relabel would "
                             "re-branch every state under other settings. Use dataset_config(data_root) "
                             "(the CLI default) or set allow_data_cfg_mismatch.")
        self.state = _read(self.dir / "run.json") or {
            "admitted": [], "rounds": [], "frozen": False, "proposed_total": 0, "admitted_total": 0,
            "level": self.cfg.level or "mid", "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if self.state.get("level", "mid") != (self.cfg.level or "mid"):
            raise ValueError(f"run dir {self.dir} is level {self.state.get('level')!r}, not {self.cfg.level!r}")

    # ------------------------------------------------------------ library
    def library(self) -> SkillLibrary:
        """Base library + every admitted authored skill, rebuilt deterministically (same version)."""
        from cove.data.cli import load_library

        if self.cfg.level not in (None, "mid"):
            from cove.eval.levels import library_for

            lib = library_for(self.cfg.level, self.cfg.privileged_skills)
        elif self.cfg.base_include is not None:
            from cove.skills.defaults import default_library

            lib = default_library(self.cfg.privileged_skills, include=self.cfg.base_include)
        else:
            lib = load_library(self.cfg.base_library, self.cfg.privileged_skills)
        for a in self.state["admitted"]:
            spec = SkillSpec.from_dict(a["spec"])
            card = spec.to_card()
            from .trainers import TrainResult

            lib.admit_spec(spec, self.trainer.factory(spec, card, TrainResult(**a["train"])))
        return lib

    def teacher(self) -> SkillLibrary:
        """Privileged scripted library used for init states / predecessor chunks at this run's level."""
        if self.cfg.level not in (None, "mid"):
            from cove.skills.levels import prefix_library

            return prefix_library(self.cfg.level)
        from cove.skills.defaults import default_library

        return default_library(True)

    def save(self) -> None:
        _write(self.dir / "run.json", self.state)

    @property
    def hit_rate(self) -> float:
        p = self.state["proposed_total"]
        return self.state["admitted_total"] / p if p else float("nan")

    # ------------------------------------------------------------- round
    def run_round(self, k: int | None = None) -> dict[str, Any]:
        k = len(self.state["rounds"]) if k is None else k
        rd = self.dir / f"round_{k}"
        rd.mkdir(parents=True, exist_ok=True)
        st = _read(rd / "state.json") or {"round": k, "done": {}}
        frozen = self.state["frozen"] or (self.cfg.freeze_after_round is not None and k >= self.cfg.freeze_after_round)
        self.state["frozen"] = frozen
        for step in STEPS:
            if step in st["done"]:
                continue
            t0 = time.perf_counter()
            if frozen and step in ("propose", "train_skills", "admit"):
                out = {"skipped": "library frozen"}
            else:
                out = getattr(self, f"_{step}")(rd, k)
            out["_seconds"] = time.perf_counter() - t0
            _write(rd / f"{step}.json", out)
            st["done"][step] = {"seconds": out["_seconds"], "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            _write(rd / "state.json", st)
            self.save()
            self.log(f"[coevolve] round {k} {step} done ({out['_seconds']:.1f}s)")
        summ = {"round": k, "frozen": frozen, "library_version": self.library().version,
                "admit": _read(rd / "admit.json", {}).get("summary"),
                "evaluate": _read(rd / "evaluate.json", {}).get("summary"), "hit_rate_cumulative": self.hit_rate}
        if not any(r["round"] == k for r in self.state["rounds"]):
            self.state["rounds"].append(summ)
        self.save()
        return summ

    # ------------------------------------------------------------- steps
    def _diagnose(self, rd: Path, k: int) -> dict[str, Any]:
        from cove.data.stats import dataset_report

        lib = self.library()
        rep = dataset_report(lib, self.data_cfg, self.data_root)
        return {"library_version": lib.version, "report": rep}

    def _propose(self, rd: Path, k: int) -> dict[str, Any]:
        from cove.skills.scripted import SCRIPTED_SKILLS

        lib = self.library()
        rep = _read(rd / "diagnose.json")["report"]
        controllers = {n: c.CARD for n, c in SCRIPTED_SKILLS.items()}
        scene = self.sim.scene_info()
        teacher = self.teacher()
        existing = {c.name for c in teacher.cards()}
        kw = {"scene_objects": list(scene.names), "scene": scene, "existing": existing} \
            if hasattr(self.author, "build_content") else {}
        specs = self.author.propose(rep, lib.cards(), controllers, self.cfg.proposals_per_round, **kw)
        rows = []
        names = {c.name for c in lib.cards()}
        for s in specs:
            s = dataclasses.replace(s, success="", source="authored", held_out=s.name in self.cfg.held_out,
                                    level=self.cfg.level or "mid")  # author never writes success
            errs = [str(i) for i in static_issues(s, scene, existing, require_success=False) if i.level == "error"]
            if s.name in names:
                errs.append(f"error:name_taken: {s.name!r} already in library")
            if s.controller is not None and s.controller not in controllers:
                errs.append(f"error:unknown_controller: {s.controller!r}")
            _write(rd / "specs" / f"{s.name}.draft.json", s.to_dict())
            rows.append({"name": s.name, "valid": not errs, "errors": errs, "spec": s.to_dict()})
        self.state["proposed_total"] += len(rows)
        return {"author": self.author.name, "author_model": getattr(self.author, "model", None),
                "proposed": len(rows), "specs": rows, "author_meta": getattr(self.author, "last", {})}

    def _verify(self, rd: Path, k: int) -> dict[str, Any]:
        """The verifier writes ``success`` for every valid draft (whitelisted request, fresh context),
        validated on init / reference states with a bounded retry."""
        from cove.skills.spec import states_from_cases

        scene = self.sim.scene_info()
        teacher = self.teacher()
        rows = []
        for r in _read(rd / "propose.json")["specs"]:
            if not r["valid"]:
                rows.append({"name": r["name"], "ok": False, "note": "invalid draft (not sent to the verifier)"})
                continue
            draft = SkillSpec.from_dict(r["spec"])
            init, ref = states_from_cases(self.sim, teacher, draft, self.cfg.verify_envs_per_case,
                                          seed0=self.cfg.start_seed + 500_000 + 1000 * k,
                                          run_reference=draft.controller is not None)
            res = write_success(draft, self.verifier, scene, init, ref, self.cfg.verifier_max_retries)
            row = {"name": draft.name, "ok": res.spec is not None, "attempts": res.attempts,
                   "same_model": res.same_model, "verifier": getattr(self.verifier, "name", "?"),
                   "n_init_states": sum(len(s.ee_pos) for _, s in init),
                   "n_reference_states": sum(len(s.ee_pos) for _, s in ref),
                   "satisfiability": "reference end states" if ref else "deferred to admission rollouts"}
            if res.spec is not None:
                row["spec"] = res.spec.to_dict()
                row["success"] = res.spec.success
                row["provenance"] = {f: dataclasses.asdict(p) for f, p in res.spec.provenance.items()}
                _write(rd / "specs" / f"{draft.name}.json", res.spec.to_dict())
            rows.append(row)
        return {"verifier": getattr(self.verifier, "name", "?"), "verifier_model": getattr(self.verifier, "model", None),
                "results": rows, "same_model_flagged": [r["name"] for r in rows if r.get("same_model")]}

    def _train_skills(self, rd: Path, k: int) -> dict[str, Any]:
        rows = []
        for r in _read(rd / "verify.json")["results"]:
            if not r["ok"]:
                rows.append({"name": r["name"], "ok": False, "note": r.get("note", "verifier failed")})
                continue
            spec = SkillSpec.from_dict(r["spec"])
            res = self.trainer.train(spec, rd / "skills")
            rows.append({"name": spec.name, **dataclasses.asdict(res)})
        return {"trainer": self.trainer.name, "results": rows}

    def _admit(self, rd: Path, k: int) -> dict[str, Any]:
        from cove.skills.admit import AdmissionConfig, PredicateVerifier, admission_test, snapshot_starts
        from cove.skills.defaults import default_library
        from cove.skills.runner import run_skill

        from .trainers import TrainResult

        specs = {r["name"]: r["spec"] for r in _read(rd / "verify.json")["results"] if r.get("ok")}
        teacher = self.teacher()
        acfg = AdmissionConfig(**{kk: (tuple(v) if isinstance(v, list) else v)
                                  for kk, v in self.cfg.admission.items()})
        rows, n_adm = [], 0
        for tr in _read(rd / "train_skills.json")["results"]:
            if not tr.get("ok"):
                rows.append({"name": tr["name"], "admitted": False, "reasons": [f"not trained: {tr.get('note')}"]})
                continue
            spec = SkillSpec.from_dict(specs[tr["name"]])
            lib = self.library()
            card = spec.to_card()
            author_id = spec.provenance["card"].writer
            check = spec.success  # written by the verifier (provenance), executed here on rollout end states
            parts = []
            if self.muse_mode != "replace":
                parts.append(PredicateVerifier({spec.name: check}, author=spec.provenance["success"].writer,
                                               name=getattr(self.verifier, "name", "verifier")))
            if self.muse is not None:
                parts.append(self.muse)
            for v in parts:  # independence, per verifier (admission_test only sees the combined identity)
                if v.author in (author_id, self.author.name):
                    raise ValueError(f"verifier {v.name!r} has the same identity as the skill author (invariant)")
            if len(parts) == 1:
                verifier = parts[0]
            else:
                from .muse import AllOfVerifier

                verifier = AllOfVerifier(parts)

            case0 = spec.init_sampler.cases[0]

            def prepare(sim, ids, prefix=case0.after):
                for s, p in prefix:
                    run_skill(sim, teacher.make(s), ids, p)

            seeds = [self.cfg.start_seed + 1000 * k + i for i in range(self.cfg.n_starts)]
            starts = snapshot_starts(self.sim, seeds, prepare)
            tres = TrainResult(**{f.name: tr.get(f.name) for f in dataclasses.fields(TrainResult)
                                  if f.name in tr})
            factory = self.trainer.factory(spec, card, tres)
            rep = admission_test(lib, card, factory, self.sim, starts, spec.test_params(), verifier,
                                 author=author_id, cfg=acfg, commit=False, spec=spec)
            row = {"name": spec.name, "admitted": rep.admitted, "reasons": rep.reasons, "verifier_check": check,
                   "verifier": verifier.name, "verifiers": [v.name for v in parts],
                   "verifier_notes": rep.verifier.notes if rep.verifier is not None else None,
                   "muse": getattr(self.muse, "last", None) if self.muse is not None else None,
                   "author": author_id, "same_model_verification": spec.same_model_verification(),
                   "success_independent": spec.success_independent(), "precondition_rate": rep.precondition_rate,
                   "success_rate": rep.success_rate, "nearest": rep.nearest, "min_distance": rep.min_distance,
                   "verifier_success_rate": rep.verifier_success_rate, "verifier_agreement": rep.verifier_agreement}
            rows.append(row)
            if rep.admitted:
                n_adm += 1
                self.state["admitted"].append({"spec": spec.to_dict(), "train": dataclasses.asdict(tres), "round": k})
                self.save()
        self.state["admitted_total"] += n_adm
        n = len(_read(rd / "propose.json")["specs"])  # hit rate over everything the author proposed
        return {"results": rows, "summary": {"proposed": n, "admitted": n_adm,
                                             "hit_rate": n_adm / n if n else float("nan"),
                                             "library_version": self.library().version}}

    def _relabel(self, rd: Path, k: int) -> dict[str, Any]:
        from cove.data.relabel import relabel

        lib = self.library()
        out = relabel(self.bsim, lib, self.data_cfg, self.data_root, log=lambda s: None)
        return {"library_version": lib.version, **out}

    def _train_arbiter(self, rd: Path, k: int) -> dict[str, Any]:
        from cove.data.storage import Layout

        lib = self.library()
        lay = Layout(self.data_root)
        tr, va = lay.labels_file(lib.version, "train"), lay.labels_file(lib.version, "val")
        held = {c.name for c in lib.cards() if c.held_out}
        leak = heldout_leak([tr, va], held)
        if leak:
            raise RuntimeError(f"held-out skills {sorted(held)} appear in train/val labels: {leak[:5]} (invariant)")
        if not tr.exists() or not tr.read_text().strip():
            return {"skipped": "no train labels", "checkpoint": None}
        res = self.arb_trainer.train(tr, va if va.exists() and va.read_text().strip() else None, rd / "arbiter")
        return {"library_version": lib.version, "held_out": sorted(held), "heldout_leak": 0, **res,
                "checkpoint": res.get("final_dir")}

    def _evaluate(self, rd: Path, k: int) -> dict[str, Any]:
        ck = (_read(rd / "train_arbiter.json") or {}).get("checkpoint")
        if self.evaluate_fn is None:
            return {"skipped": "no evaluate_fn", "summary": None}
        out = self.evaluate_fn(self.library(), ck, rd / "eval")
        return {"checkpoint": ck, **out}


def default_evaluate_fn(backend: str, smoke: bool, overrides: dict | None = None, arb_py: str | None = None,
                        port: int = 6200, split: str = "val"):
    """Step 7: experiment 1 (disturbance recovery) with the round's Arbiter checkpoint + decomposition.

    Runs on the VALIDATION split by default: round results inform the next rounds (and which round to keep),
    so they must not touch held-out test seeds; the final test evaluation is milestone 9 (run_m9_full_eval.sh).

    ``arb_py`` (Arbiter-venv python, real backends): the checkpoint is served by a child
    ``cove.eval.arbiter_server`` (d3-mini cannot load in the Isaac env, DECISIONS #14)."""
    def fn(lib: SkillLibrary, ckpt: str | None, out: Path) -> dict[str, Any]:
        from cove.eval.arbiter_server import ServerProcess
        from cove.eval.experiments import deep_merge, exp_disturbance_recovery, load_eval_config, make_env

        over = deep_merge({"methods": {"cove_arbiter": {"checkpoint": ckpt}}, "eval_split": split}, overrides or {})
        srv = None
        if arb_py and backend != "mock" and ckpt:
            Path(out).mkdir(parents=True, exist_ok=True)
            srv = ServerProcess(arb_py, "d3_lora", port, ckpt, backend=backend,
                                log_path=str(Path(out) / f"arbiter_server_{port}.log")).start()
            over = deep_merge(over, {"methods": {"cove_arbiter": {"remote": srv.address, "remote_timeout_s": 600}}})
        try:
            cfg = load_eval_config(smoke=smoke, overrides=over)
            env = make_env(cfg, backend, out, log=lambda s: None, library=lib)
            p = exp_disturbance_recovery(env)
        finally:
            if srv is not None:
                srv.close()
        res = json.loads(Path(p).read_text())
        m = res["methods"].get("cove_arbiter", {})
        return {"result": str(p), "backend": backend, "split": res.get("split"), "seeds": res.get("seeds"),
                "summary": {"success": m.get("metrics", {}).get("success"), "decomposition": m.get("decomposition"),
                            "finding": res.get("finding")}}
    return fn


# ---------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    import yaml

    from cove.data.backends import make_sim
    from cove.data.config import load_config

    from .author import make_author
    from .trainers import CompositeTrainer, LoraArbiterTrainer, ScriptedSynthesisTrainer
    from .verifier import SonnetVerifier

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--backend", choices=("mock", "isaac"), default="mock")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--author", choices=("auto", "ember", "sonnet"), default="auto",
                    help="auto: Muse Ember if $OPENROUTER_API_KEY is set, else Sonnet (separate context from the verifier)")
    ap.add_argument("--proposals", type=int, default=4)
    ap.add_argument("--freeze-after", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--level", default=None, help="skill abstraction level (coarse|mid|fine)")
    ap.add_argument("--tiny-arbiter", action="store_true", help="CPU TinyArbiter instead of d3-mini LoRA")
    ap.add_argument("--muse-verifier", choices=("config", "off", "add", "replace"), default="config",
                    help="optional Muse Ember overseer in admission (configs/eval.yaml muse:; needs OPENROUTER_API_KEY)")
    a = ap.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    from cove.eval.levels import data_cfg_for

    dcfg = dataset_config(a.data_root)  # the root's own collect/branch/label settings (relabel consistency)
    if dcfg is None:
        dcfg = data_cfg_for(load_config(), a.level)
    elif a.level and getattr(dcfg, "level", "mid") != a.level:
        raise SystemExit(f"--level {a.level} but {a.data_root} was collected at level {dcfg.level!r}")
    level = a.level or (getattr(dcfg, "level", None) if getattr(dcfg, "level", "mid") != "mid" else None)
    from .muse import MuseConfig, muse_verifier_from_config

    mcfg = MuseConfig.from_yaml()
    if a.muse_verifier != "config":
        mcfg.verifier = a.muse_verifier
        mcfg.enabled = mcfg.enabled or a.muse_verifier != "off"
    muse = muse_verifier_from_config(mcfg)
    import os

    arb_py = os.environ.get("COVE_ARB_PY")  # d3-mini training / serving runs in the Arbiter venv
    adm = (yaml.safe_load((repo / "configs/skills.yaml").read_text()) or {}).get("admission", {})
    n_starts = int(adm.pop("n_starts", 16))
    sim = make_sim(a.backend, 8 if a.smoke else 32, dcfg.collect.scene, dcfg.collect.render_hw)
    bsim = make_sim(a.backend, 16 if a.smoke else 64, dcfg.collect.scene, dcfg.collect.render_hw)
    if a.author == "auto":
        author = make_author(level or "mid")
    elif a.author == "ember":
        from .author import EmberAuthor

        author = EmberAuthor(level=level or "mid")
    else:
        from .author import SonnetAuthor

        author = SonnetAuthor(level=level or "mid")
    run = CoevolveRun(a.run, a.data_root, dcfg, sim, bsim, author, SonnetVerifier(),
                      CompositeTrainer(ScriptedSynthesisTrainer(dcfg.privileged_skills)),
                      LoraArbiterTrainer(tiny=a.tiny_arbiter, max_steps=5 if a.smoke else None,
                                         python=arb_py if a.backend != "mock" else None),
                      CoevolveConfig(proposals_per_round=a.proposals, freeze_after_round=a.freeze_after,
                                     admission=adm, n_starts=4 if a.smoke else n_starts,
                                     privileged_skills=dcfg.privileged_skills, level=level),
                      evaluate_fn=default_evaluate_fn(a.backend, a.smoke, {"level": level} if level else None,
                                                      arb_py=arb_py if not a.tiny_arbiter else None),
                      muse_verifier=muse, muse_mode=mcfg.verifier if muse is not None else "off")
    for _ in range(a.rounds):
        print(json.dumps(to_jsonable(run.run_round()), default=str))
    print(f"[coevolve] author hit rate {run.hit_rate:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
