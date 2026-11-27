"""Training hooks for the COVE loop: skills (step 3) and the Arbiter (step 6).

Skill trainers turn an authored ``cove.skills.spec.SkillSpec`` (success written by the verifier) into a
``Skill`` factory:
- :class:`ScriptedSynthesisTrainer` (automatable, CPU): adapt an existing scripted controller
  (``spec.controller``) to the authored card + param defaults. The authored card must keep the
  base controller's params (the controller reads them).
- :class:`RLSkillTrainer` (default in the loop): does not train inline; returns the remote command
  (``python -m cove.skills.rl.train --spec ...``) for the boss to run on the GPU box.
- :class:`RLSpecTrainer` (remote, ``inline=True``): the fixed recipe on the spec, with the reward-population
  FALLBACK (cove/coevolve/population.py) only when the first run fails; factory loads the student.

Arbiter trainer: :class:`LoraArbiterTrainer` calls ``cove.arbiter.train_lora.train`` (``tiny=True``
for CPU tests; d3-mini + LoRA on the remote).
"""
from __future__ import annotations

import argparse
import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

from cove.core.types import Skill, SkillCard

from .spec import SkillSpec


@dataclass
class TrainResult:
    ok: bool
    note: str = ""
    artifact: str | None = None  # checkpoint dir for RL policies
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class SkillTrainer(Protocol):
    name: str

    def train(self, spec: SkillSpec, out_dir: Path) -> TrainResult: ...

    def factory(self, spec: SkillSpec, card: SkillCard, result: TrainResult) -> Callable[[], Skill]: ...


class _Authored:
    """Wraps a controller instance under the authored card; injects param defaults at begin()."""

    def __init__(self, inner: Any, card: SkillCard, defaults: dict[str, float]):
        self._inner, self.card, self._defaults = inner, card, dict(defaults)
        self.privileged = inner.privileged

    def begin(self, env_ids, params, scene):
        if isinstance(params, dict):
            params = [params] * len(list(env_ids))
        return self._inner.begin(env_ids, [{**self._defaults, **dict(p)} for p in params], scene)

    def act(self, env_ids, obs):
        return self._inner.act(env_ids, obs)

    def competence(self, env_ids, obs):
        return self._inner.competence(env_ids, obs)

    def __getattr__(self, k):  # finished / failed / phase (optional skill API)
        return getattr(self._inner, k)


class ScriptedSynthesisTrainer:
    name = "scripted_synthesis"

    def __init__(self, privileged: bool = True, cfg: Any = None):
        self.privileged, self.cfg = privileged, cfg

    def train(self, spec: SkillSpec, out_dir: Path) -> TrainResult:
        from cove.skills.scripted import SCRIPTED_SKILLS

        base = spec.controller
        if base is None:
            return TrainResult(False, "no controller_base: needs RL (RLSkillTrainer, remote)")
        if base not in SCRIPTED_SKILLS:
            return TrainResult(False, f"unknown controller_base {base!r}")
        need = {(p.name, p.type) for p in SCRIPTED_SKILLS[base].CARD.params}
        have = {(p.name, p.type) for p in spec.params}
        if not need <= have:
            return TrainResult(False, f"authored params must include the base controller's {sorted(need)}")
        return TrainResult(True, f"synthesized from scripted {base}", meta={"base": base})

    def factory(self, spec: SkillSpec, card: SkillCard, result: TrainResult) -> Callable[[], Skill]:
        from cove.skills.scripted import SCRIPTED_SKILLS

        cls = SCRIPTED_SKILLS[spec.controller]
        priv, cfg, defaults = self.privileged, self.cfg, dict(spec.param_defaults)
        return lambda: _Authored(cls(privileged=priv, card=card, cfg=cfg), card, defaults)


class RLSkillTrainer:
    """Remote PPO trainer interface (cove/skills/rl, being finished by the skills worker). Not run inline."""

    name = "rl"
    COMMAND = ("python -m cove.skills.rl.train --spec {spec} --level {level} --out {out} --num_envs 2048  "
               "# teacher (privileged) -> student (noisy state); remote 5090 only")

    def train(self, spec: SkillSpec, out_dir: Path) -> TrainResult:
        # PPO training is a GPU job (README: start RL early, in background); never run inline here.
        p = spec.save(Path(out_dir) / f"{spec.name}.json")
        cmd = self.COMMAND.format(spec=p, level=spec.level, out=Path(out_dir) / spec.name)
        return TrainResult(False, "RL training is a remote job; run on the 5090: " + cmd,
                           meta={"remote_command": cmd})

    def factory(self, spec, card, result):
        return rl_student_factory(spec, card, result)


def rl_student_factory(spec: SkillSpec, card: SkillCard, result: TrainResult) -> Callable[[], Skill]:
    if not result.artifact or not Path(result.artifact).exists():
        raise FileNotFoundError(f"no trained policy for {spec.name}: {result.artifact}")
    from cove.skills.rl.skill import RLSkill, load_checkpoint

    ck = load_checkpoint(result.artifact)
    return lambda: RLSkill(ck, spec.name, "student", card=card)


class RLSpecTrainer:
    """Fixed recipe inline (REMOTE GPU job) + the fallback reward population when the first run fails.
    ``TrainResult.ok`` only when the (first or population) winner clears the threshold on the
    verifier-written success predicate; a flagged skill returns ok=False with the fallback report."""

    name = "rl_spec"

    def __init__(self, spec_trainer: Any = None, cfg: Any = None, generator: Any = None,
                 gpu_ledger: str | Path | None = None):
        from .population import FallbackConfig, RLTrainCLI

        self.t = spec_trainer or RLTrainCLI()
        self.cfg = cfg or FallbackConfig.from_yaml()
        self.generator, self.gpu_ledger = generator, gpu_ledger

    def train(self, spec: SkillSpec, out_dir: Path) -> TrainResult:
        from .population import make_generator, run_with_fallback

        gen = self.generator or make_generator(self.cfg)
        rep = run_with_fallback(spec, self.t, Path(out_dir) / spec.name, self.cfg, gen, gpu_ledger=self.gpu_ledger)
        w = rep.get("winner") or {}
        ok = rep["status"] in ("ok_first", "ok_population")
        return TrainResult(ok, f"{rep['status']}: success {w.get('success')}" + (f"; flags {rep['flags']}"
                                                                               if rep["flags"] else ""),
                           artifact=w.get("artifact"), meta={"fallback": rep})

    def factory(self, spec, card, result):
        return rl_student_factory(spec, card, result)


class CompositeTrainer:
    """Scripted synthesis when the spec names a base controller, else RL."""

    name = "composite"

    def __init__(self, scripted: ScriptedSynthesisTrainer, rl: RLSkillTrainer | None = None):
        self.s, self.rl = scripted, rl or RLSkillTrainer()

    def _pick(self, spec: SkillSpec):
        return self.s if spec.controller else self.rl

    def train(self, spec, out_dir):
        return self._pick(spec).train(spec, out_dir)

    def factory(self, spec, card, result):
        return self._pick(spec).factory(spec, card, result)


# --------------------------------------------------------------------------
# Arbiter
# --------------------------------------------------------------------------
@runtime_checkable
class ArbiterTrainer(Protocol):
    name: str

    def train(self, train_jsonl: Path, val_jsonl: Path | None, out_dir: Path) -> dict[str, Any]: ...


class LoraArbiterTrainer:
    """``cove.arbiter.train_lora.train``. ``tiny=True``: CPU TinyArbiter (tests / mock)."""

    name = "train_lora"

    def __init__(self, arbiter_cfg: dict | None = None, budget: dict | None = None, tiny: bool = False,
                 max_steps: int | None = None, overrides: dict | None = None, python: str | None = None):
        import yaml

        repo = Path(__file__).resolve().parents[2]
        self.cfg = copy.deepcopy(arbiter_cfg or yaml.safe_load((repo / "configs/arbiter.yaml").read_text()))
        for k, v in (overrides or {}).items():
            self.cfg.setdefault(k, {}).update(v)
        self.budget = budget or yaml.safe_load((repo / "configs/budget.yaml").read_text())
        self.tiny, self.max_steps = tiny, max_steps
        self.python = python  # Arbiter-venv python ($COVE_ARB_PY): train d3-mini in a subprocess (DECISIONS #14)

    def train(self, train_jsonl: Path, val_jsonl: Path | None, out_dir: Path) -> dict[str, Any]:
        from cove.arbiter.train_lora import train

        cfg = copy.deepcopy(self.cfg)
        n = sum(1 for line in Path(train_jsonl).read_text().splitlines() if line.strip())
        if n == 0:
            return {"skipped": "no train labels", "final_dir": None}
        # train_lora only steps the optimizer every ``grad_accum`` micro-batches and resets the count each
        # epoch: with fewer than grad_accum micro-batches per epoch it never takes a step and loops forever
        # (cove/arbiter/train_lora.py). Clamp so every epoch yields >= 1 optimizer step.
        t = cfg.setdefault("train", {})
        bs, accum = int(t.get("batch_size", 2)), int(t.get("grad_accum", 4))
        per_epoch = max(1, math.ceil(n / bs))
        clamped = None
        if per_epoch < accum:
            clamped = {"grad_accum": [accum, per_epoch], "n_train": n}
            t["grad_accum"] = per_epoch
        if self.python and not self.tiny:
            res = self._train_subprocess(cfg, train_jsonl, val_jsonl, Path(out_dir))
            if clamped:
                res["grad_accum_clamped"] = clamped
            return res
        args = argparse.Namespace(train=str(train_jsonl), val=str(val_jsonl) if val_jsonl else None, out=str(out_dir),
                                  ledger=str(Path(out_dir) / "gpu_ledger.jsonl"), smoke=False,
                                  max_steps=self.max_steps, tiny=self.tiny, tiny_qwen=False)
        if self.tiny:  # CPU stand-in: a few threads are faster than torch's one-per-core default under load
            import os

            import torch

            torch.set_num_threads(min(torch.get_num_threads(), int(os.environ.get("COVE_TINY_THREADS", "4"))))
        res = train(cfg, self.budget, args)
        res["final_dir"] = str(Path(out_dir) / "final")
        if clamped:
            res["grad_accum_clamped"] = clamped
        return res

    def _train_subprocess(self, cfg: dict, train_jsonl: Path, val_jsonl: Path | None, out: Path) -> dict[str, Any]:
        import subprocess

        import yaml

        out.mkdir(parents=True, exist_ok=True)
        cpath, bpath = out / "arbiter_cfg.yaml", out / "budget_cfg.yaml"
        cpath.write_text(yaml.safe_dump(cfg))
        bpath.write_text(yaml.safe_dump(self.budget))
        cmd = [self.python, "-m", "cove.arbiter.train_lora", "--config", str(cpath), "--budget", str(bpath),
               "--train", str(train_jsonl), "--out", str(out), "--ledger", str(out / "gpu_ledger.jsonl")]
        if val_jsonl:
            cmd += ["--val", str(val_jsonl)]
        if self.max_steps is not None:
            cmd += ["--max-steps", str(self.max_steps)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        (out / "train_stdout.log").write_text(p.stdout + "\n" + p.stderr)
        if p.returncode != 0:
            raise RuntimeError(f"train_lora failed (exit {p.returncode}); see {out / 'train_stdout.log'}")
        res = _last_json(p.stdout)
        res["final_dir"] = str(out / "final")
        res["subprocess"] = self.python
        return res


def _last_json(text: str) -> dict[str, Any]:
    import json

    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return {}


def heldout_leak(jsonl_paths: Sequence[Path], held_out: set[str]) -> list[str]:
    """State ids of train/val examples that offer a held-out skill (must be empty: invariant)."""
    import json

    bad = []
    for p in jsonl_paths:
        if p is None or not Path(p).exists():
            continue
        for line in Path(p).read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                if any(o["skill"] in held_out for o in d["options"]):
                    bad.append(d["state_id"])
    return bad
