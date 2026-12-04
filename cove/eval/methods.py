"""Method registry: method spec (configs/eval.yaml ``methods:``) -> ``MethodRuntime``.

Kinds
-----
- ``arbiter``          learned VLMArbiter (``remote: host:port`` -> served by cove.eval.arbiter_server). ``model``: d3_lora | zero_shot_d3 | cnn | siglip | tiny
                       | d1_lora | zero_shot_d1 (LiquidAI d1-2B, cove/arbiter/model_d1.py; the arbiter yaml needs
                       ``model.kind: d1``, e.g. configs/d1/arbiter_d1_b1.yaml / arbiter_d1_zeroshot.yaml).
                       | glide_lora | zero_shot_glide (fastino GLiDE-2B, cove/arbiter/model_glide.py;
                       ``model.kind: glide``, configs/glide/*.yaml).
                       On ``backend=mock`` every model is replaced by a TinyArbiter stand-in
                       (loaded from ``checkpoint`` if given) and labeled ``standin`` - d3-mini /
                       SigLIP are never downloaded locally (AGENTS.md).
- ``greedy_foresight`` PRIVILEGED, sim-only kill-test baseline (``rollouts``, ``horizon_steps``,
                       ``every_ticks``); direct argmax switching.
- ``oracle``           PRIVILEGED upper bound: full branching Q-hat (``rollouts``,
                       ``follow_up_horizon``, ``every_ticks``) through the Switcher.
- ``vlm_only``         no Layer 2; ``chooser``: script (mock) | sonnet (paid) | auto.
- ``random``           random q, direct switching (sanity floor).
Any method may set ``planner_mode: progress_only`` ("no recovery options" condition).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from cove.core.types import SimBackend
from cove.data.config import DataConfig
from cove.skills.library import SkillLibrary

from .baselines import (GreedyForesightArbiter, OracleSwitchingArbiter, RandomArbiter, ScriptChooser, SonnetChooser,
                        VLMOnly1HzArbiter)
from .foresight import Foresight, ForesightConfig
from .loop import MethodRuntime, mock_planner_factory

REMOTE_ONLY_MODELS = ("d3_lora", "zero_shot_d3", "siglip", "d1_lora", "zero_shot_d1", "glide_lora",
                      "zero_shot_glide")


@dataclass
class BuildContext:
    backend: str
    library: SkillLibrary
    data_cfg: DataConfig
    arbiter_cfg: dict[str, Any] = field(default_factory=dict)
    planner: str = "mock"  # mock | sonnet
    branch_envs: int = 32
    render_hw: tuple[int, int] = (240, 320)
    scene: str = "counter"
    ledger: Any = None
    branch_remote: str | None = None  # host:port of cove.eval.branch_server (required on isaac: one sim per process)
    _branch_sim: SimBackend | None = None
    _stage_judge: Any = None

    def foresight(self, fc: ForesightConfig, library: SkillLibrary | None = None, data_cfg: DataConfig | None = None):
        """Foresight (local branch sim) or RemoteForesight (separate Isaac process) for this config."""
        dc = data_cfg or self.data_cfg
        if self.branch_remote:
            from .branch_server import RemoteForesight

            return RemoteForesight(self.branch_remote, dc, fc)
        if self.backend == "isaac":
            raise RuntimeError("isaac: greedy foresight / oracle / decomposition need a branch server "
                               "(one IsaacSim per process): start cove.eval.branch_server and set branch_remote")
        return Foresight(self.branch_sim(), library or self.library, dc, fc)

    def branch_sim(self) -> SimBackend:
        """Separate SimBackend used for foresight / oracle / decomposition branching."""
        if self._branch_sim is None:
            from cove.data.backends import make_sim

            self._branch_sim = make_sim(self.backend, self.branch_envs, self.scene, render_hw=(32, 32)
                                        if self.backend == "mock" else None)
        return self._branch_sim


def planner_factory(bc: BuildContext) -> Callable[..., Any]:
    if bc.planner == "mock":
        return mock_planner_factory
    if bc.planner == "sonnet_stage":  # PRIMARY non-privileged condition: Sonnet judges the stage from frames
        from .stage_judge import SonnetStagePlanner, StageJudge

        if bc._stage_judge is None:
            from cove.planner import BudgetLedger

            bc._stage_judge = StageJudge(ledger=bc.ledger or BudgetLedger())

        def sonnet_stage(lib, ctx, goal, subgoals, vocab, seed, mode="free", target_options=30):
            mock = mock_planner_factory(lib, ctx, goal, subgoals, vocab, seed, mode, target_options)
            return SonnetStagePlanner(mock, bc._stage_judge, goal, subgoals, ctx)

        return sonnet_stage

    def sonnet(lib, ctx, goal, subgoals, vocab, seed, mode="free", target_options=30):
        from cove.planner import BudgetLedger, PlannerConfig, SonnetPlanner

        p = SonnetPlanner(lib.cards(), PlannerConfig.from_yaml(contingency_mode=mode, target_options=target_options),
                          ledger=bc.ledger or BudgetLedger())
        p.reset(goal, vocab)
        return p

    return sonnet


def _load_temps(ckpt: str | None) -> dict | None:
    if not ckpt:
        return None
    p = Path(ckpt) / "temperatures.json"
    if p.exists():
        from cove.arbiter.calibration import load_temperatures

        return load_temperatures(p)
    return None


def tiny_from_checkpoint(ckpt: str | Path, image_hw: tuple[int, int], seed: int = 0) -> Any:
    """TinyArbiter with the width / embedding / vocab of the saved ``tiny.pt`` (``train_lora --tiny`` builds the
    default TinyArbiter, ``cove.arbiter.baselines.cnn_arbiter`` a wider one: shapes must come from the file)."""
    import torch

    from cove.arbiter.model import TinyArbiter

    sd = torch.load(Path(ckpt) / "tiny.pt", map_location="cpu")
    m = TinyArbiter(width=int(sd["cnn.0.weight"].shape[0]), emb=int(sd["tok.weight"].shape[1]),
                    vocab=int(sd["tok.weight"].shape[0]), image_hw=tuple(image_hw),
                    max_images=int(sd["img_pos"].shape[0]), seed=seed)
    m.load_state_dict(sd)
    return m


def build_vlm_arbiter(model: str, spec: dict[str, Any], bc: BuildContext) -> tuple[Any, dict[str, Any]]:
    """Returns (VLMArbiter, labels). Remote-only models raise on backend=mock unless stand-in."""
    from cove.arbiter.model import TinyArbiter, VLMArbiter
    from cove.arbiter.prompt import PromptConfig
    from cove.arbiter.train_lora import prompt_config

    ckpt = spec.get("checkpoint")
    temps = _load_temps(ckpt)
    pcfg = prompt_config(bc.arbiter_cfg) if bc.arbiter_cfg else PromptConfig()
    if bc.backend == "mock" or model == "tiny":
        hw = tuple(spec.get("image_hw", (64, 64)))
        if ckpt and (Path(ckpt) / "tiny.pt").exists():
            m = tiny_from_checkpoint(ckpt, hw, int(spec.get("seed", 0)))
        else:
            m = TinyArbiter(image_hw=hw, seed=int(spec.get("seed", 0)))
        pc = dataclasses.replace(pcfg, image_hw=hw)
        return (VLMArbiter(m, pc, temps, name=spec.get("name", model), amp_dtype=None),
                {"standin": "TinyArbiter" if model != "tiny" else None, "trained": bool(ckpt)})
    if model == "d3_lora":
        import argparse

        from cove.arbiter.train_lora import build_model

        m = build_model(bc.arbiter_cfg, argparse.Namespace(tiny=False, tiny_qwen=False))
        if not ckpt:
            raise ValueError("d3_lora needs a checkpoint (LoRA dir from train_lora --out .../final)")
        m.load_lora(ckpt)
        threads = ((bc.arbiter_cfg or {}).get("model") or {}).get("cpu_threads")  # 128 default threads -> latency outliers
        fast = bool(((bc.arbiter_cfg or {}).get("model") or {}).get("fast", True))
        return VLMArbiter(m, pcfg, temps, name="cove_arbiter", cpu_threads=threads, fast=fast), {"trained": True,
                                                                                                "fast": fast}
    if model in ("d1_lora", "zero_shot_d1"):  # LiquidAI d1-2B (docs/D1_NOTES.md); d3 paths above/below unchanged
        from cove.arbiter.model_d1 import d1_from_config

        acfg = bc.arbiter_cfg or {}
        mc = acfg.get("model", {})
        if mc.get("kind") != "d1":
            raise ValueError(f"{model} needs an arbiter config with model.kind: d1 (e.g. configs/d1/arbiter_d1_b1.yaml)")
        threads = mc.get("cpu_threads")
        if model == "d1_lora":
            if not ckpt:
                raise ValueError("d1_lora needs a checkpoint (LoRA dir from train_lora --out .../final)")
            m = d1_from_config(acfg, lora_dir=ckpt, calibration="raw")
            return (VLMArbiter(m, pcfg, temps, name="cove_arbiter", cpu_threads=threads, fast=False),
                    {"trained": True, "base": "d1"})
        # zero-shot: the shipped calibration (temperature + multiple-choice table) is baked into the logits
        m = d1_from_config(acfg, calibration=mc.get("calibration", "shipped"))
        return (VLMArbiter(m, pcfg, None, name=spec.get("name", "zero_shot_d1"), cpu_threads=threads, fast=False),
                {"trained": False, "base": "d1", "readout": m.meta["readout"]})
    if model in ("glide_lora", "zero_shot_glide"):  # fastino GLiDE-2B (docs/GLIDE_NOTES.md); other paths unchanged
        from cove.arbiter.model_glide import glide_from_config

        acfg = bc.arbiter_cfg or {}
        mc = acfg.get("model", {})
        if mc.get("kind") != "glide":
            raise ValueError(f"{model} needs an arbiter config with model.kind: glide (e.g. configs/glide/*.yaml)")
        threads = mc.get("cpu_threads")
        if model == "glide_lora":
            if not ckpt:
                raise ValueError("glide_lora needs a checkpoint (LoRA dir from train_lora --out .../final)")
            m = glide_from_config(acfg, lora_dir=ckpt, calibration="raw")
            return (VLMArbiter(m, pcfg, temps, name="cove_arbiter", cpu_threads=threads, fast=False),
                    {"trained": True, "base": "glide", "vision": m.meta["vision"]})
        m = glide_from_config(acfg, calibration=mc.get("calibration", "shipped"))
        return (VLMArbiter(m, pcfg, None, name=spec.get("name", "zero_shot_glide"), cpu_threads=threads, fast=False),
                {"trained": False, "base": "glide", "vision": m.meta["vision"]})
    if model == "zero_shot_d3":
        from cove.arbiter.baselines import zero_shot_d3_mini

        mc = bc.arbiter_cfg.get("model", {})
        return zero_shot_d3_mini(mc.get("repo", "vllm-sr/d3-mini"), mc.get("revision"),
                                 mc.get("device", "cuda:0"), pcfg, temps), {"trained": False}
    if model == "cnn":
        from cove.arbiter.baselines import cnn_arbiter

        if ckpt and (Path(ckpt) / "tiny.pt").exists():  # trained with train_lora --tiny (milestone 4)
            m = tiny_from_checkpoint(ckpt, tuple(pcfg.image_hw), int(spec.get("seed", 0)))
            return (VLMArbiter(m, pcfg, temps, name="cnn_classifier", amp_dtype=None),
                    {"trained": True, "arch": {"width": m.cnn[0].out_channels}})
        return cnn_arbiter(temps=temps), {"trained": False}
    if model == "siglip":
        from cove.arbiter.baselines import SigLIPFeatureHead

        m = SigLIPFeatureHead()
        if ckpt:
            m.load_lora(ckpt)
        return VLMArbiter(m, pcfg, temps, name="siglip_classifier"), {"trained": bool(ckpt)}
    raise ValueError(f"unknown arbiter model {model!r}")


def build_method(name: str, spec: dict[str, Any], bc: BuildContext, loop_cfg: Any = None) -> MethodRuntime:
    kind = spec.get("kind", "arbiter")
    mode = spec.get("planner_mode")
    pf = planner_factory(bc)
    labels: dict[str, Any] = {"kind": kind, "planner": bc.planner,
                              "privileged_skills": bool(bc.data_cfg.privileged_skills)}
    if kind == "arbiter":
        if spec.get("remote"):  # served from the Arbiter venv (cove.eval.arbiter_server)
            from .arbiter_server import RemoteArbiter

            arb = RemoteArbiter(spec["remote"], name, timeout_s=float(spec.get("remote_timeout_s", 60.0)))
            lab = {"remote": spec["remote"]}
        else:
            arb, lab = build_vlm_arbiter(spec.get("model", "d3_lora"), {**spec, "name": name}, bc)
        labels.update(lab, model=spec.get("model"))
        return MethodRuntime(name, lambda e, ep: arb, False, "switcher", pf, mode, labels,
                             stats_fn=lambda arbs: arb.latency_stats())
    if kind in ("greedy_foresight", "oracle"):
        oracle = kind == "oracle"
        fc = ForesightConfig(rollouts=int(spec.get("rollouts", 4 if oracle else 2)),
                             horizon_steps=(spec.get("horizon_steps") if oracle else int(spec.get("horizon_steps", 60))),
                             follow_up_horizon=int(spec.get("follow_up_horizon", 150 if oracle else 0)),
                             score=spec.get("score", "qhat"))
        fs = bc.foresight(fc)
        every = int(spec.get("every_ticks", 1))
        cls = OracleSwitchingArbiter if oracle else GreedyForesightArbiter
        labels.update(privileged=True, privileged_reason="branches the live simulator state (sim-only)",
                      foresight=dataclasses.asdict(fc), every_ticks=every, oracle_q_is_output=oracle)
        made: list[Any] = []

        def make(e, ep):
            a = cls(fs, every_ticks=every)
            made.append(a)
            return a

        return MethodRuntime(name, make, True, spec.get("switching", "switcher" if oracle else "direct"), pf, mode,
                             labels, stats_fn=lambda arbs: fs.stats.as_dict())
    if kind == "vlm_only":
        chooser = spec.get("chooser", "auto")
        if chooser == "auto":
            chooser = "sonnet" if bc.planner == "sonnet" else "script"
        period = int(spec.get("period_steps", 50))
        labels.update(chooser=chooser, period_steps=period)

        def make(e, ep):
            if chooser == "script":
                from cove.data.tasks import task_context

                ctx = task_context(bc.data_cfg, ep.task, bc.scene)
                ch = ScriptChooser([s for s in ctx.plan if s[0] in bc.library])
            else:
                ch = SonnetChooser(ledger=bc.ledger)
            return VLMOnly1HzArbiter(ch, period_steps=period)

        return MethodRuntime(name, make, False, "direct", pf, mode, labels)
    if kind == "random":
        return MethodRuntime(name, lambda e, ep: RandomArbiter(seed=ep.seed), False, "direct", pf, mode, labels)
    raise ValueError(f"unknown method kind {kind!r}")


TRAINED_MODELS = ("d3_lora", "cnn", "siglip", "d1_lora", "glide_lora")  # meaningless (and never reported) without trained weights


def method_available(spec: dict[str, Any], backend: str) -> tuple[bool, str]:
    """(available, note). Learned remote models run as TinyArbiter stand-ins on mock. On a real backend a
    learned model needs a checkpoint or a server (``remote``): an untrained head is not a baseline."""
    if spec.get("kind") == "vlm_only" and spec.get("chooser") == "sonnet" and backend == "mock":
        return False, "sonnet chooser disabled on mock"
    if (backend != "mock" and spec.get("kind", "arbiter") == "arbiter" and spec.get("model", "d3_lora")
            in TRAINED_MODELS and not spec.get("checkpoint") and not spec.get("remote")):
        return False, f"{spec.get('model', 'd3_lora')}: no checkpoint / remote (untrained) -> not run"
    return True, ""
