"""Default skill library: scripted skills (privileged teacher/fallback or noisy-state students).

``default_library(privileged)`` registers every scripted skill plus the no-op
``escalate_replan`` card, each with its seed ``SkillSpec`` (``lib.spec(name)``; the card is
``spec.to_card()``, identical to the hand-written card). Held-out skills (generalization experiment) are read from
``configs/skills.yaml`` (``held_out:``) unless given explicitly.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Iterable

import yaml

from cove.skills.library import SkillLibrary
from cove.skills.scripted import SCRIPTED_SKILLS, ScriptedConfig
from cove.skills.spec import seed_spec

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "skills.yaml"
DEFAULT_HELD_OUT = ("push_to", "upright")


def load_skill_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else CONFIG_PATH
    if not p.exists():
        return {}
    with open(p) as f:
        return yaml.safe_load(f) or {}


def default_library(privileged: bool, held_out: Iterable[str] | None = None,
                    include: Iterable[str] | None = None, cfg: ScriptedConfig | None = None,
                    config_path: str | Path | None = None) -> SkillLibrary:
    """Build the scripted library.

    privileged=True: skills read ground-truth SimState (teacher / scripted fallback; results
    using them must be labeled privileged). privileged=False: same controllers on NoisyState.
    """
    conf = load_skill_config(config_path)
    ho = set(held_out if held_out is not None else conf.get("held_out", DEFAULT_HELD_OUT))
    names = list(include) if include is not None else list(conf.get("include", SCRIPTED_SKILLS))
    if cfg is None and conf.get("scripted"):
        cfg = ScriptedConfig(**conf["scripted"])
    lib = SkillLibrary()
    for name in names:
        cls = SCRIPTED_SKILLS[name]
        card = replace(cls.CARD, held_out=name in ho, source="scripted")

        def factory(cls=cls, card=card):
            return cls(privileged=privileged, card=card, cfg=cfg)

        lib.admit_spec(seed_spec(card, "mid", mid_seed_cases(name), controller=name), factory)
    return lib


def mid_seed_cases(name: str) -> list:
    """Start cases of a mid seed skill: the RL bank cases (cove/skills/rl/bank.py), else the evaluation cases."""
    from cove.skills.evaluate import CASES
    from cove.skills.rl.bank import RL_CASES

    return list(RL_CASES.get(name) or [c for c in CASES if c.skill == name])


def mid_specs(privileged: bool = True) -> dict:
    """Seed SkillSpecs of the mid library (same cards as ``default_library``)."""
    return default_library(privileged).specs()
