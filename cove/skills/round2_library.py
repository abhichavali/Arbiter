"""Round 2 library: upright TRAINED (branched and labelled on every split), push_to stays held out (card-only
generalisation test). Boss decision 2026-11-29: tip recovery needs upright; round one had 0 upright training rows."""
from __future__ import annotations

from pathlib import Path

from cove.skills.defaults import default_library

SKILLS_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "round2" / "skills_upright_trained.yaml"


def library_upright_trained(privileged: bool):
    return default_library(privileged, config_path=SKILLS_CONFIG)
