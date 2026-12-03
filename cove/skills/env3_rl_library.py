"""Env-3 (kitchen, Galbot) Arbiter-stage library (boss 2026-12-02, fixed before any result):
- the 7 officially passed RL skills (eval_v2 tiers) + place_held_on_shelf_r1 (shelf specialist), RL students on noisy
  perception (cove.skills.rl.skill.RLSkill);
- SCRIPTED fill-ins where no RL skill passed: lift, carry_above (marked "scripted" in their card source);
- scripted recovery available: upright; mandatory: retreat_and_hold, escalate_replan.
Scripted skills the RL ones replace (reach_above, grasp, place_in, stack_on, regrasp, back_off) are not offered.

Checkpoints: $COVE_ENV3_SKILLS (default /workspace/runs/envs/skills) / <set>/train/<skill>/policy.pt.
"""
from __future__ import annotations

import os
from pathlib import Path

from cove.skills.defaults import default_library

SKILLS_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "round2" / "skills_upright_trained.yaml"
RL_SKILLS = {  # skill -> production set (official eval_v2 tier)
    "hover_aligned_for_grasp": "v3",                    # robust
    "hover_over_dest": "mass",                          # robust
    "reapproach_pushed_obj_mid": "mass",                # robust
    "grasp_lying_obj_and_lift": "mass",                 # pass
    "place_at_destination_r1": "reauthor",              # pass
    "retreat_empty_gripper_to_safe_height_r1": "reauthor",  # robust
    "close_on_obj_from_hover_r1": "round2",             # pass
    "place_held_on_shelf_r1": "round2",                 # robust, shelf specialist (not counted)
}
SCRIPTED_KEEP = ["lift", "carry_above", "upright", "retreat_and_hold", "escalate_replan"]


def library_env3_rl(privileged: bool):
    import torch

    from cove.skills.rl.skill import rl_factory

    lib = default_library(privileged, include=SCRIPTED_KEEP, config_path=SKILLS_CONFIG)
    root = Path(os.environ.get("COVE_ENV3_SKILLS", "/workspace/runs/envs/skills"))
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    excl = {x.strip() for x in os.environ.get("COVE_ENV3_EXCLUDE", "").split(",") if x.strip()}  # DIAGNOSTIC filter
    for name, s in RL_SKILLS.items():
        if name in excl:  # diagnostic variant: skill withheld from the library (never offered); default: none
            continue
        ck = root / s / "train" / name / "policy.pt"
        fac = rl_factory(ck, name, "student", dev)
        card = fac().card
        lib.admit(card, fac)
    return lib
