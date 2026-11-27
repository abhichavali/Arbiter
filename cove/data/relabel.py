"""Relabel after a library change: branch only what is missing, then regenerate labels.

Cached BranchResults are keyed by (state_id, skill, skill_version, params hash), so
admitting a skill (or bumping one's ``SkillCard.version``) branches exactly the new
(state, option) pairs; everything else is a cache hit.

CLI: ``python -m cove.data.relabel --root DATA [--backend mock|isaac] [--smoke]``
"""
from __future__ import annotations

import json
from typing import Any, Callable, Sequence

from cove.core.io import to_jsonable
from cove.core.types import SimBackend
from cove.data.branch import Brancher
from cove.data.config import DataConfig
from cove.data.label import Labeler
from cove.data.storage import iter_states
from cove.skills.library import SkillLibrary


def missing_branches(sim: SimBackend, library: SkillLibrary, cfg: DataConfig, root: str
                     ) -> dict[str, list[tuple[str, dict[str, Any]]]]:
    """state_id -> (skill, params) pairs not yet branched under the current library."""
    b = Brancher(sim, library, cfg, root, log=lambda s: None)
    out = {}
    for rec, meta in iter_states(root):
        m = b.missing(rec, meta)
        if m:
            out[rec.state_id] = m
    return out


def relabel(sim: SimBackend, library: SkillLibrary, cfg: DataConfig, root: str,
            log: Callable[[str], None] = print, items: Sequence[tuple[Any, dict]] | None = None) -> dict[str, Any]:
    items = list(iter_states(root) if items is None else items)
    b = Brancher(sim, library, cfg, root, log=log)
    br = b.branch(items)
    lab = Labeler(library, cfg, root, scene=cfg.collect.scene).run(items)
    skills = sorted({k.split("|")[0] for _, k in b.branched_keys})
    return {"library_version": library.version, "branched": br["branched"], "cached": br["cached"],
            "branched_skills": skills, "labels": lab}


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    from cove.data.cli import base_parser, setup

    args = base_parser("Branch missing (state, option) pairs for a new library version and relabel.").parse_args(argv)
    cfg, sim, lib = setup(args, cameras=False)
    out = relabel(sim, lib, cfg, args.root)
    print(json.dumps(to_jsonable(out)))
    return out


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
