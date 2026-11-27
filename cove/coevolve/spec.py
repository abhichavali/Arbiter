"""Authored skill specs in the COVE loop = ``cove.skills.spec.SkillSpec`` (one schema for every skill).

An author's DRAFT is a SkillSpec with ``success == ""`` (the author never writes it); the verifier step
(cove/coevolve/verifier.py) fills ``success`` + its provenance. This module re-exports the schema and keeps
the old helper names:

- :func:`verifier_view`: the whitelisted skill part of the verifier request (name, card, kinds, params).
- :data:`AUTHOR_SCHEMA` (structured-output schema of the author reply, no success field).
"""
from __future__ import annotations

from typing import Any

from cove.skills.spec import (FieldProvenance, InitCase, InitSampler, Issue, RewardTerm, SkillSpec, Terminate,
                              errors, static_issues, validate_spec)

from .author import AUTHOR_SCHEMA, draft_from_json

SPEC_SCHEMA = AUTHOR_SCHEMA


def verifier_view(spec: SkillSpec) -> dict[str, Any]:
    """What an independent verifier may see about a skill (the ``skill`` part of the verifier request)."""
    from cove.skills.spec import ParamSpec  # noqa: F401  (type of spec.params)
    from .verifier import PARAM_FIELDS

    return {"name": spec.name, "card": spec.card, "kinds": list(spec.kinds),
            "params": [{k: (list(getattr(p, k)) if k == "choices" else getattr(p, k)) for k in PARAM_FIELDS}
                       for p in spec.params]}


__all__ = ["AUTHOR_SCHEMA", "SPEC_SCHEMA", "FieldProvenance", "InitCase", "InitSampler", "Issue", "RewardTerm",
           "SkillSpec", "Terminate", "draft_from_json", "errors", "static_issues", "validate_spec", "verifier_view"]
