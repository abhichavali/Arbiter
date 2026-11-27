"""Skill library: the versioned vocabulary shared by planner, Arbiter and data engine.

Contract (boss-owned, like core/types.py): the data engine and eval harness only
touch skills through this class and the ``Skill`` protocol.
"""
from __future__ import annotations

from typing import Any, Callable

from cove.core.types import Skill, SkillCard

SkillFactory = Callable[[], Skill]


class SkillLibrary:
    """Registry of skill factories. ``version`` bumps on every admit/retire, which is
    what triggers relabeling of stored states."""

    def __init__(self) -> None:
        self._factories: dict[str, SkillFactory] = {}
        self._cards: dict[str, SkillCard] = {}
        self._specs: dict[str, Any] = {}  # name -> cove.skills.spec.SkillSpec (additive; cards stay the contract)
        self.version = 0

    def admit(self, card: SkillCard, factory: SkillFactory) -> None:
        self._specs.pop(card.name, None)  # a bare card replaces any earlier spec of that name
        self._cards[card.name] = card
        self._factories[card.name] = factory
        self.version += 1

    def admit_spec(self, spec: Any, factory: SkillFactory) -> None:
        """Admit a ``SkillSpec``: the registered card is ``spec.to_card()`` (one version bump, as ``admit``)."""
        self.admit(spec.to_card(), factory)
        self._specs[spec.name] = spec

    def retire(self, name: str) -> None:
        del self._cards[name], self._factories[name]
        self._specs.pop(name, None)
        self.version += 1

    def spec(self, name: str) -> Any:
        """The skill's ``SkillSpec`` (None if it was admitted from a bare card)."""
        return self._specs.get(name)

    def specs(self) -> dict[str, Any]:
        return {n: self._specs[n] for n in sorted(self._specs) if n in self._cards}

    def cards(self, include_held_out: bool = True) -> list[SkillCard]:
        cs = sorted(self._cards.values(), key=lambda c: c.name)
        return cs if include_held_out else [c for c in cs if not c.held_out]

    def card(self, name: str) -> SkillCard:
        return self._cards[name]

    def make(self, name: str) -> Skill:
        """Fresh skill instance (own per-env internal state) for one batch of envs."""
        return self._factories[name]()

    def __contains__(self, name: str) -> bool:
        return name in self._cards

    def __len__(self) -> int:
        return len(self._cards)
