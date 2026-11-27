"""Planner + budget configuration (configs/planner.yaml, configs/budget.yaml)."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ContingencyMode = Literal["free", "progress_only", "forced_5050"]
CONTINGENCY_MODES = ("free", "progress_only", "forced_5050")


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


@dataclass
class PlannerConfig:
    model: str = "claude-sonnet-5-5"
    effort: str = "medium"
    thinking: Literal["adaptive", "between_tools"] = "adaptive"
    output_mode: Literal["ids", "full"] = "ids"
    contingency_mode: ContingencyMode = "free"
    target_options: int = 30
    max_options: int = 40
    min_valid_options: int = 2
    max_candidates: int = 240
    include_held_out: bool = True
    image_max_side: int = 384
    jpeg_quality: int = 75
    stereo: Literal["both", "left"] = "both"
    refresh_period_s: float = 1.5
    max_tokens: int = 8000
    timeout_s: float = 20.0
    max_retries: int = 1
    structured_output: bool = True
    fallbacks: str | None = "default"
    cache_ttl: Literal["5m", "1h"] = "5m"
    pricing: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            "claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "cache_read": 0.10, "cache_write": 2.50}
        }
    )

    def __post_init__(self) -> None:
        if self.contingency_mode not in CONTINGENCY_MODES:
            raise ValueError(f"contingency_mode must be one of {CONTINGENCY_MODES}")
        if self.output_mode not in ("ids", "full"):
            raise ValueError("output_mode must be 'ids' or 'full'")
        if self.thinking == "between_tools" and self.effort in ("xhigh", "max"):
            raise ValueError("between_tools thinking requires effort <= high")

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/planner.yaml", **overrides: Any) -> "PlannerConfig":
        data = yaml.safe_load(_resolve(path).read_text()) or {}
        data.update(overrides)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown planner config keys: {sorted(unknown)}")
        return cls(**data)

    def price(self, model: str) -> dict[str, float]:
        if model in self.pricing:
            return self.pricing[model]
        # Fallback model or unknown: charge at the most expensive configured rate (conservative).
        return max(self.pricing.values(), key=lambda p: p["output"])


@dataclass
class BudgetConfig:
    budget_usd: float = 40.0
    warn_fraction: float = 0.75
    ledger_path: Path = field(default_factory=lambda: REPO_ROOT / "runs/api_ledger.jsonl")

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/budget.yaml") -> "BudgetConfig":
        api = (yaml.safe_load(_resolve(path).read_text()) or {}).get("api", {})
        return cls(
            budget_usd=float(api.get("budget_usd", 40.0)),
            warn_fraction=float(api.get("warn_fraction", 0.75)),
            ledger_path=_resolve(api.get("ledger_path", "runs/api_ledger.jsonl")),
        )
