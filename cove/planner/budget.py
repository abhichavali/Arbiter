"""API spend ledger + hard budget guard (configs/budget.yaml).

The ledger is a JSONL file shared by every API user in the project (planner,
skill author, ...). Spend is the sum of ``usd`` over all lines, so the guard
holds across processes and runs. Never write secrets here.
"""
from __future__ import annotations

import fcntl
import json
import os
import threading
import time
import warnings
from pathlib import Path
from typing import Any

from cove.planner.config import BudgetConfig


class BudgetExceeded(RuntimeError):
    """Raised before an API call once recorded spend reaches the budget. Stop and ask the user."""


class BudgetWarning(UserWarning):
    pass


def usage_cost(usage: dict[str, int], price: dict[str, float]) -> float:
    """USD for one call. ``usage`` keys follow the Messages API usage object."""
    m = 1e-6
    return (
        usage.get("input_tokens", 0) * price["input"] * m
        + usage.get("cache_read_input_tokens", 0) * price["cache_read"] * m
        + usage.get("cache_creation_input_tokens", 0) * price["cache_write"] * m
        + usage.get("output_tokens", 0) * price["output"] * m
    )


class BudgetLedger:
    def __init__(self, cfg: BudgetConfig | None = None) -> None:
        self.cfg = cfg or BudgetConfig.from_yaml()
        self.path = Path(self.cfg.ledger_path)
        self._lock = threading.Lock()
        self._offset = 0
        self._spent = 0.0
        self._warned = False
        self._sync()

    # Incremental re-read so spend logged by other processes is counted.
    def _sync(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, "rb") as f:
            f.seek(self._offset)
            chunk = f.read()
        end = chunk.rfind(b"\n") + 1  # ignore a partially written last line
        for line in chunk[:end].splitlines():
            try:
                self._spent += float(json.loads(line).get("usd", 0.0))
            except (ValueError, AttributeError):
                continue
        self._offset += end

    @property
    def spent(self) -> float:
        with self._lock:
            self._sync()
            return self._spent

    @property
    def fraction(self) -> float:
        return self.spent / self.cfg.budget_usd if self.cfg.budget_usd > 0 else float("inf")

    def check(self) -> None:
        """Call before every paid request."""
        spent = self.spent
        if spent >= self.cfg.budget_usd:
            raise BudgetExceeded(
                f"API spend ${spent:.2f} reached budget ${self.cfg.budget_usd:.2f} "
                f"(ledger {self.path}). Stop and ask the user."
            )
        self._maybe_warn(spent)

    def _maybe_warn(self, spent: float) -> None:
        if not self._warned and spent >= self.cfg.warn_fraction * self.cfg.budget_usd:
            self._warned = True
            warnings.warn(
                f"API spend ${spent:.2f} is >= {self.cfg.warn_fraction:.0%} of budget ${self.cfg.budget_usd:.2f}",
                BudgetWarning, stacklevel=3,
            )

    def record(self, entry: dict[str, Any]) -> None:
        entry = {"ts": time.time(), **entry}
        line = (json.dumps(entry, sort_keys=True, default=str) + "\n").encode()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                os.write(fd, line)
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            self._sync()
            spent = self._spent
        self._maybe_warn(spent)
