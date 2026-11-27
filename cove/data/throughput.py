"""Throughput logging (states/s, branches/s, env-steps/s) so GPU time can be budgeted."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path


class Throughput:
    def __init__(self, path: str | Path | None, stage: str):
        self.path = Path(path) if path else None
        self.stage = stage
        self.tot: dict[str, float] = defaultdict(float)
        self.t_start = time.perf_counter()

    def add(self, seconds: float, **counts: float) -> None:
        self.tot["seconds"] += seconds
        for k, v in counts.items():
            self.tot[k] += v

    def summary(self) -> dict[str, float]:
        s = max(self.tot["seconds"], 1e-9)
        out = {k: v for k, v in self.tot.items()}
        for k in ("states", "branches", "rollouts", "env_steps", "episodes"):
            if k in self.tot:
                out[f"{k}_per_s"] = self.tot[k] / s
        out["wall_s"] = time.perf_counter() - self.t_start
        return out

    def line(self) -> str:
        s = self.summary()
        keys = [k for k in s if k.endswith("_per_s")]
        return f"[{self.stage}] " + " ".join(f"{k}={s[k]:.1f}" for k in keys) + f" total={dict(self.tot)}"

    def flush(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps({"stage": self.stage, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                **self.summary()}) + "\n")
