"""Thin Anthropic wrapper for the planner.

- API key from ``ANTHROPIC_API_KEY`` only; never logged or written.
- Static prefix cached (see prompts.py for breakpoint placement).
- Every call (success or not) is appended to the ledger with tokens/USD/latency.
- ``BudgetLedger.check()`` runs before every request (raises BudgetExceeded).
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from cove.planner.budget import BudgetExceeded, BudgetLedger, usage_cost
from cove.planner.config import PlannerConfig

__all__ = ["PlannerClient", "CallResult", "encode_image", "BudgetExceeded", "parse_json_text"]

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def encode_image(img: np.ndarray, max_side: int = 384, quality: int = 75) -> dict[str, Any]:
    """uint8 (H, W, 3) RGB -> base64 JPEG image block, long side <= max_side."""
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr[..., :3], "RGB")
    w, h = im.size
    s = min(1.0, max_side / max(w, h))
    if s < 1.0:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg",
                   "data": base64.standard_b64encode(buf.getvalue()).decode("ascii")},
    }


def image_tokens_estimate(w: int, h: int, max_side: int) -> int:
    s = min(1.0, max_side / max(w, h))
    return int((w * s) * (h * s) / 750) + 1


def parse_json_text(text: str) -> Any:
    """Strict JSON parse; tolerates only surrounding whitespace / a ```json fence. No repair."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return json.loads(t)


@dataclass
class CallResult:
    ok: bool
    text: str = ""
    stop_reason: str | None = None
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    usd: float = 0.0
    latency_s: float = 0.0
    error: str = ""
    request_id: str | None = None


def _usage_dict(u: Any) -> dict[str, int]:
    keys = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    if u is None:
        return {k: 0 for k in keys}
    get = u.get if isinstance(u, dict) else (lambda k, d=None: getattr(u, k, d))
    return {k: int(get(k, 0) or 0) for k in keys}


class PlannerClient:
    def __init__(self, cfg: PlannerConfig, ledger: BudgetLedger, client: Any = None, purpose: str = "planner"):
        self.cfg = cfg
        self.ledger = ledger
        self.purpose = purpose
        if client is None:
            import anthropic

            key = os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            # a key that is not scoped to a workspace needs the workspace id on every request (env only, like the key)
            ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
            client = anthropic.Anthropic(api_key=key, timeout=cfg.timeout_s, max_retries=cfg.max_retries,
                                         default_headers={"anthropic-workspace-id": ws} if ws else None)
            del key
        self._client = client

    def request_kwargs(self, system: list[dict[str, Any]], content: list[dict[str, Any]],
                       schema: dict[str, Any] | None) -> dict[str, Any]:
        cfg = self.cfg
        kw: dict[str, Any] = {
            "model": cfg.model,
            "max_tokens": cfg.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": content}],
            "thinking": {"type": cfg.thinking},
        }
        oc: dict[str, Any] = {"effort": cfg.effort}
        if schema is not None and cfg.structured_output:
            oc["format"] = {"type": "json_schema", "schema": schema}
        kw["output_config"] = oc
        if cfg.fallbacks:
            kw["betas"] = [FALLBACK_BETA]
            kw["fallbacks"] = cfg.fallbacks
        return kw

    def call(self, system: list[dict[str, Any]], content: list[dict[str, Any]],
             schema: dict[str, Any] | None = None, tag: str = "") -> CallResult:
        self.ledger.check()  # raises BudgetExceeded at 100%
        kw = self.request_kwargs(system, content, schema)
        api = self._client.beta.messages if "betas" in kw else self._client.messages
        t0 = time.perf_counter()
        res = CallResult(ok=False, model=self.cfg.model)
        try:
            resp = api.create(**kw)
        except Exception as e:  # network/API error: nothing billed that we can see
            res.latency_s = time.perf_counter() - t0
            res.error = type(e).__name__
            self._log(res, tag)
            return res
        res.latency_s = time.perf_counter() - t0
        res.model = getattr(resp, "model", None) or self.cfg.model
        res.stop_reason = getattr(resp, "stop_reason", None)
        res.request_id = getattr(resp, "_request_id", None)
        res.usage = _usage_dict(getattr(resp, "usage", None))
        res.usd = usage_cost(res.usage, self.cfg.price(res.model))
        res.text = "".join(getattr(b, "text", "") or "" for b in (getattr(resp, "content", None) or [])
                           if getattr(b, "type", None) == "text")
        if res.stop_reason == "refusal":
            res.error = "refusal"
        elif res.stop_reason == "max_tokens":
            res.error = "max_tokens"
        elif not res.text.strip():
            res.error = "empty"
        else:
            res.ok = True
        self._log(res, tag)
        return res

    def _log(self, res: CallResult, tag: str) -> None:
        self.ledger.record({
            "purpose": self.purpose, "tag": tag, "model": res.model, "effort": self.cfg.effort,
            "output_mode": self.cfg.output_mode, "ok": res.ok, "error": res.error,
            "stop_reason": res.stop_reason, "latency_s": round(res.latency_s, 4),
            "usd": res.usd, "request_id": res.request_id, **res.usage,
        })
