"""Anthropic-shaped client that sends Layer-1 planner calls to Muse Ember through the LOCAL OpenRouter relay
(scripts/envs/ember_relay.py, reached from the box through an SSH reverse tunnel). The box holds no key: the relay adds
it. Plugs into ``PlannerClient(cfg, ledger, client=EmberRelayClient(...))`` so budgeting, ledgering, parsing and the
fallback paths stay identical to the Sonnet path.

Translation: system blocks -> one system message (plus the JSON schema text when structured output is requested; Ember
gets response_format=json_object); content blocks: text -> text, base64 image -> image_url data URI. The response is
returned with Anthropic attribute names (content[].text, usage.input_tokens / output_tokens, stop_reason).
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from types import SimpleNamespace
from typing import Any

EMBER = "meta/muse-ember"


class _Messages:
    def __init__(self, url: str, timeout: float):
        self.url, self.timeout = url, timeout

    def create(self, **kw: Any) -> Any:
        sys_txt = "\n\n".join(b.get("text", "") for b in (kw.get("system") or []) if isinstance(b, dict))
        fmt = (kw.get("output_config") or {}).get("format") or {}
        if fmt.get("type") == "json_schema":
            sys_txt += ("\n\nReply with ONE JSON object only (no prose, no markdown) valid against this JSON schema:\n"
                        + json.dumps(fmt.get("schema"), sort_keys=True))
        msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_txt}]
        for m in kw.get("messages") or []:
            parts = []
            for b in m.get("content") or []:
                if b.get("type") == "text":
                    parts.append({"type": "text", "text": b["text"]})
                elif b.get("type") == "image":
                    src = b.get("source") or {}
                    parts.append({"type": "image_url", "image_url": {
                        "url": f"data:{src.get('media_type', 'image/jpeg')};base64,{src.get('data', '')}"}})
            msgs.append({"role": m.get("role", "user"), "content": parts})
        body = {"model": EMBER, "messages": msgs, "max_tokens": int(kw.get("max_tokens") or 4000),
                "temperature": 0.0, "response_format": {"type": "json_object"}}
        eff = os.environ.get("COVE_EMBER_REASONING", "low")  # OpenRouter reasoning effort (low keeps latency down)
        if eff and eff != "default":
            body["reasoning"] = {"effort": eff}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "X-Cove-Tag": "planner"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            d = json.loads(r.read().decode() or "{}")
        if "error" in d:
            raise RuntimeError(f"relay/openrouter error: {str(d['error'])[:200]}")
        ch = (d.get("choices") or [{}])[0]
        text = (ch.get("message") or {}).get("content") or ""
        fr = ch.get("finish_reason")
        u = d.get("usage") or {}
        return SimpleNamespace(
            model=EMBER, stop_reason={"length": "max_tokens", "content_filter": "refusal"}.get(fr, "end_turn"),
            _request_id=d.get("id"), content=[SimpleNamespace(type="text", text=text)],
            usage={"input_tokens": int(u.get("prompt_tokens", 0) or 0),
                   "output_tokens": int(u.get("completion_tokens", 0) or 0)})


class EmberRelayClient:
    """``client.messages.create(**anthropic_kwargs)`` -> Ember through the relay at $COVE_PLANNER_RELAY."""

    def __init__(self, url: str | None = None, timeout: float = 60.0):
        url = url or os.environ.get("COVE_PLANNER_RELAY", "http://127.0.0.1:18777/v1/chat/completions")
        self.messages = _Messages(url, timeout)
        self.beta = SimpleNamespace(messages=self.messages)
