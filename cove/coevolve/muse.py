"""Optional overseer VLM for skill building / training: "Muse Ember" via OpenRouter (DECISIONS #21).

OFF by default (``configs/eval.yaml`` ``muse.enabled: false``); nothing in the pipeline requires it.

- :class:`OpenRouterClient`: minimal OpenAI-compatible chat client (stdlib ``urllib``) for
  ``https://openrouter.ai/api/v1/chat/completions``. The key is read from ``$OPENROUTER_API_KEY`` at call
  time only - never stored on the object, written to disk, or logged (errors are scrubbed). Every call
  checks and records spend in the SHARED API ledger (``cove.planner.BudgetLedger``, configs/budget.yaml)
  with pricing from config ($0.10 / M input, $0.50 / M output tokens by default). ``transport`` is
  injectable (tests use a fake; no network).
- :class:`MuseVerifier`: an independent ``cove.skills.admit.Verifier`` for skill admission (COVE step 4).
  It sees the card text + param specs (never the author's done_when / precondition / controller /
  reward) and per-rollout outcome summaries (object / hand displacement, gripper width, uprightness,
  steps, end reason; optionally rendered before/after frames) and judges per rollout whether the
  card's claim really holds. A different MODEL from the Sonnet author, which strengthens the
  independence invariant; its ``author`` identity is the model id.
- :class:`AllOfVerifier`: combines verifiers (per-rollout AND); used for ``muse.verifier: add``.
- :class:`MuseTrainingMonitor`: periodic review of an RL skill's rollout frame strip + metrics; flags
  degenerate behaviour (hovering, jitter, reward hacking, ...). Hook for the remote PPO trainer::

      mon = MuseTrainingMonitor.from_config(cfg, out_dir=run_dir)
      ...  # in the training loop
      v = mon.maybe_review(step, skill_name, card_text, metrics_dict, frames_fn=lambda: [rgb uint8 ...])
      if v is not None and v.degenerate: ...  # log / early-stop / reshape reward (trainer's choice)
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from cove.core.types import SceneInfo, SkillCard

DEFAULT_MODEL = "meta/muse-ember"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

# transport(url, headers, body_bytes, timeout_s) -> (http_status, response_bytes)
Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]


@dataclass
class MuseConfig:
    enabled: bool = False
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    api_key_env: str = "OPENROUTER_API_KEY"
    price_input_per_mtok: float = 0.10
    price_output_per_mtok: float = 0.50
    max_tokens: int = 1500
    temperature: float = 0.0
    timeout_s: float = 60.0
    image_max_side: int = 384
    jpeg_quality: int = 80
    max_images: int = 8
    verifier: str = "off"  # off | add (AND with the predicate verifier) | replace
    monitor_enabled: bool = False
    monitor_every_steps: int = 2_000_000  # env-steps between reviews
    monitor_max_frames: int = 8

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "MuseConfig":
        d = dict(d or {})
        price = d.pop("price_usd_per_mtok", {}) or {}
        mon = d.pop("monitor", {}) or {}
        kw = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "input" in price:
            kw["price_input_per_mtok"] = float(price["input"])
        if "output" in price:
            kw["price_output_per_mtok"] = float(price["output"])
        if "enabled" in mon:
            kw["monitor_enabled"] = bool(mon["enabled"])
        if "every_steps" in mon:
            kw["monitor_every_steps"] = int(mon["every_steps"])
        if "max_frames" in mon:
            kw["monitor_max_frames"] = int(mon["max_frames"])
        if kw.get("verifier") in (False, None):
            kw["verifier"] = "off"
        c = cls(**kw)
        if c.verifier not in ("off", "add", "replace"):
            raise ValueError(f"muse.verifier must be off|add|replace, got {c.verifier!r}")
        return c

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "MuseConfig":
        import yaml

        p = Path(path) if path else Path(__file__).resolve().parents[2] / "configs" / "eval.yaml"
        return cls.from_dict((yaml.safe_load(p.read_text()) or {}).get("muse"))

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_input_per_mtok + completion_tokens * self.price_output_per_mtok) * 1e-6


class MuseUnavailable(RuntimeError):
    """Muse is disabled or the API key env var is missing."""


@dataclass
class MuseResult:
    ok: bool
    text: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    usd: float = 0.0
    latency_s: float = 0.0
    error: str | None = None


def _urllib_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (fixed https URL from config)
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read() if hasattr(e, "read") else b""


def image_part(img: np.ndarray, max_side: int = 384, quality: int = 80) -> dict[str, Any]:
    """uint8 (H, W, 3) -> OpenAI-style ``image_url`` content part (base64 JPEG data URL)."""
    from cove.planner.client import encode_image

    b = encode_image(img, max_side, quality)
    return {"type": "image_url", "image_url": {"url": f"data:{b['source']['media_type']};base64,"
                                                      f"{b['source']['data']}"}}


def frame_strip(frames: Sequence[np.ndarray], max_frames: int = 8, height: int = 128) -> np.ndarray:
    """Evenly subsample ``frames`` (uint8 HxWx3) to <= max_frames and tile them left-to-right."""
    fr = [np.asarray(f)[..., :3] for f in frames]
    if not fr:
        raise ValueError("no frames")
    idx = np.linspace(0, len(fr) - 1, min(max_frames, len(fr))).round().astype(int)
    out = []
    for i in idx:
        f = fr[i]
        h, w = f.shape[:2]
        rows = (np.arange(height) * h // height).clip(0, h - 1)
        nw = max(1, round(w * height / h))
        cols = (np.arange(nw) * w // nw).clip(0, w - 1)
        out.append(f[rows][:, cols])
    return np.concatenate(out, axis=1).astype(np.uint8)


class OpenRouterClient:
    """Chat completions on OpenRouter, budget-guarded through the shared API ledger."""

    def __init__(self, cfg: MuseConfig | None = None, ledger: Any = None, transport: Transport | None = None,
                 purpose: str = "muse"):
        from cove.planner import BudgetLedger

        self.cfg = cfg or MuseConfig()
        self.ledger = ledger if ledger is not None else BudgetLedger()
        self.transport = transport or _urllib_transport
        self.purpose = purpose
        self.calls: list[dict[str, Any]] = []

    def _key(self) -> str:
        k = os.environ.get(self.cfg.api_key_env, "")
        if not k:
            raise MuseUnavailable(f"${self.cfg.api_key_env} is not set (Muse overseer is optional; leave it off)")
        return k

    def _check_provider_cap(self) -> None:
        """Hard cap on total OpenRouter spend (configs/budget.yaml api.openrouter_budget_usd; user limit $10)."""
        import yaml

        from cove.planner import BudgetExceeded

        cfg_path = Path(__file__).resolve().parents[2] / "configs" / "budget.yaml"
        cap = float(((yaml.safe_load(cfg_path.read_text()) or {}).get("api") or {}).get("openrouter_budget_usd", 10.0))
        path, spent = Path(self.ledger.cfg.ledger_path), 0.0
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("provider") == "openrouter":
                    spent += float(e.get("usd", 0.0) or 0.0)
        if spent >= cap:
            raise BudgetExceeded(f"OpenRouter spend ${spent:.2f} reached its cap ${cap:.2f}: stop and ask the user")

    def _scrub(self, s: str, key: str) -> str:
        s = s.replace(key, "<redacted>") if key else s
        return re.sub(r"sk-or-[A-Za-z0-9_\-]{8,}", "<redacted>", s)[:500]

    def chat(self, messages: list[dict[str, Any]], tag: str = "", json_mode: bool = True) -> MuseResult:
        """One chat call. Raises ``MuseUnavailable`` (no key) and ``BudgetExceeded`` (ledger) before any request."""
        key = self._key()
        self.ledger.check()
        self._check_provider_cap()
        body: dict[str, Any] = {"model": self.cfg.model, "messages": messages, "max_tokens": self.cfg.max_tokens,
                                "temperature": self.cfg.temperature}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                   "X-Title": "cove-arbiter overseer"}
        t0 = time.perf_counter()
        err, text, usage = None, "", {}
        try:
            status, raw = self.transport(f"{self.cfg.base_url.rstrip('/')}/chat/completions", headers,
                                         json.dumps(body).encode(), float(self.cfg.timeout_s))
            data = json.loads(raw.decode() or "{}") if raw else {}
            if status != 200 or "error" in data:
                err = f"HTTP {status}: {json.dumps(data.get('error', data))}"
            else:
                text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                if isinstance(text, list):  # content parts
                    text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
            u = data.get("usage") or {}
            usage = {"input_tokens": int(u.get("prompt_tokens", 0) or 0),
                     "output_tokens": int(u.get("completion_tokens", 0) or 0)}
        except Exception as e:  # network / decode errors: never leak the key
            err = f"{type(e).__name__}: {e}"
        lat = time.perf_counter() - t0
        usd = self.cfg.cost(usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        if err:
            err = self._scrub(err, key)
        entry = {"provider": "openrouter", "model": self.cfg.model, "purpose": self.purpose, "tag": tag,
                 **usage, "usd": usd, "latency_s": round(lat, 3), "ok": err is None}
        if err:
            entry["error"] = err[:200]
        self.ledger.record(entry)
        self.calls.append(entry)
        return MuseResult(err is None, text, usage, usd, lat, err)


def parse_json(text: str) -> Any:
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    if m:
        t = m.group(1)
    try:
        return json.loads(t)
    except ValueError:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            try:
                return json.loads(t[a:b + 1])
            except ValueError:
                return None
        return None


# --------------------------------------------------------------------------
# Admission verifier
# --------------------------------------------------------------------------
def _outcome_text(k: int, o: Any, scene: SceneInfo) -> str:
    from cove.core.geometry import up_alignment

    lines = [f"rollout {k}: params {json.dumps(o.params, sort_keys=True, default=str)}, {int(o.steps)} control steps "
             f"(50 Hz), ended because: {o.terminated_reason or 'max_steps'}"]
    dee = (o.final.ee_pos[0] - o.start.ee_pos[0]) * 100
    lines.append(f"  hand moved dx,dy,dz = {dee[0]:+.1f},{dee[1]:+.1f},{dee[2]:+.1f} cm; gripper width "
                 f"{o.start.gripper_width[0] * 100:.1f} -> {o.final.gripper_width[0] * 100:.1f} cm")
    for j, ob in enumerate(scene.objects):
        if ob.static:
            continue
        d = (o.final.obj_pos[0, j] - o.start.obj_pos[0, j]) * 100
        u0 = float(up_alignment(o.start.obj_quat[0:1, j])[0])
        u1 = float(up_alignment(o.final.obj_quat[0:1, j])[0])
        h = (o.final.obj_pos[0, j] - o.final.ee_pos[0]) * 100
        lines.append(f"  {ob.name}: moved {d[0]:+.1f},{d[1]:+.1f},{d[2]:+.1f} cm (final height above table "
                     f"{(o.final.obj_pos[0, j, 2] - scene.table_z) * 100:.1f} cm); uprightness {u0:.2f} -> {u1:.2f}; "
                     f"offset from hand at end {h[0]:+.1f},{h[1]:+.1f},{h[2]:+.1f} cm")
    return "\n".join(lines)


class MuseVerifier:
    """Independent skill-admission verifier (``cove.skills.admit.Verifier``) backed by Muse Ember.

    ``frames_fn(outcome) -> [before_rgb, after_rgb, ...]`` optionally attaches rendered frames (the
    admission test itself keeps only states, so frames are opt-in); images are capped at ``max_images``
    per call. It never sees the author's done_when / precondition / reward / controller, nor the author's
    own success flag (agreement with done_when is computed by ``admission_test``).
    """

    SYSTEM = ("You are an independent reviewer of robot skills for a Franka arm at a counter. You did not write "
              "the skill. Given ONLY its one-sentence card, its parameters and objective summaries (and possibly "
              "before/after images) of several rollouts, decide for EACH rollout whether the card's claim really "
              "holds at the end (e.g. the object is actually in the hand, lifted, inside the container, "
              "upright). Be strict: an object that did not move, a hand that hovered elsewhere, or a claim that "
              "is only partly met is a failure. Reply with JSON only: {\"rollouts\": [{\"index\": <int>, "
              "\"success\": <true|false>, \"why\": \"<short>\"}], \"summary\": \"<one sentence>\"}.")

    def __init__(self, client: OpenRouterClient, frames_fn: Callable[[Any], Sequence[np.ndarray]] | None = None,
                 max_rollouts: int = 16, name: str | None = None):
        self.client = client
        self.frames_fn = frames_fn
        self.max_rollouts = int(max_rollouts)
        self.author = client.cfg.model  # identity = the overseer model (differs from the Sonnet author)
        self.name = name or f"muse:{client.cfg.model}"
        self.last: dict[str, Any] = {}

    def view(self, card: SkillCard) -> dict[str, Any]:
        """What the verifier sees about the skill (same fields as coevolve.spec.verifier_view)."""
        return {"name": card.name, "card": card.card, "kinds": list(card.kinds),
                "params": [{"name": p.name, "type": p.type, "doc": p.doc} for p in card.params]}

    def messages(self, card: SkillCard, scene: SceneInfo, outcomes: Sequence[Any]) -> list[dict[str, Any]]:
        cfg = self.client.cfg
        objs = ", ".join(f"{o.name} ({o.category}{', fixture' if o.static else ''})" for o in scene.objects)
        text = [f"Skill: {json.dumps(self.view(card), sort_keys=True)}", f"Scene objects: {objs}",
                f"Rollouts ({len(outcomes)}):"]
        text += [_outcome_text(k, o, scene) for k, o in enumerate(outcomes)]
        parts: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(text)}]
        if self.frames_fn is not None:
            n_img = 0
            for k, o in enumerate(outcomes):
                fr = list(self.frames_fn(o) or [])
                if not fr or n_img >= cfg.max_images:
                    continue
                parts.append({"type": "text", "text": f"rollout {k} frames (before -> after):"})
                strip = frame_strip(fr, max_frames=4)
                parts.append(image_part(strip, cfg.image_max_side, cfg.jpeg_quality))
                n_img += 1
        return [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": parts}]

    def verify(self, card: SkillCard, scene: SceneInfo, outcomes: Sequence[Any]):
        from cove.skills.admit import VerifierReport

        outs = list(outcomes)
        n = len(outs)
        succ = np.zeros(n, bool)
        if n == 0:
            return VerifierReport(self.name, succ, False, "no rollouts with the precondition holding")
        judged = 0
        notes = []
        for c0 in range(0, n, self.max_rollouts):
            chunk = outs[c0:c0 + self.max_rollouts]
            res = self.client.chat(self.messages(card, scene, chunk), tag=f"verify:{card.name}")
            self.last = {"ok": res.ok, "usd": res.usd, "latency_s": res.latency_s, "error": res.error}
            if not res.ok:
                return VerifierReport(self.name, succ, False, f"muse call failed: {res.error}")
            data = parse_json(res.text)
            if not isinstance(data, dict) or not isinstance(data.get("rollouts"), list):
                return VerifierReport(self.name, succ, False, "muse reply was not the requested JSON")
            for r in data["rollouts"]:
                try:
                    i = int(r["index"])
                except (KeyError, TypeError, ValueError):
                    continue
                if 0 <= i < len(chunk):
                    succ[c0 + i] = r.get("success") is True
                    judged += 1
            if data.get("summary"):
                notes.append(str(data["summary"])[:300])
        missing = n - judged
        return VerifierReport(self.name, succ, missing == 0,
                              "; ".join(notes) + (f" ({missing} rollouts unjudged -> failed)" if missing else ""))


class AllOfVerifier:
    """Per-rollout AND of several verifiers; passes only if every one passes. Identity = joined authors."""

    def __init__(self, verifiers: Sequence[Any], name: str | None = None):
        if not verifiers:
            raise ValueError("AllOfVerifier needs >= 1 verifier")
        self.verifiers = list(verifiers)
        self.author = "+".join(v.author for v in self.verifiers)
        self.name = name or "+".join(v.name for v in self.verifiers)
        self.reports: list[Any] = []

    def authors(self) -> list[str]:
        return [v.author for v in self.verifiers]

    def verify(self, card, scene, outcomes):
        from cove.skills.admit import VerifierReport

        self.reports = [v.verify(card, scene, outcomes) for v in self.verifiers]
        succ = np.logical_and.reduce([np.asarray(r.success, bool) for r in self.reports])
        return VerifierReport(self.name, succ, all(r.passed for r in self.reports),
                              " | ".join(f"{r.verifier}: {'ok' if r.passed else 'FAILED'} {r.notes}".strip()
                                         for r in self.reports))


# --------------------------------------------------------------------------
# RL training monitor
# --------------------------------------------------------------------------
@dataclass
class MonitorVerdict:
    step: int
    degenerate: bool
    flags: list[str]
    note: str
    usd: float
    ok: bool = True


class MuseTrainingMonitor:
    """Reviews a frame strip + metrics of an RL skill every ``every_steps`` env-steps; logs verdicts to
    ``<out_dir>/muse_monitor.jsonl``. Advisory only: the trainer decides what to do with a flag."""

    SYSTEM = ("You oversee reinforcement-learning training of one robot skill (Franka arm, counter scene). "
              "Given the skill's card, training metrics and a left-to-right strip of frames from a recent "
              "evaluation rollout, flag DEGENERATE behaviour: hovering or freezing, jitter/oscillation, "
              "pushing objects instead of grasping, knocking things over, exploiting the success check "
              "(reward hacking), leaving the workspace, or a success rate that does not match what the frames "
              "show. Reply with JSON only: {\"degenerate\": <true|false>, \"flags\": [\"<short tag>\", ...], "
              "\"note\": \"<one or two sentences>\"}.")

    def __init__(self, client: OpenRouterClient, every_steps: int = 2_000_000, max_frames: int = 8,
                 out_dir: str | Path | None = None):
        self.client, self.every, self.max_frames = client, int(every_steps), int(max_frames)
        self.log_path = Path(out_dir) / "muse_monitor.jsonl" if out_dir else None
        self._next = 0
        self.verdicts: list[MonitorVerdict] = []

    @classmethod
    def from_config(cls, cfg: MuseConfig, ledger: Any = None, out_dir: str | Path | None = None,
                    transport: Transport | None = None) -> "MuseTrainingMonitor | None":
        """None unless ``muse.enabled`` and ``muse.monitor.enabled`` (the monitor is strictly optional)."""
        if not (cfg.enabled and cfg.monitor_enabled):
            return None
        return cls(OpenRouterClient(cfg, ledger, transport, purpose="muse_monitor"), cfg.monitor_every_steps,
                   cfg.monitor_max_frames, out_dir)

    def due(self, step: int) -> bool:
        return step >= self._next

    def maybe_review(self, step: int, skill: str, card: str, metrics: dict[str, Any],
                     frames_fn: Callable[[], Sequence[np.ndarray]] | None = None) -> MonitorVerdict | None:
        if not self.due(step):
            return None
        self._next = step + self.every
        return self.review(step, skill, card, metrics, frames_fn() if frames_fn else [])

    def review(self, step: int, skill: str, card: str, metrics: dict[str, Any],
               frames: Sequence[np.ndarray] = ()) -> MonitorVerdict:
        cfg = self.client.cfg
        parts: list[dict[str, Any]] = [{"type": "text", "text": f"Skill {skill}: {card}\nEnv-steps so far: {step}\n"
                                        f"Metrics: {json.dumps(metrics, sort_keys=True, default=str)[:4000]}"}]
        if len(frames):
            parts.append(image_part(frame_strip(frames, self.max_frames), max(cfg.image_max_side, 1024),
                                    cfg.jpeg_quality))
        res = self.client.chat([{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": parts}],
                               tag=f"monitor:{skill}")
        data = parse_json(res.text) if res.ok else None
        if isinstance(data, dict):
            v = MonitorVerdict(step, data.get("degenerate") is True, [str(f)[:40] for f in data.get("flags", [])][:10],
                               str(data.get("note", ""))[:500], res.usd)
        else:
            v = MonitorVerdict(step, False, [], f"no verdict: {res.error or 'unparseable reply'}", res.usd, ok=False)
        self.verdicts.append(v)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"skill": skill, **asdict(v)}) + "\n")
        return v


def muse_verifier_from_config(cfg: MuseConfig, ledger: Any = None, transport: Transport | None = None,
                              frames_fn: Callable[[Any], Sequence[np.ndarray]] | None = None) -> MuseVerifier | None:
    """None unless ``muse.enabled`` and ``muse.verifier`` is add|replace."""
    if not cfg.enabled or cfg.verifier == "off":
        return None
    return MuseVerifier(OpenRouterClient(cfg, ledger, transport, purpose="muse_verifier"), frames_fn)
