"""Layer-1 subgoal-stage judge (``planner=sonnet_stage``): the PRIMARY non-privileged kill-test condition.

At every planner refresh ONE small Sonnet call judges, from the egocentric head frames only (both eyes) plus
task-spec text (goal, ordered subgoal list with their completion conditions, the previous judged stage and the
name of the running skill), which subgoal is current (index, or "done"). The MockPlanner machinery then builds
the subgoal text and option set for that stage exactly as during data collection, so the Arbiter's prompt
distribution is unchanged. The judge may move the stage BACKWARDS (e.g. a dropped mug -> back to the grasp stage).

No simulator state reaches the call: the request carries ``PlanRequest.frames`` (images) and strings only
(``tests/test_eval_stage_judge.py`` checks the request with a fake client). Calls go through
``cove.planner.PlannerClient`` (budget ledger, BudgetExceeded, structured output, refusal fallback); the static
system prompt is cached.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from cove.core.types import Frames, OptionSet

STAGE_SYSTEM = (
    "You watch a single Franka robot arm working at a kitchen counter through its two head cameras (left and "
    "right eye, same instant). You are given the overall goal and the ORDERED list of subgoals that achieve it, "
    "each with the visible condition that means it is complete. Decide which subgoal the robot should be working "
    "on NOW: the first subgoal in the list whose completion condition is NOT visibly satisfied in the images. "
    "Subgoals can become unsatisfied again (an object slips out of the gripper, is pushed away, tips over, or a "
    "container moves): judge only from what the images show now, not from the previous stage. Visual cues: an "
    "object is held when it sits between the gripper fingers and is raised off the counter with the hand; an "
    "object is above a target when it is held in the air over that target; an object is inside or on a target "
    "when it rests there and the gripper has moved away or is open. The task objects are small (a few pixels): "
    "look closely at the gripper and at the named objects' colours. If every subgoal "
    "is satisfied, answer \"done\". Reply with JSON only: {\"stage\": <index as a string or \"done\">, "
    "\"confidence\": \"low\"|\"medium\"|\"high\"}."
)


def _imgs(frames: Frames, max_side: int, quality: int, stereo: bool, upsample_to: int | None) -> list[dict]:
    from PIL import Image

    from cove.planner import encode_image

    out = []
    for cam in (("head_left", "head_right") if stereo else ("head_left",)):
        im = np.asarray(getattr(frames, cam))
        im = im[0] if im.ndim == 4 else im
        if upsample_to and max(im.shape[:2]) < upsample_to:
            s = upsample_to / max(im.shape[:2])
            im = np.asarray(Image.fromarray(im.astype(np.uint8)).resize(
                (round(im.shape[1] * s), round(im.shape[0] * s)), Image.BICUBIC))
        out.append(encode_image(im, max_side, quality))
    return out


@dataclass
class StageJudgeStats:
    calls: int = 0
    ok: int = 0
    usd: float = 0.0
    latency_s: list[float] = field(default_factory=list)
    tokens: dict[str, int] = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0,
                                                            "cache_read_input_tokens": 0,
                                                            "cache_creation_input_tokens": 0})

    def as_dict(self) -> dict[str, Any]:
        lat = np.asarray(self.latency_s or [np.nan])
        return {"calls": self.calls, "ok": self.ok, "usd": self.usd,
                "usd_per_call": self.usd / max(self.calls, 1), "tokens": dict(self.tokens),
                "latency_p50_s": float(np.nanpercentile(lat, 50)), "latency_p95_s": float(np.nanpercentile(lat, 95))}


class StageJudge:
    """``judge(frames, goal, subgoals, prev_stage, running_skill) -> (stage index | None, confidence, meta)``.
    ``stage == len(subgoals)`` means "done"; ``None`` on a failed call (caller keeps the previous stage)."""

    def __init__(self, cfg: Any = None, ledger: Any = None, client: Any = None, upsample_to: int | None = None,
                 crop: tuple[float, float, float, float] | None = None, crop_side: int = 384):
        from cove.planner import BudgetLedger, PlannerClient, PlannerConfig

        self.cfg = cfg or PlannerConfig.from_yaml(max_tokens=2000)
        self.api = PlannerClient(self.cfg, ledger or BudgetLedger(), client=client, purpose="stage_judge")
        self.upsample_to = upsample_to
        self.crop = crop  # (y0, x0, y1, x1) fractions of the LEFT image: extra workspace-crop image (input preprocessing)
        self.crop_side = crop_side
        self.stats = StageJudgeStats()

    def content(self, frames: Frames, goal: str, subgoals: Sequence[tuple[str, str]], prev_stage: int | None,
                running_skill: str | None, earlier: Frames | None = None,
                gripper_width: float | None = None) -> list[dict[str, Any]]:
        lines = [f"Goal: {goal}", "Subgoals in order (index: subgoal -- complete when):"]
        lines += [f"{i}: {t} -- {c}" for i, (t, c) in enumerate(subgoals)]
        lines.append(f"Previous judged stage: {prev_stage if prev_stage is not None else 'unknown'}"
                     + (" (done)" if prev_stage is not None and prev_stage >= len(subgoals) else ""))
        lines.append(f"Skill currently running: {running_skill or 'none'}")
        if gripper_width is not None:  # VARIANT (offline only so far): the robot's own finger-width reading
            lines.append(f"Gripper opening (robot's own finger sensor): {gripper_width * 100:.1f} cm "
                         "(fully open is 8 cm; closed on nothing is 0 cm)")
        imgs = _imgs(frames, self.cfg.image_max_side, self.cfg.jpeg_quality, self.cfg.stereo == "both", self.upsample_to)
        desc = "Images: left eye, then right eye (now)."
        if self.crop is not None:
            imgs.append(self._crop_img(frames))
            desc += " Then a zoomed crop of the counter workspace from the left eye (now)."
        if earlier is not None:
            imgs += _imgs(earlier, self.cfg.image_max_side, self.cfg.jpeg_quality, False, self.upsample_to)
            desc += " Last: the left eye about one second earlier (to show motion)."
        lines.append(desc)
        return [{"type": "text", "text": "\n".join(lines)}] + imgs

    def _crop_img(self, frames: Frames) -> dict[str, Any]:
        from PIL import Image

        from cove.planner import encode_image

        im = np.asarray(frames.head_left)
        im = im[0] if im.ndim == 4 else im
        h, w = im.shape[:2]
        y0, x0, y1, x1 = self.crop
        c = im[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        s = self.crop_side / max(c.shape[:2])
        if s > 1:
            c = np.asarray(Image.fromarray(c.astype(np.uint8)).resize((round(c.shape[1] * s), round(c.shape[0] * s)),
                                                                     Image.BICUBIC))
        return encode_image(c, self.crop_side, self.cfg.jpeg_quality)

    def judge(self, frames: Frames, goal: str, subgoals: Sequence[tuple[str, str]], prev_stage: int | None = None,
              running_skill: str | None = None, tag: str = "", earlier: Frames | None = None,
              gripper_width: float | None = None) -> tuple[int | None, str, dict[str, Any]]:
        n = len(subgoals)
        enum = [str(i) for i in range(n)] + ["done"]
        schema = {"type": "object", "additionalProperties": False, "required": ["stage", "confidence"],
                  "properties": {"stage": {"type": "string", "enum": enum},
                                 "confidence": {"type": "string", "enum": ["low", "medium", "high"]}}}
        system = [{"type": "text", "text": STAGE_SYSTEM, "cache_control": {"type": "ephemeral"}}]
        res = self.api.call(system, self.content(frames, goal, subgoals, prev_stage, running_skill, earlier, gripper_width),
                            schema,
                            tag=tag or "stage")
        st = self.stats
        st.calls += 1
        st.usd += float(res.usd or 0.0)
        st.latency_s.append(float(res.latency_s))
        for k in st.tokens:
            st.tokens[k] += int((res.usage or {}).get(k, 0) or 0)
        meta = {"latency_s": res.latency_s, "usd": res.usd, **(res.usage or {}), "ok": res.ok, "error": res.error}
        if not res.ok:
            return None, "", meta
        try:
            d = json.loads(res.text.strip())
            s = d["stage"]
            stage = n if s == "done" else int(s)
        except (ValueError, KeyError, TypeError):
            meta["error"] = "parse"
            return None, "", meta
        st.ok += 1
        return stage, str(d.get("confidence", "")), meta


def subgoal_spec(ctx: Any, subgoal_texts: Sequence[str]) -> list[tuple[str, str]]:
    """(subgoal text, completion condition) pairs from the TASK SPEC: the checkpoint predicate of each stage
    rendered as words (no simulator state)."""
    out = []
    for txt, cp in zip(subgoal_texts, ctx.checkpoints):
        out.append((txt, _cp_words(cp)))
    return out


def _cp_words(expr: str) -> str:
    import re

    s = re.sub(r"~\s*holding\(any\)", "the gripper holds nothing", expr)
    s = re.sub(r"holding\(any\)", "something is held in the gripper", s)
    s = s.replace("&", " and ").replace("|", " or ").replace("~", "not ")
    s = re.sub(r"holding\((\w+)\)", r"\1 is held in the gripper", s)
    s = re.sub(r"lifted\((\w+),\s*[\d.]+\)", r"\1 is lifted off the counter", s)
    s = re.sub(r"above\((\w+),\s*(\w+)(?:,\s*[\d.]+)?\)", r"\1 is above \2", s)
    s = re.sub(r"\bin\((\w+),\s*(\w+)\)", r"\1 is inside \2", s)
    s = re.sub(r"\bon\((\w+),\s*(\w+)\)", r"\1 rests on \2", s)
    s = re.sub(r"upright\((\w+)\)", r"\1 is upright", s)
    s = re.sub(r"near\((\w+),\s*(\w+),\s*[\d.]+\)", r"\1 is near \2", s)
    return " ".join(s.split())


class SonnetStagePlanner:
    """MockPlanner (training-identical subgoal text and option sets) whose stage comes from the StageJudge.
    The loop sets ``running_skill`` before each refresh. ``planner_meta`` carries the judge latency/usd/tokens
    so PlannerHandle accounts for them (and, with planner_latency_mode=measured, delays the new set)."""

    name = "sonnet_stage"

    def __init__(self, mock: Any, judge: StageJudge, goal: str, subgoals: Sequence[str], ctx: Any,
                 descriptions: dict[str, str] | None = None):
        self.mock, self.judge, self.goal = mock, judge, goal
        self.subgoals = subgoal_spec(ctx, subgoals)
        if descriptions:  # object instance names -> noun phrases, as in the goal text
            self.subgoals = [(t, _describe(c, descriptions)) for t, c in self.subgoals]
        self.stage = 0
        self.prev: int | None = None
        self.running_skill: str | None = None
        self.history: list[dict[str, Any]] = []
        mock.stage_fn = lambda req: min(self.stage, len(self.subgoals) - 1)

    def set_descriptions(self, desc: dict[str, str]) -> None:
        self.subgoals = [(t, _describe(c, desc)) for t, c in self.subgoals]

    def reset(self, goal: str, vocab: Any) -> None:
        self.mock.reset(goal, vocab)

    @property
    def cands(self):
        return getattr(self.mock, "cands", None)

    def plan(self, req: Any) -> OptionSet:
        meta: dict[str, Any] = {}
        if req.frames is not None:
            stage, conf, meta = self.judge.judge(req.frames, self.goal, self.subgoals, self.prev, self.running_skill,
                                                 tag=f"stage_s{req.step}")
            if stage is not None:
                self.stage, self.prev = stage, stage
            self.history.append({"step": req.step, "stage": stage, "conf": conf, "reason": req.reason,
                                 "latency_s": round(float(meta.get("latency_s", 0.0)), 3)})
        os_ = self.mock.plan(req)
        pm = dict(os_.planner_meta or {})
        pm.update({"planner": self.name, "stage_judged": self.stage, "latency_s": meta.get("latency_s", 0.0),
                   "usd": meta.get("usd", 0.0)})
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            pm[k] = int(meta.get(k, 0) or 0)
        os_.planner_meta = pm
        return os_


def _describe(text: str, desc: dict[str, str]) -> str:
    import re

    return re.sub(r"\b(\w+_\d+)\b", lambda m: f"the {desc.get(m.group(1), m.group(1))}", text)
