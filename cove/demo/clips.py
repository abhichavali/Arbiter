"""Demo mp4s from the live engine (overview camera + overlays). REMOTE box for Isaac; mock works on CPU.

    python -m cove.demo.clips record --backend isaac --spec clips.json --out /workspace/runs/demo/videos \
        --remote 127.0.0.1:6095 [--branch-remote 127.0.0.1:6260] [--only name1,name2]
    python -m cove.demo.clips render --out DIR [--only ...]          # (re)render mp4s from saved recordings
    python -m cove.demo.clips montage --out DIR --plan montage.json   # one ~60-90 s montage from recordings
    python -m cove.demo.clips probe --out DIR                         # overview-camera candidate contact sheet

A spec file is a JSON list of clips::

    {"name": "dist_push", "title": "...", "method": "cove_arbiter", "seed": 1000044, "task": "put_mug_in_bin",
     "from_trace": "/workspace/runs/eval/r2_val60/r2a_lop_k3_m10/traces/disturbance_recovery/cove_arbiter.jsonl",
     "episode_id": "val_test-01000044-push",   # take seed / task / disturbance schedule from the logged episode
     "disturbances": [...],                      # or explicit [{kind, target, magnitude, at_step | when, after, deadline}]
     "pair": "sbs_1", "selection": "how this seed was chosen", "max_steps": 900}

Clips with the same ``pair`` are composed side by side (same seed and schedule, checked) after recording.
Every clip states seed, method, checkpoint, backend and "cherry-picked" + the selection rule on screen.
These are re-simulations for video, not evaluation results (the logged outcome is printed next to the
re-simulated one when ``from_trace`` is given).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from cove.core.types import CONTROL_DT, Disturbance

FPS = 25.0  # ov_every=2 control steps = 40 ms -> real time
COL = {"continue": (120, 126, 138), "interrupt": (235, 110, 60), "escalate": (170, 100, 220), "done": (70, 190, 110)}
KIND = {"progress": (70, 175, 95), "recovery": (232, 145, 45), "escalate": (160, 95, 200)}
RED = (235, 60, 60)


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------
def _events_from(spec: dict) -> tuple[int, str, tuple, dict | None]:
    from cove.core.io import from_dict
    from cove.eval.loop import DisturbanceEvent, EvalEpisode

    logged = None
    if spec.get("from_trace"):
        for line in Path(spec["from_trace"]).read_text().splitlines():
            r = json.loads(line)
            if r["outcome"]["episode_id"] == spec["episode_id"]:
                ep = from_dict(EvalEpisode, r["trace"]["spec"])
                logged = r["outcome"]
                return int(ep.seed), ep.task, tuple(ep.disturbances), logged
        raise KeyError(spec["episode_id"])
    evs = []
    for d in spec.get("disturbances") or []:
        evs.append(DisturbanceEvent(Disturbance(d["kind"], d.get("target"), float(d.get("magnitude", 1.0))),
                                    at_step=d.get("at_step"), when=d.get("when"), after=int(d.get("after", 0)),
                                    deadline=d.get("deadline")))
    return int(spec["seed"]), spec["task"], tuple(evs), None


def record(eng: Any, spec: dict, out: Path, log=print) -> Path:
    seed, task, evs, logged = _events_from(spec)
    if not 1_000_000 <= seed < 2_000_000:
        raise ValueError(f"{spec['name']}: validation seeds only, got {seed}")
    eng.record, eng.realtime = True, False
    eng.reset_scene(seed)
    t0 = time.time()
    res = eng.run(task, seed, spec.get("method", "cove_arbiter"), evs, episode_id=f"{spec['name']}-{seed}",
                  max_steps=spec.get("max_steps"))
    o = res.outcome
    log(f"[clips] {spec['name']}: {spec.get('method')} seed {seed} {task} -> success={o['success']} "
        f"t={o['time_to_completion_s']} steps={o['steps']} ({time.time() - t0:.0f} s wall)"
        + (f" | logged success={logged['success']}" if logged else ""))
    rec = {"spec": spec, "seed": seed, "task": task, "outcome": o, "trace": res.trace, "logged": logged,
           "frames": eng.rec_frames, "status": eng.rec_status, "head": eng.rec_head, "backend": eng.backend,
           "checkpoint": eng.checkpoint_label, "desc": dict(eng.desc), "recorded": time.strftime("%Y-%m-%d %H:%M:%S")}
    p = out / "recordings" / f"{spec['name']}.pkl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(rec, f)
    eng.record = False
    return p


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def _font(n, bold=False):
    from cove.eval.video import font

    return font(n, bold)


def _fit(d, text, f, w):
    from cove.eval.video import _fit as fit

    return fit(d, text, f, w)


def _decode(b: bytes) -> Image.Image:
    import io

    return Image.open(io.BytesIO(b)).convert("RGB")


class Rec:
    def __init__(self, path: Path):
        with open(path, "rb") as f:
            self.r = pickle.load(f)
        self.steps = [t for t, _ in self.r["frames"]]
        self.st_steps = [t for t, _ in self.r["status"]]
        self.hd_steps = [t for t, _ in self.r["head"]]
        o = self.r["outcome"]
        self.end = int(o["steps"])
        self.spec = self.r["spec"]
        self.dist = list(o.get("disturbances") or [])

    def _at(self, steps, items, t):
        import bisect

        i = bisect.bisect_right(steps, t) - 1
        return items[max(0, i)][1] if items else None

    def frame(self, t):
        return _decode(self._at(self.steps, self.r["frames"], t))

    def status(self, t):
        return self._at(self.st_steps, self.r["status"], t) or {}

    def head(self, t):
        b = self._at(self.hd_steps, self.r["head"], t)
        return _decode(b) if b else None

    def method_label(self) -> str:
        m = self.spec.get("method", "cove_arbiter")
        return {"cove_arbiter": "COVE-Arbiter (LoRA d3-mini, images + proprioception)",
                "greedy_foresight": "greedy foresight (PRIVILEGED sim branching)"}.get(m, m)

    def outcome_text(self) -> str:
        o = self.r["outcome"]
        if o["success"]:
            return f"SUCCESS at {o['time_to_completion_s']:.1f} s"
        return f"NO SUCCESS in {o['steps'] * CONTROL_DT:.0f} s"


def _box(d, xy, fill=(0, 0, 0, 150)):
    d.rectangle(xy, fill=fill)


def draw_overlay(im: Image.Image, R: Rec, t: int, compact: bool = False, show_head: bool = True,
                 final: bool = False) -> Image.Image:
    """Overlays on one overview frame (RGB, any size)."""
    W, H = im.size
    s = R.status(t)
    d = ImageDraw.Draw(im, "RGBA")
    k = W / 1280.0
    f_b, f_m, f_s = _font(int(20 * k), True), _font(int(16 * k)), _font(int(13 * k))
    pl = s.get("planner") or {}
    ar = s.get("arbiter") or {}
    # ---- top-left: goal + method
    lines = [(_fit(d, f"Goal: {pl.get('goal') or R.r['task']}", f_b, W * 0.62), f_b, (255, 255, 255)),
             (_fit(d, R.method_label(), f_m, W * 0.62), f_m, (210, 225, 255))]
    if pl.get("subgoals"):
        stg = pl.get("stage")
        n = len(pl["subgoals"])
        sub = pl.get("subgoal") or ""
        lines.append((_fit(d, f"Planner stage {min(int(stg), n - 1) + 1 if stg is not None else '-'}/{n}: {sub}", f_m,
                           W * 0.62), f_m, (190, 210, 240)))
    y = int(8 * k)
    _box(d, [0, 0, int(W * 0.64), y + sum(f.size + int(6 * k) for _, f, _ in lines) + int(4 * k)])
    for txt, f, c in lines:
        d.text((int(10 * k), y), txt, font=f, fill=c)
        y += f.size + int(6 * k)
    # ---- top-right: time + head cam
    tt = f"t = {t * CONTROL_DT:5.2f} s"
    tw = d.textlength(tt, font=f_b)
    _box(d, [W - tw - int(30 * k), 0, W, f_b.size + int(16 * k)])
    d.text((W - tw - int(18 * k), int(6 * k)), tt, font=f_b, fill=(255, 255, 255))
    if show_head:
        hd = R.head(t)
        if hd is not None:
            hs = int(200 * k) if not compact else int(170 * k)
            hd = hd.resize((hs, hs), Image.BILINEAR)
            x0, y0 = W - hs - int(10 * k), f_b.size + int(40 * k)
            _box(d, [x0 - 4, y0 - int(18 * k), x0 + hs + 4, y0 + hs + 4])
            d.text((x0, y0 - int(17 * k)), "Arbiter input (left eye)", font=f_s, fill=(220, 220, 220))
            im.paste(hd, (x0, y0))
    # ---- bottom: skill + decision + top options + heads
    bh = int((118 if not compact else 104) * k)
    _box(d, [0, H - bh, W, H], (0, 0, 0, 165))
    a = ar.get("action", "-")
    run = ar.get("running") or "-"
    x = int(10 * k)
    yb = H - bh + int(8 * k)
    d.text((x, yb), "skill:", font=f_m, fill=(170, 175, 185))
    d.text((x + int(52 * k), yb - 2), _fit(d, run, f_b, W * 0.34), font=f_b, fill=(255, 255, 255))
    col = COL.get(a, (120, 126, 138))
    lab = a.upper() + (f" -> {ar['pending']}" if ar.get("pending") and a in ("interrupt", "escalate") else "")
    d.rounded_rectangle([x, yb + int(30 * k), x + int(W * 0.40), yb + int(30 * k) + f_b.size + int(10 * k)],
                        radius=6, fill=col + (235,))
    who = "Arbiter" if R.spec.get("method", "cove_arbiter") == "cove_arbiter" else "Greedy"
    d.text((x + int(8 * k), yb + int(34 * k)), _fit(d, f"{who}: " + lab, f_b, W * 0.39), font=f_b, fill=(255, 255, 255))
    extra = []
    if ar.get("lop_masked"):
        extra.append("lack-of-progress mask: " + ", ".join(ar["lop_masked"]))
    extra.append(f"escalations {ar.get('n_escalations', 0)}")
    d.text((x, yb + int(70 * k)), _fit(d, "  ·  ".join(extra), f_s, W * 0.42), font=f_s, fill=(200, 200, 205))
    # top options
    ox = int(W * 0.44)
    d.text((ox, yb - 2), "option scores (top 3)", font=f_s, fill=(170, 175, 185))
    for i, o in enumerate((ar.get("top") or [])[:3]):
        yy = yb + int(18 * k) + i * int(22 * k)
        c = KIND.get(o["kind"], (150, 150, 150))
        d.text((ox, yy), _fit(d, ("> " if o.get("running") else "  ") + o["label"], f_s, W * 0.20), font=f_s,
               fill=(255, 255, 255) if o.get("running") else (210, 210, 215))
        bx = ox + int(W * 0.21)
        bw = int(W * 0.10)
        d.rectangle([bx, yy + 3, bx + bw, yy + int(13 * k)], fill=(60, 64, 72))
        d.rectangle([bx, yy + 3, bx + int(bw * max(0.0, min(1.0, o["q"]))), yy + int(13 * k)], fill=c)
        d.text((bx + bw + 6, yy), f"{o['q']:.2f}", font=f_s, fill=(200, 200, 205))
    # heads
    hx = int(W * 0.82)
    d.text((hx, yb - 2), "Arbiter heads" if R.spec.get("method", "cove_arbiter") == "cove_arbiter" else "heads",
           font=f_s, fill=(170, 175, 185))
    th = ar.get("thresholds") or {}
    for i, (key, name) in enumerate((("on_track", "on_track"), ("goal_reached", "goal_reached"), ("no_option", "no_option"))):
        yy = yb + int(18 * k) + i * int(22 * k)
        v = float(ar.get(key) or 0.0)
        d.text((hx, yy), name, font=f_s, fill=(210, 210, 215))
        bx, bw = hx + int(100 * k), int(W * 0.06)
        d.rectangle([bx, yy + 3, bx + bw, yy + int(13 * k)], fill=(60, 64, 72))
        d.rectangle([bx, yy + 3, bx + int(bw * max(0, min(1, v))), yy + int(13 * k)], fill=(90, 150, 230))
        if key in th:
            tx = bx + int(bw * th[key])
            d.line([(tx, yy), (tx, yy + int(15 * k))], fill=(255, 255, 255), width=2)
    # ---- disturbance banner (1.6 s after each)
    for dd in R.dist:
        if 0 <= t - dd["step"] <= 80:
            msg = f"DISTURBANCE: {dd['kind'].replace('_', ' ')}" + (
                f" ({R.r['desc'].get(dd.get('target'), dd.get('target'))})" if dd.get("target") else " (arm bump)")
            fw = d.textlength(msg, font=_font(int(30 * k), True))
            yy = int(H * 0.30)
            d.rectangle([(W - fw) / 2 - 20, yy, (W + fw) / 2 + 20, yy + int(48 * k)], fill=RED + (225,))
            d.text(((W - fw) / 2, yy + int(7 * k)), msg, font=_font(int(30 * k), True), fill=(255, 255, 255))
    # ground-truth progress (small, labelled)
    gt = s.get("ground_truth") or {}
    if gt:
        g = f"ground truth (not seen by the model): progress {gt.get('progress', 0):.2f}"
        d.text((int(10 * k), H - bh - f_s.size - int(6 * k)), g, font=f_s, fill=(235, 205, 120))
    if final:
        ok = bool(R.r["outcome"]["success"])
        msg = R.outcome_text() + "  (ground-truth scoring)"
        f2 = _font(int(34 * k), True)
        fw = d.textlength(msg, font=f2)
        yy = int(H * 0.44)
        d.rectangle([(W - fw) / 2 - 24, yy, (W + fw) / 2 + 24, yy + int(56 * k)],
                    fill=((40, 150, 80) if ok else (170, 50, 40)) + (235,))
        d.text(((W - fw) / 2, yy + int(9 * k)), msg, font=f2, fill=(255, 255, 255))
    return im


def label_lines(R: Rec) -> list[str]:
    sp = R.spec
    o = R.r["outcome"]
    L = [f"method: {R.method_label()}",
         f"seed {R.r['seed']} (validation split)   task family: {R.r['task']}   backend: {R.r['backend']}",
         f"checkpoint: {R.r['checkpoint'] or '-'}   planner: Sonnet 5.5 stage judge   lack-of-progress trigger K=3, M=10",
         "disturbance schedule: " + (", ".join(f"{d['kind']} @ {d['step'] * CONTROL_DT:.1f} s" for d in R.dist) or "none"),
         f"CHERRY-PICKED: {sp.get('selection', 'chosen for the demo')}",
         f"this re-simulation: {R.outcome_text()}" + (f"   (logged val60 run: success={R.r['logged']['success']})"
                                                     if R.r.get("logged") else "")]
    return L


def title_card(size, title: str, lines: Sequence[str]) -> Image.Image:
    W, H = size
    im = Image.new("RGB", size, (16, 18, 22))
    d = ImageDraw.Draw(im)
    k = W / 1280.0
    f1, f2 = _font(int(34 * k), True), _font(int(19 * k))
    y = int(H * 0.18)
    d.text((int(60 * k), y), title, font=f1, fill=(240, 240, 245))
    y += f1.size + int(30 * k)
    from cove.eval.video import _wrap

    for ln in lines:
        for i, sub in enumerate(_wrap(d, ln, f2, W - int(120 * k), 3)):
            d.text((int(60 * k) + (int(24 * k) if i else 0), y), sub, font=f2,
                   fill=(255, 205, 120) if ln.startswith("CHERRY") else (210, 214, 222))
            y += f2.size + int(8 * k)
        y += int(6 * k)
    d.text((int(60 * k), H - int(50 * k)), "COVE-Arbiter-4B demo · Isaac Lab sim · re-simulated for video, not an evaluation result",
           font=_font(int(14 * k)), fill=(140, 146, 158))
    return im


def _writer(path: Path):
    from cove.eval.video import VideoWriter

    return VideoWriter(path, FPS, "mp4")


def render_single(R: Rec, path: Path, title_s: float = 3.5, outro_s: float = 2.5,
                  t_range: tuple[int, int] | None = None) -> Path:
    w = _writer(path)
    size = R.frame(0).size
    w.add(title_card(size, R.spec.get("title", R.spec["name"]), label_lines(R)), repeat=int(title_s * FPS))
    a, b = t_range or (0, R.end)
    for t in [s for s in R.steps if a <= s <= b]:
        w.add(draw_overlay(R.frame(t), R, t))
    last = draw_overlay(R.frame(b), R, b, final=True)
    w.add(last, repeat=int(outro_s * FPS))
    return w.close()


def render_pair(A: Rec, B: Rec, path: Path, title: str, title_s: float = 4.5, outro_s: float = 3.0) -> Path:
    same = (A.r["seed"] == B.r["seed"] and A.r["task"] == B.r["task"] and
            json.dumps(A.r["trace"]["spec"].get("disturbances"), sort_keys=True) ==
            json.dumps(B.r["trace"]["spec"].get("disturbances"), sort_keys=True))
    w = _writer(path)
    PW, PH = 960, 540
    W, H = 2 * PW + 8, PH + 64
    lines = ["LEFT: " + A.method_label() + "   |   RIGHT: " + B.method_label(),
             f"seed {A.r['seed']} (validation)   task {A.r['task']}   " +
             ("same seed and disturbance schedule in both panels (checked)" if same else "WARNING: NOT the same episode"),
             "disturbance: " + (", ".join(f"{d['kind']} @ {d['step'] * CONTROL_DT:.1f} s" for d in A.dist) or "none")
             + "   (both panels are separate re-simulations, composed on one clock)",
             f"checkpoint (left): {A.r['checkpoint'] or '-'}",
             f"CHERRY-PICKED: {A.spec.get('selection', 'chosen for the demo')}",
             f"this run: left {A.outcome_text()}; right {B.outcome_text()}" +
             (f"   (logged val60: left success={A.r['logged']['success']}, right success={B.r['logged']['success']})"
              if A.r.get("logged") and B.r.get("logged") else "")]
    w.add(title_card((W, H), title, lines), repeat=int(title_s * FPS))
    T = max(A.end, B.end)
    steps = sorted(set(A.steps) | set(B.steps))
    for t in [s for s in steps if s <= T]:
        w.add(_pair_frame(A, B, t, PW, PH, W, H))
    w.add(_pair_frame(A, B, T + 1, PW, PH, W, H, final=True), repeat=int(outro_s * FPS))
    return w.close()


def _pair_frame(A, B, t, PW, PH, W, H, final=False):
    canvas = Image.new("RGB", (W, H), (12, 13, 16))
    d = ImageDraw.Draw(canvas)
    for i, R in enumerate((A, B)):
        tc = min(t, R.end)
        im = R.frame(tc).resize((PW, PH), Image.BILINEAR)
        im = draw_overlay(im, R, tc, compact=True, show_head=False, final=final or t > R.end)
        canvas.paste(im, (i * (PW + 8), 64))
        m = R.spec.get("method", "cove_arbiter")
        name = {"cove_arbiter": "COVE-Arbiter", "greedy_foresight": "greedy foresight (privileged)"}.get(m, m)
        d.text((i * (PW + 8) + 12, 14), name, font=_font(28, True), fill=(255, 255, 255))
        d.text((i * (PW + 8) + 12 + d.textlength(name, font=_font(28, True)) + 14, 22),
               f"seed {R.r['seed']}", font=_font(16), fill=(170, 175, 185))
    return canvas


# --------------------------------------------------------------------------
# Montage
# --------------------------------------------------------------------------
def render_montage(out: Path, plan: list[dict], path: Path) -> Path:
    """plan: [{"rec": name, "from_s": a, "to_s": b, "caption": "..."} | {"card": title, "lines": [...], "s": 3}]"""
    w = _writer(path)
    size = (1280, 720)
    for seg in plan:
        if "card" in seg:
            w.add(title_card(size, seg["card"], seg.get("lines", [])), repeat=int(seg.get("s", 3) * FPS))
            continue
        R = Rec(out / "recordings" / f"{seg['rec']}.pkl")
        a, b = int(seg.get("from_s", 0) / CONTROL_DT), int(min(seg.get("to_s", 1e9) / CONTROL_DT, R.end))
        cap = seg.get("caption", "")
        for t in [s for s in R.steps if a <= s <= b]:
            im = draw_overlay(R.frame(t).resize(size), R, t)
            if cap:
                dd = ImageDraw.Draw(im, "RGBA")
                f = _font(22, True)
                tw = dd.textlength(cap, font=f)
                dd.rectangle([(1280 - tw) / 2 - 14, 120, (1280 + tw) / 2 + 14, 156], fill=(20, 60, 120, 220))
                dd.text(((1280 - tw) / 2, 125), cap, font=f, fill=(255, 255, 255))
            w.add(im)
        if seg.get("final", True):
            w.add(draw_overlay(R.frame(b).resize(size), R, b, final=True), repeat=int(seg.get("outro_s", 1.2) * FPS))
    return w.close()


def auto_plan(out: Path) -> list[dict]:
    """Default ~60-90 s montage: one clean run, the five disturbance clips cut around the disturbance, the failure."""
    plan: list[dict] = [{"card": "COVE-Arbiter-4B: recovering from disturbances", "s": 4, "lines": [
        "Sonnet 5.5 planner (~1 Hz) -> COVE-Arbiter LoRA of d3-mini (8.3 Hz: continue / interrupt / escalate) -> skills",
        "Isaac Lab sim, Franka at a counter. Validation seeds only. Every clip below is CHERRY-PICKED;",
        "per-clip seed / method / checkpoint / selection rule: README.md next to the videos.",
        "Overview camera is for viewing only: the models see two head cameras + gripper width / hand position."]}]

    def have(n):
        return (out / "recordings" / f"{n}.pkl").exists()

    if have("clean_mug_on_plate"):
        R = Rec(out / "recordings" / "clean_mug_on_plate.pkl")
        plan.append({"rec": "clean_mug_on_plate", "from_s": 0.0, "to_s": R.end * CONTROL_DT, "caption": "clean run"})
    for k in ("push", "slip", "tip", "move_target", "ee_bump"):
        n = f"dist_{k}"
        if not have(n):
            continue
        R = Rec(out / "recordings" / f"{n}.pkl")
        d = R.dist[0]["step"] * CONTROL_DT if R.dist else 0.0
        end = R.end * CONTROL_DT
        plan.append({"rec": n, "from_s": max(0.0, d - 1.6), "to_s": min(end, d + 7.0),
                     "caption": f"{k.replace('_', ' ')} -> recovery"})
    if have("fail_tipped_mug"):
        R = Rec(out / "recordings" / "fail_tipped_mug.pkl")
        d = R.dist[0]["step"] * CONTROL_DT if R.dist else 0.0
        plan.append({"card": "An honest failure", "s": 2.5, "lines": [
            "Tipped mug: the skills cannot set it upright reliably; the Arbiter re-tries regrasp,",
            "the lack-of-progress trigger masks it and escalates, the planner re-plans, and the loop repeats."]})
        plan.append({"rec": "fail_tipped_mug", "from_s": max(0.0, d - 1.0), "to_s": d + 9.0,
                     "caption": "tipped mug -> regrasp loop (fails)"})
    return plan


# --------------------------------------------------------------------------
# Overview probe
# --------------------------------------------------------------------------
def probe(out: Path, seed: int = 1_000_000) -> Path:
    from . import overview

    extra = {k: v for k, v in overview.PRESETS.items()}
    overview.install(overview.DEFAULT_PRESET, 640, 360, extra=extra)
    from .engine import Engine

    eng = Engine("isaac", out=out / "_probe_env", planner="mock", realtime=False)
    eng.reset_scene(seed)
    ims = []
    for k in extra:
        a = overview.grab(eng.sim, [eng.slot], render=True, name=f"cam_ov_{k}")[0]
        im = Image.fromarray(a)
        ImageDraw.Draw(im).text((8, 8), k, font=_font(22, True), fill=(255, 0, 0))
        ims.append(im)
    W = 640 * 3
    sheet = Image.new("RGB", (W, 360 * ((len(ims) + 2) // 3)))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % 3) * 640, (i // 3) * 360))
    p = out / "overview_probe.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(p)
    print(f"[clips] wrote {p}")
    return p


# --------------------------------------------------------------------------
# README
# --------------------------------------------------------------------------
def write_readme(out: Path, specs: list[dict], extra: str = "") -> Path:
    rows = []
    pairs = _pairs(specs)
    seen = set()
    for s in specs:
        p = out / "recordings" / f"{s['name']}.pkl"
        if not p.exists():
            continue
        R = Rec(p)
        o = R.r["outcome"]
        lo = R.r.get("logged")
        file = f"{s['pair']}.mp4" if s.get("pair") else f"{s['name']}.mp4"
        if not (out / file).exists():
            file += " (not rendered)"
        dist = ", ".join(f"{d['kind']}@{d['step'] * CONTROL_DT:.1f}s" + (
            "" if d.get("recovered") is None else (" recovered" if d.get("recovered") else " not recovered"))
                         for d in R.dist) or "none"
        rows.append(f"| {file} | {s['name']} | {s.get('method', 'cove_arbiter')} | {R.r['seed']} | {R.r['task']} | "
                    f"{dist} | {R.outcome_text()} | {('success=' + str(lo['success'])) if lo else '-'} | "
                    f"{s.get('selection', '')} |")
    txt = f"""# COVE-Arbiter demo videos

Generated by `python -m cove.demo.clips` (branch `demo`) on the remote box, {time.strftime('%Y-%m-%d %H:%M')} UTC-ish.
Isaac Lab sim, third-person overview camera (added for the demo; the models never see it), 1280x720 h264 at
25 fps = real time (one frame every 2 control steps). Overlays: goal, planner stage (Sonnet 5.5 stage judge),
current skill, Arbiter decision, top-3 option scores, Arbiter heads (on_track / goal_reached / no_option with
thresholds), disturbance banners, ground-truth progress (labelled "not seen by the model"), and the Arbiter's own
left-eye input as an inset.

**Every clip is cherry-picked.** Seeds are VALIDATION seeds only (1,000,000+; never test seeds 2,000,000+).
Each clip is a fresh re-simulation for video (2-env Isaac instance, not the 13-env eval batch), so its outcome can
differ from the logged val60 run: both are listed. These videos are not evaluation results.

Settings (same as the round-two val60 runs, /workspace/r2a_val60.sh): checkpoint
`/workspace/runs/arbiter/lora_r16_r2a/final` served by `cove.eval.arbiter_server` (config
`configs/arbiter_v4b_eval_eager.yaml`, images + proprioception), planner `sonnet_stage` with
planner_latency_steps=65, switching done_keeps_current=true / escalate_on_argmax=false, render 512x512 head
cameras, lack-of-progress trigger K=3, M=10 (as in the r2a_lop_k3_m10 val60 run). Greedy foresight = the eval's
`greedy_foresight` (PRIVILEGED: branches the simulator state) through a branch server.

How seeds were chosen: from `/workspace/runs/eval/r2_val60/{{r2a_lop_k3_m10,greedy}}/traces` (per-episode
outcomes of the logged val60 runs). Clean runs reuse a val60 seed of each task family with the disturbance removed.

| file | clip | method | seed | task | disturbance (this run) | outcome (this run, ground truth) | logged val60 | selection |
|---|---|---|---|---|---|---|---|---|
""" + "\n".join(rows) + "\n" + extra
    p = out / "README.md"
    p.write_text(txt)
    return p


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _pairs(specs: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for s in specs:
        if s.get("pair"):
            out.setdefault(s["pair"], []).append(s)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("record", "render", "montage", "probe", "readme"))
    ap.add_argument("--backend", choices=("mock", "isaac"), default="mock")
    ap.add_argument("--spec", default=None)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--remote", default=None)
    ap.add_argument("--branch-remote", default=None)
    ap.add_argument("--checkpoint-label", default="")
    ap.add_argument("--only", default=None)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--budget-usd", type=float, default=3.0)
    ap.add_argument("--planner", default=None)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--readme-extra", default=None, help="markdown file appended to README.md")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "probe":
        probe(out)
        return 0
    if a.cmd == "montage":
        plan = auto_plan(out) if a.plan in (None, "auto") else json.loads(Path(a.plan).read_text())
        (out / "montage_plan.json").write_text(json.dumps(plan, indent=1))
        render_montage(out, plan, out / "montage.mp4")
        print(f"[clips] wrote {out / 'montage.mp4'}")
        return 0
    specs = json.loads(Path(a.spec).read_text()) if a.spec else []
    if a.cmd == "readme":
        print(write_readme(out, specs, Path(a.readme_extra).read_text() if a.readme_extra else ""))
        return 0
    only = set(a.only.split(",")) if a.only else None
    sel = [s for s in specs if only is None or s["name"] in only or (s.get("pair") in only)]
    if a.cmd == "record":
        if a.backend == "isaac":
            from . import overview

            overview.install(overview.DEFAULT_PRESET, 1280, 720)
        from .engine import Engine

        eng = Engine(a.backend, remote=a.remote, branch_remote=a.branch_remote, planner=a.planner,
                     out=out / "_engine", ledger_path=a.ledger, budget_usd=a.budget_usd, realtime=False, record=True,
                     checkpoint_label=a.checkpoint_label)
        for s in sel:
            try:
                record(eng, s, out)
            except Exception as e:  # keep going with the next clip
                import traceback

                traceback.print_exc()
                print(f"[clips] {s['name']} FAILED: {e!r}", flush=True)
            sys.stdout.flush()
        print(f"[clips] API spend (demo ledger): ${eng.spend():.4f}", flush=True)
    if a.no_render:
        return 0
    # render everything selected that has a recording
    done_pairs = set()
    for s in sel:
        p = out / "recordings" / f"{s['name']}.pkl"
        if not p.exists():
            continue
        if s.get("pair"):
            if s["pair"] in done_pairs:
                continue
            grp = [g for g in _pairs(specs)[s["pair"]] if (out / "recordings" / f"{g['name']}.pkl").exists()]
            if len(grp) == 2:
                A, B = (Rec(out / "recordings" / f"{g['name']}.pkl") for g in grp)
                if A.spec.get("method") != "cove_arbiter":
                    A, B = B, A
                v = render_pair(A, B, out / f"{s['pair']}.mp4", s.get("pair_title", f"Arbiter vs greedy foresight"))
                print(f"[clips] wrote {v}")
                done_pairs.add(s["pair"])
            continue
        v = render_single(Rec(p), out / f"{s['name']}.mp4")
        print(f"[clips] wrote {v}")
    return 0


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
