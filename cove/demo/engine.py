"""One warm simulator running the UNCHANGED closed loop (``cove.eval.loop.run_batch``) for the live demo and
the demo videos.

How it hooks in without editing the loop (in-process wrappers only, this process only):

- ``LiveSim`` is a ``SimBackend`` proxy: after every control step it (1) raises ``Aborted`` when the user
  pressed Stop / Reset / Run, (2) turns queued UI disturbances into ``DisturbanceEvent(at_step=next step)`` on the
  running episode (so the loop's own ``_fire_disturbances`` fires and books them, exactly like scheduled
  eval disturbances), (3) renders the overview camera every ``ov_every`` steps, (4) paces sim time to wall time
  (never catching up after a blocking planner call), (5) refreshes the status snapshot.
- ``cove.eval.loop._Env`` is replaced by a subclass that registers each episode's per-env state, so the status
  panel reads the loop's own records (ticks, option sets, stage-judge history, disturbances, lack-of-progress
  firings) instead of re-deriving them.
- ``cove.demo.goal.install_custom_tasks`` lets ``task_context`` accept ``demo__<obj>__<rel>__<dest>`` tasks
  (outside the trained families, best-effort).

The Arbiter / planner inputs are exactly the eval's (frames + text + proprioception; the loop guard stays on).
Privileged state is read here ONLY for the UI's "ground truth (not seen by the model)" readout and scoring.
"""
from __future__ import annotations

import dataclasses
import io
import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from cove.core.types import ARBITER_EVERY, CONTROL_DT, ESCALATE_SKILL, SAFE_SKILL, Disturbance

from . import goal as goalmod
from . import overview

DIST_KINDS = ("slip", "push", "tip", "move_target", "ee_bump")
IDLE_SEED = 10**9 + 7  # env slot 0 on Isaac idles (loop.run_episodes: slot-0 fall-through bug)


class Aborted(Exception):
    pass


# --------------------------------------------------------------------------
# Defaults = the round-two val60 launch (/workspace/r2a_val60.sh) + lack-of-progress K=3, M=10
# --------------------------------------------------------------------------
def demo_overrides(backend: str, remote: str | None, branch_remote: str | None = None,
                   planner: str = "sonnet_stage", lop: tuple[int, int] = (3, 10)) -> dict[str, Any]:
    over: dict[str, Any] = {
        "eval_split": "val", "planner": planner,
        "num_envs": 2 if backend == "isaac" else 1,
        "render_hw": [512, 512] if backend == "isaac" else [64, 64],
        "loop": {"planner_latency_steps": 65 if backend == "isaac" else 0, "lop_k": int(lop[0]),
                 "lop_m": int(lop[1])},
        "arbiter_overrides": {"switching": {"done_keeps_current": True, "escalate_on_argmax": False}},
        "methods": {"cove_arbiter": {"kind": "arbiter", "model": "d3_lora", "checkpoint": None}},
    }
    if remote:
        over["methods"]["cove_arbiter"]["remote"] = remote
    if branch_remote:
        over["branch_remote"] = branch_remote
    return over


def opt_label(skill: str, params: dict | None, desc: dict[str, str] | None = None) -> str:
    vals = []
    for k, v in sorted((params or {}).items()):
        if isinstance(v, str):
            vals.append(desc.get(v, v) if desc else v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            vals.append(f"{v:g}")
    return f"{skill}({', '.join(vals)})" if vals else skill


def jpeg(arr: np.ndarray, quality: int = 80) -> bytes:
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr[..., :3]).astype(np.uint8)).save(b, format="JPEG", quality=quality)
    return b.getvalue()


# --------------------------------------------------------------------------
# Stepping proxy
# --------------------------------------------------------------------------
class LiveSim:
    def __init__(self, sim: Any, eng: "Engine"):
        self._sim = sim
        self._eng = eng
        self.t = 0

    def __getattr__(self, k):
        if k.startswith("__") or k in ("_sim", "_eng"):
            raise AttributeError(k)
        return getattr(self._sim, k)

    def reset(self, seeds, env_ids=None):
        self._sim.reset(seeds, env_ids)
        if env_ids is None:
            self.t = 0
            self._eng._on_reset()

    def step(self, actions):
        t0 = time.perf_counter()
        self._sim.step(actions)
        t1 = time.perf_counter()
        self.t += 1
        self._eng._prof["step"] += t1 - t0
        self._eng._prof["between"] += t0 - self._eng._prof_last if self._eng._prof_last else 0.0
        self._eng._after_step(self.t)
        self._eng._prof["n"] += 1
        self._eng._prof_last = time.perf_counter()


class _Tap:
    """Arbiter proxy: forwards everything; keeps the last input/output for the status panel (read-only)."""

    def __init__(self, arb: Any, eng: "Engine", e: int):
        self._arb, self.x, self.out = arb, None, None
        eng.taps[e] = self

    def __getattr__(self, k):
        if k.startswith("__") or k == "_arb":
            raise AttributeError(k)
        return getattr(self._arb, k)

    def decide(self, x):
        out = self._arb.decide(x)
        self.x, self.out = x, out
        return out


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
class Engine:
    def __init__(self, backend: str = "mock", config: str = "configs/round2/eval_upright_trained.yaml",
                 remote: str | None = None, branch_remote: str | None = None, planner: str | None = None,
                 out: str | Path = "runs/demo", ledger_path: str | Path | None = None, budget_usd: float = 3.0,
                 ov_every: int = 2, speed: float = 1.0, realtime: bool = True, record: bool = False,
                 lop: tuple[int, int] = (3, 10), parser: str | None = None, checkpoint_label: str = "",
                 extra_overrides: dict | None = None, log: Callable[[str], None] = print):
        from cove.eval.experiments import deep_merge, load_eval_config, make_env
        from cove.planner import BudgetLedger
        from cove.planner.config import BudgetConfig

        self.backend = backend
        self.log = log
        planner = planner or ("sonnet_stage" if backend == "isaac" else "mock")
        self.planner_kind = planner
        self.parser = parser or ("sonnet" if planner != "mock" else "rules")
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        over = demo_overrides(backend, remote, branch_remote, planner, lop)
        if extra_overrides:
            over = deep_merge(over, extra_overrides)
        self.cfg = load_eval_config(config, False, over)
        self.ledger = BudgetLedger(BudgetConfig(budget_usd=float(budget_usd), warn_fraction=0.75,
                                                ledger_path=Path(ledger_path or self.out / "api_ledger.jsonl")))
        goalmod.install_custom_tasks()
        self._install_env_registry()
        if backend == "isaac" and not overview.installed():
            overview.install()
        self.env = make_env(self.cfg, backend, self.out / "_env", log=lambda s: None)
        self.env.bc.ledger = self.ledger
        self.checkpoint_label = checkpoint_label
        self.ov_every, self.speed, self.realtime, self.record = int(ov_every), float(speed), bool(realtime), bool(record)
        self.lc = self.env.loop_cfg()
        self.sim = LiveSim(self.env.sim, self)
        self._methods: dict[str, Any] = {}
        # shared state (HTTP threads read under the lock)
        self.lock = threading.Lock()
        self.frame_cv = threading.Condition()
        self.frame: bytes | None = None
        self.frame_id = 0
        self.head: bytes | None = None
        self.status: dict[str, Any] = {"state": "starting"}
        self.events: list[dict[str, Any]] = []
        self.cmds: "queue.Queue[tuple[str, dict]]" = queue.Queue()
        self.dist_q: "queue.Queue[dict]" = queue.Queue()
        self.abort = threading.Event()
        self.paused = threading.Event()
        self.running = False
        self.live: list[Any] = []  # _Env objects registered by the patched loop (this episode)
        self.taps: dict[int, Any] = {}  # env index -> _Tap (last ArbiterInput / ArbiterOutput, UI only)
        self.slot = 1 if backend == "isaac" else 0
        self.seed: int | None = None
        self.desc: dict[str, str] = {}
        self.present: dict[str, bool] = {}
        self.task: str | None = None
        self.parsed: dict[str, Any] | None = None
        self.method_name = "cove_arbiter"
        self._next = 0.0
        self._prof = {"step": 0.0, "between": 0.0, "overview": 0.0, "n": 0}
        self._prof_last = 0.0
        self._seen = {"ticks": 0, "osets": 0, "dist": 0, "judge": 0}
        self.rec_frames: list[tuple[int, bytes]] = []
        self.rec_status: list[tuple[int, dict]] = []
        self.rec_head: list[tuple[int, bytes]] = []
        self.overlay = True
        self.n_runs = 0
        self.history: list[dict[str, Any]] = []
        self.llm_client: Any = None  # tests: fake Anthropic client; None = real client from the environment key

    # ---------------------------------------------------------------- patches
    def _install_env_registry(self) -> None:
        import cove.eval.loop as lp

        base = getattr(lp, "_cove_demo_base_env", None) or lp._Env
        lp._cove_demo_base_env = base
        eng = self

        @dataclasses.dataclass
        class _LiveEnv(base):  # type: ignore[misc, valid-type]
            def __post_init__(self):
                eng.live.append(self)

        lp._Env = _LiveEnv

    # ---------------------------------------------------------------- helpers
    def cur_env(self) -> Any:
        return self.live[self.slot] if len(self.live) > self.slot else None

    def method(self, name: str) -> Any:
        if name not in self._methods:
            from cove.eval.methods import build_method, method_available

            spec = dict(self.env.cfg["methods"][name])
            ok, note = method_available(spec, self.backend)
            if not ok:
                raise RuntimeError(f"method {name} not available: {note}")
            m = build_method(name, spec, self.env.bc, self.lc)
            orig = m.make_arbiter
            self._methods[name] = dataclasses.replace(m, make_arbiter=lambda e, ep: _Tap(orig(e, ep), self, e))
        return self._methods[name]

    def spend(self) -> float:
        try:
            self.ledger._sync()
            return float(self.ledger._spent)
        except Exception:
            return float("nan")

    def _seeds(self, seed: int) -> list[int]:
        return [IDLE_SEED, int(seed)] if self.backend == "isaac" else [int(seed)]

    # ---------------------------------------------------------------- scene
    def reset_scene(self, seed: int) -> dict[str, Any]:
        """Reset to a validation seed's layout (same layout the episode will start from) and show it."""
        from cove.data.backends import descriptions

        self.sim.reset(self._seeds(seed))
        self.seed = int(seed)
        self.desc = descriptions(self.sim, self.slot)
        st = self.env.sim.state()  # PRIVILEGED: UI ground-truth readout only (object presence)
        tz = self.env.sim.scene_info().table_z
        self.present = {o.name: bool(st.obj_pos[self.slot, k, 2] > tz - 0.5)
                        for k, o in enumerate(self.env.sim.scene_info().objects)}
        self._publish_frame(force_render=True)
        with self.lock:
            self.status = {**self.status, "state": "idle", "seed": self.seed, "scene": self.scene_dict(),
                           "t": 0.0, "episode": None}
        return self.scene_dict()

    def scene_dict(self) -> dict[str, Any]:
        objs = []
        for o in self.env.sim.scene_info().objects:
            objs.append({"name": o.name, "description": self.desc.get(o.name, o.category), "category": o.category,
                         "graspable": bool(o.graspable and not o.static), "present": self.present.get(o.name)})
        return {"seed": self.seed, "objects": objs}

    def resolve(self, prompt: str) -> dict[str, Any]:
        """parse -> if refused: up to ``goal.MAX_REPHRASE_CALLS`` reinterpretation calls (each rephrased prompt goes
        through the normal parser; a refused rephrasing is fed back once) -> the parse to run, or the refusal.
        A successful reinterpretation carries ``reinterpreted`` (shown as REINTERPRETED (best guess) in the UI)."""
        first = self.parse(prompt)
        if first["status"] != "impossible":
            return first
        rec: dict[str, Any] = {"original": prompt, "reason": first.get("explanation", ""), "parses": [first],
                               "rephrases": []}
        reason, feedback = first.get("explanation", ""), None
        for _ in range(goalmod.MAX_REPHRASE_CALLS):
            r = goalmod.rephrase(prompt, reason, self.env.sim.scene_info(), self.desc, self.parser, self.ledger,
                                 feedback, self.llm_client)
            rec["rephrases"].append(r.as_dict())
            if not r.ok:
                break
            p2 = self.parse(r.rephrased_prompt)
            rec["parses"].append(p2)
            if p2["status"] != "impossible":
                out = dict(p2)
                out["reinterpreted"] = {
                    "original_prompt": prompt, "why_not_expressible": first.get("explanation", ""),
                    "rephrased_prompt": r.rephrased_prompt, "rephrased_goal": p2.get("goal_text", ""),
                    "rationale": r.rationale, "what_is_lost": r.what_is_lost, "confidence": r.confidence,
                    "source": r.source, "calls": len(rec["rephrases"]), "record": rec}
                self._ev("reinterpret", f"REINTERPRETED (best guess, confidence {r.confidence:.2f}): "
                         f"{prompt!r} -> {r.rephrased_prompt!r}; lost: {r.what_is_lost}")
                return out
            feedback = f"{r.rephrased_prompt!r} was refused: {p2.get('explanation', '')}"
        out = dict(first)
        out["reinterpretation_failed"] = rec
        last = rec["rephrases"][-1] if rec["rephrases"] else {}
        why = last.get("reason") or last.get("error") or (feedback or "")
        out["explanation"] = (first.get("explanation", "") + (f" | no reinterpretation: {why}" if why else ""))
        self._ev("refuse", f"refused {prompt!r} after {len(rec['rephrases'])} reinterpretation attempt(s): {why}")
        return out

    def parse(self, prompt: str) -> dict[str, Any]:
        p = goalmod.parse(prompt, self.env.sim.scene_info(), self.desc, self.parser, self.ledger, self.llm_client)
        d = p.as_dict()
        if p.status != "impossible":
            missing = [o for o in (p.obj, p.dest) if o and self.present.get(o) is False]
            if missing:
                d.update(status="impossible", task=None, label="object not in this layout",
                         explanation=(f"{', '.join(self.desc.get(m, m) for m in missing)} is not in this layout "
                                      "(UI check against ground truth, not seen by the model). Pick another scene."))
        if d["status"] != "impossible":
            try:
                from cove.data.tasks import task_context
                from cove.envs.scenes import fill

                ctx = task_context(self.env.data_cfg, d["task"], self.env.sim.scene_info().scene)
                ft = ctx.task.format(self.desc)
                d["subgoals"] = [s.text for s in ft.subgoals]
                d["plan"] = [opt_label(s, p_, self.desc) for s, p_ in ctx.plan]
                d["recovery"] = [opt_label(s, p_, self.desc) for s, p_ in ctx.recovery]
                d["goal_text"] = ft.goal
            except Exception as e:  # pragma: no cover
                d.update(status="impossible", explanation=f"task build failed: {e!r}")
        return d

    # ---------------------------------------------------------------- run
    def run(self, task: str, seed: int, method: str = "cove_arbiter", disturbances: Sequence[Any] = (),
            episode_id: str | None = None, max_steps: int | None = None, parsed: dict | None = None) -> Any:
        from cove.eval.loop import EvalEpisode, run_batch

        self.abort.clear()
        self.n_runs += 1
        eid = episode_id or f"demo-{int(seed):08d}-{task}-{self.n_runs:03d}"
        ep = EvalEpisode(eid, int(seed), task, "demo", tuple(disturbances))
        m = self.method(method)
        lc = self.lc if max_steps is None else dataclasses.replace(self.lc, max_steps=int(max_steps))
        self.live = []
        self.taps = {}
        self.task, self.method_name, self.seed, self.parsed = task, method, int(seed), parsed
        self.events, self._seen = [], {"ticks": 0, "osets": 0, "dist": 0, "judge": 0}
        self.rec_frames, self.rec_status, self.rec_head = [], [], []
        while not self.dist_q.empty():
            self.dist_q.get_nowait()
        ri = (parsed or {}).get("reinterpreted")
        if ri:
            self._ev("reinterpret", f"REINTERPRETED (best guess, confidence {ri['confidence']:.2f}): "
                     f"{ri['original_prompt']!r} -> {ri['rephrased_prompt']!r}; lost: {ri['what_is_lost']}; "
                     "success below = stand-in goal only")
        self._ev("run", f"{method} on {task} (seed {seed})" + (" [REINTERPRETED stand-in goal]" if ri else ""))
        self.running = True
        self._next = time.perf_counter()
        self._prof = {"step": 0.0, "between": 0.0, "overview": 0.0, "n": 0}
        self._prof_last = 0.0
        usd0 = self.spend()
        res, aborted = None, False
        try:
            eps = [None, ep] if self.backend == "isaac" else [ep]
            res = run_batch(self.sim, self.env.library, eps, m, lc, self.env.data_cfg)[0]
        except Aborted:
            aborted = True
            self._ev("stop", "episode stopped by the user")
        finally:
            self.running = False
        self._refresh_status(self.sim.t, final=True, aborted=aborted)
        rec = {"episode_id": eid, "task": task, "seed": int(seed), "method": method, "aborted": aborted,
               "usd": self.spend() - usd0}
        if res is not None:
            from cove.core.io import to_jsonable

            o = res.outcome
            rec.update(success=o["success"], time_s=o["time_to_completion_s"], steps=o["steps"],
                       disturbances=[{k: d.get(k) for k in ("kind", "step", "recovered", "time_to_recover_s")}
                                     for d in o["disturbances"]])
            stand_in = bool((parsed or {}).get("reinterpreted"))
            if stand_in:
                rec["reinterpreted"] = (parsed or {})["reinterpreted"]
                msg = ("STAND-IN GOAL REACHED" if o["success"] else "stand-in goal not reached") + \
                    " (reinterpreted request; the original request was not done)"
            else:
                msg = "SUCCESS" if o["success"] else "no success"
            self._ev("end", msg + f" at t={o['steps'] * CONTROL_DT:.1f} s (ground-truth scoring)")
            live_dir = self.out / "live_traces"
            live_dir.mkdir(parents=True, exist_ok=True)
            with open(live_dir / f"{eid}.jsonl", "w") as f:
                f.write(json.dumps(to_jsonable({"outcome": o, "trace": res.trace, "parsed": parsed,
                                                "checkpoint": self.checkpoint_label})) + "\n")
        self.history.append(rec)
        return res

    def inject(self, kind: str, magnitude: float = 1.0) -> dict[str, Any]:
        if kind not in DIST_KINDS:
            return {"ok": False, "error": f"unknown disturbance {kind}"}
        if not self.running:
            return {"ok": False, "error": "no episode running"}
        self.dist_q.put({"kind": kind, "magnitude": float(magnitude)})
        return {"ok": True}

    def _targets(self) -> tuple[str | None, str | None]:
        from cove.data.tasks import task_context

        ctx = task_context(self.env.data_cfg, self.task, self.env.sim.scene_info().scene)
        obj = dest = None
        for _, p in ctx.plan:
            obj = obj or p.get("obj")
            dest = dest or p.get("dest") or p.get("base")
        return obj, dest

    # ---------------------------------------------------------------- per-step hook
    def _on_reset(self) -> None:
        self._next = time.perf_counter()

    def _after_step(self, t: int) -> None:
        if self.abort.is_set():
            raise Aborted()
        while self.paused.is_set() and not self.abort.is_set():
            time.sleep(0.05)
            self._next = time.perf_counter()
        env = self.cur_env()
        while env is not None and not self.dist_q.empty():
            from cove.eval.loop import DisturbanceEvent

            d = self.dist_q.get_nowait()
            obj, dest = self._targets()
            tgt = {"slip": obj, "push": obj, "tip": obj, "move_target": dest, "ee_bump": None}[d["kind"]]
            env.events.append(DisturbanceEvent(Disturbance(d["kind"], tgt, d["magnitude"]), at_step=t))
            self._ev("inject", f"UI disturbance {d['kind']} on {self.desc.get(tgt, tgt) if tgt else 'arm'} "
                     f"(magnitude {d['magnitude']:.1f})" + (" -- slip only acts while the object is held"
                                                            if d["kind"] == "slip" else ""))
        if t % self.ov_every == 0:
            t0 = time.perf_counter()
            self._publish_frame(t=t)
            self._prof["overview"] += time.perf_counter() - t0
        if t % ARBITER_EVERY == 1 or t == 1:  # right after the tick at t-1 was decided and applied
            self._refresh_status(t)
        if self.realtime:
            now = time.perf_counter()
            if self._next > now:
                time.sleep(self._next - now)
            self._next = max(self._next, now) + CONTROL_DT / max(self.speed, 1e-3)

    # ---------------------------------------------------------------- frames
    def _publish_frame(self, t: int | None = None, force_render: bool = True) -> None:
        img = overview.grab(self.sim, [self.slot], render=force_render)[0]
        if self.overlay and not self.record:
            img = self._overlay(img, t)
        b = jpeg(img, 82)
        with self.frame_cv:
            self.frame = b
            self.frame_id += 1
            self.frame_cv.notify_all()
        if self.record and t is not None:
            self.rec_frames.append((t, b))

    def _overlay(self, img: np.ndarray, t: int | None) -> np.ndarray:
        from PIL import Image, ImageDraw

        from cove.eval.video import font

        im = Image.fromarray(img)
        d = ImageDraw.Draw(im, "RGBA")
        s = self.status
        W = im.size[0]
        fs = font(max(12, W // 70), True)
        txt = f"sim t={((t if t is not None else 0) * CONTROL_DT):5.2f} s"
        if s.get("arbiter"):
            a = s["arbiter"]
            txt += f"   skill: {a.get('running') or '-'}   Arbiter: {a.get('action', '-')}"
        d.rectangle([0, 0, W, fs.size + 10], fill=(0, 0, 0, 140))
        d.text((8, 4), txt, font=fs, fill=(255, 255, 255, 255))
        return np.asarray(im)

    # ---------------------------------------------------------------- status
    def _ev(self, kind: str, text: str, t: int | None = None) -> None:
        e = {"kind": kind, "text": text, "t": round((t if t is not None else self.sim.t) * CONTROL_DT, 2),
             "wall": time.strftime("%H:%M:%S")}
        with self.lock:
            self.events.append(e)
            if len(self.events) > 600:
                self.events = self.events[-300:]

    def _refresh_status(self, t: int, final: bool = False, aborted: bool = False) -> None:
        n0 = len(self.events)
        self._refresh_status_inner(t, final, aborted)
        with self.lock:  # events found in one refresh: in sim-time order
            if len(self.events) > n0:
                tail = sorted(self.events[n0:], key=lambda e: e["t"])
                self.events = self.events[:n0] + tail

    def _refresh_status_inner(self, t: int, final: bool = False, aborted: bool = False) -> None:
        env = self.cur_env()
        st: dict[str, Any] = {"state": "running" if self.running else ("stopped" if aborted else "idle"),
                              "t": round(t * CONTROL_DT, 2), "seed": self.seed, "task": self.task,
                              "method": self.method_name, "backend": self.backend, "planner": self.planner_kind,
                              "checkpoint": self.checkpoint_label, "parsed": self.parsed,
                              "usd_total": round(self.spend(), 4), "paused": self.paused.is_set(),
                              "loop": {"arbiter_hz": round(1 / (self.lc.arbiter_every * CONTROL_DT), 2),
                                       "lop_k": self.lc.lop_k, "lop_m": self.lc.lop_m,
                                       "planner_period_s": self.lc.planner_period_steps * CONTROL_DT,
                                       "planner_latency_s": self.lc.planner_latency_steps * CONTROL_DT},
                              "scene": self.scene_dict() if self.seed is not None else None,
                              "perf_ms_per_step": {k: round(1e3 * v / max(1, self._prof["n"]), 1)
                                                   for k, v in self._prof.items() if k != "n"}}
        if env is None:
            with self.lock:
                self.status = st
            return
        desc = self.desc
        os_ = env.planner.current
        pm = os_.planner_meta or {}
        judge = getattr(env.planner.p, "history", None) or []
        st["planner"] = {"goal": env.goal, "subgoals": env.subgoals, "subgoal": os_.subgoal,
                         "stage": pm.get("stage_judged", pm.get("stage")), "version": env.planner.version,
                         "calls": env.planner.calls, "usd": round(env.planner.usd, 4),
                         "n_options": len(os_.options), "judge": judge[-5:],
                         "pending": env.planner.pending is not None}
        tick = env.ticks[-1] if env.ticks else None
        tap = self.taps.get(self.slot)
        by_id = {o.id: o for o in os_.options}
        if tap is not None and tap.x is not None:
            by_id.update({o.id: o for o in tap.x.options})
        if tick is not None:
            top = []
            if tap is not None and tap.x is not None and tap.out is not None:
                opts = list(tap.x.options)  # exactly what the Arbiter scored (after any lack-of-progress mask)
                q = np.asarray(tap.out.q, float)
                if len(q) == len(opts):
                    for i in np.argsort(-q)[:6]:
                        o = opts[int(i)]
                        top.append({"label": opt_label(o.skill, o.params, desc), "kind": o.kind, "q": float(q[int(i)]),
                                    "running": o.id == tick.get("cur"),
                                    "chosen": o.id == tick.get("o") and tick["a"] == "interrupt"})
            sw = self.lc.switch
            st["arbiter"] = {"action": tick["a"], "why": tick.get("why", ""), "ms": tick.get("ms"),
                             "on_track": tick["ot"], "goal_reached": tick["gr"], "no_option": tick["no"],
                             "thresholds": {"on_track": sw.on_track_threshold, "goal_reached": sw.goal_threshold,
                                            "no_option": sw.no_option_threshold},
                             "top": top, "tick_t": round(tick["t"] * CONTROL_DT, 2),
                             "running": opt_label(env.running.skill, env.running.params, desc) if env.running else None,
                             "pending": opt_label(env.pending[1].skill, env.pending[1].params, desc) if env.pending else None,
                             "n_escalations": env.n_escalate, "n_switches": env.n_switch,
                             "lop_fired": dict(env.lop_fired),
                             "lop_masked": {k: v for k, v in env.lop_mask.items()
                                            if t // self.lc.arbiter_every < v}}
        # ground truth (PRIVILEGED, UI only, never an input)
        st["ground_truth"] = {"progress": round(float(env.level), 3), "success": env.success_step is not None,
                              "success_t": None if env.success_step is None else round(env.success_step * CONTROL_DT, 2),
                              "tipped": dict(env.tipped),
                              "disturbances": [{k: d.get(k) for k in ("kind", "target", "step", "recovered",
                                                                      "level_before", "level_after")}
                                               for d in env.disturb]}
        # events since the last refresh
        for k in env.ticks[self._seen["ticks"]:]:
            if k["a"] == "interrupt":
                o = by_id.get(k.get("o"))
                self._ev("switch", "Arbiter: interrupt -> " + (opt_label(o.skill, o.params, desc) if o else str(k.get("o"))),
                         k["t"])
            elif k["a"] == "escalate":
                self._ev("escalate", "Arbiter: escalate -> retreat_and_hold + planner refresh" +
                         (f" ({k['why']})" if k.get("why") else ""), k["t"])
            elif k["a"] == "done":
                self._ev("done", "Arbiter: goal_reached -> subgoal done, planner refresh", k["t"])
            if "lop" in k:
                lp_ = k["lop"]
                self._ev("lop", f"lack-of-progress: {lp_['skill']} {lp_['action']}"
                         + (f" until tick {lp_.get('until_tick')}" if lp_.get("until_tick") else ""), k["t"])
        self._seen["ticks"] = len(env.ticks)
        for o in env.option_sets[self._seen["osets"]:]:
            p = o.get("planner") or {}
            self._ev("plan", f"planner v{o['version']} ({p.get('reason') or '?'}): stage {p.get('stage')} -> "
                     f"'{o['subgoal']}', {len(o['options'])} options", o["step"])
        self._seen["osets"] = len(env.option_sets)
        for d in env.disturb[self._seen["dist"]:]:
            self._ev("disturbance", f"DISTURBANCE {d['kind']} {self.desc.get(d.get('target'), d.get('target')) or ''}"
                     f" (progress {d['level_before']:.2f} -> {d['level_after']:.2f}, ground truth)", d["step"])
        self._seen["dist"] = len(env.disturb)
        for j in judge[self._seen["judge"]:]:
            self._ev("judge", f"Sonnet stage judge: stage {j.get('stage')} ({j.get('conf') or '?'}, "
                     f"{j.get('latency_s', 0):.1f} s, reason {j.get('reason')})", j.get("step"))
        self._seen["judge"] = len(judge)
        if final and env.success_step is not None:
            st["state"] = "stand-in goal reached" if (self.parsed or {}).get("reinterpreted") else "success"
        elif final and not aborted:
            st["state"] = "ended"
        if env.frames:
            f = env.frames[-1]
            self.head = jpeg(np.asarray(f.head_left)[0], 80)
            if self.record:
                self.rec_head.append((t, self.head))
        with self.lock:
            self.status = st
        if self.record:
            self.rec_status.append((t, json.loads(json.dumps(st, default=str))))

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {**self.status, "events": list(self.events[-60:]), "history": self.history[-10:],
                    "running": self.running}

    # ---------------------------------------------------------------- command loop (MAIN thread: Isaac)
    def serve(self, first_seed: int) -> None:
        self.reset_scene(first_seed)
        while True:
            try:
                cmd, a = self.cmds.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if cmd == "quit":
                    return
                if cmd == "reset":
                    self.reset_scene(int(a["seed"]))
                elif cmd == "run":
                    self.run(a["task"], int(a.get("seed", self.seed)), a.get("method", "cove_arbiter"),
                             parsed=a.get("parsed"), max_steps=a.get("max_steps"))
            except Exception as e:  # keep the warm process alive
                import traceback

                traceback.print_exc()
                self._ev("error", f"{cmd} failed: {e!r}")
                self.running = False
