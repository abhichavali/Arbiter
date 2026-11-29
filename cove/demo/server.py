"""Live demo web server (stdlib only). The simulator runs in the MAIN thread (Isaac/Kit); HTTP in threads.

    python -m cove.demo.server --backend isaac --port 8765 --remote 127.0.0.1:6095   # on the box
    ssh -p 16260 -L 8765:127.0.0.1:8765 root@89.221.67.169                         # then open localhost:8765
    python -m cove.demo.server --backend mock --port 8765                             # CPU plumbing check

Endpoints: GET / (page), /stream.mjpg (overview camera, MJPEG), /frame.jpg, /head.jpg (Arbiter's left-eye input),
/status (JSON); POST /api/parse {prompt}, /api/run {prompt | task, seed?}, /api/reset {seed}, /api/disturb
{kind, magnitude}, /api/stop, /api/pause, /api/speed {speed}.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .engine import DIST_KINDS, Engine

PAGE = Path(__file__).with_name("page.html")

# Validation seeds offered in the scene selector (val split: collect.seed_base.val = 1,000,000; never test seeds).
# Seeds 1000000-1000059 are the round-two val60 episodes; their task is that episode's task family.
VAL_TASKS = ("put_mug_in_bin", "stack_blocks", "mug_on_plate", "block_to_shelf")


def scene_choices(n: int = 24) -> list[dict[str, Any]]:
    out = []
    for i in range(n):
        seed = 1_000_000 + i
        # val60 "crossed" design: task = i mod 4 (see the val60 traces; checked when the list was made)
        out.append({"seed": seed, "task": VAL_TASKS[i % 4], "label": f"val seed {seed} ({VAL_TASKS[i % 4]} layout)"})
    return out


def make_handler(eng: Engine, args: argparse.Namespace):
    choices = scene_choices()
    pending: dict[str, dict] = {}

    def _remember(parsed: dict) -> str | None:
        if parsed.get("status") == "impossible":
            return None
        import uuid

        pid = uuid.uuid4().hex[:12]
        pending[pid] = parsed
        while len(pending) > 20:
            pending.pop(next(iter(pending)))
        return pid

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):  # quiet
            pass

        def _json(self, obj: Any, code: int = 200) -> None:
            b = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def _bytes(self, b: bytes, ctype: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def _body(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            try:
                return json.loads(self.rfile.read(min(n, 65536)).decode() or "{}")
            except ValueError:
                return {}

        def do_GET(self):
            p = self.path.split("?")[0]
            if p in ("/", "/index.html"):
                return self._bytes(PAGE.read_bytes(), "text/html; charset=utf-8")
            if p == "/status":
                s = eng.snapshot()
                s["choices"] = choices
                s["dist_kinds"] = list(DIST_KINDS)
                s["speed"] = eng.speed
                return self._json(s)
            if p == "/frame.jpg":
                return self._bytes(eng.frame or b"", "image/jpeg")
            if p == "/head.jpg":
                return self._bytes(eng.head or b"", "image/jpeg")
            if p == "/stream.mjpg":
                return self._stream()
            self.send_error(404)

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last = -1
            try:
                while True:
                    with eng.frame_cv:
                        eng.frame_cv.wait_for(lambda: eng.frame_id != last, timeout=2.0)
                        b, last = eng.frame, eng.frame_id
                    if not b:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                     str(len(b)).encode() + b"\r\n\r\n" + b + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def do_POST(self):
            p = self.path.split("?")[0]
            a = self._body()
            if p == "/api/parse":
                if eng.running:
                    return self._json({"ok": False, "error": "an episode is running: Stop first"}, 409)
                parsed = eng.resolve(str(a.get("prompt", "")))
                pid = _remember(parsed)
                return self._json({"ok": True, "parsed": parsed, "pending_id": pid})
            if p == "/api/run":
                if eng.running:
                    return self._json({"ok": False, "error": "an episode is already running (Stop first)"}, 409)
                if a.get("pending_id"):  # run a parse / reinterpretation already shown (no second API call)
                    parsed = pending.pop(str(a["pending_id"]), None)
                    if parsed is None:
                        return self._json({"ok": False, "error": "unknown or expired pending_id: parse again"}, 400)
                elif a.get("task"):
                    parsed = {"status": "trained" if a["task"] in VAL_TASKS else "outside", "task": a["task"],
                              "label": "chosen directly", "parser": "none"}
                else:
                    parsed = eng.resolve(str(a.get("prompt", "")))
                if parsed.get("status") == "impossible":
                    return self._json({"ok": False, "parsed": parsed, "error": parsed.get("explanation")})
                if parsed.get("reinterpreted") and a.get("ask_first") and not a.get("pending_id"):
                    return self._json({"ok": False, "needs_confirm": True, "pending_id": _remember(parsed),
                                       "parsed": parsed, "error": "reinterpretation needs confirmation"})
                seed = int(a.get("seed") or eng.seed or choices[0]["seed"])
                if not 1_000_000 <= seed < 2_000_000:
                    return self._json({"ok": False, "error": "validation seeds only (1000000-1999999)"}, 400)
                eng.cmds.put(("run", {"task": parsed["task"], "seed": seed, "parsed": parsed,
                                      "max_steps": a.get("max_steps")}))
                return self._json({"ok": True, "parsed": parsed})
            if p == "/api/reset":
                seed = int(a.get("seed") or eng.seed or choices[0]["seed"])
                if not 1_000_000 <= seed < 2_000_000:
                    return self._json({"ok": False, "error": "validation seeds only (1000000-1999999)"}, 400)
                if eng.running:
                    eng.abort.set()
                eng.cmds.put(("reset", {"seed": seed}))
                return self._json({"ok": True})
            if p == "/api/stop":
                eng.abort.set()
                eng.paused.clear()
                return self._json({"ok": True})
            if p == "/api/pause":
                if eng.paused.is_set():
                    eng.paused.clear()
                else:
                    eng.paused.set()
                return self._json({"ok": True, "paused": eng.paused.is_set()})
            if p == "/api/speed":
                eng.speed = float(min(4.0, max(0.1, float(a.get("speed", 1.0)))))
                return self._json({"ok": True, "speed": eng.speed})
            if p == "/api/disturb":
                return self._json(eng.inject(str(a.get("kind")), float(a.get("magnitude", 1.0))))
            self.send_error(404)

    return H


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("mock", "isaac"), default="mock")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--remote", default=None, help="Arbiter server host:port (isaac)")
    ap.add_argument("--checkpoint-label", default="", help="shown in the UI (the served checkpoint path)")
    ap.add_argument("--planner", default=None, help="sonnet_stage (isaac default) | mock")
    ap.add_argument("--parser", default=None, help="sonnet | rules (default: sonnet unless planner=mock)")
    ap.add_argument("--out", default="runs/demo/live")
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--budget-usd", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=1_000_000)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--overview", default=None, help="overview preset (cove.demo.overview.PRESETS)")
    ap.add_argument("--ov-size", default="1280x720")
    a = ap.parse_args(argv)
    if a.backend == "isaac":
        from . import overview

        w, h = (int(x) for x in a.ov_size.split("x"))
        overview.install(a.overview or overview.DEFAULT_PRESET, w, h)
    eng = Engine(a.backend, remote=a.remote, planner=a.planner, out=a.out, ledger_path=a.ledger,
                 budget_usd=a.budget_usd, speed=a.speed, parser=a.parser, checkpoint_label=a.checkpoint_label)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(eng, a))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[demo] serving http://{a.host}:{a.port}/  backend={a.backend} remote={a.remote}", flush=True)
    try:
        eng.serve(a.seed)
    except KeyboardInterrupt:
        pass
    srv.shutdown()
    return 0


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
