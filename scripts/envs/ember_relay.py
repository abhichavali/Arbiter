"""Local OpenRouter relay for the Layer-1 planner (boss 2026-12-02): the box reaches it through an SSH reverse tunnel
(ssh -R <port>:127.0.0.1:<port>), this process adds the OpenRouter key and forwards to OpenRouter. The key is read
from ~/.config/cove/openrouter.env INSIDE this process; it is never printed, logged, sent to the box or written.

Guards: only POST /chat/completions; the model is forced to meta/muse-ember; max_tokens capped; a job cap on the local
API ledger (runs/api_ledger.jsonl, OpenRouter rows) refuses requests once reached. Every call is ledgered locally
(tokens, USD, latency, purpose tag from the X-Cove-Tag header); no request/response content is logged.

    python scripts/envs/ember_relay.py --port 18777 [--cap_usd 7.0]
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ember_author import job_spend, load_key  # noqa: E402

UPSTREAM = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "meta/muse-ember"
PRICE = {"input": 0.10, "output": 0.50}  # USD / 1M tokens (configs/eval.yaml muse.price_usd_per_mtok)
LEDGER = Path(__file__).resolve().parents[2] / "runs" / "api_ledger.jsonl"
_lock = threading.Lock()


def main() -> int:
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18777)
    ap.add_argument("--cap_usd", type=float, default=7.0)
    ap.add_argument("--max_tokens", type=int, default=4000)
    a = ap.parse_args()
    load_key()
    key = os.environ.pop("OPENROUTER_API_KEY", None)
    if not key:
        raise SystemExit("no OpenRouter key in ~/.config/cove/openrouter.env")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):  # no request logging (paths/headers could carry content)
            pass

        def _send(self, code: int, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # noqa: N802
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self._send(404, b'{"error":"only /chat/completions"}')
            with _lock:
                spent = job_spend(LEDGER)
            if spent >= a.cap_usd:
                return self._send(429, json.dumps({"error": f"job cap {a.cap_usd} reached ({spent:.4f})"}).encode())
            n = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send(400, b'{"error":"bad json"}')
            body["model"] = MODEL
            body["max_tokens"] = min(int(body.get("max_tokens") or a.max_tokens), a.max_tokens)
            tag = str(self.headers.get("X-Cove-Tag", ""))[:80]
            req = urllib.request.Request(UPSTREAM, data=json.dumps(body).encode(), method="POST", headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json", "X-Title": "cove-arbiter planner"})
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    status, raw = r.status, r.read()
            except urllib.error.HTTPError as e:
                status, raw = e.code, e.read()
            except Exception as e:  # noqa: BLE001
                status, raw = 502, json.dumps({"error": type(e).__name__}).encode()
            lat = time.perf_counter() - t0
            try:
                d = json.loads(raw.decode() or "{}")
            except ValueError:
                d = {}
            u = d.get("usage") or {}
            it, ot = int(u.get("prompt_tokens", 0) or 0), int(u.get("completion_tokens", 0) or 0)
            usd = (it * PRICE["input"] + ot * PRICE["output"]) * 1e-6
            entry = {"provider": "openrouter", "model": MODEL, "purpose": "planner_relay", "tag": tag,
                     "input_tokens": it, "output_tokens": ot, "usd": usd, "latency_s": round(lat, 3),
                     "ok": status == 200 and "error" not in d, "status": status, "ts": time.time()}
            with _lock, open(LEDGER, "a") as fh:
                fh.write(json.dumps(entry) + "\n")
            self._send(status, raw if isinstance(raw, bytes) else bytes(raw))

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"ember relay on 127.0.0.1:{a.port} (cap ${a.cap_usd})", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
