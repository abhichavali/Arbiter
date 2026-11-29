"""CPU mock test of the live-demo plumbing (cove.demo): page, MJPEG stream, status, parse, run, disturbance, stop.
MockSim + TinyArbiter stand-in + MockPlanner: pipeline check only, not a result."""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

import pytest


def _get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())


def _wait(fn, timeout=60.0, every=0.1):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = fn()
        if v:
            return v
        time.sleep(every)
    raise AssertionError("timeout")


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    import argparse

    from cove.demo.engine import Engine
    from cove.demo.server import make_handler

    out = tmp_path_factory.mktemp("demo")
    eng = Engine("mock", out=out, realtime=True, speed=4.0)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(eng, argparse.Namespace()))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Thread(target=eng.serve, args=(1_000_000,), daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    _wait(lambda: eng.frame is not None)
    yield eng, base, out
    eng.cmds.put(("quit", {}))
    eng.abort.set()
    srv.shutdown()


def test_page_and_status(demo):
    eng, base, _ = demo
    st, ct, body = _get(base + "/")
    assert st == 200 and b"COVE-Arbiter live demo" in body
    s = json.loads(_get(base + "/status")[2])
    assert s["state"] == "idle" and s["seed"] == 1_000_000 and len(s["choices"]) >= 4
    assert {o["name"] for o in s["scene"]["objects"]} >= {"mug_0", "bin_0"}
    st, ct, body = _get(base + "/frame.jpg")
    assert ct == "image/jpeg" and body[:2] == b"\xff\xd8"


def test_parse_honesty(demo):
    _, base, _ = demo
    r = _post(base + "/api/parse", {"prompt": "put the mug in the bin"})
    assert r["parsed"]["status"] == "trained" and r["parsed"]["task"] == "put_mug_in_bin"
    r = _post(base + "/api/parse", {"prompt": "put the block in the bin"})
    assert r["parsed"]["status"] == "outside" and r["parsed"]["label"].startswith("outside trained tasks")
    r = _post(base + "/api/parse", {"prompt": "make me a coffee"})
    assert r["parsed"]["status"] == "impossible"
    r = _post(base + "/api/run", {"prompt": "make me a coffee"})
    assert r["ok"] is False
    r = _post(base + "/api/reset", {"seed": 2_000_001})  # test split refused
    assert r["ok"] is False


def test_run_stream_disturb_stop(demo):
    eng, base, out = demo
    r = _post(base + "/api/run", {"prompt": "put the mug in the bin"})
    assert r["ok"], r
    _wait(lambda: json.loads(_get(base + "/status")[2]).get("arbiter"))
    # MJPEG: read two parts
    with urllib.request.urlopen(base + "/stream.mjpg", timeout=10) as resp:
        assert resp.headers.get("Content-Type").startswith("multipart/x-mixed-replace")
        buf = b""
        while buf.count(b"--frame") < 2:
            buf += resp.read(4096)
    assert b"Content-Type: image/jpeg" in buf
    assert _post(base + "/api/run", {"prompt": "put the mug in the bin"})["ok"] is False  # busy
    assert _post(base + "/api/disturb", {"kind": "push", "magnitude": 1.0})["ok"]
    s = _wait(lambda: (lambda s: s if s.get("ground_truth", {}).get("disturbances") else None)(
        json.loads(_get(base + "/status")[2])), timeout=30)
    assert s["ground_truth"]["disturbances"][0]["kind"] == "push"
    a = s["arbiter"]
    assert {"action", "on_track", "goal_reached", "no_option", "top"} <= set(a)
    assert s["planner"]["goal"].startswith("Put the")
    _post(base + "/api/stop", {})
    _wait(lambda: not eng.running, timeout=30)
    s = json.loads(_get(base + "/status")[2])
    kinds = {e["kind"] for e in s["events"]}
    assert {"run", "inject", "disturbance", "stop"} <= kinds, kinds
    assert s["history"][-1]["aborted"] is True


def test_outside_task_runs(demo):
    eng, base, out = demo
    r = _post(base + "/api/run", {"prompt": "put the block in the bin", "max_steps": 60})
    assert r["ok"], r
    _wait(lambda: eng.history and eng.history[-1]["task"].startswith("demo__") and not eng.running, timeout=60)
    assert eng.history[-1]["aborted"] is False
    assert list((out / "live_traces").glob("*demo__block_0__in__bin_0*.jsonl"))
