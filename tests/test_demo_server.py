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
    r = _post(base + "/api/parse", {"prompt": "make me a coffee"})  # keyword rephraser: serve the mug
    assert r["parsed"]["reinterpreted"]["rephrased_prompt"].endswith("on the plate")
    r = _post(base + "/api/parse", {"prompt": "dance a jig"})
    assert r["parsed"]["status"] == "impossible"
    r = _post(base + "/api/run", {"prompt": "dance a jig"})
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


# --------------------------------------------------------------------------
# Reinterpretation of refused prompts (mocked LLM responses; no network)
# --------------------------------------------------------------------------
class _Resp:
    def __init__(self, text):
        self.content = [type("B", (), {"type": "text", "text": text})()]
        self.usage = {"input_tokens": 100, "output_tokens": 20}
        self.stop_reason = "end_turn"
        self.model = "claude-sonnet-5-5"


class FakeLLM:
    """Stands in for anthropic.Anthropic: scripted replies for the parser and the rephraser, every request kept."""

    def __init__(self):
        self.parse_q: list[dict] = []
        self.rephrase_q: list[dict] = []
        self.calls: list[tuple[str, str]] = []
        self.messages = self
        self.beta = type("Beta", (), {"messages": self})()

    def create(self, **kw):
        sys_txt = kw["system"][0]["text"]
        user = kw["messages"][0]["content"][0]["text"]
        kind = "rephrase" if "propose the CLOSEST request" in sys_txt else "parse"
        self.calls.append((kind, user))
        q = self.rephrase_q if kind == "rephrase" else self.parse_q
        return _Resp(json.dumps(q.pop(0)))

    def n(self, kind):
        return sum(1 for k, _ in self.calls if k == kind)


def _rp(prompt=None, lost="", conf=0.6, none=False, reason=""):
    return {"no_reasonable_guess": none, "rephrased_prompt": prompt or "", "rationale": "closest reading",
            "what_is_lost": lost, "confidence": conf, "reason": reason}


def _pg(obj="", dest="", ok=True, why="ok"):
    return {"expressible": ok, "obj": obj, "dest": dest, "explanation": why}


@pytest.fixture(scope="module")
def demo_llm(tmp_path_factory):
    import argparse

    from cove.demo.engine import Engine
    from cove.demo.server import make_handler

    out = tmp_path_factory.mktemp("demo_llm")
    eng = Engine("mock", out=out, realtime=True, speed=4.0)
    eng.parser = "sonnet"
    eng.llm_client = FakeLLM()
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


def _fresh(eng):
    eng.llm_client = FakeLLM()
    return eng.llm_client


def test_reinterpret_success_runs_with_label(demo_llm):
    eng, base, _ = demo_llm
    f = _fresh(eng)
    f.parse_q = [_pg(ok=False, why="pouring is not a skill"), _pg("mug_0", "plate_0")]
    mug = eng.desc["mug_0"]
    f.rephrase_q = [_rp(f"put the {mug} on the plate", lost="no liquid, no pouring skill", conf=0.55)]
    r = _post(base + "/api/run", {"prompt": "pour coffee into the mug", "max_steps": 60})
    assert r["ok"], r
    ri = r["parsed"]["reinterpreted"]
    assert r["parsed"]["task"] == "mug_on_plate" and ri["original_prompt"] == "pour coffee into the mug"
    assert ri["what_is_lost"] == "no liquid, no pouring skill" and ri["confidence"] == 0.55 and ri["calls"] == 1
    assert ri["why_not_expressible"] == "pouring is not a skill"
    assert len(ri["record"]["parses"]) == 2  # both parser outputs kept
    assert (f.n("parse"), f.n("rephrase")) == (2, 1)
    _wait(lambda: eng.history and eng.history[-1].get("reinterpreted") and not eng.running, timeout=60)
    s = json.loads(_get(base + "/status")[2])
    assert s["parsed"]["reinterpreted"]["rephrased_prompt"].endswith("on the plate")
    texts = [e["text"] for e in s["events"]]
    assert any(t.startswith("REINTERPRETED (best guess") for t in texts)
    end = [t for t in texts if "ground-truth scoring" in t][-1]
    assert "stand-in goal" in end.lower() and "original request was not done" in end
    assert not end.startswith("SUCCESS")
    page = _get(base + "/")[2]
    assert b"REINTERPRETED (best guess)" in page and b"ask before running a reinterpretation" in page


def test_no_reasonable_guess_refuses(demo_llm):
    eng, base, _ = demo_llm
    f = _fresh(eng)
    f.parse_q = [_pg(ok=False, why="no fridge in the scene")]
    f.rephrase_q = [_rp(none=True, reason="nothing in the scene relates to a fridge")]
    r = _post(base + "/api/run", {"prompt": "open the fridge"})
    assert r["ok"] is False and r["parsed"]["status"] == "impossible"
    assert "nothing in the scene relates" in r["parsed"]["explanation"]
    assert len(r["parsed"]["reinterpretation_failed"]["rephrases"]) == 1
    assert (f.n("parse"), f.n("rephrase")) == (1, 1)


def test_second_attempt_gets_feedback(demo_llm):
    eng, base, _ = demo_llm
    f = _fresh(eng)
    f.parse_q = [_pg(ok=False, why="cannot cook"), _pg(ok=False, why="the stove is not an object"),
                 _pg("block_0", "block_1")]
    f.rephrase_q = [_rp("put the pan on the stove"), _rp("stack the blocks", lost="no cooking")]
    r = _post(base + "/api/parse", {"prompt": "cook dinner"})
    p = r["parsed"]
    assert p["status"] != "impossible" and p["reinterpreted"]["calls"] == 2 and p["task"] == "stack_blocks"
    assert (f.n("parse"), f.n("rephrase")) == (3, 2)
    second = [u for k, u in f.calls if k == "rephrase"][1]
    assert "previous rephrasing was ALSO refused" in second and "put the pan on the stove" in second
    # parse-only shows it without running; running it by id makes no further API call
    assert not eng.running and r["pending_id"]
    r2 = _post(base + "/api/run", {"pending_id": r["pending_id"], "max_steps": 30})
    assert r2["ok"] and (f.n("parse"), f.n("rephrase")) == (3, 2)
    _wait(lambda: not eng.running and eng.history[-1]["task"] == "stack_blocks", timeout=60)


def test_cap_two_rephrase_calls(demo_llm):
    eng, base, _ = demo_llm
    f = _fresh(eng)
    f.parse_q = [_pg(ok=False, why="x")] * 3 + [_pg("mug_0", "bin_0")] * 5
    f.rephrase_q = [_rp("do a dance"), _rp("do another dance"), _rp("put the mug in the bin")]
    r = _post(base + "/api/run", {"prompt": "dance"})
    assert r["ok"] is False and r["parsed"]["status"] == "impossible"
    assert f.n("rephrase") == 2 and len(r["parsed"]["reinterpretation_failed"]["rephrases"]) == 2


def test_missing_object_is_rephrased_and_ask_first(demo_llm):
    eng, base, _ = demo_llm
    absent = [o for o, p in eng.present.items() if p is False]
    assert absent, "mock layout for seed 1000000 has an absent object"
    gone = absent[0]
    f = _fresh(eng)
    f.parse_q = [_pg(gone, "bin_0"), _pg("mug_0", "bin_0")]
    f.rephrase_q = [_rp(f"put the {eng.desc['mug_0']} in the bin", lost=f"the {eng.desc[gone]} is not here", conf=0.7)]
    r = _post(base + "/api/run", {"prompt": f"put the {eng.desc[gone]} in the bin", "ask_first": True})
    assert r["ok"] is False and r["needs_confirm"] and r["parsed"]["reinterpreted"]
    assert "not in this layout" in r["parsed"]["reinterpreted"]["why_not_expressible"]
    assert not eng.running
    r2 = _post(base + "/api/run", {"pending_id": r["pending_id"], "max_steps": 30})
    assert r2["ok"] and r2["parsed"]["task"] == "put_mug_in_bin"
    _wait(lambda: not eng.running and eng.history[-1].get("reinterpreted"), timeout=60)
    assert (f.n("parse"), f.n("rephrase")) == (2, 1)
