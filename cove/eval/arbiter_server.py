"""Serve a learned Arbiter from the Arbiter venv to the eval loop running in the Isaac env.

DECISIONS #14 keeps d3-mini (transformers 5.17, its own torch) and Isaac (torch 2.7) in separate
venvs, but the closed loop needs both. The server owns the model; the loop uses
:class:`RemoteArbiter` (same ``decide`` / ``decide_batch`` API) over a local
``multiprocessing.connection`` socket (pickled ArbiterInput / ArbiterOutput; both venvs install
this repo). ``latency_ms`` stays the server-side compute time (what the gate measures); the IPC
round trip is reported separately as ``ipc_ms``.

    # Arbiter venv
    $COVE_ARB_PY -m cove.eval.arbiter_server --model d3_lora --checkpoint RUN/final --port 6001
    # Isaac env: method spec {kind: arbiter, remote: "127.0.0.1:6001"}
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing.connection import Client, Listener
from typing import Any, Sequence

AUTH_ENV = "COVE_ARBITER_AUTHKEY"


def _authkey() -> bytes:
    return os.environ.get(AUTH_ENV, "cove-local").encode()


class RemoteArbiter:
    privileged = False

    def __init__(self, address: str, name: str = "remote_arbiter", timeout_s: float = 60.0):
        host, port = address.rsplit(":", 1)
        self.address = (host, int(port))
        self.name = name
        self._conn = None
        self.timeout_s = timeout_s
        self.latencies_ms: list[float] = []
        self.ipc_ms: list[float] = []

    def _c(self):
        if self._conn is None:
            t0 = time.time()
            while True:
                try:
                    self._conn = Client(self.address, authkey=_authkey())
                    break
                except ConnectionRefusedError:
                    if time.time() - t0 > self.timeout_s:
                        raise
                    time.sleep(0.5)
        return self._conn

    def decide_batch(self, xs: Sequence[Any]) -> list[Any]:
        t0 = time.perf_counter()
        c = self._c()
        c.send(("decide_batch", list(xs)))
        ok, res = c.recv()
        if not ok:
            raise RuntimeError(f"arbiter server error: {res}")
        res = [_unplain(o) for o in res]
        wall = (time.perf_counter() - t0) * 1e3
        comp = sum(o.latency_ms for o in res)
        self.latencies_ms.append(comp)
        self.ipc_ms.append(max(0.0, wall - comp))
        return res

    def decide(self, x: Any) -> Any:
        return self.decide_batch([x])[0]

    def latency_stats(self) -> dict[str, float]:
        import numpy as np

        a = np.asarray(self.latencies_ms[1:] or self.latencies_ms)
        b = np.asarray(self.ipc_ms[1:] or self.ipc_ms)
        if a.size == 0:
            return {}
        return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)), "n": int(a.size),
                "ipc_p50_ms": float(np.percentile(b, 50)), "ipc_p95_ms": float(np.percentile(b, 95))}

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.send(("close", None))
            except OSError:
                pass
            self._conn.close()
            self._conn = None


class ServerProcess:
    """``python -m cove.eval.arbiter_server`` as a child process (Arbiter venv ``py``), for code running in the
    Isaac env that must evaluate a freshly trained checkpoint (sweeps, COVE rounds). Context manager."""

    def __init__(self, py: str, model: str, port: int, checkpoint: str | None = None, config: str | None = None,
                 backend: str = "isaac", log_path: str | None = None, host: str = "127.0.0.1"):
        self.cmd = [py, "-m", "cove.eval.arbiter_server", "--model", model, "--port", str(port), "--backend", backend]
        if checkpoint:
            self.cmd += ["--checkpoint", str(checkpoint)]
        if config:
            self.cmd += ["--config", str(config)]
        self.address = f"{host}:{port}"
        self.log_path = log_path
        self.proc = None

    def start(self) -> "ServerProcess":
        import subprocess

        out = open(self.log_path, "a") if self.log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(self.cmd, stdout=out, stderr=subprocess.STDOUT)
        return self

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
        self.proc = None

    def __enter__(self) -> "ServerProcess":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()


def _plain(o: Any) -> Any:
    """ArbiterOutput -> pickle without numpy objects: the Arbiter venv runs numpy 2 (``numpy._core``) and the
    Isaac python numpy 1, which cannot unpickle numpy-2 arrays. Floats/lists only; RemoteArbiter rebuilds arrays."""
    import dataclasses

    import numpy as np

    d = dataclasses.asdict(o) if dataclasses.is_dataclass(o) else dict(o)
    d["q"] = [float(v) for v in np.asarray(d["q"]).reshape(-1)]
    for k in ("on_track", "goal_reached", "no_option", "latency_ms"):
        d[k] = float(d[k])
    d["params"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in (d.get("params") or {}).items()}
    return ("__arbiter_output__", d)


def _unplain(x: Any) -> Any:
    if isinstance(x, tuple) and len(x) == 2 and x[0] == "__arbiter_output__":
        import numpy as np

        from cove.core.types import ArbiterOutput

        d = dict(x[1])
        d["q"] = np.asarray(d["q"], dtype=np.float32)
        return ArbiterOutput(**d)
    return x


def serve(arbiter: Any, port: int, host: str = "127.0.0.1", max_clients: int | None = None) -> None:
    """One thread per client connection (several methods / experiments in one eval process each hold a
    connection; a serial accept loop deadlocked the second one). Model calls are serialized by a lock."""
    import threading

    lock = threading.Lock()

    def handle(conn) -> None:
        with conn:
            while True:
                try:
                    cmd, payload = conn.recv()
                except (EOFError, OSError):
                    break
                if cmd == "close":
                    break
                try:
                    res = []
                    mb = max(1, int(os.environ.get("COVE_ARBITER_MAX_BATCH", "1")))
                    with lock:  # chunks of mb prompts: one robot = one prompt per tick (latency as deployed);
                        for i in range(0, len(payload), mb):  # a 24-prompt batch OOMed next to Isaac
                            ch = payload[i:i + mb]
                            res += (arbiter.decide_batch(ch) if hasattr(arbiter, "decide_batch")
                                    else [arbiter.decide(x) for x in ch])
                    conn.send((True, [_plain(o) for o in res]))
                except Exception as e:  # keep serving; the client raises
                    conn.send((False, f"{type(e).__name__}: {e}"))

    with Listener((host, port), authkey=_authkey()) as lst:
        n = 0
        print(f"[arbiter_server] {getattr(arbiter, 'name', 'arbiter')} listening on {host}:{port}", flush=True)
        threads = []
        while max_clients is None or n < max_clients:
            conn = lst.accept()
            n += 1
            th = threading.Thread(target=handle, args=(conn,), daemon=True)
            th.start()
            threads.append(th)
        for th in threads:
            th.join()


def main(argv: Sequence[str] | None = None) -> int:
    from .experiments import REPO
    from .methods import BuildContext, build_vlm_arbiter

    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="d3_lora | zero_shot_d3 | cnn | siglip | tiny | d1_lora | zero_shot_d1 (d1: --config configs/d1/...)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--backend", default="isaac", help="mock => TinyArbiter stand-in")
    ap.add_argument("--port", type=int, default=6001)
    ap.add_argument("--config", default=None, help="arbiter yaml (default configs/arbiter.yaml; sweeps pass a variant)")
    a = ap.parse_args(argv)
    from cove.data.config import load_config

    cfg_path = a.config or (REPO / "configs" / "arbiter.yaml")
    arb_cfg = yaml.safe_load(open(cfg_path).read()) or {}
    bc = BuildContext(a.backend, None, load_config(), arb_cfg)  # type: ignore[arg-type]
    arb, _ = build_vlm_arbiter(a.model, {"checkpoint": a.checkpoint, "name": a.model}, bc)
    serve(arb, a.port)
    return 0


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
