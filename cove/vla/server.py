"""Policy server for the VLA baselines (runs in /workspace/venv_vla) + the client the Isaac-side loop uses.

Protocol: ``multiprocessing.connection`` (same as cove.eval.arbiter_server). Request ``("act", [obs, ...])`` with obs =
{"images": {"head_left": HxWx3 uint8, "head_right": ...}, "state": (17,) float32, "instruction": str, "task": str};
reply ``(True, (chunks (n, H, 7) float32, compute_ms))``. ``("info", None)`` returns the policy description.

    /workspace/venv_vla/bin/python -m cove.vla.server --policy lerobot --checkpoint RUN/checkpoints/last/pretrained_model \
        --port 6301 [--state-mode full|ee|none] [--task-onehot]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing.connection import Client, Listener
from typing import Any, Sequence

import numpy as np

AUTH_ENV = "COVE_ARBITER_AUTHKEY"


def _authkey() -> bytes:
    return os.environ.get(AUTH_ENV, "cove-local").encode()


class RemotePolicy:
    privileged = False

    def __init__(self, address: str, timeout_s: float = 120.0):
        host, port = address.rsplit(":", 1)
        self.address, self.timeout_s, self._conn = (host, int(port)), timeout_s, None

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

    def call(self, op: str, arg: Any = None) -> Any:
        c = self._c()
        c.send((op, arg))
        ok, res = c.recv()
        if not ok:
            raise RuntimeError(f"policy server error: {res}")
        return res

    def act(self, obs: list[dict]) -> tuple[np.ndarray, float]:
        ch, ms = self.call("act", obs)
        return np.asarray(ch, np.float32), float(ms)

    def info(self) -> dict:
        return self.call("info")


class HoldPolicy:
    """Pipeline stand-in (tests / mock): zero motion, gripper open."""

    def __init__(self, horizon: int = 50):
        self.H = horizon

    def info(self):
        return {"policy": "hold", "horizon": self.H}

    def act(self, obs):
        ch = np.zeros((len(obs), self.H, 7), np.float32)
        ch[..., 6] = 1.0
        return ch, 0.0


def serve(policy: Any, port: int, host: str = "127.0.0.1") -> None:
    import threading

    lock = threading.Lock()
    ls = Listener((host, port), authkey=_authkey())
    print(f"[vla-server] listening on {host}:{port} {policy.info()}", flush=True)

    def handle(conn):
        try:
            while True:
                try:
                    op, arg = conn.recv()
                except EOFError:
                    return
                try:
                    with lock:
                        if op == "act":
                            t0 = time.perf_counter()
                            ch, _ = policy.act(arg)
                            # plain lists: the Isaac python has numpy 1.x, venv_vla numpy 2.x (pickles differ)
                            res = (np.asarray(ch, np.float32).tolist(), (time.perf_counter() - t0) * 1e3)
                        elif op == "info":
                            res = policy.info()
                        else:
                            raise ValueError(op)
                    conn.send((True, res))
                except Exception as ex:  # noqa: BLE001 - reported to the client
                    import traceback

                    traceback.print_exc()
                    conn.send((False, repr(ex)))
        finally:
            conn.close()

    while True:
        c = ls.accept()
        threading.Thread(target=handle, args=(c,), daemon=True).start()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="hold", choices=("hold", "lerobot"))
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--port", type=int, default=6301)
    ap.add_argument("--device", default="cuda")
    a, rest = ap.parse_known_args(argv)
    if a.policy == "hold":
        pol = HoldPolicy()
    else:
        from .lerobot_policy import LeRobotChunkPolicy

        pol = LeRobotChunkPolicy.from_args(a.checkpoint, a.device, rest)
    serve(pol, a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
