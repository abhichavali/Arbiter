"""Serve live counterfactual branching (``Foresight``) from a SEPARATE camera-less Isaac process.

Kit allows one ``IsaacSim`` per process, but the closed loop needs a camera sim (episodes) AND a large
branch sim (greedy foresight, oracle, error decomposition). The eval process therefore sends live
snapshots (+ perception state) to this server, which restores them into its own ``cameras=False`` sim
with ``branch_envs`` envs and returns ``BranchResult`` lists (pickled over ``multiprocessing.connection``).
Snapshots restore across processes exactly like the data engine's (DECISIONS #27: <= 3 mm on contact).

    $COVE_PY -m cove.eval.branch_server --port 6100 --num-envs 512 [--level mid] [--noisy-skills]
    # eval: --set branch_remote=127.0.0.1:6100

``RemoteForesight`` has the ``Foresight`` API (evaluate, evaluate_many, scores, stats); scores are computed
locally from the label config, so they are bit-identical to the local Foresight.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from multiprocessing.connection import Client, Listener
from typing import Any, Sequence

import numpy as np

from cove.core.types import ESCALATE_SKILL, BranchResult

from .arbiter_server import _authkey
from .foresight import ForesightConfig, ForesightStats


def _fc_key(fc: ForesightConfig) -> str:
    return json.dumps(dataclasses.asdict(fc), sort_keys=True)


class RemoteForesight:
    privileged = True

    def __init__(self, address: str, data_cfg: Any, cfg: ForesightConfig | None = None, timeout_s: float = 600.0):
        host, port = address.rsplit(":", 1)
        self.address = (host, int(port))
        self.cfg = cfg or ForesightConfig()
        self.data_cfg = data_cfg
        self.timeout_s = timeout_s
        self.stats = ForesightStats()
        self._conn = None

    def _c(self):
        if self._conn is None:
            t0 = time.time()
            while True:
                try:
                    self._conn = Client(self.address, authkey=_authkey())
                    break
                except (ConnectionRefusedError, FileNotFoundError):
                    if time.time() - t0 > self.timeout_s:
                        raise
                    time.sleep(1.0)
        return self._conn

    def evaluate_many(self, requests: Sequence[tuple]) -> list[list[BranchResult | None]]:
        t0 = time.perf_counter()
        c = self._c()
        c.send(("evaluate_many", dataclasses.asdict(self.cfg), list(requests)))
        ok, res = c.recv()
        if not ok:
            raise RuntimeError(f"branch server error: {res}")
        out, st = res
        self.stats.calls += len(requests)
        self.stats.options += sum(len(r[3]) for r in requests)
        self.stats.env_steps += int(st["env_steps"])
        self.stats.seconds += time.perf_counter() - t0
        self.stats.batches += 1
        return out

    def evaluate(self, snap, perception_state, task, options, subgoal_checkpoint: str = "", tag: str = ""):
        return self.evaluate_many([(snap, perception_state, task, options, subgoal_checkpoint, tag)])[0]

    def scores(self, results, skills) -> tuple[np.ndarray, float]:
        from cove.data.label import no_option_value, q_value

        lc = self.data_cfg.label
        q = np.zeros(len(results), np.float32)
        for k, br in enumerate(results):
            if br is None:
                continue
            q[k] = float(np.mean(br.success)) if self.cfg.score == "success" else q_value(br, lc)
        no = no_option_value(q, list(skills), lc)
        for k, s in enumerate(skills):
            if s == ESCALATE_SKILL:
                q[k] = no
        return q, float(no)


def serve(port: int, num_envs: int, level: str | None, privileged: bool | None, host: str = "127.0.0.1",
          scene: str | None = None, backend: str = "isaac") -> int:
    from cove.data.backends import make_sim
    from cove.data.cli import load_library
    from cove.data.config import load_config

    from .foresight import Foresight
    from .levels import data_cfg_for, library_for

    data_cfg = data_cfg_for(load_config(), level)
    if privileged is not None:
        data_cfg = dataclasses.replace(data_cfg, privileged_skills=privileged)
    fb = load_library(data_cfg.library, data_cfg.privileged_skills) if level in (None, "mid") else None
    lib = library_for(level, data_cfg.privileged_skills, fallback=fb) if level else fb
    kw = {"cameras": False} if backend == "isaac" else {}
    sim = make_sim(backend, num_envs, scene or data_cfg.collect.scene, None if backend == "isaac" else (32, 32), **kw)
    fss: dict[str, Foresight] = {}
    lis = Listener((host, port), authkey=_authkey())
    print(f"[branch_server] ready on {host}:{port} B={num_envs} level={level or 'mid'} "
          f"privileged_skills={data_cfg.privileged_skills}", flush=True)
    import threading

    lock = threading.Lock()  # one sim: requests from several clients (methods, decomposer) are serialized
    stop = threading.Event()

    def handle(conn) -> None:
        try:
            while True:
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    break
                op = msg[0]
                if op == "close":
                    break
                if op == "shutdown":
                    conn.send((True, None))
                    stop.set()
                    break
                try:
                    if op == "evaluate_many":
                        fc = ForesightConfig(**msg[1])
                        with lock:
                            k = _fc_key(fc)
                            if k not in fss:
                                fss[k] = Foresight(sim, lib, data_cfg, fc)
                            fs = fss[k]
                            e0, t0 = fs.stats.env_steps, time.perf_counter()
                            out = fs.evaluate_many(msg[2])
                            st = {"env_steps": fs.stats.env_steps - e0, "seconds": time.perf_counter() - t0}
                        print(f"[branch_server] {len(msg[2])} states {sum(len(r[3]) for r in msg[2])} options "
                              f"{st['env_steps']} env-steps {st['seconds']:.2f}s "
                              f"({st['env_steps'] / max(st['seconds'], 1e-9):.0f}/s)", flush=True)
                        conn.send((True, (out, st)))
                    elif op == "ping":
                        conn.send((True, "pong"))
                    else:
                        conn.send((False, f"unknown op {op}"))
                except Exception as ex:  # noqa: BLE001
                    import traceback

                    traceback.print_exc()
                    conn.send((False, repr(ex)))
        finally:
            try:
                conn.close()
            except OSError:
                pass

    lis._listener._socket.settimeout(1.0)  # noqa: SLF001  (poll for shutdown)
    while not stop.is_set():
        try:
            conn = lis.accept()
        except (TimeoutError, OSError):
            continue
        threading.Thread(target=handle, args=(conn,), daemon=True).start()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=6100)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--level", default=None)
    ap.add_argument("--scene", default=None)
    ap.add_argument("--backend", default="isaac", help="mock: local pipeline test only")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--noisy-skills", action="store_true", help="privileged_skills=false (student skills)")
    g.add_argument("--privileged-skills", action="store_true")
    a = ap.parse_args(argv)
    priv = False if a.noisy_skills else (True if a.privileged_skills else None)
    return serve(a.port, a.num_envs, a.level, priv, a.host, a.scene, a.backend)


if __name__ == "__main__":
    from cove.data.cli import run_entry

    run_entry(main)
