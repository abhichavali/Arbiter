"""Served Arbiter (Arbiter venv <-> Isaac env split, DECISIONS #14): child server + RemoteArbiter on mock."""
from __future__ import annotations

import socket
import sys

import numpy as np
import yaml

from cove.core.types import ArbiterInput, Frames, Option
from cove.eval.arbiter_server import RemoteArbiter, ServerProcess
from cove.eval.experiments import REPO


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_server_process_serves_a_variant_config(tmp_path):
    cfg = yaml.safe_load((REPO / "configs" / "arbiter.yaml").read_text())
    cfg.setdefault("prompt", {})["n_frames"] = 1  # a sweep-style variant config file
    (tmp_path / "arb.yaml").write_text(yaml.safe_dump(cfg))
    port = _free_port()
    fr = Frames(np.zeros((1, 32, 40, 3), np.uint8), np.zeros((1, 32, 40, 3), np.uint8), None, np.array([0]))
    opts = [Option("o00", "grasp", "progress", {"obj": "mug_0"}, "Grasp the mug", "holding(mug_0)"),
            Option("o01", "retreat_and_hold", "recovery", {}, "Back off and hold", "true")]
    with ServerProcess(sys.executable, "tiny", port, config=str(tmp_path / "arb.yaml"), backend="mock",
                       log_path=str(tmp_path / "srv.log")) as srv:
        arb = RemoteArbiter(srv.address, "served", timeout_s=120)
        out = arb.decide(ArbiterInput("put the mug in the bin", "grasp the mug", [fr], opts, None))
        arb.close()
    assert out.option_ids == ["o00", "o01"] and np.asarray(out.q).shape == (2,)
    assert srv.proc is None  # terminated on exit
