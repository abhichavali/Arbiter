"""scripts/remote/label_rule_impact.py on a synthetic branch cache (CPU only)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from cove.core.io import to_jsonable
from cove.core.types import BranchResult, StateRecord
from cove.data.config import LabelConfig
from cove.data.storage import Layout, append_jsonl, state_line

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("lri", ROOT / "scripts/remote/label_rule_impact.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _br(sid, skill, params, success, dc, dh, steps=120):
    n = len(success)
    return BranchResult(sid, skill, 1, params, n, np.asarray(success, bool), np.zeros(n, bool), np.full(n, steps),
                        np.asarray(dh, float), [""] * n, {"n_stages": 2, "chunk_progress": list(dc),
                                                          "t_end": [steps] * n})


@pytest.fixture()
def root(tmp_path):
    lay = Layout(tmp_path)
    eps = [("train-00000001", "mug_on_plate", "tip"), ("train-00000002", "put_mug_in_bin", "slip")]
    append_jsonl(lay.episodes_file("train"), [json.dumps({"episode_id": e, "task": t, "disturbance": k})
                                              for e, t, k in eps])
    states = []
    # state A (plate/tip): regrasp running, its 2 rollouts reach done_when but make no progress; upright progresses
    a = StateRecord("A", eps[0][0], 10, "counter", "g", "s", "", "", "regrasp", {"obj": "mug_0"}, "on_policy")
    branches_a = [_br("A", "regrasp", {"obj": "mug_0"}, [1, 1], [0, 0], [0, 0]),
                  _br("A", "upright", {"obj": "mug_0"}, [1, 0], [0, 0], [0.5, 0]),
                  _br("A", "grasp", {"obj": "mug_0"}, [0, 0], [0, 0], [0, 0])]
    # state B (bin/slip): regrasp running and making progress -> unaffected
    b = StateRecord("B", eps[1][0], 10, "counter", "g", "s", "", "", "regrasp", {"obj": "mug_0"}, "on_policy")
    branches_b = [_br("B", "regrasp", {"obj": "mug_0"}, [1, 1], [0.34, 0.34], [0.34, 0.34]),
                  _br("B", "back_off", {"obj": "mug_0"}, [1, 1], [0, 0], [0, 0])]
    for rec, brs in ((a, branches_a), (b, branches_b)):
        states.append(state_line(rec, {"task": dict((e, t) for e, t, _ in eps)[rec.episode_id]}))
        append_jsonl(lay.branch_file(rec.episode_id, rec.state_id),
                     [json.dumps({"key": f"{x.skill}|1|h", "result": to_jsonable(x)}) for x in brs])
    p = lay.states_shard("train", 0)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(s + "\n" for s in states))
    labels = tmp_path / "train.jsonl"
    labels.write_text(json.dumps({"state_id": "A", "current_option_id": "o01", "q_hat": [0.1, 0.3, 0.0],
                                  "on_track": 0.6, "options": [{"id": "o00", "skill": "upright"},
                                                               {"id": "o01", "skill": "regrasp"},
                                                               {"id": "o02", "skill": "escalate_replan"}]}) + "\n")
    return str(tmp_path), str(labels)


def test_shares(root):
    out = _mod().analyse(root[0], label_cfg=LabelConfig())
    assert out["states"] == 2 and out["rollouts"] == 10
    # affected: regrasp@A x2, back_off@B x2 (success, no progress); upright@A rollout 0 progressed, rollout 1 failed
    assert out["affected_rollouts"] == 4 and np.isclose(out["affected_share"], 0.4)
    assert out["by_skill"]["regrasp"] == {"affected": 2, "rollouts": 4, "share": 0.5}
    assert out["by_skill"]["upright"]["affected"] == 0 and out["by_skill"]["grasp"]["affected"] == 0
    assert out["by_task_disturbance"]["mug_on_plate|tip"]["affected"] == 2
    assert out["by_task_disturbance"]["put_mug_in_bin|slip"]["affected"] == 2


def test_running_regrasp_before_after(root):
    out = _mod().analyse(root[0], labels=root[1], label_cfg=LabelConfig())
    assert out["running_states"] == 2
    q1, q0 = out["running_q_mean"]["k=1"], out["running_q_mean"]["k=0.0"]
    # A: regrasp q 0.3 -> 0 ; B: unchanged -> mean drops by 0.15
    assert np.isclose(q1 - q0, 0.15, atol=1e-6)
    assert out["running_on_track_mean"]["k=0.0"] <= out["running_on_track_mean"]["k=1"]
    assert out["labels_file"]["examples_running_skill"] == 1 and np.isclose(out["labels_file"]["q_mean"], 0.3)


def test_cli_json(root, tmp_path):
    p = tmp_path / "o.json"
    _mod().main(["--root", root[0], "--json", str(p)])
    assert json.loads(p.read_text())["affected_rollouts"] == 4
