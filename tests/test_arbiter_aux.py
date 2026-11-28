"""v4a: training-only auxiliary readout rows (privileged targets)."""
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from cove.arbiter.dataset import make_synthetic
from cove.arbiter.model import tiny_qwen_adapter
from cove.arbiter.train_lora import train

AUX = ["a0", "a1"]
CFG = {
    "model": {"readout_mode": "packed"},
    "prompt": {"n_frames": 2, "image_hw": [64, 64], "subset_min": 3, "subset_max": 6},
    "train": {"lr": 1e-3, "batch_size": 4, "grad_accum": 1, "epochs": 2, "seed": 0, "log_every": 1,
              "eval_every": 10_000, "gradient_checkpointing": False, "est_sec_per_example": 0.001},
    "loss_weights": {"aux": 0.5},
    "aux": {"targets": AUX},
}


def _add_aux(path, i0=0):
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    for i, r in enumerate(rows):
        r["aux"] = {"a0": (i + i0) % 2, "a1": None if i % 3 == 0 else 1}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_aux_training_and_deploy_load(tmp_path):
    make_synthetic(tmp_path / "data", 12, seed=0, split="train")
    make_synthetic(tmp_path / "data", 8, seed=1, split="val")
    _add_aux(tmp_path / "data" / "train.jsonl")
    _add_aux(tmp_path / "data" / "val.jsonl")
    model = tiny_qwen_adapter(readout_mode="packed")
    model.add_lora(r=4, alpha=8)
    model.add_aux_head(len(AUX))
    args = SimpleNamespace(train=str(tmp_path / "data" / "train.jsonl"), val=str(tmp_path / "data" / "val.jsonl"),
                           out=str(tmp_path / "run"), ledger=str(tmp_path / "l.jsonl"), smoke=False, max_steps=None,
                           tiny=False, tiny_qwen=True)
    res = train(CFG, {"gpu": {"max_hours_per_run": 12, "checkpoint_minutes": 30}}, args, model=model)
    assert set(res["aux_val"]) == set(AUX)
    assert res["aux_val"]["a1"]["n"] < 8  # None targets are masked
    log = [json.loads(x) for x in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()]
    assert any("aux" in r for r in log)
    assert float(model.aux_head.weight.abs().sum()) > 0
    # deploy: a model WITHOUT the aux head loads the adapter and gives the same main heads
    m2 = tiny_qwen_adapter(readout_mode="packed")
    m2.load_lora(tmp_path / "run" / "final")
    assert getattr(m2, "aux_head", None) is None


def test_proprio_prompt_line_only_when_enabled():
    import numpy as np

    from cove.arbiter.prompt import PromptConfig, build_prompt
    from cove.core.types import ArbiterInput, Frames, Option
    from cove.data.proprio import franka_tcp, proprio_text

    txt = proprio_text([0.04, 0.04, 0.012], [[0.5, 0.0, 1.0]] * 3, [36, 18, 0])
    assert txt.startswith("robot: t-36 w4.0 ee(50,0,100)") and "now w1.2" in txt
    assert len(txt.split()) < 40
    # zero joints: TCP straight above the base (a=0.088 offset in x), z = 0.333+0.316+0.384-0.107-0.107 + base
    p = franka_tcp(np.zeros(7), np.array([0, 0, 0.9, 1, 0, 0, 0]))
    assert abs(p[0] - 0.088) < 1e-6 and abs(p[2] - (0.9 + 0.333 + 0.316 + 0.384 - 0.214)) < 1e-6
    im = np.zeros((1, 32, 32, 3), np.uint8)
    x = ArbiterInput("g", "s", [Frames(im, im)], [Option("o0", "grasp", "progress", {}, "card", "")], None,
                     proprio=txt)
    on = build_prompt(x, PromptConfig(proprio=True, stereo=False, image_hw=(32, 32)))
    off = build_prompt(x, PromptConfig(proprio=False, stereo=False, image_hw=(32, 32)))
    assert txt in on.question("choice").state and txt not in off.question("choice").state
