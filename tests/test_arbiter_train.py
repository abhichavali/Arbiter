import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cove.arbiter.dataset import LabeledDataset, example_from_json, load_frames, make_synthetic
from cove.arbiter.model import TinyArbiter, VLMArbiter
from cove.arbiter.prompt import PromptConfig, build_prompt
from cove.arbiter.train_lora import BudgetExceeded, evaluate, train
from cove.core.types import ArbiterInput, ArbiterOutput

CFG = {
    "prompt": {"n_frames": 2, "image_hw": [32, 32], "subset_min": 3, "subset_max": 6},
    "train": {"lr": 3e-3, "batch_size": 8, "grad_accum": 1, "epochs": 30, "warmup_steps": 2, "seed": 0,
              "log_every": 5, "eval_every": 10_000, "gradient_checkpointing": False, "est_sec_per_example": 0.001,
              "smoke_steps": 3},
    "loss_weights": {"choice": 1.0, "on_track": 0.5, "goal_reached": 0.5, "no_option": 0.5},
}
BUDGET = {"gpu": {"max_hours_per_run": 12, "checkpoint_minutes": 30}}


def _args(tmp, **kw):
    a = dict(train=str(tmp / "data" / "train.jsonl"), val=str(tmp / "data" / "val.jsonl"), out=str(tmp / "run"),
             ledger=str(tmp / "gpu_ledger.jsonl"), smoke=False, max_steps=None, tiny=True, tiny_qwen=False)
    a.update(kw)
    return SimpleNamespace(**a)


@pytest.fixture()
def data(tmp_path):
    make_synthetic(tmp_path / "data", 48, seed=0, split="train")
    make_synthetic(tmp_path / "data", 24, seed=1, split="val")
    return tmp_path


def test_dataset_roundtrip(data):
    ds = LabeledDataset(data / "data" / "train.jsonl", PromptConfig(image_hw=(32, 32)))
    assert len(ds) == 48
    ex, cur = ds.items[0]
    fr = load_frames(data / "data" / ex.frames_path)
    assert len(fr) == 2 and fr[0].head_left.shape[0] == 1
    p, t = ds.get(0, np.random.default_rng(0))
    assert len(t.q) == p.K and len(p.images) == 4


def test_tiny_end_to_end_training_decreases_loss(data):
    pcfg = PromptConfig(n_frames=2, image_hw=(32, 32))
    val = LabeledDataset(data / "data" / "train.jsonl", pcfg)
    model = TinyArbiter(width=32, emb=64, image_hw=(32, 32))
    before, _ = evaluate(model, val, 16, "sigmoid")
    res = train(CFG, BUDGET, _args(data), model=model)
    after, _ = evaluate(model, val, 16, "sigmoid")
    assert after["brier_total"] < 0.7 * before["brier_total"], (before["brier_total"], after["brier_total"])
    assert after["choice"]["top1"] > 0.8
    assert (data / "run" / "final" / "temperatures.json").exists()
    led = [json.loads(l) for l in (data / "gpu_ledger.jsonl").read_text().splitlines()]
    assert led[-1]["event"] == "end" and led[-1]["gpu_hours_total"] >= 0
    # calibrated arbiter speaks the Arbiter protocol
    temps = res["temps"]
    arb = VLMArbiter(model, pcfg, temps, amp_dtype=None)
    ex, cur = val.items[0]
    from cove.arbiter.dataset import load_frames as lf
    x = ArbiterInput(ex.goal, ex.subgoal, lf(data / "data" / ex.frames_path), ex.options, cur)
    o = arb.decide(x)
    assert isinstance(o, ArbiterOutput) and o.q.shape == (len(ex.options),)
    assert np.all((o.q >= 0) & (o.q <= 1)) and 0 <= o.no_option <= 1 and o.latency_ms > 0


def test_resume_continues_from_checkpoint(data):
    cfg = json.loads(json.dumps(CFG))
    cfg["train"]["epochs"] = 2
    model = TinyArbiter(image_hw=(32, 32))
    train(cfg, BUDGET, _args(data, max_steps=4), model=model)
    assert (data / "run" / "ckpt" / "LATEST").exists()
    model2 = TinyArbiter(image_hw=(32, 32), seed=5)
    res = train(cfg, BUDGET, _args(data, max_steps=6), model=model2)
    assert res["steps"] == 6
    log = [json.loads(l) for l in (data / "run" / "train_log.jsonl").read_text().splitlines()]
    assert log[-1]["step"] >= 5


def test_smoke_measures_rate(data):
    res = train(CFG, BUDGET, _args(data, smoke=True), model=TinyArbiter(image_hw=(32, 32)))
    assert res["steps"] == 3 and res["sec_per_example"] > 0
    assert json.loads((data / "run" / "smoke.json").read_text())["sec_per_example"] > 0


def test_refuses_over_gpu_cap(data):
    cfg = json.loads(json.dumps(CFG))
    cfg["train"]["est_sec_per_example"] = 2000.0  # 48 ex * 12 epochs * 2000 s >> 12 h
    with pytest.raises(BudgetExceeded):
        train(cfg, BUDGET, _args(data), model=TinyArbiter(image_hw=(32, 32)))
    assert not (data / "run" / "ckpt").exists()


def test_epoch_shorter_than_grad_accum_still_steps(tmp_path):
    """2 examples, batch 1, grad_accum 4: each epoch has 2 micro-batches < accum. The partial accumulation is
    flushed at the epoch end (one optimizer step per epoch, no infinite loop, no grads leaking across epochs)."""
    make_synthetic(tmp_path / "data", 2, seed=0, split="train")
    cfg = json.loads(json.dumps(CFG))
    cfg["train"].update(batch_size=1, grad_accum=4, epochs=3, log_every=1)
    model = TinyArbiter(image_hw=(32, 32))
    steps_seen = []
    orig_zero = torch.optim.AdamW.zero_grad

    def zero_grad(self, set_to_none=True):  # after every step all grads must be cleared
        orig_zero(self, set_to_none=set_to_none)
        steps_seen.append(all(p.grad is None for g in self.param_groups for p in g["params"]))

    torch.optim.AdamW.zero_grad = zero_grad
    try:
        res = train(cfg, BUDGET, _args(tmp_path, val=None), model=model)
    finally:
        torch.optim.AdamW.zero_grad = orig_zero
    assert res["steps"] == 3  # ceil(2 / 1 / 4) = 1 step per epoch, 3 epochs
    assert res["examples_seen"] == 6
    assert steps_seen and all(steps_seen)
    log = [json.loads(l) for l in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [1, 2, 3]


def test_tiny_train_shapes_match_cnn_baseline():
    from cove.arbiter.baselines import cnn_arbiter
    from cove.arbiter.train_lora import build_model

    a = build_model({"prompt": {"image_hw": [256, 256]}}, SimpleNamespace(tiny=True, tiny_qwen=False))
    b = cnn_arbiter().model
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys() and all(sa[k].shape == sb[k].shape for k in sa)
    b.load_state_dict(sa)
