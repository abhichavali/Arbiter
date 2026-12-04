"""GLiDE-2B Arbiter adapter (cove/arbiter/model_glide.py).

Part 1 needs nothing beyond the repo: prompt mapping, the train_lora / offline_eval / eval-harness switches.
Part 2 runs a tiny RANDOM 4-layer Qwen3.5 (+ 1-block vision tower) through the checkpoint's own ``glide`` package.
It needs the GLiDE-2B SOURCE files (python, decision_config.json, tokenizer, chat template; never weights) and is
skipped unless COVE_GLIDE_SRC=<dir> is set (scripts/glide_fetch_src.sh fetches them).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pytest

from cove.arbiter.dataset import LabeledDataset, make_synthetic
from cove.arbiter.model_d1 import D1_CHOICE_SINGLE_INSTRUCTIONS, option_names
from cove.arbiter.model_glide import (GLIDE_LORA_TARGETS, PICTURES, QUESTION_KEYS, glide_questions, glide_request,
                                      glide_state)
from cove.arbiter.prompt import PromptConfig


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("glidedata")
    make_synthetic(d, 8, seed=0, K=6, split="train")
    make_synthetic(d, 6, seed=1, K=6, split="val")
    return d


def _prompts(synth, n=3, cfg=PromptConfig(n_frames=0)):
    ds = LabeledDataset(synth / "train.jsonl", cfg)
    return [ds.get(i)[0] for i in range(n)]


# ------------------------------------------------------------------ part 1: no model
def test_questions_are_plain_choice_and_nouls(synth):
    p = _prompts(synth, 1)[0]
    qs = glide_questions(p, images=True)
    assert tuple(qs) == QUESTION_KEYS
    assert qs["choice"]["type"] == "choice" and "multiple" not in qs["choice"]
    assert qs["choice"]["instructions"] == D1_CHOICE_SINGLE_INSTRUCTIONS
    assert list(qs["choice"]["criteria"]) == option_names(p.options)
    for k in QUESTION_KEYS[1:]:
        assert qs[k]["type"] == "noul" and set(qs[k]["criteria"]) == {"true", "false"}
    text = glide_questions(p, images=False)
    assert PICTURES not in text["choice"]["instructions"] and text["choice"]["instructions"]
    assert {k: v for k, v in text.items() if k != "choice"} == {k: v for k, v in qs.items() if k != "choice"}


def test_request_images_follow_prompt(synth):
    p = _prompts(synth, 1, PromptConfig(n_frames=2, stereo=False, image_hw=(32, 32)))[0]
    state, qs, media = glide_request(p)
    assert len(media) == 2 and all(m.size == (32, 32) and "cove_key" in m.info for m in media)
    assert PICTURES in qs["choice"]["instructions"] and state == glide_state(p)
    p0 = _prompts(synth, 1)[0]
    _, qs0, media0 = glide_request(p0)
    assert media0 == [] and PICTURES not in qs0["choice"]["instructions"]


def test_lora_targets_match_qwen35_backbone_linears_only():
    import re

    ok = ["backbone.layers.0.linear_attn.in_proj_qkv", "backbone.layers.0.linear_attn.in_proj_z",
          "backbone.layers.0.linear_attn.out_proj", "backbone.layers.3.self_attn.q_proj",
          "backbone.layers.3.self_attn.o_proj", "backbone.layers.23.mlp.down_proj", "backbone.layers.5.mlp.gate_proj"]
    no = ["backbone.layers.0.linear_attn.in_proj_a", "backbone.layers.0.linear_attn.in_proj_b", "readout",
          "visual.blocks.0.attn.qkv", "visual.merger.linear_fc1", "backbone.embed_tokens", "visual.blocks.0.mlp.linear_fc1"]
    assert all(re.fullmatch(GLIDE_LORA_TARGETS, n) for n in ok)
    assert not any(re.fullmatch(GLIDE_LORA_TARGETS, n) for n in no)


def test_configs_parse_and_differ_only_where_intended():
    import yaml

    root = Path(__file__).resolve().parents[1] / "configs" / "glide"
    c = {f.stem: yaml.safe_load(f.read_text()) for f in root.glob("*.yaml")}
    assert {"arbiter_glide_zeroshot", "arbiter_glide_zeroshot_text", "arbiter_glide_b1", "arbiter_glide_b12"} <= set(c)
    d1 = yaml.safe_load((root.parent / "d1" / "arbiter_d1_b1.yaml").read_text())
    for name, cfg in c.items():
        assert cfg["model"]["kind"] == "glide"
        assert cfg["model"]["vision"] == (cfg["prompt"]["n_frames"] > 0)
        assert cfg["lora"]["target_modules"] == GLIDE_LORA_TARGETS
        for sec in ("loss_weights", "calibration", "switching", "gates"):
            assert cfg[sec] == d1[sec], (name, sec)
        budget = ("max_steps", "eval_every") if name.endswith("_budget") else ()  # the budget-limited b1 run
        same = {k: v for k, v in cfg["train"].items() if not k.startswith("est_sec") and k not in budget}
        assert same == {k: v for k, v in d1["train"].items() if not k.startswith("est_sec") and k not in budget}, name
    assert c["arbiter_glide_zeroshot"]["model"]["q_mode"] == "softmax"
    assert c["arbiter_glide_b12"]["model"]["q_mode"] == "sigmoid"


def test_train_lora_model_switch(monkeypatch):
    import cove.arbiter.model as M
    import cove.arbiter.model_d1 as D
    import cove.arbiter.model_glide as G
    from cove.arbiter.train_lora import build_model

    seen = {}

    class Stub:
        def add_lora(self, **kw):
            seen["lora"] = kw
            return self

    monkeypatch.setattr(G, "glide_from_config", lambda cfg, **kw: seen.setdefault("glide", Stub()))
    monkeypatch.setattr(D, "d1_from_config", lambda cfg, **kw: seen.setdefault("d1", Stub()))
    monkeypatch.setattr(M.D3MiniAdapter, "from_pretrained", classmethod(lambda cls, *a, **k: seen.setdefault("d3", Stub())))
    args = argparse.Namespace(tiny=False, tiny_qwen=False)
    build_model({"model": {"kind": "glide"}, "lora": {"r": 16, "target_modules": "x"}}, args)
    assert set(seen) == {"glide", "lora"} and seen["lora"]["target_modules"] == "x"
    seen.clear()
    build_model({"model": {"kind": "d1"}, "lora": {}}, args)
    assert "d1" in seen and "glide" not in seen
    seen.clear()
    build_model({"model": {}, "lora": {}}, args)  # default stays d3
    assert "d3" in seen and "glide" not in seen


def test_eval_harness_glide_models(monkeypatch):
    import cove.arbiter.model_glide as G
    from cove.arbiter.model import TinyArbiter
    from cove.eval.methods import BuildContext, build_vlm_arbiter

    mock = BuildContext("mock", None, None, {"model": {"kind": "glide"}})
    arb, lab = build_vlm_arbiter("zero_shot_glide", {}, mock)
    assert lab["standin"] == "TinyArbiter"
    calls = []

    def fake(cfg, lora_dir=None, **over):
        calls.append((lora_dir, over))
        m = TinyArbiter()
        m.meta = {"vision": True}
        return m

    monkeypatch.setattr(G, "glide_from_config", fake)
    isaac = BuildContext("isaac", None, None, {"model": {"kind": "glide"}})
    arb, lab = build_vlm_arbiter("zero_shot_glide", {}, isaac)
    assert calls[-1] == (None, {"calibration": "shipped"}) and lab["trained"] is False
    arb, lab = build_vlm_arbiter("glide_lora", {"checkpoint": "/x/final"}, isaac)
    assert calls[-1] == ("/x/final", {"calibration": "raw"}) and lab["trained"] is True
    with pytest.raises(ValueError):
        build_vlm_arbiter("glide_lora", {}, isaac)
    with pytest.raises(ValueError):
        build_vlm_arbiter("zero_shot_glide", {}, BuildContext("isaac", None, None, {"model": {"kind": "d1"}}))


# ------------------------------------------------------------------ part 2: tiny Qwen3.5 through the glide package
SRC = os.environ.get("COVE_GLIDE_SRC")
needs_src = pytest.mark.skipif(not (SRC and Path(SRC, "glide", "model.py").exists()),
                               reason="COVE_GLIDE_SRC (GLiDE-2B source + tokenizer, no weights) not set")
IMG = PromptConfig(n_frames=2, stereo=False, image_hw=(32, 32), proprio=False)


def _tiny(**kw):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from cove.arbiter.model_glide import tiny_glide_adapter

    return tiny_glide_adapter(SRC, **kw)


def _vendor(m, p):
    state, qs, media = glide_request(p)
    a = m.glide.decide(state, qs, images=media or None)["answers"]
    return (np.array(list(a["choice"]["probabilities"].values())),
            np.array([a[k]["noul"] for k in QUESTION_KEYS[1:]]))


@needs_src
@pytest.mark.parametrize("vision,dedup", [(True, True), (True, False), (False, True)])
def test_tiny_parity_with_glide_decide(synth, vision, dedup):
    import torch

    m = _tiny(vision=vision, dedup_images=dedup, readout_dtype="model")
    prompts = _prompts(synth, 3, IMG if vision else PromptConfig(n_frames=0, proprio=False))
    with torch.no_grad():
        h = m(m.encode(prompts))  # 3 states batched together (12 sequences) vs the vendor one request at a time
    for i, p in enumerate(prompts):
        ch, yn = _vendor(m, p)
        z = h.choice_logits[i, :p.K].numpy().astype(np.float64)
        q = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
        assert np.allclose(q, ch, atol=1e-5)
        assert np.allclose(1 / (1 + np.exp(-h.yesno_logits[i].numpy())), yn, atol=1e-5)


@needs_src
def test_tiny_images_change_the_answer(synth):
    import torch

    m = _tiny()
    p = _prompts(synth, 1, IMG)[0]
    with torch.no_grad():
        a = m(m.encode([p])).choice_logits
        p.images = [np.full_like(im, 128) for im in p.images]
        b = m(m.encode([p])).choice_logits
    assert not torch.allclose(a, b)


@needs_src
def test_tiny_lora_roundtrip_and_offline_eval(synth, tmp_path):
    import torch

    from cove.arbiter import offline_eval

    m = _tiny(q_mode="sigmoid")
    m.add_lora(r=4, alpha=8, dropout=0.0)
    assert m.n_lora_modules == 4 * 3 + 3 * 3 + 1 * 4  # mlp x4 layers, linear_attn x3, self_attn x1
    with torch.no_grad():
        for n, prm in m.network.named_parameters():
            if "lora_B" in n:
                prm.normal_(0, 0.1)
        m.choice_affine.copy_(torch.tensor([1.5, -0.2]))
    m.save_lora(tmp_path / "ad")
    meta = json.loads((tmp_path / "ad" / "adapter_config.json").read_text())
    assert meta["kind"] == "glide" and meta["vision"] is True
    m2 = _tiny(q_mode="sigmoid")
    m2.load_lora(tmp_path / "ad")
    prompts = _prompts(synth, 2, IMG)
    with torch.no_grad():
        h1, h2 = m(m.encode(prompts)), m2(m2.encode(prompts))
    assert torch.allclose(h1.choice_logits, h2.choice_logits, atol=1e-5)
    assert torch.allclose(h2.choice_affine, torch.tensor([1.5, -0.2]))
    cfg = tmp_path / "c.yaml"
    cfg.write_text("model: {kind: glide, vision: true}\nprompt: {n_frames: 2, stereo: false, image_hw: [32, 32], "
                   "proprio: false}\n")
    out = tmp_path / "r.json"
    offline_eval.main(["run", "--config", str(cfg), "--val", str(synth / "val.jsonl"), "--out", str(out), "--name",
                       "tiny_glide", "--zero-shot", "--tiny-glide", SRC, "--n-boot", "20"])
    res = json.loads(out.read_text())
    assert res["kind"] == "glide" and res["primary"] == "shipped" and res["n_rows"] == 6 and res["q_mode"] == "softmax"


@needs_src
def test_tiny_grad_check_cli(tmp_path):
    from cove.arbiter import grad_check_glide

    out = tmp_path / "gc.json"
    with pytest.raises(SystemExit) as e:
        grad_check_glide.main(["--tiny", SRC, "--steps", "15", "--n", "4", "--n-parity", "3", "--lr", "3e-3",
                               "--ratio", "0.9", "--out", str(out)])
    rep = json.loads(out.read_text())
    assert rep["checks"]["runtime_parity"] and rep["checks"]["grad_flow_per_question"], rep["checks"]
    assert e.value.code in (0, None) or not rep["checks"].get("overfit", True)
