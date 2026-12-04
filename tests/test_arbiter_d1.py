"""d1-2B Arbiter adapter (cove/arbiter/model_d1.py).

Part 1 needs nothing beyond the repo: prompt mapping, shipped-calibration maps, the train_lora / eval-harness switches.
Part 2 runs a tiny RANDOM 4-layer LFM3 text model through the checkpoint's own System One code. It needs the d1-2B
SOURCE files (python + calibration.json, never weights) and its tokenizer; it is skipped unless
  COVE_D1_SRC=<dir with LiquidAI/d1-2B *.py, calibration.json>  COVE_D1_TOKENIZER=<dir with tokenizer.json,
  tokenizer_config.json>
are set (scripts/d1_fetch_src.sh fetches both).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pytest

from cove.arbiter.dataset import LabeledDataset, make_synthetic
from cove.arbiter.model_d1 import (D1_CHOICE_INSTRUCTIONS, ShippedCalibration, d1_questions, d1_request, d1_state,
                                   logit, option_name, option_names, through)
from cove.arbiter.prompt import PromptConfig
from cove.core.types import Option


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("d1data")
    make_synthetic(d, 8, seed=0, K=6, split="train")
    make_synthetic(d, 6, seed=1, K=6, split="val")
    return d


def _prompts(synth, n=3, cfg=PromptConfig(n_frames=0)):
    ds = LabeledDataset(synth / "train.jsonl", cfg)
    return [ds.get(i)[0] for i in range(n)]


# ------------------------------------------------------------------ part 1: no model
def test_option_names_are_call_like_and_distinct():
    a = Option("o0", "grasp", "progress", {"obj": "mug_0"}, "Grasp", "holding(mug_0)")
    b = Option("o1", "lift", "progress", {"obj": "mug_0", "height": 0.15}, "Lift", "lifted")
    c = Option("o2", "retreat_and_hold", "recovery", {}, "Retreat", "true")
    assert option_name(a) == "grasp(obj=mug_0)"
    assert option_name(b) == "lift(obj=mug_0, height=0.15)"
    assert option_name(c) == "retreat_and_hold()"
    assert option_names([a, a, b, a]) == ["grasp(obj=mug_0)", "grasp(obj=mug_0) #2", "lift(obj=mug_0, height=0.15)",
                                          "grasp(obj=mug_0) #3"]


def test_questions_follow_presented_options(synth):
    p = _prompts(synth, 1)[0]
    qs = d1_questions(p)
    assert list(qs) == ["choice", "on_track", "goal_reached", "no_option"]
    assert qs["choice"]["multiple"] is True and qs["choice"]["instructions"] == D1_CHOICE_INSTRUCTIONS
    assert list(qs["choice"]["criteria"]) == option_names(p.options)
    assert all("(done when:" in t for t in qs["choice"]["criteria"].values())
    for k in ("on_track", "goal_reached", "no_option"):
        assert qs[k]["type"] == "noul"
        assert not qs[k]["criteria"]["true"].startswith("Yes") and not qs[k]["criteria"]["false"].startswith("No")
    soft = d1_questions(p, "softmax")["choice"]
    assert "multiple" not in soft and list(soft["criteria"]) == option_names(p.options)
    with pytest.raises(ValueError):
        d1_questions(p, "other")


def test_state_names_the_running_option_and_lists_options(synth):
    for p in _prompts(synth, 6):
        names = option_names(p.options)
        st = d1_state(p, names)
        assert st.startswith(p.question("choice").state.split("Currently running: ")[0])
        assert st.endswith("\n".join(f"- {n}" for n in names))
        if p.current_option_id is not None:
            assert f"Currently running: {names[p.option_ids.index(p.current_option_id)]}: " in st
        assert "Available options" not in d1_state(p, names, "none")
    with pytest.raises(ValueError):
        d1_state(p, names, "bogus")


def test_request_media_are_tagged_pil(synth):
    p = _prompts(synth, 1, PromptConfig(n_frames=2, stereo=False, image_hw=(32, 32)))[0]
    state, qs, media = d1_request(p)
    assert len(media) == 2 and all(m.size == (32, 32) and "cove_key" in m.info for m in media)
    assert media[0].info["cove_key"] != media[1].info["cove_key"] or np.array_equal(p.images[0], p.images[1])


def _through_ref(v, knots):  # calibration.py's `through` (the shipped one), scalar
    from bisect import bisect_left

    i = bisect_left([r for r, _ in knots], v)
    if i == 0:
        return knots[0][1]
    if i == len(knots):
        return knots[-1][1]
    (a, pa), (b, pb) = knots[i - 1], knots[i]
    return pa + (v - a) * (pb - pa) / (b - a)


def test_shipped_maps():
    knots = [[0.0017, 0.0], [0.01, 0.002], [0.37, 0.34], [0.67, 0.7], [0.977, 0.969]]
    xs = np.linspace(0, 1, 101)
    assert np.allclose(through(xs, knots), [_through_ref(x, knots) for x in xs])
    assert np.allclose(through(xs, None), xs)
    sc = ShippedCalibration(1.337, knots)
    z = np.linspace(-8, 8, 33)
    assert np.allclose(sc.yesno_probs(z), 1 / (1 + np.exp(-z / 1.337)))
    p = sc.multiple_probs(z)
    assert np.allclose(1 / (1 + np.exp(-logit(p))), np.clip(p, 1e-6, 1 - 1e-6))


def test_train_lora_model_switch(monkeypatch):
    import cove.arbiter.model as M
    import cove.arbiter.model_d1 as D
    from cove.arbiter.train_lora import build_model

    seen = {}

    class Stub:
        def add_lora(self, **kw):
            seen["lora"] = kw
            return self

    monkeypatch.setattr(D, "d1_from_config", lambda cfg, **kw: seen.setdefault("d1", Stub()))
    monkeypatch.setattr(M.D3MiniAdapter, "from_pretrained", classmethod(lambda cls, *a, **k: seen.setdefault("d3", Stub())))
    args = argparse.Namespace(tiny=False, tiny_qwen=False)
    build_model({"model": {"kind": "d1"}, "lora": {"r": 16, "target_modules": "x"}}, args)
    assert "d1" in seen and "d3" not in seen and seen["lora"]["target_modules"] == "x"
    seen.clear()
    build_model({"model": {}, "lora": {}}, args)  # default stays d3
    assert "d3" in seen and "d1" not in seen and "target_modules" not in seen["lora"]
    with pytest.raises(ValueError):
        build_model({"model": {"kind": "d9"}}, args)


def test_eval_harness_d1_models(monkeypatch):
    import cove.arbiter.model_d1 as D
    from cove.arbiter.model import TinyArbiter
    from cove.eval.methods import BuildContext, build_vlm_arbiter

    mock = BuildContext("mock", None, None, {"model": {"kind": "d1"}})  # mock: TinyArbiter stand-in, nothing loaded
    arb, lab = build_vlm_arbiter("zero_shot_d1", {}, mock)
    assert lab["standin"] == "TinyArbiter"
    calls = []

    def fake(cfg, lora_dir=None, **over):
        calls.append((lora_dir, over))
        m = TinyArbiter()
        m.meta = {"readout": "multiple"}
        return m

    monkeypatch.setattr(D, "d1_from_config", fake)
    isaac = BuildContext("isaac", None, None, {"model": {"kind": "d1"}})
    arb, lab = build_vlm_arbiter("zero_shot_d1", {}, isaac)
    assert calls[-1] == (None, {"calibration": "shipped"}) and lab["trained"] is False and arb.temps == {}
    arb, lab = build_vlm_arbiter("d1_lora", {"checkpoint": "/x/final"}, isaac)
    assert calls[-1] == ("/x/final", {"calibration": "raw"}) and lab["trained"] is True
    with pytest.raises(ValueError):
        build_vlm_arbiter("d1_lora", {}, isaac)
    with pytest.raises(ValueError):
        build_vlm_arbiter("zero_shot_d1", {}, BuildContext("isaac", None, None, {"model": {}}))


# ------------------------------------------------------------------ part 2: tiny LFM3 through the d1 runtime
SRC, TOK = os.environ.get("COVE_D1_SRC"), os.environ.get("COVE_D1_TOKENIZER")
needs_src = pytest.mark.skipif(not (SRC and TOK and Path(SRC, "runner.py").exists()),
                               reason="COVE_D1_SRC / COVE_D1_TOKENIZER (d1-2B source + tokenizer, no weights) not set")
TINY_TARGETS = r".*\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj|w1|w2|w3)$"


def _tiny(**kw):
    pytest.importorskip("torch")
    pytest.importorskip("packaging")
    pytest.importorskip("peft")
    from cove.arbiter.model_d1 import tiny_d1_adapter

    return tiny_d1_adapter(SRC, TOK, **kw)


@needs_src
def test_tiny_parity_with_system_one(synth):
    import torch

    m = _tiny()
    prompts = _prompts(synth, 4)
    with torch.no_grad():
        h = m(m.encode(prompts))
    z, y = h.choice_logits.numpy(), h.yesno_logits.numpy()
    for i, p in enumerate(prompts):
        state, qs, media = d1_request(p)
        ans = m.engine.system_one(state, qs, media)["answers"]
        raw = m.engine.probabilities(state, list(qs.values()), media)
        assert np.allclose(1 / (1 + np.exp(-z[i, :p.K])), raw[0], atol=1e-5)
        assert np.allclose(m.shipped.multiple_probs(z[i, :p.K]), list(ans["choice"]["probabilities"].values()),
                           atol=1e-5)
        assert np.allclose(m.shipped.yesno_probs(y[i]), [ans[k]["noul"] for k in ("on_track", "goal_reached",
                                                                                 "no_option")], atol=1e-5)
    s = _tiny(readout="softmax", q_mode="softmax")
    with torch.no_grad():
        hs = s(s.encode(prompts))
    for i, p in enumerate(prompts):
        state, qs, media = d1_request(p, "softmax")
        ref = s.engine.system_one(state, {"choice": qs["choice"]}, media)["answers"]["choice"]["probabilities"]
        zz = hs.choice_logits[i, :p.K].numpy() / s.shipped.temperature
        assert np.allclose(np.exp(zz - zz.max()) / np.exp(zz - zz.max()).sum(), list(ref.values()), atol=1e-5)


@needs_src
def test_tiny_shipped_mode_through_vlm_arbiter(synth):
    from cove.arbiter.dataset import load_frames
    from cove.arbiter.model import VLMArbiter
    from cove.core.types import ArbiterInput

    m = _tiny(calibration_mode="shipped")
    arb = VLMArbiter(m, PromptConfig(n_frames=0), None, amp_dtype=None)
    ds = LabeledDataset(synth / "val.jsonl", PromptConfig(n_frames=0))
    ex, cur = ds.items[0]
    x = ArbiterInput(ex.goal, ex.subgoal, load_frames(synth / ex.frames_path), ex.options, cur)
    out = arb.decide(x)
    from cove.arbiter.prompt import build_prompt

    p = build_prompt(x, PromptConfig(n_frames=0))
    state, qs, media = d1_request(p)
    ans = m.engine.system_one(state, qs, media)["answers"]
    assert np.allclose(out.q[p.perm], list(ans["choice"]["probabilities"].values()), atol=1e-4)
    assert abs(out.no_option - ans["no_option"]["noul"]) < 1e-4


@needs_src
def test_tiny_grads_every_question_and_overfit(synth):
    from cove.arbiter.grad_check import run

    m = _tiny()
    m.add_lora(r=8, alpha=16, dropout=0.0, target_modules=TINY_TARGETS)
    m.enable_gradient_checkpointing()
    ds = LabeledDataset(synth / "train.jsonl", PromptConfig(n_frames=0))
    rep = run(m, ds, steps=8, lr=1e-2, ratio=0.95)
    assert rep["checks"]["grad_flow_per_question"] and rep["checks"]["lora_A_grads_after_step"]
    assert rep["overfit"]["last"] < rep["overfit"]["first"]


@needs_src
def test_tiny_train_lora_and_reload(synth, tmp_path):
    import torch

    from cove.arbiter.train_lora import train

    m = _tiny()
    m.add_lora(r=4, alpha=8, dropout=0.0, target_modules=TINY_TARGETS)
    cfg = {"prompt": {"n_frames": 0, "subset_min": 3, "subset_max": 6},
           "train": {"lr": 1e-2, "batch_size": 2, "grad_accum": 2, "epochs": 1, "max_steps": 3, "warmup_steps": 1,
                     "eval_every": 2, "gradient_checkpointing": True, "est_sec_per_example": 0.001}}
    args = argparse.Namespace(train=str(synth / "train.jsonl"), val=str(synth / "val.jsonl"), out=str(tmp_path / "r"),
                              ledger=str(tmp_path / "l.jsonl"), smoke=False, max_steps=None, tiny=False, tiny_qwen=False)
    res = train(cfg, {"gpu": {"max_hours_per_run": 1}}, args, model=m)
    final = tmp_path / "r" / "final"
    assert res["steps"] == 3 and (final / "temperatures.json").exists() and (tmp_path / "r" / "best").exists()
    meta = json.loads((final / "adapter_config.json").read_text())
    assert meta["kind"] == "d1" and meta["readout"] == "multiple"
    m2 = _tiny()
    m2.load_lora(final)
    prompts = _prompts(synth, 2)
    m.eval()
    m2.eval()
    with torch.no_grad():
        a, b = m(m.encode(prompts)), m2(m2.encode(prompts))
    assert torch.allclose(a.choice_logits, b.choice_logits, atol=1e-5)
    assert torch.allclose(a.yesno_logits, b.yesno_logits, atol=1e-5)
    with pytest.raises(ValueError):
        _tiny(calibration_mode="shipped").load_lora(final)


@needs_src
def test_tiny_offline_eval_end_to_end(synth, tmp_path):
    from cove.arbiter.offline_eval import main

    cfg = tmp_path / "c.yaml"
    cfg.write_text("model: {kind: d1}\nprompt: {n_frames: 0, proprio: false}\n")
    outs = []
    for r in ("multiple", "softmax"):
        out = tmp_path / f"{r}.json"
        main(["run", "--config", str(cfg), "--val", str(synth / "val.jsonl"), "--name", r, "--zero-shot",
              "--readout", r, "--n-boot", "20", "--out", str(out), "--tiny-d1", SRC, TOK])
        res = json.loads(out.read_text())
        assert res["primary"] == "shipped" and res["n_rows"] == 6
        assert set(res["variants"]) == {"raw", "shipped", "refit_insample", "refit_crossfit"}
        outs.append(str(out))
    main(["compare", "--out", str(tmp_path / "cmp.json"), "--n-boot", "20", *outs])
    cmp = json.loads((tmp_path / "cmp.json").read_text())
    assert cmp["n_common_rows"] == 6 and "softmax - multiple" in cmp["paired_vs_ref"]


def test_offline_eval_d3_path_and_compare(synth, tmp_path, monkeypatch):
    """offline_eval's d3 branch (zero-shot = per_question softmax + shipped temperature) on the tiny Qwen3.5
    stand-in, then a paired comparison of two runs on the same rows."""
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    import cove.arbiter.model as M
    from cove.arbiter.offline_eval import main

    seen = []

    def fake(cls, repo, **kw):
        seen.append(kw)
        m = M.tiny_qwen_adapter(readout_mode=kw["readout_mode"], q_mode=kw["q_mode"] or "sigmoid", image_hw=(32, 32))
        m.temperature0 = 1.5
        return m

    monkeypatch.setattr(M.D3MiniAdapter, "from_pretrained", classmethod(fake))
    cfg = tmp_path / "c.yaml"
    cfg.write_text("model: {readout_mode: packed}\nprompt: {n_frames: 1, image_hw: [32, 32]}\n")
    out = tmp_path / "z.json"
    main(["run", "--config", str(cfg), "--val", str(synth / "val.jsonl"), "--name", "d3z", "--zero-shot",
          "--n-boot", "20", "--out", str(out)])
    assert seen[-1]["readout_mode"] == "per_question" and seen[-1]["q_mode"] == "softmax"
    res = json.loads(out.read_text())
    assert res["kind"] == "d3" and res["primary"] == "shipped" and res["q_mode"] == "softmax"
    assert res["variants"]["shipped"]["temperatures"] == {"temperature0": 1.5}
    t1 = res["variants"]["raw"]["metrics"]["top1"]
    assert t1["value"] == res["variants"]["shipped"]["metrics"]["top1"]["value"]  # temperature-free
    assert t1["ci95"][0] <= t1["value"] <= t1["ci95"][1]
    out2 = tmp_path / "z2.json"
    main(["run", "--config", str(cfg), "--val", str(synth / "val.jsonl"), "--name", "d3z2", "--zero-shot",
          "--n-boot", "20", "--out", str(out2), "--limit", "4"])
    main(["compare", "--out", str(tmp_path / "c.json"), "--n-boot", "20", str(out), str(out2)])
    c = json.loads((tmp_path / "c.json").read_text())
    assert c["n_common_rows"] == 4 and abs(c["paired_vs_ref"]["d3z2 - d3z"]["top1"]["diff"]) < 1e-9
    with pytest.raises(SystemExit):
        main(["run", "--config", str(cfg), "--val", str(synth / "train.jsonl"), "--name", "x", "--out",
              str(tmp_path / "x.json")])


def _mixed_k(src: Path, dst: Path) -> Path:
    """The synthetic rows with K = 6, 3, 5, 4, ... (real round-two rows have K 4..16 in one file)."""
    lines = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    for i, d in enumerate(lines):
        d["frames_path"] = str((src.parent / d["frames_path"]).resolve())
        k = [6, 3, 5, 4][i % 4]
        keep = list(range(k - 2)) + [len(d["options"]) - 2, len(d["options"]) - 1]  # keep retreat + escalate
        d["options"] = [d["options"][j] for j in keep]
        d["q_hat"] = [d["q_hat"][j] for j in keep]
        if d.get("current_option_id") not in {o["id"] for o in d["options"]}:
            d["current_option_id"], d["on_track"] = None, None
    dst.write_text("\n".join(json.dumps(d) for d in lines) + "\n")
    return dst


def test_grad_check_mixed_k_d3_standin(synth, tmp_path):
    """grad_check.run on rows whose K differs from the file's max K (the d1 real-weight crash: head K=9 vs targets
    padded to 16). Heads pad to their own batch's max K; the check must slice targets the same way."""
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from cove.arbiter.grad_check import run
    from cove.arbiter.model import tiny_qwen_adapter

    ds = LabeledDataset(_mixed_k(synth / "train.jsonl", tmp_path / "m.jsonl"), PromptConfig(n_frames=1, image_hw=(32, 32)))
    assert {len(ex.options) for ex, _ in ds.items} == {3, 4, 5, 6}
    m = tiny_qwen_adapter(readout_mode="packed", image_hw=(32, 32)).add_lora(r=4, alpha=8, dropout=0.0)
    ds.items = ds.items[1:]  # first two rows K=3, 5 while the file's max K is 6
    rep = run(m, ds, steps=2, lr=1e-3, ratio=10.0)
    assert rep["checks"]["grad_flow_per_question"]


@needs_src
def test_tiny_grad_check_and_train_mixed_k(synth, tmp_path):
    import torch

    from cove.arbiter.grad_check import run
    from cove.arbiter.losses import brier_loss
    from cove.arbiter.train_lora import train

    path = _mixed_k(synth / "train.jsonl", tmp_path / "m.jsonl")
    ds = LabeledDataset(path, PromptConfig(n_frames=0))
    ds.items = ds.items[1:]
    m = _tiny()
    m.add_lora(r=4, alpha=8, dropout=0.0, target_modules=TINY_TARGETS)
    rep = run(m, ds, steps=2, lr=1e-2, ratio=10.0)
    assert rep["checks"]["grad_flow_per_question"]
    # train-time batches: batch 2, random subsets -> the head's K equals the collated targets' K every step
    rng = np.random.default_rng(0)
    for prompts, tgt in ds.batches(2, rng, shuffle=True, augment=True):
        h = m(m.encode(prompts))
        assert h.choice_logits.shape == tgt.q.shape == h.choice_mask.shape
        assert torch.equal(h.choice_mask.cpu(), tgt.mask)
        brier_loss(h, tgt, "sigmoid").total.backward()
    args = argparse.Namespace(train=str(path), val=str(synth / "val.jsonl"), out=str(tmp_path / "r"),
                              ledger=str(tmp_path / "l.jsonl"), smoke=False, max_steps=None, tiny=False, tiny_qwen=False)
    cfg = {"prompt": {"n_frames": 0, "subset_min": 2, "subset_max": 6},
           "train": {"lr": 1e-2, "batch_size": 2, "grad_accum": 1, "max_steps": 3, "eval_every": 100,
                     "gradient_checkpointing": False, "est_sec_per_example": 0.001}}
    assert train(cfg, {"gpu": {"max_hours_per_run": 1}}, args, model=m)["steps"] == 3


@needs_src
def test_tiny_fused_zero_shot_matches_and_refuses_lora(synth):
    import torch

    f = _tiny(fuse_projections=True)
    u = _tiny()
    prompts = _prompts(synth, 3)
    with torch.no_grad():
        a, b = f(f.encode(prompts)), u(u.encode(prompts))
    assert torch.allclose(a.choice_logits, b.choice_logits, atol=1e-5)
    with pytest.raises(RuntimeError):
        f.add_lora(target_modules=TINY_TARGETS)


def test_sweep_prompt_variants(synth):
    p = next(p for p in _prompts(synth, 8) if p.current_option_id is not None)
    base = d1_questions(p)
    assert d1_questions(p, yesno_context="none", question_order="choice_first") == base
    q = d1_questions(p, yesno_context="done_when", question_order="yesno_first")
    assert list(q) == ["on_track", "goal_reached", "no_option", "choice"]
    cur = next(o for o in p.options if o.id == p.current_option_id)
    for k in ("on_track", "goal_reached"):
        assert f"done when: {cur.done_when}" in q[k]["instructions"] and p.subgoal in q[k]["instructions"]
        assert q[k]["instructions"].endswith(base[k]["instructions"])
    assert q["no_option"] == base["no_option"] and q["choice"] == base["choice"]
    with pytest.raises(ValueError):
        d1_questions(p, question_order="random")


@needs_src
def test_tiny_yesno_first_matches_system_one(synth):
    import torch

    m = _tiny()
    m.encoder.question_order, m.encoder.yesno_context = "yesno_first", "done_when"
    prompts = _prompts(synth, 3)
    with torch.no_grad():
        h = m(m.encode(prompts))
    for i, p in enumerate(prompts):
        state, qs, media = d1_request(p, yesno_context="done_when", question_order="yesno_first")
        ans = m.engine.system_one(state, qs, media)["answers"]
        raw = m.engine.probabilities(state, list(qs.values()), media)
        assert np.allclose(1 / (1 + np.exp(-h.choice_logits[i, :p.K].numpy())), raw[3], atol=1e-5)
        assert np.allclose(m.shipped.yesno_probs(h.yesno_logits[i].numpy()),
                           [ans[k]["noul"] for k in ("on_track", "goal_reached", "no_option")], atol=1e-5)


def test_recovery_row_weight_default_is_recipe(synth):
    torch = pytest.importorskip("torch")
    from cove.arbiter.heads import HeadOutput
    from cove.arbiter.losses import brier_terms, collate_targets

    plain = LabeledDataset(synth / "train.jsonl", PromptConfig(n_frames=0))
    w2 = LabeledDataset(synth / "train.jsonl", PromptConfig(n_frames=0), recovery_row_weight=2.0)
    tp = collate_targets([plain.get(i)[1] for i in range(6)])
    tw = collate_targets([w2.get(i)[1] for i in range(6)])
    assert tp.row_weight is None
    kinds = [w2.get(i)[0].options[int(np.argmax(w2.get(i)[1].q))].kind for i in range(6)]
    if tw.row_weight is not None:
        assert [float(x) for x in tw.row_weight] == [2.0 if k == "recovery" else 1.0 for k in kinds]
    z = torch.randn(tp.q.shape)
    h = HeadOutput(choice_logits=z, choice_mask=tp.mask, yesno_logits=torch.zeros(6, 3))
    base = brier_terms(h, tp, "sigmoid")["choice"]
    ones = type(tp)(**{**tp.__dict__, "row_weight": torch.ones(6)})
    assert torch.allclose(brier_terms(h, ones, "sigmoid")["choice"], base)
