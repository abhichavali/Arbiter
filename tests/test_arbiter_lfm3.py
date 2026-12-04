"""LFM3-report options (docs/D1_NOTES.md section 10): CE loss, option-start frame, "what is happening" question,
the label enrichment script and the lfm3 configs. CPU only; the tiny-LFM3 tests need COVE_D1_SRC / COVE_D1_TOKENIZER
(d1-2B source + tokenizer, never weights), like tests/test_arbiter_d1.py."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from dataclasses import replace

from cove.arbiter.dataset import LabeledDataset, example_from_json, load_frames, make_synthetic, save_frames
from cove.arbiter.prompt import HAPPENING_CLASSES, START_FRAME_NOTE, PromptConfig

REPO = Path(__file__).resolve().parents[1]
torch = pytest.importorskip("torch")


def _head_tgt(seed=0, B=3, K=5, softmax=False):
    from cove.arbiter.heads import HeadOutput, TargetBatch

    g = torch.Generator().manual_seed(seed)
    z = torch.randn(B, K, generator=g, requires_grad=True)
    mask = torch.ones(B, K, dtype=torch.bool)
    mask[0, 3:] = False
    yn = torch.randn(B, 3, generator=g, requires_grad=True)
    head = HeadOutput(choice_logits=z, choice_mask=mask, yesno_logits=yn,
                      choice_affine=None if softmax else torch.tensor([1.5, -0.2]))
    q = torch.rand(B, K, generator=g)
    yv = torch.ones(B, 3, dtype=torch.bool)
    yv[1, 0] = False
    tgt = TargetBatch(q=q, mask=mask, yesno=torch.rand(B, 3, generator=g), yesno_valid=yv)
    return head, tgt


# ------------------------------------------------------------------ item 1: train.loss ce
def test_ce_terms_match_manual_bce():
    from cove.arbiter.losses import ce_terms

    head, tgt = _head_tgt()
    t = ce_terms(head, tgt, "sigmoid")
    a, b = 1.5, -0.2
    per = []
    for i in range(3):
        k = int(tgt.mask[i].sum())
        q = torch.sigmoid(a * head.choice_logits[i, :k] + b)
        y = tgt.q[i, :k]
        per.append(float(-(y * q.log() + (1 - y) * (1 - q).log()).mean()))
    assert abs(float(t["choice"]) - np.mean(per)) < 1e-5
    p = torch.sigmoid(head.yesno_logits[:, 0])
    y = tgt.yesno[:, 0]
    ref = -(y * p.log() + (1 - y) * (1 - p).log())
    assert abs(float(t["on_track"]) - float(ref[[0, 2]].mean())) < 1e-5  # row 1 masked


def test_ce_softmax_mode_and_temps():
    from cove.arbiter.losses import ce_terms

    head, tgt = _head_tgt(softmax=True)
    t = ce_terms(head, tgt, "softmax")
    i = 0
    k = int(tgt.mask[i].sum())
    y = tgt.q[i, :k] / tgt.q[i, :k].sum()
    lp = torch.log_softmax(head.choice_logits[i, :k], -1)
    row0 = float(-(y * lp).sum())
    assert np.isfinite(float(t["choice"])) and float(t["choice"]) > 0
    full = []
    for i in range(3):
        k = int(tgt.mask[i].sum())
        y = tgt.q[i, :k] / tgt.q[i, :k].sum()
        full.append(float(-(y * torch.log_softmax(head.choice_logits[i, :k], -1)).sum()))
    assert abs(full[0] - row0) < 1e-6 and abs(float(t["choice"]) - np.mean(full)) < 1e-5
    t2 = ce_terms(head, tgt, "softmax", {"goal_reached": 2.0})
    p = torch.sigmoid(head.yesno_logits[:, 1] / 2.0)
    y = tgt.yesno[:, 1]
    assert abs(float(t2["goal_reached"]) - float((-(y * p.log() + (1 - y) * (1 - p).log())).mean())) < 1e-5


def test_decision_loss_brier_is_the_old_loss_and_ce_has_grads():
    from cove.arbiter.losses import LossWeights, brier_loss, decision_loss

    head, tgt = _head_tgt()
    w = LossWeights(goal_reached=1.0)
    a, b = brier_loss(head, tgt, "sigmoid", w), decision_loss(head, tgt, "sigmoid", w)
    assert float(a.total) == float(b.total) and a.per_question == b.per_question
    c = decision_loss(head, tgt, "sigmoid", w, kind="ce")
    c.total.backward()
    assert head.choice_logits.grad.abs().sum() > 0 and head.yesno_logits.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        decision_loss(head, tgt, "sigmoid", w, kind="focal")


def test_ce_minimised_at_the_soft_label():
    """BCE with soft targets has its minimum at q = y (a proper scoring rule, like Brier)."""
    from cove.arbiter.heads import HeadOutput, TargetBatch
    from cove.arbiter.losses import ce_terms

    y = torch.tensor([[0.2, 0.7, 0.95]])
    z = torch.zeros(1, 3, requires_grad=True)
    opt = torch.optim.SGD([z], lr=2.0)
    for _ in range(400):
        h = HeadOutput(choice_logits=z, choice_mask=torch.ones(1, 3, dtype=torch.bool),
                       yesno_logits=torch.zeros(1, 3))
        t = TargetBatch(q=y, mask=torch.ones(1, 3, dtype=torch.bool), yesno=torch.zeros(1, 3),
                        yesno_valid=torch.zeros(1, 3, dtype=torch.bool))
        opt.zero_grad()
        ce_terms(h, t, "sigmoid")["choice"].backward()
        opt.step()
    assert torch.allclose(torch.sigmoid(z.detach()), y, atol=1e-3)


def test_happening_term_and_collate():
    from cove.arbiter.losses import LossWeights, collate_targets, decision_loss
    from cove.arbiter.prompt import PromptTargets

    ts = [PromptTargets(q=np.zeros(2, np.float32), yesno=np.zeros(3, np.float32), yesno_valid=np.ones(3, bool),
                        happening=h) for h in (2, -1, 0)]
    tb = collate_targets(ts)
    assert tb.happening.tolist() == [2, -1, 0]
    assert collate_targets([PromptTargets(q=np.zeros(2, np.float32), yesno=np.zeros(3, np.float32),
                                          yesno_valid=np.ones(3, bool))]).happening is None
    head, _ = _head_tgt(B=3, K=2)
    head.happening_logits = torch.randn(3, 5, requires_grad=True)
    lo = decision_loss(head, tb, "sigmoid", LossWeights(happening=0.5), kind="ce")
    ref = torch.nn.functional.cross_entropy(head.happening_logits[[0, 2]], torch.tensor([2, 0]))
    assert abs(lo.per_question["happening"] - float(ref)) < 1e-6
    lo.total.backward()
    assert head.happening_logits.grad[1].abs().sum() == 0 and head.happening_logits.grad[0].abs().sum() > 0


# ------------------------------------------------------------------ items 4 / 5: data
def _enriched(tmp_path: Path, n=4) -> Path:
    """Synthetic rows + start_frame records pointing at a separate npz, and happening classes."""
    make_synthetic(tmp_path, n, seed=0, K=6, split="train", n_frames=2, hw=(16, 16))
    rows = [json.loads(l) for l in (tmp_path / "train.jsonl").read_text().splitlines()]
    left = np.full((3, 16, 16, 3), 7, np.uint8)
    for j in range(3):
        left[j] += j * 50
    save_frames(tmp_path / "frames" / "start.npz", left, left, np.array([0, 6, 12]))
    for i, r in enumerate(rows):
        r["start_frame"] = {"path": "frames/start.npz", "index": i % 3, "step": 6 * (i % 3), "start_step": 6 * (i % 3),
                            "gap": 0, "idle": False}
        r["happening"] = {"kind": HAPPENING_CLASSES[i % 5][0], "class": i % 5, "event_step": None}
    p = tmp_path / "enriched.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_example_from_json_ignores_lfm3_records(tmp_path):
    p = _enriched(tmp_path)
    ex, cur = example_from_json(p.read_text().splitlines()[0])
    assert ex.state_id == "train0"


def test_start_frame_prepends_the_option_start_frame(tmp_path):
    p = _enriched(tmp_path)
    off = LabeledDataset(p, PromptConfig(n_frames=2, stereo=False, image_hw=(16, 16)))
    on = LabeledDataset(p, PromptConfig(n_frames=2, stereo=False, image_hw=(16, 16), start_frame=True))
    for i in range(3):
        a, b = off.get(i)[0], on.get(i)[0]
        assert len(a.images) == 2 and len(b.images) == 3
        assert np.array_equal(b.images[1:][0], a.images[0]) and np.array_equal(b.images[2], a.images[1])
        assert int(b.images[0][0, 0, 0]) == 7 + 50 * (i % 3)  # the referenced instant of start.npz
        assert "Frames: 3 instant(s), oldest first." + START_FRAME_NOTE in b.question("choice").state
        assert START_FRAME_NOTE not in a.question("choice").state and "Frames: 2 instant(s), oldest first." in \
            a.question("choice").state


def test_start_frame_refuses_rows_without_the_record(tmp_path):
    make_synthetic(tmp_path, 2, seed=0, K=4, split="train", hw=(16, 16))
    with pytest.raises(ValueError, match="start_frame"):
        LabeledDataset(tmp_path / "train.jsonl", PromptConfig(start_frame=True))


def test_build_prompt_start_frame_at_runtime():
    from cove.arbiter.prompt import build_prompt
    from cove.core.types import ArbiterInput, Frames, Option

    def fr(v, t):
        a = np.full((1, 8, 8, 3), v, np.uint8)
        return Frames(head_left=a, head_right=a, step=np.array([t]))

    opts = [Option("o0", "grasp", "progress", {}, "c", "d"), Option("o1", "lift", "progress", {}, "c", "d")]
    cfg = PromptConfig(start_frame=True, n_frames=2, stereo=False, image_hw=(8, 8))
    frames = [fr(10, 6), fr(20, 12)]
    p = build_prompt(ArbiterInput("g", "s", frames, opts, "o0", start_frame=fr(3, 0)), cfg)
    assert [int(im[0, 0, 0]) for im in p.images] == [3, 10, 20] and START_FRAME_NOTE in p.question("choice").state
    p = build_prompt(ArbiterInput("g", "s", frames, opts, None, start_frame=fr(3, 0)), cfg)  # nothing runs
    assert [int(im[0, 0, 0]) for im in p.images] == [20, 10, 20]
    p = build_prompt(ArbiterInput("g", "s", frames, opts, "o0", start_frame=fr(3, 0)), replace(cfg, start_frame=False))
    assert [int(im[0, 0, 0]) for im in p.images] == [10, 20] and START_FRAME_NOTE not in p.question("choice").state


def test_loop_keeps_the_option_start_frame():
    """cove/eval/loop.py: _start stores the latest frame; ArbiterInput carries it only while an option runs."""
    import collections

    from cove.eval import loop

    class R:
        def assign(self, *a):
            pass

    env = loop._Env.__new__(loop._Env)
    env.running, env.chunk_start, env.chunk_steps, env.starts, env.n_switch = None, None, [], [], 0
    env.frames = collections.deque(["f0", "f1"], maxlen=2)
    from cove.core.types import Option

    loop._start(R(), env, 0, Option("o0", "grasp", "progress", {}, "c", "d"), t=12)
    assert env.start_frame == "f1" and env.chunk_start == 12


def test_happening_targets(tmp_path):
    p = _enriched(tmp_path)
    ds = LabeledDataset(p, PromptConfig(n_frames=0), happening=True)
    _, tb = next(ds.batches(4, None, shuffle=False, augment=False))
    assert tb.happening.tolist() == [0, 1, 2, 3]
    _, tb0 = next(LabeledDataset(p, PromptConfig(n_frames=0)).batches(4, None, shuffle=False, augment=False))
    assert tb0.happening is None


def _enrich_mod():
    sys.path.insert(0, str(REPO / "scripts"))
    import lfm3_enrich_labels as m

    return m


def test_happening_of_timing():
    m = _enrich_mod()
    evs = [(100, "slip"), (300, "tip")]
    assert m.happening_of(evs, now=90, start=50, idle_window=60) == ("as_planned", None)
    assert m.happening_of(evs, now=120, start=50, idle_window=60) == ("dropped", 100)
    assert m.happening_of(evs, now=120, start=110, idle_window=60) == ("as_planned", None)  # before this option
    assert m.happening_of(evs, now=310, start=50, idle_window=60) == ("tipped", 300)
    assert m.happening_of(evs, now=150, start=None, idle_window=60) == ("dropped", 100)
    assert m.happening_of(evs, now=170, start=None, idle_window=60) == ("as_planned", None)
    assert set(m.HAPPENING_OF_EVENT) == {"slip", "push", "tip", "move_target", "ee_bump"}


def test_enrich_on_a_tiny_root(tmp_path):
    m = _enrich_mod()
    root = tmp_path / "root"
    ep = "train-00000007"
    for t in (18, 36, 54):
        L = np.zeros((4, 8, 8, 3), np.uint8)
        L[..., 0] = np.arange(t - 18, t + 1, 6)[:, None, None]
        save_frames(root / "frames" / ep / f"{ep}_t{t:05d}.npz", L, L, np.arange(t - 18, t + 1, 6))
    (root / "traces").mkdir(parents=True)
    np.savez(root / "traces" / f"{ep}.npz", event_steps=np.array([40]),
             event_json=np.array([json.dumps({"kind": "push"})]))
    (root / "states" / "train").mkdir(parents=True)
    st = {"state_id": f"{ep}_t00054", "episode_id": ep, "step": 54, "current_skill": "grasp",
          "current_params": {"obj": "a"}, "meta": {"chunk_elapsed": 21}}
    (root / "states" / "train" / "shard_00000.jsonl").write_text(json.dumps(st) + "\n")
    opts = [{"id": "o0", "skill": "grasp", "kind": "progress", "params": {"obj": "a"}, "card": "c", "done_when": "d"}]
    base = {"state_id": f"{ep}_t00054", "goal": "g", "subgoal": "s", "frames_path": f"../../frames/{ep}/{ep}_t00054.npz",
            "options": opts, "q_hat": [0.5], "on_track": 0.5, "goal_reached": 0.0, "no_option": 0.0,
            "library_version": 1, "split": "train"}
    rows = [dict(base, current_option_id="o0"), dict(base, state_id=base["state_id"] + "#no_option",
                                                     current_option_id=None)]
    (root / "labels" / "L").mkdir(parents=True)
    (root / "labels" / "L" / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    rep = m.enrich(root, "L", "train", root)
    out = [json.loads(l) for l in (root / "labels" / "L_lfm3" / "train.jsonl").read_text().splitlines()]
    sf = out[0]["start_frame"]
    assert sf["start_step"] == 33 and sf["step"] == 30 and sf["gap"] == 3 and not sf["idle"]
    assert out[0]["happening"]["kind"] == "contact" and out[0]["happening"]["event_step"] == 40
    assert out[1]["start_frame"]["idle"] and out[1]["start_frame"]["step"] == 54
    assert out[1]["happening"]["kind"] == "contact"  # idle: within 60 steps of now
    # the record resolves (relative to the label file) to the stored instant at step 30
    ds = LabeledDataset(root / "labels" / "L_lfm3" / "train.jsonl",
                        PromptConfig(n_frames=2, stereo=False, image_hw=(8, 8), start_frame=True), happening=True)
    p, t = ds.get(0)
    assert int(p.images[0][0, 0, 0]) == 30 and int(p.images[2][0, 0, 0]) == 54 and t.happening == 3
    assert rep["rows"] == 2
    lf = out[0]["lag_frames"]["24"]
    assert lf["step"] == 30 and lf["lag"] == 24
    ds2 = LabeledDataset(root / "labels" / "L_lfm3" / "train.jsonl",
                         PromptConfig(n_frames=2, stereo=False, image_hw=(8, 8), frame_lag_steps=24, start_frame=True))
    assert [int(im[0, 0, 0]) for im in ds2.get(0)[0].images] == [30, 30, 54]
    with pytest.raises(ValueError, match="lag_frames"):
        LabeledDataset(root / "labels" / "L" / "train.jsonl", PromptConfig(frame_lag_steps=24))
    with pytest.raises(SystemExit):
        m.enrich(root, "L", "test", root)


# ------------------------------------------------------------------ configs
CFGS = sorted((REPO / "configs" / "d1").glob("lfm3_b12_*.yaml"))


def test_lfm3_configs():
    from cove.arbiter.train_lora import prompt_config

    names = {p.stem for p in CFGS}
    assert {"lfm3_b12_r32ce", "lfm3_b12_r64ce", "lfm3_b12_r64ce512", "lfm3_b12_r64ce3f", "lfm3_b12_r64cehap",
            "lfm3_b12_r64ce_oaq"} <= names
    base = yaml.safe_load((REPO / "configs/d1/sweep_b12_r32proj.yaml").read_text())
    for p in CFGS:
        c = yaml.safe_load(p.read_text())
        assert c["train"]["loss"] == "ce"
        assert "multi_modal_projector" in c["lora"]["target_modules"]
        pc = prompt_config(c)
        diff = {(s, k) for s in base for k in set(base[s] or {}) | set(c.get(s) or {})
                if isinstance(base[s], dict) and base[s].get(k) != c[s].get(k)}
        exp = {("train", "loss")}
        if "r64" in p.stem:
            exp |= {("lora", "r"), ("lora", "alpha")}
            assert c["lora"]["r"] == 64 and c["lora"]["alpha"] == 128
        if p.stem.endswith("512"):
            exp |= {("prompt", "image_hw")}
            assert pc.image_hw == (512, 512)
        if "3f" in p.stem:
            exp |= {("prompt", "start_frame")}
            assert pc.start_frame
        if p.stem.endswith("lag24"):
            exp |= {("prompt", "frame_lag_steps")}
            assert pc.frame_lag_steps == 24
        if p.stem.endswith("hap"):
            exp |= {("model", "happening_question"), ("loss_weights", "happening")}
        if "oaq" in p.stem:
            exp |= {("model", "readout")}
            assert c["model"]["readout"] == "oaq"
        if p.stem.endswith("_oc"):
            exp |= {("train", k) for k in ("lr", "init_adapter", "order_consistency", "warmup_steps", "eval_every")}
            assert c["train"]["order_consistency"] == 1.0 and c["train"]["lr"] == 2e-5
        if p.stem.endswith("oaq19"):
            exp |= {("model", "set_size")}
            assert c["model"]["set_size"] == 19
        assert diff == exp, (p.stem, diff)


def test_default_configs_unchanged_by_the_options():
    """Configs without the new keys behave as before: brier loss, no start frame, no happening question."""
    from cove.arbiter.train_lora import prompt_config

    for p in (REPO / "configs/d1").glob("arbiter_d1_*.yaml"):
        c = yaml.safe_load(p.read_text())
        assert "loss" not in c.get("train", {}) and not prompt_config(c).start_frame
        assert not c.get("model", {}).get("happening_question")


# ------------------------------------------------------------------ d1 question layout (no model)
def test_d1_happening_question_is_last_and_optional(tmp_path):
    from cove.arbiter.model_d1 import d1_questions

    make_synthetic(tmp_path, 2, seed=0, K=4, split="train", hw=(16, 16))
    p = LabeledDataset(tmp_path / "train.jsonl", PromptConfig(n_frames=0)).get(0)[0]
    assert list(d1_questions(p)) == ["choice", "on_track", "goal_reached", "no_option"]
    q = d1_questions(p, happening=True)
    assert list(q) == ["choice", "on_track", "goal_reached", "no_option", "happening"]
    assert list(d1_questions(p, question_order="yesno_first", happening=True))[-1] == "happening"
    h = q["happening"]
    assert h["type"] == "choice" and not h.get("multiple") and list(h["criteria"]) == [c for c, _ in HAPPENING_CLASSES]


# ------------------------------------------------------------------ tiny LFM3 through the d1 runtime
SRC, TOK = os.environ.get("COVE_D1_SRC"), os.environ.get("COVE_D1_TOKENIZER")
needs_src = pytest.mark.skipif(not (SRC and TOK and Path(SRC, "runner.py").exists()),
                               reason="COVE_D1_SRC / COVE_D1_TOKENIZER (d1-2B source + tokenizer, no weights) not set")
TINY_TARGETS = r".*\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj|w1|w2|w3)$"


@needs_src
def test_tiny_happening_readout_matches_system_one_and_trains(tmp_path):
    pytest.importorskip("peft")
    from cove.arbiter.model_d1 import d1_request, tiny_d1_adapter
    from cove.arbiter.train_lora import train

    p = _enriched(tmp_path, n=6)
    m = tiny_d1_adapter(SRC, TOK, happening_question=True)
    ds = LabeledDataset(p, PromptConfig(n_frames=0), happening=True)
    prompts = [ds.get(i)[0] for i in range(3)]
    with torch.no_grad():
        h = m(m.encode(prompts))
        h0 = (lambda b: b(b.encode(prompts)))(tiny_d1_adapter(SRC, TOK))
    assert h.happening_logits.shape == (3, len(HAPPENING_CLASSES)) and h0.happening_logits is None
    for i, pr in enumerate(prompts):
        state, qs, media = d1_request(pr, happening=True)
        ref = m.engine.system_one(state, qs, media)["answers"]["happening"]["probabilities"]
        z = h.happening_logits[i].numpy() / m.shipped.temperature
        assert np.allclose(np.exp(z - z.max()) / np.exp(z - z.max()).sum(), list(ref.values()), atol=1e-5)
    m.add_lora(r=4, alpha=8, dropout=0.0, target_modules=TINY_TARGETS)
    args = argparse.Namespace(train=str(p), val=str(p), out=str(tmp_path / "r"), ledger=str(tmp_path / "l.jsonl"),
                              smoke=False, max_steps=None, tiny=False, tiny_qwen=False)
    cfg = {"model": {"happening_question": True}, "prompt": {"n_frames": 0, "subset_min": 2, "subset_max": 6},
           "loss_weights": {"happening": 0.5},
           "train": {"loss": "ce", "lr": 1e-2, "batch_size": 2, "grad_accum": 1, "max_steps": 3, "eval_every": 100, "log_every": 1,
                     "gradient_checkpointing": False, "est_sec_per_example": 0.001}}
    res = train(cfg, {"gpu": {"max_hours_per_run": 1}}, args, model=m)
    assert res["steps"] == 3 and res["happening_val"]["n"] == 6
    log = [json.loads(l) for l in (tmp_path / "r" / "train_log.jsonl").read_text().splitlines()]
    assert any("happening" in r for r in log)
    meta = json.loads((tmp_path / "r" / "final" / "adapter_config.json").read_text())
    assert meta["happening_question"] is True
    m2 = tiny_d1_adapter(SRC, TOK)
    with pytest.raises(ValueError, match="happening_question"):
        m2.load_lora(tmp_path / "r" / "final")


# ------------------------------------------------------------------ N1 / N2 question layouts (no model)
def test_n1_permuted_choice_copies(tmp_path):
    from cove.arbiter.model_d1 import choice_permutation, d1_questions, option_names

    make_synthetic(tmp_path, 2, seed=0, K=6, split="train", hw=(16, 16))
    p = LabeledDataset(tmp_path / "train.jsonl", PromptConfig(n_frames=0)).get(0)[0]
    q = d1_questions(p, choice_permutations=3, happening=True)
    assert list(q) == ["choice", "on_track", "goal_reached", "no_option", "choice_p1", "choice_p2", "happening"]
    names = option_names(p.options)
    for m in (1, 2):
        perm = choice_permutation(p.K, m)
        assert sorted(perm) == list(range(p.K)) and perm != list(range(p.K))
        assert list(q[f"choice_p{m}"]["criteria"]) == [names[i] for i in perm]
        assert q[f"choice_p{m}"]["criteria"] == {n: q["choice"]["criteria"][n] for n in q[f"choice_p{m}"]["criteria"]}
    assert choice_permutation(6, 1) == choice_permutation(6, 1)  # fixed, not per call
    with pytest.raises(ValueError):
        d1_questions(p, readout="oaq", choice_permutations=2)


def test_n2_option_as_question_layout(tmp_path):
    from cove.arbiter.model_d1 import d1_questions, option_names

    make_synthetic(tmp_path, 2, seed=0, K=5, split="train", hw=(16, 16))
    p = LabeledDataset(tmp_path / "train.jsonl", PromptConfig(n_frames=0)).get(0)[0]
    q = d1_questions(p, readout="oaq")
    assert list(q) == [f"opt{k}" for k in range(p.K)] + ["on_track", "goal_reached", "no_option"]
    names = option_names(p.options)
    for k in range(p.K):
        assert q[f"opt{k}"]["type"] == "noul" and names[k] in q[f"opt{k}"]["instructions"]
        assert p.options[k].card.strip() in q[f"opt{k}"]["instructions"]
    assert list(d1_questions(p, readout="oaq", question_order="yesno_first"))[:3] == ["on_track", "goal_reached",
                                                                                      "no_option"]


@needs_src
def test_tiny_n1_permutation_ensemble(tmp_path):
    from cove.arbiter.model_d1 import d1_request, tiny_d1_adapter

    make_synthetic(tmp_path, 4, seed=0, K=6, split="train", hw=(16, 16))
    ds = LabeledDataset(tmp_path / "train.jsonl", PromptConfig(n_frames=0, subset_min=3, subset_max=6))
    prompts = [ds.get(i, np.random.default_rng(i))[0] for i in range(4)]
    m = tiny_d1_adapter(SRC, TOK)
    with torch.no_grad():
        m.choice_affine.copy_(torch.tensor([1.3, -0.4]))
        base = m(m.encode(prompts)).choice_logits
        m.set_choice_permutations(3, "logit")
        hl = m(m.encode(prompts))
        mem = m.last_members[-1]
        m.set_choice_permutations(3, "prob")
        hp = m(m.encode(prompts))
    from cove.arbiter.heads import choice_scores

    for i, p in enumerate(prompts):
        state, qs, media = d1_request(p, choice_permutations=3)
        raw = m.engine.probabilities(state, list(qs.values()), media)  # per question, presented order
        names = list(qs["choice"]["criteria"])
        reads = [dict(zip(list(qs[k]["criteria"]), raw[j])) for j, k in enumerate(qs) if k.startswith("choice")]
        z = np.array([[np.log(r[n]) - np.log1p(-r[n]) for n in names] for r in reads])  # (M, K) raw logits
        assert np.allclose(hl.choice_logits[i, :p.K].numpy(), z.mean(0), atol=1e-4)
        assert np.allclose(mem[:, i, :p.K], 1.3 * z - 0.4, atol=1e-4)
        s = choice_scores(hp, "sigmoid")[i, :p.K].detach().numpy()
        assert np.allclose(1 / (1 + np.exp(-s)), (1 / (1 + np.exp(-(1.3 * z - 0.4)))).mean(0), atol=1e-4)
    assert base.shape == hl.choice_logits.shape
    m.set_choice_permutations(1)
    with torch.no_grad():
        assert torch.allclose(m(m.encode(prompts)).choice_logits, base, atol=1e-6)


@needs_src
def test_tiny_n2_oaq_matches_system_one_and_trains(tmp_path):
    from cove.arbiter.grad_check import run
    from cove.arbiter.model_d1 import d1_request, tiny_d1_adapter

    make_synthetic(tmp_path, 6, seed=0, K=5, split="train", hw=(16, 16))
    ds = LabeledDataset(tmp_path / "train.jsonl", PromptConfig(n_frames=0))
    prompts = [ds.get(i)[0] for i in range(3)]
    m = tiny_d1_adapter(SRC, TOK, readout="oaq")
    with torch.no_grad():
        h = m(m.encode(prompts))
    for i, p in enumerate(prompts):
        state, qs, media = d1_request(p, readout="oaq")
        ans = m.engine.system_one(state, qs, media)["answers"]
        assert np.allclose(m.shipped.yesno_probs(h.choice_logits[i, :p.K].numpy()),
                           [ans[f"opt{k}"]["noul"] for k in range(p.K)], atol=1e-5)
    m.add_lora(r=4, alpha=8, dropout=0.0, target_modules=TINY_TARGETS)
    rep = run(m, ds, steps=3, lr=1e-2, ratio=10.0)
    assert rep["checks"]["grad_flow_per_question"]


@needs_src
def test_tiny_n2_rows_by_set_size(tmp_path):
    from cove.arbiter.model_d1 import tiny_d1_adapter

    make_synthetic(tmp_path, 2, seed=0, K=16, split="train", hw=(16, 16))
    p = LabeledDataset(tmp_path / "train.jsonl", PromptConfig(n_frames=0, max_options=16)).get(0)[0]
    assert p.K == 16
    two = tiny_d1_adapter(SRC, TOK, readout="oaq")
    one = tiny_d1_adapter(SRC, TOK, readout="oaq", set_size=19)
    assert len(two.encode([p]).seqs) == 2 and len(one.encode([p]).seqs) == 1
    with torch.no_grad():
        assert two(two.encode([p])).choice_logits.shape == one(one.encode([p])).choice_logits.shape == (1, 16)


def test_lagged_frames_at_runtime():
    from cove.arbiter.prompt import build_prompt, lagged_frames
    from cove.core.types import ArbiterInput, Frames, Option

    def fr(t):
        a = np.full((1, 8, 8, 3), t, np.uint8)
        return Frames(head_left=a, head_right=a, step=np.array([t]))

    hist = [fr(t) for t in (0, 6, 12, 18, 24, 30)]
    assert [int(f.step[0]) for f in lagged_frames(hist, 24)] == [6, 30]
    assert [int(f.step[0]) for f in lagged_frames(hist[:3], 24)] == [0, 12]  # episode start: the oldest held
    opts = [Option("o0", "grasp", "progress", {}, "c", "d")]
    cfg = PromptConfig(n_frames=2, stereo=False, image_hw=(8, 8), frame_lag_steps=24)
    p = build_prompt(ArbiterInput("g", "s", hist, opts, None), cfg)
    assert [int(im[0, 0, 0]) for im in p.images] == [6, 30]
    assert [int(im[0, 0, 0]) for im in build_prompt(ArbiterInput("g", "s", hist, opts, None),
                                                    replace(cfg, frame_lag_steps=None)).images] == [24, 30]


# ------------------------------------------------------------------ order-consistency regularisation
def _oc_heads(B=3, K=5, seed=0):
    from cove.arbiter.heads import HeadOutput

    g = torch.Generator().manual_seed(seed)
    z = torch.randn(B, K, generator=g, requires_grad=True)
    mask = torch.ones(B, K, dtype=torch.bool)
    yn = torch.randn(B, 3, generator=g, requires_grad=True)
    aff = torch.tensor([1.2, 0.3])
    return HeadOutput(choice_logits=z, choice_mask=mask, yesno_logits=yn, choice_affine=aff)


def test_order_consistency_zero_when_reads_agree_and_unpermutes():
    from cove.arbiter.heads import HeadOutput
    from cove.arbiter.losses import order_consistency

    h1 = _oc_heads()
    ident = [list(range(5))] * 3
    c, y = order_consistency(h1, h1, ident, "sigmoid")
    assert float(c) == 0.0 and float(y) == 0.0
    pis = [[2, 0, 4, 1, 3], [4, 3, 2, 1, 0], [0, 1, 2, 3, 4]]
    z2 = torch.stack([h1.choice_logits[i, pi] for i, pi in enumerate(pis)])  # view 2 = view 1 re-ordered
    h2 = HeadOutput(choice_logits=z2, choice_mask=h1.choice_mask, yesno_logits=h1.yesno_logits,
                    choice_affine=h1.choice_affine)
    c, y = order_consistency(h1, h2, pis, "sigmoid")
    assert abs(float(c)) < 1e-7 and float(y) == 0.0
    c_wrong, _ = order_consistency(h1, h2, ident, "sigmoid")  # wrong un-permutation -> disagreement
    assert float(c_wrong) > 1e-3
    h3 = _oc_heads(seed=1)
    c, y = order_consistency(h1, h3, pis, "sigmoid")
    (c + y).backward()
    assert float(c) > 0 and float(y) > 0
    assert h1.choice_logits.grad.abs().sum() > 0 and h3.choice_logits.grad.abs().sum() > 0
    assert h1.yesno_logits.grad.abs().sum() > 0
    p, q = torch.sigmoid(torch.tensor(0.7)), torch.sigmoid(torch.tensor(-0.4))  # closed form = KL(p||q) + KL(q||p)
    kl = lambda a, b: a * torch.log(a / b) + (1 - a) * torch.log((1 - a) / (1 - b))  # noqa: E731
    assert abs(float((p - q) * (0.7 + 0.4)) - float(kl(p, q) + kl(q, p))) < 1e-6


def test_get_pair_same_subset_other_order(tmp_path):
    make_synthetic(tmp_path, 4, seed=0, K=8, split="train", hw=(16, 16))
    ds = LabeledDataset(tmp_path / "train.jsonl", PromptConfig(n_frames=2, stereo=False, image_hw=(16, 16),
                                                               subset_min=4, subset_max=8))
    rng = np.random.default_rng(0)
    for i in range(4):
        p1, t1, p2, t2, pi = ds.get_pair(i, rng)
        assert sorted(pi) == list(range(p1.K)) and p2.K == p1.K
        assert [o.id for o in p2.options] == [p1.options[j].id for j in pi]
        assert np.array_equal(t2.q, t1.q[pi]) and np.array_equal(t2.yesno, t1.yesno)
        assert p2.images is p1.images and p2.current_option_id == p1.current_option_id
        assert p2.perm == [p1.perm[j] for j in pi]
        assert p2.question("choice").state == p1.question("choice").state
    batch = next(ds.pair_batches(2, np.random.default_rng(1)))
    prompts, ta, tb, pis = batch
    assert len(prompts) == 4 and ta.q.shape == tb.q.shape and len(pis) == 2


@needs_src
def test_tiny_order_consistency_training_from_an_adapter(tmp_path):
    from cove.arbiter.model_d1 import tiny_d1_adapter
    from cove.arbiter.train_lora import train

    make_synthetic(tmp_path, 6, seed=0, K=6, split="train", hw=(16, 16))
    make_synthetic(tmp_path, 4, seed=1, K=6, split="val", hw=(16, 16))
    base = {"prompt": {"n_frames": 0, "subset_min": 3, "subset_max": 6},
            "train": {"loss": "ce", "lr": 1e-2, "batch_size": 2, "grad_accum": 1, "max_steps": 2, "eval_every": 100,
                      "log_every": 1, "gradient_checkpointing": False, "est_sec_per_example": 0.001}}

    def args(out):
        return argparse.Namespace(train=str(tmp_path / "train.jsonl"), val=str(tmp_path / "val.jsonl"),
                                  out=str(tmp_path / out), ledger=str(tmp_path / "l.jsonl"), smoke=False,
                                  max_steps=None, tiny=False, tiny_qwen=False)

    m = tiny_d1_adapter(SRC, TOK)
    m.add_lora(r=4, alpha=8, dropout=0.0, target_modules=TINY_TARGETS)
    train(base, {"gpu": {"max_hours_per_run": 1}}, args("a"), model=m)
    m2 = tiny_d1_adapter(SRC, TOK)
    m2.add_lora(r=4, alpha=8, dropout=0.0, target_modules=TINY_TARGETS)
    cfg = json.loads(json.dumps(base))
    cfg["train"].update(init_adapter=str(tmp_path / "a" / "final"), order_consistency=1.0, lr=1e-3)
    import cove.arbiter.train_lora as tl

    sd_a = {k: v.clone() for k, v in m.lora_state_dict().items()}
    res = train(cfg, {"gpu": {"max_hours_per_run": 1}}, args("b"), model=m2)
    assert res["steps"] == 2
    log = [json.loads(l) for l in (tmp_path / "b" / "train_log.jsonl").read_text().splitlines() if '"step"' in l]
    assert all("oc_choice" in r and "oc_yesno" in r for r in log) and log[0]["oc_choice"] >= 0
    sd_b = m2.lora_state_dict()
    assert any(not torch.equal(sd_a[k], sd_b[k]) for k in sd_a if k in sd_b)  # it trained further
    assert tl  # noqa
