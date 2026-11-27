"""The real d3-mini code path (Qwen3.5 backbone + code readout + LoRA) on a tiny RANDOM model, CPU."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from cove.arbiter.dataset import LabeledDataset, make_synthetic
from cove.arbiter.grad_check import run as grad_check_run
from cove.arbiter.heads import to_probs
from cove.arbiter.model import VLMArbiter, tiny_qwen_adapter
from cove.arbiter.prompt import PromptConfig, build_prompt
from cove.core.types import ArbiterInput

PCFG = PromptConfig(n_frames=1, image_hw=(64, 64))


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    d = tmp_path_factory.mktemp("q")
    return LabeledDataset(make_synthetic(d, 4, seed=0, K=5), PCFG)


@pytest.mark.parametrize("mode", ["per_question", "packed"])
@pytest.mark.parametrize("att", ["noncausal_full_attention", "causal"])
def test_readout_grad_flow_and_overfit(ds, mode, att):
    m = tiny_qwen_adapter(readout_mode=mode, attention_mode=att).add_lora(r=8, alpha=16, dropout=0.0)
    rep = grad_check_run(m, ds, steps=15, lr=3e-3, ratio=0.7)
    assert rep["checks"]["grad_flow_per_question"], rep["per_question"]
    assert rep["checks"]["lora_A_grads_after_step"]
    assert rep["checks"]["overfit"], rep["overfit"]


def test_vision_features_shared_across_rows(ds):
    m = tiny_qwen_adapter()
    p, _ = ds.get(0)
    b = m.encode([p, p])
    assert len(b.row_prompt) == 8 and b.image_grid_thw.shape[0] == 4  # 2 prompts x 2 images, not x4 rows
    h = m(b)
    assert torch.allclose(h.choice_logits[0], h.choice_logits[1], atol=1e-5)


def test_left_padding_invariance(ds):
    """A prompt's logits must not depend on what it is batched with (padding masked)."""
    m = tiny_qwen_adapter(attention_mode="noncausal_full_attention")
    m.eval()
    p0, _ = ds.get(0)
    p1, _ = ds.get(1, np.random.default_rng(3))
    with torch.no_grad():
        alone = m(m.encode([p0]))
        both = m(m.encode([p1, p0]))
    K = p0.K
    assert torch.allclose(alone.choice_logits[0, :K], both.choice_logits[1, :K], atol=1e-4)
    assert torch.allclose(alone.yesno_logits[0], both.yesno_logits[1], atol=1e-4)


def test_lora_save_load_roundtrip(ds, tmp_path):
    m = tiny_qwen_adapter(seed=1).add_lora(r=4, alpha=8, dropout=0.0)
    for n, p in m.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.1)
    with torch.no_grad():
        m.choice_affine.copy_(torch.tensor([1.5, -0.3]))
    m.save_lora(tmp_path / "lora")
    m2 = tiny_qwen_adapter(seed=1)
    m2.load_lora(tmp_path / "lora")
    p, _ = ds.get(0)
    m.eval(), m2.eval()
    with torch.no_grad():
        a, b = m(m.encode([p])), m2(m2.encode([p]))
    assert torch.allclose(a.choice_logits, b.choice_logits, atol=1e-5)
    assert torch.allclose(m2.choice_affine, torch.tensor([1.5, -0.3]))


def test_vlm_arbiter_protocol(ds):
    from cove.arbiter.dataset import load_frames
    from cove.core.types import Arbiter

    m = tiny_qwen_adapter(q_mode="softmax")
    arb = VLMArbiter(m, PCFG, {"choice": 2.0})
    assert isinstance(arb, Arbiter)
    ex, cur = ds.items[0]
    x = ArbiterInput(ex.goal, ex.subgoal, load_frames(ds.path.parent / ex.frames_path), ex.options, cur)
    o = arb.decide(x)
    assert o.option_ids == [op.id for op in ex.options]
    assert abs(o.q.sum() - 1.0) < 1e-5  # softmax mode
    assert arb.latency_stats()["n"] == 1
    arb2 = VLMArbiter(tiny_qwen_adapter(q_mode="sigmoid").add_lora(r=4), PCFG)
    o2 = arb2.decide(x)
    assert np.all((o2.q > 0) & (o2.q < 1))


@pytest.mark.parametrize("mode", ["per_question", "packed"])
def test_inference_caches_are_exact(mode):
    """Vision-feature / pixel / text / M-RoPE caches (on in VLMArbiter) must not change any output.
    Streaming: each tick one new instant, the older instant repeats (cache hit)."""
    from cove.arbiter.bench_latency import FrameStream, synthetic_options

    m_ref = tiny_qwen_adapter(readout_mode=mode, seed=3)
    m_c = tiny_qwen_adapter(readout_mode=mode, seed=3)
    cfg = PromptConfig(n_frames=2, image_hw=(64, 64))
    a_ref = VLMArbiter(m_ref, cfg, amp_dtype=None, cache=False)
    a_c = VLMArbiter(m_c, cfg, amp_dtype=None, cache=True)
    s1, s2 = FrameStream((48, 64), pool=5, seed=1), FrameStream((48, 64), pool=5, seed=1)
    opts = synthetic_options(6)
    for _ in range(4):
        x1 = ArbiterInput("g", "s", s1.window(2), opts, current_option_id="o00")
        x2 = ArbiterInput("g", "s", s2.window(2), opts, current_option_id="o00")
        o1, o2 = a_ref.decide(x1), a_c.decide(x2)
        np.testing.assert_allclose(o1.q, o2.q, atol=1e-6)
        np.testing.assert_allclose([o1.on_track, o1.goal_reached, o1.no_option],
                                   [o2.on_track, o2.goal_reached, o2.no_option], atol=1e-6)
    assert m_c.feature_cache.hits > 0 and m_c.encoder.text_cache.hits > 0


def test_packed_terse_prompt_reads_three_markers():
    m = tiny_qwen_adapter(readout_mode="packed")
    from cove.arbiter.bench_latency import synthetic_input

    full = build_prompt(synthetic_input(1, (64, 64), 8), PromptConfig(n_frames=1, image_hw=(64, 64)))
    terse = build_prompt(synthetic_input(1, (64, 64), 8),
                         PromptConfig(n_frames=1, image_hw=(64, 64), packed_style="terse"))
    bf, bt = m.encode([full]), m.encode([terse])
    assert len(bt.readouts) == 4 and bt.n_tokens < bf.n_tokens
    h = m(bt)
    assert h.choice_logits.shape == (1, 8) and torch.isfinite(h.yesno_logits).all()


def test_resize_memo_follows_the_frames_object():
    from cove.arbiter.prompt import frames_to_images
    from cove.core.types import Frames

    rng = np.random.default_rng(0)
    f = Frames(rng.integers(0, 255, (1, 48, 64, 3), dtype=np.uint8), rng.integers(0, 255, (1, 48, 64, 3), dtype=np.uint8))
    cfg = PromptConfig(n_frames=1, image_hw=(32, 32))
    a = frames_to_images([f], cfg)
    b = frames_to_images([f], cfg)
    assert a[0] is b[0]  # memo hit
    f.head_left = rng.integers(0, 255, (1, 48, 64, 3), dtype=np.uint8)  # new array object -> recomputed
    c = frames_to_images([f], cfg)
    assert c[0] is not a[0] and not np.array_equal(c[0], a[0])
