import numpy as np

from cove.arbiter.prompt import (D3_CLOSING_LINE, PromptConfig, build_prompt, d3_messages, d3_user_prompt,
                                 packed_user_text, targets_for)
from cove.core.types import ESCALATE_SKILL, SAFE_SKILL, ArbiterInput, Frames, Option


def _input(K=12, cur="o03"):
    rng = np.random.default_rng(0)
    frames = [Frames(rng.integers(0, 255, (1, 30, 40, 3), dtype=np.uint8),
                     rng.integers(0, 255, (1, 30, 40, 3), dtype=np.uint8)) for _ in range(3)]
    opts = [Option(f"o{i:02d}", "grasp", "progress", {"obj": f"b{i}"}, f"Grasp block {i}", f"holding(b{i})")
            for i in range(K - 2)]
    opts += [Option(f"o{K-2:02d}", SAFE_SKILL, "recovery", {}, "Retreat and hold", "true"),
             Option(f"o{K-1:02d}", ESCALATE_SKILL, "escalate", {}, "Ask planner", "true")]
    return ArbiterInput("goal text", "subgoal text", frames, opts, cur)


def test_inference_prompt_deterministic_and_ordered():
    x = _input()
    cfg = PromptConfig(n_frames=2, image_hw=(32, 32))
    p1, p2 = build_prompt(x, cfg), build_prompt(x, cfg)
    assert p1.option_ids == [o.id for o in x.options] == p2.option_ids
    assert len(p1.images) == 4 and p1.images[0].shape == (32, 32, 3)
    assert np.array_equal(p1.images[0], np.asarray(p2.images[0]))
    assert [q.key for q in p1.questions] == ["choice", "on_track", "goal_reached", "no_option"]


def test_training_prompt_deterministic_under_seed():
    x = _input(K=20)
    cfg = PromptConfig(image_hw=(16, 16), subset_min=4, subset_max=10)
    a = build_prompt(x, cfg, np.random.default_rng(7))
    b = build_prompt(x, cfg, np.random.default_rng(7))
    c = build_prompt(x, cfg, np.random.default_rng(8))
    assert a.option_ids == b.option_ids and a.question("choice").user_text() == b.question("choice").user_text()
    assert a.option_ids != c.option_ids
    for p in (a, c):
        assert 4 <= p.K <= 10
        assert "o03" in p.option_ids  # current kept
        skills = {o.skill for o in p.options}
        assert SAFE_SKILL in skills and ESCALATE_SKILL in skills
        assert [x.options[i].id for i in p.perm] == p.option_ids


def test_shuffle_varies_order_across_draws():
    x = _input(K=8)
    cfg = PromptConfig(image_hw=(16, 16), subset_min=8, subset_max=8)
    rng = np.random.default_rng(0)
    orders = {tuple(build_prompt(x, cfg, rng).option_ids) for _ in range(20)}
    assert len(orders) > 10


def test_d3_contract_strings():
    t = d3_user_prompt("S", "Q?", ["x", "y"], ["A", "B"])
    assert t == "State:\nS\n\nQuestion:\nQ?\n\nOptions:\nA: x\nB: y\n\n" + D3_CLOSING_LINE
    assert d3_user_prompt("", "Q?", ["x"], ["A"]).startswith("State:\n(empty)\n")
    p = build_prompt(_input(), PromptConfig(image_hw=(16, 16)))
    msgs = d3_messages(p.questions[1], n_images=4)
    assert msgs[0]["role"] == "system" and [c["type"] for c in msgs[1]["content"]] == ["image"] * 4 + ["text"]
    assert "A: No" in msgs[1]["content"][-1]["text"] and "B: Yes" in msgs[1]["content"][-1]["text"]


def test_packed_text_has_one_marker_per_yesno():
    p = build_prompt(_input(), PromptConfig(image_hw=(16, 16)))
    t = packed_user_text(p, "<M>")
    assert t.count("<M>") == 3 and t.endswith(D3_CLOSING_LINE)


def test_targets_follow_permutation_and_subset_no_option():
    x = _input(K=10)
    q_hat = np.linspace(0, 0.9, 10).astype(np.float32)
    q_hat[-2:] = [0.3, 0.05]  # fallback skills
    cfg = PromptConfig(image_hw=(16, 16), subset_min=4, subset_max=4)
    for seed in range(10):
        p = build_prompt(x, cfg, np.random.default_rng(seed))
        t = targets_for(p, q_hat, 0.8, 0.0, 0.0, full_options=x.options)
        assert np.allclose(t.q, q_hat[p.perm])
        best_full = q_hat[:8].max()
        shown = [q_hat[i] for i in p.perm if i < 8]
        if max(shown) < best_full:
            assert t.yesno[2] >= 1 - max(shown) - 1e-6
        else:
            assert t.yesno[2] == 0.0
    p = build_prompt(ArbiterInput("g", "s", x.frames, x.options, None), PromptConfig(image_hw=(16, 16)))
    t = targets_for(p, q_hat, float("nan"), 1.0, 0.0)
    assert not t.yesno_valid[0] and t.yesno_valid[1]
