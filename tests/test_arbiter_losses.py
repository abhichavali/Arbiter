import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cove.arbiter.heads import HeadOutput, TargetBatch, to_probs
from cove.arbiter.losses import LossWeights, brier_loss, brier_terms, collate_targets
from cove.arbiter.prompt import PromptTargets


def _head(z, K, yn):
    z = torch.tensor(z, dtype=torch.float32)
    mask = torch.arange(z.shape[1])[None] < torch.tensor(K)[:, None]
    return HeadOutput(choice_logits=z, choice_mask=mask, yesno_logits=torch.tensor(yn, dtype=torch.float32))


def test_perfect_prediction_zero_loss():
    big = 40.0
    h = _head([[big, -big, 0.0], [-big, big, big]], [2, 3], [[big, -big, big], [-big, -big, -big]])
    t = TargetBatch(q=torch.tensor([[1.0, 0.0, 0.3], [0.0, 1.0, 1.0]]),
                    mask=torch.tensor([[True, True, False], [True, True, True]]),
                    yesno=torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]]))
    lo = brier_loss(h, t, "sigmoid")
    assert float(lo.total) < 1e-8


def test_masked_entries_ignored_and_per_prompt_mean():
    # prompt 0: K=1, prompt 1: K=3; garbage in masked slot must not matter
    h1 = _head([[0.0, 123.0, -50.0], [0.0, 0.0, 0.0]], [1, 3], [[0, 0, 0], [0, 0, 0]])
    h2 = _head([[0.0, -9.0, 77.0], [0.0, 0.0, 0.0]], [1, 3], [[0, 0, 0], [0, 0, 0]])
    t = TargetBatch(q=torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
                    mask=torch.tensor([[True, False, False], [True, True, True]]),
                    yesno=torch.zeros(2, 3))
    a = brier_terms(h1, t, "sigmoid")["choice"]
    b = brier_terms(h2, t, "sigmoid")["choice"]
    assert torch.allclose(a, b)
    # p = 0.5 everywhere: prompt0 SE=0.25, prompt1 mean SE=0.25 -> 0.25
    assert abs(float(a) - 0.25) < 1e-6


def test_invalid_yesno_masked():
    h = _head([[0.0]], [1], [[100.0, 0.0, 0.0]])
    t = TargetBatch(q=torch.tensor([[0.5]]), mask=torch.tensor([[True]]), yesno=torch.tensor([[0.0, 0.5, 0.5]]),
                    yesno_valid=torch.tensor([[False, True, True]]))
    terms = brier_terms(h, t, "sigmoid")
    assert terms["on_track"] is None
    assert abs(float(terms["goal_reached"])) < 1e-6


def test_softmax_mode_sums_to_one_and_grad():
    z = torch.randn(3, 5, requires_grad=True)
    mask = torch.arange(5)[None] < torch.tensor([2, 5, 3])[:, None]
    h = HeadOutput(z, mask, torch.zeros(3, 3))
    q, _ = to_probs(h, "softmax")
    assert torch.allclose(q.sum(-1), torch.ones(3), atol=1e-6)
    assert (q[~mask] == 0).all()
    t = collate_targets([PromptTargets(np.ones(k, np.float32) / k, np.zeros(3, np.float32), np.ones(3, bool))
                         for k in (2, 5, 3)], Kmax=5)
    brier_loss(h, t, "softmax", LossWeights()).total.backward()
    assert z.grad.abs().sum() > 0


def test_collate_variable_K():
    ts = [PromptTargets(np.array([0.2, 0.8], np.float32), np.array([1, 0, 0], np.float32), np.ones(3, bool)),
          PromptTargets(np.array([0.1, 0.2, 0.3, 0.4], np.float32), np.array([0, 1, 0], np.float32), np.ones(3, bool))]
    tb = collate_targets(ts)
    assert tb.q.shape == (2, 4)
    assert tb.mask.sum().item() == 6
