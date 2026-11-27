import numpy as np

from cove.eval.metrics import arbiter_metrics, brier, ece, regret, reliability, top1_accuracy


def test_ece_perfect_and_bad():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(float)
    assert ece(p, y) < 0.02
    assert ece(np.full(1000, 0.9), np.zeros(1000)) > 0.85
    assert ece(np.array([0.3, 0.7]), np.array([0.3, 0.7])) < 1e-9  # soft labels


def test_brier_and_mask():
    p = np.array([[0.5, 0.9], [0.1, 0.2]])
    y = np.array([[1.0, 0.0], [0.0, 1.0]])
    m = np.array([[True, False], [True, False]])
    assert np.isclose(brier(p, y, m), (0.25 + 0.01) / 2)


def test_top1_and_regret():
    q_hat = np.array([[0.1, 0.9, 0.5], [0.8, 0.2, 0.7], [0.4, 0.4, 0.1]])
    q_pred = np.array([[0.0, 1.0, 0.0], [0.1, 0.2, 0.9], [0.0, 0.9, 0.0]])
    assert np.isclose(top1_accuracy(q_pred, q_hat), 2 / 3)
    assert np.allclose(regret(q_pred, q_hat), [0.0, 0.1, 0.0])
    m = np.array([[True, False, True]] * 3)
    assert np.allclose(regret(q_pred, q_hat, m), [0.4, 0.1, 0.0])  # option 1 masked out


def test_reliability_and_bundle():
    r = reliability(np.array([0.05, 0.15, 0.95]), np.array([0, 1, 1]), n_bins=10)
    assert r.count.sum() == 3 and r.count[0] == 1 and r.count[9] == 1
    out = arbiter_metrics(np.array([[0.2, 0.8]]), np.array([[0.0, 1.0]]), np.ones((1, 2), bool),
                          np.array([[0.5, 0.5, 0.5]]), np.array([[1, 0, 1]]))
    assert out["choice"]["top1"] == 1.0 and "reliability" in out["no_option"]
