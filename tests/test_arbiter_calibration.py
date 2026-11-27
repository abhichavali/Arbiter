import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cove.arbiter.calibration import (LogitSet, apply_temperatures, fit_temperatures, load_temperatures,
                                      save_temperatures)
from cove.eval.metrics import ece


def _synthetic(n=4000, K=6, scale=3.0, seed=0, q_mode="sigmoid"):
    rng = np.random.default_rng(seed)
    true = rng.normal(0, 1.5, size=(n, K))
    y = (rng.random((n, K)) < 1 / (1 + np.exp(-true))).astype(np.float64)
    mask = np.ones((n, K), bool)
    mask[: n // 2, K - 2:] = False  # variable K
    yn_true = rng.normal(0, 1.5, size=(n, 3))
    yn_y = (rng.random((n, 3)) < 1 / (1 + np.exp(-yn_true))).astype(np.float64)
    return LogitSet(choice=true * scale, mask=mask, q=y, yesno=yn_true * np.array([scale, 0.5, 2.0]),
                    yesno_y=yn_y, yesno_valid=np.ones((n, 3), bool), q_mode=q_mode)


@pytest.mark.parametrize("objective", ["nll", "brier"])
def test_refit_improves_ece(objective):
    ls = _synthetic()
    q0, yn0 = apply_temperatures(ls, {})
    temps = fit_temperatures(ls, objective)
    q1, yn1 = apply_temperatures(ls, temps)
    e0, e1 = ece(q0, ls.q, ls.mask), ece(q1, ls.q, ls.mask)
    assert e1 < e0 * 0.5, (e0, e1)
    assert e1 < 0.03
    assert abs(temps["choice"] - 3.0) < 0.4
    assert abs(temps["on_track"] - 3.0) < 0.5
    assert abs(temps["goal_reached"] - 0.5) < 0.15
    for j in range(3):
        assert ece(yn1[:, j], ls.yesno_y[:, j]) <= ece(yn0[:, j], ls.yesno_y[:, j]) + 1e-3


def test_softmax_mode_refit():
    rng = np.random.default_rng(1)
    n, K = 3000, 5
    true = rng.normal(0, 1.0, (n, K))
    p = np.exp(true) / np.exp(true).sum(-1, keepdims=True)
    winner = np.array([rng.choice(K, p=pi) for pi in p])
    y = np.eye(K)[winner]
    ls = LogitSet(choice=true * 4.0, mask=np.ones((n, K), bool), q=y, yesno=np.zeros((n, 3)),
                  yesno_y=np.zeros((n, 3)), yesno_valid=np.ones((n, 3), bool), q_mode="softmax")
    temps = fit_temperatures(ls, "nll")
    assert abs(temps["choice"] - 4.0) < 0.6
    q0, _ = apply_temperatures(ls, {})
    q1, _ = apply_temperatures(ls, temps)
    assert ece(q1, y) < ece(q0, y)


def test_save_load(tmp_path):
    t = {"choice": 1.7, "on_track": 0.9, "goal_reached": 1.1, "no_option": 2.0}
    save_temperatures(t, tmp_path / "t.json", {"val": "x"})
    assert load_temperatures(tmp_path / "t.json") == pytest.approx(t)
