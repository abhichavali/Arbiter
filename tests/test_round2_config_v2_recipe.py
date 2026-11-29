"""Round-two data configs carry the v2 branch/label recipe (configs/data_v2_fu250.yaml), except branch.rollouts
(3 instead of 4, boss 2026-11-29) and the round-two-only keys."""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
ROUND2_ONLY = {"no_progress_success_credit"}


@pytest.mark.parametrize("cfg", ["configs/round2/data.yaml", "configs/round2/data_upright_trained.yaml"])
def test_round2_branch_label_equal_v2(cfg):
    v2 = yaml.safe_load((ROOT / "configs/data_v2_fu250.yaml").read_text())
    r2 = yaml.safe_load((ROOT / cfg).read_text())
    b2, b = dict(v2["branch"]), dict(r2["branch"])
    assert b.pop("rollouts") == 3 and b2.pop("rollouts") == 4
    assert b == b2
    l2, l = dict(v2["label"]), {k: v for k, v in r2["label"].items() if k not in ROUND2_ONLY}
    assert l == l2, {k: (l.get(k), l2.get(k)) for k in set(l) | set(l2) if l.get(k) != l2.get(k)}


def test_baseline_scoring_config_is_round_one_definition():
    base = yaml.safe_load((ROOT / "configs/round2/data_baseline_scoring.yaml").read_text())
    up = yaml.safe_load((ROOT / "configs/round2/data_upright_trained.yaml").read_text())
    assert "escalate_q" not in base["label"] and "retreat_q" not in base["label"]
    lu = {k: v for k, v in up["label"].items() if k not in ("escalate_q", "retreat_q")}
    assert base["label"] == lu
    assert {k: v for k, v in base.items() if k != "label"} == {k: v for k, v in up.items() if k != "label"}
