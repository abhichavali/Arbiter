"""Reward populations only as a fallback: trigger, ranking by the verifier-written success metric (never
reward), caps, flagging, Ember variants validated / topped up, deterministic perturbations."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from cove.coevolve.muse import MuseConfig, OpenRouterClient
from cove.coevolve.population import (EmberVariantGenerator, FallbackConfig, PerturbationGenerator, RunResult,
                                      apply_variant, run_with_fallback)
from cove.coevolve.trainers import RLSpecTrainer
from cove.planner.budget import BudgetLedger
from cove.planner.config import BudgetConfig
from cove.skills.defaults import default_library

SPEC = replace(default_library(True).spec("lift"), source="authored")
CFG = FallbackConfig(threshold=0.6, n_variants=6, variant_teacher_iters=10, variant_student_iters=5,
                     finish_teacher_iters=40, finish_student_iters=20, max_gpu_hours_per_skill=100.0,
                     max_iterations_per_skill=10_000)


class FakeTrainer:
    """success = f(first reward weight); 'reward' meta is anti-correlated (must never be used to rank)."""

    def __init__(self, first=0.2, fn=None, finish_bonus=0.3, hours=0.1):
        self.calls, self.first, self.fn, self.finish_bonus, self.hours = [], first, fn, finish_bonus, hours

    def run(self, spec, out_dir, teacher_iters, student_iters):
        self.calls.append((Path(out_dir).name, teacher_iters, student_iters, spec))
        if Path(out_dir).name == "first":
            s = self.first
        else:
            s = self.fn(spec) if self.fn else min(spec.reward[0].weight / 3.0, 1.0)
            if teacher_iters > CFG.variant_teacher_iters:
                s = min(s + self.finish_bonus, 1.0)
        return RunResult(True, s, self.hours, teacher_iters + student_iters, str(Path(out_dir) / "policy.pt"),
                         {"mean_reward": -100 * s})


def test_no_population_when_the_first_run_passes(tmp_path):
    t = FakeTrainer(first=0.9)
    rep = run_with_fallback(SPEC, t, tmp_path, CFG, PerturbationGenerator(seed=1))
    assert rep["status"] == "ok_first" and len(t.calls) == 1 and not rep["variants"]
    assert not (tmp_path / "population.jsonl").exists()


def test_population_picks_best_by_verifier_success_and_finishes_it(tmp_path):
    t = FakeTrainer(first=0.2)
    ledger = tmp_path / "gpu_ledger.jsonl"
    rep = run_with_fallback(SPEC, t, tmp_path, CFG, PerturbationGenerator(seed=1), gpu_ledger=ledger)
    rows = [json.loads(x) for x in (tmp_path / "population.jsonl").read_text().splitlines()]
    assert len(rows) == 6 == len(rep["variants"]) and all("success" in r for r in rows)
    best = max(rows, key=lambda r: r["success"])
    assert rep["best_short"]["index"] == best["index"]
    assert rep["status"] == "ok_population" and rep["winner"]["finished"] and rep["winner"]["success"] >= 0.6
    assert t.calls[-1][0] == f"variant_{best['index']}" and t.calls[-1][1] == CFG.finish_teacher_iters  # resumes
    assert all(c[3].success == SPEC.success and c[3].terminate == SPEC.terminate for c in t.calls)
    assert json.loads((tmp_path / "fallback.json").read_text())["status"] == "ok_population"
    line = json.loads(ledger.read_text().splitlines()[-1])
    assert line["job"] == "fallback:lift" and line["gpu_hours"] == 0.0 and line["fallback_gpu_hours"] > 0


def test_population_failure_is_flagged_not_looped(tmp_path):
    t = FakeTrainer(first=0.1, fn=lambda s: 0.0)
    rep = run_with_fallback(SPEC, t, tmp_path, CFG, PerturbationGenerator())
    assert rep["status"] == "flagged" and "diagnosis" in rep["flags"][0]
    assert len(t.calls) == 1 + 6  # no finishing run, no second population
    t2 = FakeTrainer(first=0.1, fn=lambda s: 0.2, finish_bonus=0.1)  # winner finishes below threshold
    rep2 = run_with_fallback(SPEC, t2, tmp_path / "b", CFG, PerturbationGenerator())
    assert rep2["status"] == "flagged" and rep2["winner"]["finished"] and len(t2.calls) == 1 + 6 + 1


def test_caps_on_variants_iterations_and_gpu_hours(tmp_path):
    t = FakeTrainer(first=0.1, hours=1.0)
    rep = run_with_fallback(SPEC, t, tmp_path, replace(CFG, n_variants=20, max_gpu_hours_per_skill=3.5),
                            PerturbationGenerator())
    assert len(rep["variants"]) == 8  # clamped to max_variants
    assert sum("skipped" in r for r in rep["variants"]) >= 5 and rep["spent"]["gpu_hours"] <= 3.5 + 1e-9
    t2 = FakeTrainer(first=0.1)
    rep2 = run_with_fallback(SPEC, t2, tmp_path / "it", replace(CFG, max_iterations_per_skill=60 + 2 * 15),
                             PerturbationGenerator())
    assert sum("skipped" not in r for r in rep2["variants"]) == 2
    assert replace(CFG, n_variants=1).n() == 4


def test_variants_only_touch_weights_and_init_mix():
    vs = PerturbationGenerator(seed=3).generate(SPEC, 6)
    assert vs and all(v.spec.success == SPEC.success and [t.term for t in v.spec.reward] == [t.term for t in SPEC.reward]
                      for v in vs)
    assert [v.spec.to_dict() for v in vs] == [v.spec.to_dict() for v in PerturbationGenerator(seed=3).generate(SPEC, 6)]
    assert len({json.dumps([t.weight for t in v.spec.reward]) for v in vs}) == 6
    with pytest.raises(ValueError):
        apply_variant(SPEC, [100.0] * len(SPEC.reward))
    with pytest.raises(ValueError):
        apply_variant(SPEC, None, {"interrupt_prob": 1.5})
    with pytest.raises(ValueError):
        apply_variant(SPEC, [1.0])


class FakeHTTP:
    def __init__(self, content):
        self.content, self.requests = content, []

    def __call__(self, url, headers, body, timeout):
        self.requests.append(json.loads(body.decode()))
        return 200, json.dumps({"choices": [{"message": {"content": self.content}}],
                                "usage": {"prompt_tokens": 500, "completion_tokens": 200}}).encode()


def test_ember_variants_are_validated_and_topped_up(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FAKEKEY0123456789abcdef")
    ledger = BudgetLedger(BudgetConfig(budget_usd=1.0, warn_fraction=0.99, ledger_path=tmp_path / "l.jsonl"))
    n = len(SPEC.reward)
    good = {"weights": [abs(t.weight) * 1.5 for t in SPEC.reward], "interrupt_prob": 0.1, "note": "more lift"}
    bad = {"weights": [1e6] * n}
    http = FakeHTTP(json.dumps({"variants": [good, bad, {"weights": [1.0]}]}))
    gen = EmberVariantGenerator(OpenRouterClient(MuseConfig(), ledger, http))
    vs = gen.generate(SPEC, 4, {"success": 0.1})
    assert len(vs) == 4 and vs[0].generator == "ember" and [v.generator for v in vs[1:]] == ["perturbation"] * 3
    assert len(gen.last["dropped"]) == 2 and vs[0].spec.init_sampler.interrupt_prob == 0.1
    sent = json.dumps(http.requests[0])
    assert SPEC.success not in sent  # the reward generator never sees the success predicate
    assert vs[0].spec.provenance["reward"].model == "meta/muse-ember" and ledger.spent > 0


def test_rl_spec_trainer_wraps_the_fallback(tmp_path):
    tr = RLSpecTrainer(FakeTrainer(first=0.2), CFG, PerturbationGenerator())
    res = tr.train(SPEC, tmp_path)
    assert res.ok and res.meta["fallback"]["status"] == "ok_population" and res.artifact.endswith("policy.pt")
    res2 = RLSpecTrainer(FakeTrainer(first=0.1, fn=lambda s: 0.0), CFG, PerturbationGenerator()).train(SPEC, tmp_path / "x")
    assert not res2.ok and "flagged" in res2.note
