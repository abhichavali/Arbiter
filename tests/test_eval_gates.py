"""Gates table from synthetic result JSONs (pass / fail / not-run), decomposition, report refusal."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cove.eval.experiments import SCHEMA, load_eval_config
from cove.eval.gates import CLASSES, classify_failure, decompose, evaluate_gates, load_results, main as gates_main
from cove.eval.report import build, main as report_main

G = load_eval_config()["gates"]


def _res(exp, body, backend="isaac", smoke=False):
    return {"schema": SCHEMA, "experiment": exp, "backend": backend, "smoke": smoke,
            "finding": backend != "mock" and not smoke, **body}


def _ci(m, lo=None, hi=None, n=40):
    return {"mean": m, "ci95": [m - 0.05 if lo is None else lo, m + 0.05 if hi is None else hi], "n": n}


def write_all(d: Path, good: bool, backend="isaac") -> Path:
    d.mkdir(parents=True, exist_ok=True)
    rs = [
        _res("fidelity", {"summary": {"max_divergence": 1e-4 if good else 5e-2, "tol": 1e-3, "pass": good}}, backend),
        _res("latency", {"summary": {"arbiter_p95_ms": {"cove_arbiter": 60.0 if good else 140.0}}}, backend),
        _res("calibration", {"summary": {
            "paired_top1": {"cove_arbiter - zero_shot_d3": _ci(0.2, 0.1, 0.3) if good else _ci(-0.02, -0.1, 0.06)},
            "ece": {"cove_arbiter": {"choice": 0.04, "on_track": 0.06, "goal_reached": 0.03,
                                     "no_option": 0.05 if good else 0.2}}}}, backend),
        _res("disturbance_recovery", {"paired": {"cove_arbiter - greedy_foresight": {
            "success": _ci(0.15) if good else _ci(0.04)}}}, backend),
        _res("generalization", {"summary": {"corruption": {"cove_arbiter": {
            "worst_drop": 0.05 if good else 0.25, "worst": "motion_blur@3", "clean_top1": 0.7, "max_severity": 3}}}},
            backend),
    ]
    for r in rs:
        (d / f"{r['experiment']}.json").write_text(json.dumps(r))
    return d


def status(rows):
    return {r["gate"]: r["status"] for r in rows}


def test_gates_pass_fail_not_run(tmp_path):
    ok = status(evaluate_gates(load_results(write_all(tmp_path / "ok", True)), G))
    assert set(ok.values()) == {"pass"} and len(ok) == 6
    bad = status(evaluate_gates(load_results(write_all(tmp_path / "bad", False)), G))
    assert set(bad.values()) == {"fail_pending_sweep"}  # DECISIONS #18: tune on validation first
    # not run: nothing there; or zero-shot missing
    none = status(evaluate_gates({}, G))
    assert set(none.values()) == {"not_run"}
    part = load_results(write_all(tmp_path / "part", True))
    del part["calibration"]["summary"]["paired_top1"]["cove_arbiter - zero_shot_d3"]
    del part["latency"]
    st = status(evaluate_gates(part, G))
    assert st["lora_beats_zero_shot"] == "not_run" and st["arbiter_latency"] == "not_run" and st["kill_test"] == "pass"


def test_gates_ignore_mock_and_exit_codes(tmp_path):
    mock = status(evaluate_gates(load_results(write_all(tmp_path / "m", False, backend="mock")), G))
    assert set(mock.values()) == {"not_run"}
    allow = status(evaluate_gates(load_results(write_all(tmp_path / "m", False, backend="mock")), G, allow_mock=True))
    assert set(allow.values()) == {"fail_pending_sweep"}
    assert gates_main(["--results", str(write_all(tmp_path / "ok2", True))]) == 0
    bad = write_all(tmp_path / "bad2", False)
    assert gates_main(["--results", str(bad)]) == 3  # sweep pending: not yet a stop-and-ask
    _sweep(bad, "kill_test", completed=True)
    assert gates_main(["--results", str(bad)]) == 1  # failed after a completed sweep: stop and ask
    assert gates_main(["--results", str(tmp_path / "m")]) == 0  # mock never fails a gate (not a finding)


def _sweep(d: Path, gate: str, completed=True, stopped=None, backend="isaac"):
    sw = {"schema": "cove.eval.sweep/v1", "gate": gate, "backend": backend, "smoke": False, "completed": completed,
          "stopped": stopped, "chosen": "frames4", "ranked": [{"variant": "frames4", "set": {"loop.n_frames": 4},
                                                              "metric": 0.05, "retrained": True}],
          "final": {"variant": "frames4", "metric_test": 0.04}, "cost": {"hours": 1.0, "api_usd": 0.0}}
    (d / f"sweep_{gate}.json").write_text(json.dumps(sw))


def test_sweep_statuses_and_val_results_ignored(tmp_path):
    from cove.eval.sweep import load_sweeps, variant_overrides

    d = write_all(tmp_path / "s", False)
    _sweep(d, "kill_test", completed=True)
    _sweep(d, "ece", completed=False, stopped="budget")
    _sweep(d, "corrupted_frames", completed=True, backend="mock")  # mock sweeps never count
    st = status(evaluate_gates(load_results(d), G, sweeps=load_sweeps(d)))
    assert st["kill_test"] == "fail_after_sweep" and st["ece"] == "fail_after_sweep"
    assert st["corrupted_frames"] == "fail_pending_sweep" and st["arbiter_latency"] == "fail_pending_sweep"
    # a validation-split variant result never feeds a gate
    v = _res("disturbance_recovery", {"split": "val", "variant": "x", "paired": {
        "cove_arbiter - greedy_foresight": {"success": _ci(0.9)}}})
    (d / "disturbance_recovery__x.json").write_text(json.dumps(v))
    assert load_results(d)["disturbance_recovery"]["paired"]["cove_arbiter - greedy_foresight"]["success"]["mean"] == 0.04
    over, retrain = variant_overrides({"loop.n_frames": 4, "arbiter.switching.margin": 0.1})
    assert over == {"loop": {"n_frames": 4}, "arbiter_overrides": {"switching": {"margin": 0.1}}} and not retrain
    over, retrain = variant_overrides({"label.w_success": 0.6, "arbiter.lora.r": 32})
    assert over["label_overrides"] == {"w_success": 0.6} and retrain
    text, refused = build([d], G)
    assert "frames4" in text and "CHOSEN" in text and any("mock" in w for _, w in refused)


def test_kill_test_margin_and_ci():
    r = {"disturbance_recovery": _res("disturbance_recovery", {"paired": {
        "cove_arbiter - greedy_foresight": {"success": _ci(0.12, 0.01, 0.2)}}})}
    assert status(evaluate_gates(r, G))["kill_test"] == "pass"
    assert status(evaluate_gates(r, {**G, "kill_require_ci": True}))["kill_test"] == "fail_pending_sweep"


def _trace(*recs):
    return {"ticks": [{"t": i, **r} for i, r in enumerate(recs)]}


def test_decomposition_classes_sum_to_failures():
    sk = ["grasp", "lift", "retreat_and_hold", "escalate_replan"]
    vocab = _trace({"a": "interrupt", "k": 0, "skills": sk, "oracle_q": [0.1, 0.2, 0.9, 0.8]})
    select = _trace({"a": "interrupt", "k": 0, "skills": sk, "oracle_q": [0.1, 0.8, 0.3, 0.0]})
    escal = _trace({"a": "escalate", "k": None, "skills": sk, "oracle_q": [0.7, 0.1, 0.3, 0.0]})
    execu = _trace({"a": "interrupt", "k": 1, "skills": sk, "oracle_q": [0.1, 0.8, 0.3, 0.0]},
                   {"a": "continue"}, {"a": "interrupt", "k": 0, "skills": sk, "oracle_q": [0.6, 0.1, 0.3, 0.0]})
    unattr = _trace({"a": "continue"})
    assert classify_failure(vocab) == "vocabulary" and classify_failure(select) == "selection"
    assert classify_failure(escal) == "selection" and classify_failure(execu) == "execution"
    assert classify_failure(unattr) == "unattributed"
    traces = [vocab, select, escal, execu, unattr, execu]
    outs = [{"episode_id": f"e{i}", "success": i == 5} for i in range(6)]
    d = decompose(outs, traces)
    assert d["failures"] == 5 and sum(d["counts"].values()) == 5 and set(d["counts"]) == set(CLASSES)
    assert d["counts"] == {"vocabulary": 1, "selection": 2, "execution": 1, "unattributed": 1}


def test_report_refuses_mock_and_fills_real(tmp_path):
    text, refused = build([write_all(tmp_path / "mock", True, backend="mock")], G)
    assert len(refused) == 5 and all("mock" in why for _, why in refused)
    assert "not run" in text and "0.15" not in text and "15.0 [" not in text
    real = write_all(tmp_path / "real", True)
    text2, refused2 = build([real], G)
    assert not refused2 and "| kill_test | PASS |" in text2
    out = tmp_path / "R.md"
    assert report_main(["--template", "--out", str(out)]) == 0
    t = out.read_text()
    i8, i1 = t.index("## 8. Skill abstraction level"), t.index("## 1. Disturbance recovery")
    assert t.index("## Go/no-go gates") < i8 < i1 and "PASS" not in t


def test_report_keeps_hand_written_notes(tmp_path):
    from cove.eval.report import NOTES_BEGIN, NOTES_END

    out = tmp_path / "R.md"
    assert report_main(["--template", "--out", str(out)]) == 0
    t = out.read_text()
    assert NOTES_BEGIN in t and NOTES_END in t
    out.write_text(t.replace("_No notes yet._", "First Isaac fidelity PASS is void (DECISIONS #20)."))
    assert report_main(["--template", "--out", str(out)]) == 0
    assert "First Isaac fidelity PASS is void" in out.read_text()
