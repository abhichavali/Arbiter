"""Write docs/gates_manual.json: the go/no-go gates that were measured outside the result-JSON schema, read
from their files (never typed in). cove.eval.report uses these rows only where its own gate reads not_run.

    python scripts/remote/gate_sources.py [--latency remote_backup/runs/arbiter_meta/latency_v4b_proprio.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
B = REPO / "remote_backup"


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fidelity", default=str(B / "data/v1/reports/fidelity_strat_v2.json"))
    ap.add_argument("--latency", default=str(B / "runs/arbiter_meta/latency_v4b_proprio.json"))
    ap.add_argument("--latency-unresolved", action="store_true", help="mark latency UNRESOLVED (short run)")
    ap.add_argument("--calibration", default=str(B / "runs/eval/m5/calibration.json"))
    ap.add_argument("--val-metrics", default=str(B / "runs/arbiter_meta/lora_r16_v4b_proprio/val_metrics.json"))
    ap.add_argument("--kill-r2", default=str(REPO / "runs/eval/test_r2_merged/disturbance_recovery__test_r2_r2b_vs_greedy.json"))
    ap.add_argument("--out", default=str(REPO / "docs/gates_manual.json"))
    a = ap.parse_args()
    rows = []
    # fidelity (stratified replays, slots 1-7)
    f = Path(a.fidelity)
    s = json.loads(f.read_text())["summary"]["ALL"]
    tol_mm = 5.0
    rows.append({"gate": "branching_fidelity", "status": "fail" if s["max_mm"] > tol_mm else "pass",
                 "value": {"max_mm": round(s["max_mm"], 1), "median_mm": round(s["median_mm"], 2),
                           "p90_mm": round(s["p90_mm"], 1), "frac_gt_5mm": round(s["frac_gt_5mm"], 3),
                           "frac_qualitative": round(s["frac_qualitative"], 3)},
                 "threshold": "max <= 5 mm", "what": f"stratified replays, n={s['n']}, env slots 1-7",
                 "source": rel(f), "decisions": "#39"})
    # latency (v4b + proprio line, quiet GPU)
    f = Path(a.latency)
    j = json.loads(f.read_text())
    r = j["rows"][0]
    quiet = not j["gpu_sharing_before"].get("apps")
    st = "unresolved" if a.latency_unresolved else ("pass" if r["p95_ms"] <= 80 else "fail")
    rows.append({"gate": "arbiter_latency", "status": st,
                 "value": {"p50_ms": r["p50_ms"], "p95_ms": r["p95_ms"], "tokens": r["tokens"]},
                 "threshold": "p95 <= 80.0 ms",
                 "what": (f"v4b (images + proprioception), bench_latency packed terse N=2 mono 256 K=16, "
                          f"{'quiet GPU' if quiet else 'GPU SHARED'} before the run"
                          + ("; short run (60 iters), rerun pending" if a.latency_unresolved else "")),
                 "source": rel(f), "decisions": "#79 (600-iteration rerun)" if "600" in f.name else "#79"})
    # LoRA vs zero-shot (v1 on test labels; no zero-shot run exists on v4b's set)
    f = Path(a.calibration)
    pd = json.loads(f.read_text())["summary"]["paired_top1"]["cove_arbiter - zero_shot_d3"]
    rows.append({"gate": "lora_beats_zero_shot", "status": "pass" if pd["ci95"][0] > 0 else "fail",
                 "value": {"mean": round(pd["mean"], 3), "ci95": [round(x, 3) for x in pd["ci95"]], "n": pd["n"]},
                 "threshold": "top-1 gain CI low > 0.0",
                 "what": "Arbiter v1 vs zero-shot d3-mini, test labels (not re-run for v4b)",
                 "source": rel(f), "decisions": "#38"})
    # ECE per question, v4b, calibrated (temperatures fit on the same val rows: in-sample)
    f = Path(a.val_metrics)
    c = json.loads(f.read_text())["calibrated"]
    e = {q: round(c[q]["ece"], 3) for q in ("choice", "on_track", "goal_reached", "no_option")}
    rows.append({"gate": "ece", "status": "pass" if all(v < 0.1 for v in e.values()) else "fail", "value": e,
                 "threshold": "< 0.1 per question",
                 "what": "v4b on merged_v3 val (917), after per-question temperatures fit on the same rows (in-sample)",
                 "source": rel(f), "decisions": "#74"})
    # round-two kill test (derived merged file of the 10 final block results)
    f = Path(a.kill_r2)
    if f.exists():
        p = json.loads(f.read_text())["paired"]["cove_arbiter - greedy_foresight"]["success"]
        ok = p["mean"] >= 0.10 and p["ci95"][0] > 0
        rows.append({"gate": "kill_test_round2", "status": "pass" if ok else "fail",
                     "value": {"mean": round(p["mean"], 3), "ci95": [round(x, 3) for x in p["ci95"]], "n": p["n"]},
                     "threshold": "diff >= 0.1 and CI excludes 0 (pre-declared C1)",
                     "what": "round two, r2b vs greedy, crossed 4x5, seeds 2000400..2000599 (2,000-resample CI; primary 20,000-resample CI [+0.140, +0.300] from final_analysis_r2.py)",
                     "source": rel(f), "decisions": "#100-#106"})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"written_by": "scripts/remote/gate_sources.py", "rows": rows}, indent=1))
    for r in rows:
        print(r["gate"], r["status"], r["value"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
