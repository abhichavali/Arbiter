"""Go/no-go gates from result JSONs + error decomposition (README step 7).

    python -m cove.eval.gates --results runs/eval/<run> [--config configs/eval.yaml] [--allow-mock] [--json out]

Prints a gate table (thresholds from configs/eval.yaml ``gates:``). Statuses (DECISIONS #18):
``pass`` | ``not_run`` | ``fail_pending_sweep`` (failed; no completed tuning sweep yet: run
``python -m cove.eval.run --sweep configs/sweeps/<gate>.yaml`` on the validation split) |
``fail_after_sweep`` (failed with the variant chosen on validation after a completed sweep, or the
sweep stopped on its GPU/API budget: STOP AND ASK the user). Exit codes: 0 ok, 3 a sweep is pending,
1 stop-and-ask. backend=mock (or smoke) results and sweeps never count unless ``--allow-mock``.
Validation-split (sweep variant) results are never used for gates.

Gates
-----
1 branching_fidelity   fidelity.json: max replay divergence <= fidelity_tol_m
2 arbiter_latency      latency.json: Arbiter p95 (fastest rate) <= latency_p95_ms
3 lora_beats_zero_shot calibration.json: paired top-1 (method - zero_shot_d3) CI lower bound > min gain
4 kill_test            disturbance_recovery.json: paired task success (method - greedy_foresight) mean
                       >= kill_margin (and CI lower >= margin if kill_require_ci)
5 ece                  calibration.json: ECE < ece_max for every question in ece_questions
6 corrupted_frames     generalization.json: worst top-1 drop (severity <= max) <= corrupted_max_drop

Decomposition (per FAILED episode, using the oracle Q-hat recorded at option starts / escalations):
the first decision where no offered option is good (max non-mandatory Q-hat < good_thresh) ->
``vocabulary``; else the first decision where a good option was offered but the chosen one was not
good (or the controller escalated) -> ``selection``; if every recorded choice was good ->
``execution``; no oracle record -> ``unattributed``. Classes sum to the number of failures.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

from cove.core.types import ESCALATE_SKILL, SAFE_SKILL

GATES = ("branching_fidelity", "arbiter_latency", "lora_beats_zero_shot", "kill_test", "ece", "corrupted_frames")
CLASSES = ("vocabulary", "selection", "execution", "unattributed")


# --------------------------------------------------------------------------
# Decomposition
# --------------------------------------------------------------------------
def classify_failure(trace: dict[str, Any], good: float = 0.5) -> str:
    recs = [k for k in trace.get("ticks", []) if "oracle_q" in k]
    if not recs:
        return "unattributed"
    for r in recs:
        q, sk = r["oracle_q"], r.get("skills") or []
        body = [v for v, s in zip(q, sk) if s not in (SAFE_SKILL, ESCALATE_SKILL)] if sk else list(q)
        if not body or max(body) < good:
            return "vocabulary"
        k = r.get("k")
        if r["a"] == "escalate" or k is None or (sk and sk[k] == ESCALATE_SKILL) or q[k] < good:
            return "selection"
    return "execution"


def decompose(outcomes: Sequence[dict], traces: Sequence[dict], good: float = 0.5) -> dict[str, Any]:
    counts = {c: 0 for c in CLASSES}
    per = {}
    for o, t in zip(outcomes, traces):
        if o["success"]:
            continue
        c = classify_failure(t, good)
        counts[c] += 1
        per[o["episode_id"]] = c
    n_fail = sum(1 for o in outcomes if not o["success"])
    assert sum(counts.values()) == n_fail
    return {"failures": n_fail, "counts": counts,
            "fractions": {c: (v / n_fail if n_fail else 0.0) for c, v in counts.items()}, "per_episode": per,
            "good_thresh": good}


# --------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------
def load_results(results: str | Path | Sequence[str | Path]) -> dict[str, dict]:
    paths: list[Path] = []
    for r in ([results] if isinstance(results, (str, Path)) else list(results)):
        p = Path(r)
        paths += sorted(p.glob("*.json")) if p.is_dir() else [p]
    out = {}
    for p in paths:
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and d.get("schema", "").startswith("cove.eval.result") \
                and d.get("split", "test") == "test":  # sweep variants (validation) never feed a gate
            d["_path"] = str(p)
            out[d["experiment"]] = d
    return out


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _row(gate: str, status: str, value: Any = None, threshold: Any = None, note: str = "", source: str = "") -> dict:
    return {"gate": gate, "status": status, "value": value, "threshold": threshold, "note": note, "source": source}


def apply_sweeps(rows: list[dict], sweeps: dict[str, dict] | None, allow_mock: bool = False) -> list[dict]:
    """fail -> fail_pending_sweep / fail_after_sweep (DECISIONS #18)."""
    for r in rows:
        sw = (sweeps or {}).get(r["gate"])
        if sw is not None and (sw.get("backend") == "mock" or sw.get("smoke")) and not allow_mock:
            sw = None
        if sw is not None:
            r["sweep"] = {"chosen": sw.get("chosen"), "completed": sw.get("completed"), "stopped": sw.get("stopped"),
                          "n_variants": len(sw.get("ranked", [])), "path": sw.get("_path")}
            if sw.get("stopped") == "budget":
                r["status"] = "fail_after_sweep" if r["status"] in ("fail", "not_run") else r["status"]
                r["note"] = (r["note"] + "; " if r["note"] else "") + "sweep stopped on its GPU/API budget"
                continue
        if r["status"] != "fail":
            continue
        if sw is not None and sw.get("completed"):
            r["status"] = "fail_after_sweep"
            r["note"] = (r["note"] + "; " if r["note"] else "") + f"chosen variant {sw.get('chosen')!r}"
        else:
            r["status"] = "fail_pending_sweep"
            r["note"] = (r["note"] + "; " if r["note"] else "") + f"run configs/sweeps/{r['gate']}.yaml on val"
    return rows


def evaluate_gates(results: dict[str, dict], gcfg: dict, allow_mock: bool = False,
                   sweeps: dict[str, dict] | None = None) -> list[dict]:
    return apply_manual(apply_sweeps(_evaluate_gates(results, gcfg, allow_mock), sweeps, allow_mock),
                        gcfg.get("_manual_rows"))


def apply_manual(rows: list[dict], manual: Sequence[dict] | None) -> list[dict]:
    """Gates measured outside the result-JSON schema (docs/gates_manual.json, written from files by
    scripts/remote/gate_sources.py) fill rows that would otherwise read not_run; marked MANUAL with source."""
    by = {m["gate"]: m for m in (manual or [])}
    out = []
    for r in rows:
        m = by.get(r["gate"])
        if m is not None and r["status"] == "not_run":
            r = _row(r["gate"], m["status"], m.get("value"), m.get("threshold") or r["threshold"],
                     f"MANUAL: {m.get('what', '')} [source {m.get('source', '?')}; DECISIONS {m.get('decisions', '-')}]",
                     m.get("source", ""))
        out.append(r)
    seen = {r["gate"] for r in rows}
    for m in manual or []:  # extra manual rows (e.g. a second round's kill test) go after the standard gates
        if m["gate"] not in seen:
            out.append(_row(m["gate"], m["status"], m.get("value"), m.get("threshold"),
                            f"MANUAL: {m.get('what', '')} [source {m.get('source', '?')}; DECISIONS {m.get('decisions', '-')}]",
                            m.get("source", "")))
    return out


def _evaluate_gates(results: dict[str, dict], gcfg: dict, allow_mock: bool = False) -> list[dict]:
    m = gcfg.get("method", "cove_arbiter")

    def get(exp: str):
        r = results.get(exp)
        if r is None:
            return None, "no result"
        if (r.get("backend") == "mock" or r.get("smoke")) and not allow_mock:
            return None, f"only {'mock' if r.get('backend') == 'mock' else 'smoke'} result (not a finding)"
        if r.get("status") == "not_run":
            return None, r.get("note", "not run")
        return r, r.get("_path", "")

    rows = []
    # 1 fidelity
    r, src = get("fidelity")
    tol = float(gcfg.get("fidelity_tol_m", 1e-3))
    if r is None:
        rows.append(_row("branching_fidelity", "not_run", threshold=f"<= {tol} m", note=src))
    else:
        v = r["summary"]["max_divergence"]
        st = "not_run" if _nan(v) else ("pass" if v <= tol else "fail")
        rows.append(_row("branching_fidelity", st, v, f"<= {tol} m", source=src))
    # 2 latency
    r, src = get("latency")
    thr = float(gcfg.get("latency_p95_ms", 80))
    v = None if r is None else r["summary"]["arbiter_p95_ms"].get(m)
    if r is None or _nan(v):
        rows.append(_row("arbiter_latency", "not_run", v, f"p95 <= {thr} ms", src if r is None else "no p95"))
    else:
        rows.append(_row("arbiter_latency", "pass" if v <= thr else "fail", v, f"p95 <= {thr} ms", source=src))
    # 3 LoRA vs zero-shot
    r, src = get("calibration")
    gain = float(gcfg.get("lora_vs_zero_shot_min_top1_gain", 0.0))
    pd = None if r is None else r.get("summary", {}).get("paired_top1", {}).get(f"{m} - zero_shot_d3")
    if pd is None or _nan(pd.get("mean")):
        rows.append(_row("lora_beats_zero_shot", "not_run", threshold=f"top-1 gain CI low > {gain}",
                         note=src if r is None else "zero_shot_d3 not evaluated"))
    else:
        lo = pd["ci95"][0]
        rows.append(_row("lora_beats_zero_shot", "pass" if lo > gain else "fail",
                         {"mean": pd["mean"], "ci95": pd["ci95"], "n": pd["n"]}, f"top-1 gain CI low > {gain}",
                         source=src))
    # 4 kill test
    r, src = get("disturbance_recovery")
    margin = float(gcfg.get("kill_margin", 0.10))
    req_ci = bool(gcfg.get("kill_require_ci", False))
    pd = None if r is None else r.get("paired", {}).get(f"{m} - greedy_foresight", {}).get("success")
    if pd is None or _nan(pd.get("mean")):
        rows.append(_row("kill_test", "not_run", threshold=f"success diff >= {margin}",
                         note=src if r is None else "greedy_foresight or method not run"))
    else:
        ok = pd["mean"] >= margin and (not req_ci or pd["ci95"][0] >= margin)
        rows.append(_row("kill_test", "pass" if ok else "fail", {"mean": pd["mean"], "ci95": pd["ci95"], "n": pd["n"]},
                         f"success diff >= {margin}" + (" (CI low)" if req_ci else ""), source=src))
    # 5 ECE
    r, src = get("calibration")
    emax = float(gcfg.get("ece_max", 0.1))
    qs = gcfg.get("ece_questions", ["choice", "on_track", "goal_reached", "no_option"])
    e = None if r is None else r.get("summary", {}).get("ece", {}).get(m)
    if e is None:
        rows.append(_row("ece", "not_run", threshold=f"< {emax} per question", note=src if r is None else "no ECE"))
    else:
        vals = {q: e.get(q) for q in qs}
        known = {q: v for q, v in vals.items() if not _nan(v)}
        if not known:
            rows.append(_row("ece", "not_run", vals, f"< {emax} per question", "all NaN", src))
        else:
            ok = all(v < emax for v in known.values())
            rows.append(_row("ece", "pass" if ok else "fail", vals, f"< {emax} per question",
                             "" if len(known) == len(vals) else "some questions NaN (not counted)", src))
    # 6 corrupted frames
    r, src = get("generalization")
    dmax = float(gcfg.get("corrupted_max_drop", 0.10))
    c = None if r is None else r.get("summary", {}).get("corruption", {}).get(m)
    if c is None or _nan(c.get("worst_drop")):
        rows.append(_row("corrupted_frames", "not_run", threshold=f"top-1 drop <= {dmax}",
                         note=src if r is None else "no offline corruption result"))
    else:
        rows.append(_row("corrupted_frames", "pass" if c["worst_drop"] <= dmax else "fail",
                         {"worst_drop": c["worst_drop"], "worst": c.get("worst"), "clean_top1": c.get("clean_top1")},
                         f"top-1 drop <= {dmax} (sev <= {c.get('max_severity')})", source=src))
    return rows


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        return ", ".join(f"{k}={_fmt(x)}" for k, x in v.items() if k != "n")
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def gates_table(rows: Sequence[dict]) -> str:
    out = ["| Gate | Status | Value | Threshold | Note |", "|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['gate']} | {r['status'].upper()} | {_fmt(r['value'])} | {r['threshold'] or '-'} | "
                   f"{r['note'] or ''} |")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    from .experiments import load_eval_config

    ap = argparse.ArgumentParser(description="Evaluate go/no-go gates from result JSONs.")
    ap.add_argument("--results", required=True, nargs="+", help="result dir(s) or JSON files")
    ap.add_argument("--config", default=None)
    ap.add_argument("--allow-mock", action="store_true", help="evaluate mock/smoke results (pipeline check only)")
    ap.add_argument("--json", default=None, help="write the rows as JSON here")
    a = ap.parse_args(argv)
    cfg = load_eval_config(a.config)
    from .sweep import load_sweeps

    rows = evaluate_gates(load_results(a.results), cfg.get("gates", {}), a.allow_mock, load_sweeps(a.results))
    print(gates_table(rows))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1, default=str))
    stop = [r["gate"] for r in rows if r["status"] == "fail_after_sweep"]
    pend = [r["gate"] for r in rows if r["status"] == "fail_pending_sweep"]
    if stop:
        print(f"\nGATE FAILED AFTER SWEEP: {', '.join(stop)} -> stop and ask the user (README, DECISIONS #18).",
              file=sys.stderr)
        return 1
    if pend:
        print(f"\nGATE FAILED, SWEEP PENDING: {', '.join(pend)} -> run configs/sweeps/<gate>.yaml (validation).",
              file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
