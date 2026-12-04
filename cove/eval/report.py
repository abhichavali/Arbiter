"""Fill RESULTS.md from result JSONs. REFUSES backend=mock (and smoke) results.

    python -m cove.eval.report --results runs/eval/<run> [--out RESULTS.md]
    python -m cove.eval.report --template            # all cells "not run"

Mock results are pipeline checks (DECISIONS.md #3): they are listed as refused and never filled in.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Sequence

from .gates import evaluate_gates, gates_table, load_results

NR = "not run"
REPO = Path(__file__).resolve().parents[2]

ROWS_EXP1 = ("cove_arbiter", "greedy_foresight", "oracle", "vlm_only_1hz", "zero_shot_d3", "cnn", "siglip",
             "no_recovery")
DIST = ("none", "slip", "push", "tip", "move_target", "ee_bump")


def accept(res: dict) -> tuple[bool, str]:
    if res.get("backend") == "mock":
        return False, "backend=mock (never reported)"
    if res.get("smoke"):
        return False, "smoke run"
    if not res.get("finding", False):
        return False, "not marked as a finding"
    return True, ""


def _ci(m: dict | None, pct: bool = True) -> str:
    if not m or m.get("mean") is None or (isinstance(m.get("mean"), float) and math.isnan(m["mean"])):
        return NR
    s = 100.0 if pct else 1.0
    lo, hi = m.get("ci95", [float("nan")] * 2)
    u = "" if not pct else ""
    return f"{m['mean'] * s:.1f}{u} [{lo * s:.1f}, {hi * s:.1f}] (n={m.get('n', '?')})"


def _num(v: Any, fmt: str = "{:.3f}") -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return NR
    return fmt.format(v)


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


LEVELS = ("coarse", "mid", "fine")


def render_abstraction(r: dict | None) -> list[str]:
    """Experiment 8 (KEY POINT): skill abstraction level. Placed right after the gates."""
    L = ["## 8. Skill abstraction level (KEY POINT)", "",
         "Full pipeline per level (collect -> branch -> label -> train Arbiter -> closed loop), same held-out",
         "seeds and disturbance schedules, paired across levels. Hypothesis UNDER TEST, not assumed: coarse",
         "leaves the Arbiter nothing to decide (all-or-nothing recovery); fine makes options indistinguishable",
         "and the Arbiter a slow controller; mid is the sweet spot at 3 <~ T_k/T_A <~ 15.", ""]
    lv = (r or {}).get("levels", {})
    rows = []
    for level in LEVELS:
        x = lv.get(level, {})
        ma = x.get("methods", {}).get("cove_arbiter", {})
        mt = ma.get("metrics", {})
        dec = ma.get("decomposition", {}).get("counts")
        off = x.get("offline", {})
        src = ", ".join(f"{k}:{v}" for k, v in (x.get("skill_sources") or {}).items()) or NR
        if x.get("privileged_skills") is not None:
            src += " (privileged)" if x["privileged_skills"] else " (noisy-state)"
        rows.append([level, src, _ci(mt.get("success")), _ci(mt.get("recovery")),
                     _ci(mt.get("time_to_recover_s"), False), _ci(mt.get("time_to_completion_s"), False),
                     (f"V{dec['vocabulary']}/S{dec['selection']}/E{dec['execution']}/U{dec['unattributed']}"
                      if dec else NR),
                     _ci(off.get("top1")), _ci(off.get("regret"), False),
                     _num((off.get("ece") or {}).get("choice"))])
    L += [_table(["Level", "Skill source", "Task success %", "Recovery %", "Time to recover (s)",
                  "Time to completion (s)", "Failures V/S/E/U", "Arbiter top-1 %", "Regret", "ECE (choice)"], rows), ""]
    rows = []
    for level in LEVELS:
        x = lv.get(level, {})
        mt = x.get("methods", {}).get("cove_arbiter", {}).get("metrics", {})
        dist = x.get("distinguishability", {})
        rows.append([level, _ci(mt.get("starts"), False), _ci(mt.get("flapping_rate"), False),
                     _ci(mt.get("chunk_ticks"), False), _ci(mt.get("option_set_size"), False),
                     _ci(mt.get("n_candidates"), False), _ci(mt.get("missing_option_rate"), False),
                     _num(dist.get("pairs_under_delta_frac"))])
    L += ["Decision structure (cove_arbiter):", "",
          _table(["Level", "Switches / episode", "Flapping rate", "Chunk T_k/T_A (ticks)", "Option-set size",
                  "Grounded candidates", "Missing-option rate", "Skill pairs under delta"], rows), ""]
    rows = []
    for level in LEVELS:
        x = lv.get(level, {})
        ms = x.get("methods", {})
        rows.append([level] + [_ci(ms.get(m, {}).get("metrics", {}).get("success"))
                               for m in ("cove_arbiter", "greedy_foresight", "oracle")] +
                    [_ci((r or {}).get("headroom", {}).get(f"{level}: oracle - cove_arbiter")),
                     _ci((r or {}).get("headroom", {}).get(f"{level}: cove_arbiter - greedy_foresight"))])
    L += ["Arbiter headroom per level (task success %):", "",
          _table(["Level", "cove_arbiter", "greedy_foresight (PRIVILEGED)", "oracle (PRIVILEGED)",
                  "oracle - arbiter", "arbiter - greedy"], rows), ""]
    rows = []
    for level in LEVELS:
        c = lv.get(level, {}).get("cost", {})
        rows.append([level, _num(c.get("env_steps_per_labeled_state"), "{:.0f}"),
                     _num(c.get("arbiter_train_examples"), "{}"), _num(c.get("arbiter_gpu_hours"), "{:.2f}"),
                     _ci(c.get("planner_input_tokens_per_episode"), False),
                     _ci(c.get("planner_output_tokens_per_episode"), False)])
    L += ["Cost per level:", "", _table(["Level", "Branch env-steps / labeled state", "Arbiter train examples",
                                          "Arbiter GPU-h", "Planner input tokens / ep", "Planner output tokens / ep"],
                                         rows), ""]
    pr = (r or {}).get("paired_levels", {})
    rows = [[k, _ci(v.get("success")), _ci(v.get("recovery"))] for k, v in pr.items()] or [["mid - coarse", NR, NR]]
    L += ["Paired across levels:", "", _table(["Comparison", "Δ success (pts)", "Δ recovery (pts)"], rows), ""]
    return L


GATE_NAMES = ("branching_fidelity", "arbiter_latency", "lora_beats_zero_shot", "kill_test", "ece", "corrupted_frames")


def render_variants(sweeps: dict[str, dict]) -> list[str]:
    """Every tuning variant tried per gate (validation split), DECISIONS #18: all attempts are reported."""
    L = ["### Variants tried (validation split; the chosen variant is then run once on test)", ""]
    for g in GATE_NAMES:
        sw = sweeps.get(g)
        L.append(f"**{g}**" + (f" ({'completed' if sw.get('completed') else 'stopped: ' + str(sw.get('stopped'))}, "
                                f"{sw['cost']['hours']:.2f} h, ${sw['cost']['api_usd']:.2f})" if sw else ""))
        L.append("")
        rows = []
        for r in (sw or {}).get("ranked", []):
            knobs = ", ".join(f"{k}={v}" for k, v in (r.get("set") or {}).items()) or "(base)"
            rows.append([r["variant"], knobs, _num(r.get("metric")), "yes" if r.get("retrained") else "no",
                         "CHOSEN" if sw.get("chosen") == r["variant"] else ""])
        fin = (sw or {}).get("final") or {}
        L += [_table(["Variant", "Knobs", "Val metric", "Retrained", ""], rows or [[NR, NR, NR, NR, ""]])]
        L += [f"Test-split result of the chosen variant: {_num(fin.get('metric_test'))}" if sw else "", ""]
    return L


def render(results: dict[str, dict], gcfg: dict, refused: Sequence[tuple[str, str]] = (),
           sweeps: dict[str, dict] | None = None) -> str:
    g = lambda k: results.get(k)  # noqa: E731
    L = ["# RESULTS", "",
         "Filled by `python -m cove.eval.report` from result JSONs (cove/eval). Values: mean [bootstrap 95% CI] (n).",
         "Percentages are task / recovery success in points. Paired comparisons use identical seeds and",
         "disturbance schedules. backend=mock and smoke results are refused (DECISIONS.md #3).",
         "Rows marked PRIVILEGED use the simulator state (sim-only baselines / upper bounds).", ""]
    # gates
    L += ["## Go/no-go gates", "",
          "Statuses: pass / not_run / fail_pending_sweep (tuning sweep on validation still to run) / "
          "fail_after_sweep (stop and ask). DECISIONS.md #18.", "",
          gates_table(evaluate_gates(results, gcfg, sweeps=sweeps or {})), ""]
    L += render_variants(sweeps or {})
    L += render_abstraction(g("abstraction"))
    # 1
    r = g("disturbance_recovery")
    L += ["## 1. Disturbance recovery", ""]
    rows = []
    for m in ROWS_EXP1:
        b = (r or {}).get("methods", {}).get(m, {})
        mt = b.get("metrics", {})
        dec = b.get("decomposition", {}).get("counts")
        priv = " (PRIVILEGED)" if b.get("privileged") or m in ("oracle", "greedy_foresight") else ""
        rows.append([m + priv, _ci(mt.get("success")), _ci(mt.get("recovery")),
                     _ci(mt.get("time_to_completion_s"), False), _ci(mt.get("time_to_recover_s"), False),
                     (f"V{dec['vocabulary']}/S{dec['selection']}/E{dec['execution']}/U{dec['unattributed']}"
                      if dec else NR)])
    L += [_table(["Method", "Task success %", "Recovery %", "Time to completion (s)", "Time to recover (s)",
                  "Failures vocab/select/exec/unattr."], rows), ""]
    rows = []
    for m in ROWS_EXP1:
        b = (r or {}).get("methods", {}).get(m, {}).get("by_disturbance", {})
        rows.append([m] + [_ci(b.get(k, {}).get("success")) for k in DIST])
    L += ["Task success by disturbance kind:", "", _table(["Method", *DIST], rows), ""]
    pr = (r or {}).get("paired", {})
    rows = [[k, _ci(v.get("success")), _ci(v.get("recovery"))] for k, v in pr.items()] or [["cove_arbiter - *", NR, NR]]
    L += ["Paired differences:", "", _table(["Comparison", "Δ success (pts)", "Δ recovery (pts)"], rows), ""]
    # 2
    r = g("contingency_ablation")
    L += ["## 2. Contingency ablation", ""]
    rows = []
    for mode in ("free", "progress_only", "forced_5050"):
        b = (r or {}).get("conditions", {}).get(mode, {})
        mix = (r or {}).get("option_mix", {}).get(mode, {})
        rows.append([mode, _ci(b.get("metrics", {}).get("success")), _ci(b.get("metrics", {}).get("recovery")),
                     _num(mix.get("recovery_frac"))])
    L += [_table(["Planner mix", "Task success %", "Recovery %", "Recovery-option fraction"], rows), ""]
    # 3
    r = g("generalization")
    L += ["## 3. Generalization", ""]
    lay = (r or {}).get("layouts", {})
    rows = [["test layouts", _ci(lay.get("test", {}).get("metrics", {}).get("success"))],
            ["held-out layouts", _ci(lay.get("heldout_layout", {}).get("metrics", {}).get("success"))],
            ["held-out objects", NR if not r else (r.get("objects", {}).get("status", NR))]]
    cl = (r or {}).get("closed_loop_corruption")
    rows.append([f"corrupted frames (closed loop{', ' + cl['kind'] + '@' + str(cl['severity']) if cl else ''})",
                 _ci((cl or {}).get("metrics", {}).get("success"))])
    L += [_table(["Condition", "Task success %"], rows), ""]
    off = (r or {}).get("offline", {}).get("methods", {})
    rows = []
    for m in ("cove_arbiter", "zero_shot_d3", "cnn"):
        b = off.get(m, {})
        ho = b.get("heldout_skills", {})
        rows.append([m, _ci(b.get("clean", {}).get("top1_ci")), _ci(ho.get("best_is_trained", {}).get("top1_ci")),
                     _ci(ho.get("best_is_heldout", {}).get("top1_ci"))])
    L += ["Offline top-1 (test labels): trained vs held-out skills (card only):", "",
          _table(["Method", "All", "Best option = trained skill", "Best option = held-out skill"], rows), ""]
    kinds = ("defocus", "low_res", "motion_blur", "noise", "jpeg")
    rows = []
    for m in ("cove_arbiter", "zero_shot_d3", "cnn"):
        c = off.get(m, {}).get("corrupted", {})
        for sev in (1, 3, 5):
            rows.append([m, str(sev)] + [_ci(c.get(f"{k}@{sev}", {}).get("clean_minus_corrupt_top1")) for k in kinds])
    L += ["Top-1 drop (clean - corrupted, points) by kind x severity:", "",
          _table(["Method", "Severity", *kinds], rows), ""]
    # 4
    r = g("calibration")
    L += ["## 4. Calibration (test labels, after per-question temperature)", ""]
    rows = []
    for m in ("cove_arbiter", "zero_shot_d3", "cnn", "siglip"):
        b = (r or {}).get("methods", {}).get(m, {})
        cells = []
        for q in ("choice", "on_track", "goal_reached", "no_option"):
            x = b.get(q, {})
            cells.append(f"{_num(x.get('ece'))} / {_num(x.get('brier'))}" if x else NR)
        rows.append([m, _ci(b.get("top1_ci")), _ci(b.get("regret_ci"), False), *cells])
    L += [_table(["Method", "Top-1 %", "Regret", "choice ECE/Brier", "on_track", "goal_reached", "no_option"], rows),
          "", "Reliability-diagram data: `calibration.json` -> methods.<m>.<question>.reliability.", ""]
    # 5
    r = g("scaling")
    L += ["## 5. Scaling over library size", ""]
    rows = [[k, str(v.get("n_skills")), _ci(v.get("metrics", {}).get("success"))]
            for k, v in (r or {}).get("sizes", {}).items()] or [["-", NR, NR]]
    L += [_table(["Library", "# skills", "Task success %"], rows), ""]
    # 6
    r = g("seam_gap")
    L += ["## 6. Seam gap", ""]
    rows = [[k, _ci(v["clean"]["success"]), _ci(v["seam"]["success"]), _ci(v["perturbed"]["success"]),
             _ci(v["gap_clean_minus_seam"])] for k, v in (r or {}).get("rows", {}).items()] or [["-", NR, NR, NR, NR]]
    L += [_table(["Task:step:skill", "Clean start %", "Seam start %", "Perturbed %", "Gap (pts)"], rows), ""]
    # 7
    r = g("latency")
    L += ["## 7. Latency (p50 / p95)", ""]
    rows = []
    for k, v in ((r or {}).get("layers", {}) or {"-": {}}).items():
        a = v.get("arbiter_ms", {})
        rows.append([k, f"{_num(a.get('p50'), '{:.1f}')} / {_num(a.get('p95'), '{:.1f}')}",
                     _num(v.get("planner_ms_episode_p50", {}).get("p50"), "{:.0f}"),
                     _num(v.get("layer3_ms_batch_p50", {}).get("p50"), "{:.2f}"),
                     _num(v.get("sim_step_ms_batch_p50", {}).get("p50"), "{:.2f}"),
                     _ci(((r or {}).get("rates", {}).get(k, {}).get("metrics", {}) or {}).get("success"))])
    L += [_table(["Arbiter rate", "Arbiter ms p50/p95", "Planner ms p50", "Layer-3 ms/step", "Sim ms/step",
                  "Task success %"], rows), ""]
    # fidelity
    r = g("fidelity")
    L += ["## Branching fidelity", "", _table(["Max replay divergence (m)", "Tolerance", "States"],
                                             [[_num((r or {}).get("summary", {}).get("max_divergence"), "{:.2e}"),
                                               _num((r or {}).get("summary", {}).get("tol"), "{:.0e}"),
                                               str((r or {}).get("summary", {}).get("n_states", NR))]]), ""]
    srcs = [f"- {k}: `{v.get('_path', '?')}` (git {str((v.get('git') or {}).get('hash'))[:10]}, backend "
            f"{v.get('backend')})" for k, v in sorted(results.items())]
    L += ["## Sources", ""] + (srcs or ["- none"]) + [""]
    if refused:
        L += ["Refused result files:", ""] + [f"- `{p}`: {why}" for p, why in refused] + [""]
    return "\n".join(L)


def build(paths: Sequence[str | Path], gcfg: dict) -> tuple[str, list[tuple[str, str]]]:
    from .sweep import load_sweeps

    sweeps, refused_sw = {}, []
    for p in paths:
        for g, v in load_sweeps(p).items():
            if v.get("backend") == "mock" or v.get("smoke"):
                refused_sw.append((v["_path"], "mock/smoke sweep (never reported)"))
            else:
                sweeps[g] = v
    raw = {}
    for p in paths:
        for k, v in load_results(p).items():
            raw[(k, v["_path"])] = v
    ok, refused = {}, []
    for (k, path), v in raw.items():
        a, why = accept(v)
        if a:
            ok[k] = v
        else:
            refused.append((path, why))
    refused += refused_sw
    return render(ok, gcfg, refused, sweeps), refused


NOTES_BEGIN, NOTES_END = "<!-- BEGIN HAND-WRITTEN NOTES (kept by cove.eval.report) -->", "<!-- END HAND-WRITTEN NOTES -->"


def keep_notes(text: str, out: Path) -> str:
    """Append the hand-written notes block of the existing ``out`` (voided results, caveats, variant history
    that is not in a result JSON) so regenerating RESULTS.md never deletes it."""
    old = out.read_text() if out.exists() else ""
    if NOTES_BEGIN in old and NOTES_END in old:
        block = old[old.index(NOTES_BEGIN):old.index(NOTES_END) + len(NOTES_END)]
    else:
        block = f"{NOTES_BEGIN}\n_No notes yet._\n{NOTES_END}"
    return text.rstrip() + "\n\n## Notes\n\n" + block + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    from .experiments import load_eval_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="*", default=[])
    ap.add_argument("--template", action="store_true")
    ap.add_argument("--out", default=str(REPO / "RESULTS.md"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--manual-gates", default=str(REPO / "docs" / "gates_manual.json"),
                    help="gates measured outside the result schema (scripts/remote/gate_sources.py)")
    a = ap.parse_args(argv)
    gcfg = dict(load_eval_config(a.config).get("gates", {}))
    if a.manual_gates and not a.template and Path(a.manual_gates).exists():
        import json

        gcfg["_manual_rows"] = json.loads(Path(a.manual_gates).read_text())["rows"]
    text, refused = build([] if a.template else a.results, gcfg)
    text = keep_notes(text, Path(a.out))
    for p, why in refused:
        print(f"[report] REFUSED {p}: {why}", file=sys.stderr)
    Path(a.out).write_text(text)
    print(f"[report] wrote {a.out} ({len(refused)} result files refused)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
