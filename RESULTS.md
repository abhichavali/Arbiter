# RESULTS

Filled by `python -m cove.eval.report` from result JSONs (cove/eval). Values: mean [bootstrap 95% CI] (n).
Percentages are task / recovery success in points. Paired comparisons use identical seeds and
disturbance schedules. backend=mock and smoke results are refused (DECISIONS.md #3).
Rows marked PRIVILEGED use the simulator state (sim-only baselines / upper bounds).

## Go/no-go gates

Statuses: pass / not_run / fail_pending_sweep (tuning sweep on validation still to run) / fail_after_sweep (stop and ask). DECISIONS.md #18.

| Gate | Status | Value | Threshold | Note |
|---|---|---|---|---|
| branching_fidelity | NOT_RUN | - | <= 0.001 m | no result |
| arbiter_latency | NOT_RUN | - | p95 <= 80.0 ms | no result |
| lora_beats_zero_shot | NOT_RUN | - | top-1 gain CI low > 0.0 | no result |
| kill_test | NOT_RUN | - | success diff >= 0.1 | no result |
| ece | NOT_RUN | - | < 0.1 per question | no result |
| corrupted_frames | NOT_RUN | - | top-1 drop <= 0.1 | no result |

### Variants tried (validation split; the chosen variant is then run once on test)

**branching_fidelity**

| Variant | Knobs | Val metric | Retrained |  |
|---|---|---|---|---|
| not run | not run | not run | not run |  |


**arbiter_latency**

| Variant | Knobs | Val metric | Retrained |  |
|---|---|---|---|---|
| not run | not run | not run | not run |  |


**lora_beats_zero_shot**

| Variant | Knobs | Val metric | Retrained |  |
|---|---|---|---|---|
| not run | not run | not run | not run |  |


**kill_test**

| Variant | Knobs | Val metric | Retrained |  |
|---|---|---|---|---|
| not run | not run | not run | not run |  |


**ece**

| Variant | Knobs | Val metric | Retrained |  |
|---|---|---|---|---|
| not run | not run | not run | not run |  |


**corrupted_frames**

| Variant | Knobs | Val metric | Retrained |  |
|---|---|---|---|---|
| not run | not run | not run | not run |  |


## 8. Skill abstraction level (KEY POINT)

Full pipeline per level (collect -> branch -> label -> train Arbiter -> closed loop), same held-out
seeds and disturbance schedules, paired across levels. Hypothesis UNDER TEST, not assumed: coarse
leaves the Arbiter nothing to decide (all-or-nothing recovery); fine makes options indistinguishable
and the Arbiter a slow controller; mid is the sweet spot at 3 <~ T_k/T_A <~ 15.

| Level | Skill source | Task success % | Recovery % | Time to recover (s) | Time to completion (s) | Failures V/S/E/U | Arbiter top-1 % | Regret | ECE (choice) |
|---|---|---|---|---|---|---|---|---|---|
| coarse | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| mid | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| fine | not run | not run | not run | not run | not run | not run | not run | not run | not run |

Decision structure (cove_arbiter):

| Level | Switches / episode | Flapping rate | Chunk T_k/T_A (ticks) | Option-set size | Grounded candidates | Missing-option rate | Skill pairs under delta |
|---|---|---|---|---|---|---|---|
| coarse | not run | not run | not run | not run | not run | not run | not run |
| mid | not run | not run | not run | not run | not run | not run | not run |
| fine | not run | not run | not run | not run | not run | not run | not run |

Arbiter headroom per level (task success %):

| Level | cove_arbiter | greedy_foresight (PRIVILEGED) | oracle (PRIVILEGED) | oracle - arbiter | arbiter - greedy |
|---|---|---|---|---|---|
| coarse | not run | not run | not run | not run | not run |
| mid | not run | not run | not run | not run | not run |
| fine | not run | not run | not run | not run | not run |

Cost per level:

| Level | Branch env-steps / labeled state | Arbiter train examples | Arbiter GPU-h | Planner input tokens / ep | Planner output tokens / ep |
|---|---|---|---|---|---|
| coarse | not run | not run | not run | not run | not run |
| mid | not run | not run | not run | not run | not run |
| fine | not run | not run | not run | not run | not run |

Paired across levels:

| Comparison | Δ success (pts) | Δ recovery (pts) |
|---|---|---|
| mid - coarse | not run | not run |

## 1. Disturbance recovery

| Method | Task success % | Recovery % | Time to completion (s) | Time to recover (s) | Failures vocab/select/exec/unattr. |
|---|---|---|---|---|---|
| cove_arbiter | not run | not run | not run | not run | not run |
| greedy_foresight (PRIVILEGED) | not run | not run | not run | not run | not run |
| oracle (PRIVILEGED) | not run | not run | not run | not run | not run |
| vlm_only_1hz | not run | not run | not run | not run | not run |
| zero_shot_d3 | not run | not run | not run | not run | not run |
| cnn | not run | not run | not run | not run | not run |
| siglip | not run | not run | not run | not run | not run |
| no_recovery | not run | not run | not run | not run | not run |

Task success by disturbance kind:

| Method | none | slip | push | tip | move_target | ee_bump |
|---|---|---|---|---|---|---|
| cove_arbiter | not run | not run | not run | not run | not run | not run |
| greedy_foresight | not run | not run | not run | not run | not run | not run |
| oracle | not run | not run | not run | not run | not run | not run |
| vlm_only_1hz | not run | not run | not run | not run | not run | not run |
| zero_shot_d3 | not run | not run | not run | not run | not run | not run |
| cnn | not run | not run | not run | not run | not run | not run |
| siglip | not run | not run | not run | not run | not run | not run |
| no_recovery | not run | not run | not run | not run | not run | not run |

Paired differences:

| Comparison | Δ success (pts) | Δ recovery (pts) |
|---|---|---|
| cove_arbiter - * | not run | not run |

## 2. Contingency ablation

| Planner mix | Task success % | Recovery % | Recovery-option fraction |
|---|---|---|---|
| free | not run | not run | not run |
| progress_only | not run | not run | not run |
| forced_5050 | not run | not run | not run |

## 3. Generalization

| Condition | Task success % |
|---|---|
| test layouts | not run |
| held-out layouts | not run |
| held-out objects | not run |
| corrupted frames (closed loop) | not run |

Offline top-1 (test labels): trained vs held-out skills (card only):

| Method | All | Best option = trained skill | Best option = held-out skill |
|---|---|---|---|
| cove_arbiter | not run | not run | not run |
| zero_shot_d3 | not run | not run | not run |
| cnn | not run | not run | not run |

Top-1 drop (clean - corrupted, points) by kind x severity:

| Method | Severity | defocus | low_res | motion_blur | noise | jpeg |
|---|---|---|---|---|---|---|
| cove_arbiter | 1 | not run | not run | not run | not run | not run |
| cove_arbiter | 3 | not run | not run | not run | not run | not run |
| cove_arbiter | 5 | not run | not run | not run | not run | not run |
| zero_shot_d3 | 1 | not run | not run | not run | not run | not run |
| zero_shot_d3 | 3 | not run | not run | not run | not run | not run |
| zero_shot_d3 | 5 | not run | not run | not run | not run | not run |
| cnn | 1 | not run | not run | not run | not run | not run |
| cnn | 3 | not run | not run | not run | not run | not run |
| cnn | 5 | not run | not run | not run | not run | not run |

## 4. Calibration (test labels, after per-question temperature)

| Method | Top-1 % | Regret | choice ECE/Brier | on_track | goal_reached | no_option |
|---|---|---|---|---|---|---|
| cove_arbiter | not run | not run | not run | not run | not run | not run |
| zero_shot_d3 | not run | not run | not run | not run | not run | not run |
| cnn | not run | not run | not run | not run | not run | not run |
| siglip | not run | not run | not run | not run | not run | not run |

Reliability-diagram data: `calibration.json` -> methods.<m>.<question>.reliability.

## 5. Scaling over library size

| Library | # skills | Task success % |
|---|---|---|
| - | not run | not run |

## 6. Seam gap

| Task:step:skill | Clean start % | Seam start % | Perturbed % | Gap (pts) |
|---|---|---|---|---|
| - | not run | not run | not run | not run |

## 7. Latency (p50 / p95)

| Arbiter rate | Arbiter ms p50/p95 | Planner ms p50 | Layer-3 ms/step | Sim ms/step | Task success % |
|---|---|---|---|---|---|
| - | not run / not run | not run | not run | not run | not run |

## Branching fidelity

| Max replay divergence (m) | Tolerance | States |
|---|---|---|
| not run | not run | not run |

## Env 3 (kitchen, Galbot): VALIDATION only, Arbiter stage FAILED SO FAR
Skill library 7 of 10 counted (+ shelf specialist). Ceilings on val60: oracle 14/20, greedy 27/60, no-recovery chain
14/60. Arbiter (every variant on the same val60 seeds): zero-shot r2b 6/60, fine-tuned 12-15/60, grasp_lying-withheld
diagnostic 5/60; gate vs greedy not met. Mechanism: no close_on -> lift hand-over, flat labels in held states. No test
episode. Full write-up with file paths: `docs/env3/RESULTS_ENV3.md`.

## Sources

- none

## Notes

<!-- BEGIN HAND-WRITTEN NOTES (kept by cove.eval.report) -->
- No result has been reported yet. Every table above reads "not run" until real (backend=isaac, non-smoke)
  result JSONs exist; MockSim / smoke outputs are pipeline checks and are refused by `cove.eval.report`.
- First Isaac smoke (DECISIONS #20): the fidelity-gate push never touched the object, so that PASS is void and
  is not reported; camera placement and disturbance magnitudes are being fixed before data collection.
<!-- END HAND-WRITTEN NOTES -->
