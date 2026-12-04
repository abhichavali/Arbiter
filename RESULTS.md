# RESULTS

Filled by `python -m cove.eval.report` from result JSONs (cove/eval). Values: mean [bootstrap 95% CI] (n).
Percentages are task / recovery success in points. Paired comparisons use identical seeds and
disturbance schedules. backend=mock and smoke results are refused (DECISIONS.md #3).
Rows marked PRIVILEGED use the simulator state (sim-only baselines / upper bounds).

## Go/no-go gates

Statuses: pass / not_run / fail_pending_sweep (tuning sweep on validation still to run) / fail_after_sweep (stop and ask). DECISIONS.md #18.

| Gate | Status | Value | Threshold | Note |
|---|---|---|---|---|
| branching_fidelity | FAIL | max_mm=59.8, median_mm=1, p90_mm=19.9, frac_gt_5mm=0.257, frac_qualitative=0.029 | max <= 5 mm | MANUAL: stratified replays, n=70, env slots 1-7 [source remote_backup/data/v1/reports/fidelity_strat_v2.json; DECISIONS #39] |
| arbiter_latency | FAIL | p50_ms=65.5, p95_ms=81.32, tokens=704 | p95 <= 80.0 ms | MANUAL: v4b (images + proprioception), bench_latency packed terse N=2 mono 256 K=16, quiet GPU before the run [source remote_backup/runs/arbiter_meta/latency_v4b_proprio_600.json; DECISIONS #79 (600-iteration rerun)] |
| lora_beats_zero_shot | PASS | mean=0.25, ci95=[0.204, 0.297] | top-1 gain CI low > 0.0 | MANUAL: Arbiter v1 vs zero-shot d3-mini, test labels (not re-run for v4b) [source remote_backup/runs/eval/m5/calibration.json; DECISIONS #38] |
| kill_test | PASS | mean=0.1, ci95=[0.04, 0.165] | success diff >= 0.1 |  |
| ece | PASS | choice=0.03, on_track=0.066, goal_reached=0.017, no_option=0.064 | < 0.1 per question | MANUAL: v4b on merged_v3 val (917), after per-question temperatures fit on the same rows (in-sample) [source remote_backup/runs/arbiter_meta/lora_r16_v4b_proprio/val_metrics.json; DECISIONS #74] |
| corrupted_frames | NOT_RUN | - | top-1 drop <= 0.1 | no result |
| kill_test_round2 | PASS | mean=0.22, ci95=[0.145, 0.305] | diff >= 0.1 and CI excludes 0 (pre-declared C1) | MANUAL: round two, r2b vs greedy, crossed 4x5, seeds 2000400..2000599 (2,000-resample CI; primary 20,000-resample CI [+0.140, +0.300] from final_analysis_r2.py) [source runs/eval/test_r2_merged/disturbance_recovery__test_r2_r2b_vs_greedy.json; DECISIONS #100-#106] |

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
| cove_arbiter | 66.5 [60.0, 73.0] (n=200) | 81.5 [76.0, 86.5] (n=200) | 8.0 [7.6, 8.5] (n=133) | 3.3 [2.9, 3.7] (n=163) | V0/S0/E0/U67 |
| greedy_foresight (PRIVILEGED) | 56.5 [49.5, 63.5] (n=200) | 82.0 [76.5, 87.5] (n=200) | 9.2 [8.6, 9.8] (n=113) | 3.3 [2.9, 3.6] (n=164) | V0/S0/E0/U87 |
| oracle (PRIVILEGED) | not run | not run | not run | not run | not run |
| vlm_only_1hz | not run | not run | not run | not run | not run |
| zero_shot_d3 | not run | not run | not run | not run | not run |
| cnn | not run | not run | not run | not run | not run |
| siglip | not run | not run | not run | not run | not run |
| no_recovery | not run | not run | not run | not run | not run |

Task success by disturbance kind:

| Method | none | slip | push | tip | move_target | ee_bump |
|---|---|---|---|---|---|---|
| cove_arbiter | not run | 80.0 [68.0, 90.0] (n=50) | 94.0 [86.0, 100.0] (n=50) | 0.0 [0.0, 0.0] (n=50) | 92.0 [84.0, 98.0] (n=50) | not run |
| greedy_foresight | not run | 78.0 [66.0, 88.0] (n=50) | 76.0 [64.0, 86.0] (n=50) | 4.0 [0.0, 10.0] (n=50) | 68.0 [54.0, 80.0] (n=50) | not run |
| oracle | not run | not run | not run | not run | not run | not run |
| vlm_only_1hz | not run | not run | not run | not run | not run | not run |
| zero_shot_d3 | not run | not run | not run | not run | not run | not run |
| cnn | not run | not run | not run | not run | not run | not run |
| siglip | not run | not run | not run | not run | not run | not run |
| no_recovery | not run | not run | not run | not run | not run | not run |

Paired differences:

| Comparison | Δ success (pts) | Δ recovery (pts) |
|---|---|---|
| cove_arbiter - greedy_foresight | 10.0 [4.0, 16.5] (n=200) | -0.5 [-7.0, 5.5] (n=200) |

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

## Sources

- disturbance_recovery: `runs/eval/test200_merged/disturbance_recovery__test200_v4b_vs_greedy.json` (git None, backend isaac)

## Notes

<!-- BEGIN HAND-WRITTEN NOTES (kept by cove.eval.report) -->
All numbers below are read from result files (box copies backed up under `remote_backup/runs/`). Tables 1/gates
above come from `runs/eval/test200_merged/disturbance_recovery__test200_v4b_vs_greedy.json`, a DERIVED file that
`scripts/remote/merge_block_results.py` builds from the 8 per-block test results (4 per arm; sources untouched,
all with code_md5 091f9b49...). Its gate CI [0.040, 0.165] uses 2,000 bootstrap resamples; the pre-declared
primary analysis (10,000 resamples; `merge_paired.py` gives the same) is [+0.035, +0.165].

## Round two (pre-declared crossed test, 2026-11-29/30)

All numbers below are read from result files: test from `remote_backup/runs/eval/test_r2/` via
`remote_backup/runs/eval/test_r2/final_analysis_r2.py` (20,000-resample paired bootstrap), validation from
`remote_backup/runs/eval/r2_val60/`. Pre-declaration: `remote_backup/runs/eval/test_r2/PREDECLARED_ROUND2.json`
(selection addendum written before any round-two test episode). DECISIONS #100-#106 have the narrative.

### Design and what changed vs round one

- Same scene, mid skill level, noisy-state scripted skills, Sonnet stage judge (sonnet_stage, 512 px, 65-step
  latency), fixed 4-step action delay, Switcher with done_keeps_current and no escalate-by-argmax.
- Skills fixed before data: belief margin gw+0.002 in `_init_belief`; `upright` offered only for mugs;
  mug_on_plate stage 1 = holding(mug_0) & ~tipped(mug_0); `upright` TRAINED (round one held it out: 0 training
  rows), `push_to` still held out (card-only).
- Crossed design: 4 tasks x 5 disturbance kinds = 20 cells, balanced in every block of 20 (round one had each task
  paired with one kind, #64).
- Labels: v2 recipe (follow-up 250, escalate_q .05, retreat_q .03, goal_pos_extra_examples 3) with 3 rollouts.
  Baselines score options with escalate/retreat from their rollouts (round-one baseline definition,
  `configs/round2/data_baseline_scoring.yaml`).
- Code pin: code_md5_v2 2184933c5c7740f5afbfef564b69dc40, code_md5 d5a69f3f885683198300e962103eb15d (round2 tree
  55ea33b); every test result file carries both.
- **Round-one and round-two numbers are not comparable cell for cell** (different library, labels and design).

### Validation (60 crossed val episodes, 3 per cell; selection set)

| Method | val60 | Training data |
|---|---|---|
| greedy foresight (PRIVILEGED) | 30/60 | - |
| oracle (PRIVILEGED), first 40 episodes | 34/40 | - |
| r2a (v4b recipe: images + proprioception) | 46/60 | batch 1: 7,479 rows (192 crossed episodes, 250/3) |
| r2b (same recipe) | **49/60** | 31,509 rows: batch 1 7,479 + batch 2 14,971 (288 train episodes) + DAgger under r2a 9,059 (96 episodes) |
| r2a + lack-of-progress trigger K=3, M=10 | 50/60 | descriptive only, not a test candidate |
| r2a + lack-of-progress trigger K=5, M=20 | 48/60 | descriptive only, not a test candidate |

Selection (pre-declared rule): r2b, plain Switcher; go because 49 >= 29 (greedy 30 - 1).

### Test headline (n=200, seeds 2000400..2000599)

| Arm | Success |
|---|---|
| Arbiter r2b (images + proprioception) | 159/200 = 0.795 |
| greedy foresight (PRIVILEGED), fresh run | 115/200 = 0.575 |
| paired difference | **+0.220 [+0.140, +0.300]**; Arbiter-only 60, greedy-only 16 |

C1 superiority (diff >= +0.10 and CI excludes 0): PASS. C2 non-inferiority (lower bound > -0.07): PASS.

Per block (Arbiter / greedy, of 40): 400: 32/23; 440: 31/20; 480: 33/24; 520: 32/24; 560: 31/24.

Per task (n=50): shelf 45 vs 29 (+0.320 [+0.160, +0.480]); plate 32 vs 10 (+0.440 [+0.280, +0.600]);
bin 35 vs 36 (-0.020 [-0.180, +0.160]); stack 47 vs 40 (+0.140 [+0.040, +0.260]).

Per disturbance kind (Arbiter episode's recorded kind): ee_bump 34 vs 20 of 40 (+0.350 [+0.175, +0.525]);
move_target 36 vs 27 of 40 (+0.225 [+0.050, +0.400]); push 33 vs 22 of 40 (+0.275 [+0.100, +0.450]);
slip 32 vs 26 of 39 (+0.154 [-0.026, +0.333]); tip 23 vs 20 of 40 (+0.075 [-0.100, +0.250]); none 1 vs 0 of 1.

Cells (Arbiter / greedy, of 10):

| Task | slip | push | tip | move_target | ee_bump |
|---|---|---|---|---|---|
| block_to_shelf | 7/7 | 7/4 | 10/5 | 10/7 | 10/6 |
| mug_on_plate | 8/3 | 8/1 | 1/0 | 8/5 | 7/1 |
| put_mug_in_bin | 7/6 | 9/9 | 3/8 | 9/6 | 7/7 |
| stack_blocks | 10/10 | 9/8 | 9/7 | 9/9 | 10/6 |

Descriptive secondaries (pre-declared as descriptive): excluding tip (n=160) 136 vs 95, +0.256 [+0.169, +0.344];
excluding episodes whose disturbance fired at its deadline without its condition in either arm (Arbiter 6,
greedy 3; n=192) 155 vs 110, +0.234 [+0.156, +0.312]. Stage-judge API cost: Arbiter arm $2.14, greedy arm $2.74.

### Caveats (round two)

1. Box stops and reruns: box 1 was stopped twice for lack of credit during the test. In blocks 440 and 560 the
   Arbiter arm had completed on its first attempt and was kept; only the greedy arm was rerun, once each, from
   scratch on the same seeds. This deviates from the declared whole-block rule (both arms rerun). The partial
   greedy attempts are kept as `greedy_off440_FAILED1` and `greedy_off560_FAILED1`.
2. r2b's training was interrupted by a reboot (~14:52 UTC 11-29) and resumed from its step-3564 checkpoint.
3. Selection optimism: r2b was chosen among r2a and r2b on the same val60 episodes. Its val60 gap over greedy was
   +0.317 (49 vs 30); the test gap is +0.220.
4. Greedy foresight is a privileged simulator-lookahead baseline; the Arbiter's input is images + the robot's
   own proprioception (finger width + TCP history as text, #58), never object state.
5. Simulation, one scene, scripted skills.
6. Tip cells are skill-limited: plate+tip 1 vs 0, and bin+tip 3 vs 8 in greedy's favour. From the batch-1 labels,
   upright on a lying mug at plate stage 0 succeeds in ~30% of rollouts and completes the task in ~10%.
7. One Arbiter episode has no disturbance recorded: test-02000491-slip (block_to_shelf). Its slip waits for
   holding(block_1) plus 38 steps. The privileged task level stays at 0 through the whole carry (place_in running
   from step 252), so the hold condition never registered at an Arbiter tick. The task was completed at step 324
   and the episode ended at step 336, before the slip's step-450 deadline. Greedy's paired episode got its slip
   at step 224 and failed. This is the "kind none, n=1" row and the "slip n=39" above.
8. r2a's 14 val60 failures all hit the 900-step limit in regrasp loops: regrasp is .789 of running ticks in
   failures vs .451 in successes; in the mug episodes the mug was lying for most of the episode. The stage judge's
   stage-1 recall in closed loop (greedy val60) is 29/114 = 25%, on every task.

## d1-2B as the Arbiter (LiquidAI/d1-2B, 2026-12-03/04; DECISIONS #117, #118)

Same test design as round two: seeds 2000400..2000599, crossed 4 tasks x 5 disturbance kinds, Sonnet stage judge,
round-two Switcher untuned (lack-of-progress trigger off). One arm only, at the user's instruction. Pre-declared in
`docs/PREDECLARED_D1.json` (branch `d1`, revision 2, before any test block). Comparators are the round-two runs,
NOT rerun (other machine, driver, date; no same-machine replication of r2b).

### Test headline (n=200)

| Arm | Success |
|---|---|
| d1-2B LoRA b12 (rank 16, 22,450 rows, no DAgger rows; adapter md5 839eb728) | **116/200 = 0.580** (blocks 24, 23, 25, 22, 22 of 40) |
| d3-mini r2b (round two; 31,509 rows incl. DAgger) | 159/200 = 0.795 |
| greedy foresight (PRIVILEGED, round two) | 115/200 = 0.575 |
| d1 - greedy, paired | +0.005 [-0.090, +0.100]; d1-only 45, greedy-only 44. C1 superiority FAIL, C2 non-inferiority (lower bound > -0.07) FAIL |
| d1 - r2b, paired | **-0.215 [-0.285, -0.145]**; d1-only 8, r2b-only 51. Not non-inferior |

Per task (d1 / r2b / greedy of 50): block_to_shelf 36/45/29, mug_on_plate 20/32/10, put_mug_in_bin 25/35/36,
stack_blocks 35/47/40. Per disturbance kind (of 40): slip 26/33/26, push 25/33/22, tip 18/23/20,
move_target 23/36/27, ee_bump 24/34/20. Judge cost $2.56 for the 200 episodes.

### Validation (all tuning here; 1,232 val rows offline; 26 val episodes closed loop, keyless mock planner)

| Model | train rows | top-1 | regret | goal_reached Brier | closed loop /26 |
|---|---|---|---|---|---|
| d3-mini zero-shot | 0 | .130 | .300 | - | - |
| d1-2B zero-shot (multiple readout) | 0 | .167 | .296 | - | 0 |
| d1 LoRA b1 | 7,479 | .346 | .101 | .073 | 11 |
| d1 b1 + ctx (subgoal and done-when in the yes/no questions) | 7,479 | .367 | .107 | .062 | 8 |
| d1 b1 + rec2 (recovery rows weighted 2x) | 7,479 | .347 | .100 | .069 | 10 |
| d1 b1 + lr 2e-4 | 7,479 | .386 | .083 | .044 | 16 |
| d1 b1 + LoRA r32 + vision projector | 7,479 | .370 | .084 | .037 | 17 |
| d1 b1 + yes/no questions first | 7,479 | .347 | .103 | .078 | not run |
| **d1 LoRA b12 (tested)** | 22,450 | .388 | .070 | .038 | **17** (19 with lack-of-progress trigger K=3, M=10) |
| d1 b12 + ctx + rec2 | 22,450 | .410 | .071 | .039 | not run |
| d1 b12 + ctx | 22,450 | .378 | .080 | .046 | not run |
| d3-mini r2a | 7,479 | .381 | .065 | .028 | - |
| d3-mini r2b | 31,509 | .448 | .061 | .037 | 23 |

Counts for the closed loop and the b12 row were read from the result files by the boss; the other offline rows
are from the workers' offline_eval JSONs (`remote_backup/d1/`). Validation 17/26 = 0.65 against test 0.58.

Latency (K=16, single request): training box, b1 adapter, p50 41 ms eager / 32 ms compiled (gate 80 ms passes).
Test box (slower), b12 adapter: p95 90.8 ms eager (FAILS the 80 ms gate), 61.0 ms compiled (passes). The test was
served eager; the loop's action delay is fixed at 4 steps, so latency does not enter the success count.

### Late 4 Dec additions (DECISIONS #120)

Closed-loop validation on 52 episodes (seeds 1000000..1000051, mock planner, one box, trigger off unless stated):

| Model | val52 |
|---|---|
| d3-mini r2b | 44/52 |
| d1-2B b12 (tested adapter) | 30, 35, 34 |
| d1-2B b12 + lack-of-progress trigger K3 M10 | 38, 35, 34 |
| d1-2B b12, cross-entropy + r64 (B) | 29; with trigger 31 |
| d1-2B B + order-consistency stage | 32; with trigger 34 |
| GLiDE-2B variant A, b1 data, 998 steps | 25/52 |

Identical runs agree on 43-47 of 52 episodes. Trigger effect on b12: +5.1 points [-7.7, +18.6]. EXTRAPOLATED (not measured) 200-episode
figure for b12 + trigger: about 126/200, 95% roughly 97-156; the pre-declared test of this arm was stopped at the user's request before
any outcome was written. Offline: B top-1 .423 / regret .085 / goal_reached Brier .064; B + order consistency .418 / .087 / .065;
identity-vs-shuffled top-1 agreement b12 .725, B .745, B + order consistency .775 (+.030 [+.006, +.054] over B).

### Caveats (d1)

- The tested adapter was fixed in advance, then confirmed after a validation sweep: no longer selection-free.
- d1's training set has no DAgger rows (their frames were lost), 22,450 rows against r2b's 31,509: the gap to
  r2b mixes model and data. The like-for-like offline pair is b1 against r2a (regret .101 vs .065).
- Test seeds were used once before (round two). Comparators come from another machine and were not rerun.
- lr 2e-4 and r32+projector helped on the small set both offline and closed loop but were not trained on b12.
- GLiDE-2B: see DECISIONS #118.

## GLiDE-2B as the Arbiter (fastino/GLiDE-2B, 2026-12-04; DECISIONS #119)

Offline validation only (1,232 val rows, 24 episodes); no closed loop, no test episodes. The released checkpoint
has NO vision encoder. Variant A = GLiDE-2B + grafted Qwen3.5-2B vision tower (NOT a vendor configuration; its
zero-shot is not a real vendor zero-shot). Variant B = as released, text only. Four forward passes per decision.

| Model | top-1 [95% CI] | regret |
|---|---|---|
| GLiDE zero-shot A (grafted vision) | .150 [.105, .211] | .277 |
| GLiDE zero-shot B (text only) | .140 [.105, .183] | .292 |
| d1-2B zero-shot / d3-mini zero-shot | .167 / .130 | .296 / .300 |
| **GLiDE A LoRA, b1 data, 998 steps (about 1.07 epochs; d1 and d3 used 2 epochs)** | .370 [.277, .459] | .092 [.072, .111] |
| d1 LoRA b1 / d3-mini r2a (same rows, 2 epochs) | .346 / .382 | .101 / .065 |

Paired on the same rows (worker's row-aligned bootstrap): GLiDE LoRA vs d1 b1 top-1 +.024 [-.011, +.055] (tie);
vs d3 r2a regret +.027 [+.008, +.048] (worse). Latency K=16, one other process on the GPU: p95 297-299 ms
zero-shot, 291-292 ms with the LoRA merged: FAILS the 80 ms gate by about 3.6x. The grafted tower's patch
embedding ran a slow Conv3d fallback (7 s/state) until replaced by the equivalent Linear (moves P by up to .022
against the vendor conv, same top-1). Adapter md5 d8e6831d, `remote_backup/glide/`. Licence: Fastino Community
License (research and evaluation allowed). Details: `docs/GLIDE_NOTES.md` on branch `d1`.

## Round one

### Kill test (pre-declared n=200, PREDECLARED_TEST200.json; DECISIONS #62, #82)

Setting: Isaac counter scene, mid skill level, noisy-state scripted skills, every episode disturbed once,
planner = Sonnet stage judge on images (sonnet_stage, 512 px render, 65-step latency), fixed 4-step action delay,
test seeds 2000100..2000299 (fresh; never used for tuning), paired by seed.

| Arm | Success | |
|---|---|---|
| Arbiter v4b (rank-16 LoRA of d3-mini; **images + proprioception**) | 133/200 = 0.665 | |
| greedy foresight (PRIVILEGED sim lookahead, same Switcher) | 113/200 = 0.565 | |
| paired difference | +0.100 [+0.035, +0.165] | Arbiter-only wins 32, greedy-only 12, paired SE 0.0325 |

- C1 superiority (diff >= +0.10 and 95% CI excludes 0): PASS, at exactly the threshold.
- C2 non-inferiority (lower 95% bound > -0.07): PASS.
- Per cell (task and disturbance are confounded, n=50 each): shelf+move_target 46 vs 34; stack+push 47 vs 38;
  bin+slip 40 vs 39; plate+tip 0 vs 2.
- Secondary, descriptive only (declared before the test): excluding plate+tip (n=150) 133 vs 111, +0.147 [+0.067, +0.227].
- Interim reads (no stopping): n=48 +0.125 [-0.042, +0.292]; 96 +0.094 [+0.000, +0.188]; 144 +0.104 [+0.028, +0.181].
- Per episode, Arbiter vs greedy: starts 15.6 vs 31.8, escalations 6.4 vs 2.7, done 9.5 vs 11.5, recovered 163 vs 164.
- No infrastructure re-runs in either arm. Stage-judge cost of the Arbiter arm: 1,764 calls, $2.43.

Caveats that go with this result (DECISIONS #82):
1. C1 is met with zero margin (one success fewer fails it).
2. v4b was the best of four candidates on the same 48 validation episodes (v2 27, v3b 18, v4b 33, v4a 29; greedy 28),
   selected by the pre-declared rule before any Arbiter test episode; test seeds untouched.
3. The input is images + the robot's own proprioception (finger width + TCP position history as text; #58), not
   images only; the ablation below shows the disturbed-state choice leans on the proprioception text.
4. Greedy foresight is privileged (simulator lookahead), so it is a strong but not a deployable baseline.
5. Each task met only one disturbance kind (make_episodes bug, #64): results are 4 task+disturbance cells.
6. plate+tip is a skill failure for every method (Arbiter 0/50, greedy 2/50, oracle 1/6 on val; #66).
7. Simulation only, one scene, scripted skills.
8. Arbiter latency gate: p95 81.3 ms vs 80 ms on the 600-iteration quiet rerun (FAIL by 1.3 ms; below).
9. In 13 of the 400 test runs (7 Arbiter, 6 greedy) the disturbance fired at its deadline without its hold
   condition (see below); excluding them (post-hoc) gives +0.094 [+0.031, +0.157].

### Disturbances that fired at their deadline without their condition (round one, post-hoc)

In the round-one eval, slip / move_target / ee_bump wait for their hold condition and fire at step 450 without
it if it never holds (e.g. a slip with nothing held). Counted from the test200 traces (disturbance step == 450):

| Arm | Episodes (of 200) | Cells | Successes among them |
|---|---|---|---|
| Arbiter v4b | 7 | shelf+move_target 5, bin+slip 2 | 3 |
| greedy foresight | 6 | shelf+move_target 6 | 1 |

4 episodes have it in both arms. POST-HOC, NOT PRE-DECLARED, descriptive only: excluding the 9 episodes with a
deadline firing in either arm (n=191), Arbiter 128 vs greedy 110, paired difference +0.094 [+0.031, +0.157]
(10,000 bootstrap resamples). The pre-declared result above uses all 200 episodes.

### The failed first kill test (v1), kept

Test block 1 (seeds 2000000..2000047, n=48, MockPlanner own-head stage, Arbiter v1): Arbiter 0.208 (10/48),
greedy 0.562, vlm_only_1hz 0.542, no_recovery 0.125, random 0.042, cnn 0.000; Arbiter - greedy -0.354 [-0.500, -0.208]
-> FAIL. Offline (v1 on test labels, n=715): top-1 0.404 [0.368, 0.441]; LoRA - zero-shot top-1 +0.250
[+0.204, +0.297] (gate pass); ECE no_option 0.118 (gate fail). These seeds were not reused.

### Every Arbiter variant (validation)

Closed loop, 48 val episodes (val seeds offset 24..71), sonnet_stage; cells bin+slip / stack+push / plate+tip / shelf+move_target:

| Variant | Change | val48 | Cells | Offline top-1 / regret / Brier(uncal) (917 val rows) |
|---|---|---|---|---|
| v2 | v2 labels (fu250, fixed escalate/retreat q), + DAgger-1, 2 epochs | 27/48 | 8/10/0/9 | .326 / .079 / .0875 |
| v3a | v2 with rank 32 | not run (offline same as v2) | | .324 / .072 / .0802 |
| v3c | v2 with stereo, K <= 8 | aborted (did not fit the schedule) | | .427 (of K<=8) / .057 / .0808 |
| v3b | v2 recipe on merged_v3 (+DAgger-2) | 18/48 | 5/5/0/8 | .314 / .069 / .0876 |
| v4a | v3b + training-only privileged aux targets | 29/48 | 7/11/0/11 | .348 / .064 / .0809 |
| v4b | v3b + proprioception State line | **33/48** | 11/12/0/10 | .378 / .047 / .0657 |
| greedy foresight | | 28/48 | 9/9/0/10 | |
| oracle (PRIVILEGED), 24 eps, clean rerun | | 18/24 | 6/5/1/6 | |
| round two: r2a | v4b recipe, round-two library + batch 1 (7,479 rows) | val60 46/60 (not val48) | crossed | val top-1 .381 |
| round two: r2b | + batch 2 + DAgger under r2a (31,509 rows) | val60 49/60 | crossed | val top-1 .448 |
| round two: r2a + lack-of-progress K=3 M=10 | Switcher variant, validation only | val60 50/60 | crossed | - |
| round two: r2a + lack-of-progress K=5 M=20 | Switcher variant, validation only | val60 48/60 | crossed | - |

- Paired on val48: v4b - greedy +0.104 [+0.000, +0.229]; v4b - v3b +0.312 [+0.167, +0.458]; v3b - v2 -0.188 [-0.354, -0.021].
- The first oracle-24 run is VOID (skill code contaminated, #65; it also read 18/24). A v4b run with 0 episodes
  (queue bug) is filed as v4b_FAILED1. Own-head (MockPlanner stage) v3b on 24 val episodes: 11/24.
- v3b diagnosis (#73): threshold fire rates offline equal to v2's; in closed loop regrasp takes 60% of running ticks
  (v2 39%, v4a 58%, v4b 41%) and all 14 episodes v2 won and v3b lost time out in a regrasp loop.
- Earlier, on 24 val episodes: v1 5/24, v2 12/24, greedy 10/24 (sonnet_stage); own-head v2 9/24 vs greedy 11/24.

### Image ablations (917 val rows; choice top-1 / regret)

| Model | normal all | grey all | normal disturbed | grey disturbed | swapped image all | goal_reached AUC normal / grey |
|---|---|---|---|---|---|---|
| v2 | .332 / .078 | .278 / .088 | .288 / .099 | .288 / .106 | .224 / .158 | .960 / .627 |
| v3b | .314 / .070 | .273 / .111 | .322 / .077 | .280 / .134 | .219 / .165 | .951 / .632 |
| v4a | .351 / .063 | .279 / .117 | .361 / .066 | .285 / .142 | .206 / .158 | .956 / .769 |
| v4b (grey keeps the proprioception text) | .378 / .047 | .338 / .054 | .380 / .042 | .363 / .044 | .332 / .074 | .968 / .790 |

Text-only priors on the same rows: continue-the-running-option-else-grasp .252, always grasp .196, uniform .122.
Reading: the yes/no heads read the images in every model; v2's choice on disturbed states did not use the image;
the aux targets (v4a) and DAgger-2 (v3b) make it use the image offline; v4b's disturbed-state choice is carried
mostly by the proprioception text.

### Aux readout (v4a, training-only heads, 917 val rows; acc / AUC / majority-class acc)

holding_obj .937/.981/.736; gripper_open .897/.960/.611; obj_at_dest .980/.998/.915; above_dest (n=501)
.914/.929/.898; obj_moving .776/.829/.548; obj_tipped .795/.762/.745; obj_upright .759/.747/.724;
obj_present .967/.838/.967. Holding, gripper and at-destination are read well from the images; upright/tipped weakly.

### Latency (gate FAIL by 1.3 ms at p95)

600-iteration rerun (20 warmup), v4b adapter with the proprioception line (704 tokens), bench_latency, CUDA-graph
path, packed terse, N=2 mono 256, K=16, GPU empty before the run (0 MiB; the process in `gpu_sharing_after` is the
bench itself): p50 65.5 / p95 81.32 / mean 68.4 ms (layers 51.2 ms, encode 6.8 ms) -> p95 gate (<= 80 ms) FAIL by
1.3 ms (`remote_backup/runs/arbiter_meta/latency_v4b_proprio_600.json`). The earlier 60-iteration runs: with the
line p50 72.5 / p95 85.1, without (646 tokens) p50 73.6 / p95 86.4 ms, so the proprioception line adds no latency.
Closed-loop wall time per decision (13 envs sharing one server) is not the gate quantity; the closed loop uses a
fixed 4-step (80 ms) action delay for every method.

### Baseline scoring definition (greedy foresight / oracle)

The baselines score options with `finalize_q` from the data config of their branch server. In round one that server
was started without COVE_DATA_CONFIG, i.e. with configs/data.yaml: `label.escalate_q` and `label.retreat_q` unset, so
escalate_replan and retreat_and_hold are scored from their own rollouts. This is the baseline definition of the
round-one val48 and test200 greedy/oracle arms, and it is kept for every round-two baseline run
(configs/round2/data_baseline_scoring.yaml, round2 169bf34). Arbiter TRAINING labels use the v2 settings instead
(escalate_q 0.05, retreat_q 0.03; configs/data_v2_fu250.yaml, configs/round2/data_upright_trained.yaml). In closed loop
escalate never wins by argmax for any method (escalate_on_argmax false), so the difference touches retreat_and_hold only.

### Other notes

- Branching fidelity: replay divergence median 1.0 mm, p90 19.9 mm, 25.7% > 5 mm (gate FAIL as specified);
  the 1 m outliers came from Isaac env slot 0, which is idle in every evaluation since.
- Env coupling: batched Isaac envs are coupled (slot-shuffled repeats differ by ~+-10 per 128-episode cell,
  #70/#71), so single-run differences of that size between non-paired runs are noise.
- make_episodes confound (#64): task = tasks[i % 4], kind = kinds[(i + i//4) % 5]; with 4 tasks and 5 kinds each
  task always gets the same disturbance and ee_bump never occurs. Kept for the test (training and validation share
  it); a crossed design is in branch `round2`.
- Stage judge (offline, 200 val states): 0.84 at 512 px; with gripper width as text 0.81 (worse, not used).
<!-- END HAND-WRITTEN NOTES -->
