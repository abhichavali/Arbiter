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
