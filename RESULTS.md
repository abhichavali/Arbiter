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

## Sources

- none

## Notes

<!-- BEGIN HAND-WRITTEN NOTES (kept by cove.eval.report) -->
- No result has been reported yet. Every table above reads "not run" until real (backend=isaac, non-smoke)
  result JSONs exist; MockSim / smoke outputs are pipeline checks and are refused by `cove.eval.report`.
- First Isaac smoke (DECISIONS #20): the fidelity-gate push never touched the object, so that PASS is void and
  is not reported; camera placement and disturbance magnitudes are being fixed before data collection.
<!-- END HAND-WRITTEN NOTES -->

## VLA / action-chunking baseline (branch `vla`, 2026-11-30): VALIDATION ONLY, failed baseline so far

End-to-end chunked policies in the same harness (`kind: vla_chunk`, cove/vla/loop.py): same episodes, seeds,
disturbance schedule, success predicate (6-step ticks), 900-step limit, round-two eval config, pin code_md5_v2
2184933c (checked in every run). Inputs at run time: both head cameras (512 render -> 256 bilinear, JPEG q95 round
trip = demo storage), 17-D robot state (ee pos/quat, gripper width, 9 joints), instruction (the task goal text).
No planner, skills, Switcher or privileged state. Sim time is never slowed: query every k steps, chunk executed
from t + 4 steps (the fixed delay every method gets), previous chunk open-loop meanwhile. **No test episode was run.**

**Demos.** Demonstrator = the Arbiter r2b stack itself (MockPlanner with the TRACKED, privileged stage; no API
calls) on TRAIN seeds 110000..111199, crossed 4 tasks x 6 kinds (none + 5 disturbances), 50 per cell:
1,002/1,200 successful, 380,154 steps; plus oracle (privileged) top-ups: put_mug_in_bin+tip 8/10 (seeds
121000..121009). mug_on_plate+tip has 4 demos (r2b 4/50; oracle 0/10 on seeds 120000..120009, so no top-up).
The baselines therefore clone the system they are compared with. Successful demos per cell (of 50):
bin none/slip/push/tip/move/ee 42/35/42/16(+8 oracle)/49/43; stack 47/49/47/49/49/47; plate 45/44/43/4/42/41;
shelf 44/45/42/45/47/45. Training set after holding out 5% of episodes by seed hash: 957 episodes, 364,638 frames.

**Models.** ACT from scratch (LeRobot ACTPolicy, ResNet18 x 2 cameras, chunk 50, CVAE, MEAN_STD, ACT AdamW preset
lr 1e-5, batch 32, 60k steps; task as a 4-D one-hot in observation.environment_state since ACT has no text
input), trained by cove/vla/train_fast.py: same policy class, processors and optimiser as lerobot-train, own
loader reading the stored JPEG frames (lerobot-train was data-bound here; on 8 sampled frames state, task one-hot,
50x7 action chunk and pad mask are bit-identical to LeRobotDataset's, images differ by 1.3-1.7/255 = AV1 vs JPEG).
SmolVLA = lerobot/smolvla_base (Apache-2.0, ungated; verified on the box) fine-tuned with the documented
lerobot-train recipe, deviations in /workspace/logs/vla/smolvla_v1.RUNLOG.txt (main one: 2 x 32 gradient
accumulation instead of batch 64 for GPU sharing, schedule matched in updates; 20k updates, 4.90 GPU-h).

**Every variant (crossed val60 = seeds 1000000..1000059, the episodes of r2b 49/60 and greedy 30/60):**

| Variant | Checkpoint md5 | Execution | val60 | Notes |
|---|---|---|---|---|
| act_v1 | 63eb6316 | every 10 steps, latest chunk | 5/60 | bin 1, plate 1, shelf 3; final level 0 in 51/60 |
| act_v1 | 63eb6316 | every step, temporal ensembling m=0.01 | 2/60 | |
| act_v1 | 63eb6316 | every 10, latest, align_delay | 2/60 | chunk element d executed d steps after its observation |
| act_v2_trim (pauses removed) | 6c49201f | every 10, latest, align_delay | 1/60 | |
| act_v2_trim | 6c49201f | every step, ensembling, align_delay | 1/60 | |
| smolvla_v1 | 63045977 | every 10, latest, align_delay | 0/60 | final level 0 in 60/60 |
| act_v3 trim + no state | - | - | not evaluated | stopped at step ~15.5k of 60k (priority change) |

No-disturbance cell (12 val episodes, seeds 1000300.., kind none): act_v1 0/12, act_v2_trim 0/12, smolvla_v1 0/12.
Diagnostics (not variants): act_v1 on 12 TRAIN seeds that have demos, no disturbance: 1/12; ACT trained only on
the 17 successful demos of seeds 110000..110023 (15k steps) and run on those same 24 episodes: 0/24.
So neither baseline can do the tasks even undisturbed: "cannot do the task", not "cannot recover".

Held-out action error (5% of demo episodes, 1,942 samples, mean |a - a_demo| at horizons 1/10/50): act_v1
.059/.073/.101, act_v2_trim .095/.108/.122, smolvla_v1 .081/.096/.128; zero-motion predictor .168/.172/.189,
repeat-previous-action .038/.078/.158; gripper sign agreement .97/.97/.95. Offline fit is good; closed loop fails.

**Pause finding.** The demos contain timer-driven pauses of the stack: the first ~65-75 steps wait for the first
plan (modelled planner latency, hold-controller jitter), and ~6-step exact-zero runs follow every skill switch
(4-step action delay); 27.6% of frames have max|a| < 0.05. The images cannot show these timers, so identical
observations map to "wait" and to "go", and act_v1 sits at its start pose for hundreds of steps (recorded frames).
Removing the pauses (act_v2_trim, 283,532 frames) removed the freeze (the arm leaves home within 60 steps) but the
policy then closes the gripper on nothing and retries until timeout (per-10-step tracks in the traces): grasp
placement is not precise enough. The overfit check (0/24 on its own training episodes) leaves open whether a
remaining pipeline mismatch or the demonstrator's own per-step perception noise (the scripted skills act on noisy
object estimates the images do not show) is responsible; an open-loop Isaac replay of recorded demo actions,
which would separate the two, was not run.

**Latency caveat.** Policy compute per batched query (12-13 envs, GPU shared with training jobs), per-episode
medians: ACT 35-42 ms p50 / 49-59 ms p95 (alone), 77-84 / 232-264 ms (next to SmolVLA training); SmolVLA
326-435 ms p50 / 396-493 ms p95. Every run used the fixed 4-step (80 ms) delay, which under-models SmolVLA and
ACT-under-load; the measured-delay mode exists (`delay_mode: measured`) but was not run.

**Cost.** Demos: two collectors x about 5.3 h wall on a shared GPU (+ about 0.5 h oracle top-up); ACT v1 1.81,
v2 2.15 GPU-h (+ 0.19 check, about 0.5 overfit, 0.6 stopped v3); SmolVLA 4.90 GPU-h; 11 val runs about 0.15-0.6 h
each. Files: results remote_backup/vla/val/*/disturbance_recovery__*.json (box: /workspace/runs/vla/val),
checkpoints /workspace/runs/vla/train/{act_v1,act_v2_trim,act_overfit24,smolvla_v1}, demos /workspace/data/vla.
