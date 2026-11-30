# Abstraction experiment, round-two conditions: pre-specified rules (written before any run)

Validation only (crossed val60, seeds 1000000..1000059). No test-split episode without an approved pre-declaration.

## Fixed levels
- coarse, fine: own library (cove/skills/abstraction_library.py), own scripted plans + recovery
  (cove/skills/levels.plan_spec) as behaviour policy, MockPlanner script and branch follow-up; round-two label recipe;
  collect.n_frames 2. Configs: configs/abstraction/{data,data_baseline_scoring,eval}_<level>.yaml.
- mid: NOT retrained. References: r2a (batch 1, 7,479 rows, val60 46/60, matched data) and r2b (31,509 rows, 49/60).
- Fine has no re-orientation skill (pure primitive library), so its tip cells are weak by construction: every
  fixed-level comparison is reported overall AND excluding tip.
- Ceilings (oracle + greedy, baseline-scoring branch server, crossed val60) are measured per level before training.

## Mixed library ("the model picks its own level")
- Library: union coarse + mid + fine (shared names once); held out push_to, nudge_y, yaw_nudge.
- Follow-up / reference continuation for branching = the MID plan (caveat: the yardstick is mid-flavoured).
- K rule (primary, non-privileged, static): for judged stage s of n, each level's plan tail from index
  floor(len(plan) * s / n) followed by its recovery steps; round-robin coarse, mid, fine; keep the first 15, then
  retreat + escalate (always), fillers only if the scripted list is shorter. (abstraction_library.mixed_stage_order)
- Trace: option_sets[].levels (level per offered option), ticks[].lv (offered count per level at each decision), so
  "picked level" is read against "offered share".

## Pre-specified alternative K rule (validation variant; run ONLY if mixed underperforms the best fixed level)
Duration-matched quota. R = remaining stages (n - s) x 100 control steps (nominal, static). D_l = the level's
mean chunk duration in control steps from the round-two Isaac level stats (coarse, mid, fine). Weight
w_l = exp(-|ln(D_l / R)|); slots_l = max(2, round(15 * w_l / sum(w))), trimmed from the largest quota until the total
is 15; each level contributes its first slots_l entries of the primary per-level list (plan tail, then recovery);
then retreat + escalate. Non-privileged (judged stage only). Same data, same training recipe; val60 only.

## Stated deviation (boss decision 2026-11-30, written BEFORE the fine ceiling rerun): level-matched scoring, FINE only
Reason: the first fine ceilings (oracle20 5/20, greedy60 0/60) were dominated by the round-two no-op rule and short
scoring horizons, not by the fine skills (fine scripted plans complete 1.00 in the Isaac level stats).
Values fixed from the round-two Isaac level stats (remote_backup/runs/eval/abs/level_stats_r2code.json), not from
any validation outcome:
- label.noop_steps: 6 x (fine mean chunk 2.0 ticks / mid mean chunk 13.7 ticks) = 0.88 -> 1 step.
- follow-up horizon, scaled by the ratio of a level's scripted-plan duration including the per-chunk decision
  overhead (4-step action delay per chunk): mid 284 steps/episode + 2.8 chunks x 4 = 295; fine 286 + 16.6 x 4 = 352;
  ratio 1.19. Oracle follow_up_horizon 120 -> 143; label/branch follow_up_horizon 250 -> 298.
- Greedy foresight unchanged (horizon_steps 60, no follow-up); it is affected only through the no-op rule in the
  branch server's scoring.
Applies to configs/abstraction/{data,data_baseline_scoring,eval}_fine.yaml only; coarse and mid are unchanged.
Coarse extra greedy variant (also stated before running): greedy horizon_steps scaled by the coarse/mid mean chunk
ratio 63.0 / 13.7 = 4.6 -> 60 x 4.6 = 276 steps, val60 only, reported next to the standard greedy60.

## STOPPED (user decision, 2026-11-30 ~17:40 UTC: "Stop the abstraction queue stuff")
The queue was killed by the boss during the fine greedy60 rerun. Results run so far (crossed val60, sonnet_stage,
baseline-scoring branch servers; files in remote_backup/runs/eval/abs/, logs in remote_backup/logs/abs/):

| Level | Oracle (first 20 val episodes) | Greedy (60) |
|---|---|---|
| coarse | 17/20 (excl. tip 14/16) | 21/60 (excl. tip 18/48; shelf 0/15, plate 0/15) |
| fine, round-two scoring | 5/20 (excl. tip 4/16) | 0/60 |
| fine, level-matched scoring (noop_steps 1, oracle follow-up 143) | 1/20 (excl. tip 1/16; deadline-fired 12) | INCOMPLETE: killed mid-run, no result file, 0 episodes written |
| mid (round two, reference) | 15/20; 34/40 over two blocks | 30/60 |

Level skill stats (Isaac, round-two code): remote_backup/runs/eval/abs/level_stats_r2code.json.
Never run: any collection, branching, labelling or training at coarse / fine / mixed; the coarse val60 Arbiter; the
coarse greedy60 with horizon 276; the mixed library (only code + tests exist); the alternative mixed K rule; the
co-design round (no OpenRouter spend). Anthropic spend for the job (stage judge): 2,362 calls, $3.29
(/workspace/cove_abs/runs/api_ledger.jsonl).
