
## Notes (honest record of what was tried)

- Re-simulations are not deterministic run to run (Sonnet stage-judge calls, extra overview-camera render passes,
  2-env instead of 13-env batch). `clean_put_mug_in_bin` (seed 1000040) succeeded at 5.76 s in a first recording
  (17:17 UTC, earlier camera pose) and did NOT succeed in either of two later re-recordings with the final camera
  pose (the file on disk is the last failed one: kept as a second honest failure). Seed 1000000 was then recorded
  as the clean put-mug-in-bin clip (`clean_put_mug_in_bin_s1000000.mp4`, success).
- Side-by-side candidates (logged val60: Arbiter+LOP succeeded, greedy did not): 01000034 slip, 01000030 ee_bump,
  01000003 move_target, 01000023 move_target, 01000047 ee_bump, 01000026 move_target. In the re-simulation the
  Arbiter did NOT succeed on 01000034 (slip), so that pair was dropped. Greedy foresight is slow on the shared GPU
  (~15 min wall per 18 s episode), so only the pairs listed in the table were recorded.
- `fail_tipped_mug` is the known failure mode (tipped mug -> upright/regrasp loop, lack-of-progress masks and
  escalations, no success).
- Sim speed while the r2b LoRA training shared the GPU: ~0.1x real time (a control step took ~0.1 s of physics
  for 2 envs plus ~0.1 s of loop work); the videos play back at real time (25 fps = 2 control steps per frame).
