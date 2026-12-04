# d1 closed-loop test plan (DRAFT, for the boss to review and finalize)

Machine-readable draft: `docs/PREDECLARED_D1_DRAFT.json` (status `DRAFT`). The boss writes the final version to
`/workspace/runs/eval/test_d1/PREDECLARED_D1.json` on the eval box with `"status": "FINAL ..."`. The runner
(`scripts/remote/d1_test.sh`) will not start a test block without that file, its `block_order` entry for the block
and its `arbiter_pins` for the arm.

## 1. Question

Does LiquidAI d1-2B as the Arbiter (rank-16 LoRA on the round-two labels, and zero-shot) match or beat the
round-two results on the round-two test design? Comparators: Arbiter r2b (d3-mini LoRA) 159/200 and greedy
foresight (privileged) 115/200, on the same 200 test seeds. Neither comparator is rerun.

## 2. Seeds and design (same as round two)

- `eval_split=test`, seeds 2000400..2000599 (n = 200), 5 blocks of 40 at offsets 400/440/480/520/560. Crossed
  design: 4 tasks x 5 disturbance kinds = 20 cells, 10 episodes per cell, every block balanced.
- Seed reuse: these seeds were run once, in the round-two test, for r2b and greedy (2026-11-29/30). No d1 model
  and no zero-shot d3-mini model was ever tuned or evaluated on them. d1 was trained on round-two TRAIN episodes
  and checked on VALIDATION rows only. Zero-shot d3-mini never ran closed loop (RESULTS.md: "not run"). The
  decision to try d1 came after the round-two aggregate results were known. No per-seed test outcome was used to
  build or configure any new arm.

## 3. Arms and fixed model choices (no selection on validation, no test-time tuning)

| arm | Arbiter server | role |
|---|---|---|
| `d1_lora_b12` | `--model d1_lora --checkpoint /workspace/runs/arbiter/d1_lora_r16_b12/final --config configs/d1/arbiter_d1_b12.yaml` (d1 venv, transformers 5.19.0) | PRIMARY |
| `d1_zeroshot` | `--model zero_shot_d1 --config configs/d1/arbiter_d1_zeroshot.yaml` (`multiple` readout, shipped calibration) | descriptive |
| `d3_zeroshot` | `--model zero_shot_d3 --config configs/arbiter_v4b_eval_eager.yaml` (d3-mini, no LoRA, per-question prompts, softmax choice; venv_arbiter, transformers 5.17.0) | descriptive |
| `d3_r2b` | `--model d3_lora --checkpoint /workspace/runs/arbiter/lora_r16_r2b/final --config configs/arbiter_v4b_eval_eager.yaml` (adapter md5 baeb2f943e62ffb2b7be83ad5f64185f) | replication, offset 400 only |

- The d1 fine-tuned arm uses the b12 `final` adapter (end of the 2-epoch run on 22,450 rows). This choice is fixed
  now. The `best/` checkpoint and the b1 adapter are not candidates, and no validation result selects between
  adapters. Its md5 and `temperatures.json` go into `arbiter_pins` by timestamped addendum when the adapter
  arrives, before its first test block.
- The d1 zero-shot arm uses the `multiple` readout with d1's shipped calibration (`calibration: shipped`). The
  softmax readout is not a test arm.
- The Switcher is the round-two one, unchanged for every arm. It runs in the eval runner (`configs/arbiter.yaml` +
  `arbiter_overrides`, recorded as `loop.switch` in every result file), not in the Arbiter server: margin .15,
  patience 3, min_dwell 2, on_track .25/2, goal .8/2, no_option .7/2, min_alt_q .2, `done_keeps_current=true`,
  `escalate_on_argmax=false`, lack-of-progress off. The server configs' `switching` blocks are identical anyway.
  No threshold is tuned for any new arm. Zero-shot d3-mini's softmax q sums to 1 over options,
  so the round-two thresholds were not designed for it. That is a property of the descriptive arm, not something
  we correct.

## 4. Settings (identical to the round-two Arbiter arm except the Arbiter server)

Source: the recorded `config.eval` of `remote_backup/runs/eval/test_r2/arbiter_off*/disturbance_recovery__*.json`.
The round-two queue script itself is not in `remote_backup`. The command below was rebuilt from the recorded
config, and `load_eval_config` on the d1 tree reproduces that recorded config with 0 differing fields (checked
locally).

```
python -m cove.eval.run --exp disturbance_recovery --backend isaac --config configs/round2/eval_upright_trained.yaml \
  --data-root /workspace/data/r2 --planner sonnet_stage --set eval_split=test --set episode_offset=OFF \
  --set num_envs=13 --set render_hw=[512,512] --set loop.planner_latency_steps=65 \
  --set arbiter_overrides.switching.done_keeps_current=true --set arbiter_overrides.switching.escalate_on_argmax=false \
  --set episodes.test=40 --set methods.cove_arbiter.remote=127.0.0.1:PORT --set methods.cove_arbiter.model=MODEL \
  --set experiments.disturbance_recovery.methods=[cove_arbiter] --set experiments.disturbance_recovery.reference=cove_arbiter \
  --set require_code_md5=d5a69f3f885683198300e962103eb15d --set require_code_md5_v2=2184933c5c7740f5afbfef564b69dc40 \
  --set variant=test_d1_ARM_offOFF --out /workspace/runs/eval/test_d1/ARM_offOFF
```

`COVE_DATA_CONFIG=configs/round2/data_upright_trained.yaml` is set for the server and for the runner.
`methods.cove_arbiter.model` (and `.checkpoint` for d1_lora) is a label only: with `remote` set, the runner never
builds a model. d3_r2b keeps round two's recorded label (`d3_lora`, checkpoint null). `--data-root` is only
recorded: disturbance_recovery reads no data, so the box has only `data/r2/manifest.json`.

Each block dir gets `arbiter_provenance.json` (arm, model, config md5, Arbiter code md5, adapter / temperatures
md5 + temperatures, base model repo + pinned revision + cached snapshot commit, server package versions, GPU /
driver, tree REVISION, code_md5 / code_md5_v2) and a copy of the FINAL pre-declaration.

## 5. Plumbing check (validation seeds, before any test block)

`d1_test.sh plumb ARM`: 12 VALIDATION episodes (seeds 1000000..1000011, a subset of val60), sonnet_stage, the
same settings, one run per arm (`/workspace/runs/d1/plumb/ARM`). This checks the wiring only: the server loads,
the judge is reached with the workspace header, outcomes are written, latency is sane. Its success counts are
reported but select nothing and change nothing. If it shows a defect, the fix keeps code_md5_v2 and is recorded by
addendum before FINAL.

A keyless check has already run (mock planner, no API), see section 10.

## 6. r2b replication block

`d3_r2b` runs offset 400 once (seeds 2000400..2000439), first in the queue. Original: 32/40 on box 1. Use:
descriptive. It reports cross-machine reproducibility (new box, new driver 580.126.09, the d1 tree's Arbiter
server, a separately started run instead of one sharing the GPU with greedy), seed by seed against the original
block. It does not replace the original r2b numbers in any comparison. Isaac is not bit-deterministic across
machines, so per-seed disagreement is expected. Infrastructure pause (proposed): if the replication is below 26/40
(about 2.5 binomial SD under 32/40 at p = .8), the queue pauses before any new-arm block for an infrastructure
check. The result is reported either way.

## 7. Comparisons

Method: `scripts/remote/d1_test_analysis.py`, the same paired bootstrap as `final_analysis_r2.py` (per-seed
difference, 20,000 resamples, `random.Random(0)`, percentiles 2.5/97.5). It reproduces round two's
+0.220 [+0.140, +0.300] on the round-two files.

Primary (on the complete n = 200 only):
- P1 `d1_lora_b12` vs greedy, the round-two criteria: C1 superiority = diff >= +0.10 AND the 95% CI excludes 0;
  C2 non-inferiority = CI lower bound > -0.07.
- P2 `d1_lora_b12` vs r2b (159/200): paired diff + 95% CI. Non-inferior to r2b if the lower bound > -0.07 (the
  round-two margin). Better than r2b only if the CI excludes 0 above. Caveat: r2b ran on another machine at
  another time (section 9). The replication block is the only measure of that effect, and only on 40 seeds.
- Two primary comparisons, no multiplicity correction. P1 is the headline.

Descriptive: `d1_zeroshot` and `d3_zeroshot` vs greedy and vs r2b (same statistics, no criteria); every arm by
task, by scheduled disturbance kind and by cell; excluding tip; excluding deadline-fired disturbances;
judge cost; closed-loop Arbiter latency (p50/p95 per call; the loop's action delay is fixed at 4 steps for every
arm, so a slower model is not penalised in sim time); interim reads after every block, with no stopping for
results.

## 8. Block order and execution

One block at a time on the eval box (GPU lock), each block in its own process with its own Arbiter server.

Proposed order (16 blocks). Arms are interleaved so a credit stop leaves balanced partial results. d1_lora_b12
goes last because its adapter arrives last:

1. d3_r2b 400
2. d1_zeroshot 400, d3_zeroshot 400, d1_zeroshot 440, d3_zeroshot 440, ... d1_zeroshot 560, d3_zeroshot 560
3. d1_lora_b12 400, 440, 480, 520, 560

Risk: the primary arm runs last, so a credit stop hurts it most. Alternative for the boss: when the adapter
arrives, insert d1_lora_b12 blocks right after the next finished zero-shot pair (fix this by addendum before
FINAL, since the queue follows `block_order` strictly).

Infrastructure rule (as round two): a block that crashes or ends incomplete (box stop, API outage, server death)
is renamed `ARM_offOFF_FAILED1` (never overwritten or deleted) and rerun whole, once, on the same seeds. A second
failure (`_FAILED2`) stops the test. Every rerun is reported. Arms run separately, so this rule is per arm-block
(round two's whole-block-of-both-arms rule had to be applied per arm in practice).

## 9. Known caveats

1. The d1 fine-tune data has no DAgger rows: 22,450 rows (batch 1 7,479 + batch 2 14,971) vs r2b's 31,509 (+ 9,059
   DAgger-under-r2a rows whose frames were not backed up). d1_lora_b12 vs r2b is "different model and less,
   non-DAgger data", not a like-for-like model comparison.
2. Stage judge: Sonnet (sonnet_stage, as round two), now called with a key not scoped to a workspace plus the
   `anthropic-workspace-id` header (commit c5e9920). Same model and prompt, different account path. Judge behaviour
   can drift over time; round two ran 2026-11-29/30.
3. Software stacks differ: d1 runs in the d1 venv (transformers 5.19.0, torch 2.9.1), d3 in venv_arbiter
   (transformers 5.17.0, torch 2.9.1). The eval tree is the d1 branch: same code_md5 / code_md5_v2 as round two,
   but the Arbiter server is from the d1 tree, not round two's `/workspace/cove` (4e71e8d+dirty). For the d3 path,
   `cove/arbiter/{model,prompt,switching,calibration,fast}.py` and `configs/arbiter_v4b_eval_eager.yaml` are
   byte-identical to the backed-up box-1 tree.
4. Different machine and driver (580.126.09 vs 580.95.05), and Isaac is not bit-deterministic across machines.
   Round two ran Arbiter and greedy concurrently on one GPU; here arms run alone. Comparators are not rerun.
5. Seeds reused (section 2). The comparators' results on these seeds were known when d1 was started, but nothing
   was fitted to them.
6. Zero-shot arms run under Switcher thresholds tuned for fine-tuned sigmoid q (d3_zeroshot's q is a softmax).

## 10. Box state and keyless checks (eval box, vast 63981961, 2026-12-04)

- Box: `ssh -p 21066 root@98.142.241.120`, RTX 5090, driver 580.126.09, image isaac-lab 2.3.2 (Isaac Sim
  5.1.0-rc.19), 96 cores, 188 GB RAM, 80 GB disk (34 GB used after setup).
- Tree: d1 at adfee09, synced to `/workspace/cove` (REVISION written by hand: `sync.sh` exits under `set -e` on a
  clean tree before it writes REVISION, because `[ -n "" ] && echo +dirty` returns 1). code_md5 d5a69f3f...,
  code_md5_v2 2184933c... on the box.
- Envs: Isaac env (Kit python 3.11, torch 2.7.0, anthropic 2.17.0, whose `Anthropic(...)` takes
  `default_headers: Mapping[str, str] | None`); venv_arbiter (torch 2.9.1, transformers 5.17.0, fla 0.5.2);
  venv_d1 (torch 2.9.1, transformers 5.19.0; `aten._flash_attention_forward` ok on sm_120). HF cache:
  LiquidAI/d1-2B @ 8d1a2371, vllm-sr/d3-mini @ df99bf4c.
- Uploaded: `/workspace/data/r2/manifest.json` only (disturbance_recovery reads no data; no frames, no labels) and
  `/workspace/runs/arbiter/lora_r16_r2b/final` (adapter md5 baeb2f94..., checked on the box).
- Isaac with cameras on this driver: `smoke_isaac.py --num_envs 8` exit 0 (no segfault; frames mean 157 / std
  45; 67 camera frames/s; branching fidelity PASS; all disturbances ok; reset repro 0.0).
  `pytest tests/test_isaac_remote.py -m gpu`: 13 passed, 1 xpassed.
- Keyless closed loop (`d1_test.sh smoke ARM 26`: VAL seeds 1000000..1000025, MOCK planner, otherwise the test
  settings, 13 envs; not a finding):
  - d3_r2b: 23/26, 460 s for 26 episodes including Isaac start-up, Arbiter call p50 138 ms.
  - d1_zeroshot: 0/26, every episode a 900-step timeout, 518 s, Arbiter call p50 79 ms. goal_reached stays at about
    0.01-0.27 (threshold 0.8), so `done` never fires (0 vs r2b's 196). Finished options are restarted (1,511
    starts vs 224) and the stage never advances. With the round-two Switcher (no tuning allowed here), expect
    d1_zeroshot near 0 on the test.
- Time estimate: mock-planner wall is about 15-20 s per episode including start-up. Round two's Arbiter arm
  (sonnet_stage, sharing the GPU with greedy) took 1,291 s per 40 = 32 s per episode. Expect 15-25 min per
  40-episode block with the judge, so about 1.5-2 h per 200-episode arm, and about 4.5-7 h for the 16 blocks,
  i.e. about $3-4 of box time. Judge: about $0.43 per block (round two: $2.14 per 200).
- Gates checked on the box without a key and without episodes: `test` without the API env refuses; without
  `PREDECLARED_D1.json` it refuses; with a DRAFT status it refuses (throwaway `PERSIST_DIR` in /tmp, deleted);
  a block not in `block_order` is refused; unfilled pins are refused. `plumb`, `test` and `queue` never ran.
