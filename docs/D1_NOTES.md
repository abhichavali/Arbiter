# d1-2B notes (LiquidAI/d1-2B as the Arbiter)

Branch `d1` (from `round2` 55ea33b, the tree of the round-two results). Code: `cove/arbiter/model_d1.py`
(`D1Adapter`), `grad_check_d1.py`, `offline_eval.py`; switches in `train_lora.py` (`model.kind: d1`),
`bench_latency.py` (`--kind d1`), `cove/eval/methods.py` (`d1_lora`, `zero_shot_d1`); configs `configs/d1/`;
remote scripts `scripts/remote/d1_bootstrap.sh`, `scripts/remote/d1_run.sh`; local source fetch `scripts/d1_fetch_src.sh`.

Tags: [verified] = read in the checkpoint's source or run locally; [unverified] = needs the real weights / GPU.

## 1. The checkpoint

| | |
|---|---|
| Repo / revision | `LiquidAI/d1-2B`, main = `8d1a2371d74692795ed438fef5c425f2978c80f0` on 2026-12-03, pinned in every config [verified: Hub API; the 30 source files at this revision are byte-identical to the ones reviewed] |
| License | LFM Open License v1.0 (not Apache) [README] |
| Params | 1.92 B [README]. LFM3 text backbone, 24 layers = 13 gated short-conv + 5 sliding-window (256) + 6 global attention, hidden 2048, MLP 7680, 16 q / 4 kv heads, head_dim 128, vocab 128,000, tied embeddings; LFM3-VL vision tower 14 layers, patch 16, merge 2 [verified: config.json] |
| System One settings | `d1_attention: set`, `d1_set_size: 16`, `d1_codes: 2`, `d1_numbers: true`, `d1_vision_max_pixels: 1,638,400` [verified: config.json] |
| transformers | model card: `>=5.19`; config.json written by 5.19.0 (pinned in `d1_bootstrap.sh`). The LFM3 classes are vendored copies registered over transformers' own [verified: native_lfm3.py] |
| Images | processor min 65,536 px, so a 256x256 frame = 16x16 patches -> 64 LM tokens (same as d3-mini) [verified: processor_config.json; token count unverified] |

## 2. How d1 answers [verified from runner.py, prompt.py, attention.py, slots.py, api.py, calibration.py]

- Prompt (ChatML, no system turn): `<|startoftext|><|im_start|>user\n<media markup><state>\n\n\nQUESTION:\n<question
  block><|im_end|>\n<|im_start|>assistant\n<think></think>` and the answer is READ at one or more answer slots; no
  token is generated. A string state is written verbatim; media (PIL images) head the user turn, each expanded by the
  processor's chat-template markup.
- `set` attention (`attention.pack_set`, `Sees`): the state once, then up to 16 questions packed after it, each
  `QUESTION:\n<block>...<think></think>` with its own slots. On full-attention layers the state reads everything and
  a question reads the state and itself; conv and sliding-window layers stay causal over the packed row.
- Slot readout (`prompt.readout`): log-softmax over the vocabulary at the slot, each option's best token form, a
  softmax over options.
  - `noul`: forms yes/Yes/YES vs no/No/NO; P(yes), tempered.
  - `choice` with `multiple: true`: the block lists `"name": description` lines and asks "Reply with yes or no for
    each option."; after `<think></think>` come K markers `"name":`, one slot each (the colon token), each read as a
    noul. This is a "typed" answer: UNtempered in `run`, then mapped through the `multiple` table in `api.answer`.
  - plain `choice`: codes A, B, ... (K <= 26), one slot, softmax over the codes, tempered.
- Shipped calibration (`calibration.json`): `default` temperature 1.3374, no per-bucket temperatures (so every noul
  and plain choice uses 1.3374), and monotone tables (`multiple`, `found:*`, `box`, ...).
- `SystemOne.__init__` calls `fuse_projections` (q/k/v/gate and w1/w3 as one stacked matmul): inference only.

## 3. Our mapping (ArbiterPrompt -> one d1 request)

One packed sequence per state, 4 questions in this order (4 <= 16, one forward pass):

| question | d1 type | read as |
|---|---|---|
| choice | `choice`, `multiple: true`, criteria `{name: option card}` in presented order | K slots, logit_k = max log p(yes forms) - max log p(no forms) |
| on_track, goal_reached, no_option | `noul` with criteria true/false texts (our d3 wording, "Yes: "/"No: " prefixes stripped) | 1 slot each, same logit |

- Option name = the call, e.g. `grasp(obj=mug_0)`, `lift(obj=mug_0, height=0.15)` (distinct in every round-two
  row; `#2` suffix otherwise). Card text = `option_text` (card, `[recovery]`/`[escalate]` tag, done-when).
- State = the v4b State block (goal, subgoal, running option, frames line, `robot:` proprio line), the running
  option prefixed with its name, then `Available options:` with the K names (the no_option noul reads the state, not
  the choice block, on the full-attention layers). Media = the 2 mono 256 px frames, oldest first.
- Why `multiple` and not K nouls or a plain choice: it is d1's own "each option's P(yes)" question (README,
  `typed`), one question block for all options, calibrated by its own table; its per-option P(yes) is exactly the
  independent q of the d3 recipe's `sigmoid` mode, so zero-shot and fine-tune share one native layout. K nouls would
  be K+3 questions (2 packed rows at K = 16 > set_size), each without the option list in view. The plain choice
  (softmax over codes) is the native "pick one" and is reported for zero-shot as a second readout (q sums to 1, like
  d3-mini zero-shot).
- Example (real val row, text only; frames go before `Goal:`): text 676-1,733 tokens (mean 1,279) on val, plus 2 x 64
  image tokens -> about 1,400 per state; d3 v4b packed terse was 704 tokens at K = 16. Option cards (once) and the K
  names (state list + answer markers) are the bulk.

Logits handed to the rest of the code: choice (B, K) and yes/no (B, 3) log-odds as above; sigmoid(logit) is the
runtime's untempered P(yes) (the log-sum-exp cancels). Fine-tune: `q_mode: sigmoid` with the learnable affine,
Brier, temperature refit (unchanged code). Zero-shot (`model.calibration: shipped`): logits are re-expressed so
that temperature 1 gives `system_one`'s answers (yes/no / 1.3374; choice = logit(table(sigmoid))).

Readout numerics: the LM head is applied to the yes/no rows only. Fine-tuned configs use fp32 (`readout_dtype:
float32`, like d3's fp32 readout); zero-shot configs use the model dtype (`model`), as the shipped runtime does.
With autograd on, LFM3's short conv takes the torch path (`depthwise` = F.conv1d); with autograd off the Triton
kernel (`can_use_lfm3_conv` checks `not torch.is_grad_enabled()`). The parity check reports all four combinations.

### Parity on real weights (box, 8 train-row prompts, `runs/d1/check/parity_breakdown.json`) [measured]

max |P_ours - P_shipped| per cause (multiple-choice raw P(yes) / noul / plain choice):

| comparison | bf16 | fp32 |
|---|---|---|
| shipped vs shipped, run to run | 0 / 0 / 0 | 0 / 0 / 0 |
| shipped (fused projections) vs the runtime's own readout on the UNFUSED model | .0152 / .0230 / .0127 | 2.6e-6 / 2.0e-6 / 1.7e-6 |
| runtime readout vs ours, same unfused model, head in model dtype | .0067 / .0117 / (*) | 3.5e-6 / 1.6e-6 / (*) |

So the multiple-choice and noul differences are bf16 rounding of the unfused GEMMs (fp32 agrees to 3e-6), not
logic. (*) The plain-choice gap (.08, also in fp32) was the check's fault: its reference asked the choice question
ALONE, ours packs it with the 3 nouls, and under `set` attention the state reads every packed question, so the
answers differ. The reference now sends the same 4-question request. Consequences:
- zero-shot configs set `fuse_projections: true`: the runtime's own fused matmuls, i.e. `system_one`'s numbers;
- the zero-shot readout (`readout_dtype: model`) applies the FULL LM head in bf16 and then reads the tokens, as
  `slots.split` does (a row-subset GEMM rounds bf16 logits differently: ~.01 in P on the fused model);
- `grad_check_d1` gates on that path (fused, model-dtype head, no grad) at tol 0.005: it should agree with
  `system_one` to bf16 head rounding; anything larger is a logic error. The unfused training path is reported, not
  gated (its bf16 gap of up to ~.02 is numeric, shown by fp32; d3's parity was .0076).
- the fine-tuned model is necessarily unfused (LoRA wraps the separate linears).

## 4. LoRA targets

`.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj|w1|w2|w3)$`: every linear of the text backbone:
attention q/k/v/o (11 layers), the short-conv `in_proj` (2048 -> 3x2048: B, C, x) and `out_proj` (13 layers), and the
SwiGLU `w1`/`w3`/`w2` (24 layers) = 142 modules, about 16.1 M LoRA parameters at r = 16 (module names checked against
modeling_lfm3*.py; the count is printed by `grad_check_d1` as `n_lora_modules` [unverified on the real model]).
Left out, as d3 left out its vision tower: the per-head attention output gate `gate_proj` (2048 -> 16, smaller than
the rank), the depthwise conv kernel (7 taps x 2048), norms, embeddings/tied head, vision tower, projector.

## 5. Data (round two; local copy `remote_backup/data`, read-only)

| set | file | rows | episodes | frames |
|---|---|---|---|---|
| batch 1 train | `r2/labels/v13_k1_proprio/train.jsonl` | 7,479 | 144 | all present (`r2/frames`) |
| batch 1 val | `r2/labels/v13_k1_proprio/val.jsonl` | 1,232 | 24 | all present |
| batch 2 train | `r2b2/labels/v13_k1_proprio/train.jsonl` | 14,971 | 288 | all present (`r2b2/frames`) |
| DAgger under r2a | `r2dg/labels/v13_k1_proprio/train.jsonl` | 9,059 | 96 | NONE (27 GB not backed up) |
| r2b merged | `r2m_b/labels/k1_proprio/{train,val}.jsonl` | 31,509 / 1,232 | | absolute `/workspace/data/...` paths |

- r2a trained on batch-1 train and validated on batch-1 val (its `temperatures.json` meta). r2b trained on r2m_b
  train = 7,479 + 14,971 + 9,059 (by frame path) and validated on r2m_b val, which is the batch-1 val file row for row
  (identical content apart from absolute frame paths; checked).
- The published .381 / .448 are the FINAL adapters (step 1,870 / 7,878; md5 r2a adf36235..., r2b baeb2f94...) on all
  1,232 val rows (`final/val_metrics.json`, top-1 the same calibrated and uncalibrated). The `best/` adapters
  (step 1,600, .377; step 3,000, .4375) are not the published ones. Val has only 24 episodes: CIs are wide.
- d1 configs: (a) `arbiter_d1_b1.yaml` = batch 1 only (r2a's data); (b) `arbiter_d1_b12.yaml` = batch 1 + batch 2
  (22,450 rows, merged by `d1_run.sh data`). r2b's DAgger rows cannot be reproduced (no frames), so (b) is not r2b's
  data; no workaround attempted. Test files and test frames are never uploaded or read.

## 6. Commands

Local (upload; paths relative to the main checkout; HOST/PORT from vast; no test files):

```bash
B=remote_backup/data; R=remote_backup/runs/arbiter; E="ssh -p PORT"
$E HOST 'mkdir -p /workspace/data/r2/labels /workspace/data/r2b2/labels /workspace/runs/arbiter/lora_r16_r2a /workspace/runs/arbiter/lora_r16_r2b'
rsync -a -e "$E" --exclude test.jsonl $B/r2/labels/v13_k1_proprio HOST:/workspace/data/r2/labels/
rsync -a -e "$E" --exclude 'test-*' $B/r2/frames HOST:/workspace/data/r2/                 # 8.6 GB minus test
rsync -a -e "$E" $B/r2b2/labels/v13_k1_proprio HOST:/workspace/data/r2b2/labels/          # (b) only
rsync -a -e "$E" $B/r2b2/frames HOST:/workspace/data/r2b2/                                # (b) only, 13 GB
rsync -a -e "$E" $R/lora_r16_r2a/final HOST:/workspace/runs/arbiter/lora_r16_r2a/
rsync -a -e "$E" $R/lora_r16_r2b/final HOST:/workspace/runs/arbiter/lora_r16_r2b/
scripts/remote/sync.sh HOST PORT /workspace/cove          # this branch's tree (run from the d1 worktree)
```

Box (in tmux; nothing needs an API key except `val60`):

```bash
cd /workspace/cove
WITH_D3=1 PREFETCH=1 bash scripts/remote/d1_bootstrap.sh   # venv_d1 (+ venv_arbiter for the d3 rows)
bash scripts/remote/d1_run.sh check                        # parity + grads + overfit -> runs/d1/check/grad_check_d1.json
bash scripts/remote/d1_run.sh zeroshot                     # -> runs/d1/offline/d1_zeroshot_{multiple,softmax}.json
D1_DATA=b1  bash scripts/remote/d1_run.sh train offline_eval latency
D1_DATA=b12 bash scripts/remote/d1_run.sh train offline_eval latency
# optional closed loop (Isaac env from bootstrap.sh, ANTHROPIC_API_KEY exported): same command as r2a/r2b val60
D1_DATA=b1 bash scripts/remote/d1_run.sh val60                         # d1_lora on runs/arbiter/d1_lora_r16_b1/final
VAL60_MODEL=zero_shot_d1 bash scripts/remote/d1_run.sh val60          # d1 zero-shot
scripts/remote/backup.sh HOST PORT                         # locally, afterwards (runs/d1, runs/arbiter/d1_lora_*)
```

`train` = `train_lora --smoke` then the full run (resumes from `ckpt/`), unchanged v4b recipe. Steps: (a) 2 x
ceil(7,479 / 8) = 1,870 (= r2a's), (b) 2 x ceil(22,450 / 8) = 5,614. GPU time = examples x epochs x s/example
(14,958 or 44,900 examples) plus a 1,232-row val pass every 200 steps (9 or 28 passes) and the final one; s/example
is unmeasured for d1 (the smoke run writes it and `train_lora` refuses a plan over 12 GPU-h). Rough expectation from
d3's 0.27-0.32 s/example at 704 tokens on a 4.5 B model: d1 at about 1,400 tokens on 1.9 B, 0.2-0.4 s/example, i.e.
(a) about 1-2 GPU-h, (b) about 3-5.5 GPU-h.

## 7. Not verifiable without the weights (all [unverified])

1. That `aten._flash_attention_forward` (set attention varlen, sliding windows) runs and has a backward on the 5090
   (sm_120) under torch 2.9.1; `d1_bootstrap.sh` probes the forward. If it fails: `model.flash: off` (masked SDPA,
   same math, slower).
2. (measured since, see the parity table in section 3)
3. LoRA grads through the vision-language forward with gradient checkpointing (verified only on the text-only stand-in).
4. Image token count per 256 px frame (64 expected) and the processor's markup tokens.
5. Throughput, VRAM, latency (the gate is p95 <= 80 ms; prompts are about twice d3's length).
6. That `transformers==5.19.0` + torch 2.9.1 load the checkpoint (the card says >=5.19; native_lfm3 notes 5.23 ships
   different LFM3 classes, which the vendored copies override).
7. Zero-shot usefulness of the option names and our wording: zero-shot quality is a property of this prompt, not
   of d1 in general.

## 8. Comparability caveats

- Same val rows, same presentation, batch size 2, no autocast, same metric code for every model; d3 rows run in the
  d3 venv (transformers 5.17), d1 rows in the d1 venv (5.19.0).
- d1 sees the same information as d3 (goal, subgoal, running option, proprio, cards, done-when, 2 mono frames) but in
  a different layout and more tokens; the option list appears as names in the state.
- `saved` temperatures (the published procedure) are fitted on the same val rows; `refit_crossfit` is the honest
  calibration number. Top-1 and regret do not depend on temperatures.
- (b) has 22,450 rows vs r2b's 31,509 (no DAgger rows): compare (b) with r2b only as "more data", not like for like.
- The closed-loop val60 uses the same 60 crossed episodes and the same Switcher settings; the Arbiter delay in the
  loop is fixed at 4 steps for every method, so a slower d1 is not penalised in sim time (report its measured p95).

## 9. Validation sweep (2026-12-04, VALIDATION ONLY: val rows + val seeds 1000000..1000025; no test split read)

One change per variant from `arbiter_d1_b1.yaml` (configs `configs/d1/sweep_b1_<v>.yaml`), trained on batch 1 (7,479
rows, 1,870 steps) by `scripts/remote/d1_sweep.sh`. Offline = `offline_eval run` of `final/` on all 1,232 val rows,
`saved` temperatures (the run's own JSON, not the common-row compare table). Smoke = `d1_smoke_variant.sh`: keyless
closed loop, mock planner, 26 val episodes (seeds 1000000..1000025), success count; `lop` = lack-of-progress trigger
K=3 M=10. One 26-episode smoke per cell: differences under ~4 episodes are ties. All smokes ran on box 2, one at a time.
Every number below was read from the result files (local copies under `remote_backup/d1/sweep/`, `remote_backup/d1/b12_plain/`,
`remote_backup/d1/runs/d1/offline/`).

| run | data | change | adapter md5 | top-1 | regret | goal_reached Brier | smoke plain /26 | smoke lop /26 |
|---|---|---|---|---|---|---|---|---|
| b1 (plain) | b1 | none | 94877762... | .346 | .101 | .073 | 11 | not run |
| ctx | b1 | `prompt.yesno_context: done_when` (subgoal + done-when inside the yes/no questions) | 3a991747... | .367 | .107 | .062 | **8** | not run |
| rec2 | b1 | `train.recovery_row_weight: 2.0` | 8ee2741c... | .347 | .100 | .069 | 10 | not run |
| lr2e4 | b1 | `train.lr: 2e-4` | ba69bce1... | .386 | .083 | .044 | 16 | not run |
| r32proj | b1 | LoRA r32/alpha 64 + vision projector `linear_[12]` | c4e632f0... | .370 | .084 | .037 | 17 | not run |
| order | b1 | `prompt.question_order: yesno_first` | a78cf7ce... | .347 | .103 | .078 | not run (skipped: box 2 handed to the test) | not run |
| **b12 (plain)** | b1+b2 | none (`arbiter_d1_b12.yaml`, 5,614 steps) | **839eb728...** | **.388** | **.0696** | **.038** | **17** | **19** |
| d3 r2b (reference) | r2m_b | d3 model | baeb2f94... | .448 | .061 | .037 | 23 (earlier run; quoted, not re-read here) | |
| A: b12 ctx+rec2 | b1+b2 | ctx + rec2 (`sweep_b12_ctxrec2.yaml`, `eval_every: 1000`) | 7ef4a0e7... | .410 | .0710 | .039 | not run (box 2 in the test) | not run |
| B: b12 ctx | b1+b2 | ctx (`sweep_b12_ctx.yaml`, `eval_every: 1000`) | d6a6d042... | .378 | .0798 | .046 | not run (box 2 in the test) | not run |

Full md5s: b1 9487776286207b06c1941e683f646c76, ctx 3a99174795fd10cdb219fae09f81db0a, rec2
8ee2741cbb14a5f9ec37a5b679174293, lr2e4 ba69bce11f73b10edad5b47bb439f2cd, r32proj c4e632f09eca464a507ef5ea705871ca, order
a78cf7ceabb63f151450e24de7c89d96, b12 839eb7285129e311dcd86eff448e5205, A 7ef4a0e7948aecf8564a9b4e5dc196ab, B
d6a6d042a2454b118838279a47d64f8a (A/B finished 10:06 on box 1, local copies `remote_backup/d1/sweep/b12_{ctxrec2,ctx}/`).
Paired compare on the common rows of b12_X, d1_b12, d3_r2b (`compare_b12_<v>.json`): A - b12 top-1 +.008 [-.032, .047],
regret +.0017 [-.0069, .0116] (tie); B - b12 top-1 -.023 [-.058, .011], regret +.0100 [-.0003, .0228] (worse).

Latency of plain b12 (`bench_latency --kind d1`, packed, N=2 mono 256 px, K=16, proprio, 200 iters; gate p95 <= 80 ms):

| box | GPU state | eager p50 / p95 ms | compiled (`--d1-compile`) p50 / p95 ms |
|---|---|---|---|
| box 2 (the test box) | idle | 83.0 / 90.8 (FAILS gate) | 53.7 / 61.0 (passes) |
| box 1 | shared with 3 trainings/evals | 263 / 343 (invalid: shared GPU) | 238 / 306 (invalid) |
| box 1, b1 adapter (earlier, idle) | idle | 40.6 / 43.0 | 32.0 / 34.2 |

(refresh scenario shown; stream is within 0.5 ms). Same model and settings, but box 2 is about twice as slow as box 1 idle:
the test box must serve the compiled path to meet the gate.

Findings / decisions:
- Offline and closed loop disagree for ctx: better top-1 and goal_reached Brier offline, worst closed loop (8/26).
  rec2 is a tie with b1 on both. lr2e4 and r32proj help on both (+5/+6 episodes over b1, regret .083/.084 vs .101).
- Timing: the four box-2 variants ran concurrently (4.3 s/step each), so they finished at 07:20 rather than before the
  07:15 decision point. Two speculative b12 retrains (A = ctx+rec2, B = ctx) were started on box 1 at 05:55 from the
  ctx offline result alone, before any closed-loop number existed; ctx's 8/26 (08:10) removed them as candidates.
- Decision (boss, 08:15): plain b12 is the model under test, lop off. No b12 retrain of lr2e4 / r32proj fit the
  deadline; they are the obvious next try (alone or combined) on b12 data.

## 10. LFM3-report options (2026-12-04, VALIDATION ONLY; no test split read)

Source: LFM3 technical report (arXiv 2612.00514) pp. 41, 47-48, 85. d1 is trained with the cross-entropy of the
answer read at each position, on question sets laid out as at inference, then calibrated with one temperature. Its
skill monitor is a rank-64 LoRA on d1-2B, trained on 43,700 rows from 295 teacher episodes with labels from simulator
events. Its input is 3 frames (skill start, 0.5 s ago, now) and a state record. One pass answers "stop?" and "what is
happening" (as planned / dropped / target moved / contact). The 256 -> 512 px upsampling gain (166 -> 196 of 300) was
measured for the VLO planner, not the monitor.

### Options (all config switches, default OFF; configs without the keys behave as before)

| key | what | code |
|---|---|---|
| `train.loss: ce` | per-option BCE on the `multiple` reads (same soft targets, masks, per-prompt mean and row weights as Brier); BCE for the 3 yes/no reads; softmax mode: CE against the soft targets normalized to sum 1. The final temperature refit is unchanged. The mid-run val selection (best/) still uses val Brier. | `losses.ce_terms`, `decision_loss` |
| `lora.r: 64, alpha: 128` | config only, same targets as r32proj (text backbone + projector `linear_[12]`) | |
| `prompt.image_hw: [512, 512]` | the stored 256 px frames upsampled (PIL bilinear) | existing |
| `prompt.start_frame: true` | one more image FIRST: the stored frame at the start of the running option; state line `Frames: 3 instant(s), oldest first. The first is from when the running option started (...)` | `dataset.LabeledDataset`, `prompt.state_text` |
| `model.happening_question: true` + `loss_weights.happening` | 5th packed question, plain choice (codes A-E): as_planned / dropped / target_moved / contact / tipped, CE; asked LAST, also at inference; the Switcher never reads it | `model_d1.happening_question`, `HeadOutput.happening_logits` |

### Data for start_frame / happening (`scripts/lfm3_enrich_labels.py`)

- Option start = `state.step - state.meta.chunk_elapsed`. `chunk_elapsed` is `runner.elapsed` (collect.py), the
  sim steps since the option was assigned. Each state npz holds 4 instants 6 steps apart, and states are recorded
  every 18 steps (6 when disturbed), so one episode's npz files hold every 6th step. Instants that appear in two
  npz files are byte-identical (checked: 0 mismatches). The record points to the latest stored instant at or before
  the start. Gaps over all rows: r2 val 0 steps 780 / 1-5 steps 452; r2 train 4,823 / 2,656; r2b2 train 9,534 / 5,437. The gap is never 6 steps or more,
  i.e. always under one render tick at 50 Hz. Rows with no running option (`current_option_id` null; val 206) get a
  copy of their latest frame. 100% of train and val rows are covered; no recollection is needed and nothing is
  invented. "#no_option" rows use their base state.
- Our 2 frames are now and now - 6 steps (0.12 s at 50 Hz), not LFM3's 0.5 s. An instant 24 steps back (0.48 s) is
  also stored. Option `prompt.frame_lag_steps: 24` (with n_frames 2) uses it as the older frame: the enrichment
  `lag_frames["24"]` record gives the latest stored instant at or before now - 24. Lag 24 holds for val 1,182 / 1,232,
  r2 train 7,151 / 7,479, r2b2 train 14,340 / 14,971; near the episode start it is clipped to the oldest frame (lag 0
  or 18). At runtime `prompt.lagged_frames` picks the frame from the step-stamped history, and the loop must hold
  at least 5 frames (`LoopConfig.n_frames` 5). Config `lfm3_b12_r64ce3f_lag24.yaml` = D + lag 24, LFM3's exact
  frame set (start, 0.48 s ago, now). No run.
- happening: `traces/<ep>.npz` (`event_steps`, `event_json`). Label = the latest event at or before now and after
  the running option's start, or within 60 steps (the collector's disturbed window) when nothing runs. Mapping:
  slip -> dropped, move_target -> target_moved, push / ee_bump -> contact, tip -> tipped. Counts: val as_planned 828,
  contact 178, tipped 82, target_moved 78, dropped 66; r2 train 4,945 / 1,045 / 478 / 669 / 342
  (as_planned / contact / tipped / target_moved / dropped); r2b2 train 9,763 / 2,258 / 946 / 1,256 / 748.
- The states/ and traces/ dirs exist only in the local backup, so the enriched files are built locally (rows
  identical to the originals once the 2 new fields are removed; checked) and uploaded as
  `/workspace/data/{r2,r2b2}/labels/v13_k1_proprio_lfm3/`. `d1_sweep.sh` merges the b12 file
  (`merge_labels.py` also makes start_frame paths absolute).
- Closed loop: `ArbiterInput.start_frame` (cove/core/types.py). `cove/eval/loop.py` `_start` stores the latest
  frame at the option's start and passes it while the option runs. `build_prompt` puts it first and repeats the
  latest frame when nothing runs, as in the training rows. No code_md5_v2-pinned file changed. (2) Under `set` attention the state reads every
  packed question, so adding the happening question can shift the 4 Switcher answers a little; it is therefore asked
  at inference too (about 40 more tokens).

### Image 512: why it was dropped, cost

- img512 was NEVER RUN. On box 1, sweepA.log says `no configs/d1/sweep_b1_img512.yaml`: the config was not in
  that tree. DECISIONS #118 calls it "dropped", but there was no measurement and no decision against it (the boss
  is correcting the log).
- Tokens per frame: 64 -> 256 (16 px patches, 2x2 merge). Vision-tower patches per frame: 256 -> 1,024. Per state
  (mean text 1,279): 2 frames 1,407 -> 1,791 (+27%); 3 frames at 256 px: 1,471; 3 at 512: 2,047.
- Latency is ESTIMATED, not measured, at x1.3-1.4. Box-2-class compiled p95 61 -> about 80 ms, i.e. at the gate.
  Eager already fails (90.8). Box-1-class compiled p95 34 -> about 46 ms. Needs `bench_latency --image-hw 512`
  on a quiet GPU.

### Configs

d1 (data b12, base `sweep_b12_r32proj.yaml`; launch `D1V_CFG=lfm3 D1V_LABELS=lfm3 D1V_SET=b12 bash
scripts/remote/d1_sweep.sh <v>`): A `lfm3_b12_r32ce`, B `lfm3_b12_r64ce`, C `lfm3_b12_r64ce512`, D `lfm3_b12_r64ce3f`,
E `lfm3_b12_r64cehap`. GLiDE (variant A, b1, full 2 epochs, Brier): `configs/glide/lfm3_b1_r64.yaml`,
`lfm3_b1_r64_3f.yaml`, `lfm3_b1_r32.yaml`. The GLiDE README states no training loss, and I could not read its paper (arXiv 2611.26509) from
here, so the loss stays Brier. happening_question is d1 only; GLiDE refuses it.
512 px for GLiDE: 4 prompts per state, each with the frames, i.e. 4 x 2 x 256 image tokens; its latency (about 300 ms)
already fails the gate, so no GLiDE 512 config.

### Cost

Unshared d1 b1 speed was 0.37 h per 1,000 steps. A b12 2-epoch run is 5,614 steps, about 2.1 GPU-h, about $1.3 at
$0.61/h; more if the GPU is shared (b12 plain took 3.9 h of wall time while shared). C adds about 30-40% compute, D about 5%.
GLiDE b1 2 epochs: 14,958 examples x 0.5-0.8 s = 2-3.4 GPU-h.

### Extensions beyond the report (N1-N3)

Text tokens below are measured with the real d1 tokenizer on CPU (tiny random model, no weights): every 4th val row
(308 states), inference presentation (all options, K <= 16), image tokens excluded (2 x 64 per packed row).

| layout | mean text tokens | at K = 16 (15 states) | packed rows at K = 16 |
|---|---|---|---|
| base (multiple choice, 4 questions) | 1,212 | 1,684 | 1 |
| + happening question (E) | 1,289 | 1,761 | 1 |
| N1, M = 2 | 2,019 | 2,898 | 1 |
| N1, M = 4 | 3,633 | 5,325 | 1 |
| N2, option-as-question | 1,825 (22% of states need 2 rows) | 2,835 | 2 |
| N2, `set_size: 19` (`lfm3_b12_r64ce_oaq19.yaml`) | about 1,700 (not measured; state no longer repeated) | about 2,700 (estimate) | 1 |

**N1, in-pass permutation ensemble** (`model.choice_permutations: M`, `model.permutation_mean: prob|logit`;
`offline_eval run --choice-permutations M --permutation-mean ...`; inference only). The choice question is asked
M times in the same packed pass, with the options in M fixed orders (identity + M-1 shuffles seeded by m and K),
placed after the 3 yes/no questions. Each read is mapped back to its option id. `prob` averages the post-affine
P(yes) and maps it back to a raw logit, so the saved temperatures still apply; `logit` averages the raw logits.
One pass scores both means: the json gets a `<primary>_<other>mean` variant, and the npz gets `choice_members`.
Why it should help: a slot read depends on the option's position in the block and on which cards precede it, so
averaging over orders removes that position bias. Training used random orders, so every order is in-distribution.
Falsified if M = 2 / 4 do not raise top-1 or lower regret over M = 1 on the same adapter and rows (paired CI), or if
the members agree almost perfectly (no position bias to remove). Caveats: conv and sliding-window layers are causal
over the packed row, and under `set` attention the state reads every question, so the copies are not independent
and the 4 Switcher answers can shift. Each copy repeats all K cards, so M = 4 at K = 16 is about 3x the tokens:
a latency problem even if it helps.

**N2, option-as-question** (`model.readout: oaq`; config `lfm3_b12_r64ce_oaq.yaml`). K yes/no questions replace
the multiple-choice block. Each is "If the robot started this option now, would it succeed and make progress
toward the subgoal? Option <name>: <card + done-when>" and its P(yes) is q_k. The wording keeps the label meaning of
our soft q targets rather than "best option". Why it should help: d1 is trained on sets of up to 16 questions that
see only the state and themselves, which matches one question per option. Each option is judged on its full card,
without reading K-1 other cards before its marker. Falsified if offline top-1 and regret on val are not better than
B (same recipe, multiple choice). Cost: K + 3 > 16 questions at K >= 14 -> 2 packed rows (state repeated), about
3,090 tokens with images at K = 16 vs 1,812. Latency estimate about 1.6-1.7x B (compiled box-2 p95 around 100 ms,
fails the gate; box-1 class may pass compiled). `set_size: 19` would keep one row, but that is outside d1's training
set size.

**N3, attempt ledger** (feasibility only, no code). A short history for the current subgoal in the state record:
the last <= 4 option starts with name, steps run and how each ended, plus steps since the subgoal began. Why: the
diagnosed closed-loop failure is a loop (regrasp restarted about 72 times, back_off never chosen), and each decision
sees only 2 frames. Stored data: option instances come from the states (start = step - chunk_elapsed, exact for every
instance seen in at least one record). Instances shorter than the 18-step record gap can be missed. The end reason
(done / timeout / interrupt / switched) is not logged anywhere, and the subgoal start is known only to within 18
steps. So an exact ledger cannot be rebuilt; an approximate one can. Label rows with >= 2 earlier instances in the
same subgoal: r2 train 2,439 / 7,479, r2b2 train 4,500 / 14,971, val 450 / 1,232 (>= 2 earlier restarts of the
running skill: 718, 1,168, 156). Caveat: q_hat comes from branching on the true sim state, so the ledger helps only as
evidence of state the frames do not show, and the closed-loop loop is an on-policy state the greedy/random
collector rarely visits. A useful test needs a DAgger round with d1 acting: the loop's own `env.starts` /
`chunk_steps` give an exact ledger, recorded via `_record_states`, with no pinned file changed. r2dg's 96 episodes
gave 9,059 rows; 48-96 episodes plus branch labelling is several GPU-h with Isaac. Falsified if a ledger-trained
model on such rows does not cut same-skill restarts or raise closed-loop successes on the 26 val seeds.

**N3 minimal DAgger plan (PARKED: needs credit; nothing started).**
1. Code (no pinned file):
   - `cove/eval/loop.py` `_record_states` adds `"ledger"` to `extra`: the last <= 4 entries of `env.starts` in the
     current subgoal, each with steps run (from `chunk_steps` or `t - chunk_start`) and end reason. The loop knows
     the end reason: done fired, switched, or still running.
   - The enrichment script copies the ledger into label rows; `PromptConfig.ledger` renders it as one state line.
2. Collect 48 val-disjoint train-seed episodes with d1 acting (an adapter from B), crossed task x disturbance design,
   keyless mock planner as in the smokes. Record at the r2dg cadence; r2dg's 96 episodes gave 9,059 rows, so
   expect about 4,500 rows.
3. Branch-label with the unchanged pinned `cove/data/branch.py` / `label.py` (3 rollouts, follow-up horizon 120,
   as in r2).
4. Retrain B + ledger on b12 + these rows (about 27k rows, about 2.6 GPU-h). Run offline val, then the 26-seed
   closed loop.

Cost estimate (unmeasured): collection about 1 h; Isaac branch labelling of about 4,500 states x K options x 3
rollouts was the dominant cost of earlier rounds, likely 3-6 h; retraining about 2.6 h. Total about 7-10 GPU-h, about
$4-6. Risk on record (DECISIONS #71): the earlier DAgger round 2 made the closed loop WORSE (v3b 18/48 vs v2 27/48)
while offline metrics improved. So any DAgger result must be judged in the closed loop, not offline.

### Code-pin check (2026-12-04)

`code_md5_v2` is defined in `cove/eval/provenance.py`. It covers 13 PATTERNS (4 in `PATTERNS` + 9 in
`PATTERNS_V2_EXTRA`) that expand to 36 files:
- `PATTERNS`: `cove/skills/*.py`, `cove/envs/*.py`, `configs/skills.yaml`, `configs/data.yaml`;
- `PATTERNS_V2_EXTRA`: `cove/data/collect.py`, `cove/data/tasks.py`, `cove/data/label.py`, `cove/data/branch.py`,
  `cove/data/config.py`, `cove/core/design.py`, `cove/planner/planner.py`, `configs/eval.yaml`, `configs/round2/*.yaml`.

Neither `cove/eval/loop.py` nor `cove/core/types.py` is in it. md5 over HEAD (git archive) and over the working tree:
v2 2184933c5c7740f5afbfef564b69dc40 and v1 d5a69f3f885683198300e962103eb15d, identical. `cove/eval/loop.py` IS among the
4 files whose sha1 result JSONs record as `code_sha1_at_start` (`cove/eval/experiments.py` `_code_sha1`: skills/scripted.py,
envs/isaac.py, eval/loop.py, data/branch.py). Its sha1 changes from 2ea22758... (HEAD) to the new value at commit, so
closed-loop results run on this tree will show a different loop.py sha1. The change is additive: it stores the
option-start frame and passes it in `ArbiterInput.start_frame`, which only `prompt.start_frame` reads.

### Plan after the scope change (boss, 2026-12-04)

Training: B only (`lfm3_b12_r64ce.yaml`, alone on the GPU, from the existing b12 train / r2 val files; it reads no
enriched records). Novelty: N1 only. M = 1 vs 2 (prob and logit means), paired on the same val rows, on plain b12
final and on B; M = 4 once on B as a descriptive row. Report top-1, regret, goal_reached Brier, tokens, and latency
(compiled and eager; `bench_latency --choice-permutations M`). C/D/E, OAQ, GLiDE and the ledger are not run;
their code stays in, default off. Local tests: 412 passed, 8 skipped (tests/test_arbiter_lfm3.py, 23 tests).

### Results (box 64080639, RTX 5090; all 1,232 val rows, 24 episodes; saved temperatures; episode-cluster bootstrap)

Read from `/workspace/runs/lfm3/n1/*.json` (local copies `remote_backup/d1/lfm3/n1/`, md5-checked).

**N1 on plain b12** (adapter 839eb7285129e311dcd86eff448e5205, val md5 d6a784be166a7ed73deeeb741be7c0ee; evaluated
while B trained, so timings are shared-GPU):

| run | top-1 | regret | goal_reached Brier | choice Brier | text+image tokens mean / max | collect s |
|---|---|---|---|---|---|---|
| M = 1 (= published b12) | .388 | .0696 | .0381 | .0314 | 1,352 / 1,939 | 112 |
| M = 2, prob mean | .379 | .0720 | .0447 | .0322 | 2,165 / 3,281 | 160 |
| M = 2, logit mean | .379 | .0729 | .0447 | .0321 | same pass | |

M = 2 - M = 1 (prob mean): top-1 -.009 [-.030, +.009], regret +.0023 [-.0045, +.0105], goal_reached Brier +.0065
[+.0016, +.0123], choice Brier +.0008 [.0000, +.0015]. Logit mean: regret +.0032 [-.0041, +.0118]. In the M = 2
pass the identity and shuffled copies pick the same top option in 71.2% of rows (mean |dP| .023). The identity copy
alone scores .384 / .0717 and agrees with the M = 1 pass on 92.9% of top-1 picks: the extra packed question
perturbs the other reads under `set` attention, which is also why the yes/no Brier gets worse. **N1 in-pass:
falsified on b12** (no gain; goal_reached calibration worse). M = 4 is not run on b12 (rule: only if M = 2 helped).

**Order diagnostic, plain b12, separate passes at M = 1** (`--present-shuffle 1`, `scripts/remote/lfm3_order_check.py`,
`order_b12.json`): top-1 agreement identity vs shuffled .725, mean |dP| .0192 (p90 .0455).

| pass | top-1 | regret | goal_reached Brier |
|---|---|---|---|
| identity | .3880 | .0696 | .0381 |
| shuffled | .3920 | .0685 | .0381 |
| two-pass mean | .3912 | .0687 | .0380 |

Paired vs identity: shuffled top-1 +.004 [-.018, +.027], regret -.0012 [-.0067, +.0038]; two-pass mean top-1 +.003
[-.012, +.018], regret -.0010 [-.0042, +.0028]. Training already presents a fresh random subset and order every
time a row is used (`choose_presentation`, `PromptConfig.shuffle`), and the stored val rows are in random order. So
the order sensitivity is not a missing augmentation: it is noise in the read with respect to context, which averaging
two orders does not turn into accuracy. That motivates the order-consistency stage (below).

**Order-consistency regularisation** (`train.order_consistency: λ`, `train.init_adapter`;
`lfm3_b12_r64ce_oc.yaml`). Each step takes every example in two random option orders (same subset, frames, proprio
text, targets; `LabeledDataset.get_pair`), in one forward pass of 2B rows. Loss = 0.5 (CE view 1 + CE view 2) +
λ (SKL_choice + SKL_yesno), with SKL = KL(p||q) + KL(q||p) = (p - q)(logit p - logit q) of the per-option Bernoulli
reads after un-permuting (post-affine scores), and the same for the 3 yes/no reads. Claim (written before the run):
B+OC raises identity-vs-shuffled top-1 agreement on val above B's without lowering M = 1 top-1 or raising regret
beyond the paired CI; falsified if agreement does not rise or accuracy drops.

**B** (`lfm3_b12_r64ce.yaml`, r64/alpha 128 + projector, CE; 5,614 steps, 15:31-18:25 UTC alone on the GPU except
for about 15 min of shared evals; smoke 0.43 s/example with warm-up, peak 5.05 GB; 1.75 s/step alone). Final adapter
md5 4a86d10e157e3ebb12a0bd8ef048f956, temperatures 06373c373372f9424f87152ac176af9b (choice 1.03, on_track 1.70,
goal_reached 2.34, no_option 1.57); local copy `remote_backup/d1/lfm3/lora_b12_r64ce/final/`. Mid-run val top-1
(uncalibrated, selection only): step 1000 .341, 2000 .383, 3000 .424, 4000 .399.

All 1,232 rows, row-aligned paired vs plain b12 (`n1/paired_B_vs_b12.json`):

| | plain b12 | B | B - b12 [95% CI] |
|---|---|---|---|
| top-1 | .388 | .423 | +.035 [-.004, +.079] |
| regret | .0696 | .0848 | +.015 [-.007, +.042] |
| goal_reached Brier | .0381 | .0641 | +.026 [+.006, +.043] |
| choice Brier / ECE | | | +.005 [+.000, +.009] / +.011 [+.005, +.018] |
| no_option / on_track Brier | | | +.008 [+.001, +.015] / +.016 [-.000, +.035] |

(`offline_eval compare` on the 606 unique state_ids: B .404 / .0795, b12 .399 / .068, d3 r2b .434 / .059.) Reading:
CE + r64 sharpens the top-1 ranking (n.s.) but calibrates worse; the refit does not repair it (goal_reached
temperature 2.34), and regret is not better. B does not reach d3 r2b offline.

**B+OC** (`lfm3_b12_r64ce_oc.yaml`: from B's final, order_consistency 1.0, lr 2e-5 cosine, no warmup; two-view
smoke 2.455 s/step -> 733 steps, 18:29-19:00 UTC; final md5 bd473b4463f69d95ed884e1b762ef7eb, temperatures
cb6a33caa5db8f8d2a7681358157d601; local copy `remote_backup/d1/lfm3/lora_b12_r64ce_oc/final/`). The logged
consistency terms were small next to CE (oc_choice about .001-.002 vs CE about .2-.5 per question).

Order diagnostic (identity vs `--present-shuffle 1`, M = 1, all 1,232 rows; agreement CIs by episode bootstrap,
2,000 resamples):

| model | top-1 agreement | mean / p90 \|dP\| | identity top-1 / regret | shuffled top-1 / regret | two-pass mean top-1 / regret |
|---|---|---|---|---|---|
| plain b12 | .725 | .0192 / .0455 | .388 / .0696 | .392 / .0685 | .391 / .0687 |
| B | .745 | .0114 / .0282 | .423 / .0848 | .416 / .0874 | .412 / .0846 |
| B+OC | .775 | .0104 / .0259 | .418 / .0872 | .415 / .0881 | .418 / .0871 |

Agreement B+OC - B +.030 [+.006, +.054]; B - b12 +.020 [-.018, +.061]. Accuracy B+OC - B (paired, M = 1): top-1
-.005 [-.018, +.009], regret +.0025 [-.003, +.008], goal_reached Brier .0651 vs .0641. **The pre-written claim holds,
narrowly**: agreement rises (CI excludes 0) and accuracy does not drop beyond the CI. But the gain is small, and it
does not turn into accuracy offline; closed-loop effect untested here (the val26 runs are on another box).

**Latency of B** (box 64080639, GPU otherwise idle, 19:06-19:12 UTC; `bench_latency --kind d1`, packed, 2 mono 256 px
frames, K = 16, proprio, 200 iterations; synthetic inputs, 1,179 tokens at M = 1, 1,812 at M = 2; gate p95 <= 80 ms):

| setting | stream p50 / p95 ms | refresh p50 / p95 ms |
|---|---|---|
| B eager, M = 1 | 61.7 / 66.5 | 63.9 / 70.2 |
| B compiled, M = 1 | 34.7 / 38.4 | 34.8 / 38.4 |
| B eager, M = 2 | 65.1 / 70.5 | 64.9 / 68.6 |
| B compiled, M = 2 | 49.9 / 54.3 | 51.0 / 57.0 |

All pass the gate on this box. Eager time is dominated by per-call overhead (M = 2 adds about 1 ms at p50); compiled
M = 2 costs about +15 ms. This box is about as fast as box 1 was; box 2 (the test box) was about 2x slower.

**Credit and cleanup.** Only B and the 30-minute OC stage were trained. Everything else was inference: N1 on b12, the
order passes, latency. All outputs, logs, checkpoints and both final adapters are in `remote_backup/d1/lfm3/`
(md5-checked against the box). No test-split file was read or run.
