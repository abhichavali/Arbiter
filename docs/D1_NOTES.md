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
