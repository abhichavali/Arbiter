# GLiDE-2B notes (fastino/GLiDE-2B as the Arbiter)

Branch `d1`. Code: `cove/arbiter/model_glide.py` (`GlideAdapter`), `grad_check_glide.py`; additive switches
`model.kind: glide` in `train_lora.py`, `offline_eval.py` (`--kind glide`), `bench_latency.py` (`--kind glide`),
`cove/eval/methods.py` (`glide_lora`, `zero_shot_glide`); configs `configs/glide/`; remote scripts
`scripts/remote/glide_bootstrap.sh`, `glide_graft_vision.py`, `glide_run.sh`; local source fetch
`scripts/glide_fetch_src.sh`; CPU tests `tests/test_arbiter_glide.py`.

Tags: [verified] = read in the checkpoint's files or run; [measured] = on box 1 (RTX 5090) with the real weights.

## 1. The checkpoint

| | |
|---|---|
| Repo / revision | `fastino/GLiDE-2B`, main = `742ba093a930f229c0e01622aa1c421dc9e2b70b` (2026-11-20), pinned [verified: Hub API] |
| License | "Fastino Community License" (custom, over Apache-2.0 Qwen3.5-2B). Free use, copy, modify. Commercial *Production* use by entities above US$10M revenue needs a written agreement; commercial use must show "Built with Fastino GLiDE"; derivatives (a LoRA is one, sec. 6e) must carry the license and its sections 2-4. "Production does not include evaluation, testing, benchmarking, or research" (sec. 6b): our research use is allowed [verified: LICENSE] |
| Params | 1.88 B; Qwen3.5-2B text backbone (24 layers: 18 Gated-DeltaNet linear attention + 6 full attention, hidden 2048, MLP 6144, vocab 248,320) + a 255-way decision readout (`readout.safetensors`, 0.52 M) [verified: config.json, README] |
| Decision settings | decision_config.json: `attention_mode: noncausal_full_attention`, `pooling: last`, `prompt_format: quick-empty-think-medium-v1`, 255 codes `A`... with single-token ids, `temperature: 1.0`. No other calibration ships [verified] |
| Vision | **none in the release**: 0 of 320 tensors are `model.visual.*`; README: "This model has no vision encoder; requests with images are rejected". config.json still carries Qwen3.5-2B's `vision_config` and `glide/model.py` builds a vision tower whenever `model.visual.*` tensors exist [verified] |
| Software | requirements.txt pins torch 2.14 (CUDA 13), transformers 5.17.0, flash-linear-attention 0.5.2. venv_glide uses transformers 5.17.0 + fla 0.5.2 on the box's known-good torch 2.9.1 cu128 (the d3 venv's stack; the vendor's torch 2.14/CUDA 13 was not tried) |

## 2. How GLiDE answers [verified from glide/prompt.py, model.py, images.py]

- One forward pass PER QUESTION. Prompt: chat template user turn (no system turn; `reasoning_effort=medium`, thinking
  on) `Context:\n<state>\n\nQuestion: <instructions>\n\nOptions:\n(A) key: description\n...\n\nThink it through
  briefly, then answer with the option letter only.`, then `<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer: (`.
  Nothing is generated.
- Full-attention layers attend over every non-pad token (non-causal); linear-attention layers keep their recurrence
  (pads zeroed). Left padding; the last position's hidden state -> readout (255) -> softmax over the first n logits
  / temperature.
- `choice`: n = K, keys in the given order. `noul`: options ("true", criteria.true or "Yes"), ("false", ... "No");
  `noul` = P(true). `score` not used.
- Images: each image becomes `<|vision_start|><|image_pad|> x n<|vision_end|>`, all before the state text; resized
  to multiples of 32 with pixels in [256^2, 1024^2], mean = std = 0.5, 16 px patches, 2x2 merge -> a 256x256 frame
  is 64 tokens; mrope positions (text, t, h, w).

## 3. Variants (labelled this way everywhere)

- **A: "GLiDE-2B + grafted Qwen3.5-2B vision tower, not a vendor configuration".**
  `scripts/remote/glide_graft_vision.py` builds `/workspace/models/glide2b_qwen35vis`: every GLiDE file (symlinks
  into the HF cache, untouched) + `visual.safetensors` = the 297 `model.visual.*` tensors of
  `Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc` (Apache-2.0), copied bit for bit, + an index that maps
  them. Both vision_configs and the image/vision token ids are identical (checked by the script). The vendor's own
  loader then builds the tower and its own `decide(images=...)` path runs. `graft_meta.json` records the sha256s
  (visual 54a3506a..., GLiDE LM a8cbacde..., readout b001b7ed...). Zero-shot A is NOT a vendor zero-shot: GLiDE's
  language model was trained without images, so it never saw these vision features in GLiDE training.
- **B: "GLiDE-2B as released, no images".** Same directory with `vision=False` (the grafted tower is not loaded; the
  LM and readout files are GLiDE's). `prompt.n_frames: 0`; the choice instructions drop the sentence about the
  pictures. The state still has its `Frames: 0 instant(s)` line and the yes/no wording ("latest frames") is unchanged.

## 4. Our mapping (ArbiterPrompt -> one GLiDE request = 4 prompts)

| question | GLiDE type | our logit |
|---|---|---|
| choice | `choice`, criteria `{name: option card}` in presented order, instructions = d1's plain-choice text | readout logits[:K] (softmax = GLiDE's probabilities) |
| on_track, goal_reached, no_option | `noul`, criteria true/false = our d3 texts ("Yes: "/"No: " stripped) | z_A - z_B (sigmoid = GLiDE's P(true)) |

- State = the d1 state (State block, running option by name, proprio line, `Available options:` names). Names and
  cards = the d1 mapping (`option_names`, `option_text`), so GLiDE, d1 and d3 see the same information.
- The question dicts are exactly what `Glide.decide(questions=...)` takes; the prompt text comes from the vendor's
  `Prompter`, images from its `image_inputs`, padding/masks/positions from its `left_pad`, `attention_masks`,
  `position_ids`, `mrope_positions`, the network is its `_Network`. Ours: the forward glue (hidden state, readout in
  fp32 for training), batching several states. Frames go through the frozen tower once per question prompt,
  exactly as `Glide._logits` (`dedup_images: false` in every config; encoding each distinct frame once per batch is
  exact in fp32 on the tiny model but moved P by up to .034 in bf16 on the real weights, see section 6).
- Zero-shot: `q_mode: softmax` (native), `calibration: shipped` (temperature 1.0 = identity). Fine-tune: the d1/d3
  recipe unchanged (`q_mode: sigmoid` + learnable affine on the choice logits, Brier on soft labels, weights
  1/.5/1/.5, LoRA r16 alpha 32, lr 1e-4 cosine, warmup 20, batch 2 x accum 4, 2 epochs, temperature refit).
- Cost: 4 sequences per state, each repeating the state (the choice prompt also has the K cards) and, in A, the 2 x
  64 image tokens: GLiDE's native layout, not packed like d3/d1.

## 5. LoRA targets

`backbone\.layers\.\d+\.(self_attn|linear_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)`
= d3's recipe on the same Qwen3.5 architecture: full-attention q/k/v/o (6 layers), Gated-DeltaNet in_proj_qkv,
in_proj_z, out_proj (18 layers), MLP gate/up/down (24 layers) = 6x4 + 18x3 + 24x3 = 150 modules. Not: in_proj_a/b
(2048 -> 16), conv kernel, norms, embeddings, the 255-way readout, the vision tower (frozen, run without autograd).

## 6. Parity, check, results

### Parity on real weights (variant A, 8 train-row prompts, `runs/glide/check/grad_check_vis_run1_gate_dedup.json`) [measured]

Ours vs the vendor's `Glide.decide` on the same loaded weights (the adapter wraps the vendor object), max |P_ours -
P_vendor| over the choice probabilities and the three nouls; top-1 agreement 1.0 everywhere:

| our path | choice | noul |
|---|---|---|
| bf16 readout, frames per question prompt (= every config), autograd off or on | 1.1e-16 | 5.6e-17 |
| fp32 readout, frames per question prompt (training path) | .0077 | .0033 |
| bf16 readout, each distinct frame once per batch (dedup) | .028 | .034 |
| fp32 readout, dedup | .029 | .035 |

- Token counts per state (4 prompts, 2 x 64 image tokens each): 2,089-3,206, identical to the vendor's
  `usage.input_tokens` on all 8 prompts.
- Dedup is exact on the tiny fp32 CPU model (tests), so it is not a logic error. On the real weights the bf16 vision
  tower at a different batch shape moves P by up to .034, so dedup is off everywhere. The first check run gated on
  the dedup path and so reported `passed: false` (`..._run1_gate_dedup.json`); the gate is now the configs' path.
- Gradients reach the LoRA from each of the 4 questions (150 LoRA modules, 15,630,336 params at r16). Overfit: 8 rows,
  20 AdamW steps, Brier .736 -> .0083 (ratio .011). Peak VRAM 17.0 GB in the check (8-row overfit batch).

### Cost [measured]

- b1 smoke (5 steps x 8 examples) with three other processes on the GPU (two d1 trainings + the GLiDE zero-shot):
  9.97 s/example, peak 7.1 GB. GLiDE got roughly 15-30% of the SMs (`nvidia-smi pmon`), so this is not the
  unshared speed. d1 measured 0.18 s/example (packed, ~1,400 tokens per state); GLiDE has ~2x the tokens per state.

### Speed: the vision patch embedding [measured]

The 7 s/state was not contention. torch.profiler on a quiet GPU: the vision tower's patch embedding (Conv3d, kernel ==
stride) runs `aten::slow_conv_dilated3d` on this 5090 / torch 2.9.1 / bf16: ~2.1 M tiny copy/fill kernels, 15.6 s CPU
in one forward (forward 6,758 ms; the text backbone alone: 50 ms for 4 x 600 tokens). Fix = d3's
`_linearize_patch_embed` (the conv as the equivalent Linear), `linear_patch_embed: true` by default. Parity rerun
(`grad_check_vis.json`, passed): vendor conv path 1.1e-16 (gate); our Linear path vs the vendor's conv: max .020
(choice) / .022 (noul) in bf16, top-1 agreement 1.0 (exact to 1e-5 on the tiny fp32 model). Overfit .738 -> .0094.

### Zero-shot A on val (all 1,232 rows, 24 episodes; `runs/glide/offline/glide_zeroshot_vis.json`) [measured]

"GLiDE-2B + grafted Qwen3.5-2B vision tower, not a vendor configuration": not a real vendor zero-shot (GLiDE's LM
never saw these vision features). Shipped = raw (temperature 1.0).

| metric | value [95% CI, episode bootstrap] |
|---|---|
| top-1 | .150 [.105, .211] |
| regret | .277 [.221, .332] |
| choice Brier / ECE | .0992 / .138 (crossfit refit: .0804 / .078) |
| on_track / goal_reached / no_option Brier | .239 / .287 / .201 (crossfit refit .155 / .251 / .196) |
| on_track / goal_reached / no_option acc@.5 | .449 / .528 / .675 |

Paired, same 1,232 rows aligned by row index (`scripts/remote/glide_paired_rows.py`,
`paired_rows_zeroshot_vis.json`; `offline_eval compare` intersects unique state_ids, only 606 of the 1,232 rows):
d1 zero-shot multiple .167 / .296 (top-1 diff vs GLiDE +.017 [-.044, +.063]), d1 zero-shot softmax .138 / .303
(-.012 [-.042, +.016]), d3 zero-shot .130 / .300 (-.020 [-.066, +.016]); fine-tuned references d1 b1 .346 / .101,
d1 b12 .388 / .070, d3 r2a .382 / .065, d3 r2b .448 / .061. Zero-shot A is level with d1/d3 zero-shot on top-1 and
has slightly lower regret (CIs include 0).

Latency, zero-shot A, K = 16, 2 mono 256 px frames, 1 other process on the GPU
(`latency/glide_zeroshot_vis.json`): p50 253 / 258 ms, p95 297 / 299 ms (stream / refresh): fails the 80 ms gate
(4 forward passes per state, ~2,300 tokens).

### Zero-shot B, "GLiDE-2B as released, no images" (all 1,232 val rows; `offline/glide_zeroshot_text.json`) [measured]

top-1 .140 [.105, .183], regret .292 [.233, .350], choice Brier / ECE .1042 / .146, on_track / goal_reached /
no_option Brier .269 / .393 / .178, acc .450 / .464 / .717. Paired (row-aligned): A - B top-1 +.011 [-.022, +.051],
regret -.016 [-.043, +.006]; d1 zero-shot - B +.028 [-.014, +.066]; d3 zero-shot - B -.010 [-.040, +.018]. The
grafted frames add little zero-shot (n.s.). Ran 12:47-12:51 UTC after A had finished. No LoRA for B (credit).

### LoRA, variant A, "b1 data, 998 steps" (`runs/glide/lora_r16_b1_s998`, `offline/glide_b1_s998.json`) [measured]

Deviation from the recipe: 998 optimizer steps (= 7,984 examples, about 1.07 epochs of the 7,479 b1 rows) instead of
2 epochs (1,870 steps, what d1 b1 and d3 r2a used); `max_steps` was sized from a smoke (0.814 s/example, GPU shared
with one d1 training) to fit the credit window; cosine schedule over the 998 steps; no mid-run val pass (no best/).
Everything else = the d1/d3 recipe. Trained 10:50-12:37 UTC (about 1.8 GPU-h, sharing the GPU with one d1
retrain). Adapter md5 d8e6831deba01bde63a654bdabd740aa (temperatures.json fitted on the val rows by train_lora, as
r2a/r2b/d1).

| metric (all 1,232 val rows, primary = saved temperatures) | value [95% CI] |
|---|---|
| top-1 | .370 [.277, .459] |
| regret | .092 [.072, .111] |
| choice Brier / ECE | .0409 / .029 (crossfit refit .0415 / .032) |
| on_track / goal_reached / no_option Brier | .095 / .050 / .096 |
| on_track / goal_reached / no_option acc@.5 | .750 / .926 / .843 |

Paired on the same 1,232 rows (row-aligned, `paired_rows_b1_s998.json`), reference minus GLiDE b1-998:
d1 b1 (.346 / .101; same rows, 2 epochs): top-1 -.024 [-.055, +.011], regret +.009 [-.004, +.023];
d3 r2a (.382 / .065; same rows, 2 epochs): top-1 +.011 [-.014, +.039], regret -.027 [-.048, -.008];
d1 b12 (.388 / .070): +.018 [-.020, +.060], -.022 [-.043, -.004];
d3 r2b (.448 / .061): +.078 [+.038, +.128], -.031 [-.052, -.013];
GLiDE zero-shot A (.150 / .277): -.220 [-.291, -.137], +.185 [+.128, +.243].
So on the same rows, with about half the steps, GLiDE A is level with d1 b1 (top-1 slightly higher, n.s.) and
slightly behind d3 r2a (top-1 n.s.; regret significantly worse).

Latency, K = 16, 2 mono 256 px frames, 1 other process on the GPU: adapter eager p50 283 / 279 ms, p95 324 / 313 ms;
LoRA merged p50 254 / 258 ms, p95 291 / 292 ms (stream / refresh), peak 5.1 GB. FAILS the 80 ms gate by about 3.6x
(GLiDE's native layout: 4 forward passes per state, 2,315 tokens; no packing or compile tried).

### Run log (box 1, 2026-12-04) [measured]

- 04:48 check A, first run: gate on the dedup path -> `passed: false` (parity only); kept as `_run1_gate_dedup`.
- 05:04 zero-shot A, run 1: lost at 05:57. Stopping my queue script (glide_run.sh) also killed its tmux session and
  the eval child; no output.
- 05:58 zero-shot A, run 2 (detached): stopped by me at 07:32 on the priority call (d1 test first). It was about row
  600 of 1,232 after 94 min (estimated from frame bytes read: /proc rchar 955 MB vs cumulative val frame sizes), i.e.
  about 9.4 s/row on a GPU shared with two d1 retrains (GLiDE got about 10-30% of the SMs).
- Decision (boss, ~07:30): b12 x 2 epochs is out (about 3 GPU-h of credit left). The slot after the retrains runs
  `scripts/remote/glide_slot.sh`: (1) zero-shot latency + a 5-step b1 smoke on the quiet GPU; (2) zero-shot A on val,
  or, if the benchmark predicts more than 45 min, on the fixed subset "first 12 of the 24 val episodes by sorted
  episode id, all their rows" (names suffixed `_sub12ep`, the same subset for the fine-tuned eval); (3) variant-A
  LoRA on the b1 data with `max_steps` sized to the deadline (`configs/glide/arbiter_glide_b1_budget.yaml`, no
  mid-run val pass), then offline_eval and the latency bench. Variant B: dropped unless time is left over.

## 7. Commands

Local: `scripts/glide_fetch_src.sh DIR; COVE_GLIDE_SRC=DIR python -m pytest tests/test_arbiter_glide.py`
(source + tokenizer only, never weights). Push: `scripts/remote/sync.sh HOST PORT /workspace/cove_glide`.

Box (tmux; tree `/workspace/cove_glide`, outputs `/workspace/runs/glide`, logs `/workspace/logs/glide`):

```bash
bash scripts/remote/glide_bootstrap.sh                 # venv_glide + model dir (graft)
bash scripts/remote/glide_run.sh check zeroshot        # parity/grads (A and B), zero-shot val A and B + compare
GLIDE_DATA=b12 bash scripts/remote/glide_run.sh train offline_eval latency          # variant A LoRA
GLIDE_DATA=b12 GLIDE_VARIANT=text bash scripts/remote/glide_run.sh train offline_eval latency   # variant B LoRA
```

Every stage refuses to start with less than `MIN_FREE_MB` (9,000) MiB free on the GPU; `VAL` must not be a test
file and `offline_eval` refuses rows outside the val split.
