"""Arbiter models: the d3-mini adapter, a tiny CPU stand-in, and the Arbiter wrapper.

Everything model-specific lives in :class:`ReadoutVLM` / :class:`D3MiniAdapter`
(and the encoders below). The rest of the package only sees the head
interface::

    batch = model.encode(prompts)        # list[ArbiterPrompt] -> model batch
    head  = model(batch)                 # -> HeadOutput (raw logits, differentiable)

How d3-mini answers (verified from the repo source, see docs/D3_MINI_NOTES.md)
------------------------------------------------------------------------------
- Backbone: a stock transformers ``Qwen3_5Model`` (BF16, SDPA) + a separate
  ``readout.safetensors`` matrix ``W [255, 2560]`` (FP32).
- One prompt per question; options listed under answer codes ``A, B, C, ...``;
  logits = ``final_norm(h)[:, -1] @ W.T``, masked to the first K codes, softmax.
  It is a linear head on the last position: differentiable end-to-end.
- ``attention_mode = noncausal_full_attention``: the 8 full-attention layers get a
  padding-only (bidirectional) key mask; the 24 Gated-DeltaNet layers stay causal.
- The shipped ``D3Model`` wrapper (trust_remote_code) is inference-only: it runs
  under ``torch.inference_mode()``, calls ``requires_grad_(False)`` and its
  ``train()`` raises. We therefore DO NOT use it; we load the backbone and
  readout ourselves and re-implement its forward (``PromptEncoder``) with
  autograd, LoRA and gradient checkpointing.

Readout modes
-------------
- ``per_question`` (faithful, default, works zero-shot): one row per question
  (choice + 3 yes/no), all rows in ONE batched backbone call; the vision tower
  runs once per prompt and its features are shared by the rows.
- ``packed`` (fine-tune only; ~3-4x fewer tokens): one row per prompt; the yes/no
  sub-questions end in a marker token and are read at the marker positions,
  the choice at the last position. Off-distribution zero-shot; LoRA must learn it.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from cove.core.types import ArbiterInput, ArbiterOutput

from .heads import YESNO, HeadOutput, QMode, to_probs
from .prompt import (
    D3_SYSTEM_PROMPT,
    GENERIC_CODES,
    LETTER_CODES,
    ArbiterPrompt,
    PromptConfig,
    build_prompt,
    d3_messages,
    packed_user_text,
)

ReadoutMode = Literal["per_question", "packed"]
AttentionMode = Literal["causal", "noncausal_full_attention"]

DEFAULT_LORA_TARGETS = (
    r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)$"
)


def _torch():
    import torch

    return torch


# ==========================================================================
# Batches and encoders
# ==========================================================================
@dataclass
class VLMBatch:
    input_ids: Any  # (R, L) long, left padded
    attention_mask: Any  # (R, L) long
    mm_token_type_ids: Any  # (R, L) int (1 = image token)
    pixel_values: Any | None  # (sum patches over UNIQUE images, D)
    image_grid_thw: Any | None  # (n_unique_images, 3)
    prompt_images: list[list[int]]  # per prompt: indices into the unique images
    row_prompt: list[int]  # row -> prompt index
    readouts: list[tuple[int, int, int, str]]  # (row, position, prompt, question key)
    K: list[int]  # options per prompt
    n_tokens: int = 0  # real (unpadded) tokens, for logging
    image_keys: list[str] | None = None  # content hash per unique image (vision-feature cache key)
    image_patches: list[int] | None = None  # patch rows of pixel_values per unique image

    @property
    def n_prompts(self) -> int:
        return len(self.K)


class LRU:
    """Tiny bounded dict (insertion-refresh LRU) for the inference caches."""

    def __init__(self, maxsize: int = 64):
        from collections import OrderedDict

        self.d: "OrderedDict[Any, Any]" = OrderedDict()
        self.maxsize = maxsize
        self.hits = self.misses = 0

    def get(self, k):
        v = self.d.get(k)
        if v is None:
            self.misses += 1
            return None
        self.hits += 1
        self.d.move_to_end(k)
        return v

    def put(self, k, v):
        self.d[k] = v
        self.d.move_to_end(k)
        while len(self.d) > self.maxsize:
            self.d.popitem(last=False)

    def clear(self):
        self.d.clear()
        self.hits = self.misses = 0


def image_key(im: np.ndarray) -> str:
    """Content hash of one (already resized) image: exact cache key for its pixels and vision features."""
    a = np.ascontiguousarray(im)
    return hashlib.blake2b(a.data, digest_size=16).hexdigest() + "x".join(map(str, a.shape))


def _left_pad(seqs: Sequence[Sequence[int]], pad_id: int):
    torch = _torch()
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, width - len(s):] = torch.as_tensor(list(s), dtype=torch.long)
        mask[i, width - len(s):] = 1
    return ids, mask


class _EncoderBase:
    """Shared row assembly. Subclasses provide tokenization, chat rendering and pixels."""

    image_token_id: int
    pad_id: int
    marker_token: str
    marker_id: int
    merge: int = 2

    def __init__(self, readout_mode: ReadoutMode = "per_question", codes: Sequence[str] = GENERIC_CODES):
        self.readout_mode = readout_mode
        self.codes = list(codes)
        # inference caches (exact): rendered+tokenized text, per-image pixels. Off by default (training
        # builds fresh augmented prompts every step); VLMArbiter turns them on.
        self.use_cache = False
        self.text_cache = LRU(256)
        self.pixel_cache = LRU(64)

    def _ids(self, messages: list[dict[str, Any]]) -> list[int]:
        if not self.use_cache:
            return self.tokenize(self.render(messages))
        k = json.dumps(messages, sort_keys=True)
        v = self.text_cache.get(k)
        if v is None:
            v = self.tokenize(self.render(messages))
            self.text_cache.put(k, v)
        return v

    def _pixels(self, images: list[np.ndarray], keys: list[str]):
        torch = _torch()
        if not self.use_cache:
            return self.pixels(images)
        pvs, grids = [], []
        for im, k in zip(images, keys):
            v = self.pixel_cache.get(k)
            if v is None:
                v = self.pixels([im])
                self.pixel_cache.put(k, v)
            pvs.append(v[0])
            grids.append(v[1])
        return torch.cat(pvs), torch.cat(grids)

    # -- subclass hooks --
    def render(self, messages: list[dict[str, Any]]) -> str:
        raise NotImplementedError

    def tokenize(self, text: str) -> list[int]:
        raise NotImplementedError

    def pixels(self, images: list[np.ndarray]):
        """-> (pixel_values (patches, D) tensor, grid_thw (n, 3) long tensor)."""
        raise NotImplementedError

    # -- assembly --
    def _expand(self, ids: list[int], n_tok: list[int]) -> list[int]:
        """Replace the i-th image placeholder id by n_tok[i] copies (what Qwen3VLProcessor does)."""
        out: list[int] = []
        k = 0
        for t in ids:
            if t == self.image_token_id:
                out.extend([t] * n_tok[k])
                k += 1
            else:
                out.append(t)
        if k != len(n_tok):
            raise ValueError(f"prompt has {k} image placeholders for {len(n_tok)} images")
        return out

    def encode(self, prompts: Sequence[ArbiterPrompt]) -> VLMBatch:
        torch = _torch()
        seqs: list[list[int]] = []
        row_prompt: list[int] = []
        readouts_rel: list[tuple[int, int | None, int, str]] = []  # pos None = last
        pv_list, grid_list, prompt_images, keys = [], [], [], []
        n_img_total = 0
        for p_i, p in enumerate(prompts):
            n_img = len(p.images)
            if n_img:
                k_p = [image_key(im) for im in p.images]
                pv, grid = self._pixels(p.images, k_p)
                keys += k_p
                pv_list.append(pv)
                grid_list.append(grid)
                n_tok = [int(g.prod()) // self.merge**2 for g in grid]
            else:
                n_tok = []
            prompt_images.append(list(range(n_img_total, n_img_total + n_img)))
            n_img_total += n_img
            if self.readout_mode == "per_question":
                for q in p.questions:
                    seqs.append(self._expand(self._ids(d3_messages(q, n_img, self.codes)), n_tok))
                    row_prompt.append(p_i)
                    readouts_rel.append((len(seqs) - 1, None, p_i, q.key))
            else:
                user = packed_user_text(p, self.marker_token, self.codes)
                content: list[dict[str, Any]] = [{"type": "image"} for _ in range(n_img)]
                content.append({"type": "text", "text": user})
                msgs = [{"role": "system", "content": D3_SYSTEM_PROMPT},
                        {"role": "user", "content": content if n_img else user}]
                ids = self._expand(self._ids(msgs), n_tok)
                seqs.append(ids)
                row_prompt.append(p_i)
                r = len(seqs) - 1
                marks = [i for i, t in enumerate(ids) if t == self.marker_id]
                yn_keys = [q.key for q in p.questions if q.kind == "noul"]
                if len(marks) != len(yn_keys):
                    raise ValueError(f"packed prompt has {len(marks)} markers for {len(yn_keys)} yes/no questions")
                for pos, key in zip(marks, yn_keys):
                    readouts_rel.append((r, pos, p_i, key))
                readouts_rel.append((r, None, p_i, "choice"))
        ids, mask = _left_pad(seqs, self.pad_id)
        width = ids.shape[1]
        readouts = []
        for r, pos, p_i, key in readouts_rel:
            pad = width - len(seqs[r])
            readouts.append((r, width - 1 if pos is None else pos + pad, p_i, key))
        mm = (ids == self.image_token_id).to(torch.int32)
        grid_all = torch.cat(grid_list) if grid_list else None
        return VLMBatch(
            input_ids=ids, attention_mask=mask, mm_token_type_ids=mm,
            pixel_values=torch.cat(pv_list) if pv_list else None,
            image_grid_thw=grid_all,
            prompt_images=prompt_images, row_prompt=row_prompt, readouts=readouts,
            K=[p.K for p in prompts], n_tokens=sum(len(s) for s in seqs),
            image_keys=keys or None,
            image_patches=[int(g.prod()) for g in grid_all] if grid_all is not None else None,
        )


class HFEncoder(_EncoderBase):
    """Encoder for the real checkpoint: the repo's tokenizer, chat template and image processor."""

    def __init__(self, processor, readout_mode: ReadoutMode = "per_question",
                 codes: Sequence[str] = LETTER_CODES, marker_token: str = "<|object_ref_end|>"):
        super().__init__(readout_mode, codes)
        self.processor = processor
        self.tok = processor.tokenizer
        self.tok.padding_side = "left"
        self.image_token_id = self.tok.convert_tokens_to_ids("<|image_pad|>")
        self.pad_id = self.tok.pad_token_id
        self.marker_token = marker_token
        self.marker_id = self.tok.convert_tokens_to_ids(marker_token)
        self.merge = processor.image_processor.merge_size
        # as d3_runtime.load_processor: 64k..1.6 MP per image
        processor.image_processor.size = {"shortest_edge": 65_536, "longest_edge": 1_638_400}

    def render(self, messages):
        # d3_runtime: image prompts via processor.apply_chat_template, text prompts via the tokenizer's
        has_image = any(isinstance(m["content"], list) for m in messages)
        fn = self.processor.apply_chat_template if has_image else self.tok.apply_chat_template
        return fn(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def tokenize(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def pixels(self, images):
        from PIL import Image

        out = self.processor.image_processor(images=[Image.fromarray(im) for im in images], return_tensors="pt")
        return out["pixel_values"], out["image_grid_thw"]


class SimpleEncoder(_EncoderBase):
    """Self-contained encoder for CPU tests with a tiny random backbone (no downloads).

    Hash-based word tokenizer; images resized to a multiple of patch*merge and
    patchified into the (patches, C*T*P*P) layout the Qwen vision tower takes.
    """

    def __init__(self, vocab_size: int = 512, patch: int = 16, temporal: int = 2, merge: int = 2,
                 readout_mode: ReadoutMode = "per_question", image_hw: tuple[int, int] = (64, 64)):
        super().__init__(readout_mode)
        self.vocab_size = vocab_size
        self.patch, self.temporal, self.merge = patch, temporal, merge
        self.image_hw = image_hw
        self.pad_id, self.image_token_id, self.vision_start, self.vision_end, self.marker_id = range(vocab_size - 5, vocab_size)
        self.marker_token = "<|marker|>"
        self.special = {"<|image_pad|>": self.image_token_id, "<|marker|>": self.marker_id,
                        "<|vision_start|>": self.vision_start, "<|vision_end|>": self.vision_end}

    def render(self, messages):
        parts = []
        for m in messages:
            parts.append(f"<{m['role']}>")
            c = m["content"]
            if isinstance(c, str):
                parts.append(c)
            else:
                for item in c:
                    parts.append("<|vision_start|> <|image_pad|> <|vision_end|>" if item["type"] == "image" else item["text"])
        parts.append("<assistant>")
        return " ".join(parts)

    def tokenize(self, text):
        ids = []
        for w in text.replace("\n", " \n ").split(" "):
            if not w:
                continue
            if w in self.special:
                ids.append(self.special[w])
            else:
                ids.append(int(hashlib.md5(w.encode()).hexdigest()[:8], 16) % (self.vocab_size - 5))
        return ids

    def pixels(self, images):
        torch = _torch()
        from .prompt import resize_uint8

        P, T, m = self.patch, self.temporal, self.merge
        pvs, grids = [], []
        for im in images:
            im = resize_uint8(im, self.image_hw).astype(np.float32) / 127.5 - 1.0
            h, w = im.shape[0] // P, im.shape[1] // P
            x = im.transpose(2, 0, 1)  # C,H,W
            x = np.stack([x] * T, 1)  # C,T,H,W
            x = x.reshape(3, T, h // m, m, P, w // m, m, P).transpose(2, 5, 3, 6, 0, 1, 4, 7)
            pvs.append(torch.from_numpy(np.ascontiguousarray(x.reshape(h * w, 3 * T * P * P))))
            grids.append([1, h, w])
        return torch.cat(pvs), torch.tensor(grids, dtype=torch.long)


# ==========================================================================
# Readout VLM (generic Qwen3.5-style code-readout model)
# ==========================================================================
def _module_base():
    torch = _torch()
    return torch.nn.Module


_GDN_FUNCS = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn",
              "causal_conv1d_update")
_GDN_FAST: dict[str, Any] = {}


def select_gdn_kernels(on_cuda: bool) -> None:
    """Bind Qwen3.5's Gated-DeltaNet ops to the GPU kernels (fla, if installed) or the PyTorch reference.

    transformers binds fla at import time whenever it is importable, even for CPU tensors; with CUDA hidden
    (CUDA_VISIBLE_DEVICES="") the Triton kernels then fail with "0 active drivers". The module-level names are
    swapped (process-wide, idempotent) before every forward; gradient-checkpoint recomputation runs in the
    backward right after, under the same binding. Do not interleave CPU and GPU models in one backward.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    for name in _GDN_FUNCS:
        cur = getattr(m, name, None)
        if cur is None:
            continue
        fast = _GDN_FAST.setdefault(name, cur)
        ref = getattr(fast, "__wrapped__", fast)  # functools.wraps of the torch reference
        want = fast if on_cuda else ref
        if cur is not want:
            setattr(m, name, want)


class ReadoutVLM(_module_base()):
    """Qwen3.5 backbone + answer-code readout matrix, with autograd.

    Re-implements d3's ``PromptEncoder`` / ``image_logits`` without
    ``inference_mode`` so LoRA gradients flow through the readout.
    """

    def __init__(self, backbone, readout_weight, encoder: _EncoderBase,
                 attention_mode: AttentionMode = "noncausal_full_attention", q_mode: QMode = "softmax",
                 readout_dtype: str = "float32"):
        super().__init__()
        torch = _torch()
        self.backbone = backbone  # Qwen3_5Model (LoRA injected in place if any)
        self.register_buffer("readout", readout_weight.to(getattr(torch, readout_dtype)), persistent=False)
        self.encoder = encoder
        self.attention_mode = attention_mode
        self.q_mode: QMode = q_mode
        self.choice_affine = torch.nn.Parameter(torch.tensor([1.0, 0.0]))
        self.choice_affine.requires_grad_(q_mode != "softmax")

    # ---- head interface ----
    def encode(self, prompts: Sequence[ArbiterPrompt]) -> VLMBatch:
        return self.encoder.encode(prompts)

    @property
    def device(self):
        return self.readout.device

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    # ---- stage timing (bench only): stage_ms != None -> CUDA-synchronised per-stage wall times ----
    stage_ms: dict | None = None

    def _mark(self, name: str, t0: float) -> float:
        if self.stage_ms is None:
            return t0
        torch = _torch()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t = time.perf_counter()
        self.stage_ms[name] = self.stage_ms.get(name, 0.0) + (t - t0) * 1000.0
        return t

    def _vision_features(self, batch: VLMBatch, dev):
        """Per unique image: merged vision features. With the feature cache on (inference, no grad),
        only images not seen before go through the vision tower (exact: each image is encoded alone)."""
        torch = _torch()
        bb = self.backbone
        use = getattr(self, "feature_cache", None) is not None and not torch.is_grad_enabled() \
            and batch.image_keys is not None
        fast = getattr(self, "_fast_vision", None) if not torch.is_grad_enabled() else None

        def encode_images(pv_cpu, grid_cpu):
            pv = pv_cpu.to(dev, non_blocking=True)
            if fast is not None:
                return fast(pv, grid_cpu)
            return list(bb.get_image_features(pv, grid_cpu.to(dev), return_dict=True).pooler_output)

        if not use:
            return encode_images(batch.pixel_values, batch.image_grid_thw)
        keys, patches = batch.image_keys, batch.image_patches
        feats: list = [self.feature_cache.get(k) for k in keys]
        todo = [j for j, f in enumerate(feats) if f is None]
        # same image twice in one batch: encode once
        uniq: dict[str, int] = {}
        for j in todo:
            uniq.setdefault(keys[j], j)
        if uniq:
            offs = np.concatenate([[0], np.cumsum(patches)])
            sel = list(uniq.values())
            out = encode_images(torch.cat([batch.pixel_values[offs[j]:offs[j + 1]] for j in sel]),
                                batch.image_grid_thw[sel])
            for j, f in zip(sel, out):
                self.feature_cache.put(keys[j], f)
        return [f if f is not None else self.feature_cache.get(keys[j]) for j, f in enumerate(feats)]

    def enable_feature_cache(self, maxsize: int = 128) -> None:
        self.feature_cache = LRU(maxsize)
        self.encoder.use_cache = True

    def enable_fast(self, vision: bool = True, text_graph: bool = True, vision_graph: bool = True) -> None:
        """Inference fast path (cove/arbiter/fast.py): batched-SDPA vision tower (+ CUDA graph) and a
        CUDA-graphed text stack. Only used without autograd; training is unaffected. CUDA only."""
        from .fast import FastVision, GraphedText

        if self.device.type != "cuda":
            return
        self._fast_cfg = dict(vision=vision, text_graph=text_graph, vision_graph=vision_graph)
        self._fast_vision = FastVision(self.backbone.visual, use_graph=vision_graph) if vision else None
        self._graphed_text = GraphedText(self.backbone.language_model) if text_graph else None

    def reset_fast(self) -> None:
        """Drop captured CUDA graphs. REQUIRED after any change of modules or weights that is not an in-place
        copy (merge_lora, FP8 quantisation, swapping layers): a graph replays the kernels and buffers it saw."""
        cfg = getattr(self, "_fast_cfg", None)
        if cfg is not None:
            self.enable_fast(**cfg)
            _torch().cuda.empty_cache()

    def _image_embeds(self, batch: VLMBatch, ids, embeds):
        torch = _torch()
        bb = self.backbone
        dev = embeds.device
        t0 = time.perf_counter()
        feats = self._vision_features(batch, dev)  # one entry per unique image
        t0 = self._mark("vision", t0)
        grid = batch.image_grid_thw.to(dev)
        row_feats, row_grid = [], []
        for p_i in batch.row_prompt:
            for j in batch.prompt_images[p_i]:
                row_feats.append(feats[j])
                row_grid.append(grid[j])
        row_feats = torch.cat(row_feats).to(embeds.dtype)
        n_slots = int((batch.input_ids == self.encoder.image_token_id).sum())  # CPU tensor: no GPU sync
        if n_slots != row_feats.shape[0]:
            raise RuntimeError(f"{n_slots} image slots vs {row_feats.shape[0]} features")
        slots = (ids == self.encoder.image_token_id).unsqueeze(-1).expand_as(embeds)
        embeds = embeds.masked_scatter(slots, row_feats)
        # M-RoPE positions depend only on the token layout (ids, padding, grids): identical tick to tick in
        # streaming, so cache them (exact). compute_3d_position_ids is a Python loop over rows/images.
        cache = getattr(self, "feature_cache", None)
        key = None
        if cache is not None and not torch.is_grad_enabled():
            h = hashlib.blake2b(batch.input_ids.numpy().tobytes(), digest_size=16)
            h.update(batch.attention_mask.numpy().tobytes())
            h.update(batch.image_grid_thw.numpy().tobytes())
            key = ("mrope", h.hexdigest(), tuple(batch.input_ids.shape))
            mrope = cache.get(key)
        else:
            mrope = None
        if mrope is None:
            mrope = bb.compute_3d_position_ids(
                input_ids=ids, inputs_embeds=embeds, image_grid_thw=torch.stack(row_grid),
                video_grid_thw=None, attention_mask=batch.attention_mask.to(dev), past_key_values=None,
                mm_token_type_ids=batch.mm_token_type_ids.to(dev),
            )
            if key is not None:
                cache.put(key, mrope)
        self._mark("mrope", t0)
        return embeds, mrope

    def hidden_states(self, batch: VLMBatch):
        torch = _torch()
        from transformers.masking_utils import create_recurrent_attention_mask

        bb = self.backbone
        lm = bb.language_model
        dev = self.device
        select_gdn_kernels(dev.type == "cuda")
        ids = batch.input_ids.to(dev)
        present = batch.attention_mask.to(dev)
        embeds = bb.get_input_embeddings()(ids)
        if batch.pixel_values is not None:
            embeds, mrope = self._image_embeds(batch, ids, embeds)
            text_positions = None
        else:
            ramp = torch.arange(ids.shape[1], device=dev).view(1, 1, -1).expand(4, ids.shape[0], -1)
            text_positions, mrope = ramp[0], ramp[1:]
        if self.attention_mode == "causal":
            return lm(inputs_embeds=embeds, attention_mask=present, position_ids=mrope,
                      use_cache=False).last_hidden_state
        # noncausal_full_attention: identical to d3_runtime.PromptEncoder, minus inference_mode
        rope = lm.rotary_emb(embeds, mrope)
        keys = present.bool()[:, None, None, :]
        scan = create_recurrent_attention_mask(config=lm.config, inputs_embeds=embeds, attention_mask=present,
                                               past_key_values=None, position_ids=text_positions)
        t0 = time.perf_counter()
        graphed = getattr(self, "_graphed_text", None)
        if graphed is not None and not torch.is_grad_enabled():
            out = graphed(embeds, rope, keys, scan, text_positions)
            self._mark("layers", t0)
            return out
        hidden = embeds
        depth = lm.config.num_hidden_layers
        for layer, kind in zip(lm.layers[:depth], lm.config.layer_types[:depth]):
            hidden = layer(hidden, position_embeddings=rope,
                           attention_mask=keys if kind == "full_attention" else scan,
                           position_ids=text_positions, past_key_values=None, use_cache=False)
        out = lm.norm(hidden)
        self._mark("layers", t0)
        return out

    def forward(self, batch: VLMBatch) -> HeadOutput:
        torch = _torch()
        hidden = self.hidden_states(batch)
        t0 = time.perf_counter()
        dev = hidden.device
        choice_rows, choice_idx, yn_rows, yn_p, yn_q = [], [], [], [], []
        for i, (_, _, p_i, key) in enumerate(batch.readouts):
            if key == "choice":
                choice_rows.append(i)
                choice_idx.append(p_i)
            elif key in YESNO:
                yn_rows.append(i)
                yn_p.append(p_i)
                yn_q.append(YESNO.index(key))
        parts = [[r for r, _, _, _ in batch.readouts], [p for _, p, _, _ in batch.readouts], choice_rows, choice_idx,
                 yn_rows, yn_p, yn_q, list(batch.K)]
        # one host->device copy for all index tensors (each torch.tensor(..., device=cuda) is a blocking copy)
        flat = torch.tensor([v for part in parts for v in part], dtype=torch.long)
        flat = flat.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else flat
        rows, pos, c_rows, c_idx, y_rows, y_p, y_q, kk = torch.split(flat, [len(x) for x in parts])
        h = hidden[rows, pos]
        # FP32 readout as in d3_runtime; autocast would silently run this matmul in bf16
        with torch.autocast(device_type=dev.type, enabled=False):
            if self.readout.dtype == torch.float32:
                logits = h.float() @ self.readout.T
            else:
                logits = torch.nn.functional.linear(h, self.readout).float()
        B, Kmax = batch.n_prompts, max(batch.K)
        choice = torch.zeros(B, Kmax, device=dev)
        yesno = torch.zeros(B, len(YESNO), device=dev)
        # index_put keeps the graph (no in-place on leaf views)
        choice = choice.index_put((c_idx,), logits[c_rows, :Kmax])
        if yn_rows:
            lo = logits[y_rows]
            odds = lo[:, 1] - lo[:, 0]  # code B ("true") minus code A ("false")
            yesno = yesno.index_put((y_p, y_q), odds)
        mask = torch.arange(Kmax, device=dev)[None] < kk[:, None]
        aux = None
        aux_head = getattr(self, "aux_head", None)
        if aux_head is not None:  # training-only extra readout rows on the same (choice-row) hidden state
            with torch.autocast(device_type=dev.type, enabled=False):
                za = aux_head(h[c_rows].float())
            aux = torch.zeros(B, za.shape[1], device=dev).index_put((c_idx,), za)
        self._mark("readout", t0)
        return HeadOutput(choice_logits=choice, choice_mask=mask, yesno_logits=yesno,
                          choice_affine=self.choice_affine if self.q_mode != "softmax" else None, aux_logits=aux)

    def add_aux_head(self, n: int) -> None:
        """v4a: n extra privileged readout rows (training only). Deploy ignores them: prompt/latency unchanged."""
        torch = _torch()
        self.aux_head = torch.nn.Linear(int(self.readout.shape[1]), int(n)).to(self.readout.device, torch.float32)
        torch.nn.init.zeros_(self.aux_head.weight)
        torch.nn.init.zeros_(self.aux_head.bias)

    # ---- LoRA ----
    def add_lora(self, r: int = 16, alpha: int = 32, dropout: float = 0.05,
                 target_modules: str | Sequence[str] = DEFAULT_LORA_TARGETS):
        from peft import LoraConfig, inject_adapter_in_model

        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=target_modules, bias="none")
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        inject_adapter_in_model(cfg, self.backbone)
        self._lora_cfg = dict(r=r, alpha=alpha, dropout=dropout, target_modules=target_modules)
        return self

    def lora_state_dict(self) -> dict[str, Any]:
        from peft import get_peft_model_state_dict

        sd = {k: v.detach().cpu() for k, v in get_peft_model_state_dict(self.backbone).items()}
        sd["__choice_affine__"] = self.choice_affine.detach().cpu()
        if getattr(self, "aux_head", None) is not None:
            sd["__aux_head__.weight"] = self.aux_head.weight.detach().cpu()
            sd["__aux_head__.bias"] = self.aux_head.bias.detach().cpu()
        return sd

    def save_lora(self, out_dir: str | Path) -> None:
        from safetensors.torch import save_file

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_file(self.lora_state_dict(), str(out / "adapter.safetensors"))
        (out / "adapter_config.json").write_text(json.dumps(
            {**getattr(self, "_lora_cfg", {}), "q_mode": self.q_mode,
             "readout_mode": self.encoder.readout_mode, "attention_mode": self.attention_mode}, indent=2))

    def load_lora(self, in_dir: str | Path) -> None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        d = Path(in_dir)
        meta = json.loads((d / "adapter_config.json").read_text())
        if not hasattr(self, "_lora_cfg"):
            self.add_lora(r=meta["r"], alpha=meta["alpha"], dropout=meta["dropout"],
                          target_modules=meta["target_modules"])
        sd = load_file(str(d / "adapter.safetensors"))
        aff = sd.pop("__choice_affine__", None)
        aux_w, aux_b = sd.pop("__aux_head__.weight", None), sd.pop("__aux_head__.bias", None)
        if aux_w is not None and getattr(self, "aux_head", None) is not None:
            with _torch().no_grad():
                self.aux_head.weight.copy_(aux_w)
                self.aux_head.bias.copy_(aux_b)
        set_peft_model_state_dict(self.backbone, sd)
        if aff is not None:
            with _torch().no_grad():
                self.choice_affine.copy_(aff)
        self.q_mode = meta.get("q_mode", self.q_mode)
        self.choice_affine.requires_grad_(self.q_mode != "softmax")

    def enable_gradient_checkpointing(self) -> None:
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def merge_lora(self) -> int:
        """Inference only: fold the LoRA deltas into the base weights (W += s * B @ A), so the forward costs the
        same as the base model. Irreversible for this instance (reload to train). Returns merged layer count."""
        from peft.tuners.lora import LoraLayer

        n = 0
        for mod in self.backbone.modules():
            if isinstance(mod, LoraLayer) and not getattr(mod, "merged", False):
                mod.merge()
                n += 1
        self.reset_fast()  # captured graphs still contain the separate LoRA kernels
        return n

    def compile_layers(self, mode: str | None = None, dynamic: bool | None = None, vision: bool = False) -> None:
        """torch.compile each text decoder layer in place (keys unchanged, so LoRA save/load still works).
        The fla Triton kernels stay opaque calls; compile fuses the norms/MLP/gating around them."""
        lm = self.backbone.language_model
        for layer in lm.layers:
            layer.compile(mode=mode, dynamic=dynamic)
        if vision:
            for blk in self.backbone.visual.blocks:
                blk.compile(mode=mode, dynamic=dynamic)


class D3MiniAdapter(ReadoutVLM):
    """``vllm-sr/d3-mini`` (or d3-flash: same repo layout) loaded for training/inference.

    REMOTE ONLY (RTX 5090). Never call ``from_pretrained`` on the dev machine.
    """

    @classmethod
    def from_pretrained(cls, repo_or_dir: str = "vllm-sr/d3-mini", *, revision: str | None = None,
                        lora_dir: str | None = None, device: str = "cuda:0",
                        readout_mode: ReadoutMode = "per_question", q_mode: QMode | None = None,
                        cache_dir: str | None = None, linearize_patch_embed: bool = True,
                        fp8: str = "none") -> "D3MiniAdapter":
        torch = _torch()
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoProcessor
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

        root = Path(repo_or_dir)
        if not root.is_dir():
            root = Path(snapshot_download(repo_or_dir, revision=revision, cache_dir=cache_dir))
        dcfg = json.loads((root / "decision_config.json").read_text())
        if dcfg.get("format_id") != "d3-code-readout-v1":
            raise ValueError(f"unsupported decision format {dcfg.get('format_id')!r}")
        processor = AutoProcessor.from_pretrained(str(root))
        backbone = Qwen3_5Model.from_pretrained(str(root), dtype=torch.bfloat16, attn_implementation="sdpa",
                                                device_map={"": device})
        backbone.eval().requires_grad_(False)
        readout = load_file(str(root / "readout.safetensors"))["weight"].to(device)
        enc = HFEncoder(processor, readout_mode=readout_mode, codes=dcfg["codes"])
        # sanity: our code tokens must match the checkpoint's
        ids = [enc.tok.encode(c, add_special_tokens=False) for c in LETTER_CODES]
        if [i[0] for i in ids] != dcfg["token_ids"][:26]:
            raise ValueError("answer-code token ids differ from decision_config.json")
        m = cls(backbone, readout, enc, attention_mode=dcfg.get("attention_mode", "causal"),
                q_mode=q_mode or ("softmax" if lora_dir is None else "sigmoid"),
                readout_dtype=dcfg.get("readout_dtype", "float32"))
        m.root = root
        m.temperature0 = float(dcfg.get("temperature", 1.0))
        if linearize_patch_embed:
            # d3_runtime always does this. Measured on the 5090 (torch 2.9.1, cuDNN): the stride==kernel
            # Conv3d patch embed takes ~9 s per 4-image prompt; as a linear layer it takes well under 1 ms.
            if _linearize_patch_embed(backbone) == 0:
                raise RuntimeError("vision patch embedding not found; cannot linearize")
        if lora_dir is not None:
            m.load_lora(lora_dir)
        m = m.to(device)
        if fp8 != "none":  # inference only: FP8 frozen base GEMMs (cove/arbiter/fp8.py); LoRA stays BF16
            from .fp8 import DEFAULT_FP8_TARGETS, FP8_TARGETS_NODOWN, quantize_linears_fp8

            quantize_linears_fp8(backbone.language_model, DEFAULT_FP8_TARGETS if fp8 == "all" else FP8_TARGETS_NODOWN)
            m.fp8 = fp8
        return m


def _linearize_patch_embed(model) -> int:
    import types

    torch = _torch()

    def fwd(self, x):
        w = self.proj.weight
        flat = x.reshape(-1, w[0].numel()).to(w.dtype)
        return torch.nn.functional.linear(flat, w.reshape(w.shape[0], -1), self.proj.bias).view(-1, self.embed_dim)

    n = 0
    for mod in model.modules():
        proj = getattr(mod, "proj", None)
        if isinstance(proj, torch.nn.Conv3d) and tuple(proj.kernel_size) == tuple(proj.stride) and hasattr(mod, "embed_dim"):
            mod.forward = types.MethodType(fwd, mod)
            n += 1
    return n


def tiny_qwen_adapter(readout_mode: ReadoutMode = "per_question", q_mode: QMode = "sigmoid",
                      attention_mode: AttentionMode = "noncausal_full_attention", seed: int = 0,
                      image_hw: tuple[int, int] = (64, 64)) -> ReadoutVLM:
    """A randomly initialised ~1M-param Qwen3.5 (same code path as d3-mini) for CPU tests."""
    torch = _torch()
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    torch.manual_seed(seed)
    vocab = 512
    enc = SimpleEncoder(vocab_size=vocab, readout_mode=readout_mode, image_hw=image_hw)
    cfg = Qwen3_5Config(
        text_config=dict(
            vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=32,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
            linear_conv_kernel_dim=4, full_attention_interval=4, partial_rotary_factor=0.25,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1],
                             "mrope_interleaved": True, "partial_rotary_factor": 0.25},
            tie_word_embeddings=True, pad_token_id=enc.pad_id,
        ),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           patch_size=16, spatial_merge_size=2, temporal_patch_size=2, in_channels=3,
                           num_position_embeddings=64, deepstack_visual_indexes=[]),
        image_token_id=enc.image_token_id, video_token_id=vocab - 6,
        vision_start_token_id=enc.vision_start, vision_end_token_id=enc.vision_end,
        tie_word_embeddings=True,
    )
    bb = Qwen3_5Model(cfg).float().requires_grad_(False)
    readout = torch.randn(255, 64) * 0.5
    return ReadoutVLM(bb, readout, enc, attention_mode=attention_mode, q_mode=q_mode)


# ==========================================================================
# TinyArbiter: pure-torch stand-in with the same head interface
# ==========================================================================
@dataclass
class TinyBatch:
    images: Any  # (B, N_img, 3, H, W) float
    img_mask: Any  # (B, N_img) bool
    state_tok: Any  # (B, Ls) long
    opt_tok: Any  # (B, Kmax, Lo) long
    K: list[int]


# ONE definition of the small-CNN shapes: TinyArbiter defaults, baselines.cnn_arbiter and train_lora --tiny all use
# these, so a checkpoint trained with `train_lora --tiny` loads in the CNN baseline and vice versa.
TINY_CNN_WIDTH, TINY_CNN_EMB, TINY_CNN_IMAGE_HW = 48, 128, (96, 128)


class TinyArbiter(_module_base()):
    """Small CNN over the stereo frames + hashed bag-of-words text embeddings.

    Same interface as ReadoutVLM (``encode`` / ``forward`` -> HeadOutput). Used
    as the CPU test stand-in and, scaled up, as the "small CNN" baseline.
    """

    def __init__(self, width: int = TINY_CNN_WIDTH, emb: int = TINY_CNN_EMB, vocab: int = 4096,
                 image_hw: tuple[int, int] = TINY_CNN_IMAGE_HW,
                 max_images: int = 8, q_mode: QMode = "sigmoid", seed: int = 0):
        super().__init__()
        torch = _torch()
        nn = torch.nn
        torch.manual_seed(seed)
        self.vocab, self.image_hw, self.max_images, self.q_mode = vocab, image_hw, max_images, q_mode
        self.cnn = nn.Sequential(
            nn.Conv2d(3, width, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(width, emb, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.img_pos = nn.Parameter(torch.zeros(max_images, emb))
        self.tok = nn.EmbeddingBag(vocab, emb, mode="mean", padding_idx=0)
        self.ctx = nn.Sequential(nn.Linear(2 * emb, emb), nn.ReLU())
        self.opt_head = nn.Sequential(nn.Linear(3 * emb, emb), nn.ReLU(), nn.Linear(emb, 1))
        self.yn_head = nn.Sequential(nn.Linear(2 * emb, emb), nn.ReLU(), nn.Linear(emb, len(YESNO)))
        self.choice_affine = nn.Parameter(torch.tensor([1.0, 0.0]), requires_grad=False)
        self.register_buffer("_dev", torch.zeros(()), persistent=False)

    @property
    def device(self):
        return self._dev.device

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def _hash(self, text: str, L: int) -> list[int]:
        ids = [1 + int(hashlib.md5(w.lower().encode()).hexdigest()[:8], 16) % (self.vocab - 1)
               for w in text.replace("(", " ").replace(")", " ").replace(":", " ").split()]
        return (ids + [0] * L)[:L] if ids else [0] * L

    def encode(self, prompts: Sequence[ArbiterPrompt]) -> TinyBatch:
        torch = _torch()
        from .prompt import resize_uint8

        B, H, W = len(prompts), *self.image_hw
        N = max(1, min(self.max_images, max(len(p.images) for p in prompts)))
        imgs = np.zeros((B, N, 3, H, W), np.float32)
        imask = np.zeros((B, N), bool)
        for b, p in enumerate(prompts):
            for i, im in enumerate(p.images[:N]):
                imgs[b, i] = resize_uint8(im, (H, W)).transpose(2, 0, 1) / 127.5 - 1.0
                imask[b, i] = True
        Kmax = max(p.K for p in prompts)
        st = [self._hash(p.question("choice").state, 48) for p in prompts]
        ot = np.zeros((B, Kmax, 24), np.int64)
        for b, p in enumerate(prompts):
            for k, t in enumerate(p.question("choice").option_texts):
                ot[b, k] = self._hash(t, 24)
        return TinyBatch(torch.from_numpy(imgs), torch.from_numpy(imask), torch.tensor(st),
                         torch.from_numpy(ot), [p.K for p in prompts])

    def forward(self, batch: TinyBatch) -> HeadOutput:
        torch = _torch()
        dev = self.device
        x = batch.images.to(dev)
        B, N = x.shape[:2]
        f = self.cnn(x.flatten(0, 1)).view(B, N, -1) + self.img_pos[:N]
        m = batch.img_mask.to(dev).float().unsqueeze(-1)
        img = (f * m).sum(1) / m.sum(1).clamp(min=1)
        st = self.tok(batch.state_tok.to(dev))
        ctx = self.ctx(torch.cat([img, st], -1))
        Kmax = batch.opt_tok.shape[1]
        ot = self.tok(batch.opt_tok.to(dev).flatten(0, 1)).view(B, Kmax, -1)
        c = ctx.unsqueeze(1).expand(-1, Kmax, -1)
        z = self.opt_head(torch.cat([c, ot, c * ot], -1)).squeeze(-1)
        yn = self.yn_head(torch.cat([ctx, st], -1))
        mask = torch.arange(Kmax, device=dev)[None] < torch.tensor(batch.K, device=dev)[:, None]
        return HeadOutput(choice_logits=z, choice_mask=mask, yesno_logits=yn, choice_affine=None)

    # TinyArbiter is trained fully; "LoRA" save/load = full state dict
    def save_lora(self, out_dir):
        torch = _torch()
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(out_dir) / "tiny.pt")

    def load_lora(self, in_dir):
        torch = _torch()
        self.load_state_dict(torch.load(Path(in_dir) / "tiny.pt", map_location=self.device))

    def enable_gradient_checkpointing(self):
        pass


# ==========================================================================
# The Arbiter
# ==========================================================================
class VLMArbiter:
    """Implements the ``Arbiter`` protocol on top of any head model.

    ``decide`` = build prompt (deterministic, no augmentation) -> one batched
    forward -> per-question temperature -> ArbiterOutput in the INPUT option order.
    """

    def __init__(self, model, prompt_cfg: PromptConfig = PromptConfig(), temps: dict[str, float] | None = None,
                 name: str = "cove_arbiter", amp_dtype: str | None = "bfloat16", cache: bool = True,
                 fast: bool = True, cpu_threads: int | None = None):
        self.model = model
        self.prompt_cfg = prompt_cfg
        self.temps = dict(temps or {})
        self.name = name
        self.amp_dtype = amp_dtype
        self.latencies_ms: list[float] = []
        # exact inference caches: vision features + pixels per image, tokenized text per question.
        # Each tick only the newest instant's images are new; options change at planner refresh (~1 Hz).
        if cache and hasattr(model, "enable_feature_cache"):
            model.enable_feature_cache()
        # torch's default intra-op pool = all cores (128 on the 5090 box); the CPU image preprocessing then
        # jitters badly when other processes load the CPU. Measured: p95 89-94 ms -> 74-76 ms with 8 threads.
        if cpu_threads:
            _torch().set_num_threads(int(cpu_threads))
        # exact fast path (CUDA graphs, batched vision attention): same numbers as eager, ~2x lower latency
        if fast and hasattr(model, "enable_fast") and getattr(model.device, "type", "cpu") == "cuda":
            model.enable_fast()

    def _sync(self):
        torch = _torch()
        dev = self.model.device
        if getattr(dev, "type", "cpu") == "cuda":
            torch.cuda.synchronize(dev)

    def heads(self, prompts: Sequence[ArbiterPrompt]) -> HeadOutput:
        torch = _torch()
        self.model.eval()
        dev = self.model.device
        use_amp = self.amp_dtype is not None and getattr(dev, "type", "cpu") == "cuda"
        with torch.inference_mode(), torch.autocast("cuda", dtype=getattr(torch, self.amp_dtype or "bfloat16"),
                                                    enabled=use_amp):
            t0 = time.perf_counter()
            batch = self.model.encode(prompts)
            st = getattr(self.model, "stage_ms", None)
            if st is not None:
                st["encode"] = st.get("encode", 0.0) + (time.perf_counter() - t0) * 1000.0
            return self.model(batch)

    def decide_batch(self, xs: Sequence[ArbiterInput]) -> list[ArbiterOutput]:
        t0 = time.perf_counter()
        prompts = [build_prompt(x, self.prompt_cfg) for x in xs]
        st = getattr(self.model, "stage_ms", None)
        if st is not None:
            st["build_prompt"] = st.get("build_prompt", 0.0) + (time.perf_counter() - t0) * 1000.0
        head = self.heads(prompts)
        with _torch().inference_mode():
            q, yn = to_probs(head, getattr(self.model, "q_mode", "sigmoid"), self.temps)
            q, yn = q.float().cpu().numpy(), yn.float().cpu().numpy()
        self._sync()
        lat = (time.perf_counter() - t0) * 1000.0
        outs = []
        for b, (x, p) in enumerate(zip(xs, prompts)):
            full = np.zeros(len(x.options), np.float32)
            full[p.perm] = q[b, : p.K]  # options not presented (over max_options) get q = 0
            outs.append(ArbiterOutput(option_ids=[o.id for o in x.options], q=full, on_track=float(yn[b, 0]),
                                      goal_reached=float(yn[b, 1]), no_option=float(yn[b, 2]),
                                      latency_ms=lat / len(xs)))
        self.latencies_ms.append(lat)
        return outs

    def decide(self, x: ArbiterInput) -> ArbiterOutput:
        return self.decide_batch([x])[0]

    def latency_stats(self) -> dict[str, float]:
        a = np.asarray(self.latencies_ms[1:] or self.latencies_ms)
        if a.size == 0:
            return {}
        return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)), "n": int(a.size)}
