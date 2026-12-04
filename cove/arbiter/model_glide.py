"""fastino GLiDE-2B as the Arbiter: zero-shot (its own decision readout) and LoRA fine-tuning.

Same head interface as :class:`cove.arbiter.model_d1.D1Adapter` (``encode`` -> batch, ``forward`` -> HeadOutput,
``add_lora`` / ``save_lora`` / ``load_lora`` / ``merge_lora`` / ``enable_gradient_checkpointing``), so ``train_lora``,
``calibration``, ``offline_eval``, ``VLMArbiter``, ``bench_latency`` and the eval harness take it unchanged.
See docs/GLIDE_NOTES.md.

How GLiDE answers (read in the repo's own ``glide/`` package at ``GLIDE_REVISION``: prompt.py, model.py, images.py)
---------------------------------------------------------------------------------------------------------------
- ONE forward pass PER QUESTION. Prompt = the chat template's user turn ``Context:\\n<state>\\n\\nQuestion:
  <instructions>\\n\\nOptions:\\n(A) key: description\\n...\\n\\nThink it through briefly, then answer with the option
  letter only.``, then the assistant turn with an empty thought and ``Answer: (`` (``Prompter.text``).
- Qwen3.5-2B backbone with NON-causal full-attention layers (every non-pad token), linear-attention layers keep
  their recurrence; left padding; the last position's hidden state goes through a separate 255-way readout
  (``readout.safetensors``); probabilities = softmax(logits[:n_options] / temperature) (decision_config.json:
  temperature 1.0; no other calibration ships).
- ``choice``: n = K options (codes A, B, ...). ``noul``: two options, ("true", Yes text) then ("false", No text);
  P(true) = softmax over the two = sigmoid(z_A - z_B).
- Images: placed before the state text as ``<|vision_start|><|image_pad|> x n<|vision_end|>`` (n = 64 for a 256 px
  frame), features from the vision tower, mrope positions (``mrope_positions``). The RELEASED checkpoint has no vision
  weights; scripts/remote/glide_graft_vision.py builds a directory with Qwen3.5-2B's vision tower grafted in
  ("GLiDE-2B + grafted Qwen3.5-2B vision tower", NOT a vendor configuration). ``vision: false`` = GLiDE as released.

Mapping (ours): per state, 4 prompts = 4 sequences: choice (plain ``choice`` over the K options, criteria
``{name: option card}``, the d1 mapping's names and cards) and on_track, goal_reached, no_option (``noul``, our d3
wording). Logits handed on: choice (B, K) = readout logits[:K] (temperature 1: softmax == GLiDE's probabilities);
yes/no (B, 3) = z_A - z_B (sigmoid == GLiDE's P(true)). Zero-shot: q_mode softmax (native). Fine-tune: the d3/d1
recipe unchanged (q_mode sigmoid with the learnable affine on the choice logits, Brier, temperature refit).

The checkpoint's python package is called, not copied: prompt text (``Prompter``, ``options_for``), image
preprocessing (``image_inputs``), padding, masks and positions (``left_pad``, ``attention_masks``, ``position_ids``,
``mrope_positions``) and the network (``_Network``). We re-implement only the forward glue (to read hidden states,
batch several states, and an fp32 readout option). ``dedup_images`` (each distinct frame through the tower once per
batch) is exact in fp32 but moved P by up to .034 in bf16 on the real weights, so every config keeps it off (frames
encoded per question prompt, as ``Glide._logits``; parity 1e-16).
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .heads import YESNO, HeadOutput, QMode
from .model import LRU, _linearize_patch_embed, image_key
from .model_d1 import D1_CHOICE_SINGLE_INSTRUCTIONS, d1_questions, d1_state, option_names
from .prompt import ArbiterPrompt

GLIDE_REPO = "fastino/GLiDE-2B"
GLIDE_REVISION = "742ba093a930f229c0e01622aa1c421dc9e2b70b"  # main on 2026-12-03 (the source docs/GLIDE_NOTES.md read)
QWEN_VISION_REPO = "Qwen/Qwen3.5-2B"
QWEN_VISION_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"  # grafted vision tower (Apache-2.0)
DEFAULT_MODEL_DIR = "/workspace/models/glide2b_qwen35vis"
# Every linear of the Qwen3.5 text backbone, as d3's recipe: full-attention q/k/v/o (6 layers), Gated-DeltaNet
# in_proj_qkv / in_proj_z / out_proj (18 layers), MLP gate/up/down (24 layers). Not: in_proj_a/in_proj_b (2048 -> 16),
# the conv kernel, norms, embeddings, the 255-way readout, the vision tower (frozen, as d3/d1).
GLIDE_LORA_TARGETS = (r"backbone\.layers\.\d+\.(self_attn|linear_attn|mlp)\."
                      r"(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)")
PICTURES = "The pictures are the robot's head-camera frames, oldest first. "
QUESTION_KEYS = ("choice",) + YESNO
CALIBRATIONS = ("raw", "shipped")


def _torch():
    import torch

    return torch


# ==========================================================================
# Prompt mapping (pure python: unit-tested without the model)
# ==========================================================================
def glide_questions(p: ArbiterPrompt, images: bool = True, include_done_when: bool = True) -> dict[str, dict]:
    """Our four questions in GLiDE's System One JSON (``Glide.decide(questions=...)``), in QUESTION_KEYS order:
    the d1 mapping's plain-choice question (names -> option cards) and the three nouls. Without images the choice
    instructions drop the sentence about the pictures."""
    qs = d1_questions(p, "softmax", include_done_when)
    assert qs["choice"]["instructions"] == D1_CHOICE_SINGLE_INSTRUCTIONS and PICTURES in D1_CHOICE_SINGLE_INSTRUCTIONS
    if not images:
        qs["choice"] = {**qs["choice"], "instructions": D1_CHOICE_SINGLE_INSTRUCTIONS.replace(PICTURES, "")}
    return {k: qs[k] for k in QUESTION_KEYS}


def glide_state(p: ArbiterPrompt, option_list: str = "names") -> str:
    """The d1 state (State block, running option by name, the available options by name)."""
    return d1_state(p, option_names(p.options), option_list)


def glide_request(p: ArbiterPrompt, option_list: str = "names",
                  include_done_when: bool = True) -> tuple[str, dict[str, dict], list[Any]]:
    """(state, questions, images) for one prompt; images are PIL images tagged with a content key (cache)."""
    media = []
    if p.images:
        from PIL import Image

        for im in p.images:
            pil = Image.fromarray(np.ascontiguousarray(im.astype(np.uint8)))
            pil.info["cove_key"] = image_key(im)
            media.append(pil)
    return glide_state(p, option_list), glide_questions(p, bool(media), include_done_when), media


# ==========================================================================
# The checkpoint's python package
# ==========================================================================
def load_glide_package(model_dir: str | Path, name: str = "glide"):
    """Import ``<model_dir>/glide`` (the repo's own package) as ``name``; returns the package module."""
    if name in sys.modules:
        return sys.modules[name]
    init = Path(model_dir) / "glide" / "__init__.py"
    if not init.exists():
        raise FileNotFoundError(f"{init}: not a GLiDE model directory")
    spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[str(init.parent)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class GlideRuntime:
    def __init__(self, package: str = "glide"):
        self.package = package
        self.model = importlib.import_module(f"{package}.model")
        self.prompt = importlib.import_module(f"{package}.prompt")
        self.images = importlib.import_module(f"{package}.images")


# ==========================================================================
# Encoder / batch
# ==========================================================================
@dataclass
class GlideBatch:
    seqs: list[list[int]]  # token ids, one per (prompt, question), sorted by length (the runtime's packing order)
    rows: list[tuple[int, str, int]]  # (prompt index, question key, n options) per sequence
    row_images: list[list[int]]  # per sequence: indices into ``pixels`` (unique images of the batch), in order
    pixels: list  # unique images: (patches [N, D] float16, (t, h, w), n tokens)
    K: list[int]
    n_tokens: int = 0

    @property
    def n_prompts(self) -> int:
        return len(self.K)


class GlideEncoder:
    """ArbiterPrompt -> 4 GLiDE question prompts per state (the runtime's own Prompter and image preprocessing)."""

    readout_mode = "per_question"  # one sequence per question (bench_latency labels rows with it)

    def __init__(self, rt: GlideRuntime, glide, option_list: str = "names", include_done_when: bool = True):
        self.rt, self.glide = rt, glide
        self.option_list, self.include_done_when = option_list, include_done_when
        self.use_cache = False
        self.pixel_cache = LRU(64)

    def _pixels(self, im):
        key = im.info.get("cove_key") if isinstance(getattr(im, "info", None), dict) else None
        if self.use_cache and key is not None:
            hit = self.pixel_cache.get(key)
            if hit is not None:
                return hit
        patch, temporal, merge = self.glide._patch
        out = self.rt.images.image_inputs(self.rt.images.load_image(im), patch=patch, temporal=temporal, merge=merge)
        if self.use_cache and key is not None:
            self.pixel_cache.put(key, out)
        return out

    def encode(self, prompts: Sequence[ArbiterPrompt]) -> GlideBatch:
        P = self.rt.prompt
        texts, rows, row_images, pixels, uid = [], [], [], [], {}
        for i, p in enumerate(prompts):
            state, qs, media = glide_request(p, self.option_list, self.include_done_when)
            idx = []
            if media:
                if not self.glide.vision:
                    raise ValueError("prompts carry images but this GLiDE model has no vision tower (vision: false)")
                for im in media:
                    k = im.info.get("cove_key") or id(im)
                    if k not in uid:
                        uid[k] = len(pixels)
                        pixels.append(self._pixels(im))
                    idx.append(uid[k])
            ntok = [pixels[u][2] for u in idx] or None
            for key, q in qs.items():
                opts = P.options_for(q)
                texts.append(self.glide.prompter.text(state, q, opts, ntok))
                rows.append((i, key, len(opts)))
                row_images.append(idx)
        ids = self.glide.tokenizer(texts, add_special_tokens=False)["input_ids"]
        order = sorted(range(len(ids)), key=lambda r: len(ids[r]))  # Glide._logits sorts by length, then pads
        return GlideBatch(seqs=[ids[r] for r in order], rows=[rows[r] for r in order],
                          row_images=[row_images[r] for r in order], pixels=pixels, K=[p.K for p in prompts],
                          n_tokens=sum(len(x) for x in ids))


# ==========================================================================
# The adapter
# ==========================================================================
def _module_base():
    return _torch().nn.Module


class GlideAdapter(_module_base()):
    """GLiDE-2B (vendor network) with a differentiable decision readout (HeadOutput), LoRA, checkpointing."""

    stage_ms: dict | None = None

    def __init__(self, glide, rt: GlideRuntime, q_mode: QMode = "softmax", calibration_mode: str = "raw",
                 readout_dtype: str = "float32", option_list: str = "names", include_done_when: bool = True,
                 dedup_images: bool = False, linear_patch_embed: bool = True):
        super().__init__()
        torch = _torch()
        if calibration_mode not in CALIBRATIONS:
            raise ValueError(f"calibration_mode must be one of {CALIBRATIONS}")
        self.glide, self.rt = glide, rt
        self.network = glide.network  # _Network: backbone (Qwen3_5TextModel), readout (255 x H), visual or None
        self.encoder = GlideEncoder(rt, glide, option_list, include_done_when)
        self.q_mode: QMode = q_mode
        self.calibration_mode = calibration_mode
        self.readout_dtype = readout_dtype
        self.dedup_images = dedup_images
        self.temperature = float(glide.temperature)
        self.linear_patch_embed = False
        self.choice_affine = torch.nn.Parameter(torch.tensor([1.0, 0.0]))
        self.choice_affine.requires_grad_(q_mode != "softmax")
        self.meta: dict[str, Any] = {"option_list": option_list, "include_done_when": include_done_when,
                                     "readout_dtype": readout_dtype, "vision": bool(glide.vision),
                                     "prompt_format": glide.config.get("prompt_format"),
                                     "attention_mode": glide.config.get("attention_mode"),
                                     "temperature": self.temperature}
        if linear_patch_embed:
            self.linearize_patch_embed()

    def linearize_patch_embed(self) -> int:
        """The vision patch embedding is a Conv3d with kernel == stride; on the 5090 (torch 2.9.1, bf16) it runs
        aten::slow_conv_dilated3d: ~2M tiny kernels, ~7 s per state. Replace it by the equivalent Linear (d3's fix,
        ``model._linearize_patch_embed``). Changes the vendor object too (shared network). Same math; bf16 rounding
        differs from the conv (reported by grad_check_glide)."""
        if self.network.visual is None or self.linear_patch_embed:
            return 0
        n = _linearize_patch_embed(self.network.visual)
        if n == 0:
            raise RuntimeError("no Conv3d patch embedding found to linearize")
        self.linear_patch_embed = True
        self.meta["linear_patch_embed"] = True
        return n

    # ---- head interface ----
    def encode(self, prompts: Sequence[ArbiterPrompt]) -> GlideBatch:
        return self.encoder.encode(prompts)

    @property
    def device(self):
        return self.choice_affine.device

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def enable_feature_cache(self, maxsize: int = 64) -> None:
        """Exact inference cache of the preprocessed patches per frame (the vision tower still runs)."""
        self.encoder.pixel_cache = LRU(maxsize)
        self.encoder.use_cache = True
        self.feature_cache = self.encoder.pixel_cache

    def _mark(self, name: str, t0: float) -> float:
        if self.stage_ms is None:
            return t0
        torch = _torch()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t = time.perf_counter()
        self.stage_ms[name] = self.stage_ms.get(name, 0.0) + (t - t0) * 1000.0
        return t

    def _visual(self, batch: GlideBatch, dev):
        """Image features per sequence, concatenated in sequence order, and the per-image grids in that order.
        dedup: each distinct frame through the (frozen) tower once; else every sequence's frames, as Glide._logits."""
        torch = _torch()
        net = self.network
        grids_rows = [batch.pixels[u][1] for idx in batch.row_images for u in idx]
        if self.dedup_images:
            pv = torch.from_numpy(np.concatenate([p for p, _, _ in batch.pixels])).to(dev)
            g = torch.tensor([gr for _, gr, _ in batch.pixels], device=dev)
            with torch.no_grad():
                v = net.visual(pv, grid_thw=g).pooler_output
            parts = list(torch.split(v, [n for _, _, n in batch.pixels]))
            feats = torch.cat([parts[u] for idx in batch.row_images for u in idx])
        else:
            pv = torch.from_numpy(np.concatenate([batch.pixels[u][0] for idx in batch.row_images for u in idx])).to(dev)
            with torch.no_grad():
                feats = net.visual(pv, grid_thw=torch.tensor(grids_rows, device=dev)).pooler_output
        return feats, torch.tensor(grids_rows)

    def last_hidden(self, batch: GlideBatch):
        """[S, H] final hidden state at every sequence's last position (``_Network.forward`` minus the readout)."""
        torch = _torch()
        from .model import select_gdn_kernels

        M = self.rt.model
        net = self.network
        dev = self.device
        select_gdn_kernels(dev.type == "cuda")
        x, m = M.left_pad(batch.seqs, self.glide.pad_id, dev)
        mask = M.attention_masks(m)
        if batch.pixels and any(batch.row_images):
            feats, grids = self._visual(batch, dev)
            e = net.backbone.embed_tokens(x)
            sel = x == net.image_token_id
            if int(sel.sum()) != feats.shape[0]:
                raise ValueError(f"image tokens {int(sel.sum())} != image features {feats.shape[0]}")
            e = e.masked_scatter(sel[..., None], feats.to(e.dtype))
            pos = M.mrope_positions(x, m, grids, net.image_token_id, net.merge)
            h = net.backbone(inputs_embeds=e, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
        else:
            h = net.backbone(input_ids=x, attention_mask=mask, position_ids=M.position_ids(m),
                             use_cache=False).last_hidden_state
        return h[:, -1]

    def decision_logits(self, batch: GlideBatch):
        """[S, 255] readout logits, float32."""
        torch = _torch()
        h = self.last_hidden(batch)
        w = self.network.readout.weight
        with torch.autocast(device_type=h.device.type, enabled=False):
            if self.readout_dtype == "float32":
                return h.float() @ w.float().T
            return self.network.readout(h.to(w.dtype)).float()  # exactly Glide: bf16 readout, then .float()

    def forward(self, batch: GlideBatch) -> HeadOutput:
        torch = _torch()
        t0 = time.perf_counter()
        z = self.decision_logits(batch)
        t0 = self._mark("forward", t0)
        dev = z.device
        B, Kmax = batch.n_prompts, max(batch.K)
        c_rows, c_i, y_rows, y_i, y_q = [], [], [], [], []
        for s, (i, key, n) in enumerate(batch.rows):
            if key == "choice":
                if n != batch.K[i]:
                    raise RuntimeError(f"choice prompt {i}: {n} options for K={batch.K[i]}")
                c_rows.append(s)
                c_i.append(i)
            else:
                y_rows.append(s)
                y_i.append(i)
                y_q.append(YESNO.index(key))
        L = lambda v: torch.tensor(v, dtype=torch.long, device=dev)  # noqa: E731
        choice = torch.zeros(B, Kmax, device=dev)
        choice = choice.index_put((L(c_i),), z[L(c_rows), :Kmax]) if c_rows else choice
        yesno = torch.zeros(B, len(YESNO), device=dev)
        if y_rows:
            yz = z[L(y_rows)]
            yesno = yesno.index_put((L(y_i), L(y_q)), yz[:, 0] - yz[:, 1])  # option A = "true"
        if self.calibration_mode == "shipped":  # decision_config temperature (1.0 for GLiDE-2B: identity)
            choice, yesno = choice / self.temperature, yesno / self.temperature
        mask = torch.arange(Kmax, device=dev)[None] < L(batch.K)[:, None]
        self._mark("readout", t0)
        return HeadOutput(choice_logits=choice, choice_mask=mask, yesno_logits=yesno,
                          choice_affine=self.choice_affine if self.q_mode != "softmax" else None)

    # ---- LoRA ----
    def add_lora(self, r: int = 16, alpha: int = 32, dropout: float = 0.05,
                 target_modules: str | Sequence[str] = GLIDE_LORA_TARGETS):
        from peft import LoraConfig, inject_adapter_in_model

        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=target_modules, bias="none")
        for p in self.network.parameters():
            p.requires_grad_(False)
        inject_adapter_in_model(cfg, self.network)
        n = sum(1 for name, _ in self.network.named_parameters() if "lora_A" in name)
        if n == 0:
            raise RuntimeError(f"LoRA target_modules {target_modules!r} matched no module")
        self._lora_cfg = dict(r=r, alpha=alpha, dropout=dropout, target_modules=target_modules)
        self.n_lora_modules = n
        self.n_lora_params = sum(p.numel() for name, p in self.network.named_parameters() if "lora_" in name)
        return self

    def lora_state_dict(self) -> dict[str, Any]:
        from peft import get_peft_model_state_dict

        sd = {k: v.detach().cpu() for k, v in get_peft_model_state_dict(self.network).items()}
        sd["__choice_affine__"] = self.choice_affine.detach().cpu()
        return sd

    def save_lora(self, out_dir: str | Path) -> None:
        from safetensors.torch import save_file

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_file(self.lora_state_dict(), str(out / "adapter.safetensors"))
        (out / "adapter_config.json").write_text(json.dumps(
            {"kind": "glide", **getattr(self, "_lora_cfg", {}), "q_mode": self.q_mode, "readout_mode": "per_question",
             "repo": GLIDE_REPO, "revision": GLIDE_REVISION, "model_dir": getattr(self, "model_dir", None),
             "vision_from": f"{QWEN_VISION_REPO}@{QWEN_VISION_REVISION}" if self.meta["vision"] else None,
             **self.meta}, indent=2))

    def load_lora(self, in_dir: str | Path) -> None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        d = Path(in_dir)
        meta = json.loads((d / "adapter_config.json").read_text())
        if meta.get("kind") != "glide":
            raise ValueError(f"{d}: not a GLiDE adapter (kind={meta.get('kind')!r})")
        if self.calibration_mode != "raw":
            raise ValueError("a fine-tuned GLiDE reads raw logits (its own temperatures.json): calibration_mode='raw'")
        for k in ("option_list", "include_done_when", "vision"):  # linear_patch_embed: same math, not checked
            if meta.get(k) != self.meta.get(k):
                raise ValueError(f"{d}: trained with {k}={meta.get(k)!r}, this model uses {self.meta.get(k)!r}")
        if not hasattr(self, "_lora_cfg"):
            self.add_lora(r=meta["r"], alpha=meta["alpha"], dropout=meta["dropout"],
                          target_modules=meta["target_modules"])
        sd = load_file(str(d / "adapter.safetensors"))
        aff = sd.pop("__choice_affine__", None)
        res = set_peft_model_state_dict(self.network, sd)
        unexpected = getattr(res, "unexpected_keys", None)
        if unexpected:
            raise RuntimeError(f"{d}: unexpected adapter keys {unexpected[:5]}")
        if aff is not None:
            with _torch().no_grad():
                self.choice_affine.copy_(aff)
        self.q_mode = meta.get("q_mode", self.q_mode)
        self.choice_affine.requires_grad_(self.q_mode != "softmax")

    def enable_gradient_checkpointing(self) -> None:
        self.network.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def merge_lora(self) -> int:
        """Inference only: fold the LoRA deltas into the base weights. Irreversible for this instance."""
        from peft.tuners.lora import LoraLayer

        n = 0
        for mod in self.network.modules():
            if isinstance(mod, LoraLayer) and not getattr(mod, "merged", False):
                mod.merge()
                n += 1
        return n

    # ---- loading ----
    @classmethod
    def from_pretrained(cls, model_dir: str | None = None, *, vision: bool = True, lora_dir: str | None = None,
                        device: str = "cuda:0", q_mode: QMode | None = None, calibration_mode: str = "raw",
                        readout_dtype: str = "float32", option_list: str = "names", include_done_when: bool = True,
                        dedup_images: bool = False, linear_patch_embed: bool = True) -> "GlideAdapter":
        """REMOTE ONLY (RTX 5090): the vendor loader ``Glide.from_pretrained`` on ``model_dir`` (see
        scripts/remote/glide_graft_vision.py). vision=False ignores the grafted tower (GLiDE as released)."""
        model_dir = model_dir or os.environ.get("GLIDE_MODEL_DIR", DEFAULT_MODEL_DIR)
        pkg = load_glide_package(model_dir)
        rt = GlideRuntime(pkg.__name__)
        g = rt.model.Glide.from_pretrained(model_dir, device=device, vision=vision)
        if vision and not g.vision:
            raise RuntimeError(f"{model_dir}: no vision tower loaded (run scripts/remote/glide_graft_vision.py)")
        m = cls(g, rt, q_mode=q_mode or ("sigmoid" if lora_dir else "softmax"), calibration_mode=calibration_mode,
                readout_dtype=readout_dtype, option_list=option_list, include_done_when=include_done_when,
                dedup_images=dedup_images, linear_patch_embed=linear_patch_embed)
        m.model_dir = str(model_dir)
        m.repo, m.revision = GLIDE_REPO, GLIDE_REVISION
        if lora_dir is not None:
            m.load_lora(lora_dir)
        return m.to(device)


def glide_from_config(cfg: dict, lora_dir: str | None = None, **over) -> GlideAdapter:
    """GlideAdapter from an arbiter yaml's ``model`` / ``prompt`` sections (``model.kind: glide``)."""
    m = dict(cfg.get("model", {}))
    m.update(over)
    return GlideAdapter.from_pretrained(
        m.get("path"), vision=bool(m.get("vision", True)), lora_dir=lora_dir, device=m.get("device", "cuda:0"),
        q_mode=m.get("q_mode"), calibration_mode=m.get("calibration", "raw"),
        readout_dtype=m.get("readout_dtype", "float32"), option_list=m.get("option_list", "names"),
        include_done_when=bool(cfg.get("prompt", {}).get("include_done_when", True)),
        dedup_images=bool(m.get("dedup_images", False)),
        linear_patch_embed=bool(m.get("linear_patch_embed", True)))


# ==========================================================================
# Tiny random Qwen3.5 stand-in (CPU tests; needs the GLiDE SOURCE files + tokenizer, never weights)
# ==========================================================================
def tiny_glide_adapter(src_dir: str | Path, seed: int = 0, q_mode: QMode = "softmax", vision: bool = True,
                       hidden: int = 32, calibration_mode: str = "raw", readout_dtype: str = "float32",
                       dedup_images: bool = False, linear_patch_embed: bool = True) -> GlideAdapter:
    """A randomly initialised 4-layer Qwen3.5 (3 linear + 1 full attention, optional 1-block vision tower) inside
    the checkpoint's own ``_Network`` / ``Glide`` classes, for CPU tests of the layout, the readout, parity with
    ``Glide.decide`` and gradient flow. ``src_dir`` holds the repo's ``glide/`` package, decision_config.json,
    tokenizer.json, tokenizer_config.json, chat_template.jinja (scripts/glide_fetch_src.sh)."""
    torch = _torch()
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

    pkg = load_glide_package(src_dir)
    rt = GlideRuntime(pkg.__name__)
    tok = AutoTokenizer.from_pretrained(str(src_dir))
    config = json.loads((Path(src_dir) / "decision_config.json").read_text())
    rt.model._check_codes(tok, config)
    image_token = tok.convert_tokens_to_ids("<|image_pad|>")
    cfg = Qwen3_5Config(
        text_config=dict(vocab_size=len(tok), hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=4,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                         layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                         linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                         linear_value_head_dim=8, linear_conv_kernel_dim=4, full_attention_interval=4,
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1],
                                          "mrope_interleaved": True, "partial_rotary_factor": 0.5},
                         tie_word_embeddings=True, pad_token_id=tok.pad_token_id),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=hidden,
                           patch_size=16, spatial_merge_size=2, temporal_patch_size=2, in_channels=3,
                           num_position_embeddings=64, deepstack_visual_indexes=[]),
        image_token_id=image_token, tie_word_embeddings=True)
    text_config = cfg.text_config
    text_config._attn_implementation = "sdpa"
    vc = None
    if vision:
        vc = cfg.vision_config
        vc._attn_implementation = "sdpa"
        vc.image_token_id = image_token
    torch.manual_seed(seed)
    net = rt.model._Network(text_config, vc).float().eval().requires_grad_(False)
    with torch.no_grad():
        net.readout.weight.normal_(0, 0.5)
    g = rt.model.Glide(net, tok, config, device="cpu")
    return GlideAdapter(g, rt, q_mode=q_mode, calibration_mode=calibration_mode, readout_dtype=readout_dtype,
                        dedup_images=dedup_images, linear_patch_embed=linear_patch_embed)
