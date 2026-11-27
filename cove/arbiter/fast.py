"""Inference fast path for the d3-mini Arbiter (CUDA only; numerically the same model).

Measured on the 5090 (docs/D3_MINI_NOTES.md): one decide() was launch/CPU-bound, not FLOP-bound, in the
packed mode (~63 ms of GPU kernels inside ~100 ms wall), and the HF vision tower syncs the host in every one
of its 24 blocks (SDPA path: ``lengths.tolist()`` + a Python loop over images). Two pieces:

- :class:`FastVision`: the vision tower for n images of the SAME grid (always true here: every image is
  resized to ``image_hw``). Per-image attention is one batched SDPA over ``(n, heads, tokens, dim)`` instead of a
  split loop, the grid-only tensors (interpolated position embeddings, rotary, ...) are computed once per grid,
  and the whole patch-embed -> blocks -> merger runs as one CUDA graph per ``(n, grid)``.
- :class:`GraphedText`: the 32 decoder layers + final norm as one CUDA graph per input shape signature
  ``(rows, length, padded?)``. In streaming the shape is identical tick to tick (same options, same N).

Both fall back to eager (and remember the failure) if a capture fails. Graphs are only used without autograd.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _torch():
    import torch

    return torch


class _GraphCache:
    """LRU of captured CUDA graphs keyed by shape signature."""

    def __init__(self, maxsize: int = 6):
        from collections import OrderedDict

        self.d: "OrderedDict[Any, Any]" = OrderedDict()
        self.maxsize = maxsize
        self.failed: set = set()

    def get(self, k):
        v = self.d.get(k)
        if v is not None:
            self.d.move_to_end(k)
        return v

    def put(self, k, v):
        self.d[k] = v
        while len(self.d) > self.maxsize:
            self.d.popitem(last=False)


def _capture(fn, static_inputs: dict, warmup: int = 2):
    """Capture ``fn(**static_inputs)`` into a CUDA graph. Returns (graph, static_output)."""
    torch = _torch()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):  # triton autotune / lazy init outside the capture
            fn(**static_inputs)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn(**static_inputs)
    return g, out


# ==========================================================================
class FastVision:
    def __init__(self, visual, use_graph: bool = True, max_graphs: int = 6):
        self.v = visual
        self.use_graph = use_graph
        self.graphs = _GraphCache(max_graphs)
        self.pre: dict = {}  # (n, grid) -> grid-only tensors

    def _precompute(self, n: int, grid_cpu, dev):
        torch = _torch()
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m

        key = (n, tuple(int(x) for x in grid_cpu[0]))
        if key in self.pre:
            return self.pre[key]
        v = self.v
        grid = grid_cpu.to(dev)
        idx, w = m.get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=v.num_grid_per_side, mode=v.interpolation_mode,
            align_corners=v.interpolation_align_corners, spatial_merge_size=v.config.spatial_merge_size, kwargs={})
        pos_ids = m.get_vision_position_ids(grid, v.spatial_merge_size, kwargs={})
        dtype = v.patch_embed.proj.weight.dtype
        with torch.no_grad():
            pos_embeds = (v.pos_embed(idx) * w[:, :, None]).sum(1).to(dtype)
            dummy = torch.zeros(1, device=dev, dtype=dtype)
            cos, sin = v.rotary_pos_emb(dummy, pos_ids)
        self.pre[key] = (pos_embeds, cos, sin)
        return self.pre[key]

    def _body(self, pv, pos_embeds, cos, sin, n: int):
        torch = _torch()
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m

        v = self.v
        x = v.patch_embed(pv) + pos_embeds
        S = x.shape[0]
        s = S // n
        for blk in v.blocks:
            a = blk.attn
            h = blk.norm1(x)
            q, k, val = a.qkv(h).reshape(S, 3, a.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
            q, k = m.apply_rotary_pos_emb_vision(q, k, cos, sin)
            # (S, H, D) -> (n, H, s, D): attention within each image only (== the cu_seqlens split)
            q, k, val = (t.reshape(n, s, a.num_heads, -1).transpose(1, 2) for t in (q, k, val))
            o = torch.nn.functional.scaled_dot_product_attention(q, k, val, scale=a.scaling)
            o = o.transpose(1, 2).reshape(S, -1)
            x = x + a.proj(o)
            x = x + blk.mlp(blk.norm2(x))
        return v.merger(x)

    def __call__(self, pv, grid_cpu) -> list:
        """pv: (patches, D) on device; grid_cpu: (n, 3) CPU long. Returns per-image merged features (cloned)."""
        torch = _torch()
        n = int(grid_cpu.shape[0])
        if n == 0:
            return []
        if not bool((grid_cpu == grid_cpu[0]).all()) or int(grid_cpu[0, 0]) != 1:
            out = self.v(pv, grid_thw=grid_cpu.to(pv.device), return_dict=True).pooler_output
            sizes = (grid_cpu.prod(-1) // self.v.spatial_merge_size**2).tolist()
            return list(torch.split(out, sizes))
        pv = pv.to(self.v.patch_embed.proj.weight.dtype)
        pos, cos, sin = self._precompute(n, grid_cpu, pv.device)
        key = (n, tuple(int(x) for x in grid_cpu[0]), tuple(pv.shape))
        if self.use_graph and key not in self.graphs.failed:
            ent = self.graphs.get(key)
            if ent is None:
                try:
                    static = {"pv": pv.clone()}
                    g, out = _capture(lambda pv: self._body(pv, pos, cos, sin, n), static)
                    ent = (g, static, out)
                    self.graphs.put(key, ent)
                except Exception as e:  # noqa: BLE001
                    print(f"[fast] vision graph capture failed for {key}: {e!r}; eager")
                    self.graphs.failed.add(key)
                    torch.cuda.synchronize()
            if ent is not None:
                g, static, out = ent
                static["pv"].copy_(pv)
                g.replay()
                return [t.clone() for t in out.chunk(n)]
        out = self._body(pv, pos, cos, sin, n)
        return list(out.chunk(n))


# ==========================================================================
class GraphedText:
    """CUDA-graphed noncausal text stack (same math as ReadoutVLM.hidden_states' layer loop)."""

    def __init__(self, lm, max_graphs: int = 6):
        self.lm = lm
        self.graphs = _GraphCache(max_graphs)

    def _body(self, embeds, cos, sin, keys, scan, text_positions):
        lm = self.lm
        depth = lm.config.num_hidden_layers
        hidden = embeds
        for layer, kind in zip(lm.layers[:depth], lm.config.layer_types[:depth]):
            hidden = layer(hidden, position_embeddings=(cos, sin),
                           attention_mask=keys if kind == "full_attention" else scan,
                           position_ids=text_positions, past_key_values=None, use_cache=False)
        return lm.norm(hidden)

    def __call__(self, embeds, rope, keys, scan, text_positions):
        torch = _torch()
        cos, sin = rope
        key = (tuple(embeds.shape), scan is None, text_positions is None, embeds.dtype, cos.dtype)
        if key in self.graphs.failed:
            return self._body(embeds, cos, sin, keys, scan, text_positions)
        ent = self.graphs.get(key)
        if ent is None:
            static = {"embeds": embeds.clone(), "cos": cos.clone(), "sin": sin.clone(), "keys": keys.clone(),
                      "scan": None if scan is None else scan.clone(),
                      "text_positions": None if text_positions is None else text_positions.clone()}
            try:
                g, out = _capture(self._body, static)
            except Exception as e:  # noqa: BLE001
                print(f"[fast] text graph capture failed for {key}: {e!r}; eager")
                self.graphs.failed.add(key)
                torch.cuda.synchronize()
                return self._body(embeds, cos, sin, keys, scan, text_positions)
            ent = (g, static, out)
            self.graphs.put(key, ent)
        g, static, out = ent
        static["embeds"].copy_(embeds)
        static["cos"].copy_(cos)
        static["sin"].copy_(sin)
        static["keys"].copy_(keys)
        if scan is not None:
            static["scan"].copy_(scan)
        if text_positions is not None:
            static["text_positions"].copy_(text_positions)
        g.replay()
        return out  # static buffer: consumed (row gather) before the next replay
