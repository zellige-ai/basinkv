"""BasinKV Active Host-RAM KV Offload Bridge for SubQuad-Inkling-2-Mini-4M (vLLM V1).

Composes BasinKV's compressed pinned host-RAM KV slabs (`int8` / `wht_int4` / `none`) and
bounded per-head GPU CLOCK working sets underneath `subq_s2_plugin` with zero vLLM fork:

  1. Zero-fork vLLM HBM cap (`install_inkling2_global_swa_kv_hook`):
     Hooks `Inkling2Attention.get_kv_cache_config` and `Inkling2AttentionPassCache.get_kv_cache_config`
     for the 8 global visits (`[5, 11, 17, 23, 29, 35, 41, 47]`) to use `SlidingWindowManager`
     with a bounded local GPU window (default `2,048 >= rel_extent=1,024`) instead of
     `FullAttentionManager`. At 4M tokens this shrinks vLLM's global GPU KV allocation from
     ~122 GiB BF16 down to <0.5 GiB while keeping upstream `attention_prologue` + near-band
     `rel_attention`/`FA4` 100% native.
  2. Lazy chunked pinned host-RAM KV slabs (`BasinSubQHostKVSlab`):
     Immediately after `attention_prologue` writes `[q_start_pos, seq_len)` into vLLM's bounded
     GPU window, streams that chunk into lazy pinned host-RAM chunks (`int8`: ~62.9 GiB @ 4M,
     `wht_int4`: ~32.4 GiB @ 4M, `none`: ~122.1 GiB @ 4M). Exposes `HostKVSliceView` matching
     `CausalStreamingSubQIndex`'s `full_k[0, :, t0:t1, :]` contract for online indexing and
     calibrated Barnes-Hut `C1v` without ever reading evicted GPU blocks.
  3. Bounded per-head GPU CLOCK working set (`BasinSubQClockCache`):
     Keeps a fixed GPU hot slab `[H_kv, W_pages, page_size, D]` per `(req_id, visit_idx)`
     (default `W_pages=2048` = 32,768 tokens/head = 128 MiB/visit = 1.0 GiB across all 8 visits).
     Each head's `K_pages <= 256` far-field pages routed by `subq_s2_plugin` are served from GPU
     on CLOCK hits (0 PCIe traffic) and dequantized from pinned host RAM on misses only, with
     automatic query-block splitting whenever a prefill chunk's union of selected pages exceeds
     `W_pages`.

Pairs with `ZelligeAI/SubQuad-Inkling-2-Mini-4M`
(https://huggingface.co/ZelligeAI/SubQuad-Inkling-2-Mini-4M,
https://zellige.ai/research/subquad-4m).
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn

from oasiskv.wht_int4_kv import (
    dequantize_wht_int4_per_token,
    make_wht_kv_signs,
    quantize_wht_int4_per_token,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

INKLING2_GLOBAL_VISITS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)
INKLING2_REL_EXTENT = 1024
DEFAULT_PAGE_SIZE = 16
DEFAULT_GPU_LOCAL_WINDOW = 2048
DEFAULT_HOT_PAGES_PER_HEAD = 2048  # 32,768 tokens/head -> 128 MiB/visit (1.0 GiB across 8 visits)
DEFAULT_HOST_CHUNK_PAGES = 1024    # 16,384 tokens/chunk allocated lazily


def _validate_int(val: Any, name: str, *, min_val: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be an int >= {min_val}, got {val!r}")
    return int(val)


def _online_lse_merge(
    o1: torch.Tensor,
    l1: torch.Tensor,
    o2: torch.Tensor,
    l2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable log-sum-exp merge of two `(out [..., D], lse [...])` fp32 branches."""
    m = torch.maximum(l1, l2)
    has1 = torch.isfinite(l1)
    has2 = torch.isfinite(l2)
    has_any = has1 | has2
    safe_m = torch.where(has_any, m, torch.zeros_like(m))
    w1 = torch.where(has1, torch.exp(torch.where(has1, l1 - safe_m, torch.zeros_like(l1))), torch.zeros_like(l1))
    w2 = torch.where(has2, torch.exp(torch.where(has2, l2 - safe_m, torch.zeros_like(l2))), torch.zeros_like(l2))
    denom = (w1 + w2).clamp(min=1e-30)
    out = (o1 * w1.unsqueeze(-1) + o2 * w2.unsqueeze(-1)) / denom.unsqueeze(-1)
    out = torch.where(has_any.unsqueeze(-1), out, torch.zeros_like(out))
    lse = torch.where(has_any, safe_m + torch.log(denom), torch.full_like(m, float("-inf")))
    return out, lse


def _is_stream_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    fn = getattr(torch.cuda, "is_current_stream_capturing", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _gather_paged_kv_range(
    cache: torch.Tensor,        # [num_blocks, block_size, H_kv, D]
    block_table: torch.Tensor,  # [max_blocks]
    start_tok: int,
    end_tok: int,
    *,
    reject_null_block: bool = False,
) -> torch.Tensor:
    """Gather logical span `[start_tok, end_tok)` as `[H_kv, end_tok - start_tok, D]`."""
    num_blocks, block_size, H_kv, D = (int(x) for x in cache.shape)
    if start_tok < 0 or end_tok < start_tok:
        raise ValueError(f"Invalid logical token slice [{start_tok}, {end_tok})")
    if start_tok == end_tok:
        return torch.empty((H_kv, 0, D), device=cache.device, dtype=cache.dtype)
    needed_blocks = (end_tok + block_size - 1) // block_size
    if int(block_table.shape[0]) < needed_blocks:
        raise ValueError(
            f"block_table length {int(block_table.shape[0])} < needed {needed_blocks} for end_tok={end_tok}"
        )
    bt = block_table.to(device=cache.device, dtype=torch.int64)
    b0 = start_tok // block_size
    b1 = needed_blocks
    used = bt[b0:b1]
    min_b = int(used.min().item())
    max_b = int(used.max().item())
    min_valid_b = 1 if reject_null_block else 0
    if min_b < min_valid_b or max_b >= num_blocks:
        raise ValueError(
            f"Out-of-bounds physical block IDs in [{b0}, {b1}): min={min_b}, max={max_b}, "
            f"expected [{min_valid_b}, {num_blocks})"
        )
    if start_tok % block_size == 0 and end_tok % block_size == 0:
        return cache.index_select(0, used).reshape(-1, H_kv, D).transpose(0, 1).contiguous()
    toks = torch.arange(start_tok, end_tok, device=cache.device, dtype=torch.int64)
    phys_b = bt[toks // block_size]
    offs = toks % block_size
    return cache[phys_b, offs].transpose(0, 1).contiguous()


# ---------------------------------------------------------------------------
# Configuration & 4M memory footprint model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BasinSubQOffloadConfig:
    """Validated active host-KV offload configuration for SubQuad-Inkling-2-Mini."""

    pcie_quant: str = "int8"  # "int8" | "wht_int4" | "none"
    page_size: int = DEFAULT_PAGE_SIZE
    gpu_local_window: int = DEFAULT_GPU_LOCAL_WINDOW
    hot_pages_per_head: int = DEFAULT_HOT_PAGES_PER_HEAD
    host_chunk_pages: int = DEFAULT_HOST_CHUNK_PAGES
    rel_extent: int = INKLING2_REL_EXTENT
    pin_host_memory: bool = True
    use_triton: bool = True
    max_active_requests: int = 8
    reject_null_block_in_live_span: bool = True

    def __post_init__(self) -> None:
        if self.pcie_quant not in ("int8", "wht_int4", "none"):
            raise ValueError(f"Unsupported pcie_quant={self.pcie_quant!r}; expected 'int8', 'wht_int4', or 'none'")
        _validate_int(self.page_size, "page_size", min_val=1)
        _validate_int(self.gpu_local_window, "gpu_local_window", min_val=1)
        _validate_int(self.hot_pages_per_head, "hot_pages_per_head", min_val=1)
        _validate_int(self.host_chunk_pages, "host_chunk_pages", min_val=1)
        _validate_int(self.rel_extent, "rel_extent", min_val=1)
        _validate_int(self.max_active_requests, "max_active_requests", min_val=1)
        if self.gpu_local_window < self.rel_extent:
            raise ValueError(
                f"gpu_local_window ({self.gpu_local_window}) must be >= rel_extent ({self.rel_extent}) "
                "so near-band relative-bias attention stays 100% resident on GPU."
            )


def estimate_subq_offload_memory(
    *,
    seq_len: int = 4_000_000,
    num_global_visits: int = 8,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    page_size: int = DEFAULT_PAGE_SIZE,
    pcie_quant: str = "int8",
    gpu_local_window: int = DEFAULT_GPU_LOCAL_WINDOW,
    hot_pages_per_head: int = DEFAULT_HOT_PAGES_PER_HEAD,
    weights_gib: float = 18.24,
    subq_index_gib: float | None = None,
    swa_and_sconv_gib: float = 0.50,
    num_active_reqs: int = 1,
) -> dict[str, float]:
    """Compute exact GPU HBM and host DDR5 RAM budgets (GiB) at `seq_len` tokens."""
    if pcie_quant not in ("int8", "wht_int4", "none"):
        raise ValueError(f"Unsupported pcie_quant={pcie_quant!r}")
    gib = float(1024**3)
    # Per-token per-visit per-head bytes for (K + V):
    if pcie_quant == "none":
        bytes_per_hv_tok = 2 * head_dim * 2  # BF16 K + V
    elif pcie_quant == "int8":
        bytes_per_hv_tok = 2 * (head_dim + 4)  # INT8 K + V + FP32 scale each
    else:
        bytes_per_hv_tok = 2 * (head_dim // 2 + 4)  # WHT-INT4 K + V + FP32 scale each

    n_pages = (int(seq_len) + page_size - 1) // page_size
    padded_toks = n_pages * page_size
    eff_index_gib = (
        float(subq_index_gib) if subq_index_gib is not None else 5.84 * (float(seq_len) / 4_000_000.0)
    )
    host_kv_bytes = num_active_reqs * num_global_visits * num_kv_heads * padded_toks * bytes_per_hv_tok
    baseline_gpu_kv_bytes = num_active_reqs * num_global_visits * num_kv_heads * padded_toks * (2 * head_dim * 2)
    gpu_local_kv_bytes = num_active_reqs * num_global_visits * num_kv_heads * gpu_local_window * (2 * head_dim * 2)
    gpu_clock_hot_bytes = (
        num_active_reqs * num_global_visits * num_kv_heads * (hot_pages_per_head * page_size) * (2 * head_dim * 2)
    )
    gpu_total_gib = (
        weights_gib
        + eff_index_gib * num_active_reqs
        + swa_and_sconv_gib * num_active_reqs
        + (gpu_local_kv_bytes + gpu_clock_hot_bytes) / gib
    )
    return {
        "seq_len": float(seq_len),
        "baseline_global_kv_gpu_gib": round(baseline_gpu_kv_bytes / gib, 3),
        "offloaded_host_kv_gib": round(host_kv_bytes / gib, 3),
        "gpu_local_window_kv_gib": round(gpu_local_kv_bytes / gib, 3),
        "gpu_clock_hot_kv_gib": round(gpu_clock_hot_bytes / gib, 3),
        "gpu_subq_index_est_gib": round(eff_index_gib * num_active_reqs, 3),
        "gpu_total_est_gib": round(gpu_total_gib, 3),
        "gpu_kv_reduction_x": round(
            baseline_gpu_kv_bytes / max(1, gpu_local_kv_bytes + gpu_clock_hot_bytes), 2
        ),
    }


# ---------------------------------------------------------------------------
# Lazy chunked pinned host-RAM KV slab (`int8` / `wht_int4` / `none`)
# ---------------------------------------------------------------------------


@dataclass
class _HostKVChunk:
    k_data: torch.Tensor
    v_data: torch.Tensor
    k_scale: torch.Tensor | None = None
    v_scale: torch.Tensor | None = None

    def nbytes(self) -> int:
        total = self.k_data.numel() * self.k_data.element_size() + self.v_data.numel() * self.v_data.element_size()
        if self.k_scale is not None:
            total += self.k_scale.numel() * self.k_scale.element_size()
        if self.v_scale is not None:
            total += self.v_scale.numel() * self.v_scale.element_size()
        return int(total)


class BasinSubQHostKVSlab:
    """Lazy chunked host-RAM KV pool for one `(req_id, visit_idx)` global attention layer.

    Layout per chunk:
      - `pcie_quant == "none"`:     `k_data, v_data` `[H_kv, chunk_pages, page_size, D]` in `kv_dtype`
      - `pcie_quant == "int8"`:     `k_data, v_data` `[H_kv, chunk_pages, page_size, D]` `int8`,
                                    `k_scale, v_scale` `[H_kv, chunk_pages, page_size]` `float32`
      - `pcie_quant == "wht_int4"`: `k_data, v_data` `[H_kv, chunk_pages, page_size, D // 2]` `uint8`,
                                    `k_scale, v_scale` `[H_kv, chunk_pages, page_size]` `float32`
    """

    def __init__(
        self,
        *,
        num_kv_heads: int,
        head_dim: int,
        page_size: int = DEFAULT_PAGE_SIZE,
        chunk_pages: int = DEFAULT_HOST_CHUNK_PAGES,
        pcie_quant: str = "int8",
        kv_dtype: torch.dtype = torch.bfloat16,
        pin_memory: bool = True,
    ) -> None:
        if pcie_quant not in ("int8", "wht_int4", "none"):
            raise ValueError(f"Unsupported pcie_quant={pcie_quant!r}")
        if pcie_quant == "wht_int4" and (head_dim % 2 != 0 or head_dim <= 0):
            raise ValueError(f"wht_int4 requires positive even head_dim, got {head_dim}")
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)
        self.chunk_pages = int(chunk_pages)
        self.chunk_tokens = self.chunk_pages * self.page_size
        self.pcie_quant = str(pcie_quant)
        self.kv_dtype = kv_dtype
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self._chunks: list[_HostKVChunk] = []
        self.filled_tokens: int = 0
        self._wht_signs_by_dev: dict[str, torch.Tensor] = {}
        # Double-buffered reusable pinned host staging slots for zero-loop batched H2D fetches.
        self._stage_slots: list[dict[str, Any] | None] = [None, None]
        self._stage_events: list[Any] = [None, None]
        self._stage_cursor: int = 0

    def _get_wht_signs(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        s = self._wht_signs_by_dev.get(key)
        if s is None:
            s = make_wht_kv_signs(self.head_dim, device=device)
            self._wht_signs_by_dev[key] = s
        return s

    def _alloc_chunk(self) -> _HostKVChunk:
        H, CP, PS, D = self.num_kv_heads, self.chunk_pages, self.page_size, self.head_dim
        pm = self.pin_memory
        if self.pcie_quant == "none":
            return _HostKVChunk(
                k_data=torch.zeros((H, CP, PS, D), dtype=self.kv_dtype, pin_memory=pm),
                v_data=torch.zeros((H, CP, PS, D), dtype=self.kv_dtype, pin_memory=pm),
            )
        if self.pcie_quant == "int8":
            return _HostKVChunk(
                k_data=torch.zeros((H, CP, PS, D), dtype=torch.int8, pin_memory=pm),
                v_data=torch.zeros((H, CP, PS, D), dtype=torch.int8, pin_memory=pm),
                k_scale=torch.ones((H, CP, PS), dtype=torch.float32, pin_memory=pm),
                v_scale=torch.ones((H, CP, PS), dtype=torch.float32, pin_memory=pm),
            )
        return _HostKVChunk(
            k_data=torch.zeros((H, CP, PS, D // 2), dtype=torch.uint8, pin_memory=pm),
            v_data=torch.zeros((H, CP, PS, D // 2), dtype=torch.uint8, pin_memory=pm),
            k_scale=torch.ones((H, CP, PS), dtype=torch.float32, pin_memory=pm),
            v_scale=torch.ones((H, CP, PS), dtype=torch.float32, pin_memory=pm),
        )

    def _ensure_capacity_tokens(self, end_tok: int) -> None:
        if end_tok <= 0:
            return
        needed_chunks = (end_tok + self.chunk_tokens - 1) // self.chunk_tokens
        while len(self._chunks) < needed_chunks:
            self._chunks.append(self._alloc_chunk())

    def host_bytes(self) -> int:
        chunk_bytes = sum(c.nbytes() for c in self._chunks)
        stage_bytes = 0
        for buf in self._stage_slots:
            if buf is None:
                continue
            for key in ("k", "v", "ks", "vs"):
                t = buf.get(key)
                if isinstance(t, torch.Tensor):
                    stage_bytes += t.numel() * t.element_size()
        return int(chunk_bytes + stage_bytes)

    def reset(self) -> None:
        for ev in self._stage_events:
            if ev is not None:
                ev.synchronize()
        self._stage_events = [None, None]
        self._stage_slots = [None, None]
        self._stage_cursor = 0
        self._chunks.clear()
        self.filled_tokens = 0

    def _acquire_staging_slot(self, min_pages: int) -> tuple[int, dict[str, Any]]:
        """Acquire one of two reusable pinned staging slots, waiting for any prior DMA on that slot."""
        slot_idx = self._stage_cursor
        self._stage_cursor ^= 1
        ev = self._stage_events[slot_idx]
        if ev is not None:
            ev.synchronize()
            self._stage_events[slot_idx] = None
        buf = self._stage_slots[slot_idx]
        if buf is None or int(buf["cap"]) < min_pages:
            new_cap = max(int(min_pages), 256 if buf is None else int(buf["cap"]) * 2)
            PS, D = self.page_size, self.head_dim
            pm = self.pin_memory
            if self.pcie_quant == "none":
                buf = {
                    "cap": new_cap,
                    "k": torch.empty((new_cap, PS, D), dtype=self.kv_dtype, pin_memory=pm),
                    "v": torch.empty((new_cap, PS, D), dtype=self.kv_dtype, pin_memory=pm),
                }
            elif self.pcie_quant == "int8":
                buf = {
                    "cap": new_cap,
                    "k": torch.empty((new_cap, PS, D), dtype=torch.int8, pin_memory=pm),
                    "v": torch.empty((new_cap, PS, D), dtype=torch.int8, pin_memory=pm),
                    "ks": torch.empty((new_cap, PS), dtype=torch.float32, pin_memory=pm),
                    "vs": torch.empty((new_cap, PS), dtype=torch.float32, pin_memory=pm),
                }
            else:
                buf = {
                    "cap": new_cap,
                    "k": torch.empty((new_cap, PS, D // 2), dtype=torch.uint8, pin_memory=pm),
                    "v": torch.empty((new_cap, PS, D // 2), dtype=torch.uint8, pin_memory=pm),
                    "ks": torch.empty((new_cap, PS), dtype=torch.float32, pin_memory=pm),
                    "vs": torch.empty((new_cap, PS), dtype=torch.float32, pin_memory=pm),
                }
            self._stage_slots[slot_idx] = buf
        return slot_idx, buf

    def _quantize_pair(
        self, k_htd: torch.Tensor, v_htd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Quantize `[H_kv, L, D]` K and V into host-format tensors on CPU."""
        if self.pcie_quant == "none":
            return (
                k_htd.to(device="cpu", dtype=self.kv_dtype).contiguous(),
                v_htd.to(device="cpu", dtype=self.kv_dtype).contiguous(),
                None,
                None,
            )
        if self.pcie_quant == "int8":
            kf = k_htd.float()
            vf = v_htd.float()
            ks = (kf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
            vs = (vf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
            kq = torch.round(kf / ks.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
            vq = torch.round(vf / vs.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
            return (
                kq.to(device="cpu").contiguous(),
                vq.to(device="cpu").contiguous(),
                ks.to(device="cpu", dtype=torch.float32).contiguous(),
                vs.to(device="cpu", dtype=torch.float32).contiguous(),
            )
        signs = self._get_wht_signs(k_htd.device)
        kq, ks = quantize_wht_int4_per_token(k_htd, signs=signs)
        vq, vs = quantize_wht_int4_per_token(v_htd, signs=signs)
        # quantize_wht_int4_per_token returns scales with shape `[H, L, 1]`; squeeze to `[H, L]`
        # to match chunk `k_scale`/`v_scale` layout `[H, chunk_pages, page_size]`.
        if ks.ndim == 3 and int(ks.shape[-1]) == 1:
            ks = ks.squeeze(-1)
        if vs.ndim == 3 and int(vs.shape[-1]) == 1:
            vs = vs.squeeze(-1)
        return (
            kq.to(device="cpu").contiguous(),
            vq.to(device="cpu").contiguous(),
            ks.to(device="cpu", dtype=torch.float32).contiguous(),
            vs.to(device="cpu", dtype=torch.float32).contiguous(),
        )

    @torch.no_grad()
    def write_range(self, k_htd: torch.Tensor, v_htd: torch.Tensor, start_tok: int) -> None:
        """Store `[H_kv, L, D]` K/V into logical positions `[start_tok, start_tok + L)`."""
        if k_htd.ndim != 3 or v_htd.ndim != 3 or tuple(k_htd.shape) != tuple(v_htd.shape):
            raise ValueError(f"Expected matching [H_kv, L, D] tensors, got {tuple(k_htd.shape)} vs {tuple(v_htd.shape)}")
        H, L, D = (int(x) for x in k_htd.shape)
        if H != self.num_kv_heads or D != self.head_dim:
            raise ValueError(f"Shape mismatch: got (H={H}, D={D}), expected ({self.num_kv_heads}, {self.head_dim})")
        if start_tok < 0:
            raise ValueError(f"start_tok must be >= 0, got {start_tok}")
        if L == 0:
            return

        end_tok = start_tok + L
        self._ensure_capacity_tokens(end_tok)
        kq, vq, ks, vs = self._quantize_pair(k_htd, v_htd)

        cur = start_tok
        while cur < end_tok:
            c_idx = cur // self.chunk_tokens
            c_off = cur % self.chunk_tokens
            take = min(end_tok - cur, self.chunk_tokens - c_off)
            src_off = cur - start_tok
            ch = self._chunks[c_idx]
            # Flatten chunk `[H, CP, PS, ...]` to `[H, chunk_tokens, ...]` for zero-copy slice write.
            ch.k_data.view(H, self.chunk_tokens, -1)[:, c_off : c_off + take, :].copy_(
                kq[:, src_off : src_off + take, :]
            )
            ch.v_data.view(H, self.chunk_tokens, -1)[:, c_off : c_off + take, :].copy_(
                vq[:, src_off : src_off + take, :]
            )
            if ch.k_scale is not None and ks is not None and ch.v_scale is not None and vs is not None:
                ch.k_scale.view(H, self.chunk_tokens)[:, c_off : c_off + take].copy_(
                    ks[:, src_off : src_off + take]
                )
                ch.v_scale.view(H, self.chunk_tokens)[:, c_off : c_off + take].copy_(
                    vs[:, src_off : src_off + take]
                )
            cur += take

        self.filled_tokens = max(self.filled_tokens, end_tok)

    @torch.no_grad()
    def ingest_from_paged_gpu(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        start_tok: int,
        end_tok: int,
        *,
        reject_null_block: bool = False,
    ) -> None:
        """Ingest logical span `[start_tok, end_tok)` from vLLM's bounded GPU SWA pool."""
        if end_tok <= start_tok:
            return
        k_span = _gather_paged_kv_range(
            k_cache, block_table, start_tok, end_tok, reject_null_block=reject_null_block
        )
        v_span = _gather_paged_kv_range(
            v_cache, block_table, start_tok, end_tok, reject_null_block=reject_null_block
        )
        self.write_range(k_span, v_span, start_tok)

    @torch.no_grad()
    def _read_batched_head_pages_sorted(
        self,
        head_ids: np.ndarray,  # 1D int64 [N]
        page_ids: np.ndarray,  # 1D int64 [N]
        *,
        out_device: torch.device,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, int, np.ndarray | None]:
        """Vectorized chunk-grouped gather into reusable pinned staging + single batched H2D & dequant.

        Returns `(kd [N, PS, D], vd [N, PS, D], host_bytes, order)` where `order` (if not None) is
        the permutation applied to `(head_ids, page_ids)` to group contiguous chunk slices.
        """
        n = int(page_ids.size)
        PS, D = self.page_size, self.head_dim
        if n == 0:
            empty = torch.empty((0, PS, D), device=out_device, dtype=out_dtype)
            return empty, empty, 0, None
        if int(head_ids.size) != n:
            raise ValueError(f"head_ids length {int(head_ids.size)} != page_ids length {n}")

        H, CP = self.num_kv_heads, self.chunk_pages
        max_valid_pages = (self.filled_tokens + PS - 1) // PS
        if int(head_ids.min()) < 0 or int(head_ids.max()) >= H:
            raise IndexError(f"HostKVSlab head_idx out of range [0, {H})")
        min_pg = int(page_ids.min())
        max_pg = int(page_ids.max())
        if min_pg < 0 or max_pg >= max_valid_pages:
            bad = min_pg if min_pg < 0 else max_pg
            raise IndexError(
                f"HostKVSlab page_id={bad} out of range [0, {max_valid_pages}) (filled_tokens={self.filled_tokens})"
            )

        chunk_ids = page_ids // CP
        c_min = int(chunk_ids.min())
        c_max = int(chunk_ids.max())
        if c_min == c_max:
            order: np.ndarray | None = None
            c_sorted = chunk_ids
            h_sorted = head_ids
            lp_sorted = page_ids - c_min * CP
            chunk_bounds = [(c_min, 0, n)]
        else:
            order = np.argsort(chunk_ids, kind="stable")
            c_sorted = chunk_ids[order]
            h_sorted = head_ids[order]
            lp_sorted = page_ids[order] - c_sorted * CP
            splits = np.flatnonzero(np.diff(c_sorted)) + 1
            starts = np.concatenate((np.array([0], dtype=np.int64), splits))
            ends = np.concatenate((splits, np.array([n], dtype=np.int64)))
            chunk_bounds = [
                (int(c_sorted[int(lo)]), int(lo), int(hi)) for lo, hi in zip(starts.tolist(), ends.tolist())
            ]

        slot_idx, stage = self._acquire_staging_slot(n)
        k_stage = stage["k"][:n]
        v_stage = stage["v"][:n]
        ks_stage = stage.get("ks")
        vs_stage = stage.get("vs")
        ks_view = ks_stage[:n] if ks_stage is not None else None
        vs_view = vs_stage[:n] if vs_stage is not None else None

        # Zero-loop C++ chunk gather directly into contiguous pinned staging slices.
        for c_idx, lo, hi in chunk_bounds:
            ch = self._chunks[c_idx]
            flat_idx = torch.from_numpy(
                np.ascontiguousarray(h_sorted[lo:hi] * CP + lp_sorted[lo:hi], dtype=np.int64)
            )
            torch.index_select(ch.k_data.view(H * CP, PS, -1), 0, flat_idx, out=k_stage[lo:hi])
            torch.index_select(ch.v_data.view(H * CP, PS, -1), 0, flat_idx, out=v_stage[lo:hi])
            if ks_view is not None and vs_view is not None:
                assert ch.k_scale is not None and ch.v_scale is not None
                torch.index_select(ch.k_scale.view(H * CP, PS), 0, flat_idx, out=ks_view[lo:hi])
                torch.index_select(ch.v_scale.view(H * CP, PS), 0, flat_idx, out=vs_view[lo:hi])

        nb_h2d = self.pin_memory and out_device.type == "cuda"
        h_bytes = k_stage.numel() * k_stage.element_size() + v_stage.numel() * v_stage.element_size()
        if ks_view is not None and vs_view is not None:
            h_bytes += ks_view.numel() * ks_view.element_size() + vs_view.numel() * vs_view.element_size()

        dst_stream = torch.cuda.current_stream(out_device) if nb_h2d else None
        try:
            if self.pcie_quant == "none":
                kd = k_stage.to(device=out_device, dtype=out_dtype, non_blocking=nb_h2d)
                vd = v_stage.to(device=out_device, dtype=out_dtype, non_blocking=nb_h2d)
                # On CPU when out_dtype == kv_dtype, `.to()` aliases k_stage; clone so caller owns memory.
                if out_device.type == "cpu" and kd.data_ptr() == k_stage.data_ptr():
                    kd = kd.clone()
                    vd = vd.clone()
            elif self.pcie_quant == "int8":
                assert ks_view is not None and vs_view is not None
                k_dev = k_stage.to(device=out_device, non_blocking=nb_h2d)
                v_dev = v_stage.to(device=out_device, non_blocking=nb_h2d)
                ks_dev = ks_view.to(device=out_device, non_blocking=nb_h2d)
                vs_dev = vs_view.to(device=out_device, non_blocking=nb_h2d)
                kd = (k_dev.float() * ks_dev.unsqueeze(-1)).to(out_dtype)
                vd = (v_dev.float() * vs_dev.unsqueeze(-1)).to(out_dtype)
            else:
                assert ks_view is not None and vs_view is not None
                k_dev = k_stage.to(device=out_device, non_blocking=nb_h2d)
                v_dev = v_stage.to(device=out_device, non_blocking=nb_h2d)
                ks_dev = ks_view.to(device=out_device, non_blocking=nb_h2d)
                vs_dev = vs_view.to(device=out_device, non_blocking=nb_h2d)
                signs = self._get_wht_signs(out_device)
                kd = dequantize_wht_int4_per_token(k_dev, ks_dev, signs=signs, out_dtype=out_dtype)
                vd = dequantize_wht_int4_per_token(v_dev, vs_dev, signs=signs, out_dtype=out_dtype)
        finally:
            if nb_h2d and dst_stream is not None:
                # Always fence the staging slot on the explicit destination stream, even if a
                # subsequent `.to()` or dequant raises after an earlier async H2D copy began.
                ev = torch.cuda.Event()
                ev.record(dst_stream)
                self._stage_events[slot_idx] = ev

        return kd, vd, int(h_bytes), order

    @torch.no_grad()
    def read_batched_head_pages(
        self,
        head_ids: Sequence[int] | np.ndarray,
        page_ids: Sequence[int] | np.ndarray,
        *,
        out_device: torch.device,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Batch-gather & dequantize `(head_ids[i], page_ids[i])` in exact caller order."""
        h_arr = np.asarray(head_ids, dtype=np.int64).reshape(-1)
        p_arr = np.asarray(page_ids, dtype=np.int64).reshape(-1)
        kd, vd, h_bytes, order = self._read_batched_head_pages_sorted(
            h_arr, p_arr, out_device=out_device, out_dtype=out_dtype
        )
        if order is not None and int(p_arr.size) > 1:
            inv = np.empty(order.shape, dtype=np.int64)
            inv[order] = np.arange(order.size, dtype=np.int64)
            inv_t = torch.from_numpy(inv).to(device=out_device)
            kd = kd.index_select(0, inv_t)
            vd = vd.index_select(0, inv_t)
        return kd, vd, h_bytes

    @torch.no_grad()
    def read_head_pages(
        self,
        head_idx: int,
        page_ids: Sequence[int],
        *,
        out_device: torch.device,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Dequantize selected logical `page_ids` for one KV head -> `(k [N, PS, D], v [N, PS, D], host_bytes)`."""
        p_arr = np.asarray(page_ids, dtype=np.int64).reshape(-1)
        h_arr = np.full(p_arr.shape, int(head_idx), dtype=np.int64)
        return self.read_batched_head_pages(h_arr, p_arr, out_device=out_device, out_dtype=out_dtype)

    @torch.no_grad()
    def read_range(
        self,
        start_tok: int,
        end_tok: int,
        *,
        which: str,
        out_device: torch.device,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Dequantize logical span `[start_tok, end_tok)` for `'k'` or `'v'` -> `[H_kv, L, D]`."""
        if which not in ("k", "v"):
            raise ValueError(f"which must be 'k' or 'v', got {which!r}")
        if start_tok < 0 or end_tok < start_tok or end_tok > self.filled_tokens:
            raise IndexError(
                f"HostKVSlab slice [{start_tok}, {end_tok}) out of bounds for filled_tokens={self.filled_tokens}"
            )
        H, D = self.num_kv_heads, self.head_dim
        L = end_tok - start_tok
        if L == 0:
            return torch.empty((H, 0, D), device=out_device, dtype=out_dtype)

        parts_data: list[torch.Tensor] = []
        parts_scale: list[torch.Tensor] = []
        cur = start_tok
        while cur < end_tok:
            c_idx = cur // self.chunk_tokens
            c_off = cur % self.chunk_tokens
            take = min(end_tok - cur, self.chunk_tokens - c_off)
            ch = self._chunks[c_idx]
            buf = ch.k_data if which == "k" else ch.v_data
            parts_data.append(buf.view(H, self.chunk_tokens, -1)[:, c_off : c_off + take, :])
            sc = ch.k_scale if which == "k" else ch.v_scale
            if sc is not None:
                parts_scale.append(sc.view(H, self.chunk_tokens)[:, c_off : c_off + take])
            cur += take

        data_cat = parts_data[0] if len(parts_data) == 1 else torch.cat(parts_data, dim=1)
        if self.pcie_quant == "none":
            return data_cat.to(device=out_device, dtype=out_dtype, non_blocking=True).contiguous()
        scale_cat = parts_scale[0] if len(parts_scale) == 1 else torch.cat(parts_scale, dim=1)
        if self.pcie_quant == "int8":
            return (
                data_cat.to(device=out_device, non_blocking=True).float()
                * scale_cat.to(device=out_device, non_blocking=True).unsqueeze(-1)
            ).to(out_dtype).contiguous()
        signs = self._get_wht_signs(out_device)
        return dequantize_wht_int4_per_token(
            data_cat.to(device=out_device, non_blocking=True),
            scale_cat.to(device=out_device, non_blocking=True),
            signs=signs,
            out_dtype=out_dtype,
        ).contiguous()


class HostKVSliceView:
    """Zero-duplication 4D slice adapter exposing `BasinSubQHostKVSlab` to `CausalStreamingSubQIndex`.

    Matches `vllm_subq_s2_plugin._PagedKVSliceView`: only ever indexed as `view[0, :, t0:t1, :]`
    on bounded sub-chunks (256-512 pages) during online index commit and Barnes-Hut `C1v`.
    """

    def __init__(
        self,
        slab: BasinSubQHostKVSlab,
        *,
        which: str,
        seq_len: int,
        out_device: torch.device,
        out_dtype: torch.dtype,
    ) -> None:
        self.slab = slab
        self.which = which
        self.seq_len = int(seq_len)
        self.device = out_device
        self.dtype = out_dtype
        self.shape = (1, slab.num_kv_heads, self.seq_len, slab.head_dim)

    def __getitem__(self, key: Any) -> torch.Tensor:
        if not isinstance(key, tuple) or len(key) != 4:
            raise TypeError(f"HostKVSliceView expects 4D indexing [0, :, t0:t1, :], got {key!r}")
        b_idx, h_idx, t_slice, d_idx = key
        if b_idx != 0 or h_idx != slice(None) or d_idx != slice(None) or not isinstance(t_slice, slice):
            raise TypeError(f"Unsupported HostKVSliceView slice {key!r}")
        t0 = 0 if t_slice.start is None else int(t_slice.start)
        t1 = self.seq_len if t_slice.stop is None else int(t_slice.stop)
        if t_slice.step not in (None, 1):
            raise ValueError(f"Unsupported step in HostKVSliceView slice {t_slice!r}")
        return self.slab.read_range(t0, t1, which=self.which, out_device=self.device, out_dtype=self.dtype)


# ---------------------------------------------------------------------------
# Per-head bounded GPU CLOCK working set + sparse attention kernel
# ---------------------------------------------------------------------------


@dataclass
class ClockCacheStats:
    lookups: int = 0
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    host_bytes_read: int = 0

    @property
    def hit_rate(self) -> float:
        return (self.hits / self.lookups) if self.lookups > 0 else 0.0


class BasinSubQClockCache:
    """Fixed-VRAM per-head GPU CLOCK working set `[H_kv, W_pages, page_size, D]` for one visit.

    Each KV head independently manages `W_pages` hot slots using deterministic 2-sweep CLOCK
    eviction while pinning every page needed by the active query batch so a batch can never
    evict its own pages mid-attention.
    """

    def __init__(
        self,
        *,
        num_kv_heads: int,
        head_dim: int,
        page_size: int = DEFAULT_PAGE_SIZE,
        hot_pages_per_head: int = DEFAULT_HOT_PAGES_PER_HEAD,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)
        self.hot_pages_per_head = int(hot_pages_per_head)
        self.device = device
        self.dtype = dtype

        self.hot_k = torch.zeros(
            (self.num_kv_heads, self.hot_pages_per_head, self.page_size, self.head_dim),
            device=device,
            dtype=dtype,
        )
        self.hot_v = torch.zeros(
            (self.num_kv_heads, self.hot_pages_per_head, self.page_size, self.head_dim),
            device=device,
            dtype=dtype,
        )
        self._init_page_cap = max(256, 2 * self.hot_pages_per_head)
        # Flat NumPy directory arrays eliminate Python dict/list overhead under OMP_NUM_THREADS=1.
        self._page_to_slot_arr: np.ndarray = np.full(
            (self.num_kv_heads, self._init_page_cap), -1, dtype=np.int32
        )
        self._slot_to_page_arr: np.ndarray = np.full(
            (self.num_kv_heads, self.hot_pages_per_head), -1, dtype=np.int32
        )
        self._ref_bits_arr: np.ndarray = np.zeros(
            (self.num_kv_heads, self.hot_pages_per_head), dtype=np.uint8
        )
        self._ring_idx: np.ndarray = np.arange(self.hot_pages_per_head, dtype=np.int32)
        self._hands: list[int] = [0] * self.num_kv_heads
        # Reusable wave-splitting stamp array (O(1) reset per wave without allocation).
        self._wave_stamp_arr: np.ndarray = np.zeros(
            (self.num_kv_heads, self._init_page_cap), dtype=np.int32
        )
        self._wave_stamp: int = 0
        # Double-buffered pinned staging for fast non-blocking transfer of hot_slot_ids & dst indices.
        self._pin_cuda: bool = bool(device.type == "cuda" and torch.cuda.is_available())
        self._slot_stage: list[torch.Tensor | None] = [None, None]
        self._slot_events: list[Any] = [None, None]
        self._slot_cursor: int = 0
        self.stats = ClockCacheStats()

    def _ensure_page_cap(self, needed_pages: int) -> None:
        cur = int(self._page_to_slot_arr.shape[1])
        if needed_pages <= cur:
            return
        new_cap = max(int(needed_pages), cur * 2)
        new_p2s = np.full((self.num_kv_heads, new_cap), -1, dtype=np.int32)
        new_p2s[:, :cur] = self._page_to_slot_arr
        self._page_to_slot_arr = new_p2s
        new_ws = np.zeros((self.num_kv_heads, new_cap), dtype=np.int32)
        self._wave_stamp_arr = new_ws
        self._wave_stamp = 0

    def next_wave_stamp(self, min_page_cap: int) -> tuple[np.ndarray, int]:
        """Return `(stamp_arr [H_kv, cap], stamp)` with O(1) logical reset."""
        self._ensure_page_cap(min_page_cap)
        self._wave_stamp += 1
        if self._wave_stamp >= 2_000_000_000:
            self._wave_stamp_arr.fill(0)
            self._wave_stamp = 1
        return self._wave_stamp_arr, self._wave_stamp

    def gpu_bytes(self) -> int:
        return int(
            self.hot_k.numel() * self.hot_k.element_size()
            + self.hot_v.numel() * self.hot_v.element_size()
        )

    def reset(self) -> None:
        for ev in self._slot_events:
            if ev is not None:
                ev.synchronize()
        self._slot_events = [None, None]
        self._slot_stage = [None, None]
        self._slot_cursor = 0
        if int(self._page_to_slot_arr.shape[1]) > self._init_page_cap:
            self._page_to_slot_arr = np.full(
                (self.num_kv_heads, self._init_page_cap), -1, dtype=np.int32
            )
            self._wave_stamp_arr = np.zeros(
                (self.num_kv_heads, self._init_page_cap), dtype=np.int32
            )
            self._wave_stamp = 0
        else:
            self._page_to_slot_arr.fill(-1)
        self._slot_to_page_arr.fill(-1)
        self._ref_bits_arr.fill(0)
        self._hands = [0] * self.num_kv_heads

    def invalidate_page_range(self, start_page: int, end_page_inclusive: int) -> int:
        """Invalidate any cached GPU slots holding pages in `[start_page, end_page_inclusive]`.

        Prevents stale zeros when a previously fetched partial page is later extended with new tokens.
        """
        if end_page_inclusive < start_page:
            return 0
        cap = int(self._page_to_slot_arr.shape[1])
        lo = max(0, int(start_page))
        hi = min(cap, int(end_page_inclusive) + 1)
        if lo >= hi:
            return 0
        sub = self._page_to_slot_arr[:, lo:hi]
        h_idx, rel_p = np.nonzero(sub >= 0)
        if h_idx.size == 0:
            return 0
        slots = sub[h_idx, rel_p]
        self._slot_to_page_arr[h_idx, slots] = -1
        self._ref_bits_arr[h_idx, slots] = 0
        sub[h_idx, rel_p] = -1
        return int(h_idx.size)

    def _alloc_clock_slots_batch(
        self, h: int, n_misses: int, protected_slots: np.ndarray
    ) -> np.ndarray:
        """Exact vectorized O(W) 2-sweep CLOCK allocation for `n_misses` slots on head `h`.

        Mathematically equivalent to `n_misses` sequential 2-sweep CLOCK steps skipping
        `protected_slots` (updating `_hands[h]`, `_ref_bits_arr[h]`, `_slot_to_page_arr[h]`,
        `_page_to_slot_arr[h]`, and `stats.evictions`).
        """
        W = self.hot_pages_per_head
        hand = self._hands[h]
        s2p = self._slot_to_page_arr[h]
        p2s = self._page_to_slot_arr[h]
        refs = self._ref_bits_arr[h]

        if hand == 0:
            ring = self._ring_idx
        else:
            ring = np.concatenate((self._ring_idx[hand:], self._ring_idx[:hand]))

        if protected_slots.size > 0:
            prot_mask = np.zeros(W, dtype=np.bool_)
            prot_mask[protected_slots] = True
            avail = ring[~prot_mask[ring]]
        else:
            avail = ring

        if int(avail.size) < n_misses:
            raise RuntimeError(
                f"CLOCK cache capacity exhausted on head {h}: "
                f"{int(protected_slots.size)} pinned + {n_misses} misses > W={W}"
            )

        avail_s2p = s2p[avail]
        avail_ref = refs[avail]
        pass1_mask = (avail_s2p < 0) | (avail_ref == 0)
        pass1_pos = np.flatnonzero(pass1_mask)

        if int(pass1_pos.size) >= n_misses:
            last_pos = int(pass1_pos[n_misses - 1])
            chosen = avail[pass1_pos[:n_misses]]
            # Every unprotected slot skipped before `last_pos` had ref_bit=1 cleared to 0 by the hand.
            if last_pos > 0:
                refs[avail[:last_pos]] = 0
            self._hands[h] = (int(chosen[-1]) + 1) % W
        else:
            # Pass 1 swept the full ring, selecting all `pass1_pos` and clearing ref_bit=0 on the rest.
            pass2_slots = avail[~pass1_mask]
            rem = n_misses - int(pass1_pos.size)
            refs[pass2_slots] = 0
            if pass1_pos.size > 0:
                chosen = np.concatenate((avail[pass1_pos], pass2_slots[:rem]))
            else:
                chosen = pass2_slots[:rem]
            self._hands[h] = (int(pass2_slots[rem - 1]) + 1) % W

        old_pgs = s2p[chosen]
        evicted = old_pgs[old_pgs >= 0]
        if evicted.size > 0:
            p2s[evicted] = -1
            self.stats.evictions += int(evicted.size)
        return chosen

    def _to_device_slots(self, slots_np: np.ndarray) -> torch.Tensor:
        """Transfer `[H, n_blk, K_pages]` int32 slot table to `self.device` via pinned buffer if CUDA."""
        if not self._pin_cuda:
            return torch.from_numpy(slots_np).unsqueeze(0).to(device=self.device)
        idx = self._slot_cursor
        self._slot_cursor ^= 1
        ev = self._slot_events[idx]
        if ev is not None:
            ev.synchronize()
            self._slot_events[idx] = None
        numel = int(slots_np.size)
        buf = self._slot_stage[idx]
        if buf is None or int(buf.numel()) < numel:
            buf = torch.empty((max(numel, 4096),), dtype=torch.int32, pin_memory=True)
            self._slot_stage[idx] = buf
        view = buf[:numel].view(1, *slots_np.shape)
        view.copy_(torch.from_numpy(slots_np).unsqueeze(0))
        dst_stream = torch.cuda.current_stream(self.device)
        try:
            out = view.to(device=self.device, non_blocking=True)
        finally:
            ev_new = torch.cuda.Event()
            ev_new.record(dst_stream)
            self._slot_events[idx] = ev_new
        return out

    @torch.no_grad()
    def resolve_and_fetch(
        self,
        sel_page_ids: torch.Tensor,  # [1, H_kv, n_blk, K_pages] int32 (-1 padded)
        host_slab: BasinSubQHostKVSlab,
        *,
        _pids_np: np.ndarray | None = None,
        _uniqs_by_head: list[np.ndarray] | None = None,
    ) -> torch.Tensor:
        """Ensure every valid page in `sel_page_ids` is hot in GPU CLOCK slab; return `hot_slot_ids`.

        Caller must guarantee that for every head `h`, the count of distinct valid pages in
        `sel_page_ids[0, h]` is `<= self.hot_pages_per_head`.
        """
        if sel_page_ids.ndim != 4 or int(sel_page_ids.shape[0]) != 1:
            raise ValueError(f"Expected sel_page_ids [1, H_kv, n_blk, K_pages], got {tuple(sel_page_ids.shape)}")
        _, H, n_blk, K_pages = (int(x) for x in sel_page_ids.shape)
        if H != self.num_kv_heads:
            raise ValueError(f"Head count mismatch: {H} != {self.num_kv_heads}")

        if _pids_np is None:
            pids_np = sel_page_ids[0].detach().to(device="cpu", dtype=torch.int64).numpy()
        else:
            pids_np = _pids_np

        if pids_np.size > 0:
            max_pg = int(pids_np.max())
            if max_pg >= 0:
                max_valid_pages = (host_slab.filled_tokens + host_slab.page_size - 1) // host_slab.page_size
                if max_pg >= max_valid_pages:
                    raise IndexError(
                        f"HostKVSlab page_id={max_pg} out of range [0, {max_valid_pages}) "
                        f"(filled_tokens={host_slab.filled_tokens})"
                    )
                self._ensure_page_cap(max_pg + 1)

        W = self.hot_pages_per_head
        PS, D = self.page_size, self.head_dim
        miss_h_parts: list[np.ndarray] = []
        miss_p_parts: list[np.ndarray] = []
        miss_s_parts: list[np.ndarray] = []

        # Validate per-head distinct counts BEFORE mutating any head's directory state.
        resolved_uniqs: list[np.ndarray | None] = [None] * H
        for h in range(H):
            if _uniqs_by_head is not None:
                uniq = _uniqs_by_head[h]
                if uniq.size == 0:
                    continue
            else:
                flat_h = pids_np[h].ravel()
                valid_h = flat_h[flat_h >= 0]
                if valid_h.size == 0:
                    continue
                uniq = np.unique(valid_h)
            if int(uniq.size) > W:
                raise ValueError(
                    f"Head {h} requires {int(uniq.size)} distinct pages in one batch > "
                    f"hot_pages_per_head={W}; split query blocks before calling."
                )
            resolved_uniqs[h] = uniq

        mutated_directory = False
        try:
            for h in range(H):
                uniq = resolved_uniqs[h]
                if uniq is None:
                    continue
                n_uniq = int(uniq.size)
                p2s = self._page_to_slot_arr[h]
                s2p = self._slot_to_page_arr[h]
                refs = self._ref_bits_arr[h]
                cur_slots = p2s[uniq]
                hit_mask = cur_slots >= 0
                n_hits = int(hit_mask.sum())
                n_misses = n_uniq - n_hits
                self.stats.lookups += n_uniq
                self.stats.hits += n_hits
                self.stats.misses += n_misses

                hit_slots = cur_slots[hit_mask]
                if hit_slots.size > 0:
                    refs[hit_slots] = 1

                if n_misses > 0:
                    miss_pgs = uniq[~hit_mask]
                    chosen = self._alloc_clock_slots_batch(h, n_misses, hit_slots)
                    p2s[miss_pgs] = chosen
                    s2p[chosen] = miss_pgs.astype(np.int32, copy=False)
                    refs[chosen] = 1
                    mutated_directory = True
                    miss_h_parts.append(np.full(n_misses, h, dtype=np.int64))
                    miss_p_parts.append(miss_pgs.astype(np.int64, copy=False))
                    miss_s_parts.append(chosen.astype(np.int64, copy=False))

            # Single batched gather + H2D + dequant + GPU scatter across ALL heads!
            if miss_p_parts:
                h_cat = miss_h_parts[0] if len(miss_h_parts) == 1 else np.concatenate(miss_h_parts)
                p_cat = miss_p_parts[0] if len(miss_p_parts) == 1 else np.concatenate(miss_p_parts)
                s_cat = miss_s_parts[0] if len(miss_s_parts) == 1 else np.concatenate(miss_s_parts)
                kd, vd, h_bytes, order = host_slab._read_batched_head_pages_sorted(
                    h_cat, p_cat, out_device=self.device, out_dtype=self.dtype
                )
                self.stats.host_bytes_read += h_bytes
                if order is not None:
                    h_cat = h_cat[order]
                    s_cat = s_cat[order]
                flat_dst_np = h_cat * W + s_cat
                flat_dst_t = torch.from_numpy(flat_dst_np).to(device=self.device, non_blocking=self._pin_cuda)
                self.hot_k.view(H * W, PS, D).index_copy_(0, flat_dst_t, kd)
                self.hot_v.view(H * W, PS, D).index_copy_(0, flat_dst_t, vd)
        except BaseException:
            if mutated_directory:
                # Never leave partially committed mappings pointing to unpopulated GPU slots.
                self.reset()
            raise

        slots_np = np.full((H, n_blk, K_pages), -1, dtype=np.int32)
        for h in range(H):
            ph = pids_np[h]
            vm = ph >= 0
            if vm.any():
                slots_np[h][vm] = self._page_to_slot_arr[h, ph[vm]]

        return self._to_device_slots(slots_np)


if _HAS_TRITON:

    @triton.jit
    def _hot_sparse_gather_attn_kernel(
        Q_ptr,
        HK_ptr,
        HV_ptr,
        SLOT_ptr,
        PID_ptr,
        VLEN_ptr,
        OUT_ptr,
        LSE_ptr,
        scale,
        stride_qb, stride_qh, stride_qg, stride_qq, stride_qd,
        stride_kh, stride_ks, stride_kp, stride_kd,
        stride_vh, stride_vs, stride_vp, stride_vd,
        stride_sb, stride_sh, stride_sq, stride_sk,
        stride_pb, stride_ph, stride_pq, stride_pk,
        stride_ob, stride_oh, stride_oq, stride_od,
        stride_lb, stride_lh, stride_lq,
        K_PAGES: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        G_SIZE: tl.constexpr,
        R_GRAN: tl.constexpr,
        L_Q: tl.constexpr,
    ):
        """Fused per-head GPU CLOCK hot-slab sparse attention (no full-sequence block_table)."""
        pid_q = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        q_idx = pid_q.to(tl.int64)
        h_idx = pid_h.to(tl.int64)
        b_idx = pid_b.to(tl.int64)
        r_idx = q_idx // R_GRAN

        vlen = tl.load(VLEN_ptr + b_idx * L_Q + q_idx).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_t = tl.arange(0, PAGE_SIZE)

        for g in range(G_SIZE):
            q_off = (
                b_idx * stride_qb
                + h_idx * stride_qh
                + g * stride_qg
                + q_idx * stride_qq
                + offs_d * stride_qd
            )
            q_vec = tl.load(Q_ptr + q_off).to(tl.float32) * scale

            m_i = -float("inf")
            l_i = 0.0
            acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

            s_base = b_idx * stride_sb + h_idx * stride_sh + r_idx * stride_sq
            p_base = b_idx * stride_pb + h_idx * stride_ph + r_idx * stride_pq
            for k_p in range(K_PAGES):
                slot = tl.load(SLOT_ptr + s_base + k_p * stride_sk).to(tl.int64)
                pg = tl.load(PID_ptr + p_base + k_p * stride_pk).to(tl.int64)
                if slot >= 0 and pg >= 0:
                    tok_ids = pg * PAGE_SIZE + offs_t
                    valid = tok_ids < vlen
                    k_ptrs = (
                        HK_ptr
                        + h_idx * stride_kh
                        + slot * stride_ks
                        + offs_t[:, None] * stride_kp
                        + offs_d[None, :] * stride_kd
                    )
                    k_mat = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
                    scores = tl.sum(k_mat * q_vec[None, :], axis=1)
                    scores = tl.where(valid, scores, -float("inf"))

                    m_cur = tl.max(scores, axis=0)
                    has_val = m_cur > -1e30
                    if has_val:
                        m_new = tl.maximum(m_i, m_cur)
                        alpha = tl.where(m_i > -1e30, tl.exp(tl.where(m_i > -1e30, m_i - m_new, 0.0)), 0.0)
                        diff = tl.where(valid, scores - m_new, -1e30)
                        probs = tl.where(valid, tl.exp(diff), 0.0)
                        p_sum = tl.sum(probs, axis=0)

                        v_ptrs = (
                            HV_ptr
                            + h_idx * stride_vh
                            + slot * stride_vs
                            + offs_t[:, None] * stride_vp
                            + offs_d[None, :] * stride_vd
                        )
                        v_mat = tl.load(v_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
                        acc = acc * alpha + tl.sum(probs[:, None] * v_mat, axis=0)
                        l_i = l_i * alpha + p_sum
                        m_i = m_new

            has_any = l_i > 0.0
            out_vec = tl.where(has_any, acc / tl.where(has_any, l_i, 1.0), 0.0)
            lse_val = tl.where(has_any, m_i + tl.log(tl.where(has_any, l_i, 1.0)), -float("inf"))

            full_h = h_idx * G_SIZE + g
            out_off = b_idx * stride_ob + full_h * stride_oh + q_idx * stride_oq + offs_d * stride_od
            tl.store(OUT_ptr + out_off, out_vec)
            lse_off = b_idx * stride_lb + full_h * stride_lh + q_idx * stride_lq
            tl.store(LSE_ptr + lse_off, lse_val)


@torch.no_grad()
def hot_sparse_gather_attn_fwd(
    q_5d: torch.Tensor,              # [1, H_kv, G, L_q, D]
    hot_k: torch.Tensor,             # [H_kv, W_pages, page_size, D]
    hot_v: torch.Tensor,             # [H_kv, W_pages, page_size, D]
    hot_slot_ids: torch.Tensor,      # [1, H_kv, n_blk, K_pages] int32 (-1 padded)
    logical_page_ids: torch.Tensor,  # [1, H_kv, n_blk, K_pages] int32 (-1 padded, for causal vlen masking)
    valid_prefix_len: torch.Tensor,  # [L_q] or [1, L_q] int64
    scaling: float,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    route_granularity: int = 1,
    use_triton: bool = True,
    validate_slot_bounds: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact far-field attention over per-head GPU CLOCK hot slabs `[H_kv, W_pages, PS, D]`."""
    B, H_kv, G, L_q, D = (int(x) for x in q_5d.shape)
    if B != 1:
        raise ValueError(f"Expected single-request B=1, got {B}")
    device = q_5d.device
    if hot_slot_ids.ndim != 4 or tuple(hot_slot_ids.shape) != tuple(logical_page_ids.shape):
        raise ValueError(
            f"hot_slot_ids {tuple(hot_slot_ids.shape)} and logical_page_ids {tuple(logical_page_ids.shape)} "
            "must be matching 4D tensors [1, H_kv, n_blk, K_pages]"
        )
    if int(hot_slot_ids.shape[0]) != 1 or int(hot_slot_ids.shape[1]) != H_kv:
        raise ValueError(
            f"Routing batch/head dims {tuple(hot_slot_ids.shape[:2])} != (1, {H_kv})"
        )
    r_gran = max(1, int(route_granularity))
    n_blk = int(hot_slot_ids.shape[2])
    k_pages = int(hot_slot_ids.shape[-1])
    if L_q == 0 or k_pages == 0:
        return (
            torch.zeros((1, H_kv * G, L_q, D), device=device, dtype=torch.float32),
            torch.full((1, H_kv * G, L_q), float("-inf"), device=device, dtype=torch.float32),
        )
    need_blk = (L_q + r_gran - 1) // r_gran
    if n_blk < need_blk:
        raise ValueError(f"Routing rows n_blk={n_blk} < ceil(L_q={L_q} / route_granularity={r_gran})={need_blk}")
    if int(valid_prefix_len.numel()) != L_q:
        raise ValueError(f"valid_prefix_len numel={int(valid_prefix_len.numel())} != L_q={L_q}")
    W_pages = int(hot_k.shape[1])
    if tuple(hot_k.shape) != (H_kv, W_pages, int(page_size), D) or tuple(hot_v.shape) != tuple(hot_k.shape):
        raise ValueError(
            f"hot_k/hot_v shape mismatch: got {tuple(hot_k.shape)} / {tuple(hot_v.shape)}, "
            f"expected {(H_kv, W_pages, int(page_size), D)}"
        )
    if validate_slot_bounds and hot_slot_ids.numel() > 0:
        min_s = int(hot_slot_ids.min().item())
        max_s = int(hot_slot_ids.max().item())
        if min_s < -1 or max_s >= W_pages:
            raise ValueError(f"hot_slot_ids out of bounds [{min_s}, {max_s}] for W_pages={W_pages}")

    if (
        use_triton
        and _HAS_TRITON
        and device.type == "cuda"
        and (D & (D - 1)) == 0
        and (page_size & (page_size - 1)) == 0
    ):
        q_c = q_5d.contiguous()
        sl_c = hot_slot_ids.to(device=device, dtype=torch.int32).contiguous()
        pid_c = logical_page_ids.to(device=device, dtype=torch.int32).contiguous()
        vlen_c = valid_prefix_len.reshape(1, L_q).to(device=device, dtype=torch.int64).contiguous()
        out = torch.empty((1, H_kv * G, L_q, D), device=device, dtype=torch.float32)
        lse = torch.empty((1, H_kv * G, L_q), device=device, dtype=torch.float32)
        grid = (L_q, H_kv, 1)
        _hot_sparse_gather_attn_kernel[grid](
            q_c, hot_k, hot_v, sl_c, pid_c, vlen_c, out, lse, float(scaling),
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3), q_c.stride(4),
            hot_k.stride(0), hot_k.stride(1), hot_k.stride(2), hot_k.stride(3),
            hot_v.stride(0), hot_v.stride(1), hot_v.stride(2), hot_v.stride(3),
            sl_c.stride(0), sl_c.stride(1), sl_c.stride(2), sl_c.stride(3),
            pid_c.stride(0), pid_c.stride(1), pid_c.stride(2), pid_c.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            K_PAGES=k_pages,
            PAGE_SIZE=int(page_size),
            HEAD_DIM=D,
            G_SIZE=G,
            R_GRAN=max(1, int(route_granularity)),
            L_Q=L_q,
        )
        return out, lse

    # Exact PyTorch reference (CPU and non-power-of-two fallback)
    vlen_1d = valid_prefix_len.reshape(-1).to(device=device, dtype=torch.int64)
    r_gran = max(1, int(route_granularity))
    n_blk = int(hot_slot_ids.shape[2])
    ps = int(page_size)
    offs_p = torch.arange(ps, device=device, dtype=torch.int64)
    h_idx = torch.arange(H_kv, device=device, dtype=torch.int64).view(H_kv, 1)

    out = torch.zeros((1, H_kv, G, L_q, D), device=device, dtype=torch.float32)
    lse = torch.full((1, H_kv, G, L_q), float("-inf"), device=device, dtype=torch.float32)
    for b_i in range(n_blk):
        q0 = b_i * r_gran
        q1 = min(q0 + r_gran, L_q)
        if q0 >= L_q:
            break
        vlen_blk = vlen_1d[q0:q1]
        if int(vlen_blk.max().item()) <= 0:
            continue
        slots_b = hot_slot_ids[0, :, b_i, :].to(device=device, dtype=torch.int64)  # [H_kv, K_pages]
        pids_b = logical_page_ids[0, :, b_i, :].to(device=device, dtype=torch.int64)
        valid_slot = (slots_b >= 0) & (pids_b >= 0)
        safe_slots = torch.where(valid_slot, slots_b, torch.zeros_like(slots_b))
        # [H_kv, K_pages, PS, D] -> [H_kv, K_pages * PS, D]
        k_sel = hot_k[h_idx, safe_slots].reshape(H_kv, k_pages * ps, D).float()
        v_sel = hot_v[h_idx, safe_slots].reshape(H_kv, k_pages * ps, D).float()

        tok_flat = (pids_b.unsqueeze(-1) * ps + offs_p.view(1, 1, ps)).reshape(H_kv, k_pages * ps)
        valid_base = valid_slot.unsqueeze(-1).expand(-1, -1, ps).reshape(H_kv, k_pages * ps)
        valid_q = valid_base.unsqueeze(1) & (tok_flat.unsqueeze(1) < vlen_blk.view(1, q1 - q0, 1))
        if not bool(valid_q.any().item()):
            continue

        q_blk = q_5d[0, :, :, q0:q1, :].float()
        scores = torch.einsum("hgqd,hnd->hgqn", q_blk, k_sel) * float(scaling)
        scores = scores.masked_fill(~valid_q.unsqueeze(1), float("-inf"))
        m = scores.amax(dim=-1)
        has_any = torch.isfinite(m)
        safe_m = torch.where(has_any, m, torch.zeros_like(m))
        probs = torch.where(valid_q.unsqueeze(1) & has_any.unsqueeze(-1), torch.exp(scores - safe_m.unsqueeze(-1)), 0.0)
        denom = probs.sum(dim=-1)
        out_blk = torch.einsum("hgqn,hnd->hgqd", probs, v_sel) / denom.clamp(min=1e-30).unsqueeze(-1)
        out_blk = torch.where(has_any.unsqueeze(-1), out_blk, torch.zeros_like(out_blk))
        lse_blk = torch.where(has_any, safe_m + torch.log(denom.clamp(min=1e-30)), torch.full_like(m, float("-inf")))
        out[0, :, :, q0:q1, :] = out_blk
        lse[0, :, :, q0:q1] = lse_blk

    return out.reshape(1, H_kv * G, L_q, D), lse.reshape(1, H_kv * G, L_q)


# ---------------------------------------------------------------------------
# Per-request host-offload + CLOCK state manager composable with subq_s2_plugin
# ---------------------------------------------------------------------------


@dataclass
class _RequestOffloadState:
    req_id: str
    host_slabs_by_visit: dict[int, BasinSubQHostKVSlab] = field(default_factory=dict)
    clock_caches_by_visit: dict[int, BasinSubQClockCache] = field(default_factory=dict)


class BasinSubQOffloadManager:
    """Manages per-request, per-visit host-RAM KV slabs + GPU CLOCK caches for SubQuad far-field.

    Designed to sit directly underneath `subq_s2_plugin.VllmPagedSubQIndexManager`:
      - `ingest_chunk(...)`: streams `[q_start_pos, seq_len)` from vLLM's bounded GPU SWA pool
        into lazy pinned host-RAM slabs before vLLM evicts older blocks.
      - `make_host_slice_views(...)`: returns `(HostKVSliceView_k, HostKVSliceView_v)` for
        `CausalStreamingSubQIndex` commit & Barnes-Hut `C1v`.
      - `far_field_attention(...)`: resolves `sel_ids` through the per-head GPU CLOCK working set
        (auto-splitting query blocks whenever a prefill chunk's union of pages exceeds `W_pages`)
        and runs `hot_sparse_gather_attn_fwd` directly on the fixed GPU hot slab.
      - `evict_request(...)` / `sync_active_requests(...)` / `clear()`: frees host + GPU memory.
    """

    def __init__(self, cfg: BasinSubQOffloadConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else BasinSubQOffloadConfig()
        self._lock = threading.RLock()
        self._requests: OrderedDict[str, _RequestOffloadState] = OrderedDict()

    def active_request_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._requests.keys())

    def total_host_bytes(self) -> int:
        with self._lock:
            return sum(
                slab.host_bytes()
                for st in self._requests.values()
                for slab in st.host_slabs_by_visit.values()
            )

    def total_gpu_hot_bytes(self) -> int:
        with self._lock:
            return sum(
                cc.gpu_bytes()
                for st in self._requests.values()
                for cc in st.clock_caches_by_visit.values()
            )

    def aggregate_clock_stats(self) -> ClockCacheStats:
        agg = ClockCacheStats()
        with self._lock:
            for st in self._requests.values():
                for cc in st.clock_caches_by_visit.values():
                    agg.lookups += cc.stats.lookups
                    agg.hits += cc.stats.hits
                    agg.misses += cc.stats.misses
                    agg.evictions += cc.stats.evictions
                    agg.host_bytes_read += cc.stats.host_bytes_read
        return agg

    def evict_request(self, req_id: str) -> bool:
        with self._lock:
            st = self._requests.pop(str(req_id), None)
            if st is None:
                return False
            for slab in st.host_slabs_by_visit.values():
                slab.reset()
            for cc in st.clock_caches_by_visit.values():
                cc.reset()
            st.host_slabs_by_visit.clear()
            st.clock_caches_by_visit.clear()
            return True

    def sync_active_requests(self, live_req_ids: Sequence[str] | set[str]) -> int:
        live = {str(r) for r in live_req_ids}
        evicted = 0
        with self._lock:
            for rid in [r for r in self._requests if r not in live]:
                self.evict_request(rid)
                evicted += 1
        return evicted

    def clear(self) -> None:
        with self._lock:
            for rid in list(self._requests.keys()):
                self.evict_request(rid)

    def get_or_create_visit(
        self,
        req_id: str,
        visit_idx: int,
        *,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        kv_dtype: torch.dtype,
    ) -> tuple[BasinSubQHostKVSlab, BasinSubQClockCache]:
        rid = str(req_id)
        vid = int(visit_idx)
        with self._lock:
            st = self._requests.get(rid)
            if st is None:
                if len(self._requests) >= self.cfg.max_active_requests:
                    oldest_rid = next(iter(self._requests))
                    raise RuntimeError(
                        f"FAIL-CLOSED: BasinSubQOffloadManager active request capacity reached "
                        f"(max_active_requests={self.cfg.max_active_requests}); refusing to evict live "
                        f"request {oldest_rid!r} whose sole historical KV resides in host RAM. "
                        "Configure max_active_requests >= vLLM --max-num-seqs and ensure finished/aborted "
                        "requests call evict_request()."
                    )
                st = _RequestOffloadState(req_id=rid)
                self._requests[rid] = st
            else:
                self._requests.move_to_end(rid)

            slab = st.host_slabs_by_visit.get(vid)
            if slab is None:
                slab = BasinSubQHostKVSlab(
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    page_size=self.cfg.page_size,
                    chunk_pages=self.cfg.host_chunk_pages,
                    pcie_quant=self.cfg.pcie_quant,
                    kv_dtype=kv_dtype,
                    pin_memory=self.cfg.pin_host_memory,
                )
                st.host_slabs_by_visit[vid] = slab

            cc = st.clock_caches_by_visit.get(vid)
            if cc is None:
                cc = BasinSubQClockCache(
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    page_size=self.cfg.page_size,
                    hot_pages_per_head=self.cfg.hot_pages_per_head,
                    device=device,
                    dtype=kv_dtype,
                )
                st.clock_caches_by_visit[vid] = cc
            return slab, cc

    def reset_visit(self, req_id: str, visit_idx: int) -> None:
        with self._lock:
            st = self._requests.get(str(req_id))
            if st is None:
                return
            vid = int(visit_idx)
            if vid in st.host_slabs_by_visit:
                st.host_slabs_by_visit[vid].reset()
            if vid in st.clock_caches_by_visit:
                st.clock_caches_by_visit[vid].reset()

    @torch.no_grad()
    def ingest_paged_chunk(
        self,
        *,
        req_id: str,
        visit_idx: int,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        start_tok: int,
        end_tok: int,
    ) -> tuple[BasinSubQHostKVSlab, BasinSubQClockCache, bool]:
        """Stream `[start_tok, end_tok)` from vLLM's bounded GPU SWA pool into host RAM.

        Returns `(slab, clock_cache, rolled_back)` where `rolled_back` is True whenever `start_tok`
        rewrote or reset any previously ingested token (callers must immediately invalidate any
        downstream SubQ index state for `(req_id, visit_idx)` before branching!).
        """
        _, _, H_kv, D = (int(x) for x in k_cache.shape)
        slab, cc = self.get_or_create_visit(
            req_id,
            visit_idx,
            num_kv_heads=H_kv,
            head_dim=D,
            device=k_cache.device,
            kv_dtype=k_cache.dtype,
        )
        prev_filled = slab.filled_tokens
        if start_tok > prev_filled:
            raise RuntimeError(
                f"FAIL-CLOSED: non-contiguous KV ingestion gap [{prev_filled}, {start_tok}) "
                f"for req_id={req_id!r}, visit_idx={visit_idx}. All chunks from position 0 must "
                "route through BasinSubQOffloadManager (disable --enable-prefix-caching and do not "
                "bypass forward_global_attention on short chunks)."
            )

        # Validate & gather the incoming GPU span BEFORE mutating slab/CLOCK state so a failed
        # ingestion (e.g. rejected null block) leaves `slab.filled_tokens` intact and a subsequent
        # retry at the same rollback offset still triggers rollback + SubQ index invalidation.
        k_span: torch.Tensor | None = None
        v_span: torch.Tensor | None = None
        if end_tok > start_tok:
            k_span = _gather_paged_kv_range(
                k_cache,
                block_table,
                start_tok,
                end_tok,
                reject_null_block=self.cfg.reject_null_block_in_live_span,
            )
            v_span = _gather_paged_kv_range(
                v_cache,
                block_table,
                start_tok,
                end_tok,
                reject_null_block=self.cfg.reject_null_block_in_live_span,
            )

        rolled_back = False
        if start_tok == 0:
            if prev_filled > 0:
                slab.reset()
                cc.reset()
                rolled_back = True
        elif start_tok < prev_filled:
            # Rollback/overwrite (e.g. recomputation or partial retry): drop cached GPU pages so
            # stale tokens cannot survive in CLOCK, and truncate filled_tokens to start_tok.
            cc.reset()
            slab.filled_tokens = start_tok
            rolled_back = True
        elif end_tok > start_tok:
            # Extending a previously partially filled page invalidates that page in CLOCK so no
            # stale zero-padded tail can ever be served from GPU cache.
            ps = slab.page_size
            cc.invalidate_page_range(start_tok // ps, (end_tok - 1) // ps)

        if k_span is not None and v_span is not None:
            slab.write_range(k_span, v_span, start_tok)
        return slab, cc, rolled_back

    def make_host_slice_views(
        self,
        slab: BasinSubQHostKVSlab,
        *,
        seq_len: int,
        out_device: torch.device,
        out_dtype: torch.dtype,
    ) -> tuple[HostKVSliceView, HostKVSliceView]:
        return (
            HostKVSliceView(slab, which="k", seq_len=seq_len, out_device=out_device, out_dtype=out_dtype),
            HostKVSliceView(slab, which="v", seq_len=seq_len, out_device=out_device, out_dtype=out_dtype),
        )

    @torch.no_grad()
    def far_field_attention(
        self,
        *,
        q_5d: torch.Tensor,              # [1, H_kv, G, L_q, D]
        sel_page_ids: torch.Tensor,      # [1, H_kv, n_blk, K_pages] int32 (-1 padded)
        valid_prefix_len: torch.Tensor,  # [L_q] int64
        scaling: float,
        slab: BasinSubQHostKVSlab,
        clock_cache: BasinSubQClockCache,
        route_granularity: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Serve SubQuad far-field attention from `clock_cache` + `slab` with auto-split safety."""
        _, H_kv, G, L_q, D = (int(x) for x in q_5d.shape)
        n_blk = int(sel_page_ids.shape[2])
        k_pages = int(sel_page_ids.shape[3])
        W = clock_cache.hot_pages_per_head
        if L_q == 0 or k_pages == 0 or n_blk == 0:
            return (
                torch.zeros((1, H_kv * G, L_q, D), device=q_5d.device, dtype=torch.float32),
                torch.full((1, H_kv * G, L_q), float("-inf"), device=q_5d.device, dtype=torch.float32),
            )

        r_gran = max(1, int(route_granularity))
        pids_np = sel_page_ids[0].detach().to(device="cpu", dtype=torch.int64).numpy()

        def _attend_single_block_chunked_k(
            b_idx: int, q_sub: torch.Tensor, vlen_sub: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Exact LSE-merged far-field attention when a single routing block exceeds `W` unique pages
            (e.g. `W_pages == K_pages` plus router-appended boundary/anchor pages).

            Deduplicates valid page IDs per head first so no page is double-counted across `W`-wide waves.
            """
            dedup_by_h: list[np.ndarray] = []
            max_u = 0
            for h in range(H_kv):
                row = pids_np[h, b_idx]
                u_h = np.unique(row[row >= 0])
                dedup_by_h.append(u_h)
                max_u = max(max_u, int(u_h.size))
            l_sub_q = int(q_sub.shape[3])
            if max_u == 0:
                return (
                    torch.zeros((1, H_kv * G, l_sub_q, D), device=q_sub.device, dtype=torch.float32),
                    torch.full((1, H_kv * G, l_sub_q), float("-inf"), device=q_sub.device, dtype=torch.float32),
                )
            o_acc = torch.zeros((1, H_kv * G, l_sub_q, D), device=q_sub.device, dtype=torch.float32)
            l_acc = torch.full((1, H_kv * G, l_sub_q), float("-inf"), device=q_sub.device, dtype=torch.float32)
            for k0 in range(0, max_u, W):
                k1 = min(k0 + W, max_u)
                w_len = k1 - k0
                wave_np = np.full((H_kv, 1, w_len), -1, dtype=np.int64)
                for h in range(H_kv):
                    sl = dedup_by_h[h][k0:k1]
                    if sl.size > 0:
                        wave_np[h, 0, : int(sl.size)] = sl
                wave = torch.from_numpy(wave_np.astype(np.int32)).unsqueeze(0).to(device=q_sub.device)
                hot_slots = clock_cache.resolve_and_fetch(wave, slab, _pids_np=wave_np)
                o_w, l_w = hot_sparse_gather_attn_fwd(
                    q_sub,
                    clock_cache.hot_k,
                    clock_cache.hot_v,
                    hot_slots,
                    wave,
                    vlen_sub,
                    scaling,
                    page_size=self.cfg.page_size,
                    route_granularity=r_gran,
                    use_triton=self.cfg.use_triton,
                    validate_slot_bounds=False,
                )
                o_acc, l_acc = _online_lse_merge(o_acc, l_acc, o_w, l_w)
            return o_acc, l_acc

        # Fast path 1: single routing block (all decode steps & single-block prefills)
        if n_blk == 1:
            uniqs_1 = [np.unique(pids_np[h, 0][pids_np[h, 0] >= 0]) for h in range(H_kv)]
            if k_pages <= W or all(int(u.size) <= W for u in uniqs_1):
                hot_slots = clock_cache.resolve_and_fetch(
                    sel_page_ids, slab, _pids_np=pids_np, _uniqs_by_head=uniqs_1
                )
                return hot_sparse_gather_attn_fwd(
                    q_5d,
                    clock_cache.hot_k,
                    clock_cache.hot_v,
                    hot_slots,
                    sel_page_ids,
                    valid_prefix_len,
                    scaling,
                    page_size=self.cfg.page_size,
                    route_granularity=r_gran,
                    use_triton=self.cfg.use_triton,
                    validate_slot_bounds=False,
                )
            return _attend_single_block_chunked_k(0, q_5d, valid_prefix_len.reshape(-1))

        # Fast path 2: entire multi-block prefill chunk fits in W pages per head (common at W=2048!)
        uniqs_all = [np.unique(pids_np[h][pids_np[h] >= 0]) for h in range(H_kv)]
        if n_blk * k_pages <= W or all(int(u.size) <= W for u in uniqs_all):
            hot_slots = clock_cache.resolve_and_fetch(
                sel_page_ids, slab, _pids_np=pids_np, _uniqs_by_head=uniqs_all
            )
            return hot_sparse_gather_attn_fwd(
                q_5d,
                clock_cache.hot_k,
                clock_cache.hot_v,
                hot_slots,
                sel_page_ids,
                valid_prefix_len,
                scaling,
                page_size=self.cfg.page_size,
                route_granularity=r_gran,
                use_triton=self.cfg.use_triton,
                validate_slot_bounds=False,
            )

        # Multi-block wave-splitting with O(1)-reset stamp array (zero Python set cloning).
        out_all = torch.zeros((1, H_kv * G, L_q, D), device=q_5d.device, dtype=torch.float32)
        lse_all = torch.full((1, H_kv * G, L_q), float("-inf"), device=q_5d.device, dtype=torch.float32)
        vlen_flat = valid_prefix_len.reshape(-1)
        max_pg = int(pids_np.max()) if pids_np.size > 0 else -1
        if max_pg >= 0:
            max_valid_pages = (slab.filled_tokens + slab.page_size - 1) // slab.page_size
            if max_pg >= max_valid_pages:
                raise IndexError(
                    f"HostKVSlab page_id={max_pg} out of range [0, {max_valid_pages}) "
                    f"(filled_tokens={slab.filled_tokens})"
                )
        blk_uniq: list[list[np.ndarray]] = [
            [np.unique(pids_np[h, bi][pids_np[h, bi] >= 0]) for bi in range(n_blk)] for h in range(H_kv)
        ]

        b0 = 0
        while b0 < n_blk:
            stamp_arr, stamp = clock_cache.next_wave_stamp(max_pg + 1 if max_pg >= 0 else 1)
            counts = [0] * H_kv
            b1 = b0
            while b1 < n_blk:
                deltas = [0] * H_kv
                fits = True
                for h in range(H_kv):
                    u = blk_uniq[h][b1]
                    if u.size > 0:
                        d = int((stamp_arr[h, u] != stamp).sum())
                        if counts[h] + d > W:
                            fits = False
                            break
                        deltas[h] = d
                if not fits:
                    break
                for h in range(H_kv):
                    u = blk_uniq[h][b1]
                    if u.size > 0:
                        stamp_arr[h, u] = stamp
                        counts[h] += deltas[h]
                b1 += 1

            if b1 == b0:
                # Even a single routing block has > W unique pages (e.g. boundary pages when W == K_pages).
                q0 = b0 * r_gran
                q1 = min((b0 + 1) * r_gran, L_q)
                if q0 < q1:
                    o_sub, l_sub = _attend_single_block_chunked_k(
                        b0, q_5d[:, :, :, q0:q1, :], vlen_flat[q0:q1]
                    )
                    out_all[:, :, q0:q1, :] = o_sub
                    lse_all[:, :, q0:q1] = l_sub
                b0 += 1
                continue

            q0 = b0 * r_gran
            q1 = min(b1 * r_gran, L_q)
            if q0 < q1:
                sub_pids = sel_page_ids[:, :, b0:b1, :]
                sub_np = pids_np[:, b0:b1, :]
                hot_slots = clock_cache.resolve_and_fetch(sub_pids, slab, _pids_np=sub_np)
                o_sub, l_sub = hot_sparse_gather_attn_fwd(
                    q_5d[:, :, :, q0:q1, :],
                    clock_cache.hot_k,
                    clock_cache.hot_v,
                    hot_slots,
                    sub_pids,
                    vlen_flat[q0:q1],
                    scaling,
                    page_size=self.cfg.page_size,
                    route_granularity=r_gran,
                    use_triton=self.cfg.use_triton,
                    validate_slot_bounds=False,
                )
                out_all[:, :, q0:q1, :] = o_sub
                lse_all[:, :, q0:q1] = l_sub
            b0 = b1

        return out_all, lse_all


# ---------------------------------------------------------------------------
# Zero-fork vLLM global-layer SWA conversion hook & subq_s2_plugin adapter
# ---------------------------------------------------------------------------


def install_inkling2_global_swa_kv_hook(
    attn_cls: type,
    pass_cache_cls: type | None = None,
    *,
    gpu_local_window: int = DEFAULT_GPU_LOCAL_WINDOW,
    sliding_window_manager_cls: Any | None = None,
) -> dict[str, Any]:
    """Zero-fork hook converting Inkling-2's 8 global KV layers from FullAttention to bounded SWA.

    Bounds vLLM's GPU HBM reservation for all 8 global visits to `gpu_local_window` tokens
    (default 2,048 >= rel_extent=1,024) while BasinKV's `BasinSubQOffloadManager` hosts the
    full far-field KV history in pinned host RAM (`int8`/`wht_int4`).

    Fail-closed: refuses `--enable-prefix-caching` on the truncated SWA global layers so vLLM
    never serves a local GPU prefix hit missing host-RAM far-field KV.
    """
    win = _validate_int(gpu_local_window, "gpu_local_window", min_val=INKLING2_REL_EXTENT)
    orig_attn_get = getattr(attn_cls, "get_kv_cache_config", None)
    if not callable(orig_attn_get):
        raise RuntimeError(f"FAIL-CLOSED: {attn_cls.__name__} lacks callable get_kv_cache_config().")

    def _resolve_swa_mgr() -> Any:
        if sliding_window_manager_cls is not None:
            return sliding_window_manager_cls
        from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: PLC0415
            SlidingWindowManager,
        )

        return SlidingWindowManager

    def _convert_global_cfg(cfg: Any, vllm_config: Any) -> Any:
        cc = getattr(vllm_config, "cache_config", None)
        if cc is not None and bool(getattr(cc, "enable_prefix_caching", False)):
            raise RuntimeError(
                "FAIL-CLOSED: BasinKV SubQuad active host-KV offload bounds vLLM's global KV pool to "
                f"SlidingWindowManager(sliding_window={win}); pass --no-enable-prefix-caching "
                "(or use BasinKV Mode 1 OasisKVConnector) so vLLM does not serve truncated local GPU hits."
            )
        swa_mgr = _resolve_swa_mgr()
        if hasattr(cfg, "spec"):
            spec = cfg.spec
        elif hasattr(cfg, "kv_cache_spec"):
            spec = cfg.kv_cache_spec
        else:
            raise RuntimeError(
                f"FAIL-CLOSED: unexpected get_kv_cache_config() return type {type(cfg).__name__}; "
                "expected vLLM KVCacheLayerConfig exposing `.spec`."
            )
        return swa_mgr.layer_config(spec, sliding_window=win)

    def _wrapped_attn_get_kv_cache_config(self: Any, vllm_config: Any) -> Any:
        cfg = orig_attn_get(self, vllm_config)
        if getattr(self, "is_local", False):
            return cfg
        return _convert_global_cfg(cfg, vllm_config)

    setattr(attn_cls, "get_kv_cache_config", _wrapped_attn_get_kv_cache_config)
    orig_map: dict[str, Any] = {"attn_get_kv_cache_config": orig_attn_get}

    if pass_cache_cls is not None:
        orig_pass_get = getattr(pass_cache_cls, "get_kv_cache_config", None)
        if not callable(orig_pass_get):
            raise RuntimeError(f"FAIL-CLOSED: {pass_cache_cls.__name__} lacks callable get_kv_cache_config().")

        def _wrapped_pass_get_kv_cache_config(self: Any, vllm_config: Any) -> Any:
            cfg = orig_pass_get(self, vllm_config)
            if getattr(self, "sliding_window", None) is not None:
                return cfg
            return _convert_global_cfg(cfg, vllm_config)

        setattr(pass_cache_cls, "get_kv_cache_config", _wrapped_pass_get_kv_cache_config)
        orig_map["pass_get_kv_cache_config"] = orig_pass_get

    return orig_map


def attach_basin_offload_to_subq_manager(
    subq_manager: Any,
    offload_manager: BasinSubQOffloadManager,
) -> dict[str, Any]:
    """Wrap a `subq_s2_plugin.VllmPagedSubQIndexManager` so far-field KV runs from BasinKV host slabs.

    Hooks:
      - `evict_request` / `sync_active_requests` / `clear`: mirror lifecycle cleanup into `offload_manager`.
      - `forward_global_attention`: ingests `[q_start_pos, seq_len)` from vLLM's bounded GPU SWA pool
        into `BasinSubQHostKVSlab`, runs SubQuad index commit & Barnes-Hut `C1v` over `HostKVSliceView`,
        and serves far-field attention from `BasinSubQClockCache` (reading only CLOCK misses from host RAM)
        without touching evicted GPU blocks.
    """
    if int(subq_manager.cfg.page_size) != int(offload_manager.cfg.page_size):
        raise ValueError(
            f"page_size mismatch: subq_manager={subq_manager.cfg.page_size} vs "
            f"offload_manager={offload_manager.cfg.page_size}"
        )
    if int(offload_manager.cfg.gpu_local_window) < int(subq_manager.cfg.rel_extent):
        raise ValueError(
            f"gpu_local_window={offload_manager.cfg.gpu_local_window} < "
            f"subq_manager.cfg.rel_extent={subq_manager.cfg.rel_extent}"
        )

    orig_evict = subq_manager.evict_request
    orig_sync = subq_manager.sync_active_requests
    orig_clear = subq_manager.clear
    orig_fwd = subq_manager.forward_global_attention
    orig_always_route = getattr(subq_manager, "_basin_offload_always_route", None)

    def _wrapped_evict(req_id: str) -> bool:
        offload_manager.evict_request(str(req_id))
        return bool(orig_evict(req_id))

    def _wrapped_sync(live_req_ids: Sequence[str] | set[str]) -> int:
        offload_manager.sync_active_requests(live_req_ids)
        return int(orig_sync(live_req_ids))

    def _wrapped_clear() -> None:
        offload_manager.clear()
        orig_clear()

    def _reset_subq_visit_index(rid: str, vid: int) -> None:
        """Reset ONLY `(rid, vid)` inside `subq_manager` (never evicting sibling visits)."""
        with getattr(subq_manager, "_lock", threading.RLock()):
            reqs = getattr(subq_manager, "_requests", None)
            if not isinstance(reqs, dict):
                return
            st_existing = reqs.get(rid)
            if st_existing is None:
                return
            # Upstream `vllm_subq_s2_plugin._RequestSubQState` defines `indexes_by_visit`.
            idx_map = getattr(st_existing, "indexes_by_visit", None)
            if idx_map is None:
                idx_map = getattr(st_existing, "indices_by_visit", None)
            if isinstance(idx_map, dict):
                idx_existing = idx_map.get(int(vid))
                if idx_existing is not None and idx_existing.filled_tokens > 0:
                    idx_existing.reset()
            bp_map = getattr(st_existing, "block_prefix_by_visit", None)
            if isinstance(bp_map, dict):
                bp_map.pop(int(vid), None)

    @torch.no_grad()
    def _wrapped_forward_global_attention(
        *,
        q: torch.Tensor,
        kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        block_tables: torch.Tensor,
        seq_lens: Sequence[int] | torch.Tensor,
        query_start_loc: Sequence[int] | torch.Tensor,
        req_ids: Sequence[str],
        visit_idx: int,
        scaling: float,
        sinks: torch.Tensor | None = None,
        rel_bias_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        near_out: torch.Tensor | None = None,
        near_lse: torch.Tensor | None = None,
        is_prefill_flags: Sequence[bool] | None = None,
        is_capturing: bool | None = None,
        return_fp32_out: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _is_stream_capturing(q.device) or bool(is_capturing):
            raise RuntimeError(
                "REFUSED: BasinKV SubQuad host-KV offload cannot run during CUDA/HIP graph capture."
            )
        if isinstance(kv_cache, tuple) and len(kv_cache) == 2:
            k_cache, v_cache = kv_cache
        elif isinstance(kv_cache, torch.Tensor) and kv_cache.ndim == 5 and int(kv_cache.shape[0]) == 2:
            k_cache, v_cache = kv_cache[0], kv_cache[1]
        else:
            raise ValueError("Expected (k_cache, v_cache) 4D tensors or 5D [2, P, B, H_kv, D] tensor.")

        T, H, D = (int(x) for x in q.shape)
        _, block_size, H_kv, kc_d = (int(x) for x in k_cache.shape)
        if kc_d != D or H % H_kv != 0:
            raise ValueError(f"Head geometry mismatch: q=({H}, {D}) vs kv_cache=({H_kv}, {kc_d})")
        G = H // H_kv
        device = q.device

        qsl = [int(x) for x in (query_start_loc.tolist() if isinstance(query_start_loc, torch.Tensor) else query_start_loc)]
        slens = [int(x) for x in (seq_lens.tolist() if isinstance(seq_lens, torch.Tensor) else seq_lens)]
        B_req = len(slens)
        if len(qsl) != B_req + 1 or len(req_ids) != B_req:
            raise ValueError("Batch metadata mismatch between seq_lens, query_start_loc, and req_ids")

        rel_ext = int(subq_manager.cfg.rel_extent)
        out_all = torch.zeros((T, H, D), device=device, dtype=torch.float32)
        lse_all = torch.full((T, H), float("-inf"), device=device, dtype=torch.float32)
        prefill_toks = 0
        decode_toks = 0
        dense_reqs = 0
        max_seq = 0

        for r in range(B_req):
            q0, q1 = qsl[r], qsl[r + 1]
            L_q = q1 - q0
            seq_len = slens[r]
            max_seq = max(max_seq, seq_len)
            if L_q == 0:
                continue
            if seq_len < L_q:
                raise ValueError(f"Request {req_ids[r]!r}: seq_len={seq_len} < L_q={L_q}")
            q_start_pos = seq_len - L_q
            rid = str(req_ids[r])
            bt_r = block_tables[r]
            q_req = q[q0:q1]

            # 1. Ingest the newly computed chunk [q_start_pos, seq_len) from vLLM's bounded GPU SWA pool
            #    into BasinKV's pinned host-RAM slab BEFORE vLLM evicts older blocks on later steps!
            slab, clock_cache, rolled_back = offload_manager.ingest_paged_chunk(
                req_id=rid,
                visit_idx=visit_idx,
                k_cache=k_cache,
                v_cache=v_cache,
                block_table=bt_r,
                start_tok=q_start_pos,
                end_tok=seq_len,
            )

            # Invalidate ONLY `(rid, visit_idx)` in `subq_manager` immediately on step-0 restart OR
            # any rollback/overwrite — BEFORE branching between dense and sparse — so stale routing
            # and Barnes-Hut state can never survive a dense-branch overwrite!
            if q_start_pos == 0 or rolled_back:
                _reset_subq_visit_index(rid, visit_idx)

            q_pos = torch.arange(q_start_pos, seq_len, device=device, dtype=torch.int64)
            is_prefill = bool(is_prefill_flags[r]) if is_prefill_flags is not None else False
            use_prefill_gran = is_prefill and (L_q > 1)
            use_subq = (seq_len >= subq_manager.cfg.min_subq_seq_len) and (seq_len > rel_ext)

            # 2. Exact near-band [q_pos - rel_ext + 1, q_pos] (always 100% live in bounded GPU SWA pool!)
            if near_out is not None and near_lse is not None:
                o_near = near_out[q0:q1].float()
                l_near = near_lse[q0:q1].float()
            else:
                o_near, l_near = _dense_band_from_host_or_gpu(
                    q_req,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    block_table=bt_r,
                    slab=slab,
                    q_positions=q_pos,
                    scaling=scaling,
                    key_start=max(0, q_start_pos - rel_ext + 1),
                    key_end=seq_len,
                    rel_extent=rel_ext,
                    rel_bias_fn=rel_bias_fn,
                    use_gpu_paged=True,
                    reject_null_block=offload_manager.cfg.reject_null_block_in_live_span,
                )

            far_horizon_max = max(0, seq_len - rel_ext)
            if not use_subq:
                dense_reqs += 1
                if far_horizon_max > 0:
                    # Short-context dense far-field reads cleanly from host slab (even if GPU evicted older blocks!)
                    o_far_d, l_far_d = _dense_band_from_host_or_gpu(
                        q_req,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        block_table=bt_r,
                        slab=slab,
                        q_positions=q_pos - rel_ext,
                        scaling=scaling,
                        key_start=0,
                        key_end=far_horizon_max,
                        rel_extent=None,
                        rel_bias_fn=None,
                        use_gpu_paged=False,
                    )
                    o_r, l_r = _online_lse_merge(o_near, l_near, o_far_d, l_far_d)
                else:
                    o_r, l_r = o_near, l_near
            else:
                if use_prefill_gran:
                    prefill_toks += L_q
                else:
                    decode_toks += L_q
                # 3. Sync SubQuad online index up to `q_start_pos` using HostKVSliceView (never touches evicted GPU!)
                st, idx = subq_manager._get_or_create_index(
                    rid,
                    visit_idx,
                    num_kv_heads=H_kv,
                    group_size=G,
                    head_dim=D,
                    device=device,
                    max_tokens=max(subq_manager.cfg.max_model_len, seq_len),
                )
                prefix_end = q_start_pos
                if prefix_end < idx.filled_tokens:
                    idx.reset()
                view_k, view_v = offload_manager.make_host_slice_views(
                    slab, seq_len=prefix_end, out_device=device, out_dtype=k_cache.dtype
                )
                chunk_tok = 16384
                while idx.filled_tokens < prefix_end:
                    s0 = idx.filled_tokens
                    s1 = min(s0 + chunk_tok, prefix_end)
                    k_chunk = slab.read_range(
                        s0, s1, which="k", out_device=device, out_dtype=k_cache.dtype
                    ).unsqueeze(0)
                    idx.append_chunk(k_chunk, start_pos=s0, full_k=view_k, full_v=view_v)
                st.max_seen_seq_len = max(st.max_seen_seq_len, int(prefix_end))

                eff_top_k = (
                    subq_manager.cfg.prefill_top_k_tokens
                    if (use_prefill_gran and subq_manager.cfg.prefill_top_k_tokens is not None)
                    else subq_manager.cfg.top_k_tokens
                )
                k_pages = (eff_top_k + subq_manager.cfg.page_size - 1) // subq_manager.cfg.page_size
                r_gran = (
                    subq_manager.cfg.prefill_route_granularity
                    if use_prefill_gran
                    else subq_manager.cfg.decode_route_granularity
                )
                adapt_gran = subq_manager.cfg.adaptive_split_granularity if use_prefill_gran else 0
                eff_r_gran = (
                    adapt_gran
                    if (use_prefill_gran and adapt_gran > 0 and adapt_gran < r_gran and (r_gran % adapt_gran == 0))
                    else r_gran
                )
                step_q = max(r_gran, (subq_manager.cfg.route_chunk_q // r_gran) * r_gran)

                o_far = torch.zeros((1, H, L_q, D), device=device, dtype=torch.float32)
                l_far = torch.full((1, H, L_q), float("-inf"), device=device, dtype=torch.float32)
                q_5d_all = q_req.transpose(0, 1).contiguous().view(1, H_kv, G, L_q, D)

                if prefix_end > 0 and far_horizon_max > 0:
                    for sq0 in range(0, L_q, step_q):
                        sq1 = min(sq0 + step_q, L_q)
                        vlen_c = torch.clamp(
                            q_pos[sq0:sq1] - rel_ext + 1, min=0, max=min(prefix_end, far_horizon_max)
                        )
                        if int(vlen_c.max().item()) <= 0:
                            continue
                        q_c = q_5d_all[:, :, :, sq0:sq1, :]
                        kind, sel_ids, _sel_ok = idx.route_query_block(
                            q_c,
                            vlen_c,
                            k_pages=k_pages,
                            beam_clusters=subq_manager.cfg.beam_clusters,
                            rerank_pool_pages=0,
                            route_granularity=r_gran,
                            anchor_pages=subq_manager.cfg.anchor_pages,
                            scaling=float(scaling),
                            use_triton=subq_manager.cfg.use_triton,
                            adaptive_split_granularity=adapt_gran,
                            adaptive_split_overlap_thresh=subq_manager.cfg.adaptive_split_overlap_thresh,
                        )
                        if kind != "pages":
                            raise RuntimeError(f"Expected pure page routing ('pages'), got {kind!r}")
                        if int(sel_ids.shape[-1]) == 0:
                            continue
                        o_c, l_c = offload_manager.far_field_attention(
                            q_5d=q_c,
                            sel_page_ids=sel_ids,
                            valid_prefix_len=vlen_c,
                            scaling=float(scaling),
                            slab=slab,
                            clock_cache=clock_cache,
                            route_granularity=eff_r_gran,
                        )
                        if idx.barnes_hut_mode != "off":
                            o_bg, l_bg = idx.compute_barnes_hut_bg(
                                q_c,
                                sel_ids,
                                "pages",
                                vlen_c,
                                float(scaling),
                                k_pages=k_pages,
                                route_granularity=eff_r_gran,
                                full_k=view_k,
                                full_v=view_v,
                            )
                            o_c, l_c = _online_lse_merge(o_c, l_c, o_bg, l_bg)
                        o_far[:, :, sq0:sq1, :] = o_c
                        l_far[:, :, sq0:sq1] = l_c

                # Intra-chunk branch far-field `[prefix_end, far_horizon_max)` (guaranteed live in current chunk)
                if far_horizon_max > prefix_end:
                    o_br, l_br = _dense_band_from_host_or_gpu(
                        q_req,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        block_table=bt_r,
                        slab=slab,
                        q_positions=q_pos - rel_ext,
                        scaling=scaling,
                        key_start=prefix_end,
                        key_end=far_horizon_max,
                        rel_extent=None,
                        rel_bias_fn=None,
                        use_gpu_paged=True,
                        reject_null_block=offload_manager.cfg.reject_null_block_in_live_span,
                    )
                    o_far, l_far = _online_lse_merge(
                        o_far,
                        l_far,
                        o_br.transpose(0, 1).unsqueeze(0),
                        l_br.transpose(0, 1).unsqueeze(0),
                    )

                o_r, l_r = _online_lse_merge(
                    o_near,
                    l_near,
                    o_far[0].transpose(0, 1),
                    l_far[0].transpose(0, 1),
                )

            if sinks is not None:
                s_r = sinks[q0:q1].float()
                z_o = torch.zeros_like(o_r)
                o_r, l_r = _online_lse_merge(o_r, l_r, z_o, s_r)

            out_all[q0:q1] = o_r
            lse_all[q0:q1] = l_r

        tel = getattr(subq_manager, "telemetry", None)
        if tel is not None:
            tel.record_subq_step(
                prefill_tokens=prefill_toks,
                decode_tokens=decode_toks,
                dense_fallback_reqs=dense_reqs,
                capture_fallback=False,
                active_requests=len(offload_manager.active_request_ids()),
                max_seq_len=max_seq,
                index_bytes=subq_manager.total_index_bytes(),
            )
        return (out_all if return_fp32_out else out_all.to(q.dtype)), lse_all

    subq_manager.evict_request = _wrapped_evict
    subq_manager.sync_active_requests = _wrapped_sync
    subq_manager.clear = _wrapped_clear
    subq_manager.forward_global_attention = _wrapped_forward_global_attention
    subq_manager._basin_offload_always_route = True
    return {
        "evict_request": orig_evict,
        "sync_active_requests": orig_sync,
        "clear": orig_clear,
        "forward_global_attention": orig_fwd,
        "_basin_offload_always_route": orig_always_route,
    }


@torch.no_grad()
def _dense_band_from_host_or_gpu(
    q_req: torch.Tensor,
    *,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    slab: BasinSubQHostKVSlab,
    q_positions: torch.Tensor,
    scaling: float,
    key_start: int,
    key_end: int,
    rel_extent: int | None,
    rel_bias_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
    use_gpu_paged: bool,
    reject_null_block: bool = False,
    chunk_kv: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact causal dense attention over `[key_start, key_end)` from either bounded GPU pool or host slab."""
    L_q, H, D = (int(x) for x in q_req.shape)
    H_kv = int(k_cache.shape[2])
    G = H // H_kv
    device = q_req.device
    out = torch.zeros((L_q, H, D), device=device, dtype=torch.float32)
    lse = torch.full((L_q, H), float("-inf"), device=device, dtype=torch.float32)
    if L_q == 0 or key_end <= key_start:
        return out, lse

    q_pos = q_positions.to(device=device, dtype=torch.int64)
    q_f = q_req.float().view(L_q, H_kv, G, D)

    for k0 in range(key_start, key_end, max(1, int(chunk_kv))):
        k1 = min(k0 + max(1, int(chunk_kv)), key_end)
        if use_gpu_paged:
            k_span = _gather_paged_kv_range(
                k_cache, block_table, k0, k1, reject_null_block=reject_null_block
            ).float()
            v_span = _gather_paged_kv_range(
                v_cache, block_table, k0, k1, reject_null_block=reject_null_block
            ).float()
        else:
            k_span = slab.read_range(k0, k1, which="k", out_device=device, out_dtype=torch.float32)
            v_span = slab.read_range(k0, k1, which="v", out_device=device, out_dtype=torch.float32)
        k_pos = torch.arange(k0, k1, device=device, dtype=torch.int64)
        dist = q_pos.unsqueeze(1) - k_pos.unsqueeze(0)
        mask = dist >= 0
        if rel_extent is not None:
            mask = mask & (dist < int(rel_extent))
        if not bool(mask.any().item()):
            continue

        scores = torch.einsum("qhgd,hkd->qhgk", q_f, k_span) * float(scaling)
        if rel_bias_fn is not None:
            bias = rel_bias_fn(q_pos, k_pos)
            if bias.ndim == 3:
                bias = bias.view(L_q, H_kv, G, k1 - k0)
            scores = scores + bias.float()
        scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        m = scores.amax(dim=-1)
        has_any = torch.isfinite(m)
        safe_m = torch.where(has_any, m, torch.zeros_like(m))
        probs = torch.where(
            mask[:, None, None, :] & has_any.unsqueeze(-1),
            torch.exp(scores - safe_m.unsqueeze(-1)),
            0.0,
        )
        denom = probs.sum(dim=-1)
        o_blk = torch.einsum("qhgk,hkd->qhgd", probs, v_span) / denom.clamp(min=1e-30).unsqueeze(-1)
        o_blk = torch.where(has_any.unsqueeze(-1), o_blk, torch.zeros_like(o_blk)).reshape(L_q, H, D)
        l_blk = torch.where(
            has_any, safe_m + torch.log(denom.clamp(min=1e-30)), torch.full_like(m, float("-inf"))
        ).reshape(L_q, H)
        out, lse = _online_lse_merge(out, lse, o_blk, l_blk)

    return out, lse
