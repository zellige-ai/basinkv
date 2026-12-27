"""Unit and end-to-end tests for BasinKV Active Host-RAM KV Offload Bridge (`subq_host_kv_bridge.py`).

Tests:
  1. 4M-token VRAM & host-RAM footprint model (`estimate_subq_offload_memory`).
  2. Lazy chunked `BasinSubQHostKVSlab` (`none`, `int8`, `wht_int4`) + `HostKVSliceView` across chunk boundaries.
  3. Per-head `BasinSubQClockCache` hit rate, active-batch pinning, and multi-block auto-split exactness.
  4. Zero-fork `install_inkling2_global_swa_kv_hook` conversion & fail-closed `--enable-prefix-caching` guard.
  5. Live integration with real `subq_s2_plugin.VllmPagedSubQIndexManager` + `CausalStreamingSubQIndex`
     (Barnes-Hut `C1v`) where all GPU blocks older than `gpu_local_window` are poisoned with NaN between
     chunks, proving zero access to evicted GPU KV and exact numerical parity (`none` / `int8` / `wht_int4`).
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from oasiskv.integrations.vllm.subq_host_kv_bridge import (
    BasinSubQClockCache,
    BasinSubQHostKVSlab,
    BasinSubQOffloadConfig,
    BasinSubQOffloadManager,
    attach_basin_offload_to_subq_manager,
    estimate_subq_offload_memory,
    hot_sparse_gather_attn_fwd,
    install_inkling2_global_swa_kv_hook,
)

def _load_subq_s2_plugin_module() -> Any | None:
    """Import optional `subq_s2_plugin` if installed or pointed to via `SUBQ_S2_PLUGIN_DIR`."""
    env_dir = os.environ.get("SUBQ_S2_PLUGIN_DIR", "").strip()
    if env_dir:
        pkg_dir = Path(env_dir)
        if pkg_dir.is_dir() and str(pkg_dir) not in sys.path:
            sys.path.insert(0, str(pkg_dir))
    try:
        return importlib.import_module("subq_s2_plugin.vllm_subq_s2_plugin")
    except ImportError:
        return None


_SUBQ_S2_PLUGIN_MOD = _load_subq_s2_plugin_module()


def _reference_sparse_attn(
    q_5d: torch.Tensor,         # [1, H_kv, G, L_q, D]
    k_full: torch.Tensor,       # [H_kv, N_tok, D]
    v_full: torch.Tensor,       # [H_kv, N_tok, D]
    sel_ids: torch.Tensor,      # [1, H_kv, n_blk, K_pages]
    vlen: torch.Tensor,         # [L_q]
    scaling: float,
    page_size: int,
    route_granularity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, H_kv, G, L_q, D = (int(x) for x in q_5d.shape)
    out = torch.zeros((1, H_kv, G, L_q, D), dtype=torch.float32)
    lse = torch.full((1, H_kv, G, L_q), float("-inf"), dtype=torch.float32)
    for h in range(H_kv):
        for q_i in range(L_q):
            bi = q_i // route_granularity
            vl = int(vlen[q_i].item())
            toks: list[int] = []
            for pg in sel_ids[0, h, bi].tolist():
                if pg >= 0:
                    for off in range(page_size):
                        t = pg * page_size + off
                        if t < vl:
                            toks.append(t)
            if not toks:
                continue
            t_idx = torch.tensor(toks, dtype=torch.int64)
            k_sel = k_full[h, t_idx].float()  # [M, D]
            v_sel = v_full[h, t_idx].float()
            q_vec = q_5d[0, h, :, q_i, :].float()  # [G, D]
            scores = (q_vec @ k_sel.t()) * scaling  # [G, M]
            m = scores.amax(dim=-1)
            probs = torch.exp(scores - m.unsqueeze(-1))
            denom = probs.sum(dim=-1)
            out[0, h, :, q_i, :] = (probs @ v_sel) / denom.unsqueeze(-1)
            lse[0, h, :, q_i] = m + torch.log(denom)
    return out.reshape(1, H_kv * G, L_q, D), lse.reshape(1, H_kv * G, L_q)


def test_estimate_4m_memory_footprint_fits_48gb_gpu() -> None:
    est_int8 = estimate_subq_offload_memory(seq_len=4_000_000, pcie_quant="int8")
    est_wht4 = estimate_subq_offload_memory(seq_len=4_000_000, pcie_quant="wht_int4")
    est_none = estimate_subq_offload_memory(seq_len=4_000_000, pcie_quant="none")

    assert est_int8["baseline_global_kv_gpu_gib"] == pytest.approx(122.07, abs=0.2)
    assert est_int8["gpu_local_window_kv_gib"] < 0.1
    assert est_int8["gpu_clock_hot_kv_gib"] == pytest.approx(1.0, abs=0.02)
    assert est_int8["gpu_total_est_gib"] < 26.0  # comfortably fits on a 48 GB GPU!
    assert est_int8["gpu_kv_reduction_x"] > 110.0
    assert 60.0 < est_int8["offloaded_host_kv_gib"] < 65.0
    assert 31.0 < est_wht4["offloaded_host_kv_gib"] < 34.0
    assert est_none["offloaded_host_kv_gib"] == pytest.approx(122.07, abs=0.2)
    # Tight 512-page preset still achieves >350x GPU KV reduction
    est_512 = estimate_subq_offload_memory(seq_len=4_000_000, pcie_quant="int8", hot_pages_per_head=512)
    assert est_512["gpu_clock_hot_kv_gib"] == pytest.approx(0.25, abs=0.02)
    assert est_512["gpu_kv_reduction_x"] > 350.0


@pytest.mark.parametrize("pcie_quant", ["none", "int8", "wht_int4"])
def test_host_kv_slab_lazy_chunks_and_slice_view(pcie_quant: str) -> None:
    torch.manual_seed(123)
    H_kv, D, PS = 4, 64, 16
    # Use tiny chunk_pages=3 (48 tokens/chunk) to stress cross-chunk writes and reads.
    slab = BasinSubQHostKVSlab(
        num_kv_heads=H_kv,
        head_dim=D,
        page_size=PS,
        chunk_pages=3,
        pcie_quant=pcie_quant,
        kv_dtype=torch.bfloat16,
        pin_memory=False,
    )
    assert slab.host_bytes() == 0

    k_full = torch.randn((H_kv, 137, D), dtype=torch.bfloat16)
    v_full = torch.randn((H_kv, 137, D), dtype=torch.bfloat16)
    # Write in unaligned chunks spanning chunk boundaries (0..35, 35..100, 100..137).
    slab.write_range(k_full[:, :35], v_full[:, :35], 0)
    assert len(slab._chunks) == 1
    slab.write_range(k_full[:, 35:100], v_full[:, 35:100], 35)
    assert len(slab._chunks) == 3
    slab.write_range(k_full[:, 100:137], v_full[:, 100:137], 100)
    assert slab.filled_tokens == 137
    assert slab.host_bytes() > 0

    mgr = BasinSubQOffloadManager(BasinSubQOffloadConfig(pcie_quant=pcie_quant, page_size=PS, host_chunk_pages=3))
    vk, vv = mgr.make_host_slice_views(slab, seq_len=137, out_device=torch.device("cpu"), out_dtype=torch.bfloat16)
    k_sub = vk[0, :, 20:115, :]
    v_sub = vv[0, :, 20:115, :]
    assert tuple(k_sub.shape) == (H_kv, 95, D)
    if pcie_quant == "none":
        assert torch.equal(k_sub, k_full[:, 20:115])
        assert torch.equal(v_sub, v_full[:, 20:115])
    else:
        cos_k = torch.nn.functional.cosine_similarity(k_sub.float().reshape(-1), k_full[:, 20:115].float().reshape(-1), dim=0).item()
        cos_v = torch.nn.functional.cosine_similarity(v_sub.float().reshape(-1), v_full[:, 20:115].float().reshape(-1), dim=0).item()
        min_cos = 0.9995 if pcie_quant == "int8" else 0.955
        assert cos_k > min_cos and cos_v > min_cos

    # Page reads across multiple chunks.
    kp, vp, hbytes = slab.read_head_pages(2, [0, 3, 5, 7], out_device=torch.device("cpu"), out_dtype=torch.bfloat16)
    assert tuple(kp.shape) == (4, PS, D) and hbytes > 0
    if pcie_quant == "none":
        assert torch.equal(kp[1], k_full[2, 48:64])
        assert torch.equal(vp[3], v_full[2, 112:128])


def test_clock_cache_locality_pinning_and_autosplit_exactness() -> None:
    """Verify CLOCK hit rate on repeated decode pages and exact multi-block auto-split when union > W_pages."""
    torch.manual_seed(77)
    H_kv, G, D, PS = 2, 3, 64, 16
    n_pages = 20
    n_tok = n_pages * PS
    k_full = torch.randn((H_kv, n_tok, D), dtype=torch.bfloat16)
    v_full = torch.randn((H_kv, n_tok, D), dtype=torch.bfloat16)

    slab = BasinSubQHostKVSlab(
        num_kv_heads=H_kv, head_dim=D, page_size=PS, chunk_pages=8, pcie_quant="none", pin_memory=False
    )
    slab.write_range(k_full, v_full, 0)

    # Deliberately tight W_pages=6 with K_pages=4 so a 4-block prefill union (>6 unique pages) MUST auto-split!
    cfg = BasinSubQOffloadConfig(
        pcie_quant="none",
        page_size=PS,
        hot_pages_per_head=6,
        gpu_local_window=1024,
        pin_host_memory=False,
        use_triton=False,
    )
    mgr = BasinSubQOffloadManager(cfg)
    cc = BasinSubQClockCache(
        num_kv_heads=H_kv,
        head_dim=D,
        page_size=PS,
        hot_pages_per_head=6,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )

    # Multi-block prefill (L_q=8, r_gran=2 -> n_blk=4, K_pages=4, union=16 unique pages > W=6).
    q_5d = torch.randn((1, H_kv, G, 8, D), dtype=torch.bfloat16)
    sel_ids = torch.tensor(
        [
            [
                [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, -1]],
                [[15, 14, 13, 12], [11, 10, 9, 8], [7, 6, 5, 4], [3, 2, 1, 0]],
            ]
        ],
        dtype=torch.int32,
    )
    vlen = torch.tensor([n_tok - 5] * 8, dtype=torch.int64)
    scaling = D**-0.5

    out_off, lse_off = mgr.far_field_attention(
        q_5d=q_5d,
        sel_page_ids=sel_ids,
        valid_prefix_len=vlen,
        scaling=scaling,
        slab=slab,
        clock_cache=cc,
        route_granularity=2,
    )
    out_ref, lse_ref = _reference_sparse_attn(q_5d, k_full, v_full, sel_ids, vlen, scaling, PS, 2)
    assert torch.allclose(out_off, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lse_off, lse_ref, atol=1e-5, rtol=1e-5)
    assert cc.stats.evictions > 0

    # Temporal-locality decode steps: 5 steps reusing 3/4 of the same pages -> high CLOCK hit rate!
    cc.reset()
    cc.stats = type(cc.stats)()
    q_dec = torch.randn((1, H_kv, G, 1, D), dtype=torch.bfloat16)
    dec_vlen = torch.tensor([n_tok], dtype=torch.int64)
    for step in range(5):
        p_dec = torch.tensor(
            [[[[0, 1, 2, 3 + (step % 2)]], [[10, 11, 12, 13 + (step % 2)]]]],
            dtype=torch.int32,
        )
        o_d, l_d = mgr.far_field_attention(
            q_5d=q_dec,
            sel_page_ids=p_dec,
            valid_prefix_len=dec_vlen,
            scaling=scaling,
            slab=slab,
            clock_cache=cc,
            route_granularity=1,
        )
        o_r, l_r = _reference_sparse_attn(q_dec, k_full, v_full, p_dec, dec_vlen, scaling, PS, 1)
        assert torch.allclose(o_d, o_r, atol=1e-5, rtol=1e-5)
        assert torch.allclose(l_d, l_r, atol=1e-5, rtol=1e-5)
    # 40 total lookups, only 10 unique misses (5 per head) -> 75% hit rate!
    assert cc.stats.lookups == 40
    assert cc.stats.misses == 10
    assert cc.stats.hit_rate == pytest.approx(0.75)


def test_zero_fork_global_swa_kv_hook_and_prefix_cache_guard() -> None:
    """Verify global Inkling2 layers convert to bounded SlidingWindowManager while local layers stay untouched,
    using upstream vLLM 0.36.0 KVCacheLayerConfig shape (`.spec`, NOT `.kv_cache_spec`).
    """
    calls: list[tuple[str, Any, int | None]] = []

    class _FakeSWAMgr:
        @staticmethod
        def layer_config(spec: Any, *, sliding_window: int) -> Any:
            calls.append(("swa", spec, sliding_window))
            return SimpleNamespace(manager="SlidingWindowManager", sliding_window=sliding_window, spec=spec)

    orig_global_spec = SimpleNamespace(name="global_spec", block_size=16)
    orig_local_spec = SimpleNamespace(name="local_spec", block_size=16)
    orig_pass_global_spec = SimpleNamespace(name="pass_global_spec", block_size=16)
    orig_pass_local_spec = SimpleNamespace(name="pass_local_spec", block_size=16)

    class _FakeAttn:
        def __init__(self, is_local: bool) -> None:
            self.is_local = is_local

        def get_kv_cache_config(self, vllm_config: Any) -> Any:
            if self.is_local:
                return SimpleNamespace(manager="SlidingWindowManager", sliding_window=1024, spec=orig_local_spec)
            return SimpleNamespace(manager="FullAttentionManager", sliding_window=None, spec=orig_global_spec)

    class _FakePassCache:
        def __init__(self, sliding_window: int | None) -> None:
            self.sliding_window = sliding_window

        def get_kv_cache_config(self, vllm_config: Any) -> Any:
            if self.sliding_window is not None:
                return SimpleNamespace(
                    manager="SlidingWindowManager", sliding_window=self.sliding_window, spec=orig_pass_local_spec
                )
            return SimpleNamespace(manager="FullAttentionManager", sliding_window=None, spec=orig_pass_global_spec)

    install_inkling2_global_swa_kv_hook(
        _FakeAttn,
        _FakePassCache,
        gpu_local_window=2048,
        sliding_window_manager_cls=_FakeSWAMgr,
    )

    vcfg_ok = SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False))
    vcfg_bad = SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=True))

    # Global layers & global pass caches convert to bounded SlidingWindowManager(2048) with exact `.spec` identity!
    g_cfg = _FakeAttn(is_local=False).get_kv_cache_config(vcfg_ok)
    gp_cfg = _FakePassCache(sliding_window=None).get_kv_cache_config(vcfg_ok)
    assert g_cfg.manager == "SlidingWindowManager" and g_cfg.sliding_window == 2048
    assert g_cfg.spec is orig_global_spec and g_cfg.spec.block_size == 16
    assert gp_cfg.manager == "SlidingWindowManager" and gp_cfg.sliding_window == 2048
    assert gp_cfg.spec is orig_pass_global_spec and gp_cfg.spec.block_size == 16

    # Local SWA layers & pass caches remain unchanged at window=1024
    l_cfg = _FakeAttn(is_local=True).get_kv_cache_config(vcfg_ok)
    lp_cfg = _FakePassCache(sliding_window=1024).get_kv_cache_config(vcfg_ok)
    assert l_cfg.sliding_window == 1024 and l_cfg.spec is orig_local_spec
    assert lp_cfg.sliding_window == 1024 and lp_cfg.spec is orig_pass_local_spec

    # Enabling vLLM local prefix caching MUST fail closed on global layers!
    with pytest.raises(RuntimeError, match="no-enable-prefix-caching"):
        _FakeAttn(is_local=False).get_kv_cache_config(vcfg_bad)


@pytest.mark.skipif(_SUBQ_S2_PLUGIN_MOD is None, reason="Optional subq_s2_plugin package not installed (set SUBQ_S2_PLUGIN_DIR)")
@pytest.mark.parametrize("pcie_quant", ["none", "int8", "wht_int4"])
def test_end_to_end_real_subq_s2_plugin_with_evicted_gpu_blocks_poisoned(pcie_quant: str) -> None:
    """End-to-end integration against the REAL `subq_s2_plugin.VllmPagedSubQIndexManager` +
    `CausalStreamingSubQIndex` (Barnes-Hut `C1v`).

    Runs 3 prefill chunks + 3 decode steps on two side-by-side managers:
      - Reference: full GPU KV pool with all blocks intact.
      - Offloaded: BasinKV host KV slab + bounded GPU CLOCK cache, where EVERY GPU block older
        than `gpu_local_window` is OVERWRITTEN WITH NaN between steps!
    Proves zero reads of evicted GPU blocks, exact numerical parity (`none`), high cosine parity
    (`int8` / `wht_int4`), CLOCK hits on decode, and zero leaked memory on eviction.
    """
    assert _SUBQ_S2_PLUGIN_MOD is not None
    subq_mod = _SUBQ_S2_PLUGIN_MOD

    torch.manual_seed(2026)
    H_kv, G, D, PS = 2, 3, 64, 16
    H = H_kv * G
    rel_ext = 64
    gpu_win = 128  # GPU only retains last 128 tokens (8 blocks); older blocks get poisoned with NaN!
    total_prefill = 512
    chunk_sz = 128
    n_decode = 3
    total_toks = total_prefill + n_decode
    total_blocks = (total_toks + PS - 1) // PS + 4

    # Ground-truth KV stream with realistic page-level semantic clusters (matches real LLM keys so
    # online k-means routing isn't chasing pure isotropic Gaussian ties under 4-bit quantization).
    # Physical block 0 is reserved as vLLM's null_block (poisoned to NaN); real pages use blocks 1..N.
    centroids_k = torch.randn((8, H_kv, D)) * 1.5
    centroids_v = torch.randn((8, H_kv, D)) * 1.5
    k_truth = torch.full((total_blocks + 1, PS, H_kv, D), float("nan"), dtype=torch.bfloat16)
    v_truth = torch.full((total_blocks + 1, PS, H_kv, D), float("nan"), dtype=torch.bfloat16)
    for b in range(total_blocks):
        cid = b % 8
        k_truth[b + 1] = (centroids_k[cid].unsqueeze(0) + 0.3 * torch.randn((PS, H_kv, D))).to(torch.bfloat16)
        v_truth[b + 1] = (centroids_v[cid].unsqueeze(0) + 0.3 * torch.randn((PS, H_kv, D))).to(torch.bfloat16)
    bt_ref = torch.arange(1, total_blocks + 1, dtype=torch.int32).unsqueeze(0)

    # Full-GPU reference cache (never evicted) vs bounded-GPU cache (older blocks poisoned to NaN!)
    k_gpu_ref = k_truth.clone()
    v_gpu_ref = v_truth.clone()
    k_gpu_bounded = torch.full_like(k_truth, float("nan"))
    v_gpu_bounded = torch.full_like(v_truth, float("nan"))

    subq_cfg = subq_mod.SubQS2Config(
        max_model_len=1024,
        min_subq_seq_len=192,
        rel_extent=rel_ext,
        page_size=PS,
        cluster_mode="semantic_online",
        num_clusters=8,
        bootstrap_pages=8,
        commit_lag_pages=4,
        beam_clusters=4,
        top_k_tokens=128,  # 8 pages
        prefill_route_granularity=32,
        decode_route_granularity=1,
        anchor_pages=2,
        barnes_hut_mode="c1v",
        barnes_hut_max_var_nats=4.5,
        use_triton=False,
        seed=42,
    )
    mgr_ref = subq_mod.VllmPagedSubQIndexManager(None, cfg=subq_cfg)
    mgr_off = subq_mod.VllmPagedSubQIndexManager(None, cfg=subq_cfg)

    offload_cfg = BasinSubQOffloadConfig(
        pcie_quant=pcie_quant,
        page_size=PS,
        gpu_local_window=gpu_win,
        hot_pages_per_head=12,  # >= 8 routed pages
        host_chunk_pages=8,
        rel_extent=rel_ext,
        pin_host_memory=False,
        use_triton=False,
    )
    offload_mgr = BasinSubQOffloadManager(offload_cfg)
    attach_basin_offload_to_subq_manager(mgr_off, offload_mgr)

    scaling = D**-0.5
    steps: list[tuple[int, int, bool]] = [
        (0, 128, True),
        (128, 256, True),
        (256, 384, True),
        (384, 512, True),
        (512, 513, False),
        (513, 514, False),
        (514, 515, False),
    ]

    for start_t, end_t, is_pf in steps:
        L_q = end_t - start_t
        q_step = (
            centroids_k[start_t % 8].repeat_interleave(G, dim=0).unsqueeze(0)
            + 0.5 * torch.randn((L_q, H, D))
        ).to(torch.bfloat16)
        sinks_step = torch.randn((L_q, H), dtype=torch.bfloat16) * 0.2

        # Simulate SlidingWindowManager on the bounded GPU pool:
        # 1. Poison ALL blocks (incl. null_block=0) with NaN and null out evicted block_table slots!
        # 2. Populate ONLY the live window `[max(0, start_t - gpu_win), end_t)`!
        k_gpu_bounded.fill_(float("nan"))
        v_gpu_bounded.fill_(float("nan"))
        live_b0 = max(0, start_t - gpu_win) // PS
        live_b1 = (end_t + PS - 1) // PS
        k_gpu_bounded[live_b0 + 1 : live_b1 + 1].copy_(k_truth[live_b0 + 1 : live_b1 + 1])
        v_gpu_bounded[live_b0 + 1 : live_b1 + 1].copy_(v_truth[live_b0 + 1 : live_b1 + 1])
        bt_bounded = bt_ref.clone()
        if live_b0 > 0:
            bt_bounded[:, :live_b0] = 0  # vLLM SlidingWindowManager nulls evicted prefix slots

        o_ref, l_ref = mgr_ref.forward_global_attention(
            q=q_step,
            kv_cache=(k_gpu_ref, v_gpu_ref),
            block_tables=bt_ref,
            seq_lens=[end_t],
            query_start_loc=[0, L_q],
            req_ids=["req-4m"],
            visit_idx=5,
            scaling=scaling,
            sinks=sinks_step,
            is_prefill_flags=[is_pf],
            return_fp32_out=True,
        )
        o_off, l_off = mgr_off.forward_global_attention(
            q=q_step,
            kv_cache=(k_gpu_bounded, v_gpu_bounded),
            block_tables=bt_bounded,
            seq_lens=[end_t],
            query_start_loc=[0, L_q],
            req_ids=["req-4m"],
            visit_idx=5,
            scaling=scaling,
            sinks=sinks_step,
            is_prefill_flags=[is_pf],
            return_fp32_out=True,
        )

        assert torch.isfinite(o_off).all() and torch.isfinite(l_off).all(), (
            f"Non-finite output at step [{start_t}, {end_t}) — leaked evicted NaN GPU block!"
        )
        if pcie_quant == "none":
            assert torch.allclose(o_off, o_ref, atol=1e-4, rtol=1e-4), (
                f"Parity mismatch at [{start_t}, {end_t}): max_diff={(o_off - o_ref).abs().max().item()}"
            )
            assert torch.allclose(l_off, l_ref, atol=1e-4, rtol=1e-4)
        else:
            cos = torch.nn.functional.cosine_similarity(
                o_off.reshape(-1), o_ref.reshape(-1), dim=0
            ).item()
            min_cos = 0.9995 if pcie_quant == "int8" else 0.995
            assert cos > min_cos, f"Low cos={cos:.5f} for {pcie_quant} at [{start_t}, {end_t})"

    # Verify CLOCK cache served decode hits & host slab is populated
    stats = offload_mgr.aggregate_clock_stats()
    assert stats.lookups > 0 and stats.hits > 0, f"Expected CLOCK cache hits across steps, got {stats}"
    assert offload_mgr.total_host_bytes() > 0
    assert offload_mgr.total_gpu_hot_bytes() > 0

    # Verify request eviction immediately frees BOTH host slabs AND GPU CLOCK slabs!
    mgr_off.evict_request("req-4m")
    assert offload_mgr.active_request_ids() == ()
    assert offload_mgr.total_host_bytes() == 0
    assert offload_mgr.total_gpu_hot_bytes() == 0


def test_multi_visit_step0_does_not_wipe_prior_visit_and_gap_fails_closed() -> None:
    """Verify two global visits on the same req_id survive step 0 without cross-visit eviction,
    and non-contiguous KV ingestion gaps fail closed instead of silently reading zeros.
    """
    torch.manual_seed(99)
    H_kv, G, D, PS = 2, 2, 64, 16
    H = H_kv * G
    k_cache = torch.randn((33, PS, H_kv, D), dtype=torch.bfloat16)
    v_cache = torch.randn((33, PS, H_kv, D), dtype=torch.bfloat16)
    bt = torch.arange(1, 33, dtype=torch.int32).unsqueeze(0)

    class _FakeSubQManager:
        def __init__(self) -> None:
            self.cfg = SimpleNamespace(page_size=PS, rel_extent=64, min_subq_seq_len=1024)
            self._lock = threading.RLock()
            self._requests: dict[str, Any] = {}
            self.telemetry = None

        def evict_request(self, req_id: str) -> bool:
            return self._requests.pop(req_id, None) is not None

        def sync_active_requests(self, live: Any) -> int:
            return 0

        def clear(self) -> None:
            self._requests.clear()

        def total_index_bytes(self) -> int:
            return 0

        def forward_global_attention(self, **kwargs: Any) -> Any:
            raise AssertionError("should be wrapped")

    import threading

    fake_subq = _FakeSubQManager()
    offload_mgr = BasinSubQOffloadManager(
        BasinSubQOffloadConfig(
            pcie_quant="none",
            page_size=PS,
            gpu_local_window=128,
            hot_pages_per_head=8,
            rel_extent=64,
            pin_host_memory=False,
            use_triton=False,
            max_active_requests=1,
        )
    )
    attach_basin_offload_to_subq_manager(fake_subq, offload_mgr)
    assert getattr(fake_subq, "_basin_offload_always_route", False) is True

    # Step 0 across TWO visits (5 and 11) for the SAME req_id: visit 11 must NOT wipe visit 5!
    q0 = torch.randn((64, H, D), dtype=torch.bfloat16)
    fake_subq.forward_global_attention(
        q=q0, kv_cache=(k_cache, v_cache), block_tables=bt, seq_lens=[64],
        query_start_loc=[0, 64], req_ids=["r-multi"], visit_idx=5, scaling=D**-0.5,
    )
    fake_subq.forward_global_attention(
        q=q0, kv_cache=(k_cache, v_cache), block_tables=bt, seq_lens=[64],
        query_start_loc=[0, 64], req_ids=["r-multi"], visit_idx=11, scaling=D**-0.5,
    )
    st = offload_mgr._requests["r-multi"]
    assert st.host_slabs_by_visit[5].filled_tokens == 64
    assert st.host_slabs_by_visit[11].filled_tokens == 64

    # Non-contiguous gap (skipping [64, 128) and jumping straight to [128, 192)) MUST fail closed!
    with pytest.raises(RuntimeError, match="non-contiguous KV ingestion gap"):
        fake_subq.forward_global_attention(
            q=q0, kv_cache=(k_cache, v_cache), block_tables=bt, seq_lens=[192],
            query_start_loc=[0, 64], req_ids=["r-multi"], visit_idx=5, scaling=D**-0.5,
        )

    # Active request capacity exhaustion (max_active_requests=1) MUST fail closed instead of evicting r-multi!
    with pytest.raises(RuntimeError, match="active request capacity reached"):
        fake_subq.forward_global_attention(
            q=q0, kv_cache=(k_cache, v_cache), block_tables=bt, seq_lens=[64],
            query_start_loc=[0, 64], req_ids=["r-second"], visit_idx=5, scaling=D**-0.5,
        )
    assert "r-multi" in offload_mgr.active_request_ids()

    # Physical block 0 (vLLM null_block) inside a live span MUST fail closed!
    bt_null_live = bt.clone()
    bt_null_live[0, 4] = 0
    with pytest.raises(ValueError, match="Out-of-bounds physical block IDs"):
        fake_subq.forward_global_attention(
            q=q0, kv_cache=(k_cache, v_cache), block_tables=bt_null_live, seq_lens=[128],
            query_start_loc=[0, 64], req_ids=["r-multi"], visit_idx=5, scaling=D**-0.5,
        )


def test_partial_page_clock_invalidation_and_kernel_bounds_validation() -> None:
    """Verify extending a previously cached partial page invalidates CLOCK (no stale zeros),
    and hot_sparse_gather_attn_fwd validates routing dimensions and slot bounds before dispatch.
    """
    torch.manual_seed(55)
    H_kv, G, D, PS = 2, 2, 32, 16
    k_cache = torch.randn((5, PS, H_kv, D), dtype=torch.bfloat16)
    v_cache = torch.randn((5, PS, H_kv, D), dtype=torch.bfloat16)
    bt = torch.tensor([1, 2, 3, 4], dtype=torch.int32)

    mgr = BasinSubQOffloadManager(
        BasinSubQOffloadConfig(
            pcie_quant="none", page_size=PS, gpu_local_window=64, hot_pages_per_head=4,
            rel_extent=32, pin_host_memory=False, use_triton=False,
        )
    )
    # Ingest 1 token of page 0, fetch page 0 into CLOCK, then extend page 0 with tokens [1, 16)
    slab, cc, _ = mgr.ingest_paged_chunk(
        req_id="r", visit_idx=5, k_cache=k_cache, v_cache=v_cache, block_table=bt, start_tok=0, end_tok=1
    )
    sel = torch.zeros((1, H_kv, 1, 1), dtype=torch.int32)
    cc.resolve_and_fetch(sel, slab)
    slab, cc, _ = mgr.ingest_paged_chunk(
        req_id="r", visit_idx=5, k_cache=k_cache, v_cache=v_cache, block_table=bt, start_tok=1, end_tok=16
    )
    slots = cc.resolve_and_fetch(sel, slab)
    # Token 1..15 in CLOCK must match k_cache[1, 1:16], NOT stale zeros!
    for h in range(H_kv):
        s = int(slots[0, h, 0, 0].item())
        assert torch.equal(cc.hot_k[h, s], k_cache[1, :, h, :])

    # Invalid routing rows / out-of-bounds slot IDs must fail loudly before Triton/PyTorch dispatch
    q_5d = torch.randn((1, H_kv, G, 4, D), dtype=torch.bfloat16)
    vlen = torch.tensor([16, 16, 16, 16], dtype=torch.int64)
    with pytest.raises(ValueError, match="Routing rows"):
        hot_sparse_gather_attn_fwd(
            q_5d, cc.hot_k, cc.hot_v,
            torch.zeros((1, H_kv, 1, 1), dtype=torch.int32),
            torch.zeros((1, H_kv, 1, 1), dtype=torch.int32),
            vlen, D**-0.5, page_size=PS, route_granularity=2, use_triton=False,
        )
    with pytest.raises(ValueError, match="out of bounds"):
        hot_sparse_gather_attn_fwd(
            q_5d, cc.hot_k, cc.hot_v,
            torch.full((1, H_kv, 2, 1), 99, dtype=torch.int32),
            torch.zeros((1, H_kv, 2, 1), dtype=torch.int32),
            vlen, D**-0.5, page_size=PS, route_granularity=2, use_triton=False,
        )


@pytest.mark.skipif(_SUBQ_S2_PLUGIN_MOD is None, reason="Optional subq_s2_plugin package not installed (set SUBQ_S2_PLUGIN_DIR)")
def test_real_subq_rollback_multivisit_and_boundary_page_over_w_pages() -> None:
    """Regression test against REAL `VllmPagedSubQIndexManager` covering Astra P0 #3, P1 #4, and P1 #5:
      - P0 #3: rollback through dense branch immediately invalidates stale SubQ routing/Barnes-Hut state.
      - P1 #4: two global visits (5 and 11) on an indexed first chunk (`indexes_by_visit` attribute).
      - P1 #5: `hot_pages_per_head == K_pages` (8) when router appends boundary page -> 9 routed pages.
    """
    assert _SUBQ_S2_PLUGIN_MOD is not None
    subq_mod = _SUBQ_S2_PLUGIN_MOD

    torch.manual_seed(314)
    H_kv, G, D, PS = 2, 2, 64, 16
    H, rel_ext = H_kv * G, 64
    n_blk = 20
    k_a = torch.randn((n_blk + 1, PS, H_kv, D), dtype=torch.bfloat16)
    v_a = torch.randn((n_blk + 1, PS, H_kv, D), dtype=torch.bfloat16)
    k_b = k_a.clone()
    v_b = v_a.clone()
    # Overwrite logical tokens [32, 192) (physical blocks 3..12) with completely different KV!
    k_b[3:13] = torch.randn((10, PS, H_kv, D), dtype=torch.bfloat16) * 2.0
    v_b[3:13] = torch.randn((10, PS, H_kv, D), dtype=torch.bfloat16) * 2.0
    bt = torch.arange(1, n_blk + 1, dtype=torch.int32).unsqueeze(0)

    subq_cfg = subq_mod.SubQS2Config(
        max_model_len=1024, min_subq_seq_len=192, rel_extent=rel_ext, page_size=PS,
        cluster_mode="semantic_online", num_clusters=4, bootstrap_pages=4, commit_lag_pages=2,
        beam_clusters=2, top_k_tokens=128, prefill_route_granularity=32, decode_route_granularity=1,
        anchor_pages=1, barnes_hut_mode="c1v", use_triton=False, seed=7,
    )
    # Deliberately set hot_pages_per_head == K_pages == 8 to stress P1 #5 (router adds 9th boundary page at token 193)!
    off_cfg = BasinSubQOffloadConfig(
        pcie_quant="none", page_size=PS, gpu_local_window=128, hot_pages_per_head=8,
        host_chunk_pages=8, rel_extent=rel_ext, pin_host_memory=False, use_triton=False,
    )

    mgr_rolled = subq_mod.VllmPagedSubQIndexManager(None, cfg=subq_cfg)
    off_rolled = BasinSubQOffloadManager(off_cfg)
    attach_basin_offload_to_subq_manager(mgr_rolled, off_rolled)

    # P1 #4: Two global visits (5 and 11) on an indexed first chunk (seq_len == min_subq_seq_len == 192)
    q192 = torch.randn((192, H, D), dtype=torch.bfloat16)
    mgr_rolled.forward_global_attention(
        q=q192, kv_cache=(k_a, v_a), block_tables=bt, seq_lens=[192],
        query_start_loc=[0, 192], req_ids=["r"], visit_idx=5, scaling=D**-0.5, is_prefill_flags=[True],
    )
    mgr_rolled.forward_global_attention(
        q=q192, kv_cache=(k_a, v_a), block_tables=bt, seq_lens=[192],
        query_start_loc=[0, 192], req_ids=["r"], visit_idx=11, scaling=D**-0.5, is_prefill_flags=[True],
    )
    # Populate visit 5's SubQ index through 192 via a decode step at 193 (ALSO exercises P1 #5: 9 routed pages > W=8!)
    q1 = torch.randn((1, H, D), dtype=torch.bfloat16)
    o_dec_9p, l_dec_9p = mgr_rolled.forward_global_attention(
        q=q1, kv_cache=(k_a, v_a), block_tables=bt, seq_lens=[193],
        query_start_loc=[0, 1], req_ids=["r"], visit_idx=5, scaling=D**-0.5, is_prefill_flags=[False],
        return_fp32_out=True,
    )
    assert torch.isfinite(o_dec_9p).all() and torch.isfinite(l_dec_9p).all()

    # P0 #3 + Astra R2 P1: First attempt rollback to token 32 with a REJECTED null block in live span!
    # The failed ingestion must leave slab.filled_tokens intact so the subsequent retry at token 32
    # still triggers rollback and invalidates the stale SubQ index before branching!
    q_ov = torch.randn((159, H, D), dtype=torch.bfloat16)
    bt_bad = bt.clone()
    bt_bad[0, 3] = 0
    with pytest.raises(ValueError, match="Out-of-bounds physical block IDs"):
        mgr_rolled.forward_global_attention(
            q=q_ov, kv_cache=(k_b, v_b), block_tables=bt_bad, seq_lens=[191],
            query_start_loc=[0, 159], req_ids=["r"], visit_idx=5, scaling=D**-0.5, is_prefill_flags=[True],
        )

    # Now retry rollback via DENSE branch [32, 191) with valid block table + new KV k_b/v_b,
    # then resume SPARSE attention at token 192..193 and compare against a fresh reference!
    mgr_rolled.forward_global_attention(
        q=q_ov, kv_cache=(k_b, v_b), block_tables=bt, seq_lens=[191],
        query_start_loc=[0, 159], req_ids=["r"], visit_idx=5, scaling=D**-0.5, is_prefill_flags=[True],
    )
    q_step_192 = torch.randn((2, H, D), dtype=torch.bfloat16)
    o_after_rb, l_after_rb = mgr_rolled.forward_global_attention(
        q=q_step_192, kv_cache=(k_b, v_b), block_tables=bt, seq_lens=[193],
        query_start_loc=[0, 2], req_ids=["r"], visit_idx=5, scaling=D**-0.5, is_prefill_flags=[True],
        return_fp32_out=True,
    )

    # Fresh reference over identical final KV `k_b, v_b`:
    mgr_fresh = subq_mod.VllmPagedSubQIndexManager(None, cfg=subq_cfg)
    mgr_fresh.forward_global_attention(
        q=torch.randn((191, H, D), dtype=torch.bfloat16), kv_cache=(k_b, v_b), block_tables=bt,
        seq_lens=[191], query_start_loc=[0, 191], req_ids=["r"], visit_idx=5, scaling=D**-0.5, is_prefill_flags=[True],
    )
    o_fresh, l_fresh = mgr_fresh.forward_global_attention(
        q=q_step_192, kv_cache=(k_b, v_b), block_tables=bt, seq_lens=[193],
        query_start_loc=[0, 2], req_ids=["r"], visit_idx=5, scaling=D**-0.5, is_prefill_flags=[True],
        return_fp32_out=True,
    )
    assert torch.allclose(o_after_rb, o_fresh, atol=1e-4, rtol=1e-4), (
        f"Rollback left stale index state: max_diff={(o_after_rb - o_fresh).abs().max().item()}"
    )
    assert torch.allclose(l_after_rb, l_fresh, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("pcie_quant", ["none", "int8", "wht_int4"])
def test_batched_head_page_gather_and_vectorized_clock_oracle_parity(pcie_quant: str) -> None:
    """Verify batched multi-head multi-chunk gather matches single-head reads bit-for-bit,
    and vectorized O(W) 2-sweep CLOCK matches a sequential 2-sweep CLOCK oracle across 50 random steps.
    """
    import numpy as np

    torch.manual_seed(909)
    H_kv, D, PS, W = 4, 64, 16, 10
    n_pages = 30
    slab = BasinSubQHostKVSlab(
        num_kv_heads=H_kv, head_dim=D, page_size=PS, chunk_pages=4, pcie_quant=pcie_quant, pin_memory=False
    )
    k_all = torch.randn((H_kv, n_pages * PS, D), dtype=torch.bfloat16)
    v_all = torch.randn((H_kv, n_pages * PS, D), dtype=torch.bfloat16)
    slab.write_range(k_all, v_all, 0)

    # Shuffled multi-head, multi-chunk request list
    req_h = [3, 0, 2, 1, 3, 0, 2, 1, 0, 3]
    req_p = [27, 1, 14, 29, 0, 19, 7, 12, 28, 5]
    kb, vb, hb_batch = slab.read_batched_head_pages(
        req_h, req_p, out_device=torch.device("cpu"), out_dtype=torch.bfloat16
    )
    assert tuple(kb.shape) == (len(req_p), PS, D) and hb_batch > 0
    for i, (hi, pi) in enumerate(zip(req_h, req_p)):
        ks, vs, _ = slab.read_head_pages(hi, [pi], out_device=torch.device("cpu"), out_dtype=torch.bfloat16)
        assert torch.equal(kb[i], ks[0])
        assert torch.equal(vb[i], vs[0])

    # Sequential 2-sweep CLOCK oracle vs vectorized BasinSubQClockCache across 50 random steps
    if pcie_quant != "none":
        return
    rng = np.random.default_rng(12345)
    cc = BasinSubQClockCache(
        num_kv_heads=H_kv, head_dim=D, page_size=PS, hot_pages_per_head=W,
        device=torch.device("cpu"), dtype=torch.bfloat16,
    )
    oracle_p2s: list[dict[int, int]] = [{} for _ in range(H_kv)]
    oracle_s2p: list[list[int]] = [[-1] * W for _ in range(H_kv)]
    oracle_refs: list[list[bool]] = [[False] * W for _ in range(H_kv)]
    oracle_hands = [0] * H_kv
    oracle_evictions = 0

    for _step in range(50):
        # 2 blocks x 4 pages (up to 8 unique pages <= W=10) with some -1 padding and duplicates
        arr = np.full((1, H_kv, 2, 4), -1, dtype=np.int32)
        for h in range(H_kv):
            k_pick = int(rng.integers(1, 9))
            picks = rng.choice(n_pages, size=k_pick, replace=False)
            for idx_p, pg in enumerate(picks):
                arr[0, h, idx_p // 4, idx_p % 4] = int(pg)
        slots_vec = cc.resolve_and_fetch(torch.from_numpy(arr), slab)

        # Advance sequential oracle identically on sorted unique pages
        for h in range(H_kv):
            p2s = oracle_p2s[h]
            s2p = oracle_s2p[h]
            refs = oracle_refs[h]
            uniq = np.unique(arr[0, h][arr[0, h] >= 0]).tolist()
            prot: set[int] = set()
            misses: list[int] = []
            for pg in uniq:
                s = p2s.get(pg)
                if s is not None:
                    refs[s] = True
                    prot.add(s)
                else:
                    misses.append(pg)
            for pg in misses:
                hand = oracle_hands[h]
                chosen = -1
                for _ in range(2 * W):
                    s = hand
                    hand = (hand + 1) % W
                    if s in prot:
                        continue
                    old_pg = s2p[s]
                    if old_pg < 0:
                        chosen = s
                        break
                    if refs[s]:
                        refs[s] = False
                        continue
                    p2s.pop(old_pg, None)
                    s2p[s] = -1
                    oracle_evictions += 1
                    chosen = s
                    break
                assert chosen >= 0
                oracle_hands[h] = hand
                p2s[pg] = chosen
                s2p[chosen] = pg
                refs[chosen] = True
                prot.add(chosen)

            assert cc._hands[h] == oracle_hands[h]
            assert cc._slot_to_page_arr[h].tolist() == oracle_s2p[h]
            assert [bool(x) for x in cc._ref_bits_arr[h].tolist()] == oracle_refs[h]
            for bi in range(2):
                for ki in range(4):
                    pg = int(arr[0, h, bi, ki])
                    expected_slot = -1 if pg < 0 else oracle_p2s[h][pg]
                    assert int(slots_vec[0, h, bi, ki].item()) == expected_slot
    assert cc.stats.evictions == oracle_evictions


def test_failed_fetch_no_false_hits_and_unbounded_page_id_rejected_before_alloc() -> None:
    """Regression test for Astra optimization-pass P1 #1, P1 #3, and P2 #2:
      - Invalid page IDs (including INT32_MAX) raise IndexError BEFORE growing directory arrays
        or mutating any head's mappings (no false cache hits on retry, zero giant allocation).
      - Mid-fetch exceptions (e.g. dequant/scatter failure after directory mutation) reset the
        directory cleanly so retries never read stale GPU slots.
      - `slab.host_bytes()` accounts for reusable staging buffers and returns 0 on `reset()`.
    """
    H_kv, D, PS, W = 2, 16, 4, 1
    slab = BasinSubQHostKVSlab(
        num_kv_heads=H_kv, head_dim=D, page_size=PS, chunk_pages=4, pcie_quant="none", pin_memory=False
    )
    k = torch.empty((H_kv, 2 * PS, D), dtype=torch.bfloat16)
    v = torch.empty((H_kv, 2 * PS, D), dtype=torch.bfloat16)
    k[:, :PS] = 7.0
    v[:, :PS] = 7.0
    k[:, PS:] = 13.0
    v[:, PS:] = 13.0
    slab.write_range(k, v, 0)
    bytes_chunks_only = slab.host_bytes()

    cc = BasinSubQClockCache(
        num_kv_heads=H_kv, head_dim=D, page_size=PS, hot_pages_per_head=W,
        device=torch.device("cpu"), dtype=torch.bfloat16,
    )
    # Warm (0, 0) -> populates staging slot too; host_bytes() must include staging!
    cc.resolve_and_fetch(torch.tensor([[[[0]], [[0]]]], dtype=torch.int32), slab)
    assert slab.host_bytes() > bytes_chunks_only
    assert torch.all(cc.hot_k[0, 0] == 7.0)

    # Request (1, 2) where page 2 is invalid: must fail WITHOUT committing head 0 -> page 1!
    with pytest.raises(IndexError, match="out of range"):
        cc.resolve_and_fetch(torch.tensor([[[[1]], [[2]]]], dtype=torch.int32), slab)
    # Retry (1, 0): head 0 MUST fetch 13.0 (NOT stale 7.0)!
    slots = cc.resolve_and_fetch(torch.tensor([[[[1]], [[0]]]], dtype=torch.int32), slab)
    assert torch.all(cc.hot_k[0, int(slots[0, 0, 0, 0].item())] == 13.0)
    assert torch.all(cc.hot_k[1, int(slots[0, 1, 0, 0].item())] == 7.0)

    # P1 #3: INT32_MAX page ID must fail BEFORE growing _page_to_slot_arr (zero OOM / giant alloc)!
    cap_before = int(cc._page_to_slot_arr.shape[1])
    with pytest.raises(IndexError, match="out of range"):
        cc.resolve_and_fetch(torch.tensor([[[[2_147_483_647]], [[0]]]], dtype=torch.int32), slab)
    assert int(cc._page_to_slot_arr.shape[1]) == cap_before

    # Mid-fetch exception after directory mutation must reset directory so retry fetches fresh KV!
    orig_read = slab._read_batched_head_pages_sorted

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("simulated mid-fetch failure")

    slab._read_batched_head_pages_sorted = _boom  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="simulated mid-fetch failure"):
            cc.resolve_and_fetch(torch.tensor([[[[0]], [[1]]]], dtype=torch.int32), slab)
    finally:
        slab._read_batched_head_pages_sorted = orig_read  # type: ignore[method-assign]
    # Retry (0, 1): must fetch 7.0 for head 0 and 13.0 for head 1!
    slots2 = cc.resolve_and_fetch(torch.tensor([[[[0]], [[1]]]], dtype=torch.int32), slab)
    assert torch.all(cc.hot_k[0, int(slots2[0, 0, 0, 0].item())] == 7.0)
    assert torch.all(cc.hot_k[1, int(slots2[0, 1, 0, 0].item())] == 13.0)

    slab.reset()
    assert slab.host_bytes() == 0
