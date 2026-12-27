"""Unit and integration tests for Inkling-2 / SubQuad-Inkling-2-Mini vLLM 0.36+ Mode 1 support.

Covers:
  - 3-group Inkling-2 HMA topology:
      * Group 0: 8 global FullAttentionManager layers (layers.5, 11[.pass1/.pass2], 17[.pass1/.pass2], 23)
      * Group 1: local SlidingWindowManager layers (compact live-tail SWA)
      * Group 2: SparseSlidingWindowManager / SlidingWindowManager InklingConvState layers
        (single-tensor head_size_v=0 lossless BF16 compact live-tail `sconv_swa`)
  - Zero-fork no-layer-hook save/load lifecycle (no save_kv_layer / wait_for_layer_load calls)
  - RAM + cross-restart NVMe OKVP1 round-trip with `int8` and `wht_int4` global compression
    and bit-exact lossless `sconv_swa` restoration + null_block (0) protection
  - Compact live-tail storage verification (O(tail) blocks stored, no valid_block_mask bloat)
  - Sub-prefix rejection on SparseSlidingWindowManager null interior vs valid compact sub-prefix slice
  - Namespace isolation and fail-closed validation (mixed specs, replay-only, MLA rejection)
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from oasiskv.integrations.vllm.oasiskv_connector import (
    KVConnectorRole,
    OasisKVConnector,
)


class _FakeFullAttentionManager:
    pass


_FakeFullAttentionManager.__name__ = "FullAttentionManager"


class _FakeSlidingWindowManager:
    pass


_FakeSlidingWindowManager.__name__ = "SlidingWindowManager"


class _FakeSparseSlidingWindowManager:
    pass


_FakeSparseSlidingWindowManager.__name__ = "SparseSlidingWindowManager"


class _FakeAttentionSpec:
    def __init__(
        self,
        *,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        head_size_v: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        sliding_window: int | None = None,
        tokens_per_state: int = 1,
    ) -> None:
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.head_size_v = head_size if head_size_v is None else head_size_v
        self.dtype = dtype
        self.sliding_window = sliding_window
        self.tokens_per_state = tokens_per_state


_FakeAttentionSpec.__name__ = "AttentionSpec"


class _FakeMLASpec(_FakeAttentionSpec):
    pass


_FakeMLASpec.__name__ = "MLAAttentionSpec"


INKLING2_GLOBAL_NAMES = [
    "model.layers.5.attn",
    "model.layers.11.attn",
    "model.layers.11.attn.pass1",
    "model.layers.11.attn.pass2",
    "model.layers.17.attn",
    "model.layers.17.attn.pass1",
    "model.layers.17.attn.pass2",
    "model.layers.23.attn",
]

INKLING2_SWA_NAMES = [
    "model.layers.0.attn",
    "model.layers.6.attn",
    "model.layers.6.attn.pass1",
    "model.layers.6.attn.pass2",
]

INKLING2_SCONV_NAMES = [
    "model.layers.0.conv_state",
    "model.layers.5.conv_state",
    "model.layers.6.conv_state",
    "model.layers.6.conv_state.pass1",
    "model.layers.6.conv_state.pass2",
    "model.layers.11.conv_state",
    "model.layers.11.conv_state.pass1",
    "model.layers.11.conv_state.pass2",
]


def _make_inkling2_groups(
    *,
    block_size: int = 16,
    swa_window: int = 32,
    sconv_window: int = 4,
    sconv_head_size: int = 256,
    sconv_manager_cls: type = _FakeSparseSlidingWindowManager,
    sconv_names: list[str] | None = None,
    sconv_extra_retained: int = 0,
    sconv_bounded_replay: bool = False,
) -> list[Any]:
    g0_spec = _FakeAttentionSpec(block_size=block_size, num_kv_heads=8, head_size=64, dtype=torch.bfloat16)
    g1_spec = _FakeAttentionSpec(block_size=block_size, num_kv_heads=4, head_size=64, dtype=torch.bfloat16)
    g2_spec = _FakeAttentionSpec(
        block_size=block_size,
        num_kv_heads=4,
        head_size=sconv_head_size,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    g0 = SimpleNamespace(
        layer_names=list(INKLING2_GLOBAL_NAMES),
        kv_cache_spec=g0_spec,
        manager_config=SimpleNamespace(
            manager_cls=_FakeFullAttentionManager,
            params=SimpleNamespace(),
        ),
    )
    g1 = SimpleNamespace(
        layer_names=list(INKLING2_SWA_NAMES),
        kv_cache_spec=g1_spec,
        manager_config=SimpleNamespace(
            manager_cls=_FakeSlidingWindowManager,
            params=SimpleNamespace(sliding_window=swa_window, extra_retained_tokens=0),
        ),
    )
    g2 = SimpleNamespace(
        layer_names=list(INKLING2_SCONV_NAMES if sconv_names is None else sconv_names),
        kv_cache_spec=g2_spec,
        manager_config=SimpleNamespace(
            manager_cls=sconv_manager_cls,
            params=SimpleNamespace(
                sliding_window=sconv_window,
                extra_retained_tokens=sconv_extra_retained,
                bounded_replay=sconv_bounded_replay,
            ),
        ),
    )
    return [g0, g1, g2]


def _make_vllm_config(*, model: str, block_size: int, extra_cfg: dict[str, Any]) -> Any:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=model,
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(num_attention_heads=24, num_key_value_heads=8, head_dim=64),
        ),
        cache_config=SimpleNamespace(block_size=block_size, cache_dtype="auto"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            rank=0,
            world_size=1,
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="OasisKVConnector",
            kv_role="kv_both",
            kv_connector_extra_config=dict(extra_cfg),
        ),
    )


def _make_req(req_id: str, token_ids: list[int], block_ids_by_group: list[list[int]]) -> Any:
    return SimpleNamespace(
        request_id=req_id,
        req_id=req_id,
        prompt_token_ids=list(token_ids),
        block_ids=[list(b) for b in block_ids_by_group],
        num_computed_tokens=0,
    )


def _make_blocks(block_ids_by_group: list[list[int]]) -> Any:
    return SimpleNamespace(get_block_ids=lambda: [list(b) for b in block_ids_by_group])


def _make_sched_out(new_reqs: list[Any], num_sched: dict[str, int]) -> Any:
    return SimpleNamespace(
        scheduled_new_reqs=list(new_reqs),
        scheduled_cached_reqs=None,
        num_scheduled_tokens=dict(num_sched),
        finished_req_ids=[],
    )


def _alloc_inkling2_kv_buffers(
    *,
    num_blocks: int = 16,
    block_size: int = 16,
    sconv_head_size: int = 256,
    zero: bool = False,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    fn = (
        (lambda shape, dtype: torch.zeros(shape, dtype=dtype))
        if zero
        else (lambda shape, dtype: torch.randn(shape, generator=gen, dtype=dtype))
    )
    bufs: dict[str, torch.Tensor] = {}
    for ln in INKLING2_GLOBAL_NAMES:
        bufs[ln] = fn((num_blocks, 8, block_size, 128), torch.bfloat16)  # [P, H=8, B=16, 2*D=128]
    for ln in INKLING2_SWA_NAMES:
        bufs[ln] = fn((num_blocks, 4, block_size, 128), torch.bfloat16)  # [P, H=4, B=16, 2*D=128]
    for ln in INKLING2_SCONV_NAMES:
        bufs[ln] = fn((num_blocks, 4, block_size, sconv_head_size), torch.bfloat16)  # [P, H=4, B=16, head_size]
    # Put distinct sentinel in physical null_block (0) so any accidental write is caught immediately.
    for t in bufs.values():
        t[0].fill_(7.25)
    return bufs


@pytest.mark.parametrize("pcie_quant", ["int8", "wht_int4", "none"])
def test_inkling2_3group_hma_nvme_restart_compact_and_lossless_sconv(
    tmp_path: Path, pcie_quant: str
) -> None:
    """Full Inkling-2-Mini 3-group HMA save -> RAM hit -> cold restart NVMe OKVP1 reload.

    Verifies:
      - No save_kv_layer / wait_for_layer_load calls needed (all 3 groups auto-use no_layer_hooks=True).
      - SWA and sconv_swa snapshots are compacted to live tail blocks only (O(tail) storage, no valid_block_mask).
      - sconv_swa (`InklingConvState`) restores bit-identically in BF16 even when global KV uses int8/wht_int4.
      - Physical null_block (0) sentinel is never overwritten.
    """
    bs = 16
    groups = _make_inkling2_groups(block_size=bs, swa_window=32, sconv_window=4, sconv_head_size=256)
    kv_cfg = SimpleNamespace(kv_cache_groups=groups)
    cache_dir = tmp_path / f"inkling2_{pcie_quant}"
    extra = {
        "cache_mode": "nvme",
        "prefix_cache_dir": str(cache_dir),
        "prefix_cache_ram_gb": 0.0,
        "prefix_cache_nvme_gb": 1.0,
        "pcie_quant": pcie_quant,
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(model="ZelligeAI/Inkling2-Test", block_size=bs, extra_cfg=extra)
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)

    assert sched.is_hma and sched.num_groups == 3
    assert all(g.no_layer_hooks for g in sched._groups)
    assert sched._groups[2].sconv_swa is True
    assert sched._groups[2].kind == "swa"

    src_kv = _alloc_inkling2_kv_buffers(num_blocks=16, block_size=bs, sconv_head_size=256, zero=False, seed=101)
    worker.register_kv_caches(src_kv)

    # 97 tokens -> 6 full blocks (96 tokens).
    # - Group 0 (Full): all 6 blocks backed [1, 2, 3, 4, 5, 6]
    # - Group 1 (SWA-32): req_start = (96 - 32 + 1) // 16 = 4 -> blocks 0..3 nulled, tail [4, 5] backed [8, 9]
    # - Group 2 (SparseSWA-4 conv_state): req_start = (96 - 4 + 1) // 16 = 5 -> blocks 0..4 nulled, tail [5] backed [11]
    toks = list(range(5000, 5097))
    src_blks = [
        [1, 2, 3, 4, 5, 6, 7],
        [0, 0, 0, 0, 8, 9, 10],
        [0, 0, 0, 0, 0, 11, 12],
    ]
    req_s = _make_req("r_save", toks, src_blks)
    assert sched.get_num_new_matched_tokens(req_s, 0)[0] == 0
    sched.update_state_after_alloc(req_s, _make_blocks(src_blks), 0)
    m_save = sched.build_connector_meta(_make_sched_out([req_s], {"r_save": len(toks)}))
    assert len(m_save.saves) == 1

    # Zero-fork path: NO save_kv_layer() calls — worker captures directly in wait_for_save().
    worker.bind_connector_metadata(m_save)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Verify compact live-only storage on disk (OKVP1) for both SWA (2/6 blocks) and sconv_swa (1/6 blocks)!
    g1_pc = worker._groups[1].prefix_cache
    g2_pc = worker._groups[2].prefix_cache
    assert g1_pc is not None and g2_pc is not None
    g1_key = next(iter(g1_pc._nvme.keys()))
    g2_key = next(iter(g2_pc._nvme.keys()))
    from oasiskv.prefix_cache import OasisKVSnapshot

    g1_snap = OasisKVSnapshot.load_okvp1(g1_pc._nvme[g1_key].path)
    g2_snap = OasisKVSnapshot.load_okvp1(g2_pc._nvme[g2_key].path)
    assert g1_snap is not None and g2_snap is not None
    assert g1_snap.n_blocks == 6
    assert g1_snap.resident_meta["swa_compact_start_block"] == 4
    assert "valid_block_mask" not in g1_snap.resident_meta
    assert int(g1_snap.host_k.shape[2]) == 2  # only live blocks [4, 5], NOT 6!

    assert g2_snap.n_blocks == 6
    assert g2_snap.resident_meta["swa_compact_start_block"] == 5
    assert "valid_block_mask" not in g2_snap.resident_meta
    assert tuple(g2_snap.index_tensors["qsa_indexer"].shape) == (len(INKLING2_SCONV_NAMES), 4, 1, bs, 256)
    assert g2_snap.index_tensors["qsa_indexer"].dtype == torch.bfloat16

    # Cold restart: fresh scheduler & worker in NVMe-only mode reloading from OKVP1 files on disk!
    vcfg_nvme = _make_vllm_config(model="ZelligeAI/Inkling2-Test", block_size=bs, extra_cfg=extra)
    sched2 = OasisKVConnector(vcfg_nvme, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker2 = OasisKVConnector(vcfg_nvme, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)

    dst_kv = _alloc_inkling2_kv_buffers(num_blocks=20, block_size=bs, sconv_head_size=256, zero=True)
    worker2.register_kv_caches(dst_kv)

    # Exact 96-token prefix hit on a 105-token prompt
    toks_hit = toks[:96] + list(range(9900, 9909))
    dst_blks = [
        [2, 3, 4, 5, 6, 7, 8],
        [0, 0, 0, 0, 12, 13, 14],
        [0, 0, 0, 0, 0, 15, 16],
    ]
    req_l = _make_req("r_load", toks_hit, dst_blks)
    matched, is_async = sched2.get_num_new_matched_tokens(req_l, 0)
    assert matched == 96 and is_async is False
    sched2.update_state_after_alloc(req_l, _make_blocks(dst_blks), matched)
    m_load = sched2.build_connector_meta(_make_sched_out([req_l], {"r_load": len(toks_hit) - matched}))
    assert len(m_load.loads) == 1

    # Zero-fork path: NO wait_for_layer_load() calls.
    worker2.bind_connector_metadata(m_load)
    worker2.start_load_kv(forward_context=None)
    worker2.clear_connector_metadata()

    # Group 2 (sconv_swa): MUST be bit-exact BF16 regardless of pcie_quant!
    for ln in INKLING2_SCONV_NAMES:
        assert torch.equal(dst_kv[ln][15], src_kv[ln][11]), f"sconv_swa mismatch on {ln}"
        assert torch.all(dst_kv[ln][0] == 7.25), f"null_block clobbered on {ln}"

    # Group 1 (SWA): live blocks restored, null_block untouched.
    for ln in INKLING2_SWA_NAMES:
        assert torch.all(dst_kv[ln][0] == 7.25), f"null_block clobbered on {ln}"
        if pcie_quant == "none":
            assert torch.equal(dst_kv[ln][[12, 13]], src_kv[ln][[8, 9]])
        else:
            cos = torch.nn.functional.cosine_similarity(
                dst_kv[ln][[12, 13]].float().reshape(-1),
                src_kv[ln][[8, 9]].float().reshape(-1),
                dim=0,
            ).item()
            assert cos > (0.999 if pcie_quant == "int8" else 0.96), f"low cos={cos} on {ln}"

    # Group 0 (Global 8 passes): all 6 blocks restored, null_block untouched.
    for ln in INKLING2_GLOBAL_NAMES:
        assert torch.all(dst_kv[ln][0] == 7.25), f"null_block clobbered on {ln}"
        if pcie_quant == "none":
            assert torch.equal(dst_kv[ln][[2, 3, 4, 5, 6, 7]], src_kv[ln][[1, 2, 3, 4, 5, 6]])
        else:
            cos = torch.nn.functional.cosine_similarity(
                dst_kv[ln][[2, 3, 4, 5, 6, 7]].float().reshape(-1),
                src_kv[ln][[1, 2, 3, 4, 5, 6]].float().reshape(-1),
                dim=0,
            ).item()
            assert cos > (0.999 if pcie_quant == "int8" else 0.96), f"low cos={cos} on {ln}"


def test_inkling2_sparse_swa_rejects_unbacked_subprefix_and_slices_backed_subprefix() -> None:
    """Verify SparseSlidingWindowManager rejects sub-prefix hits whose conv tail was nulled,
    while a backed compact tail slices cleanly on sub-prefix hit.
    """
    bs = 16
    groups = _make_inkling2_groups(block_size=bs, swa_window=32, sconv_window=4, sconv_head_size=128)
    kv_cfg = SimpleNamespace(kv_cache_groups=groups)
    extra = {
        "cache_mode": "ram",
        "prefix_cache_ram_gb": 0.25,
        "pcie_quant": "none",
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(model="ZelligeAI/Inkling2-SubPrefix", block_size=bs, extra_cfg=extra)
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=True)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=True)

    src_kv = _alloc_inkling2_kv_buffers(num_blocks=16, block_size=bs, sconv_head_size=128, zero=False, seed=7)
    worker.register_kv_caches(src_kv)

    # Save 6 blocks where SWA backs [2, 3, 4, 5] and sconv_swa backs [3, 4, 5] (blocks 0..2 nulled in sconv_swa).
    toks = list(range(6000, 6097))
    src_blks = [
        [1, 2, 3, 4, 5, 6, 7],
        [0, 0, 2, 3, 4, 5, 6],
        [0, 0, 0, 8, 9, 10, 11],
    ]
    r_s = _make_req("rs", toks, src_blks)
    sched.update_state_after_alloc(r_s, _make_blocks(src_blks), 0)
    m_s = sched.build_connector_meta(_make_sched_out([r_s], {"rs": len(toks)}))
    worker.bind_connector_metadata(m_s)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Sub-prefix of 48 tokens (blocks 0..2) requires sconv_swa block 2, which was nulled -> MUST MISS (0)!
    toks_miss = toks[:48] + [99901, 99902]
    assert sched.get_num_new_matched_tokens(_make_req("rmiss", toks_miss, [[1, 2, 3, 4], [0, 1, 2, 3], [0, 0, 1, 2]]), 0)[0] == 0

    # Sub-prefix of 64 tokens (blocks 0..3) requires SWA [2, 3] and sconv_swa [3] -> BOTH backed -> HIT 64!
    toks_sub = toks[:64] + [99911, 99912]
    dst_blks = [
        [10, 11, 12, 13, 14],
        [0, 0, 10, 11, 12],
        [0, 0, 0, 14, 15],
    ]
    r_sub = _make_req("rsub", toks_sub, dst_blks)
    matched, _ = sched.get_num_new_matched_tokens(r_sub, 0)
    assert matched == 64
    sched.update_state_after_alloc(r_sub, _make_blocks(dst_blks), matched)
    m_sub = sched.build_connector_meta(_make_sched_out([r_sub], {"rsub": 2}))

    dst_kv = _alloc_inkling2_kv_buffers(num_blocks=16, block_size=bs, sconv_head_size=128, zero=True)
    worker.register_kv_caches(dst_kv)
    worker.bind_connector_metadata(m_sub)
    worker.start_load_kv(forward_context=None)
    worker.clear_connector_metadata()

    for ln in INKLING2_SCONV_NAMES:
        assert torch.equal(dst_kv[ln][14], src_kv[ln][8])
        assert torch.all(dst_kv[ln][0] == 7.25)
    for ln in INKLING2_SWA_NAMES:
        assert torch.equal(dst_kv[ln][[10, 11]], src_kv[ln][[2, 3]])
        assert torch.all(dst_kv[ln][0] == 7.25)
    for ln in INKLING2_GLOBAL_NAMES:
        assert torch.equal(dst_kv[ln][[10, 11, 12, 13]], src_kv[ln][[1, 2, 3, 4]])
        assert torch.all(dst_kv[ln][0] == 7.25)


def test_inkling2_sconv_swa_namespace_isolation_and_rejections() -> None:
    """Verify namespace isolation across manager/window/head_size/layer_order and fail-closed rejections."""
    extra = {"cache_mode": "ram", "prefix_cache_ram_gb": 0.1, "pcie_quant": "int8"}
    vcfg = _make_vllm_config(model="ZelligeAI/Inkling2-NS", block_size=16, extra_cfg=extra)

    c_sparse = OasisKVConnector(
        vcfg,
        KVConnectorRole.SCHEDULER,
        kv_cache_config=SimpleNamespace(kv_cache_groups=_make_inkling2_groups(sconv_manager_cls=_FakeSparseSlidingWindowManager)),
        share_process_cache=False,
    )
    c_dense_swa = OasisKVConnector(
        vcfg,
        KVConnectorRole.SCHEDULER,
        kv_cache_config=SimpleNamespace(kv_cache_groups=_make_inkling2_groups(sconv_manager_cls=_FakeSlidingWindowManager)),
        share_process_cache=False,
    )
    c_win8 = OasisKVConnector(
        vcfg,
        KVConnectorRole.SCHEDULER,
        kv_cache_config=SimpleNamespace(kv_cache_groups=_make_inkling2_groups(sconv_window=8)),
        share_process_cache=False,
    )
    c_hd512 = OasisKVConnector(
        vcfg,
        KVConnectorRole.SCHEDULER,
        kv_cache_config=SimpleNamespace(kv_cache_groups=_make_inkling2_groups(sconv_head_size=512)),
        share_process_cache=False,
    )
    c_reordered = OasisKVConnector(
        vcfg,
        KVConnectorRole.SCHEDULER,
        kv_cache_config=SimpleNamespace(kv_cache_groups=_make_inkling2_groups(sconv_names=list(reversed(INKLING2_SCONV_NAMES)))),
        share_process_cache=False,
    )
    ns_set = {c._groups[2].namespace for c in (c_sparse, c_dense_swa, c_win8, c_hd512, c_reordered)}
    assert len(ns_set) == 5

    # Replay-only SparseSlidingWindowManager must be rejected loudly.
    with pytest.raises(ValueError, match="replay-only"):
        OasisKVConnector(
            vcfg,
            KVConnectorRole.SCHEDULER,
            kv_cache_config=SimpleNamespace(kv_cache_groups=_make_inkling2_groups(sconv_bounded_replay=True)),
            share_process_cache=False,
        )

    # MLA spec with head_size_v=0 under SlidingWindowManager must still be rejected loudly.
    bad_mla = SimpleNamespace(
        layer_names=["l0"],
        kv_cache_spec=_FakeMLASpec(block_size=16, num_kv_heads=1, head_size=576, head_size_v=0),
        manager_config=SimpleNamespace(
            manager_cls=_FakeSlidingWindowManager,
            params=SimpleNamespace(sliding_window=4),
        ),
    )
    with pytest.raises(ValueError, match="unsupported spec"):
        OasisKVConnector(
            vcfg,
            KVConnectorRole.SCHEDULER,
            kv_cache_config=SimpleNamespace(kv_cache_groups=[bad_mla]),
            share_process_cache=False,
        )


def test_compact_swa_namespace_versioned_and_slice_blocks_offset_safe() -> None:
    """Regression test for Astra P0 #1:
      - Standard SWA and sconv_swa groups version their namespace with `swa_storage_format='compact_tail_v1'`
        so legacy uncompacted connectors cannot cross-hit and restore the wrong blocks.
      - `OasisKVSnapshot.slice_blocks()` preserves `swa_compact_start_block` and slices physical indices
        relative to `compact_start`, rejecting slices whose required SWA window was evicted.
    """
    extra = {"cache_mode": "ram", "prefix_cache_ram_gb": 0.1, "pcie_quant": "none"}
    vcfg = _make_vllm_config(model="ZelligeAI/Inkling2-CompactSlice", block_size=16, extra_cfg=extra)
    c = OasisKVConnector(
        vcfg,
        KVConnectorRole.SCHEDULER,
        kv_cache_config=SimpleNamespace(kv_cache_groups=_make_inkling2_groups(block_size=16, swa_window=32)),
        share_process_cache=False,
    )
    assert c._groups[1].config_sig.get("swa_storage_format") == "compact_tail_v1"
    assert c._groups[2].config_sig.get("swa_storage_format") == "compact_tail_v1"
    assert "swa_storage_format" not in c._groups[0].config_sig

    # Build a 6-block compact SWA snapshot storing logical blocks [2, 3, 4, 5] at physical [0, 1, 2, 3].
    # With sliding_window=32 (2 blocks), slicing to n_blocks=4 needs logical [2, 3] -> physical [0, 1]!
    from oasiskv.prefix_cache import OasisKVSnapshot

    hk = torch.arange(4, dtype=torch.float32).view(1, 1, 4, 1, 1).expand(1, 2, 4, 16, 8).clone()
    hv = hk + 100.0
    snap = OasisKVSnapshot(
        key="h5",
        seq_len=96,
        n_blocks=6,
        config_sig={"block_size": 16, "sliding_window": 32, "index_quant": "none"},
        host_k=hk,
        host_v=hv,
        index_tensors={"k_min": hk.mean(dim=-2), "k_max": hk.mean(dim=-2)},
        resident_meta={"swa_compact_start_block": 2},
        prefix_hashes=["h0", "h1", "h2", "h3", "h4", "h5"],
    )
    sliced = snap.slice_blocks(4)
    assert sliced.n_blocks == 4 and sliced.seq_len == 64
    assert sliced.resident_meta is not None and sliced.resident_meta["swa_compact_start_block"] == 2
    assert sliced.host_k.shape[2] == 2
    # Must contain logical blocks [2, 3] (values 0.0 and 1.0), NOT [4, 5] (values 2.0 and 3.0)!
    assert torch.all(sliced.host_k[:, :, 0] == 0.0)
    assert torch.all(sliced.host_k[:, :, 1] == 1.0)

    # Slicing to n_blocks=3 requires logical [1, 2], but logical block 1 was evicted (< compact_start=2) -> MUST REJECT!
    with pytest.raises(ValueError, match="past required live window start block"):
        snap.slice_blocks(3)
    with pytest.raises(ValueError, match="compact SWA start block"):
        snap.slice_blocks(2)

    # Nonzero physical lower bound (Astra R2 P1): 6-block snapshot storing [2,3,4,5] sliced to 5 blocks
    # (needs logical [3,4] -> phys [1:3]) must synchronize BOTH swa_compact_start_block AND live_start_block
    # so reinserting and restoring through a live connector succeeds with exact blocks [3, 4]!
    snap_with_live = OasisKVSnapshot(
        key="h5",
        seq_len=96,
        n_blocks=6,
        config_sig={"block_size": 16, "sliding_window": 32, "index_quant": "none"},
        host_k=hk,
        host_v=hv,
        index_tensors={"k_min": hk.mean(dim=-2), "k_max": hk.mean(dim=-2)},
        resident_meta={"swa_compact_start_block": 2, "live_start_block": 2},
        prefix_hashes=["h0", "h1", "h2", "h3", "h4", "h5"],
    )
    sliced_5 = snap_with_live.slice_blocks(5)
    assert sliced_5.n_blocks == 5 and sliced_5.seq_len == 80
    assert sliced_5.resident_meta is not None
    assert sliced_5.resident_meta["swa_compact_start_block"] == 3
    assert sliced_5.resident_meta["live_start_block"] == 3
    assert sliced_5.host_k.shape[2] == 2
    assert torch.all(sliced_5.host_k[:, :, 0] == 1.0)
    assert torch.all(sliced_5.host_k[:, :, 1] == 2.0)

    # End-to-end connector reinsertion + restore of a 5-block slice from a 6-block Inkling-2 save
    bs = 16
    groups = _make_inkling2_groups(block_size=bs, swa_window=32, sconv_window=4, sconv_head_size=128)
    kv_cfg = SimpleNamespace(kv_cache_groups=groups)
    extra_c = {
        "cache_mode": "ram",
        "prefix_cache_ram_gb": 0.25,
        "pcie_quant": "none",
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg_c = _make_vllm_config(model="ZelligeAI/Inkling2-Reinsert5", block_size=bs, extra_cfg=extra_c)
    sched = OasisKVConnector(vcfg_c, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=True)
    worker = OasisKVConnector(vcfg_c, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=True)
    src_kv = _alloc_inkling2_kv_buffers(num_blocks=16, block_size=bs, sconv_head_size=128, zero=False, seed=19)
    worker.register_kv_caches(src_kv)

    toks = list(range(8000, 8097))
    src_blks = [
        [1, 2, 3, 4, 5, 6, 7],
        [0, 0, 2, 3, 4, 5, 6],
        [0, 0, 0, 8, 9, 10, 11],
    ]
    r_s = _make_req("r6", toks, src_blks)
    sched.update_state_after_alloc(r_s, _make_blocks(src_blks), 0)
    m_s = sched.build_connector_meta(_make_sched_out([r_s], {"r6": len(toks)}))
    worker.bind_connector_metadata(m_s)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Slice every group's 6-block snapshot down to 5 blocks and reinsert into fresh caches!
    for g in sched._groups:
        assert g.prefix_cache is not None
        orig_key = next(iter(g.prefix_cache._ram.keys()))
        s5 = g.prefix_cache.get(orig_key).slice_blocks(5)
        assert g.prefix_cache.delete(orig_key)
        g.prefix_cache.put(s5)

    toks5 = toks[:80] + [77701, 77702]
    dst_blks = [
        [10, 11, 12, 13, 14, 15],
        [0, 0, 0, 11, 12, 13],
        [0, 0, 0, 0, 14, 15],
    ]
    r5 = _make_req("r5", toks5, dst_blks)
    matched, _ = sched.get_num_new_matched_tokens(r5, 0)
    assert matched == 80
    sched.update_state_after_alloc(r5, _make_blocks(dst_blks), matched)
    m5 = sched.build_connector_meta(_make_sched_out([r5], {"r5": 2}))
    dst_kv = _alloc_inkling2_kv_buffers(num_blocks=16, block_size=bs, sconv_head_size=128, zero=True)
    worker.register_kv_caches(dst_kv)
    worker.bind_connector_metadata(m5)
    worker.start_load_kv(forward_context=None)
    worker.clear_connector_metadata()

    for ln in INKLING2_SCONV_NAMES:
        assert torch.equal(dst_kv[ln][14], src_kv[ln][9])
    for ln in INKLING2_SWA_NAMES:
        assert torch.equal(dst_kv[ln][[11, 12]], src_kv[ln][[3, 4]])
    for ln in INKLING2_GLOBAL_NAMES:
        assert torch.equal(dst_kv[ln][[10, 11, 12, 13, 14]], src_kv[ln][[1, 2, 3, 4, 5]])
