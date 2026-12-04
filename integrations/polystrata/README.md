# BasinKV Integration for PolyStrata (`strata-poly`)

Opt-in BasinKV sparse GPU hot-slab and pinned host `WHT-INT4`/`INT8` KV offload for `strata-poly` (`simplexai-labs/PolyStrata`), extending PolyStrata's native BasinKV implementation (`v0.2.20-poly.10`, Qwen35 and Qwen4) to **Inkling 2 Mini** (`inkling2_loop` / `inkling2`).

When `--basinkv` is disabled (default), the stock `strata-poly` path is untouched.

Pinned upstream PolyStrata commit: `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3` (`v0.2.20-poly.10`).

## 1. Architecture Summary

In `strata-poly`, MoE models dynamically size the GPU routed-expert cache from remaining free VRAM. As dense KV caches grow across long contexts (48K to 128K), `Engine::cover()` evicts routed experts out of VRAM and pushes more expert compute onto the CPU.

BasinKV attaches strictly to **global full-attention slots** (for Inkling 2 Mini: 8 global visits out of 48 total visits; all 40 SWA-1024 visits and ShortConv states stay native):

- **Static GPU Hot Slab (FP16 NHD):** Fixed `[W * B, H_kv, D]` zero-hole FP16 buffer per global slot (`W * B = 3072` recommended for Inkling 2 Mini; `local_blocks` auto-clamps to `>= 65` so all tokens within `rel_extent = 1024` stay in the local ring + open tail).
- **Direct `ink_attend()` Integration:** Three opt-in fields (`hot_eff_pos`, `hot_slot_blk`, `hot_cap`) on `InkAttn` allow stock `ink_score_kernel`, `ink_softmax_kernel`, and `ink_value_kernel` to attend the zero-hole hot slab directly with exact relative-position distances (`p - (blk * 16 + (j & 15))`) via `BasinKvPool::d_gpu_to_cpu()`, keeping CUDA graphs capturable across block boundaries with zero extra buffers.
- **VRAM Reclamation to GPU Experts:** Global slots skip `Engine::kv_alloc()` and size `score_` to `max(window_, basinkv_resident)` instead of `max_context`, returning ~740 MiB at 48K and ~1.37 GiB at 88K directly back to `strata-poly`'s GPU routed-expert cache.
- **Exact Long-Context Prefill:** Prompts longer than `basinkv_resident` materialize a reusable 1-layer F16 NHD scratch buffer (temporarily borrowing from the expert cache via `shrink_cache()` if needed), run unmodified `ink_attend_batch()`, prime the sparse working set with the final prompt query, and release the scratch back via `grow_cache(..., later=true)` when decode starts.
- **Conversation Reuse & Persistence:** Hooks `on_reset()`, `on_keep_truncate()`, `load_extra()`, and `save_card_rows()` / `load_card_rows()` via `export_rows_f16()` / `import_rows_f16()`.

## 2. Measured Results (RTX 4050 Laptop 6 GB, i5-12450HX, 16 GB DDR5-4800)

Model: `Inkling-2-Mini-UD-Q2_K_XL` (base 8.6 GB and LoRA-merged 9.0 GB). Comparing `q8_0` dense baseline vs BasinKV (`sphere` + `wht_int4`, `W = 3072`, `C = 8`). Passkey needles are placed at 15% depth (~41K, ~75K, and ~109K tokens before generation).

### Steady-State Decode & Passkey A/B (`--max-new 256`)

| Context | Mode | Prefill | Decode (256 tok) | Throughput Gain | GPU Expert Hit Rate | GPU Global KV + Index | Passkey Recall |
|---|---|---:|---:|---:|---:|---:|---|
| **Short (<= 3072)** | Stock FP16 vs BasinKV (`sphere` + `wht_int4`) | - | - | - | - | 97.4 MiB | **32/32 tokens bit-identical** |
| **48K** | Stock Dense (`q8_0`) | 621.8 tok/s | 19.37 tok/s | baseline | 94.0% | ~856 MiB | PASS (`739184`) |
| **48K** | **BasinKV (`sphere` + `wht_int4`, W=3072, C=8)** | 617.0 tok/s | **24.41 tok/s** | **+26.0% (1.26x)** | **95.5%** | **115.6 MiB** | **PASS (`739184`, 256/256 tok match)** |
| **88K** | Stock Dense (`q8_0`) | 527.9 tok/s | 14.48 tok/s | baseline | 91.6% | ~1.50 GiB | PASS (`948271`) |
| **88K** | **BasinKV (`sphere` + `wht_int4`, W=3072, C=8)** | **533.4 tok/s** | **24.72 tok/s** | **+70.7% (1.71x)** | **95.4%** | **126.3 MiB** | **PASS (`948271`, 256/256 tok match)** |
| **128K** | Stock Dense (`q8_0`) | 489.2 tok/s | 11.39 tok/s | baseline | 88.9% | ~2.0+ GiB (5,703 MiB peak) | PASS (`851942`) |
| **128K** | **BasinKV (`sphere` + `wht_int4`, W=3072, C=8)** | **497.3 tok/s** | **23.86 tok/s** | **+109.5% (2.09x)** | **95.5%** | **134.7 MiB** (5,623 MiB peak) | **PASS (`851942`)** |

## 3. Install & Build

```bash
# 1) Apply wiring patch onto a PolyStrata checkout at the pinned commit
python3 integrations/polystrata/apply_polystrata_wiring.py /path/to/PolyStrata

# 2) Build strata-poly and BasinKV tests (example for RTX 4050 sm_89)
cmake -S /path/to/PolyStrata/engine -B /path/to/PolyStrata/engine/build \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_POLY=ON -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build /path/to/PolyStrata/engine/build --target strata-poly poly_basinkv_host_test poly_basinkv_test -j
```

## 4. CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--basinkv` (alias `--kv-sparse`) | OFF | Enable BasinKV sparse GPU hot-slab offload on global full-attention layers. |
| `--basinkv-resident N` | `2048` | Fixed GPU hot-slab token capacity `W * B` (multiple of 256; Inkling 2 auto-clamps `local_blocks >= 65` for `rel_extent = 1024`; `3072` recommended). |
| `--basinkv-cap N` | `8` | Max cold blocks admitted per KV head per decode step (`1..64`). |
| `--basinkv-index {quest,sphere}` | `quest` | GPU block index (`quest` INT8 shrunk-box, or `sphere` INT4 WHT). |
| `--basinkv-kv-quant {int8,wht_int4}` | `int8` | Pinned host KV format (`wht_int4` halves host RAM and PCIe bytes vs `int8`). |
| `--basinkv-alpha F` | `-1` (auto) | Quest shrunk-box alpha (`0.25` for `D >= 256`, `1.0` for `D < 256`). |
| `--basinkv-beta F` | `0.10` | `SphereIndex` radius weight `beta >= 0`. |

Example command at 128K context:

```bash
/path/to/PolyStrata/engine/build/strata-poly \
  --serve \
  --model /path/to/Inkling-2-Mini-UD-Q2_K_XL.gguf \
  --max-context 131072 \
  --basinkv --basinkv-resident 3072 --basinkv-cap 8 \
  --basinkv-index sphere --basinkv-kv-quant wht_int4
```

## 5. Current Scope & Limitations

- Single-sequence (`--batch 0`), CUDA/HIP builds, without `--draft-model`, `--kv-resident`, or `--kv`.
- Also adds `max_host_ram_mb`, `disable_uva`, `GGML_NHD` output layout in `materialize_prefill_window()`, and `export_range_f16_nhd()` to `integrations/llamacpp/oasiskv_ggml.{h,cuda.cu}` for external NHD-layout engine integrations.
