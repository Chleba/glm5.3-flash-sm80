# Head-to-Head Engine Comparison: `glm53f-sm80` (Native Rust + CUDA `sm_80`) vs `vLLM PP4 + DFlash2`

- **Hardware:** 4× NVIDIA CMP 170HX (64 GiB unlocked HBM2e, 74 SMs, `sm_80`, PCIe Gen2 ×4, P2P `can_access=false`)
- **Checkpoints:** `/home/chleba/models/GLM-5.3-Flash-W4A16-MTP` + `/home/chleba/models/GLM-5.3-Flash-DFlash2` (`K=7`, `block_size=8`)
- **Protocol:** Identical OpenAI-compatible SSE suite (`tools/compare_engines.py`, greedy `temperature=0.0`, 3 short 400-tok prompts + 16K/64K/128K needle-in-a-haystack prompts + 2u/4u concurrency × 256 tok).
- **Raw Evidence:**
  - [compare-vllm-pp4.json](file:///home/chleba/glm53f-sm80/evidence/compare-vllm-pp4.json)
  - [compare-glm53f-sm80.json](file:///home/chleba/glm53f-sm80/evidence/compare-glm53f-sm80.json) (v1 baseline)
  - [compare-glm53f-sm80-v2.json](file:///home/chleba/glm53f-sm80/evidence/compare-glm53f-sm80-v2.json) (v2)
  - [compare-glm53f-sm80-v3.json](file:///home/chleba/glm53f-sm80/evidence/compare-glm53f-sm80-v3.json) (v3)
  - [compare-glm53f-sm80-v4.json](file:///home/chleba/glm53f-sm80/evidence/compare-glm53f-sm80-v4.json) (v4)
  - [compare-glm53f-sm80-v5.json](file:///home/chleba/glm53f-sm80/evidence/compare-glm53f-sm80-v5.json) (v5)
  - [compare-glm53f-sm80-v6.json](file:///home/chleba/glm53f-sm80/evidence/compare-glm53f-sm80-v6.json) (v6)
  - [compare-glm53f-sm80-v7.json](file:///home/chleba/glm53f-sm80/evidence/compare-glm53f-sm80-v7.json) (**v7 final**)

## Full Progression & Head-to-Head Results

| Benchmark / Metric | `vLLM PP4` Baseline | `glm53f-sm80` v1 | `glm53f-sm80` v6 | **`glm53f-sm80` v7 (Final)** | v1 → v7 Gain | v7 vs `vLLM PP4` |
|---|---:|---:|---:|---:|---:|---|
| **Cold Startup** | 864 s | 455 s | 411.8 s | **412.6 s** | `1.10×` faster | **`2.09×` FASTER (WIN)** |
| **Auto KV Pool (`util=0.95`)** | 1,916,102 tok (`262K` ctx) | 139,264 (1 slot) | 3,342,336 (`836K`×4) | **3,342,336 (`836K`×4; `1M`×3)** | `24.0×` larger | **`1.74×` LARGER / 1M ctx (WIN)** |
| **`short_prose_400` decode** | **97.61 tok/s** | 53.57 tok/s | 72.32 tok/s | **81.53 tok/s** | `+52.2%` | `0.84×` |
| **`short_code_400` decode** | **92.96 tok/s** | 50.66 tok/s | 76.11 tok/s | **88.99 tok/s** | `+75.7%` | **`0.96×` (NEAR TIE!)** |
| **`short_structured_400` decode** | **116.97 tok/s** | 69.13 tok/s | 101.83 tok/s | **104.73 tok/s** | `+51.5%` | `0.90×` |
| **`ctx_16k` Prefill** | **4,763 tok/s** | 406 tok/s | 4,090 tok/s | **4,047 tok/s** | **`10.0×` faster** | `0.85×` |
| **`ctx_16k` Decode (`needle=True`)** | **135.36 tok/s** | 45.12 tok/s | 100.53 tok/s | **112.31 tok/s** | **`2.49×` faster** | `0.83×` |
| **`ctx_64k` Prefill** | 6,219 tok/s | 345 tok/s | 6,330 tok/s | **6,270 tok/s** | **`18.2×` faster** | **`+0.8%` FASTER (WIN)** |
| **`ctx_64k` Decode (`needle=True`)** | **120.53 tok/s** | 39.55 tok/s | 105.59 tok/s | **104.09 tok/s** | **`2.63×` faster** | `0.86×` |
| **`ctx_128k` Prefill** | 6,742 tok/s (19.3 s) | 292 tok/s (445 s) | 6,700 tok/s (19.4 s) | **6,687 tok/s (19.4 s)** | **`22.9×` faster** | **`0.992×` (TIE!)** |
| **`ctx_128k` Decode (`needle=True`)** | **138.82 tok/s** | 34.57 tok/s | 110.03 tok/s | **118.03 tok/s** | **`3.41×` faster** | `0.85×` |
| **`2u` Concurrency Aggregate** | 153.12 tok/s | 63.58 tok/s | 156.82 tok/s | **186.48 tok/s** | **`2.93×` faster** | **`+21.8%` FASTER (WIN!!)** |
| **`2u` Mean User Decode / TTFT** | 76.6 tok/s / 381 ms | 31.8 / 2,513 ms | 88.9 / 121.2 ms | **104.2 tok/s / 132.5 ms** | **`19.0×` TTFT** | **`+36.1%` user / `2.88×` TTFT (WIN)** |
| **`4u` Concurrency Aggregate** | 258.95 tok/s | 60.55 tok/s | 250.85 tok/s | **266.77 tok/s** | **`4.41×` faster** | **`+3.0%` FASTER (WIN!!)** |
| **`4u` Mean User Decode / TTFT** | 64.7 tok/s / 487 ms | 15.1 / 6,335 ms | 75.2 / 126.3 ms | **80.1 tok/s / 164.2 ms** | **`38.6×` TTFT** | **`+23.7%` user / `2.97×` TTFT (WIN)** |

## Key Engineering Milestones Delivered in v2–v7

1. **v7 Decode & Pipeline Overhaul (`compare-glm53f-sm80-v7.json`):**
   - **Zero-Sync Cross-Device Event-Chained 4-GPU Pipeline (`crates/engine/src/pipeline.rs`):** Replaced all 6 mid-pipeline host `stream.sync()` barriers across GPUs 0→1→2→3 with hardware/driver `CudaEvent` chaining (`send_ready_ev`, `peer_ready_ev`, `recv_done_ev`, `xfer_done_ev`) and by-value parameter writer kernels (`glm5_write_i32_2/4/8`), pre-queuing downstream GPU graphs while upstream stages compute.
   - **Unbiased Geometric MLE for Adaptive-K (`ema_acc / (ema_acc + ema_rej)`):** Fixed Jensen downward bias in acceptance estimation that previously clamped `K=3` prematurely on high-acceptance runs.
   - **Tensor Core Non-MoE Decode Kernels (`cuda/glm5_kernels.cu`):**
     - `mhc_fused_proj_sumsq_mma_kernel` (`dim3(2,32)` Split-K MMA) + fused `mhc_sinkhorn_collapse_rmsnorm_h4_kernel` (eliminates 90 Sinkhorn launches/step; `1.681 → 1.082 ms`).
     - `mla_absorb_q_mma_kernel` (`ldmatrix_m8n8_x4_trans`, `0.453 → 0.102 ms` = **4.44× faster**) & `mla_unabsorb_v_mma_kernel` (`0.424 → 0.112 ms` = **3.79× faster**, `1,500 GB/s`).
     - Strided Split-K `flash_mla_sparse_tc_bk32_kernel<true>` with empty-split fast-exit before loading `sQ` + vectorized `float4` merge (`0.991 → 0.406 ms` = **2.44× faster**).
     - Grid-Split-K Tensor Core `gemm_bf16_mma_grid_splitk_kernel` for `N <= 576` (`router_gemm`, `fgb_proj`, `df_sel_proj`).
   - **DFlash2 Critical-Path Fusions:** Single-pass register-cached Top-K (`DF_TOPK_CHUNKS=64`) + 1-warp zero-barrier `dflash2_selector_walk_warp256_kernel` (`select_tokens_d`: `0.166 → 0.073 ms` = **2.27× faster**), plus fused `glm5_dflash2_ctx_kv_rope_ring_store` (`E2E ingest + draft`: `3.241 → 3.015 ms`).
   - **Live 4-GPU Impact:** Single-user decode jumped up to **`+16.9%`** (`short_code_400`: `76.11 → 88.99 tok/s`, `short_prose_400`: `72.32 → 81.53 tok/s`, `ctx_16k`: `100.53 → 112.31 tok/s`, `ctx_128k`: `110.03 → 118.03 tok/s`), `2u` concurrency jumped **`+18.9%`** (`156.82 → 186.48 tok/s`, **+21.8% faster than vLLM PP4**), and `4u` concurrency hit **`266.77 tok/s`** (**beating vLLM PP4's 258.95 tok/s** with `2.97×` lower TTFT!).
2. **v6 Breakthroughs (`compare-glm53f-sm80-v6.json`):**
   - **Paired-Warp `PERM_X` + Direct-Atomic Marlin W4A16 Decode MoE (`1,490–1,502 GB/s` — 98.6% of the 1,524 GB/s physical HBM2e ceiling!):** Cut 42-layer `S=8 (U=48)` MoE from `23.90 ms` → **`17.56 ms`** (`-6.34 ms/step`), eliminating `Y_partials` + `moe_reduce_partials_vec_kernel` via L2-resident FP32 atomics and 4× `uint4` permuted `X` loads, plus raised thin BF16 GEMM `small_n` threshold to `N <= 576`.
   - **256-Thread Ping-Pong Smem Decode KDA + Fused `mHC+RMSNorm` + Fused `DFlash2`:** Cut 34-layer `kda_rec_spec` `2.71×` (`2.28 → 0.84 ms`), vectorized `K=4` conv1d `2.10×` (`0.49 → 0.23 ms`) and `rmsnorm_gated` (`1` warp/head, zero barriers), fused `glm5_mhc_pre_norm` (removing 90 `rmsnorm_bf16` launches/step), and fused `glm5_dflash2_conv_add_rmsnorm` (removing 20 launches/draft).
   - **4-Pillar 128K Prefill Overhaul (`5,144 → 6,700 tok/s`, `64K: 4,840 → 6,330 tok/s` beating vLLM!):**
     1. Tensor-Core cuBLAS `glm5_mhc_pre_norm` (`streams_bf16 @ fn_bf16^T` directly without `134 MiB` `scratch_flat_f32`): **`57 ms → 3.82 ms`** (`14.9×` faster per 2K chunk/GPU; `cos=0.999996`).
     2. 128-pool `cp.async + ldmatrix` DSA Prefill Indexer (`dsa_indexer_score_prefill_tc128_v6_kernel`) + `FlashMLA-TC BK=32` (`flash_mla_sparse_tc_bk32_kernel`, zero `w_k` split-K, `0` spills): cut full 128K DSA layer from `44.89 ms` → **`25.75 ms/layer`** (`1.74×` faster; `cos=0.999992`).
     3. Zero-spill 2-Half Paired-Warp `Marlin64` (`S >= 512`, `cos=1.000000`, `max_err=0.000e0`): cut `S=2048` MoE from `10.93 ms` → **`10.13 ms/layer`**.
   - **Fused GPU-3 Verify + DFlash2 Ingest + Draft + Recalibrated v6 Adaptive-K (`COSTS=[1.00, 1.09, 1.17, 1.24, 1.31]`):** Eliminated the extra CPU round-trip and GPU-3 queue delay on every step (`2u` jumped `125.3 → 156.82 tok/s` beating vLLM; `4u` jumped `227.3 → 250.85 tok/s` with `126.3 ms` TTFT!).
2. **Full-VRAM Auto KV Sizing + Verified 1M (`1,048,576`) Context Window:**
   - `--gpu-memory-utilization 0.95 --max-seq-len 0` auto-allocates **`3,342,336` total KV tokens** (`835,584`/slot × 4 slots = **`1.74×` vLLM's pool**).
   - With `--max-num-seqs 3 --max-seq-len 1048576 --gpu-memory-utilization 0.95`, allocates **3 simultaneous 1M-context slots (`3,145,728` tokens)**; GPU 0 1M-position functional test (`past_len=1,048,568, S=8`) verified `PASS` at **`2.06 ms/layer`**.
   - Fixed 40 MiB ring-buffered `DFlash2Cache` with sliding-window prefill skip and no-op `DsaLayerState::reset()`.
2. **Native `sm_80` Tensor Core Kernel Upgrades (All 5 Real-Weight Stage 3 CPU-Oracle Gates `PASS`):**
   - **Zero-Smem, Zero-Sync, 64-Reg Marlin W4A16 Decode MoE** (`ld.global.cs` streaming loads + `nosmem_sk<2>` for `S<=2`, O(1) parallel smem dedup): boosted realistic `U=48..64` bandwidth from `~1,045 GB/s` → **`1,212–1,252 GB/s`** (`S=1 U=8`: `781 → 1,041 GB/s`).
   - **Chunkwise Tensor Core KDA Prefill (`C=32`, exact WY + difference decays `exp(G_t - G_tau)`) + Parallel Conv1d**: verified `out_cos=0.999996, out_max_err=1.221e-4`, cut `S=1024` full KDA layer from `7.28 ms` → **`3.63 ms/layer`** (`2.0×` faster).
   - **Tiled 64-Token × 64-Pool Zero-Heap Tensor Core DSA Indexer + 4-Pass Parallel Radix-Select** (`DSA_SCORE_MAX_POOLS=262208` -> >1M ctx): cut 128K decode indexer `6.04×` (`15.33 → 2.24 ms` × 11) and accelerated 128K prefill (`5,144 tok/s`, faster than 64K's `4,840 tok/s`!).
   - **`FlashMLA-TC`** (Split-K=8 decode `13.9×` faster, `cos=0.999993`), **`FlashGQA-TC`** (`DFlash2` at full `ctx=2048`: `8.63 → 3.11 ms`), **`Marlin32` `WARPS=8` `ld.cs` Prefill** (`6.71 → 6.00 ms/layer`), **Vectorized 16B RMSNorm / Add**, **BF16 Thin GEMM** (`1,538 GB/s` on `qkv_proj` & `lm_head`).
3. **4-GPU Pipelined Multi-Slot Engine (`crates/engine/src/pipeline.rs`):**
   - Optimal `13/11/11/10` layer split, per-stage `side_stream` shared-expert overlap (CUDA-Graph captured), dedicated non-blocking async PCIe transfer streams with background deferred decode `aux_tap` copies, 5-depth calibrated adaptive-K CUDA Graphs (`S=4..8`), and per-pair CUDA-Graphed 2-user `ForwardBatch` micro-batching under load (`4u` jumped from `60.6 → 227.3 tok/s`).
