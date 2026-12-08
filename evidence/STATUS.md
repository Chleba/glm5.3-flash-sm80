# Status — GLM-5.3-Flash Native SM80 Engine (4× CMP 170HX)

- **Timestamp (UTC):** 2026-12-08T22:10:00Z
- **Workdir:** `/home/chleba/glm53f-sm80/`
- **Operator-Approved Scope:** Local W4A16 INT4 (`compressed-tensors`, symmetric group-128) target checkpoint `/home/chleba/models/GLM-5.3-Flash-W4A16-MTP` (45 text layers = `162.80 GiB` + 24-layer BF16 `glm5_next_vision` ViT = `1.05 GiB`, 100% HBM-resident across 4× unlocked 64 GiB CMP 170HX GPUs) + native `sm_80` **DFlash2** block-diffusion speculative drafter `/home/chleba/models/GLM-5.3-Flash-DFlash2` (`K=7`, `block_size=8`, 5 layers on GPU 3).
- **Overall Status:** **Stages 0–6 + Native SM80 Vision PASS (v7 Multimodal Production Engine + Portable Community Installer)** — native `sm_80` ELF cubin verified (`glm53f-sm80.1.sm_80.cubin`), embedded CUDA `RUNPATH` (zero `LD_LIBRARY_PATH` required), all 5 real-weight text CPU-oracle gates PASS, native `glm5_next_vision` PyTorch oracle parity verified (`PATCHES max_abs_err=0.0`, full 24-layer ViT `15.2 ms` on GPU 0, `cos=0.9908` vs FP32 matching HF BF16 `0.9943`), live 4-GPU single- & multi-image `/v1/chat/completions` verified (shapes, colors, OCR, cross-image reasoning) with **zero KV capacity loss** (`3,342,336` KV tokens at `util=0.95`, full **1M `1,048,576` context window** × 3 slots).

## Stage & Gate Summary

| Stage | Deliverable | Status | Key Measured Evidence |
|---|---|---|---|
| 0 Inventory + Metadata | `evidence/host-inventory.txt`, `evidence/hardware.json`, `evidence/manifest-inputs.json` | `PASS` | 4× CMP 170HX (`sm_80`, 65,536 MiB reported), i7-5930K, 62 GiB RAM, `nvcc` 13.2.86, `rustc` 1.100.1. Exact `config.json` verified: 45 layers (34 KDA + 11 DSA), `num_attention_heads=64`, `index_n_heads=32`, `linear_num_heads=64`, 288 experts, top-8 + 1 shared. |
| 1 Hardware Probe | `evidence/probe-report.json`, `tools/gpu_probe` (`sm_80` ELF) | `PASS` | All 4 cards: 74 SMs, `63.40 GiB` usable HBM, **0 errors** on `60.0 GiB` high-address integrity test, pairwise P2P `can_access=false` (`1.60 GB/s` via host; physical link counters `UNAVAILABLE`). |
| 2 CPU Oracle + Synthetic Fixture | `crates/engine/src/cpu_oracle.rs`, `crates/profiler/src/lib.rs` | `PASS` | Deterministic FP32 CPU reference oracle matching `modeling_glm5_next.py`; `cargo test --release` passes Stage 5 synthetic profiler fixture. |
| 3 Native `sm_80` Kernels + Gates | `cuda/glm5_kernels.cu`, `evidence/kernel-gates.json` | `PASS` | Verified `glm53f-sm80.1.sm_80.cubin` via `cuobjdump --list-elf`. All 5 real-weight gates PASS: `mHC` (`0.0`, cos `1.000000`; `mhc_pre_norm` `S=2048` `14.9×` faster, `cos=0.999996`), `dense MLP` (`4.88e-4`, cos `0.9999999`), `KDA` (`3.05e-5`, cos `0.999999`; 256-thread decode `2.71×` faster), `DSA FlashMLA-TC BK=32 + 128-pool ldmatrix Indexer` (`7.81e-3`, cos `0.999993`; 128K prefill `25.75 ms/layer`, `cos=0.999992`; 1M-position PASS at `2.06 ms/layer`), `Marlin W4A16 MoE` (`2.44e-4`, cos `0.999998`, **`1,502 GB/s`** decode; `Marlin64` `cos=1.000000`, `0.000e0`). |
| 4–5 Rust 4-GPU Pipelined Engine | `target/release/glm53f-sm80`, `crates/engine/src/pipeline.rs` | `PASS` | `13/11/11/10` partition (`40.6 / 41.6 / 41.6 / 39.0 GiB` weights), auto-VRAM KV (`3,342,336` tokens = `836K`×4 or `1M`×3 at `util=0.95`), dedicated async PCIe transfer streams, side-stream shared-expert overlap, fused GPU-3 verify+ingest+draft, 5-depth calibrated v6 adaptive-K CUDA Graphs (`S=4..8`), per-pair `ForwardBatch` CUDA Graphs, OpenAI `/v1/models`, `/v1/chat/completions`, `/v1/completions` SSE. |
| 6 Head-to-Head Benchmark (`v7` vs `vLLM PP4`) | `evidence/compare-glm53f-sm80-v7.json`, `evidence/engine-comparison.md` | `PASS` | Cold startup **412.6 s** (`2.09×` faster than vLLM's 864 s); KV pool **3.34M tok** (`1.74×` vLLM, full 1M ctx); `ctx_64k` prefill **6,270 tok/s** (**beats vLLM's 6,219**); `ctx_128k` prefill **6,687 tok/s** (`19.4 s`, ties vLLM's `6,742`) / **118.03 tok/s decode** (`needle=True`); `short_code_400` **88.99 tok/s** (`0.96×` vLLM); `2u` concurrency **186.48 tok/s** (**`+21.8%` faster than vLLM's 153.12**) with **132.5 ms TTFT** (`2.88×` faster); `4u` concurrency **266.77 tok/s** (**`+3.0%` faster than vLLM's 258.95**) with **164.2 ms TTFT** (`2.97×` faster). |

## Launching With Full 1M Context Window

```bash
# Full 1M (1,048,576) context x 3 concurrent slots (3,145,728 total KV tokens — no LD_LIBRARY_PATH needed!):
./target/release/glm53f-sm80 serve \
  --model-dir /path/to/GLM-5.3-Flash-W4A16-MTP \
  --host 0.0.0.0 --port 8000 \
  --gpu-memory-utilization 0.95 \
  --max-seq-len 1048576 \
  --max-num-seqs 3 \
  --max-chunk-tokens 2048

# Maximum 4-slot throughput (835,584 ctx x 4 slots = 3,342,336 total KV tokens):
./target/release/glm53f-sm80 serve \
  --model-dir /path/to/GLM-5.3-Flash-W4A16-MTP \
  --host 0.0.0.0 --port 8000 \
  --gpu-memory-utilization 0.95 \
  --max-seq-len 0 \
  --max-num-seqs 4 \
  --max-chunk-tokens 2048
```

## Evidence & Artifacts

- [engine-comparison.md](file:///home/chleba/glm53f-sm80/evidence/engine-comparison.md)
- [compare-glm53f-sm80-v7.json](file:///home/chleba/glm53f-sm80/evidence/compare-glm53f-sm80-v7.json)
- [compare-glm53f-sm80-v6.json](file:///home/chleba/glm53f-sm80/evidence/compare-glm53f-sm80-v6.json)
- [compare-glm53f-sm80-v5.json](file:///home/chleba/glm53f-sm80/evidence/compare-glm53f-sm80-v5.json)
- [compare-vllm-pp4.json](file:///home/chleba/glm53f-sm80/evidence/compare-vllm-pp4.json)
- [kernel-gates.json](file:///home/chleba/glm53f-sm80/evidence/kernel-gates.json)
- [probe-report.json](file:///home/chleba/glm53f-sm80/evidence/probe-report.json)
- [bench-report.json](file:///home/chleba/glm53f-sm80/evidence/bench-report.json)
