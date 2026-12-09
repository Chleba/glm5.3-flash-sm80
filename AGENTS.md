# AGENTS.md

Project: `glm53f-sm80` — native Rust + CUDA (sm_80) inference engine for GLM-5.3-Flash
(W4A16 INT4 MoE + hybrid KDA/DSA + mHC + native vision ViT + DFlash2 block-diffusion
speculative decoding). Zero-Python. OpenAI-compatible HTTP/SSE server + live web dashboard.
Tested on 4× NVIDIA CMP 170HX 64 GiB (PCIe Gen2 ×4, P2P disabled).

## Workspace layout

- `crates/kernels` (`glm5-kernels`): Rust FFI bindings to native CUDA kernels; `build.rs`
  auto-detects `CUDA_HOME`/`nvcc`, links `cuda/libglm5_sm80.a`.
- `crates/engine` (`glm5-engine`): model loader (safetensors mmap), 4-GPU pipeline, DFlash2,
  CPU oracle, vision. Modules: `chat`, `config`, `cpu_oracle`, `dflash2`, `gates`, `model`,
  `pipeline`, `safetensors`, `vision`.
- `crates/profiler` (`glm5-profiler`): op profiler (`ProfilerLevel` Off/Counters/Sampled/Trace),
  constants `NUM_ROUTED_LAYERS=42`, `NUM_EXPERTS=288`; exports JSONL + offline HTML dashboard.
- `crates/server` (bin `glm53f-sm80`): clap CLI + Axum server. `main.rs` (routes, handlers),
  `dashboard.rs` — the entire dashboard is ONE Rust string constant `DASHBOARD_HTML`; edit
  JS/CSS there, there are no separate web assets.
- `cuda/`: `glm5_kernels.cu` (~11.7k lines, all sm_80 kernels), `glm5_kernels.h` (C FFI),
  `Makefile` (`nvcc -arch=sm_80` → `libglm5_sm80.a`; `verify_elf` target enforces real SASS,
  no PTX-only fallback).
- `tools/`: `compare_engines.py` (OpenAI SSE benchmark suite), `gpu_probe`, `profile_ops`.
- `evidence/`: benchmark JSONs, profiler artifacts (`profiler-dashboard.html`,
  `profiler-trace.jsonl`), hardware reports.
- `metadata/`, `notes/`: currently empty. `docs/`: only `dashboard.gif`.
- `GLM-5.3-Flash-SM80-RUNBOOK.md`: PLAN-ONLY development runbook for a separate host workdir —
  describes gates/stages, NOT the current built state. Don't confuse it with reality.

## Model architecture (from RUNBOOK/config)

- 45 text layers: 3 dense + 42 sparse MoE (layers 3–44); 34 `linear_attention` (KDA) +
  11 `deepseek_sparse_attention` (DSA) at indices 3,7,…,43.
- MoE: 288 routed experts, top-8 + 1 shared expert; FP32 sigmoid `noaux_tc` routing with
  `e_score_correction_bias`; `norm_topk_prob=true`; `routed_scaling_factor=2.5`.
- Weights: `canada-quant/GLM-5.3-Flash-W4A16-MTP` (177.7 GiB, compressed-tensors symmetric
  group-128); router/gate weights BF16/F32 unquantized; per-expert W4A16 Marlin repack happens
  ON GPU at load time (`glm5_repack_w4a16_marlin`).
- Optional DFlash2 drafter (~2.18 GiB, K=7, block_size=8); BF16 vision ViT on GPU 0
  (~1.05 GiB, ~15 ms per 448×336 image).

## Build & run

- `./install.sh` — checks toolchain, detects `CUDA_ARCH` (default `sm_80`) + CUDA Toolkit
  12.x/13.x, runs `make -C cuda all` + `cargo build --release --bin glm53f-sm80`, verifies
  embedded SASS via `cuobjdump`. Flags: `--no-install`, `--test`, `--download-models`,
  `--models-dir=`, `--prefix=`.
- Manual: `make -C cuda all && cargo build --release --bin glm53f-sm80`. Tests:
  `cargo test --release`.
- `./serve.sh` — wrapper for `glm53f-sm80 serve`. Env: `MODEL_DIR`
  (default `./models/GLM-5.3-Flash-W4A16-MTP`), `DFLASH2_DIR`, `HOST=0.0.0.0`, `PORT=8000`,
  `GPU_MEMORY_UTILIZATION=0.95`, `MAX_SEQ_LEN=0` (auto-size KV to fill VRAM, up to 1M ctx),
  `MAX_NUM_SEQS=4`, `PROFILER=off`; extra args pass through.
- CLI subcommands: `serve`, `generate` (`--chat/--prompt/--image/--max-tokens/--temperature`),
  `bench`, `verify-gates`. Important serve flags: `--model-dir`, `--dflash2-dir`, `--no-dflash2`,
  `--no-vision`, `--host`, `--port`, `--served-model-name`, `--max-seq-len`,
  `--gpu-memory-utilization`, `--max-num-seqs`, `--max-chunk-tokens`,
  `--profiler` (off|counters|sampled|trace).
- Endpoints: `/v1/models`, `/v1/chat/completions` (text + `image_url` + tools/tool_calls),
  `/v1/completions`, `/dashboard`, `/api/telemetry` (GET), `/api/telemetry/reset` (POST),
  `/v1/profiler/dashboard`.

## Telemetry & MoE expert histogram (important for analytics work)

- Live telemetry: `LiveTelemetry` atomics in `crates/engine/src/pipeline.rs` (~lines 86–111),
  incremented inline in the request path; snapshot via `DashboardHub` in
  `crates/server/src/dashboard.rs`; browser polls `/api/telemetry` every 500 ms. ALL in-memory —
  nothing persists to disk.
- Per-expert activation counters ALREADY EXIST: `MoeWeights.d_expert_hist`: `DeviceBuf`
  (one u32 per expert, per MoE layer, allocated zeroed at `model.rs` ~line 380); CUDA kernel
  `moe_router_topk_kernel` does `atomicAdd(&expert_hist[chosen], 1)`
  (`cuda/glm5_kernels.cu` ~lines 9993–10065, graph-safe); read via
  `PipelineEngine::read_expert_hist()` (`pipeline.rs` ~1091–1098, `StageMsg::ReadExpertHist`,
  ~11 KiB D2H per GPU); reset via `reset_telemetry()`/`StageMsg::ResetExpertHist`.
- Server aggregates into `ExpertMatrixSnapshot` (`dashboard.rs` ~470–540): cumulative + delta
  per `[layer][expert]`, `top_live`/`top_total` (12 entries each); dashboard renders 42×288
  heatmap canvas + "Top Active Experts (Live)" list.
- Profiler (trace level) additionally records per-step routed expert assignments:
  `prof.record_moe_step(...)` with `moe_topk_idx` (`model.rs` ~1073–1081); exports to
  `evidence/profiler-trace.jsonl` + `profiler-dashboard.html`.

## Hardcoded constants / gotchas

- Expert count 288 appears as floor/headroom in scratch sizing:
  `tc.n_routed_experts.max(288)` (`model.rs` ~522–524), `+288` tile headroom in
  `glm5_moe_w4a16_marlin_gpu` (`glm5_kernels.cu` ~4114–4176), shared-mem arrays sized 512 in
  router/dedup kernels. Config-driven elsewhere.
- No expert masking/disabling mechanism exists at inference time (verified by grep — no
  `expert_mask`/blacklist anywhere).
- sm_80 native SASS only — no PTX fallback; CUDA toolkit required at build time.
- Commit style: short conventional subjects, e.g. "README: add live dashboard screenshot",
  "feat: ...", "chore: ...".
- `.playwright-cli/` and `target/` are local tooling/build dirs — never commit them.

## When working in this repo

- Read `README.md` for benchmarks/highlights, RUNBOOK for architecture detail (with the
  plan-only caveat), `evidence/STATUS.md` for current state.
- Dashboard UI changes → edit the `DASHBOARD_HTML` string in `crates/server/src/dashboard.rs`
  (self-contained HTML/CSS/JS, zero CDN deps).
- Kernel changes → `cuda/glm5_kernels.cu` + FFI decl in `crates/kernels/src/lib.rs` + header
  `cuda/glm5_kernels.h`; rebuild with `make -C cuda all`.

---
Last verified: 2026-12-09 — facts gathered by a repo inspection pass.
