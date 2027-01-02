# OctaQuanta (`ODCE8`) — AI Agent Setup Guide

Want your AI coding agent (Claude Code, Cursor, Codex, Antigravity, Copilot, Gemini CLI) to set up OctaQuanta automatically on **any** machine? Paste the prompt below directly into your agent.

---

## 1. Copy-Paste Prompt for Your AI Agent

```text
Set up OctaQuanta (ODCE8) on this machine so I can run published Qwen4-35B-A3B models or quantize and run any supported Dense, MoE, or DeepSeek MLA model locally at maximum speed and quality with zero manual tweaking.

Goal:
1. Inspect my OS, CPU, system RAM, GPU vendor/model, GPU VRAM, and free disk space.
2. Pick the best OctaQuanta runtime and model variant (or quantize my HF model with `octaquanta-quantize`) for my exact hardware using the rules below.
3. Clone/build or download the prebuilt runtime and model files, keep all automatic ODCE8 optimizations enabled, and start the local server.
4. Verify the server responds to a quick test prompt and report the exact URL, model, backend, active optimizations, and any optional override flags.

Strict Rules:
- NEVER use stock llama.cpp, stock Strata, or stock LM Studio — they cannot read ODCE8 tensor types (codes 4, 9-13 / GGML 44-50).
  - For `.strata v1.1` / `.strata v2` (`schema_version=2`): use https://github.com/mhndayesh/octaquanta-Strata (branch `odce8-q4lite`).
  - For `.gguf`: use https://github.com/mhndayesh/octaquanta-llama.cpp (branch `octaquanta`).
  - For quantizing/exporting models (any supported Dense, MoE, or DeepSeek MLA model): use https://github.com/mhndayesh/OctaQuanta (branch `main`, CLI `octaquanta-quantize`).
- Supported architectures (`T-028`/`T-031`, Block-256 RHT & GeGLU automatic):
  - Dense: `llama`, `mistral`, `qwen2`, `smollm3`, `qwen3`, `gemma2`, `gemma3`, `muse_glimmer` (`Muse-Glimmer-1.5-30B`).
  - Generic MoE: `qwen3_moe`, `mixtral`.
  - DeepSeek MLA: `deepseek_v2`, `deepseek_v3`.
  - Flagship hybrid MoE+GDN+PLE: `qwen4_moe` (`Qwen4-35B-A3B`, `.strata v1.1` + GGUF).
- Vendor routing (`T-032` / `T-039` 4-vendor GPU support — **honest verification status:** AMD RDNA4 `gfx1201` live-verified on RX 9070 XT; NVIDIA CUDA IMMA in `octaquanta-llama.cpp` **community-verified on RTX 5070 Ti `CUDA 13.1`** (`60.4 t/s` `e8p12` / `46.6 t/s` `s4k` at 32K ctx, PR #1); `octaquanta-Strata` NVIDIA IMMA, Apple Metal, and Intel SYCL are host-emulated math-parity verified & 4-vendor CI-wired, awaiting community hardware validation):
  - AMD ROCm (RX 6000 RDNA2 / RX 7000 RDNA3 / Strix Halo RDNA3.5 / RX 9000 RDNA4 / RDNA1 / MI* CDNA): BOTH forks have native GPU kernels (exact same `v5` & `.strata v2` files). Live published benchmarks are from **AMD RX 9070 XT (`gfx1201`)**. Prefer `octaquanta-Strata` for peak Qwen4 speed (up to `5,851 t/s` `pp2048` / `198.5 t/s` MTP2 / `175.3 t/s` @ 16K) or `octaquanta-llama.cpp` for OpenAI-compatible GGUF server / Flash Attention KV / Muse 1.5 Dense (`1,247.1 t/s` `pp512` / `42.4 t/s` `tg128` on `e8p12`).
  - NVIDIA CUDA (`sm_60..sm_120`): BOTH forks have native CUDA kernels **plus Tensor Core INT8 IMMA (`m16n8k32` on `sm_80+`, `4× m8n8k16` on `sm_75`)** prefill for `.strata v2` / Dense GGUF (host-emulated bit-exact parity verified, CI-wired; `ODCE8_CUDA_IMMA=0` in `octaquanta-llama.cpp` or `STRATA_V2_CUDA_IMMA=0` in `octaquanta-Strata` forces portable `dp4a`).
  - Intel Arc (SYCL / oneAPI 2026.1): BOTH forks have native SYCL kernels — `octaquanta-Strata` (codes `9..13` + `.strata v2` via `q4_sy_v2.cpp`) and `octaquanta-llama.cpp` (`ggml-sycl/odce8.{hpp,cpp}`, all 7 types `44..50` + all 6 ops, SLM-tiled `32×32` GEMM). Host-emulated parity verified & CI-wired.
  - Apple Silicon (M1–M5 Metal): BOTH forks have native pure-MSL kernels — `octaquanta-Strata` (codes `9..13` + standalone `strata-v2-metal` / `v2_odce8.metal`) and `octaquanta-llama.cpp` (`ggml-metal/kernels/odce8.metal`, all 7 types `44..50` + `32×32` `simdgroup_float8x8` MM + all 6 ops). Host-emulated parity verified & CI-wired.
  - CPU-only (x86-64 AVX2/AVX-512, ARM64 NEON): either fork works (`-ngl 0 --no-repack` in `octaquanta-llama.cpp`).
- Model choice (from https://huggingface.co/collections/mhndayesh/octaquanta):
  - **Muse-Glimmer-1.5-30B (Dense 30B, single-file `e4l4` GGUF / `.strata v2`):**
    - GGUF: https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF (all 5 fit **100% in 1x 16 GB VRAM**; always pass `-ub 512` on Windows 16 GB WDDM! `muse15_s4k.gguf` `13.78 GiB` beats Meta `INT4-Q4_K` PPL `6.7764` vs `6.8444`; `muse15_e8p12.gguf` `7.96 GiB` is fastest at `1,247.1 / 42.4 t/s`; optional `Muse-Glimmer-1.5-30B-mmproj-F16.gguf` for vision).
    - Strata v2: https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata (`9.11–14.92 GiB`, `5/5 graph_parity_64: True`, up to `1,004.1 pp512 / 37.3 plain / 54.2 std / 83.6 rep t/s` on `muse15_e8p12`, `128/128` bit-exact; full SHA-256 check via `--info --verify` or `STRATA_VERIFY_SHA256=1`).
  - **Qwen4-35B-A3B (MoE 35B-A3B):**
    - Single 16 GB GPU (Strata): `qwen4_v5_e8p12.strata` (`5,548` `pp512` / `195.8 t/s` MTP / `175.3` @ 16K, smallest), `qwen4_v5_fast_mix.strata` (`5,135` plain `pp512` / `167.3 t/s` MTP `q4_0` / `143.1` @ 16K), `qwen4_v5_mix_e8p12_qtip30.strata` (`7.3119` PPL), or `qwen4_v5_qtip25.strata` (`7.2809` PPL) + `Qwen4-35B-A3B-PLE-Q4_0.gguf` + `Qwen4-35B-A3B-MTP.strata`.
    - Single 16 GB GPU (GGUF): `qwen4_v5_fast_mix` (`102.5` plain / `86.1` @ 16K, fastest 1x 16 GB MTP2 `109.9 t/s`), `qwen4_v5_mix_e8p12_qtip30`, `qwen4_v5_e8p12`, or `qwen4_v5_qtip25` (`_mtp25` saves `-283 MB` VRAM).
    - Dual 16 GB GPUs or 24+ GB GPU: `qwen4_v5_ultra` (**`7.1689` PPL `q8_0` / `7.1656` `f16`, beats FP8 `7.2061`**; Strata `--gpu2 1 --spec 3` **`191.9 t/s`** / `143.9` @ 16K / `3,028` `pp512`, `llama.cpp` `-sm layer` `84.4 t/s` / **`3,434` `pp16384`**), `qwen4_v5_ultra_lite` (`7.2256` PPL, `189.4 t/s` `--spec 3` `k8v4`), or `qwen4_v5_qtip30` (**`7.1815` PPL `q8v4`, beats FP8**). Note: on Windows ROCm WDDM (no P2P), use Strata `--gpu2 1` rather than `--ep-gpu2 1`; on Linux ROCm/CUDA and Windows NVIDIA CUDA, `--ep-gpu2 1` uses direct P2P when supported.
- Verify before finishing: for `octaquanta-llama.cpp`, confirm HTTP `/health` returns OK and run one short non-empty generation prompt; for `octaquanta-Strata` (`--serve` uses a stdio line protocol, not HTTP), send a short prompt through the stdio protocol (or wrap it with `terminal/serve/server.py` for HTTP `/health`). Print the final launch command + stop command.
- Keep everything local and ask before installing system drivers/CUDA/ROCm or deleting existing files.
```

---

## 2. Hardware -> Stack & Variant Decision Table

| Hardware | Recommended Stack | Native GPU Kernels | Recommended Published Model | Expected Role |
|---|---|---|---|---|
| **AMD ROCm** (`gfx906..gfx1201`) | `octaquanta-Strata` or `octaquanta-llama.cpp` | YES (both; RDNA4 `WMMA_I8`, **live-verified on RX 9070 XT**) | `qwen4_v5_fast_mix` / `qwen4_v5_e8p12` (1x 16 GB) / `qwen4_v5_ultra` (2x 16 GB) | Fastest on 1x 16 GB (`140-196 t/s` Strata, `95-110 t/s` GGUF) |
| **NVIDIA CUDA** (`sm_60..sm_120`) | `octaquanta-Strata` or `octaquanta-llama.cpp` | YES (both; INT8 IMMA `sm_75+` + `dp4a`, CI-wired; `octaquanta-llama.cpp` **community-verified on RTX 5070 Ti `CUDA 13.1`**) | `qwen4_v5_mix_e8p12_qtip30` (1x 16 GB) / `muse15_e8p12` (`60.4 t/s` @ 32K) / `qwen4_v5_qtip30` (24 GB+) | Full native GPU kernels (RTX 5070 Ti `2.73×` IMMA prefill speedup) |
| **Intel Arc** (SYCL / oneAPI 2026.1) | `octaquanta-Strata` or `octaquanta-llama.cpp` | YES (both; `q4_sy_v2.cpp` + `ggml-sycl/odce8.cpp`, CI-wired) | `qwen4_v5_e8p12` / `muse15_e8p12` | Native GPU kernels (community validation welcome) |
| **Apple Silicon** (M1-M5 Metal) | `octaquanta-Strata` or `octaquanta-llama.cpp` | YES (both; `strata-v2-metal` + `ggml-metal/kernels/odce8.metal`, CI-wired) | `qwen4_v5_e8p12` / `muse15_e8p12` | Native GPU kernels (community validation welcome) |
| **CPU-only** (x86-64 / ARM64) | Either fork | CPU (`AVX2`/`AVX-512`/scalar) | `qwen4_v5_e8p12` or `qwen4_v5_mix_e8p12_qtip30` | Run `llama-server -ngl 0 --no-repack` |

---

## 3. What Runs Automatically vs Optional Overrides

### Enabled Automatically (Zero Config)
- **`OctaQuanta` (Python quantizer):**
  - Auto-detects AMD ROCm (`hiprtc` -> `.hsaco`), NVIDIA CUDA (`nvrtc` -> `.ptx`), Intel XPU / Apple MPS / CPU (`pytorch_fallback` with exact math).
  - Persistently caches compiled fused kernels under `~/.cache/odc_e8_kernels`.
  - Auto-sets `TORCH_BLAS_PREFER_HIPBLASLT=1` on RDNA3/4 (`gfx11`/`gfx12`), `allow_tf32=True` on NVIDIA Ampere+, and enforces a 40 GB RAM guard.
  - Isolated 2-GPU worker (`--worker-gpu 1`) auto-selects `HIP_VISIBLE_DEVICES` (AMD) or `CUDA_VISIBLE_DEVICES` (NVIDIA).
- **`octaquanta-Strata` (`.strata v1.1` & `.strata v2`):**
  - Auto-detects `schema_version=2` (`.strata v2` Dense / MoE / DeepSeek MLA) vs `.strata v1.1` (`qwen4_moe`), with Block-256 RHT, GeGLU, `--kv fp16|int8|q4_0`, and decode graph capture (`STRATA_V2_NO_GRAPH=1` to disable).
  - `S-003` (`E8P12` 2 KiB LDS bit-31 parity + `QTIP` 16-bit loads) — always ON.
  - `STRATA_ODCE8_HOT_BITS=5` (bit-exact 5-bit hot-expert VRAM cache) — ON by default.
  - `STRATA_Q4_TIERED_HEAD=32768` (`S-004` tiered `lm_head`, `-43.3%` VRAM/BW) — **auto ON for ODCE8** (`0` to disable).
  - `STRATA_ODCE8_ACT_Q8=1` (Q8 activations on `N <= 16` routed MoE decode) — **auto ON for ODCE8** (`0` to disable).
  - `STRATA_Q4_MTP_BITS=4` & `STRATA_Q4_MTP_HEAD_Q4=1` (`S-005` Q4 MTP draft head) — **auto ON for ODCE8** (`0` to disable).
  - `STRATA_Q4_ONE_STREAM=1` — **auto ON on HIP+ODCE8** (`0` for dual-stream).
  - **Windows WDDM VRAM cliff protection (`T-026`):** auto reserve `min(1920 MiB, 12% VRAM)` (`STRATA_WIN_WDDM_RESERVE_MB=0` or `--vram-reserve` to override), Windows 16 GB MTP default chunk `512`, and auto-`--kv k8v4` at `--max-ctx >= 16384` on `<= 18 GiB` GPUs.
  - **RDNA4 fast prefill & signed `q4_0` KV WMMA fix (`T-029`, `v0.4.1`):** `STRATA_Q4_PF_I8=2` (1-slice INT8 prefill), `gdn_wmma_scan_y16`, fused `k_odce8_{rht,moe_act}_split_i8`, and signed `block_q4_0.d` `fabsf(...)` fix in `qsa_prompt_attn.cu`.
  - **Async PLE prefetch & compact `Q4_0` GPU dequant (`T-030`, `v0.4.2`):** `STRATA_Q4_PLE_ASYNC=1` & `STRATA_Q4_PLE_RAW=1` (7.11× smaller H2D payload, pageable double buffers, zero-event `N < 32` decode fast path, `hint_next` in 2×/MTP loops) — up to `5,548 t/s` `pp512` / `3,944 t/s` 8K prefill / `195.8 t/s` MTP (`e8p12`).
  - **Dense `.strata v2` RDNA3/4 WMMA, `BK=16` GQA, SHA-256 Verify & Persistent AutoTune v4 (`T-031` / `T-034` / `T-035`):** `STRATA_V2_AUTOTUNE=auto|0|force` + `OCTAQUANTA_CACHE_DIR` (`strata_v2_v4_*.cfg`, planar `uint4` WMMA up to `48.4 TFLOPS`, 3-barrier warp `FWHT-256`, `BS=512` pair-LUT QTIP decode `dmode=5`, `S8_K` Tensor Core prefill, Windows WDDM `<= 18 GiB` clamp `chunk=512, max_ctx=4096`, `--info --verify` / `STRATA_VERIFY_SHA256=1`, `5/5 graph_parity_64`).
  - **Lossless Bit-Plane `lm_head`, Default Suffix-Copy, 1-Graph MTP, `Tree16` & `DFlash-2` Auto-Detect (`T-037`, `v0.5.2`):** `STRATA_Q4_VHEAD_BP=1` / `STRATA_V2_VHEAD_BP=1` (auto on HIP RDNA3/4, `s4k` auto-skips), `STRATA_Q4_MTP_1GRAPH=1` + `STRATA_Q4_MTP_BPE=1`, default lossless Suffix-Copy (`STRATA_Q4_SUFFIX=1` / `STRATA_V2_SUFFIX=1`, `128/128` bit-exact), adaptive `1024`/`2048` Qwen4 prefill chunks (`5,851` plain / `5,535` MTP `pp2048`), Windows Clang **AVX2+FMA+F16C** CPU MoE offload, opt-in `--tree 16`, and silent-fallback `*.dflash2.strata` auto-detect (`STRATA_Q4_DFLASH2_AUTO=0` to disable).
  - **1-VGPR `QTIP` `reglut` (AutoTune `v5`), Fused `norm+RHT+Q8`, `G<=16` KV Halving & Strict `nvcc` Fix (`T-040` / `T-041`, `v0.5.4`):** `strata_v2_v5_*.cfg` (`dmode=6/7`, `0 B` spill on `gfx1201`), fused `.strata v2` `norm+RHT+Q8` / `add+norm+RHT+Q8` / `sigmoid_mul+RHT+Q8`, `G<=16` 2-heads-per-warp KV-read halving, 2-stage batched argmax, `k_route_rdna23` routing (`E<=256`), and file-scope `alignas(16) __device__ __constant__` QTIP half-LUT for strict `nvcc`.
  - `--split-layer 24` — auto-selected when `--gpu2` is passed.
- **`octaquanta-llama.cpp` (`.gguf`):**
  - `ODCE8_HOT_CACHE_MB=auto` (WDDM-safe `int8` hot-weight cache) — ON by default.
  - `ODCE8_WMMA_I8=1` (RDNA4 INT8 WMMA prefill) — ON by default (`0` for FP16).
  - `ODCE8_TIERED_HEAD=32768` (`S-004` tiered `lm_head`, `1.65x` faster) — **auto ON** (`0` to disable).
  - `ODCE8_MTP_HEAD_Q4=1` (`S-005` Q4 MTP draft head, `1.86x` faster) — **auto ON** (`0` to disable).
  - **All 10 valid Flash Attention KV pairs (`T-026`):** `-fa 1 -ctk/-ctv` verified for `f16`, `bf16`, `q8_0`, `q8_0-q4_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `f16-q8_0`, and `q8_0-f16`.
  - **Dense Block-256 GPU RHT, `64×128` WMMA, Fused Dense FFN & Persistent AutoTune v4 (`T-031` / `T-034` / `T-035`):** `ODCE8_AUTOTUNE=auto|0|force`, `ODCE8_FUSED_DENSE_FFN=1`, `OCTAQUANTA_CACHE_DIR` (`llama_odce8_v4_*.cfg`), pure 32-bit `__funnelshift_r` QTIP & `BS=512` persistent pair-LUT decode (`dmode=5`) (`muse15_s4k` `13.78 GiB` PPL `6.7764` beating Meta `INT4-Q4_K` `6.8444`, `muse15_e8p12` `7.96 GiB` `1,247.1 / 42.4 t/s`).
  - **Per-Graph RHT Dedup, 1-VGPR `QTIP` `reglut` (AutoTune `v5`), `2.00×` CPU `tg16` & Strict `nvcc`/ARMv7 Fixes (`T-040` / `T-041`, `v0.5.4`):** `odce8_rht_cache` in `llama-graph.{h,cpp}`, `llama_odce8_v5_*.cfg` (`dmode=6/7`), single-pass QTIP edge decode + AVX2/NEON `vec_dot`/FWHT-256/`KT*I` MoE (`e8p12` 28t CPU `tg16` `0.35 → 0.70`), `32×68` Metal/SYCL tiled GEMM padding, file-scope `__constant__` QTIP half-LUT for strict `nvcc`, and `__aarch64__` guard on `vaddvq_f32`.
  - Async D2D `h_nextn` MTP persistence, per-`buft` multi-GPU `-sm layer` RHT signs, and automatic Windows ROCm multi-GPU HIP Graph safety (`ODCE8_FORCE_MULTIGPU_GRAPHS=1` to override) — always ON.

### Optional Overrides (Only If Needed)
- **Disable any auto trick:** set its env var to `0` (e.g., `STRATA_ODCE8_ACT_Q8=0`, `STRATA_Q4_TIERED_HEAD=0`, `ODCE8_TIERED_HEAD=0`, `ODCE8_MTP_HEAD_Q4=0`, `ODCE8_HOT_CACHE_MB=0`).
- **Fit larger `qwen4_v5_qtip30` on 1x 16 GB GPU:**
  - Strata: fits `10,240/0` plain automatically; for MTP add `STRATA_Q4_TRUNK_COMPACT=gdn_s4`
  - `llama.cpp`: use `-sm layer` across 2x 16 GB GPUs (or `-ctk q8_0 -ctv q8_0` / `_mtp25` for tighter KV headroom)
- **Multi-GPU (2x 16 GB):**
  - Strata: `--device 0 --gpu2 1 --split-layer 24 --embed-host off`
  - `llama.cpp`: `-sm layer` (works cleanly across both GPUs thanks to per-`buft` RHT signs).

---

## 4. Quick Build & Launch Commands

### `octaquanta-llama.cpp` (GGUF)
```bash
# Linux / macOS auto-detect (builds if needed, downloads model, launches Web UI)
./scripts/octaquanta/octaquanta-launch.sh

# Windows 1-click launcher (prebuilt v0.5.4 9-arch ROCm `rdna234` or CPU AVX2 zip from GitHub Releases)
# https://github.com/mhndayesh/octaquanta-llama.cpp/releases/tag/v0.5.4
# Assets: octaquanta-llama-v0.5.4-win-x64-rocm-rdna234.zip, octaquanta-llama-v0.5.4-win-x64-cpu-avx2.zip
Start-OctaQuanta-Chat.bat

# Manual AMD ROCm (Linux)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DAMDGPU_TARGETS=gfx1201
cmake --build build --target llama-server llama-cli llama-bench -j

# Manual NVIDIA CUDA (Linux/Windows; add -DGGML_CUDA_NO_PEER_COPY=ON on Windows WDDM)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON
cmake --build build --target llama-server llama-cli llama-bench -j

# Manual Apple Silicon Metal (macOS)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=OFF
cmake --build build --target llama-server llama-cli llama-bench -j

# Manual Intel Arc SYCL (oneAPI)
source /opt/intel/oneapi/setvars.sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx
cmake --build build --target llama-server llama-cli llama-bench -j

# Serve Qwen4-35B-A3B with MTP(2), or Muse-Glimmer-1.5-30B (add -ub 512 on Windows 16 GB WDDM)
./build/bin/llama-server -m <shard1.gguf> -ngl 99 -c 4096 --spec-type draft-mtp --spec-draft-n-max 2 --host 127.0.0.1 --port 8080
./build/bin/llama-server -m muse15_s4k.gguf -ngl 99 -fa 1 -ub 512 -c 4096 --host 127.0.0.1 --port 8080
```

### `octaquanta-Strata` (`.strata v1.1` & `.strata v2`)
```bash
# Windows prebuilt (v0.5.4 9-arch ROCm RDNA2/3/3.5/4, bundled runtime DLLs):
# https://github.com/mhndayesh/octaquanta-Strata/releases/tag/v0.5.4
# Asset: octaquanta-strata-v0.5.4-win-x64-rocm-rdna234.zip

# AMD ROCm / HIP (Linux)
cmake -S engine/src/q4lite -B build-q4lite-hip -G Ninja -DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH="gfx1201"
cmake --build build-q4lite-hip --target strata-q4-lite q4_specmoeoff_cpu_test -j

# NVIDIA CUDA (adjust -DQ4LITE_CUDA_ARCH to match your GPU compute capability, e.g. 86, 89, 90, or 120)
cmake -S engine/src/q4lite -B build-q4lite-cuda -G Ninja -DQ4LITE_CUDA_ARCH="89" -DQ4LITE_BW_Q4=ON
cmake --build build-q4lite-cuda --target strata-q4-lite q4_specmoeoff_cpu_test -j

# Intel Arc SYCL (oneAPI)
cmake -S engine/src/q4lite/sycl/port -B build-q4lite-sycl -G Ninja -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx -DQ4LITE_SYCL=ON -DQ4LITE_SYCL_TARGETS=intel_gpu_bmg_g31
cmake --build build-q4lite-sycl --target strata-q4-lite -j

# Apple Silicon Metal (standalone .strata v2 runner, no metal-cpp required)
cmake -S engine/metal -B build-metal -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-metal --target strata-v2-metal -j

# Launch .strata v2 (e.g., Muse-Glimmer-1.5-30B — no --ple-gguf needed)
./build-q4lite-<backend>/strata-q4-lite --model muse15_e8p12.strata --kv int8 --serve

# Optional full SHA-256 integrity verification on any .strata file
./build-q4lite-<backend>/strata-q4-lite --model muse15_e8p12.strata --info --verify

# Launch (replace <backend> with hip, cuda, or sycl; omit --pack-s8 on sycl/port)
# Note: --serve speaks the stdio engine protocol (use terminal/serve/server.py for HTTP /health)
./build-q4lite-<backend>/strata-q4-lite \
  --model qwen4_v5_mix_e8p12_qtip30.strata \
  --ple-gguf Qwen4-35B-A3B-PLE-Q4_0.gguf \
  --mtp Qwen4-35B-A3B-MTP.strata \
  --spec 2 --ple-io mmap --serve
# (On HIP/CUDA, optionally add --pack-s8 for packed S8 trunk GEMVs.)
```

### `OctaQuanta` (Universal Quantizer & Exporter)
```bash
pip install -e .
python -m tests.test_arch_adapters
python -m tests.test_verify

# Quantize any supported HF model (Dense, MoE, or DeepSeek MLA) -> .strata v2 + GGUF
octaquanta-quantize --src <path/to/hf-model> --out-dir ./out --codec qtip25 --format both
```

---

## 5. Troubleshooting Cheat Sheet

- **Slow / host-spill warning (`experts spilled to host RAM`):** Use `--gpu2 1 --split-layer 24 --embed-host off`, `STRATA_Q4_TRUNK_COMPACT=gdn_s4`, or switch to a smaller 11.9-13.9 GB Tier 2 model (`qwen4_v5_e8p12`, `qwen4_v5_mix_e8p12_qtip30`, or `qwen4_v5_qtip25`).
- **Windows ROCm DLL not found:** Prepend `<ROCM_VENV>\_rocm_sdk_core\bin` to `PATH`.
- **Stale CMake cache after moving folders:** Delete `<build_dir>\CMakeCache.txt` and `<build_dir>\build.ninja`, then reconfigure.
- **Intel Arc or Apple Silicon user running `octaquanta-llama.cpp`:** Build with `-DGGML_METAL=ON` (macOS Apple Silicon) or `-DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx` (Intel Arc oneAPI) for native ODCE8 GPU kernels (host-emulated parity verified & CI-wired), or pass `-ngl 0 --no-repack` for CPU fallback.
- **Windows 16 GB WDDM dense 30B GGUF prefill collapse:** Always pass **`-ub 512`** (`-ub 1024` triggers WDDM eviction and collapses `pp2048`).
- **AutoTune cache reset after GPU/driver change:** Re-run with `ODCE8_AUTOTUNE=force` (`octaquanta-llama.cpp`) or `STRATA_V2_AUTOTUNE=force` (`octaquanta-Strata`).
- **Verify zero-config `OctaQuanta` CPU math:** `HIP_VISIBLE_DEVICES=-1 python -c "from tests.test_verify import test_cpu_unit_regressions; test_cpu_unit_regressions()"`.
