# Tickets

Every fix or edit starts here. Open the ticket *before* touching a file.
Lifecycle: OPEN -> FIXING -> CLOSED (resolution + commit ref) or WONT-FIX (reason required).
Never delete a ticket. Only one ticket may be FIXING at a time.

## Open
_none_

## Fixing
_none_

## Closed

### T-042 — `v0.5.4` 9-Arch Windows Prebuilt Packaging, Clean-`PATH` Verification, Doc Sync & Release Asset Upload
- **Status:** CLOSED
- **Opened:** 2027-01-02
- **Closed:** 2027-01-02
- **Area:** `OctaQuanta` (`README.md`, `AGENT_SETUP.md`, `TICKETS.md`, `CHANGES.md`), `Strata-odce8` (`README.md`, `AGENT_SETUP.md`, `docs/ODCE8_STANDARD.md`), `octaquanta-llama.cpp` (`README.md`, `docs/{OCTAQUANTA.md,AGENT_SETUP.md}`), hub `docs/` (`AGENT_SETUP.md`, `ODCE8_STANDARD.md`, `OCTAQUANTA_LLAMACPP.md`)
- **Resolution:**
  - Incrementally rebuilt all 3 `v0.5.4` Windows binary sets with `-j 28` (zero heavy GPU usage):
    - `Strata-odce8` 9-arch (`gfx1030..gfx1201`): `strata-q4-lite.exe`, `q4_odce8_gpu_test.exe`, `q4_specmoeoff_cpu_test.exe`, `q4_mtp_q4math_test.exe` (`rc=0`, synced SHA-256 to primary worktree).
    - `octaquanta-llama.cpp` 9-arch (`gfx1030..gfx1201`): all 16 `bin/*.{dll,exe}` (`rc=0`, synced SHA-256 to primary worktree).
    - `octaquanta-llama.cpp` CPU AVX2 (`build-cpu-win-rel`, MSVC `19.44.35228.0`, commit `97abc353d`): `llama-cli`, `llama-server`, `llama-bench`, `llama-perplexity` (`rc=0`).
  - Staged, clean-`PATH` verified (`PATH=C:\Windows\System32;C:\Windows`, `HIP_VISIBLE_DEVICES=""`, `q4_specmoeoff_cpu_test: ALL PASS`, `strata-q4-lite 0.1.78`, `llama-cli`/`llama-server`/`llama-bench` `rc=0`, `AST_PARSE_ERRORS=0`), and zipped with `testzip()` integrity check:
    - `octaquanta-strata-v0.5.4-win-x64-rocm-rdna234.zip` (`200,999,837 B`, SHA-256 `48f81159c541964963680e8eb774a31f4884cdc74dfdf6eda1cf9b43e3a3728f`).
    - `octaquanta-llama-v0.5.4-win-x64-rocm-rdna234.zip` (`439,732,808 B`, SHA-256 `c02d588e52d666f28fe5b60cd847633e5708531c5aa01f8262b6e0bf9429f185`).
    - `octaquanta-llama-v0.5.4-win-x64-cpu-avx2.zip` (`10,836,508 B`, SHA-256 `8b6e7159303002135d7b7b90dda1eb1b82b7725ccc3d82e785fa647e051ffc60`).
  - Updated all READMEs, `ODCE8_STANDARD.md`, `OCTAQUANTA.md`, and 4-way exact-SHA-256 `AGENT_SETUP.md` (`70D11F1094726B034DC9E63C02670E4F706FEE878CC0687D924D1B69314DD2EC`) to `v0.5.4` + `T-040`/`T-041`; uploaded prebuilt zips + `SHA256SUMS.txt` and refreshed all 3 `v0.5.4` (`Latest`) GitHub Release notes.
- **Docs to update:** `CHANGES.md`

### T-041 — Cross-Platform Portability Polish (Strict `nvcc` `__constant__` QTIP Half-LUT & ARMv7 `__aarch64__` Guard) + `v0.5.4` Release
- **Status:** CLOSED
- **Opened:** 2027-01-02
- **Closed:** 2027-01-02
- **Area:** `Strata-odce8` (`9400d62af`: `engine/src/q4lite/q4_odce8_dense.cu`), `octaquanta-llama.cpp` (`97abc353d`: `ggml/src/ggml-cuda/odce8.cu`, `ggml/src/ggml-cpu/{ops.cpp,quants.c}`), `OctaQuanta` (`pyproject.toml`, `octaquanta/__init__.py`, `TICKETS.md`, `CHANGES.md`)
- **Resolution:**
  - Moved `static constexpr uint32_t kHalf[32]` out of `__device__` functions (`d_qtip_half_lut_word` and `odce8_qtip_half_lut_word`) into file-scope `alignas(16) __device__ __constant__` arrays (`c_d_qtip_half_lut` / `c_odce8_qtip_half_lut`) for strict `nvcc` compatibility without `--expt-relaxed-constexpr`.
  - Guarded `vaddvq_f32` NEON paths in `ggml/src/ggml-cpu/ops.cpp` (`odce8_dot_f32_cpu`) and `ggml/src/ggml-cpu/quants.c` (`odce8_dot_f32_simd`) with `#elif defined(__ARM_NEON) && defined(__aarch64__)` for clean 32-bit ARMv7 fallback.
  - Bumped `OctaQuanta` to `0.5.4` and prepared `v0.5.4` source releases across all 3 repos (covering `T-040` + `T-041`).
  - **Verification (strictly CPU-only — zero GPU usage):** `Strata-odce8` `build-q4lite-hip-win` clean (`rc=0`), `q4_specmoeoff_cpu_test: ALL PASS` (`cuda_imma+cv: imma_i32_mismatch=0 rht_b256_max_err=1.49e-07 s4k_bad=0`), `q4_mtp_q4math_test: ok`; `octaquanta-llama.cpp` `build-hip-win-t2` & `build-cpu-win-rel` clean (`rc=0`), `llama-cli.exe --version` `rc=0`; `OctaQuanta` `py_compile`, `ruff --select F821,E9,F401`, `bandit -ll` clean, CPU-only `pytest` `20/20` passed.
- **Docs to update:** `CHANGES.md`

### T-040 — Cross-Vendor & All-AMD Lossless Performance Stack (Phases 1–6 + Post-Audit)
- **Status:** CLOSED
- **Opened:** 2027-01-01
- **Closed:** 2027-01-02
- **Area:** `Strata-odce8` (`c52d8dc9f`: `engine/src/q4lite/{CMakeLists.txt,q4_odce8_dense.cu,q4_odce8_v2.{hpp,cu},q4_moe.cu}`, `engine/src/v2/v2_engine.{hpp,cu}`, `engine/metal/kernels/{sk_codes,v2_odce8}.metal`, `engine/src/q4lite/sycl/port/sycl/q4_sy_v2.cpp`), `octaquanta-llama.cpp` (`51b7d71a4`: `ggml/src/ggml-hip/CMakeLists.txt`, `src/llama-graph.{h,cpp}`, `ggml/src/ggml-cuda/odce8.cu`, `ggml/src/ggml-cpu/{quants.c,ops.cpp}`, `ggml/src/ggml-quants.c`, `ggml/src/ggml-metal/kernels/odce8.metal`, `ggml/src/ggml-sycl/odce8.cpp`), `OctaQuanta` (`octaquanta/quantize_model.py`, `TICKETS.md`, `CHANGES.md`)
- **Resolution:**
  - **100% lossless** (zero format/size/PPL change) across AMD Wave32/Wave64, NVIDIA, Apple Metal, Intel SYCL, and AVX2/NEON CPU.
  - **Phase 1:** Zero-LDS 1-register odd-symmetric `QTIP` decode (`dmode=6/7` + AutoTune `v5`) across CUDA/HIP, Metal (simdgroup-uniform `reglut` helpers; non-shuffle preserved for divergent prefill), SYCL (subgroup-size-agnostic 128 B half-LUT) + fixed `smalln_planar<13,8>` `1,492 B` private scratch spill (`0 B` on `gfx1201`).
  - **Phase 2:** Per-graph `odce8_rht_cache` in `llm_graph_context` (`build_lora_mm`/`build_moe_ffn`) + `.strata v2` fused `odce8_rmsnorm_rht_b256_q8_planar`, `odce8_add_rmsnorm_rht_b256_q8_planar`, and `odce8_sigmoid_mul_rht_b256_q8_planar`.
  - **Phase 3:** `.strata v2` `G in (8,16]` 2-heads-per-warp fast path in `k_v2_gqa_prefill_shared_kv_bk16` (`-50%` KV reads/barriers on Muse 1.5 `G=16`) + 2-stage multi-CTA batched fused `scale+softcap+argmax`.
  - **Phase 4:** Qwen4 `v1.1` `k_route_rdna23` routing for `E <= 256` in `grouped_route`/`grouped_tc_route`.
  - **Phase 5:** Single-pass sliding QTIP edge decode (`ggml-quants.c`), AVX2+FMA/NEON `odce8_dot_f32_simd` (`quants.c`), AVX2/NEON FWHT-256 + `KT*I` MoE thread partitioning (`ops.cpp`), and `32×68` shared/local stride padding in Metal & SYCL.
  - **Phase 6:** Bounded 1-shard `StreamingSafetensorsReader._handle()` cache reused across `get_tensor`/`load_layer_weights` (closed on success and failure) + `TORCH_BLAS_PREFER_HIPBLASLT=1` default before `import torch` in `quantize_model.py`.
  - **Audit & CodeRabbit CLI:** 9-arch release builds (`Strata-odce8` `592.5s`, `octaquanta-llama.cpp` `1197.3s`, RC `0`); `gfx1201` `0` spills on `odce8.cu.obj` (`210`), `q4_odce8_v2.cu.obj` (`6`), `v2_engine.cu.obj` (`25`); `q4_specmoeoff_cpu_test` & `q4_odce8_gpu_test` `ALL PASS`; `OctaQuanta` `pytest` `28 passed`; `bandit -ll` `0` issues; `gitleaks` `0` leaks. Fixed all actionable CodeRabbit CLI findings across all 3 repos (bounded shard mapping, pre-import BLAS env, `reader.close()` in `try/except`+`finally`, guarded `--offload-jobs=9` with `-parallel-jobs=9` fallback, removed duplicate final `rmsnorm` in `v2_engine.cu`).
  - **Post-CR Benchmark #2 (RX 9070 XT GPU 0 + 28-thread i7-14700F CPU):** `octaquanta-llama.cpp` GPU 0 `s4k` `1178.51 / 37.10`, `qtip30` `1039.52 / 29.33` (`+3.3%` pp), `qtip_mix` `1046.57 / 28.94`, `qtip25` `1048.93 / 28.63` (`+3.2%` pp), `e8p12` `1252.23 / 42.67`; CPU 28-thread `e8p12` (`-ngl 0 -t 28 -p 64 -n 16`) `pp64` `34.96 -> 39.19` (`+12.1%`), `tg16` **`0.35 -> 0.70` (`2.00×`)**; `Strata-odce8 v2` `s4k` `925.82 / 30.60`, `qtip30` `859.86 / 26.15`, `qtip_mix` `866.37 / 25.83`, `qtip25` `859.63 / 25.53`, `e8p12` `1028.39 / 36.98` (`graph_parity_64: EXACT_MATCH`); Qwen4 `v1.1 e8p12` + PLE + MTP `--spec 2` **`107.54 plain / 181.96 tok/s IDENTICAL`**.
- **Docs to update:** `CHANGES.md`

### T-039 — Merge & Harden `octaquanta-llama.cpp#1` (NVIDIA CUDA `ctx.stream()` Fix + RTX 5070 Ti Community Verification)
- **Status:** CLOSED
- **Opened:** 2027-01-01
- **Closed:** 2027-01-01
- **Area:** `octaquanta-llama.cpp` (`ggml/src/ggml-cuda/odce8.cu`, `README.md`, `docs/{OCTAQUANTA.md,AGENT_SETUP.md}`), `Strata-odce8` (`AGENT_SETUP.md`), `OctaQuanta` (`AGENT_SETUP.md`, `TICKETS.md`, `CHANGES.md`)
- **Resolution:**
  - Reviewed and merged PR [`mhndayesh/octaquanta-llama.cpp#1`](https://github.com/mhndayesh/octaquanta-llama.cpp/pull/1) (`c34309638`, preserving `@Aishor`'s commit `e9d83d87b` fixing the `const ctx.stream()` NVIDIA CUDA compile error).
  - Follow-up hardening in `odce8.cu`: changed `odce8_has_cuda_imma_dev` and `odce8_log_device_once` to take non-const `ggml_backend_cuda_context & ctx` (removing `const_cast`), added `odce8_stream_is_capturing(stream)` early-return guard before allocating/synchronizing during CUDA Graph capture, and added `ggml_cuda_set_device(dev)` before the probe allocation.
  - Recorded the first community NVIDIA hardware benchmarks (`RTX 5070 Ti 16 GB`, `CUDA 13.1`, Windows 11, `32K` ctx filled `32,240p + 512g`, `-fa on -ub 512`, KV `f16`): `s4k` `1,220 / 46.6`, `qtip30` `612 / 41.4` (`224` pp with `ODCE8_CUDA_IMMA=0`, **2.73× IMMA speedup**), `qtip_mix` `730 / 40.3`, `qtip25` `894 / 38.4`, `e8p12` `1,118 / 60.4 t/s`.
  - Synced 4-way `AGENT_SETUP.md` (exact SHA-256 parity) and hub `docs/OCTAQUANTA_LLAMACPP.md`.
- **Docs to update:** `README.md`, `docs/OCTAQUANTA.md`, `AGENT_SETUP.md`, `CHANGES.md`

### T-038 — `v0.5.2` Release: `T-037` Hero Refresh, Strata Prebuilt Packaging, GitHub Releases & Hugging Face Sync
- **Status:** CLOSED
- **Opened:** 2026-12-31
- **Closed:** 2026-12-31
- **Area:** `OctaQuanta` (`pyproject.toml`, `octaquanta/__init__.py`, `README.md`, `AGENT_SETUP.md`, `assets/benchmarks/octaquanta_v5_hero.png`, `TICKETS.md`, `CHANGES.md`), `Strata-odce8` (`README.md`, `AGENT_SETUP.md`, `docs/ODCE8_STANDARD.md`, `assets/benchmarks/octaquanta_v5_hero.png`), `octaquanta-llama.cpp` (`docs/{AGENT_SETUP.md,assets/octaquanta_v5_hero.png}`)
- **Resolution:**
  - Refreshed the dual-model EffectCraft hero banner (`octaquanta_v5_hero.png`, `v0.5.2`, `Lossless Bit-Plane Head • Suffix-Copy • AutoTune v4`, `54.2 t/s` / `83.6 rep`, `198.5 t/s` / `5,851 pp2048`) and synced 3-way byte-identically + `Downloads\01_v052_hero.png..04_v052_*`.
  - Bumped `OctaQuanta` to `0.5.2`, closed remaining `T-037` doc gaps in `Strata-odce8/README.md`, `ODCE8_STANDARD.md`, `OctaQuanta/README.md`, and 4-way `AGENT_SETUP.md` (exact SHA-256 parity).
  - Staged, clean-`PATH` verified (`AVX2+FMA+F16C ALL PASS`, `strata-q4-lite 0.1.78`), and packaged `octaquanta-strata-v0.5.2-win-x64-rocm-rdna234.zip` from the fresh `14:50:09` `T-037` 9-arch binaries.
  - Pushed all 3 `mhndayesh` forks, published `v0.5.2` (`Latest`) GitHub Releases on `mhndayesh/OctaQuanta` and `mhndayesh/octaquanta-Strata` (keeping `octaquanta-llama.cpp` prebuilt at `v0.5.1` since it had 0 C++ changes), and updated all 4 Hugging Face model cards, hero banners, and the `T-037` `muse15_strata_speed.png` chart (zero weight re-uploads).
- **Docs to update:** `CHANGES.md`

### T-037 — Lossless Qwen4 `v1.1` & Muse 1.5 `.strata v2` Speedup Stack (Phases 1–6)
- **Status:** CLOSED
- **Opened:** 2026-12-31
- **Closed:** 2026-12-31
- **Area:** `Strata-odce8` (`84ff56c48`: `engine/src/q4lite/{q4_bw.hpp,q4_dflash2_bw.cu,q4_engine.{hpp,cu},q4_main.cpp,q4_mixers_fn.cu,q4_model.cu,q4_moe_cpu.cpp,q4_mtp.{hpp,cu},q4_mtp_bw.{hpp,cu},q4_vhead_bw.{hpp,cu}}`, `engine/src/v2/v2_engine.{hpp,cu}`, `README.md`, `assets/benchmarks/muse15_strata_speed.png`), `OctaQuanta` (`benchmarks/{bench_t031_muse15.py,gen_t031_muse15_charts.py,T031_MUSE15_REPORT.md}`, `assets/benchmarks/muse15_strata_speed.png`, `README.md`, `TICKETS.md`, `CHANGES.md`)
- **Resolution:**
  - **Phase 1:** Unlocked lossless Cauchy-Schwarz bit-plane `lm_head` (`vhead_bp`) on AMD HIP RDNA3/4 for Qwen4 `v1.1` (`242.5 MiB`, in-place stream-pack, eliminates old `tiered_head` cold-token loop) and Muse 1.5 `.strata v2` (`722.4 MiB`, exact FP32 scale/softcap tie-preserving argmax, auto-skips on `s4k`).
  - **Phase 2:** 1-Graph Zero-Doorbell MTP (`STRATA_Q4_MTP_1GRAPH=1`), packed-S8 `shortlist_q4` builder + `sudot4` + 49K BPE shortlist consumer guard; reverted regressed single-CTA router (`q4_router.cu` clean).
  - **Phase 3:** Enabled lossless **Suffix-Copy** by default on both Qwen4 `v1.1` (`STRATA_Q4_SUFFIX=1`) and Muse 1.5 `.strata v2` (`STRATA_V2_SUFFIX=1`, `rewind_pos` `d_pos_` fix).
  - **Phase 4:** Opt-in hybrid `Tree16` speculative verification (`--tree 16` / `STRATA_Q4_TREE16=1`, persistent `owned_tree16` lifetime, winning-path residual gather, accurate MTP per-step stats, `spec_finish` in linear fallback).
  - **Phase 5:** Adaptive `1024`/`2048` Qwen4 prefill chunks (`pp2048` **`5,851 t/s`** plain / **`5,535 t/s`** MTP) + Windows Clang **AVX2+FMA+F16C** CPU MoE offload (`q4_moe_cpu.cpp`).
  - **Phase 6 (Tier 2):** Optional `DFlash-2` companion auto-detect (`*.dflash2.strata`, `STRATA_Q4_DFLASH2_AUTO=0` opt-out) + full HIP port of `q4_dflash2_bw.cu` + verify-window graph check + silent Tier 1 fallback (`RC=0`, `1/1 IDENTICAL`).
  - **CodeRabbit CLI & Local Static Analysis:** Initial pass (`16` findings) -> all fixed -> re-review dropped to `2` one-line items (both fixed & rebuilt); `ruff` clean, `bandit -ll` `0` High/Medium, `gitleaks` `0` leaks.
  - **9-Arch Fat Release Build & GPU 0 Verification (`gfx1030..gfx1201`, `RC=0`):** `q4_specmoeoff_cpu_test`: `AVX2+FMA+F16C ALL PASS`; `q4_odce8_gpu_test`: Tests A–U `ALL PASS`; Qwen4 `e8p12` **`105.8–107.4` plain / `196.6–198.5 t/s` MTP2** (final 2-prompt `--tree 16` smoke: `105.89 plain / 194.25 MTP2`, **`2/2 IDENTICAL`**); `STRATA_Q4_NO_PACK=1` verified; Muse 1.5 `--max-tokens 2` fallback verified; all 5 Muse 1.5 `.strata v2` variants **`128/128` bit-exact** (`e8p12`: **`1,004.1 pp512 / 805.3 pp2048 / 37.3 plain / 54.2 std / 83.6 rep`**; `s4k`: `927.8 / 726.7 / 30.8 / 44.7 / 73.1`; `qtip30`: `849.6 / 675.3 / 26.4 / 33.8 / 60.5`; `qtip_mix`: `790.7 / 657.3 / 26.0 / 35.0 / 62.0`; `qtip25`: `846.4 / 703.1 / 25.6 / 36.3 / 63.0`). Regenerated & synced 200 DPI `muse15_strata_speed.png` (`SHA-256` match).
- **Docs to update:** `README.md` (both repos), `benchmarks/T031_MUSE15_REPORT.md`, `CHANGES.md`

### T-036 — `v0.5.1` Release: Hero Banner Refresh, Windows Prebuilt Packaging, GitHub Releases & Hugging Face Sync
- **Status:** CLOSED
- **Opened:** 2026-12-31
- **Closed:** 2026-12-31
- **Area:** `OctaQuanta` (`pyproject.toml`, `octaquanta/__init__.py`, `README.md`, `AGENT_SETUP.md`, `assets/benchmarks/octaquanta_v5_hero.png`, `TICKETS.md`, `CHANGES.md`), `Strata-odce8` (`README.md`, `AGENT_SETUP.md`, `assets/benchmarks/octaquanta_v5_hero.png`), `octaquanta-llama.cpp` (`README.md`, `docs/{OCTAQUANTA.md,AGENT_SETUP.md,assets/octaquanta_v5_hero.png}`)
- **Resolution:**
  - Refreshed the dual-model EffectCraft hero banner (`octaquanta_v5_hero.png`, `v0.5.1`, `AutoTune v4`, `42.4 t/s`, `1,247 t/s pp512`, `Strata 981/35.2`) and synced 3-way byte-identically across all repos + `Downloads\01_v051_hero.png..04_v051_*`.
  - Bumped `OctaQuanta` to `0.5.1`, updated all `v0.5.1` release links & zip names across all 3 repos + hub docs (4-way exact SHA-256 parity on `AGENT_SETUP.md`).
  - Staged, clean-`PATH` verified (`q4_specmoeoff_cpu_test: ALL PASS`, `strata-q4-lite 0.1.78`, `llama-cli` ROCm & CPU `--version`, `AST_PARSE_ERRORS=0`), and packaged `octaquanta-strata-v0.5.1-win-x64-rocm-rdna234.zip`, `octaquanta-llama-v0.5.1-win-x64-rocm-rdna234.zip`, and `octaquanta-llama-v0.5.1-win-x64-cpu-avx2.zip` using the fresh `12/31` `T-035` 9-arch binaries.
  - Published `v0.5.1` (`Latest`) GitHub Releases on `mhndayesh/OctaQuanta`, `mhndayesh/octaquanta-Strata`, and `mhndayesh/octaquanta-llama.cpp`, and updated all 4 Hugging Face model cards, hero banners, and `T-035` Muse 1.5 speed charts (zero weight re-uploads).
- **Docs to update:** `CHANGES.md`

### T-035 — Dense Planar `uint4` WMMA, Fast Warp `FWHT-256`, `BS=512` Pair-LUT QTIP Decode & AutoTune v4
- **Status:** CLOSED
- **Opened:** 2026-12-31
- **Closed:** 2026-12-31
- **Area:** `Strata-odce8` (`c777f0c95`: `engine/src/q4lite/{q4_odce8_v2.{hpp,cu},q4_odce8_dense.{hpp,cu}}`, `engine/src/v2/v2_engine.{hpp,cu}`, `README.md`, `assets/benchmarks/muse15_strata_speed.png`), `octaquanta-llama.cpp` (`8d3b30dd9`: `ggml/src/ggml-cuda/odce8.cu`, `README.md`, `docs/assets/muse15_llamacpp_speed.png`), `OctaQuanta` (`benchmarks/gen_t031_muse15_charts.py`, `assets/benchmarks/muse15_{llamacpp,strata}_speed.png`, `README.md`, `TICKETS.md`, `CHANGES.md`)
- **Resolution:**
  - **`octaquanta-llama.cpp`:** Replaced 6-shuffle QTIP unpackers with pure 32-bit `__funnelshift_r` extractors (`odce8_qtip_extract_e5_32`/`e6_32`), added 16-warp `BS=512` persistent LDS pair-LUT decode kernel (`k_odce8_t2_mul_mat_vec_q8_persist512`, `dmode=5`), and bumped AutoTune schema to `v4`.
  - **`Strata-odce8`:** Added planar `x_q`/`x_sc` Dense WMMA/IMMA/dp4a/decode kernels with 128-bit `uint4` coalesced loads (`odce8_dense_gemv_q8_planar`, `odce8_v2_dense_act_rht_q8_planar`), fast 3-barrier warp-register `FWHT-256`, `BS=512` persistent pair-LUT QTIP decode (`dmode=5` with `b2`/`b4`/`b8` tuning), `S8_K` Tensor Core prefill unlock (`g_tc_min_n = 16`), AutoTune v4, and fixed planar RHT pre-quantization for MoE shared experts (`sh_gate_proj`/`sh_up_proj`) and `lm_head.use_rht`. Zero Qwen4 `v1.1` MoE edits (`q4_moe.cu` untouched).
  - **Verification:** `q4_specmoeoff_cpu_test.exe ALL PASS`, `q4_odce8_gpu_test.exe` Tests A–U `ALL PASS`, greedy parity `32/32 IDENTICAL` (`muse15_qtip30.strata` & `muse15_qtip25.strata` `dmode=5` vs `3`), `llama-cli.exe` identical text (`muse15_qtip30.gguf` `26.5` vs `21.4 t/s`), Qwen4 `v1.1` + PLE + MTP `--spec 2` **`1/1 IDENTICAL`** (`plain 103.84`, `spec K=2 107.13 tok/s`).
  - **Benchmarks (RX 9070 XT, AutoTune v4):**
    - `octaquanta-llama.cpp` 1G `pp512 / tg128` (`2G pp2048 / tg128`): `s4k` `1,176.7 / 37.0` (`1,751.4 / 35.6`), `qtip30` `1,038.6 / 29.3` (**+26.2% 1G / +37.3% 2G**, `1,547.9 / 28.5`), `qtip_mix` `1,033.4 / 28.6` (`1,538.8 / 26.1`), `qtip25` `1,023.3 / 28.6` (`1,524.4 / 27.4`), `e8p12` **`1,247.1 / 42.4`** (`+12.5%` 1G / `+34.2%` 2G vs Meta, `1,850.3 / 41.9`).
    - `Strata-odce8 v2` 1G `pp512 / pp2048 / tg128`: `e8p12` **`980.7 / 804.2 / 35.2`** (+37.0% `pp512` vs R5), `s4k` **`921.0 / 725.5 / 29.9`** (+35.0%), `qtip30` **`850.9 / 676.9 / 25.6`** (+33.3% / **+22.9% tg**), `qtip_mix` **`788.3 / 656.9 / 25.0`** (+27.5% / **+17.4% tg**), `qtip25` **`846.6 / 699.6 / 24.6`** (+45.8% `pp512`, **2.90× vs R1** / +12.0% tg).
  - Regenerated 200 DPI charts (`muse15_llamacpp_speed.png`, `muse15_strata_speed.png`) and synced READMEs across all 3 repos.
- **Docs to update:** `CHANGES.md`

### T-034 — Cross-Repo Bug, Corruption & AutoTune Hardening (`Strata-odce8`, `octaquanta-llama.cpp`, `OctaQuanta`)
- **Status:** CLOSED
- **Opened:** 2026-12-31
- **Closed:** 2026-12-31
- **Area:** `Strata-odce8` (`09378ee05`: `engine/include/strata/artifact/strata_reader.hpp`, `engine/src/artifact/strata_reader.cpp`, `engine/metal/src/v2/v2_metal_engine.cpp`, `engine/metal/kernels/v2_odce8.metal`, `engine/src/v2/{v2_engine.{hpp,cu},v2_model.cu}`, `engine/src/q4lite/{q4_main.cpp,q4_odce8_dense.cu}`, `engine/src/q4lite/sycl/port/sycl/q4_sy_v2.cpp`), `octaquanta-llama.cpp` (`196ad0075`: `ggml/src/ggml-cuda/odce8.cu`, `scripts/octaquanta/{octaquanta-build.ps1,octaquanta-launch.ps1,octaquanta-launch.sh}`), `OctaQuanta` (`octaquanta/{export_odce8_qwen4_gguf.py,kquant_pack.py}`, `tests/test_bugfix_integrity.py`, `TICKETS.md`, `CHANGES.md`)
- **Resolution:**
  - Hardened Metal `.strata v2` loader/kernels (`find_v2_tensor`, bounds/size/`±1` RHT sign checks, `lm_head` `allow_rht=true`, optional `pre_ffn_norm` fallback before requiring `post_attn_norm`, `threadgroup` `c_buf`/`p_buf` + barrier in `v2_mla_prep_write`, `--verify`, chunked prefill, `v2_rope_freq` guard, ring-buffer KV, interleaved NORM RoPE, safe `v2_moe_topk_route`).
  - Added self-contained FIPS 180-4 SHA-256 verification to `StrataFileReader` (`read_section()` + `verify_all_sections()` + `STRATA_VERIFY_SHA256=1`; fixed `Sha256::k[60]` typo `0x90beffafu` -> `0x90befffau` and removed duplicate hooks), exact bounds/shape checks in `V2Model`, GPU-free `--info --verify`, Windows WDDM `<=18 GiB` `.strata v2` clamp (`chunk=512, max_ctx=4096`), and mutex-guarded SYCL LUT init.
  - Fixed AutoTune `TILE=2` (`128×128`) VGPR spilling regression in both engines (default `0`/`1`, reject `2`, validate `gpu_arch`/`cu_count`/codec header fields, 8-iter warmup, atomic PID-unique `.tmp` + rename). Fixed Windows `0xC0000135` missing `hipblas.dll` discovery via `Get-RocmRuntimeDirs` (standard Python vs venv `$pyRoot`, avoids shadowing inherited `PATH` with unrelated `.venvs`), removed local path leak in `octaquanta-build.ps1`, and added `-ub 512` for Muse 1.5 on `<=16 GB` GPUs in `octaquanta-launch.sh`.
  - Made `StreamingGGUFWriter.finalize()` atomic (`.tmp` + `fsync` + `os.replace`) and fixed eager zero-divide warnings in `kquant_pack.py`. Added `tests/test_bugfix_integrity.py`.
  - **Verification:** `Strata-odce8` & `octaquanta-llama.cpp` 9-arch builds `rc=0`, Metal `clang++ -std=c++17 -fsyntax-only -Wall -Wextra` `rc=0`, `q4_specmoeoff_cpu_test.exe ALL PASS`, `muse15_e8p12.strata` & `qwen4_v5_e8p12.strata` `--info --verify` `rc=0`, synthetic 1-byte corruption negative tests `ALL PASS`, `OctaQuanta` `pytest` `22/22 PASSED`, `ruff`/`bandit`/`shellcheck`/`PSScriptAnalyzer` clean, RX 9070 XT GPU smokes PASS (`muse15_e8p12.strata` `711.05`/`35.96 tok/s`, `muse15_s4k.strata` WDDM clamp `680.44`/`28.94 tok/s`, `qwen4_v5_e8p12.strata` `1/1 IDENTICAL`, `muse15_e8p12.gguf` `1240.46`/`42.66 tok/s`). CodeRabbit CLI reviewed all 3 repos (`OctaQuanta`: 0 findings; `octaquanta-llama.cpp`: 3 findings fixed & re-verified; `Strata-odce8`: 3 findings fixed & syntax-verified).
- **Docs to update:** `CHANGES.md`

### T-033 — Pre-Release Cross-Check, 4-Vendor Launcher/Builder Updates, `Muse-Glimmer-1.5-30B` HF Release & `v0.5.0` Ship
- **Status:** CLOSED
- **Opened:** 2026-12-30
- **Closed:** 2026-12-30
- **Area:** `octaquanta-llama.cpp` (`scripts/octaquanta/{octaquanta-launch.ps1,octaquanta-build.ps1,octaquanta-launch.sh}`, `README.md`, `docs/{OCTAQUANTA.md,AGENT_SETUP.md}`), `Strata-odce8` (`README.md`, `AGENT_SETUP.md`, `docs/ODCE8_STANDARD.md`), `OctaQuanta` (`README.md`, `AGENT_SETUP.md`, `TICKETS.md`, `CHANGES.md`)
- **Resolution:**
  - Audited AutoTune v3 (`odce8.cu`, `q4_odce8_dense.cu`) — clean, zero C++ edits needed.
  - Fixed stale `AGENT_SETUP.md` troubleshooting bullet (now accurately reflects `T-032` native Metal/SYCL kernels in both forks) and synced exact 4-way SHA-256 parity across all 3 repos + hub `docs/`.
  - Updated `octaquanta-launch.{ps1,sh}` & `octaquanta-build.ps1`: added Intel Arc SYCL backend support, native Metal/SYCL execution in `.sh`, `-DGGML_CUDA_FA_ALL_QUANTS=ON` default (with `-DisableFaAllQuants` override), `ODCE8_AUTOTUNE=auto` banner/export, all 5 `Muse-Glimmer-1.5-30B` (`e4l4`) single-file GGUF download options, fixed `$isLargeModel`/`IS_LARGE` excluding `muse15`, and added automatic `-ub 512` for `Muse-Glimmer-1.5-30B` on Windows `<=16.5 GB` WDDM GPUs.
  - Aligned README/doc tables with exact HF byte sizes (`13.78`, `10.87`, `10.19`, `9.42`, `7.96` GiB), added `Muse-Glimmer-1.5-30B` HF repo links, added Metal/SYCL build subsections, and updated release links to `v0.5.0`.
- **Docs to update:** `CHANGES.md`

### T-032 — Full 4-Vendor GPU Support (NVIDIA IMMA, Apple Metal, Intel SYCL) for `Muse-Glimmer-1.5-30B` / `.strata v2` / GGUF
- **Status:** CLOSED
- **Opened:** 2026-12-30
- **Closed:** 2026-12-30
- **Area:** `octaquanta-llama.cpp` (`ggml/src/ggml-cuda/odce8.cu`, `ggml/src/ggml-metal/{CMakeLists.txt,ggml-metal-common.cpp,ggml-metal-device.{cpp,h,m},ggml-metal-impl.h,ggml-metal-ops.{cpp,h},kernels/odce8.metal}`, `ggml/src/ggml-sycl/{ggml-sycl.cpp,odce8.{cpp,hpp}}`, `.github/workflows/octaquanta-4vendor-ci.yml`, `AGENT_SETUP.md`), `Strata-odce8` (`engine/src/q4lite/{q4_odce8_dense.cu,sycl/port/{CMakeLists.txt,q4_main.cpp,sycl/q4_sy_v2.cpp}}`, `engine/src/v2/{v2_engine.cu,v2_model.cu,v2_sy_kernels.hpp}`, `engine/metal/{CMakeLists.txt,kernels/v2_odce8.metal,src/v2/{v2_metal_engine.{hpp,cpp},v2_metal_main.cpp}}`, `engine/tests/q4lite/q4_specmoeoff_cpu_test.cpp`, `.github/workflows/q4lite-odce8-ci.yml`, `AGENT_SETUP.md`), `OctaQuanta` (`AGENT_SETUP.md`, `CHANGES.md`, `TICKETS.md`)
- **Resolution:**
  - Added NVIDIA Tensor Core INT8 IMMA (`m16n8k32` `sm_80+` / `4× m8n8k16` `sm_75`) prefill to Dense/v2 paths in both engines (`odce8.cu` `ggml_cuda_op_odce8_mul_mat_wmma` & `q4_odce8_dense.cu`), leaving Qwen4 `v1.1` MoE untouched.
  - Added native Apple Silicon Metal kernels (`ggml-metal/kernels/odce8.metal` for all 7 types `44..50` + `32×32` `simdgroup_float8x8` MM + all 6 ops) and standalone `strata-v2-metal` (`v2_odce8.metal` concatenated after `sk_codes.metal`).
  - Added native Intel Arc SYCL kernels (`ggml-sycl/odce8.{hpp,cpp}` for all 7 types `44..50` + SLM-tiled `32×32` GEMM + all 6 ops) and `.strata v2` SYCL dispatch (`q4_sy_v2.cpp`, `STRATA_USE_SYCL` guards in `v2_model.cu`/`v2_engine.cu`, `schema_version == 2` dispatch in `sycl/port/q4_main.cpp`).
  - Wired 4-vendor CI (`.github/workflows/octaquanta-4vendor-ci.yml` + `strata-v2-metal` in `.github/workflows/q4lite-odce8-ci.yml`).
  - Caught and fixed: duplicate `switch` in `ggml-metal-ops.cpp`, `MUL_MAT_ID` `slot % ne11` broadcast indexing in Metal & SYCL, misplaced `odce8_has_cuda_imma_dev` blocks inside MoE ops in `odce8.cu`, and unguarded CUDA kernels under `STRATA_USE_SYCL` in `v2_engine.cu`.
  - **Verification:** AMD RX 9070 XT (`gfx1201`) **live-verified** — 9-arch fat HIP builds `rc=0` in both repos, `q4_specmoeoff_cpu_test.exe ALL PASS` (`cuda_imma+cv: imma_i32_mismatch=0 rht_b256_max_err=1.49e-07 s4k_bad=0`), `q4_odce8_gpu_test.exe` Tests A–U `ALL PASS` (`E8P12` `47.7 TFLOPS`), `muse15_e8p12.strata` smoke `rc=0` (`39.17 tok/s`), `llama-bench` `muse15_e8p12.gguf` `pp512=1,252.60 / tg32=44.22 tok/s`. NVIDIA IMMA / Apple Metal / Intel SYCL are host-emulated parity verified & CI-wired (awaiting community hardware validation). Synced compiled Windows binaries into primary worktrees (`SHA-256` match).
  - **CodeRabbit + Static-Analysis Hardening & Backward-Compatibility Audit:** Fixed all 40 CodeRabbit findings + 2 `clang++` Metal v2 compile errors + 2 `ruff I001` items (`octaquanta-llama.cpp`: IMMA helper names, per-device SMEM opt-in, PTX probe, SYCL CI container, Metal/SYCL stride/batch/`nb20`/skipped-expert/`3×2^p` inv RHT/planar SwiGLU/`3B_128`/`sh[8192]`/`mul_mat_scale` fixes; `Strata-odce8`: `manifest_json()`/`sections[1]`, output inv RHT, F32 `code=-1`, `head_dim<=256`, token-ID bounds, `lm_head_tied_`, skip wasted final `forward()`, `strtol`, YaRN blend, pure-`float` `sy_rope_freq`, separate MLA INT8 scales + `lbuf[1280]/obuf[1024]`, grouped `n_group`/`topk_group` routing, per-device SYCL LUT cache, SYCL `can_graph=false`, v2 `--info --kv` & `--prompts`, PTX probe + per-device `attr_set[64]`, `AGENT_SETUP.md`). Audit **ALL PASS**: `qwen4_v11_diff_lines=0`, `clang++ -fsyntax-only` `rc=0` (0 warnings/errors on Metal v2 & `ggml-metal`), `pytest tests/test_arch_adapters.py` `11 passed`, `tests.test_verify` `8/8 PASS` (`65/65 hiprtc`), `q4_specmoeoff_cpu_test.exe` + `q4_odce8_gpu_test.exe` Tests A–U `ALL PASS`, 5/5 `.strata v2` + `--kv int8`/`q4` `rc=0`, 5/5 `.gguf` + `dp4a` + CPU `-ngl 0` `rc=0`. Re-synced binaries (`SHA-256` match).
- **Docs to update:** `AGENT_SETUP.md`, `CHANGES.md`

### T-031 — `Muse-Glimmer-1.5-30B` Full Option C Support, Meta `INT4-Q4_K` Dissection, RDNA4 Dense Prefill/Decode Optimization & CodeRabbit Hardening
- **Status:** CLOSED
- **Opened:** 2026-12-29
- **Closed:** 2026-12-30
- **Area:** `Strata-odce8` (`5bd28b366`: `engine/include/strata/v2/v2_manifest.hpp`, `engine/src/q4lite/{q4_main.cpp,q4_odce8_dense.{cu,hpp}}`, `engine/src/v2/{v2_engine,v2_model}.{cu,hpp}`, `engine/tests/q4lite/q4_odce8_gpu_test.cpp`), `octaquanta-llama.cpp` (`fd98635bd`: `ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cuda/{ggml-cuda.cu,odce8.cu}`, `src/llama-graph.cpp`), `OctaQuanta` (`octaquanta/{arch_adapters,calib_utils,e8p_hip,export_odce8_qwen4_gguf,kquant_pack,qtip_hip,quantize_model,s4k_hip,strata_v2_writer}.py`, `scripts/repack_gguf_embed_lmhead.py`, `tests/test_arch_adapters.py`, `benchmarks/{T031_MUSE15_REPORT.md,bench_t031_muse15.py,t031_muse15_results.json}`, `.gitignore`, `TICKETS.md`, `CHANGES.md`)
- **Resolution:**
  - Added full Option C Dense support for `meta-models/Muse-Glimmer-1.5-30B` (27.85B Dense, 52L, `H=6656`, `I=19968`, 32/2×128 GQA, untied `202048×6656` embed/lm_head) across all 5 variants (`muse15_s4k`, `muse15_qtip30`, `muse15_qtip_mix`, `muse15_qtip25`, `muse15_e8p12`) in both `.gguf` and `.strata v2` with **zero Qwen4 `v1.1` MoE edits**.
  - Dissected Meta official `INT4-Q4_K` (`14.60 GiB`, WT2 `60×512` PPL `6.8444 ± 0.14289`) and packaged vectorized `Q4_K`/`Q6_K` packers (`octaquanta/kquant_pack.py`) + `scripts/repack_gguf_embed_lmhead.py` (`e4l4` embed/lm_head: `-1.24 GiB` on every GGUF so all 5 fit 100% in 16 GB VRAM with zero `-ot` CPU offload).
  - Optimized Rounds 1–5 across both engines: Block-256 GPU RHT fix, `64×128`/`128×128` LDS-tiled RDNA3/4 INT8 WMMA prefill, fused Dense FFN RHT+SwiGLU+RHT (`ggml_odce8_rht_act_rht_split`), `BK=16` tiled GQA prefill in `Strata-odce8 v2`, zero-LDS direct decode GEMV + AutoTune v3 cache, and fixed `nullptr` bug in `d_load_sb_and_unpack8<12/13>` (`muse15_qtip30` `DMODE=0` vs `DMODE=3`: `32/32` greedy parity, `21.92` vs `21.97 tok/s`).
  - Final verified RX 9070 XT 16 GB Round 5 numbers (`benchmarks/T031_MUSE15_REPORT.md`): `octaquanta-llama.cpp` `muse15_s4k` (`13.77 GiB`, `-0.83 GiB` vs Meta, PPL **`6.7764`**) `pp512=1,126.34 / tg128=37.02`; `muse15_qtip30` (`10.86 GiB`, PPL `6.9520`) `1,008.83 / 23.21`; `muse15_qtip_mix` (`10.18 GiB`, PPL `7.0435`) `1,014.29 / 25.37`; `muse15_qtip25` (`9.41 GiB`, PPL `7.2505`) `1,016.94 / 28.44`; `muse15_e8p12` (`7.95 GiB`, `-6.65 GiB` vs Meta, PPL `8.0740`) **`pp512=1,182.10` (`1,250.50` post-`uint2` LDS fix!) / `tg128=43.99` (`44.16` post-fix) / 2-GPU `tg128=39.26`**. `Strata-odce8 v2` (`graph_parity_64: 5/5 True`, WMMA up to **`48.4 TFLOPS`**): `e8p12` **`717.11 / 34.83`** (`715.82 / 35.24` post-fix), `s4k` **`682.37 / 30.23`**, `qtip30` `638.52 / 20.82`, `qtip_mix` `618.27 / 21.28`, `qtip25` `580.49 / 21.96`; Qwen4 `v1.1` MoE zero-regression `99.16 tok/s` plain (`rc=0`).
  - CodeRabbit CLI + local static-analysis fixes across all 3 repos: guarded WMMA autotuning on NVIDIA/RDNA2, fixed 16-byte LDS alignment UB on 72B rows via `uint2` pairs (`gfx11` + `s_xq_g`), forward-declared dense helpers for strict Clang, used non-throwing `exists(cpath, ec)`, propagated benchmark errors in `q4_odce8_gpu_test.cpp`, moved `pack_q4_k_np`/`pack_q6_k_np` into `octaquanta/kquant_pack.py`, passed RoPE scaling in `MuseGlimmerAdapter.forward_layer_calib`, added default global-NoPE fallback, released `layer_w_gpu` in both modes, and strengthened `test_arch_adapters.py` independent reference checks. Verified: both C++/HIP builds `rc=0` (`octaquanta-llama.cpp` 9 AMD targets `gfx1030..gfx1201`), `q4_odce8_gpu_test.exe ALL PASS`, `pytest tests/test_arch_adapters.py` **`10/10 PASSED`**, standalone `kquant_pack` import OK, `ruff` `0` errors on new files, `bandit -ll` `0` High/Medium, `gitleaks` `0` leaks.
- **Docs to update:** `CHANGES.md`, `benchmarks/T031_MUSE15_REPORT.md`

### T-030 — Async PLE Prefetch Worker, Compact `Q4_0` GPU Dequant & 2x/MTP `hint_next` (`v0.4.2`)
- **Status:** CLOSED
- **Opened:** 2026-12-29
- **Closed:** 2026-12-29
- **Area:** `Strata-odce8` (`577f9b3` + `fc7208d`: `engine/include/strata/kernels/ngram.hpp`, `engine/src/kernels/ngram.cpp`, `engine/src/q4lite/{q4_engine.cu,q4_hc.cu,q4_hc.hpp,q4_mtp.cu}`, `engine/tests/q4lite/q4_odce8_gpu_test.cpp`), `OctaQuanta` (`audits/t030_all7_strata_prefill.json`, `benchmarks/gen_t026_charts.py`, `assets/benchmarks/*.png`, `pyproject.toml`, `README.md`, `AGENT_SETUP.md`, `TICKETS.md`, `CHANGES.md`)
- **Resolution:**
  - Added `PleTable::is_q4_0()` and `PleTable::gather_raw_q4_0(...)` (direct + mmap/RAM, `+0.0f` scale `0x0000` / nibble `0x88` out-of-range sentinel matching `read_row` bit-for-bit, upfront `PrefetchVirtualMemory`/`MADV_WILLNEED` up to `16,384` rows, single thread-team pass when `n >= 2048`), removed per-window thread respawn for `!in_ram && n <= 16384u`, and added parameterized GPU `k_ple_q4_0_dequant` / `ple_q4_0_dequant(raw, total_rows, head_dim, row_bytes, out, s)` (7.11× smaller H2D payload: `72 B/row` vs `512 B/row` FP32 on `hd=128`).
  - Added persistent single-thread `PleBgWorker`, double-buffered host raw+`f32` buffers, `drain_ple_bg()`, RAII `PleCurrentGuard`, `STRATA_Q4_PLE_ASYNC` (default ON) & `STRATA_Q4_PLE_RAW` (default ON, auto-disabled when `STRATA_PLE_CHECK` is non-zero), deferred Layer 1 PLE wait, and `eng.hint_next(...)` across all 3 prompt-prefill loops in `q4_mtp.cu`.
  - Follow-up fix (`fc7208d`): Head-to-head A/B after the initial marathon run isolated a `-1.7%..-3.6%` post-`pp512` Windows WDDM decode regression from `cudaMallocHost` + `ev_ple_h2d_done` events on `q4_engine.cu`. Switched double buffers to pageable `std::vector` + dedicated zero-event `ple_decode_host` for `N < 32` decode (releasing capacity via `swap` in `destroy()` per CodeRabbit `minor` finding), restoring & beating `v0.4.1` on all 5 head-to-head A/B cases (`e8p12_plain`: `pp512` `+7.2%`, `tg128` `+2.3%`; `e8p12_mtp2`: `+7.9%` / `+0.2%`; `qtip25_plain`: `+5.9%` / `+0.4%`; `ultra_plain`: `+5.7%` / `+4.4%`; `ultra_mtp3`: `+4.4%` / `+4.0%`).
  - CodeRabbit CLI reviews: Pass 1 (`577f9b3`): `major` (`ngram.cpp` beat gap, **FIXED** every `kWin=4096`) + `minor` (`q4_engine.cu` `STRATA_PLE_CHECK=1`, **FIXED**). Pass 2: `major` watchdog question (**verified & refuted** via `ple_reader.cpp:228` + finite single-chunk bound). Pass 3 (`fc7208d`): `minor` (`destroy()` `clear()` → `swap`, **FIXED**) + `major` pageable H2D overwrite question (**refuted** via CUDA Runtime API synchronous staging guarantee for pageable H2D `cudaMemcpyAsync`, matching `v0.4.1`).
  - Verified on RX 9070 XT (`gfx1201`, 9-arch fat build `fc7208d`, zero manual env vars): `q4_specmoeoff_cpu_test.exe ALL PASS`, `q4_odce8_gpu_test.exe` **Tests A–T `ALL PASS`** (`bit_mismatch=0 sentinel_bad=0 OK`), exact greedy parity (`EXACT_IDENTICAL` `len=32` on `e8p12_1x_plain` and `ultra_2x_plain`).
  - Full all-7 `Strata-odce8` benchmark (`audits/t030_all7_strata_prefill.json`, **`105/105` total memo checks passed — 63/63 Strata + 42/42 `llama.cpp`, `5/5` needles, `0` echoes, `0` loops**): `e8p12` **`5,165.8` plain / `5,548.0` MTP `pp512`** (`+17.1%` / `+7.2%` vs `T-029`), `103.9` plain / `195.8` MTP (`fp8`), `3,944` 8K pf (`int8`), `175.3` @ 16K; `fast_mix` **`5,135.0` plain `pp512` (`+6.5%`)** / `167.3` MTP (`q4_0`) / `143.1` @ 16K (`q4_0`); `mix` **`4,805.6` plain `pp512` (`+7.3%`)** / `3,037.5` MTP `pp512` / `152.6` MTP (`q4_0`); `qtip25` **`4,442.9` plain `pp512` (`+5.7%`)**; `ultra_lite` **`4,661.5` plain `pp512` (`+7.1%`)** / **`3,121.9` MTP `pp512`** / `188.3` `--spec 3` (`k8v4`) / `130.0` @ 16K; `ultra` **`3,139.6` MTP `pp512` (`+4.4%`)** / `186.1` `--spec 3` (`auto_16k`) / `2,324` 16K pf / `141.8` @ 16K. Bumped `pyproject.toml` to `0.4.2`, regenerated 200 DPI charts, packaged & clean-`PATH`-verified `octaquanta-strata-v0.4.2-win-x64-rocm-rdna234.zip`.
- **Docs to update:** `CHANGES.md`

### T-029 — RDNA4 `gfx1201` Prefill Optimization Pass & Signed `q4_0` KV WMMA Fix
- **Status:** CLOSED
- **Opened:** 2026-12-29
- **Closed:** 2026-12-29
- **Area:** `Strata-odce8` (`b3bb804`: `engine/src/kernels/cuda/qsa_prompt_attn.cu`, `engine/src/q4lite/{q4_attn,q4_engine,q4_gdn,q4_gdn_wmma,q4_hc,q4_mixers_fn,q4_moe}.cu`, `q4_gdn_tc.hpp`, `q4_hc.hpp`, `q4_moe.hpp`, `q4_moe_i8_direct.inc`), `octaquanta-llama.cpp` (tested & reverted `NT=4` in `ggml/src/ggml-cuda/odce8.cu`), `OctaQuanta` (`TICKETS.md`, `CHANGES.md`)
- **Resolution:**
  - Enabled RDNA4 (`gfx1201`) fast prefill defaults in `Strata-odce8` (`STRATA_Q4_PF_I8=2` 1-slice INT8, `hc_read_prefill_halo` with packed INT8 weights, `gdn_wmma_scan_y16` FP16 WMMA scan, fused `k_odce8_rht_split_i8` / `k_odce8_moe_act_split_i8`, reordered `dirx_body` for lower VGPRs, `attn_batch=128`, `STRATA_HIP_WMMA` on Windows `gfx12`).
  - Fixed signed `block_q4_0.d` max-scale bug in `qsa_prompt_attn.cu` (`fabsf(...)` around `S.vs[warp][0/1][lane]`), eliminating `k8v4` `nonfinite` and `q4_0` crash on `gfx12` WMMA prompt attention.
  - Verified on RX 9070 XT (`HIP_VISIBLE_DEVICES=0`, `10,240/10,240` experts in VRAM, `0` spill): `q4_odce8_gpu_test.exe` Tests A–S `ALL PASS`, `q4_specmoeoff_cpu_test.exe` `ALL PASS`, `q4_mtp_q4math_test.exe` `ok`, `scratch_ops=0` across `gfx1030`/`gfx1100`/`gfx1201` (`q4_hc` 71/71 `hc_*`, `q4_gdn_wmma` 5/5, `q4_moe` 4/4, `qsa_prompt_attn` 6/6).
  - `qwen4_v5_e8p12.strata` prefill jumped from `pp512=2,976.6 / pp1024=2,861.7 / pp2048=2,840.0` to **`fp16`: `4,111.7 / 4,918.3 / 5,016.6` (+76.6% `pp2048`, MTP2 `186.0`)**, **`int8`: `4,140.6 / 4,849.9 / 5,092.7` (+79.3% `pp2048`, MTP2 `179.3`)**, **`k8v4`: `4,094.9 / 4,836.5 / 4,974.7` (MTP2 `180.5`)**, **`q4_0`: `3,966.4 / 4,782.6 / 4,767.9` (MTP2 `181.7`)**; **128/128 exact match** on both WMMA vs `wmma=0` and MTP2 vs plain across all 4 KV modes; **5/5 needles** on 3K (`4,899–4,973 t/s`) and 7K (`5,236–5,395 t/s`). `fast_mix` hit `pp2048=4,894.9–4,953.3` (MTP2 `152.1–170.1`, 128/128 exact); `qtip25` hit `pp2048=4,355.8` (MTP2 `115.9`, 128/128 exact).
  - In `octaquanta-llama.cpp`, `NT=4` in `odce8.cu` regressed `E8P12` `pp1024` (`1,894.70`) and `pp2048` (`2,102.70`) by 9–11% despite `scratch_ops=0`; reverted cleanly and verified restored `NT=2` speed (`pp512=2,403.42 / pp1024=2,446.66 / pp2048=2,482.39 / tg128=98.28 t/s`).
  - CodeRabbit CLI hardening (`Strata-odce8` `9d0f938`, re-review **`0` findings**): tightened `STRATA_Q4_PF_I8==1` guard, added PLE `key->value` reuse dim guard, gated `qkv_tc_ok`/`q_tc_ok` reuse off verify/GEMV windows, and added `!signs || dim < 128 || pow2` guards in `grouped_tc_*`. Rebuilt 9-arch fat binaries (`gfx1030..gfx1201`), verified Tests A–S `ALL PASS` and `q4_specmoeoff_cpu_test ALL PASS`.
  - All-7 `Strata-odce8` `T-029` benchmark (`audits/t029_all7_strata_prefill.json`, `105/105` 3K/8K/16K memo checks passed, `0` echoes, `0` loops): `e8p12` up to **`5,173.6 pp512`** / **`196.94 tg128`** / **`3,962.5` 8K pf** / **`176.65` @ 16K**; `fast_mix` `4,820.8` plain `pp512` / `166.74` MTP `q4_0` / `143.03` @ 16K; `mix` `4,478.6` plain `pp512` / `153.07` MTP `q4_0`; `qtip25` `4,202.6` plain `pp512`; `ultra_lite` `4,354.2` plain `pp512` / `189.42` `--spec 3` `k8v4`; `ultra` `4,239.8` plain `pp512` / **`3,028.3` MTP `pp512`** / **`191.92` MTP** / **`143.91` @ 16K**. Regenerated 4 200 DPI PNGs, bumped `pyproject.toml` to `0.4.1`, and synced docs across all 3 repos.
  - Remaining bottleneck noted: synchronous host `e_ple_gather` mmap reads (`~60 ms`, ~36% of 1024-token prefill in `Strata-odce8`).
- **Docs to update:** `CHANGES.md`

### T-028 — Multi-Architecture General Support (Dense, MoE & DeepSeek MLA), `.strata v2` & CodeRabbit Hardening
- **Status:** CLOSED
- **Opened:** 2026-12-28
- **Closed:** 2026-12-28
- **Area:** `OctaQuanta` (`octaquanta/{arch_adapters.py,quantize_model.py,strata_v2_writer.py,odc_e8_runtime.py}`, `pyproject.toml`, `tests/{test_arch_adapters.py,test_verify.py}`, `TICKETS.md`, `CHANGES.md`), `Strata-odce8` (`ab405f4`: `engine/include/strata/v2/v2_manifest.hpp`, `engine/src/v2/*`, `engine/src/q4lite/q4_odce8_{dense,v2}.{hpp,cu}`, `q4_main.cpp`, `CMakeLists.txt`, SYCL/Metal Block-256 RHT, `q4_odce8_gpu_test.cpp`, `docs/ODCE8_STANDARD.md`, `.github/workflows/q4lite-odce8-ci.yml`), `octaquanta-llama.cpp` (`f5f54ab`: `ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cuda/odce8.cu`, `src/llama-{graph,model}.{cpp,h}`)
- **Resolution:**
  - Added Block-256 RHT & GeGLU support across all 3 repos (CUDA/HIP/SYCL/Metal/CPU), unified `ArchAdapter` (`llama`, `mistral`, `qwen2`, `smollm3`, `qwen3`, `gemma2`, `gemma3`, `qwen3_moe`, `mixtral`, `deepseek_v2`, `deepseek_v3`), streaming quantizer, and `.strata v2` (`schema_version=2`) writer + generic Dense/MoE/MLA GPU runner with HIP/CUDA graphs and `--kv fp16|int8|q4_0`.
  - Applied all CodeRabbit CLI hardening fixes across all 3 repos (FWHT-256 `tid < 128` butterfly guard, DeepSeek-V2 softmax max-group scoring, RoPE scaling `none|linear|llama3|yarn` + Gemma 3 local/global bases, strict manifest/bounds validation, Section 4 MoE slab placement after trunk tensors, CPU BF16 MoE Hessian chunks, multimodal alias map, FP8 missing-scale rejection, `zstandard` dependency, LoRA & `cur_rot` guards) and fixed MLA `kv_b_proj` `.strata`/GGUF parity (`S8_K`/F16 matching GGUF F16 3D `attn_k_b`/`attn_v_b`) + `tie_word_embeddings` forwarding.
  - Verified sequentially: `Strata-odce8` `.hip_fatbin` `scratch_ops=0` (`q4_odce8_dense`, `v2_model`, `v2_engine` × `gfx1030`/`gfx1100`/`gfx1201`), `q4_odce8_gpu_test.exe` **Tests A–S `ALL PASS`**, `q4_specmoeoff_cpu_test.exe` `ALL PASS`, `q4_mtp_q4math_test.exe` `ok`, `OctaQuanta` `ruff` clean, `tests.test_arch_adapters` **9/9 PASS**, `tests.test_verify` **8/8 PASS (`65/65 hiprtc`)**, `audit_phase3_token_parity.py` **16/16 EXACT** (`qwen3_1.7b_s4k_REAL`, `qwen3_moe_s4k`, `deepseek_v3_s4k`, `mixtral_s4k` eager==graph + token 0), Qwen4 `v1.1` (`qwen4_v5_fast_mix.strata --info`) `rc=0`, `gitleaks` **0 leaks**, personal path scan **0 hits**.
- **Docs to update:** `CHANGES.md`

### T-027 — Repository Cleanup: Remove Stale Code, Obsolete Audits/Benchmarks, Untracked Notes & Sync v0.3.0/T-026 Docs
- **Status:** CLOSED
- **Opened:** 2026-12-28
- **Closed:** 2026-12-28
- **Area:** `OctaQuanta` (`.gitignore`, `benchmarks/`, `audits/`, `tests/test_verify.py`, `README.md`, `AGENT_SETUP.md`, `TICKETS.md`, `CHANGES.md`), `Strata-odce8` (`engine/src/q4lite/{CMakeLists.txt,q4_engine.cu,q4_moe.hpp}`, removed `q4_odce8_fused.cu`, `engine/tests/q4lite/q4_odce8_gpu_test.cpp`, `README.md`, `AGENT_SETUP.md`, `docs/ODCE8_STANDARD.md`), `octaquanta-llama.cpp` (`README.md`, `docs/OCTAQUANTA.md`, `docs/AGENT_SETUP.md`)
- **Resolution:**
  - Removed 6 obsolete `benchmarks/` scripts (`bench_qwen4_s003_matrix.py`, `bench_qwen4_s004_tiered_head.py`, `bench_qwen4_s005_mtp_shortlist.py`, `bench_qwen4_strata.py`, `bench_qwen4_t012_mix.py`, `bench_qwen4_v5_all4.py`), 9 superseded `v4`/intermediate tracked audit JSONs, 33 gitignored stale JSONs, and untracked `notes/`.
  - Tightened `.gitignore` in `OctaQuanta` to keep only canonical audits (`t025_all_models_master_verify.json`, `t026_tuning_fa_kv4_all7.json`, `t026_logs/`, `unsloth_q4_compare/`).
  - Expanded `tests/test_verify.py` `MODULES` (24) and `CLI_MODULES` (7) to cover every package module.
  - Removed dead regressed `q4_odce8_fused.cu` (`STRATA_ODCE8_FUSED`) and its `Test I` parity hook from `Strata-odce8`, plus untracked scratch `CHANGES.md`/`TICKETS.md`.
  - Synced `README.md`, `AGENT_SETUP.md`, `docs/ODCE8_STANDARD.md`, and `docs/OCTAQUANTA.md` across all 3 repos to `v0.3.0` / `T-026` numbers and cleaned stale local hub docs.
- **Docs to update:** `CHANGES.md`

### T-026 — Windows WDDM Cliff Fix, 16K Auto-`k8v4`, Cross-Vendor Guards, `uint4` LUTs, Flash Attention 4-bit/8-bit KV & All-7 8K/16K Verification
- **Status:** CLOSED
- **Opened:** 2026-12-27
- **Closed:** 2026-12-28
- **Area:** `Strata-odce8` (`engine/src/q4lite/{q4_engine.cu,q4_main.cpp,q4_moe.cu}`, `assets/benchmarks/*.png`, `README.md`), `octaquanta-llama.cpp` (`ggml/src/ggml-cuda/odce8.cu`, `docs/assets/*.png`, `README.md`), `OctaQuanta` (`benchmarks/{bench_t026_all7_fa_kv.py,gen_t026_charts.py}`, `audits/t026_tuning_fa_kv4_all7.json`, `audits/t026_logs/*`, `assets/benchmarks/*.png`, `.gitignore`, `README.md`, `TICKETS.md`, `CHANGES.md`)
- **Resolution:**
  - Fixed Windows WDDM ~13.8 GiB eviction cliff (`q4_main.cpp`: automatic WDDM reserve headroom `min(1920 MiB, 12% VRAM)` + Windows 16 GB MTP chunk `512`, overridable via `--vram-reserve` / `STRATA_WIN_WDDM_RESERVE_MB=0`), lowered ODCE8 auto-`--kv k8v4` to `--max-ctx >= 16384` on `<= 18 GiB` GPUs, guarded `specmoeoff` and Blackwell `bw_verify_moe` off ODCE8 (`q4_engine.cu`), and vectorized `uint4` `__align__(16)` LUT loads (`q4_moe.cu`, `odce8.cu`).
  - Rebuilt 9-arch fat binaries (`gfx1030..gfx1201`): `odce8.cu` `scratch_ops=0` (`gfx1030/1100/1201`); `Strata-odce8` `q4_odce8_gpu_test` **Tests A–N `ALL PASS`** (`Test K cpu_vs_gpu = 0.000000e+00`), `q4_specmoeoff_cpu_test` `ALL PASS`, `q4_mtp_q4math_test` `ok`, fat-binary `fast_mix` 16K auto-`k8v4` smoke `90.50` plain / `113.83` MTP K=2 (`1/1 IDENTICAL`).
  - Verified all **10 valid `llama.cpp` Flash Attention KV pairs** (`f16`, `bf16` at `1,909/97.2`, `q8_0`, `q8_0-q4_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `f16-q8_0`, `q8_0-f16`).
  - **All 7 models passed `5/5` buried needles at 3K (`3,218`), 8K (`7,135`), and 16K (`14,855`) tokens on both engines (`0` echoes, `0` loops)** — `e8p12` up to `193.4` short / `174.9` 16K Strata, `fast_mix` `190.0` short / `156.3` 16K Strata (`102.4` / `86.1` llama.cpp), `ultra` `188.0` short / `135.5` 8K / `133.6` 16K Strata (`7.1689` WT2 PPL, beats FP8 `7.2061`!).
  - Generated 4 crisp 200 DPI PNG charts (incl. new `bench_context_8k_16k.png`), saved complete methodology doc + 6 sanitized `.log` files (`PERSONAL_PATH_HITS=0`), and committed/merged locally across all 3 repos (no push).
- **Docs to update:** `CHANGES.md`

### T-025 — Master Verification Suite: All Models PPL + 3,000-Token Prompts + Regular Tests + Benchmarks + Charts + Local Merge
- **Status:** CLOSED
- **Opened:** 2026-12-27
- **Closed:** 2026-12-27
- **Area:** `OctaQuanta` (`audits/t025_all_models_master_verify.json`, `assets/benchmarks/*.png`, `CHANGES.md`), `Strata-odce8` (`assets/benchmarks/*.png`), `octaquanta-llama.cpp` (`docs/assets/*.png`)
- **Resolution:** Verified all **7 models** (`e8p12`, `mix`, `qtip25`, `qtip30`, `ultra`, `fast_mix`, `ultra_lite`) end-to-end on the **9-arch fat binaries (`gfx1030..gfx1201`)** with zero manual `STRATA_*`/`ODCE8_*` env vars:
  - **Regular tests:** `OctaQuanta` `tests.test_verify` **`8/8 PASS` (`65/65 hiprtc`, `gfx906..gfx1201`)**; `Strata-odce8` `q4_odce8_gpu_test.exe` **Tests A–N `ALL PASS`** (`E8P12 242 GB/s`, `QTIP-2.5 238 GB/s`, `QTIP-3.0 218 GB/s`, `Test K cpu_vs_gpu=0.000000e+00`, `Test M cos=1.000000`, `Test N ep_split_merge`), `q4_specmoeoff_cpu_test: ALL PASS`, `q4_mtp_q4math_test: ok`; `octaquanta-llama.cpp` `scratch_ops=0` on `gfx1030`/`gfx1100`/`gfx1201`, **3/3 portable non-WMMA (`ODCE8_USE_WMMA_I8=0`) smokes `ok=True` (`5`)**.
  - **Exact `60×512` WT2 PPL (vs Official FP8 `7.2061`):** **`ultra` `7.1656`** (`-0.56%` beats FP8!), **`ultra_lite` `7.1985`** (`-0.11%` beats FP8!), `qtip30` `7.2144`, `qtip25` `7.2844`, `mix` `7.3302`, `fast_mix` `7.3737`, `e8p12` `7.4767`.
  - **Short / Medium / 3,230-token Long (5 buried needles):** **`Strata-odce8` `28/28 PASS`** (`0` loops, `7/7` `echo_free=True`, `7/7` **`5/5` needles**, `7/7` valid Python `binary_search`); **`octaquanta-llama.cpp`** Short/Medium **`21/21 PASS`** (`0` loops, `7/7` valid Python) + **`7/7` `5/5` needles** (`2,027–2,429 t/s` prefill at `3,230 pt`).
  - **Live 9-arch fat highlights:** `Strata-odce8`: **`e8p12` `spec=2` `191.9 t/s`**, **`ultra` `--gpu2 1 --spec 3` `190.7 t/s`**, **`fast_mix` `pp512=3,021 / tg128=106.1 / spec=2=177.7 t/s`**. `octaquanta-llama.cpp`: **`fast_mix` `109.9 t/s` MTP2**, **`qtip25` `105.5` MTP2**, **`mix` `102.4` MTP2**, **`ultra_lite` `87.0` MTP2**, **`ultra` `81.2` MTP2**.
  - Regenerated all 3 200 DPI PNG charts across all 3 repos and merged locally (`--ff-only`, no push).
- **Docs to update:** `CHANGES.md`

### T-024 — Ultra MTP Draft-Length Sweep + `S4_K` SWAR/Templated WMMA Prefill + `Fast-Mix` & `Ultra-Lite`
- **Status:** CLOSED
- **Opened:** 2026-12-27
- **Closed:** 2026-12-27
- **Area:** `octaquanta-llama.cpp` (`ggml/src/ggml-cuda/odce8.cu`), `OctaQuanta` (`octaquanta/export_odce8_qwen4_gguf.py`, `octaquanta/assemble_mix_strata.py`, `audits/t024_ultra_fastmix_ultralite.json`, `assets/benchmarks/bench_{strata,llamacpp}_speed.png`), `Strata-odce8` (`assets/benchmarks/bench_strata_speed.png`, `README.md`)
- **Resolution:**
  - **Part 1 (MTP sweep, zero code change):** `Strata-odce8` `qwen4_v5_ultra.strata` (`--gpu2 1 --spec 3`): **`184.74 t/s`** (`+51.7%` vs `spec=2` `121.76`, `2.02×` vs plain `91.57`, **32/32 exact greedy match!**). `octaquanta-llama.cpp` `Ultra` (2× `-sm layer`): **`n=2` = `79.91 t/s`** (beats `n=3` `75.97` / `n=4` `60.64`).
  - **Part 2 (`odce8.cu`):** Replaced byte-by-byte `odce8_s4k_decode_lane_i8` with `2× odce8_ld16_dev` + pure SWAR nibble unpack, templated `k_odce8_t2_moe_*_wmma_i8<WT_FIXED>` (`47/48/49/50` + `<0>` mixed fallback), and added `5047`/`4750` Q8 decode fast paths. **9-arch fat build (`gfx1030..gfx1201`) PASS**, `scratch_ops=0` on `gfx1030`/`gfx1100`/`gfx1201`, smokes PASS (incl. portable `ODCE8_USE_WMMA_I8=0`), `Ultra` 60-chunk WT2 PPL **`7.1778 ± 0.15594`** (`-0.0283` vs Official FP8 `7.2061`). Warmed A/B: **`E8P12`** `pp512` `1,897.7 →` **`2,387.8` (+25.8%)** / `tg128` `98.8 →` **`103.3`**; **`QTIP-2.5`** `pp512` `1,851.3 →` **`2,291.2` (+23.8%)** / `tg128` `93.1 →` **`97.7`**; **`Ultra`** `pp512` `1,767.9 →` **`2,183.8` (+23.5%)** / `tg128` `79.3 →` **`85.1` (+7.2%)**.
  - **Parts 3 & 4 (experimental spliced variants, recorded in audit only):** `qwen4_v5_fast_mix` (`proj`, `13.71 GB`, 1× 16 GB): WT2 PPL `7.3915`, `llama.cpp` `98.2` plain / `81.6` MTP2, `Strata` `2,155 pp` / `174.1 gen` at `2,132 pt`. `qwen4_v5_ultra_lite` (`proj`, `17.47 GB`, 2×): WT2 PPL `7.2315`, `llama.cpp` `72.5` plain / `78.1` MTP2, `Strata` `1,909 pp` / `129.3 gen` at `2,132 pt`.
  - **Prompt sanity suite:** **24/24 PASS** (`0` loops, `6/6` valid Python `binary_search` + LDS note, `6/6` `4/4` exact needle hits at `2,132` prompt tokens). `OctaQuanta` `tests.test_verify` **`8/8 PASS` (`65/65 hiprtc`)**.
- **Docs to update:** `CHANGES.md`

### T-023 — Vectorize `QTIP-2.5` & `QTIP-3.0` GPU Unpack Kernels (16 KiB Pair-LUT + 256 B LDS LUT)
- **Status:** CLOSED
- **Opened:** 2026-12-27
- **Closed:** 2026-12-27
- **Area:** `Strata-odce8` (`engine/src/q4lite/{q4_codec.hpp,q4_moe.cu}`), `octaquanta-llama.cpp` (`ggml/src/ggml-cuda/odce8.cu`), `OctaQuanta` (`audits/t023_qtip_unpack_opt.json`, `assets/benchmarks/bench_{strata,llamacpp}_speed.png`)
- **Resolution:** Replaced serialized `__constant__` QTIP LUT reads with silicon-tuned lookup paths across both engines (**exact same model files, zero retraining, `0.000000e+00` parity, `scratch_ops=0`**):
  - **`QTIP-2.5` (`K=5`) decode:** Pre-packed **16 KiB `uint16_t` pair-LUT** (`__ldg`, zero hash ALU; fits in half of RDNA4's 32 KiB L0 vector cache).
  - **`QTIP-3.0` (`K=6`) decode:** `c_qtip_lut` direct in `Strata-odce8` (skips `fill_tab`) and 256 B LDS LUT in `octaquanta-llama.cpp` (a 32 KiB pair-LUT filled 100% of RDNA4's L0 cache and regressed 40L decode).
  - **Prefill (both `QTIP-2.5` & `QTIP-3.0`):** 256 B LDS Gaussian LUT (`1.12–1.14×` microbench `PF32/PF128`; `+22–30%` `llama.cpp` prefill).
  - **Cross-vendor bugfix:** Fixed `k_odce8_t2_mul_mat_dp4a_tiled` in `octaquanta-llama.cpp` (NVIDIA CUDA / RDNA2 / RDNA3 / CDNA dense prefill) to pass `UsePairLut=false` so it reads its already-loaded 256 B LDS `s_tab`.
  - **Verification (9-arch fat builds `gfx1030..gfx1201`):** `LLAMA_SCRATCH_AUDIT` `scratch_ops=0` on `gfx1030`/`gfx1100`/`gfx1201`; `Strata-odce8` `q4_odce8_gpu_test.exe` **Tests A–N ALL PASS** (`Test K cpu_vs_gpu=0.000000e+00`, **`QTIP-2.5 Dec1 Q8`: `46.3 → 34.5 µs` / `183 → 245 GB/s`**, **`QTIP-3.0`: `45.3 µs` / `221 GB/s`**); `llama-cli` **5/5 PASS** (incl. portable non-WMMA `ODCE8_USE_WMMA_I8=0` -> `"5"`); WT2 `60×512` PPL: `mix=7.3313`, `qtip25=7.2841`, `qtip30=7.2164`.
  - **Live speeds:** `octaquanta-llama.cpp` `qtip25` (`1× GPU`): `pp128` **1,434.5**, `pp512` **2,222.6** (`+18.8%` vs `v5` / `+29.8%` vs pre-LDS), `tg128` **98.2**, MTP2(`_mtp25`) **100.4 t/s**; `qtip30` (`2× -sm layer`): `pp512` **2,010.7** fresh / **1,760.1**, `tg128` **76.4** fresh / **73.5**, MTP2 **65.8 t/s**. `Strata-odce8` `qtip30` (`1× GPU`) now fits cleanly (`pp512` **2,670.2**, `tg128` **84.8** plain / **109.7** MTP2).
- **Docs to update:** `CHANGES.md`

### T-022 — Dual-GPU Expert-Parallel MoE (`--ep-gpu2`) + `qwen4_v5_ultra` 4-bit `S4_K` (~20 GB) + All-Vendors/All-Generations Support
- **Status:** CLOSED
- **Opened:** 2026-12-26
- **Closed:** 2026-12-26
- **Area:** `OctaQuanta` (`octaquanta/s4k_hip.py`, `qtip_gpu_worker.py`, `build_qwen4_strata_v2.py`, `export_odce8_qwen4_gguf.py`, `tests/test_verify.py`, `audits/t022_dual_gpu_ep_and_ultra.json`), `Strata-odce8` (`engine/src/q4lite/{q4_model,q4_tier,q4_moe,q4_engine,q4_main}*`, `engine/tests/q4lite/q4_odce8_gpu_test.cpp`), `octaquanta-llama.cpp` (`GGML_TYPE_ODCE8_S4K = 50` across CPU/CUDA/HIP/GGML/models, `scripts/octaquanta/*`)
- **Resolution:** Completed Option 3 (`--ep-gpu2` Expert-Parallel MoE with Linux ROCm/CUDA & Windows NVIDIA CUDA P2P + Windows ROCm WDDM-safe async pinned handoff) and Option 4 (`qwen4_v5_ultra`: 4-bit RHT+GPTQ `S4_K`, `code 4` / `GGML_TYPE_ODCE8_S4K = 50`, `19.916 GB` `.strata`, `20.26 GB` s1 + `11.52 GB` s2 GGUF), with full multi-vendor & multi-generation support:
  - **`OctaQuanta`:** `tests.test_verify` **`8/8 PASS`**, **`65/65 hiprtc cross-compiles`** across AMD CDNA (`gfx906, gfx90a, gfx942`), RDNA1 (`gfx1010`), RDNA2 (`gfx1030..1032`), RDNA3/3.5 (`gfx1100..1151`), and RDNA4 (`gfx1200..1201`). `s4k_gptq_panel64_f32` GPU vs CPU parity (`20.0 ms`, `rt_err=0.00e+00`, `mean_diff=9.31e-07`, `cos_gpu=0.99240` vs `cos_cpu=0.99242`). `qwen4_v5_ultra.strata` 40L mean **`w_rel=4.945%`** (`mean_rel=5.710%`).
  - **`Strata-odce8`:** `q4_odce8_gpu_test.exe` **Tests A–N ALL PASS** (`Test N ep_split_merge max_abs_diff=8.94e-08`, `Test K cpu_vs_gpu=0.00e+00`, `Test M rdna2_q8_tiled cos=1.000000`); CPU tests ALL PASS. Live 2× RX 9070 XT: `qwen4_v5_ultra.strata` **`--gpu2 1`**: `pp512=2717.5 t/s`, **`tg64=102.70 t/s` (MTP `--spec 2`) / `69.11 t/s` (plain)**, `10,240/10,240` VRAM (`0` host spill). `1x == gpu2` **`32/32`** exact greedy match on `e8p12` & `qtip30`. On Windows ROCm WDDM, host-staged `--ep-gpu2 1` (`40` PCIe syncs/token) measures `20.88–23.92 t/s` vs `68.01–114.97 t/s` for `--gpu2 1` layer-pipeline (`1` sync/token); Linux ROCm/CUDA and Windows NVIDIA CUDA use direct zero-host-sync P2P.
  - **`octaquanta-llama.cpp`:** 9-arch build `EXIT=0` (`347/347`), `.hip_fatbin` **`scratch_ops=0`** on `gfx1031`, `gfx1100`, `gfx1151`, `gfx1201`. Smoke tests on `qwen4_v5_ultra` GGUF: 2× GPU `-sm layer` **exact `"5"` (`70.6 t/s`)**, CPU `-ngl 0 --no-repack` **PASS (`3.2 t/s`)**. `llama-bench` (`-sm layer -fa 1`): **`pp128=1011.58 ± 89.99 t/s | pp512=1781.74 ± 11.08 t/s | tg128=81.74 ± 0.56 t/s`**. **Exact 60-chunk WikiText-2 PPL: `7.1832 ± 0.15620`** — **beats Official `Qwen4-35B-A3B-FP8` (`7.2061`) by `-0.0229 PPL`!** Extended `octaquanta-{build,launch}.{ps1,sh}` with CDNA/RDNA1 arches, `qwen4_v5_ultra`, and Intel Arc detection.
- **Docs to update:** `CHANGES.md`

### T-021 — Full AMD RDNA2 (`gfx103x`) & RDNA3/3.5 (`gfx110x`/`gfx115x`) support & optimization (same model files, zero RDNA4/multi-vendor regression)
- **Status:** CLOSED
- **Opened:** 2026-12-26
- **Closed:** 2026-12-26
- **Area:** `OctaQuanta` (`octaquanta/odc_hw_backend.py`, `tests/test_verify.py`, `audits/t021_rdna234_all4_verify.json`), `octaquanta-llama.cpp` (`ggml/src/ggml-cuda/odce8.cu`, `scripts/octaquanta/octaquanta-{build.ps1,launch.ps1}`), `Strata-odce8` (`engine/include/strata/hip_compat/intrinsics.hpp`, `engine/include/strata/platform/hip_compat/strata_hip.h`, `engine/src/q4lite/{q4_rdna23.cu,q4_engine.cu,q4_moe.hpp,q4_moe.cu}`, `engine/tests/q4lite/q4_odce8_gpu_test.cpp`, `.github/workflows/q4lite-odce8-ci.yml`)
- **Resolution:** Full RDNA2/RDNA3/RDNA3.5 support & optimization across all 3 repos using the **exact same `.strata` and `.gguf` model files**, with zero changes to RDNA4 (`gfx1201`), NVIDIA CUDA, Intel SYCL, Apple Metal, or CPU codepaths:
  - **`OctaQuanta`:** Hardened `odc_hw_backend.py` (`float16` safe default on `gfx10*`/`gfx906`, `TORCH_BLAS_PREFER_HIPBLASLT=1` kept strictly for `gfx11*`/`gfx12*`). Added `[7/7]` offline `hiprtc` cross-compile check in `tests/test_verify.py`: **`7/7 PASS`, `36/36 hiprtc cross-compiles`** across `gfx1030, gfx1031, gfx1032, gfx1100, gfx1101, gfx1102, gfx1151, gfx1200, gfx1201`.
  - **`octaquanta-llama.cpp` (fat 9-arch build `[304/304]`, `EXIT=0`):** Fixed `odce8_dp4a` for all `RDNA2`/`CDNA`/`RDNA3`/`RDNA4`, added dual-arch RDNA3 (`AMD_WMMA_256B_AVAILABLE`) + RDNA4 (`AMD_WMMA_128B_AVAILABLE`) WMMA helpers across all 13 WMMA kernels, added `6.25 KiB` LDS-tiled `NT=16` Q8 `dp4a` prefill kernels for Tier 2 (`47/48/49`), tuned `<=12 GiB` hot-cache margins, and updated `octaquanta-{build,launch}.ps1` (`-FatBuild`, expanded GPU names, `rocm-targets.txt` manifest support).
    - **ISA (`odce8.cu.obj` `.hip_fatbin`):** `gfx1031`: `1,284 v_dot4c_i32_i8`; `gfx1100`/`gfx1151`: `1,284 v_dot4_i32_i8`, `182 v_wmma_iu8`, `20 v_wmma_f16`; `gfx1201`: `1,284 v_dot4_i32_iu8`, `186 v_wmma_iu8`, `20 v_wmma_f16`.
    - **Live RX 9070 XT — All 4 `*_mtp25` GGUFs (`8/8` smoke `"5"`, `pp512` `80–91%` of RDNA4 WMMA using ONLY LDS-tiled `dp4a`):** `e8p12_mtp25` default `1261.21/1826.64/97.91` PPL `5.2375` vs `dp4a_tiled` `1104.66/1501.37/101.55` PPL `5.2089` (`-0.0286`); `mix_mtp25` default `1182.34/1824.39/92.23` PPL `5.2158` vs `1056.98/1456.90/98.62` PPL `5.2620` (`+0.0462`); `qtip25_mtp25` default `1115.46/1770.22/90.21` PPL `5.0840` vs `1016.62/1415.89/94.98` PPL `5.0646` (`-0.0194`); `qtip30_mtp25` (2× GPU) default `1054.56/1740.09/74.77` PPL `5.0568` vs `901.66/1403.64/76.74` PPL `5.0750` (`+0.0182`).
  - **`Strata-odce8` (fat 9-arch build `[93/94]`, `EXIT=0`):** Extended RDNA2 `sdot4` to `gfx1030–1036`, generalized `q4_rdna23.cu` by arch family (opt-in `STRATA_RDNA23` still off by default), fixed the ODCE8 + `STRATA_RDNA23` FWHT/RHT bug in `q4_engine.cu`, added `10.5 KiB` LDS `TN=32` Q8 `sdot4` prefill (`k_grouped_rdna2_q8_t32`), added **Test M** parity checks (`E8P12`, `QTIP-2.5`, `QTIP-3.0`: **`cos=1.000000`, `max_d=0.00e+00`** bit-exact!), and expanded CI matrix to all 9 RDNA2/3/4 arches.
    - **ISA (`q4_moe.cu.obj` `.hip_fatbin`):** `gfx1031`: `20,332 v_dot4_i32_i8`; `gfx1100`/`gfx1151`: `20,332 v_dot4_i32_i8`, `17,808 v_wmma_iu8`, `4,704 v_wmma_f16`; `gfx1201`: `20,332 v_dot4_i32_iu8`, `12,432 v_wmma_iu8`, `4,704 v_wmma_f16`.
    - **Live RX 9070 XT — All 4 `.strata` models (`10,240/0` VRAM, all answered `"5"`):** `e8p12` default `1549.0 / 101.20` vs `rdna2_pf` `1123.2 / 102.27`; `mix` default `1414.9 / 97.46` vs `1076.8 / 98.18`; `qtip25` default `1437.7 / 95.32` vs `1032.6 / 94.93`; `qtip30` default `1391.6 / 91.91` vs `1009.2 / 92.42`.
- **Docs to update:** `CHANGES.md`

### T-020 — Drop-in quality upgrades (v5): Jacobian Mix knapsack + sequential QEP + 131k multi-domain calib + alternating scale/CD + calibrated MTP across ALL 4 variants (Strata & llama.cpp)
- **Status:** CLOSED
- **Opened:** 2026-12-26
- **Closed:** 2026-12-26
- **Area:** `octaquanta/{calib_utils,qtip_hip,e8p_hip,qtip_gpu_worker,build_qwen4_strata_v2,export_odce8_qwen4_gguf,calibrate_mtp}.py`, `tests/test_verify.py`, `benchmarks/{audit_qwen4_v5_l0,bench_qwen4_v5_all4}.py`, `audits/t020_qwen4_v5_{l0_ablation,all4_bench}.json`
- **Resolution:** Zero size cost, zero runtime/format change — upgraded all 4 Tier 2 `Qwen4-35B-A3B` variants (`E8P12`, `Mix`, `QTIP-2.5`, `QTIP-3.0`) across BOTH `Strata-odce8` (`.strata v1.1`) and `octaquanta-llama.cpp` (`Q5_K blk.40` & calibrated `_mtp25` GGUFs):
  - **Multi-domain calibration (`calib_utils.py`):** `256×512 = 131,072` train-only tokens (~70% WikiText-103-raw train, ~15% GSM8K train, ~15% code/SQL/JSON/math/chat).
  - **Alternating scale/CD (`qtip_hip.py`, `e8p_hip.py`):** `alt_rounds=2` with final Hessian-exact scale polish (`test_verify` 6/6 PASS).
  - **Shared `pack_single_expert` (`qtip_gpu_worker.py`):** `route_weight_hessian=True` + sequential `gate/up → down` QEP (`qep_alpha=0.75`); dropped `up_down_balance` after L0 ablation showed slight regression.
  - **Fixed `Mix` Pass 0 knapsack (`build_qwen4_strata_v2.py`) + 4-bucket exporter (`export_odce8_qwen4_gguf.py`):** Jacobian residual-stream energy flipped `Mix` from `v4` `{'2b_2b': 3275, '2b_3b': 2, '3b_2b': 6811, '3b_3b': 152}` (`98.5%` `down_proj` at 2-bit) to `v5` `{'2b_2b': 5372, '2b_3b': 244, '3b_2b': 36, '3b_3b': 4588}`.
  - **Hessian-calibrated `blk.40` MTP (`calibrate_mtp.py`):** Direct FP8 → `QTIP-2.5` using real L39 `h_cur_after_L39.pt` activations (`-283.12 MB` VRAM).
  - **Layer-0 Held-Out Unseen Validation A/B (`audits/t020_qwen4_v5_l0_ablation.json`):** `E8P12` `17.1909% → 13.4913%` (`-21.5%` rel), `QTIP-2.5` `11.4608% → 10.0471%` (`-12.3%` rel), `QTIP-3.0` `8.0323% → 7.0785%` (`-11.9%` rel).
  - **Full 40-Layer WikiText-2 `60×512` PPL & Live Benchmarks (`audits/t020_qwen4_v5_all4_bench.json`, Official `FP8=7.2061`, `UD-Q4_K_M=7.1628`):**
    - **`qwen4_v5_e8p12`** (`11.86 GB` `.strata` | `11.37 GiB` s1): 40L `w_rel 14.277% → 13.004%` | PPL **`7.7112 → 7.4887 ± 0.1628` (`-0.2225`, `-44.1%` gap vs FP8!)** | Strata `16/16 (0 loops)`, `pp512=3177.3`, `avg16=160.61` | llama.cpp `_mtp25` `96.46 t/s` (`55.74%` accept).
    - **`qwen4_v5_mix_e8p12_qtip30`** (`13.71 GB` `.strata` | `13.09 GiB` s1): PPL **`7.4689 → 7.3310 ± 0.1597` (`-0.1379`, beats `v4 QTIP-2.5`!)** | Strata **`16/16 (0 loops)`**, `pp512=2949.1`, `avg16=148.94` | llama.cpp `_mtp25` `89.67 t/s` (`54.03%` accept vs `Q5_K` `45.93%`).
    - **`qwen4_v5_qtip25`** (`13.88 GB` `.strata` | `13.25 GiB` s1): 40L `w_rel 10.031% → 9.104%` | PPL **`7.3402 → 7.2992 ± 0.1584` (`-0.0410`, `+0.0931` vs FP8!)** | Strata **`16/16 (0 loops)`**, `pp512=2805.2`, `avg16=144.97` | llama.cpp `_mtp25` **`97.57 t/s` (`66.96%` accept vs `Q5_K` `55.29%`!)**.
    - **`qwen4_v5_qtip30`** (`15.89 GB` `.strata` | `15.12 GiB` s1): 40L `w_rel 7.107% → 6.454%` | PPL **`7.2370 ± 0.1575`** (vs `v4` `7.2318`, `+0.0309` vs FP8!) | Strata **`16/16 (0 loops)`**, `avg16=66.94` | llama.cpp 2× GPU `_mtp25` **`61.04 t/s` (`63.48%` accept vs `v4` `30.89 t/s` / `35.53%`!)**.
  - **CodeRabbit CLI review follow-up (2026-12-26):** Fixed all 5 findings (`READY`/`DONE` queue deadlines + kill/reap, smoke answer extraction/assertion for `"5"`, removed `test-*.parquet` fallback in `audit_qwen4_v5_l0.py`, dataset-relative tokenized `_is_forbidden_split`, full-offset `_sample_text_rows_to_chunks`) + 2 cross-check items (optional `pyarrow` guard in `build_diverse_calib_ids`, `calibrate_mtp_qtip25(..., qep_alpha=0.75)` default). Added regression tests in `tests/test_verify.py` (`6/6 PASS`).
- **Docs to update:** `CHANGES.md`

### T-019 — Complete Tier 2 (`v4`) release: missing `Q5_K blk.40` GGUFs, multi-GPU HIP Graph fix, live re-benchmarks, simplified BF16/FP8 charts, repo hygiene & live HF upload
- **Status:** CLOSED
- **Opened:** 2026-12-26
- **Closed:** 2026-12-26
- **Area:** `OctaQuanta` (`octaquanta/export_odce8_qwen4_gguf.py`, `audits/`, `assets/benchmarks/`, `.gitignore`, `README.md`, `AGENT_SETUP.md`), `Strata-odce8` (`assets/benchmarks/`, `.gitignore`, `README.md`, `AGENT_SETUP.md`, `docs/ODCE8_STANDARD.md`), `octaquanta-llama.cpp` (`ggml/src/ggml-cuda/ggml-cuda.cu`, `scripts/octaquanta/octaquanta-launch.{ps1,sh}`, `docs/assets/`, `.gitignore`, `README.md`, `docs/OCTAQUANTA.md`, `docs/AGENT_SETUP.md`)
- **Resolution:**
  1. **Missing Tier 2 exports & sidecars:** Added `k.startswith("odce8.")` dedup guard to `build_kvs` in `octaquanta/export_odce8_qwen4_gguf.py` (preventing duplicate `odce8.*` keys when using an ODCE8 GGUF as `--src-gguf`). Copied shared Strata sidecars (`Qwen4-35B-A3B-MTP.strata`, `Qwen4-35B-A3B-PLE-Q4_0.gguf`) and exported/header-validated both missing `Q5_K blk.40` GGUFs: `qwen4_v4_e8p12` (`12.49 GB` s1 + `11.52 GB` s2) and `qwen4_v4_qtip30` (`16.52 GB` s1 + `11.52 GB` s2).
  2. **Windows ROCm multi-GPU HIP Graph fix:** Fixed duplicated/stuttered tokens (`only only`, `55`) on `qwen4_v4_qtip30` 2× GPU (`-sm layer`) by auto-disabling HIP graphs when `device_count > 1` under `#if defined(GGML_USE_HIP) && defined(_WIN32)` in `ggml/src/ggml-cuda/ggml-cuda.cu` (`ODCE8_FORCE_MULTIGPU_GRAPHS=1` override). Verified clean `"5"` at **`75.7 t/s`** with zero manual env vars.
  3. **Fresh live re-benchmarks & simplified visual charts:** Recorded apples-to-apples live re-benchmarks (`audits/qwen4_v4_live_rebench_strata.json`, `audits/qwen4_v4_live_rebench_llamacpp.json`) on current binaries with zero manual `STRATA_*`/`ODCE8_*` env vars. Generated simplified 200 DPI BF16/FP8-only visual comparison charts (`bench_quality_vs_size.png`, `bench_strata_speed.png`, `bench_llamacpp_speed.png`), updated `octaquanta-launch.{ps1,sh}` to all 8 Tier 2 `v4` HF folders, and tightened `.gitignore` across all 3 repos.
  4. **Verified live Hugging Face uploads:** Uploaded all 4 Tier 2 `.strata` models + 2 shared sidecars + simplified charts + `README.md` (`4250 B` parity OK) to `mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata` and all 8 Tier 2 GGUF folders (`16` shards covering `Q5_K blk.40` and `_mtp25`) + simplified charts + `README.md` (`4745 B` parity OK) to `mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF`. Removed all obsolete Tier 1 `OQ*` files after exact byte verification.
- **Docs to update:** all 3 repos' `README.md`, `AGENT_SETUP.md`, `ODCE8_STANDARD.md`, `OCTAQUANTA.md`, root `docs/`, and both HF model cards (all updated).

### T-018 — Live GPU `verification-loop` across all 3 stacks & fix `llama.cpp` `MUL_MAT_ID` MoE GPU placement regression
- **Status:** CLOSED
- **Opened:** 2026-12-26
- **Closed:** 2026-12-26
- **Area:** `octaquanta-llama.cpp` (`ggml/src/ggml-cuda/mmvq.cu`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `scripts/octaquanta/octaquanta-launch.ps1`), `Strata-odce8`, `OctaQuanta`
- **Problem:** During live GPU `verification-loop` after lifting the GPU pause, `third_party/llama.cpp` (`build-hip-win-t2`, `qwen4_v4_e8p12_mtp25`) ran at **`pp128 = 74.90 ± 0.28 t/s`, `tg64 = 3.12 ± 0.03 t/s`** (`llama-cli`: `Prompt: 3.1 t/s | Generation: 1.6 t/s`). `GGML_SCHED_DEBUG=2` showed all 120 `ODCE8_E8P12` MoE expert tensors (`40 × 210 MiB = 8,400 MiB`) placed in `CPU_Mapped` instead of `ROCm0` VRAM (`162` splits) because commit `9b114da` made `ggml-cuda.cu` return `false` for `GGML_OP_MUL_MAT_ID` on `ODCE8_*`, which `llama_model_loader` uses to check GPU placement.
- **Resolution:**
  1. Added early `ODCE8_*` guards to `get_mmvq_mmid_max_batch` (returning `0`) and `ggml_cuda_should_use_mmvq` (returning `false`) in `ggml/src/ggml-cuda/mmvq.cu` so non-fused `MUL_MAT_ID` safely uses `ggml_cuda_mul_mat_id`'s per-expert `ggml_cuda_mul_mat` fallback instead of entering `mmvq`, and returned `ggml_is_contiguously_allocated(a)` for `ODCE8_*` in `ggml/src/ggml-cuda/ggml-cuda.cu` (`4c8980a`). Also committed `octaquanta-launch.ps1` effective env banner fix (`4a5ad11`).
  2. Rebuilt `build-hip-win-t2` (`-j 18`, `LLAMA_HIP_T2_OK`).
  3. **Live GPU verification (all on `HIP_VISIBLE_DEVICES=0`, `TORCH_BLAS_PREFER_HIPBLASLT=1`, zero manual `STRATA_*`/`ODCE8_*` env overrides):**
     - `OctaQuanta` (`python -m tests.test_verify`): **`ALL OCTAQUANTA VERIFICATION CHECKS PASSED.`** (`[1/4]`–`[6/6]`).
     - `Strata-odce8`: `q4_odce8_gpu_test.exe` (Tests A–K `0.000000e+00`, Test L `min_cos=0.996051`, `max_rel_err=0.094398`, `finite=1`, `bounds_ok=1`) **`ALL PASS`**; `q4_specmoeoff_cpu_test.exe` **`ALL PASS`**; live 1-prompt `qwen4_v4_e8p12.strata` (`STRATA_SMOKE_EXIT=0`, `10240 in VRAM (0 host spill)`, `plain=100.94 tok/s`, `spec K=2=133.15 tok/s`, answered `"5"`).
     - `third_party/llama.cpp` (`qwen4_v4_e8p12_mtp25`): `llama-bench.exe -ngl 99 -fa 1 -p 128 -n 64 -r 2` **`pp128 = 1547.86 ± 50.91 t/s`** (was `74.90 t/s`, **`20.7×`**), **`tg64 = 101.91 ± 0.57 t/s`** (was `3.12 t/s`, **`32.7×`**); `llama-cli.exe` (`LLAMA_CLI_EXIT=0`, answered `"5"`, **`Prompt: 199.0 t/s | Generation: 97.4 t/s`**).
  4. **CodeRabbit & security:** `coderabbit review --agent --uncommitted` on `third_party/llama.cpp` returned **`findings: 0`** across `ggml-cuda.cu`, `mmvq.cu`, and `octaquanta-launch.ps1`; secret regex scan returned `SECRET_HITS=0` across all 3 repos.
- **Commits:** `third_party/llama.cpp` `4c8980a`, `4a5ad11` (local only, not pushed/merged).
- **Docs to update:** none (README, `OCTAQUANTA.md`, `ODCE8_STANDARD.md`, and `AGENT_SETUP.md` already updated in prior commits).

### T-017 — Fix multi-GPU `-sm layer` `odce8_rht_signs` bug & complete WikiText-2 PPL audit (`FP8` vs `UD-Q4_K_M` vs all 4 Tier 2 variants)
- **Status:** CLOSED
- **Opened:** 2026-12-26
- **Closed:** 2026-12-26
- **Area:** `octaquanta-llama.cpp` (`src/llama-model.{h,cpp}`, `src/llama-graph.cpp`, `src/models/qwen4exp.cpp`, `ggml/src/ggml-cuda/odce8.cu`), `OctaQuanta` (`audits/qwen4_v4_all4_ppl.json`, `audits/qwen4_v4_all4_master_bench.json`, `README.md`)
- **Problem:** During WikiText-2 PPL testing of `qwen4_v4_qtip30_mtp25` on 2× GPU (`-sm layer`), `llama-perplexity` returned `285015.85` (and `Mix` returned `124991.7` on 2× GPU vs `5.40` on 1× GPU) because `llama_model::add_odce8_rht_signs` allocated `odce8.rht_signs.{2048,512}` only on GPU 0 instead of one copy per device buffer type.
- **Resolution:**
  1. Added `odce8_rht_signs_by_buft` + `get_odce8_rht_signs(d, ref_w)` in `llama-model.{h,cpp}` allocating one local `I8` sign copy per unique `dev_layer` buffer type + CPU (matching `prism.hadamard.signs`), updated all 5 lookup sites in `llama-graph.cpp` & `qwen4exp.cpp`, and added defensive `ggml_cuda_set_device(dev)` before `cudaMalloc` in `odce8.cu`.
  2. Verified 1× vs 2× GPU parity on `Mix` (2 chunks): `1× GPU` `5.4037 ± 0.6375` vs `2× GPU` **`5.4049 ± 0.6365`** (previously `124991.7`; `2×` faster per pass `1.28s → 0.64s`).
  3. **`QTIP-3.0` (`2× GPU -sm layer`):** PPL `285015.85` → **`7.2318 ± 0.1571`**; `llama-bench` `pp128`: `685.0 → 1021.0`, `pp512`: `1151.4 → 1782.5`, **`tg128`: `27.48 → 77.36 t/s` (`2.82×` faster!)**.
  4. **Full WikiText-2 PPL (60 chunks × 512 tok, second-half `n=15,360`):** Official `FP8` (`56.03 GiB`) **`7.2061 ± 0.1576`** | Unsloth `UD-Q4_K_M` (`22.04 GiB`) **`7.1628 ± 0.1558`** | `QTIP-3.0` (`15.12 GiB`) **`7.2318 ± 0.1571`** (`+0.0257` vs FP8!) | `QTIP-2.5` (`13.25 GiB`) **`7.3402 ± 0.1602`** (`+0.1341`) | `Mix` `S-004 32k` (`13.09 GiB`) **`7.4689 ± 0.1619`** (`+0.2628`, zero loss vs full `Q8_0` `7.4785`) | `E8P12` (`11.37 GiB`) **`7.7112 ± 0.1688`** (`+0.5051`).

### T-016 — Build, export, benchmark & re-audit ALL 4 Tier 2 (`v4`) `Qwen4-35B-A3B` variants (`E8P12`, `QTIP-2.5`, `Mix`, `QTIP-3.0`)
- **Status:** CLOSED
- **Opened:** 2026-12-26
- **Closed:** 2026-12-26
- **Area:** `OctaQuanta` (`audits/qwen4_v4_{e8p12,qtip30}_strata.json`, `audits/qwen4_v4_all4_master_bench.json`), `Strata-odce8`, `octaquanta-llama.cpp`
- **Resolution:** Built both remaining 40-layer `.strata v1.1` models on dual RX 9070 XT (`cd_sweeps=2`, `rt=1.490e-08`, `expert directory: ok`) and exported `*_mtp25` GGUFs (`blk.40` `QTIP-2.5`, `-283.12 MB` VRAM) for all 4 variants:
  - **`qwen4_v4_e8p12`** (`11.863 GB` `.strata` | `12.21 GB` GGUF s1, 40L `w_rel=14.277%`, `24.6 min`):
    - Strata 1× GPU (`10,240/0`): `s6_plain_tiered32k` `16/16` | `pp512=3619.7` | `tg128=105.5` | **`avg16=109.2 t/s`**; **`s8_mtp2_q4head_32k`** **`16/16 (0 loops)`** | **`pp512=3723.8`** | **`tg128=158.6`** | **`avg16=173.0 t/s`** (all-time record!).
    - GGUF `e8p12_mtp25` 1× GPU: `pp512=1976.66` | **`tg128=100.40 ± 0.85 t/s`** | **`MTP n=2 = 106.63 t/s` (`61.54%` accept)**.
  - **`qwen4_v4_mix_e8p12_qtip30`** (`13.709 GB` `.strata` | `14.06 GB` `mtp25` / `14.34 GB` `Q5_K`, 40L `w_rel=7.745%`):
    - Strata 1× GPU (`10,240/0`): `s6_plain` `16/16` | `avg16=108.0`; `s8_mtp2_q4head_full` `16/16` | `tg128=160.0` | `avg16=170.7 t/s`.
    - GGUF 1× GPU: `Q5_K blk.40` + D2D `h_nextn` **`MTP n=2 = 112.05 t/s` (`67.27%` accept)**; `mtp25` `tg128=98.99` | `MTP n=2 = 103.34 t/s` (`61.02%`).
  - **`qwen4_v4_qtip25`** (`13.877 GB` `.strata` | `14.22 GB` `mtp25` / `14.51 GB` `Q5_K`, 40L `w_rel=10.031%`):
    - Strata 1× GPU (`10,240/0`): `plain_q8` `16/16` | `pp512=3322.5` | `avg16=94.9`; `mtp2_q4` `15/16` | `avg16=141.8 t/s`.
    - GGUF 1× GPU: `Q5_K blk.40` `pp512=2210.29` | `tg128=96.55` | `MTP n=2 = 100.17 t/s` (`57.85%`); `mtp25` warmed `pp512=1844.15` | `tg128=94.56` | `MTP n=2 = 91.78 t/s` (`51.16%`).
  - **`qwen4_v4_qtip30`** (`15.890 GB` `.strata` | `16.24 GB` `mtp25`, 40L **`w_rel=7.107%`**, `39.8 min`):
    - Strata 1× GPU (`9,215/1,025` spill s8, `9,525/715` s6): `s6_plain` `15/16 (0 loops)` | `pp512=271.3` | `tg128=60.0` | `avg16=61.5 t/s` (`+33%` vs old `v2_int8`); `s8_mtp2_full` `avg16=57.2 t/s`.
    - GGUF `qtip30_mtp25`: 1× GPU `ngl=32` `tg128=5.34`; 2× GPU `-sm layer` `pp512=1151.40` | `tg128=27.48` | `MTP n=2 = 30.89 t/s` (`35.53%` accept).

### T-015 — Compact `blk.40` MTP quantization (`QTIP-2.5`) + GPU D2D `h_nextn` persistence in `octaquanta-llama.cpp`
- **Status:** CLOSED
- **Opened:** 2026-12-26
- **Closed:** 2026-12-26
- **Area:** `octaquanta-llama.cpp` (`0eef081`), `OctaQuanta` (`qtip_hip.py`, `e8p_hip.py`, `export_odce8_qwen4_gguf.py`, `odc_hw_backend.py`, `tests/test_verify.py`)
- **Resolution:**
  1. Added `llama_copy_embeddings_nextn_row(ctx, int64_t dst_row, int64_t src_row)` (`ggml_view_2d` + `ggml_backend_view_init` + `ggml_backend_tensor_copy_async` + `ev_h_nextn_written` sync in `set_h_nextn_rows`) and device-resident `pending_in_dev` in `common_speculative_impl_draft_mtp` with uniform batch `state_row` handling. Verified on `Mix E8P12+QTIP-3.0` (`Q5_K blk.40`): **`110.99 → 112.05 t/s`**, acceptance **`66.67% → 67.27%`** (`+1.06 t/s`, zero quality loss).
  2. Fixed two crashes in `OctaQuanta` Tier 2 export: (a) added identity-Hessian fast path (`use_gptq=False`) in `pack_qtip_opt_hip` eliminating `5,376` redundant `rocBLAS trsm` calls, and (b) fixed `_LUT_DEV_CACHE` / `_CB_DEV_CACHE` / `_CB12_DEV_CACHE` CPU-poisons-GPU cache-key collision (`device.index` → `(device.type, index)`), plus moved L39 rare upgrade to GPU (`93s → 11s`) and batched `blk.40` (`chunk_exp=16`, `553.65 → 270.53 MB`, `-283.12 MB`). Added `device_index` in `suite.launch`, `nbytes >= expected_bytes` slicing, `rht_signs_map` fallback, `from .ram_guard` fix, and CPU→CUDA cache-isolation regression test in `tests/test_verify.py` (`ALL OCTAQUANTA VERIFICATION CHECKS PASSED`).
  3. Exported & benchmarked `qwen4_v4_mix_e8p12_qtip30_mtp25` (`14.06 GB` s1 + `11.52 GB` s2, 1× RX 9070 XT): `llama-bench` `pp128=1261.42`, `pp512=1910.35`, **`tg128=98.99 ± 0.97 t/s`** (up from `97.33 t/s`); `llama-speculative-simple` `MTP n=2 = 103.344 t/s` (`61.02%` accept, coherent output, `graphs reused=58`); `MTP n=3 = 89.875 t/s` (`41.14%`). Findings: device-resident `h_nextn` is a pure speed win (`112.05 t/s` w/ `Q5_K blk.40`); `QTIP-2.5 blk.40` is an effective `-283 MB` VRAM option (`103.34 t/s`, `61.0%` accept) when VRAM headroom matters.

### T-014 — `octaquanta-llama.cpp` Tier 2 (`47/48/49`) perf, `S-004` tiered `lm_head`, `S-005` `Q4_G64` MTP head & `NT=1..4` verify
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Closed:** 2026-12-26
- **Area:** `octaquanta-llama.cpp` (`4f03f3d`, `54be284`, `d18aafe`, `d91758d`)
- **Resolution:** Added GGML types `47 (E8P12)`, `48 (QTIP-2.5)`, `49 (QTIP-3.0)` across CPU and HIP/CUDA, portable `odce8_dp4a` + RDNA4 `WMMA_I8` prefill (`2.5–3.1×` `PF128`), template-specialized `RB=1` pre-quantized `Q8_G64` MoE decode (`E8P12 Dec1 154.2 → 92.8 µs`), `S-004` 3-slice tiered `Q4_G64` `lm_head` (`926 → 558 µs`, `1.65×`), `S-005` `Q4_G64` MTP draft head (`498.7 µs`, `1.86×`), and multi-token `NT=1..4` weight reuse. End-to-end 1× RX 9070 XT (`llama-bench` / `llama-speculative-simple`): `QTIP-2.5` `pp128=1406.8`, `pp512=2210.3`, `tg128=96.55`, `MTP n=2=100.17 t/s`; `Mix E8P12+QTIP-3.0` `pp128=1295.2`, `pp512=1962.3`, `tg128=97.33`, `MTP n=2=110.99 t/s` (`66.67%` accept).

### T-013 — Cross-vendor Tier 2 CPU fallbacks & streaming `--from-strata` GGUF exporter (`47/48/49`)
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Closed:** 2026-12-26
- **Area:** `OctaQuanta` (`1635695`, `67ce175`, `1fef00c`)
- **Resolution:** Added pure-PyTorch CPU/XPU/MPS fallbacks for `E8P12` and `QTIP-2.0/2.5/3.0`, Tier 2 GGUF export (`repack_strata_tier2_to_gguf`, `pack_odce8_{e8p12,qtip}_gguf`), streaming `--from-strata` exporter with `decode_s8k_unfwht`, and per-expert mixed-tier support (`_decode_e8p12_sb_to_f32` + bucketed router permutation + rare `(11, 13) → (13, 13)` upgrade at L39). Exported real 40-layer `qwen4_v4_qtip25` (`14.51 GB` s1 + `11.52 GB` s2) and `qwen4_v4_mix_e8p12_qtip30` (`14.34 GB` s1 + `11.52 GB` s2). Verified `python -m tests.test_verify` `ALL OCTAQUANTA VERIFICATION CHECKS PASSED`.

### T-012 — Build & benchmark real 40-layer Qwen4-35B-A3B `E8P12 + QTIP-3.0` sensitivity-knapsack `.strata v1.1`
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Closed:** 2026-12-25
- **Area:** `octaquanta/e8p_hip.py`, `octaquanta/qtip_gpu_worker.py`, `octaquanta/build_qwen4_strata_v2.py`, `benchmarks/bench_qwen4_t012_mix.py`
- **Problem:** After `S-003` moved `E8P12 (code 11)` into LDS (`PF32` `1.223 ms`, `Dec1 Q8` `28.1 us`), mixing less-sensitive projections in `E8P12` with most-sensitive projections in `QTIP-3.0 (code 13)` via global `solve_projection_mckp` should beat uniform `QTIP-2.5` on both speed and error at the same ~13.7 GB 1-GPU footprint.
- **Resolution:** Removed `.item()` host sync in `e8p_hip.py` (`refine_scales_hessian_e8p`), added per-expert `gu_codecs`/`dn_codecs` support in `qtip_gpu_worker.py`, added `--codec mix_e8p12_qtip30` + Pass 0 40-layer Hessian sensitivity scan (`scan_energies.npz` + `knapsack_plan.json`) + variable-slab `_assemble_strata` in `build_qwen4_strata_v2.py`. Built `qwen4_v4_mix_e8p12_qtip30.strata` (`13.709 GB`, `10.000 GiB` experts, `counts={'2b_2b': 3275, '2b_3b': 2, '3b_2b': 6811, '3b_3b': 152}`, `31.4 min`). Layer 0 roundtrip parity: `qtip30=1.490e-08`, `e8p12=7.451e-09`. 40L mean **`w_rel=7.745%`** (vs `QTIP-2.5` `10.031%`, `-22.8%` rel). Validated `strata-q4-lite.exe --info` (`expert directory: ok`).
- **Live 1× RX 9070 XT Benchmark (`audits/qwen4_v4_mix_e8p12_qtip30_vs_qtip25.json`, `ACT_Q8=1`, `tiered=32768`, `10,240/0` spill):**
  - `mix_s8_plain_tiered32k`: `16/16 (1 loop)` | `pp128=1824.2` | **`pp512=3494.2`** | `tg128=99.5` | **`avg16=104.2 t/s`**
  - **`mix_s6_plain_tiered32k`**: `16/16 (1 loop)` | `pp128=1890.7` | `pp512=3407.7` | **`tg128=104.5`** | **`avg16=108.0 t/s`** (fastest plain!)
  - `mix_s8_mtp2_q4head_32k`: `16/16 (1 loop)` | **`pp128=1993.0`** | `pp512=3461.9` | `tg128=151.0` | **`avg16=169.7 t/s`** (`+12.5` vs `QTIP-2.5`!)
  - **`mix_s8_mtp2_q4head_full`**: `16/16 (1 loop)` | `pp128=1962.0` | `pp512=3466.5` | **`tg128=160.0`** | **`avg16=170.7 t/s`** (all-time record! `+12.1` vs `QTIP-2.5`, **`+37.7%`** vs old `v3c` MTP!)
- **Docs to update:** `CHANGES.md`

### T-011 — Build & benchmark real 40-layer Qwen4-35B-A3B QTIP-2.5 `.strata v1.1` end-to-end
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Closed:** 2026-12-25
- **Area:** `octaquanta/qtip_hip.py`, `octaquanta/qtip_gpu_worker.py`, `octaquanta/build_qwen4_strata_v2.py`, `benchmarks/bench_qwen4_strata.py`
- **Problem:** All prior PPL audits used the tiny dense `Qwen3-1.7B` proxy; the user explicitly requested working strictly on real `Qwen4-35B-A3B` with clear end-to-end decode and prefill speed numbers.
- **Resolution:** Built real 40-layer `qwen4_v4_qtip25.strata` (`13.877 GB`, `10,240` experts at `code 12`, `86 B/sb`, `cd_sweeps=2` lossless) in `21.4 min` using zero-sync `qtip_hip.py` (`rt=1.49e-08`, `cpu_diff=0.00e+00`) + 2-GPU isolated-process expert packing (`~33s/layer`, `RAM 5.3 GB`), keeping the exact verified INT8 `S8_K` trunk from `v2_int8.strata`. Passed `strata-q4-lite.exe --info` (`expert directory: ok`). 40L mean `w_rel=10.031%`, `mean_rel=11.521%`. Head-to-head **1× RX 9070 XT** benchmark (`audits/qwen4_v4_qtip25_vs_old.json`):
  - `old_v3c_plain` (`13.36 GB`, `10,240/0`): `16/16 (0)` | `pp128=1057.6` | `pp512=1833.9` | `tg128=84.2` | `avg16=86.6 t/s`
  - `old_v3c_mtp2_q4` (`13.36 GB`, `10,240/0`): `16/16 (0)` | `pp128=1086.7` | `pp512=1825.7` | `tg128=117.8` | `avg16=124.0 t/s`
  - `old_v2_plain` (`15.89 GB`, `9,215/1,025`): `16/16 (0)` | `pp128=88.5` | `pp512=200.8` | `tg128=45.0` | `avg16=45.8 t/s`
  - **`new_qtip25_q8` (`13.88 GB`, `10,240/0`)**: **`16/16 (0)`** | **`pp128=1845.2` (+74.5%)** | **`pp512=3322.5` (+81.2%)** | **`tg128=92.0` (+9.3%)** | **`avg16=94.9 t/s` (+9.6%)**
  - `new_qtip25_fp32` (`13.88 GB`, `10,240/0`): `15/16 (1)` | `pp128=1854.1` | `pp512=3321.4` | `tg128=90.2` | `avg16=93.1 t/s`
  - **`new_qtip25_mtp2_q4` (`13.88 GB`, `10,240/0`)**: `15/16 (1)` | **`pp128=1841.4`** | **`pp512=3320.4` (+81.9%)** | **`tg128=129.1`** | **`avg16=141.8 t/s` (+14.4%)**
- **Docs to update:** `CHANGES.md`

### T-010 — Tier 2.3: Frequency-tiered embeddings (embed_tokens / lm_head)
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Area:** `octaquanta/tiered_embed.py`, `benchmarks/audit_tiered_embed.py`, `tests/test_verify.py`
- **Problem:** `INT4` dict loses `~0.28–0.30` PPL vs `INT8` dict. Implement frequency-tiered `INT8` (top tokens) + `INT4`/3-bit (rare tokens) embeddings to recover PPL near `INT4` size.
- **Resolution:** Added `octaquanta/tiered_embed.py` (`quantize_int8_rowwise`, `quantize_int4_g64`, `rank_vocab_tokens`, `TieredEmbeddingTable` supporting zero-overhead contiguous `bpe_id` prefix and permuted `train_freq` with bit-exact `0.00e+00` lookup/LM-head parity) and zero-leakage audit `benchmarks/audit_tiered_embed.py`. Verified `tests.test_verify` `EXIT=0` (16 imports, 4 CLI checks, T-008 + T-009 + T-010 all passing). Audit (`audits/t010_tiered_embed.json`, `40.99s`): `Qwen3-1.7B` WT2 test PPL (`BF16=21.3156`, `INT8=21.3254`, `INT4-g64=22.1767`, `gap=+0.8513`): **`train_freq_16k = 21.3698` (`+0.0542`, `94.8%` gap recovered at `58.3%` INT8 size, `96.6%` hit)**, **`train_freq_32k = 21.3654` (`+0.0498`, `95.3%` recovered, `63.4%` INT8 size, `99.4%` hit)**, **`bpe_id_32k = 21.3966` (`+0.0810`, `91.6%` recovered, zero indirection)**. Real untied `Qwen4-35B` `embed_tokens + lm_head` (`248,320 x 2,048`): `INT8 = 1018.1 MB` (`lm val_rel=1.396%`), `INT4-g64 = 540.3 MB` (`12.946%`), **`train_freq_16k = 573.9 MB` (`56.4%` INT8, `-444.2 MB`, `lm val_rel=2.579%`)**, **`train_freq_32k = 605.4 MB` (`59.5%` INT8, `-412.7 MB`, `lm val_rel=1.807%`, `98.6%` hit)**.
- **Docs to update:** none

### T-009 — Tier 2.2: QTIP Trellis-Coded Quantization (2.0 & 2.5 bpw) + true 2.5-bit tier
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Area:** `octaquanta/qtip_hip.py`, `benchmarks/audit_algo.py`, `tests/test_verify.py`
- **Problem:** Explore `QTIP` TCQ (`2.0` & `2.5` bpw) to bridge the `13.36 GB <-> 15.89 GB` gap for full-VRAM 1x16 GB GPU fit with higher shaping gain than E8.
- **Resolution:** Added `octaquanta/qtip_hip.py` (fused RDNA4 `S=256`, `V=2`, `T=128` exact 256w superblock TCQ, `256 B` `int8` Gaussian LUT, 4-op pure-ALU hash, Block-256 GPTQ + Hessian CD + Gauss-Seidel scale refit at `2.0/2.5/3.0 bpw` = `70/86/102 B/sb`, `rt<=2.98e-08`, `cpu_diff=0.00e+00`). Verified `tests.test_verify` `EXIT=0` (`2.0=0.96184 > E8P12 0.95576`, `2.5=0.98096`, `3.0=0.99042 > ODCE8_3B 0.98782`). Controlled Pareto audits (`audits/t009_qtip_{g64_strata,g512}.json`, `bf16=21.3156`, `closed_loop`, `cd=2`): `g64-strata` WT2 PPL `QTIP-2.0=29.0582 (+7.7426)`, **`QTIP-2.5=23.4720 (+2.1563)`** (true 2.5-bit tier matching old `T-002` 3-bit `23.4327`!), **`QTIP-3.0=22.1006 (+0.7850)`** (`-0.4656 PPL` vs `T-005` `ODCE8_3B` `22.5662`, **`-62.9%` of `T-002` 3-bit dPPL!**); `g512 fp16` `QTIP-2.0=30.1805`, `QTIP-2.5=25.4957`, **`QTIP-3.0=22.4017 (+1.0861)`** (`-1.0091 PPL` vs `T-005` `g512` `23.4108`). `Qwen4-35B` L0 MoE (`g64-strata`, `256` experts): `qtip_2.0b` `w_rel=10.416%` (`220.2 MB/layer`; `E8P12` `9.887%` stays 2.0-bit winner), **`qtip_2.5b` `w_rel=7.222%`** (`270.5 MB/layer`, `12.98 GB` for 48 layers -> `~14.4 GB` total model, **100% 1x16 GB VRAM fit!**), **`qtip_3.0b` `w_rel=5.076%`** (`320.9 MB/layer`, `mean=5.915%`).
- **Docs to update:** none

### T-008 — Tier 2.1: Gaussian-matched 2-bit E8P (Strata code 7) & Exact QuIP# E8P12 GPU packer
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Area:** `octaquanta/e8p_hip.py`, `benchmarks/audit_algo.py`, `tests/test_verify.py`
- **Problem:** Uniform `E8/4E8` Voronoi wastes 2-bit codes on corners and clips the Gaussian tail of RHT-rotated weights. Implement Gaussian-matched `E8P` packer (`Strata` code `7`, `2 KiB` L1 LUT) and A/B audit vs `ODCE8_2B`.
- **Resolution:** Added `octaquanta/e8p_hip.py` implementing BOTH (1) `Strata`'s built-in `S2_E8P` (`code 7`, exact `q4_codec.hpp` port, SWAR parity verified, `rt=1.49e-08`, `cpu_diff=0.00e+00`) and (2) **Exact QuIP# `E8P12`** (`4*(D8+1/2) +/- 1`, `256` odd-integer magnitudes in `{1,3,5,7}^8` x `128` parity-checked signs x `2` shifts = **`65,536/65,536` unique points**, **`2 KiB` LDS LUT**, exact `70 B / 256 weights`, `rt=1.49e-08`, `cpu_diff=0.00e+00`). Discovered why `Strata S2_E8P (code 7)` underperforms: 219/256 magnitude entries contain zeros, collapsing `65,536` codes via `+/-0` duplicates to **`13,185` unique points (`20.1%` utilization)**. Verified `tests.test_verify` `EXIT=0` (exhaustive `65,536/65,536` uniqueness, `SWAR` exact parity, `strata` header exact, Gaussian `512x2048` `S2_E8P=0.93298` < `ODCE8_2B=0.95059` < **`E8P12=0.95576`**). Controlled A/B audits (`audits/t008_{s2e8p_g64_strata,e8p12_g64_strata,e8p12_g512}.json`, `bf16=21.3156`, `closed_loop`, `cd=2`): `Strata S2_E8P (g64-strata)` WT2 PPL=`40.3023` (`+18.9867`, `mean_err=14.502%` — **REJECTED** vs `T-005` `ODCE8_2B` `30.2337`); **`E8P12` (`g64-strata`)** **`28.6892`** (`+7.3736`, **`-1.5445 PPL` vs `T-005` `ODCE8_2B`, `-11.6851 PPL` / `-61.3%` of dPPL vs `T-002`!**), **`E8P12` (`g512 fp16`)** **`28.0863`** (`+6.7707`, **`-3.7357 PPL` vs `T-005` `g512` `31.8220`, `-12.2880 PPL` / `-64.5%` of dPPL vs `T-002`!**). `Qwen4-35B` L0 MoE (`g64-strata`): `exp_2b` `mean 10.293%->9.669%`, **`w_rel 10.534%->9.887%`** (`-11.9%` MSE), `v3c_30_70` `w_rel 7.347%->7.046%` at exact `233.2 MB`.
- **Docs to update:** none

### T-007 — Tier 1.5: Blockwise post-quantization continuous healing
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Area:** `octaquanta/block_heal.py`, `benchmarks/audit_algo.py`, `tests/test_verify.py`
- **Problem:** Add lightweight blockwise MSE fine-tuning of continuous parameters (hardware-rounded scales via STE + layer norms) with frozen discrete E8 codes to recover PPL loss at zero runtime cost.
- **Resolution:** Added `octaquanta/block_heal.py` (`_ste_round_scales` + `heal_qwen3_block` optimizing multiplicative scale deltas and 4 RMSNorms with strict pre/post MSE acceptance gate) and verified `test_verify` `EXIT=0` (`RHT identity err=6.87e-05`, exact STE grads). Ran controlled A/B audits (`audits/t007_heal_{g64_strata,g512_gguf}.json`, `rc=0`, `rt_err<=2.98e-08`): healing lowered calibration block MSE on `28/28` layers by `2.50%-4.18%`, **but overfit the 16k calibration tokens on held-out WT2 test PPL** vs `T-005` (`g64-strata` 3b `22.5662->22.7670`, 2b `30.2337->32.3261`; `g512` 3b `23.4108->23.4050`, 2b `31.8220->33.3688`). Evidence-backed decision: keep `heal_steps=0` as default (`block_heal.py` retained opt-in for larger-corpus/KL healing).
- **Docs to update:** none

### T-006 — Tier 1.4: Global sensitivity-based mixed-precision MoE knapsack
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Area:** `octaquanta/moe_knapsack.py`, `benchmarks/audit_moe_knapsack.py`, `tests/test_verify.py`
- **Problem:** `v3c_mixed_2b3b` uses a fixed 30%/70% per-layer split ranked only by `exp_counts`. Replace with iso-byte sensitivity knapsack across all layers and separately for `gate/up` vs `down`.
- **Resolution:** Added `octaquanta/moe_knapsack.py` (`solve_expert_knapsack` + exact lower-convex-hull Dyer-Zemel `solve_projection_mckp`) and zero-leakage 4-layer streamed audit `benchmarks/audit_moe_knapsack.py` (`L0..L3` of `Qwen4-35B-A3B-FP8`, calib=`64x256` WT2 train, val=`32x256` WT2 validation). Verified `test_verify` `EXIT=0` and exact iso-byte audit (`audits/t006_moe_knapsack.json`, `used_bytes == budget_bytes == 1,001,914,368` across all 4 strategies): `v3c_30_70_counts` `val=25.400%` (`cal=9.249%`), `expert_sens_per_layer` `val=22.599%` (`-2.801%`), `expert_sens_global` `val=22.884%` (`-2.516%`), **`proj_mckp_global`** **`val=21.794%`** (**`-3.606%` abs / `-14.2%` rel!**) with `{'2b_2b': 584, '2b_3b': 198, '3b_2b': 0, '3b_3b': 242}` (automatically prioritizing `down_proj` in 3-bit and shifting budget from easy `L0` to harder `L1..L3`).
- **Docs to update:** none

### T-005 — Tier 1.3: Closed-loop diverse calibration + AWQ/SmoothQuant + RHT sign opt
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Area:** `octaquanta/calib_utils.py`, `benchmarks/audit_algo.py`, `octaquanta/convert_qwen4_35b_to_odc_e8.py`, `tests/test_verify.py`
- **Problem:** Current calibration is thin (`64x256`, half 15 short looped strings) and open-loop (starves cold MoE experts); add closed-loop quantized activation propagation, QEP target correction, activation-aware SmoothQuant/AWQ diagonal channel scaling, and RHT sign optimization.
- **Resolution:** Added `octaquanta/calib_utils.py` (`build_diverse_calib_ids` train-only, `compute_qep_target`, `compute_smooth_scales`, `optimize_rht_signs`) and ran controlled A-F ablations (`audits/t005_*.json`, all `rc=0`, `rt_err<=2.98e-08`) anchored on `T-004` `g64-strata`: **A (`closed_loop`) WON**: `Qwen3-1.7B` WT2 PPL (`bf16=21.3156`) 3-bit `22.8945->22.5662 (-0.3283 vs T-004, -0.8665 / -40.9% of dPPL vs T-002!)`, 2-bit `31.3308->30.2337 (-1.0971 vs T-004, -10.1406 / -53.2% of dPPL vs T-002!)`. **B (`qep=0.5`)** helped 2-bit slightly (`30.1042`) but hurt 3-bit (`22.6424`). **C (`smooth=0.35`)** hurt PPL (`23.0408/31.0803`, RHT already spreads outliers) — kept opt-in. **D (`opt_rht_signs`)** gave negligible kurtosis gain (`0.99917-1.0`) and worse PPL (`22.8453/30.7036`) — kept opt-in. **E (`moe_diverse 256x256`)** tripled median expert tokens (`450->1389`). **F (`closed_loop g512` GGUF)**: 3-bit `23.4108`, 2-bit `31.8220 (-8.55 PPL vs T-002)`. Verified `test_verify` `EXIT=0` with new `calib_utils` unit checks.
- **Docs to update:** none

### T-004 — Tier 1.2: Per-block optimal Hessian-weighted scales
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Area:** `octaquanta/e8_fused_hip.py`, `octaquanta/e8_2bit_hip.py`, `octaquanta/export_odce8_qwen4_gguf.py`, `tests/test_verify.py`
- **Problem:** Replace hardcoded per-row `c_opt / row_std` with Hessian-weighted scale optimization using existing `group=512` GGUF scales and `group=64` `.strata` sub-scales.
- **Resolution:** Added `int n_grp` support across GPTQ/CD/decode kernels & fallbacks, fused GPU diagonal-Hessian optimal scale search kernels (`e8_voronoi_opt_scale_{3,2}bit_f32`), 2-pass Gauss-Seidel Hessian scale refit (`refine_scales_hessian_e8`), exact `.strata v1.1` `fp16 D + 4x u8` header quantizer (`quantize_strata_subscales_f32`), unified `pack_e8_voronoi_opt_hip`, and per-block `repack_odce8_{3,2}b` support in `export_odce8_qwen4_gguf.py` (zero format change, zero extra bytes). Verified `test_verify` `EXIT=0` (`3b-g512 cos=0.98592`, `2b-g64-strata cos=0.95052`) and 3-way A/B sweep (`audits/t004_opt_{row,g512_gguf,g64_strata}.json`, all `rt_err<=2.98e-08`): `Qwen3-1.7B` WT2 PPL (`bf16=21.3156`, `T-002=23.4327/40.3743`, `T-003=23.0521/35.6330`): `opt_row` `22.9127/35.1116`, `opt_g512_gguf` `23.0594/32.5250`, `opt_g64_strata` **`22.8945/31.3308`** (`3b dPPL +2.1171->+1.5789`, `2b dPPL +19.0587->+10.0152`, `-9.04 PPL`!). `Qwen4-35B` L0 MoE (`opt_g64_strata` vs `T-002`): `exp_3b mean 5.661%->4.989% (w_rel 5.644%->5.099%)`, `exp_2b mean 12.134%->10.293% (w_rel 11.954%->10.534%)`, `v3c_30_70 w_rel 8.233%->7.347%`.
- **Docs to update:** none

### T-003 — Tier 1.1: Exact Voronoi boundary projection + multi-pass LDL-CD
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Area:** `octaquanta/e8_fused_hip.py`, `octaquanta/e8_2bit_hip.py`, `octaquanta/odc_e8_runtime.py`, `octaquanta/convert_8bit_to_odc_e8.py`, `octaquanta/convert_qwen4_35b_to_odc_e8.py`, `octaquanta/build_qwen4_35b_all5.py`
- **Problem:** Replace destructive `0.90x` shrink/zero fallback on Voronoi cell boundaries with exact boundary projection and add multi-pass LDL Coordinate Descent refinement inside the HIP packers.
- **Resolution:** Implemented 3-track exact Voronoi boundary projection (`nearest_valid_voronoi_{3,2}bit`: iterative facet projection + 7-iter ray bisection + tangential D8 root polish) and Panel-64 exact Hessian block coordinate descent kernels (`e8_voronoi_cd_panel64_{f32,2bit_f32}`, default `cd_sweeps=2`) wired with damped `H_rot` across all 4 callers. Verified `test_verify` `EXIT=0` (3-bit cos `0.98470->0.98502`, 2-bit cos `0.94381->0.94507`, `rt_err=0.00e+00`) and A/B audits vs `T-002` (`audits/t003_boundary_{only,cd2,cd4}.json`): `Qwen3-1.7B` WT2 test PPL (`bf16=21.3156`) 3-bit `23.4327->23.0521 (-0.3806, mean_err 7.280%->6.952%)`, 2-bit `40.3743->35.6330 (-4.7413, mean_err 14.612%->13.722%)`; `cd=4` further lowered 2-bit to `35.0216` (`mean_err=13.640%`) but slightly raised 3-bit to `23.1546`, so `cd_sweeps=2` kept as default. `Qwen4-35B` L0 MoE (`256` experts): `exp_3b mean 5.661%->5.428% (w_rel 5.644%->5.489%)`, `exp_2b mean 12.134%->10.665% (w_rel 11.954%->10.884%)`, `v3c_30_70 w_rel 8.233%->7.687%`. All runs `rt_err=0.00e+00`.
- **Docs to update:** none

### T-002 — Controlled A/B algorithmic audit harness & untouched baseline
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Area:** `benchmarks/audit_algo.py`, `audits/t002_baseline.json`
- **Problem:** Before changing quantization algorithms in `octaquanta/`, establish a deterministic, untouched A/B audit harness measuring `Qwen3-1.7B` WikiText-2 test PPL + Hessian MSE (BF16 ref, `ODCE8_3B`, `ODCE8_2B`, Voronoi overflow rates) and `Qwen4-35B-A3B-FP8` Layer 0 routed MoE error/zero-code rates/v3c mixed MSE.
- **Resolution:** Added `benchmarks/audit_algo.py` (no changes to `octaquanta/`). Ran untouched baseline on RX 9070 XT (`audits/t002_baseline.json`, `EXIT=0`, `rt_err=0.00e+00`): `Qwen3-1.7B` WT2 test PPL (`60x512`) `bf16_ref=21.3156`, `odce8_3bit=23.4327 (+2.1171, mean_err=7.280%, zero=0.0005%, 16.8s)`, `odce8_2bit=40.3743 (+19.0587, mean_err=14.612%, zero=0.0381%, 18.9s)`. Voronoi overflow rates before GPTQ: `~11.2%` (3-bit `c=1.80`) and `~28.7%` (2-bit `c=1.00`). `Qwen4-35B-A3B-FP8` L0 MoE (`253/256` active, `21` cold `<32`): `exp_3b mean=5.661% w_rel=5.644%`, `exp_2b mean=12.134% w_rel=11.954%`, `v3c_30_70 w_rel=8.233% (233.2 MB)`.
- **Docs to update:** none

### T-001 — Initial standalone OctaQuanta quantization, GGUF export & rebrand toolkit
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Area:** `octaquanta/`, `tests/`, `pyproject.toml`, `README.md`
- **Problem:** Extract the ODCE8 quantization, GGUF export, and OctaQuanta metadata rebranding pipeline into a clean, standalone, zero-personal-path Python package paired with `mhndayesh/octaquanta-llama.cpp`.
- **Resolution:** (strictly local commit on `main`; no push) Extracted all 12 core modules into `octaquanta/`, converted cross-module imports to package-relative, removed all hardcoded personal paths (`ram_guard.py`, `convert_qwen4_35b_to_odc_e8.py`, `build_qwen4_35b_all5.py`, `export_odce8_qwen4_gguf.py`, `rebrand_octaquanta_gguf.py`), added proper `argparse` CLIs, `pyproject.toml`, `README.md`, and `tests/test_verify.py`. Verified: `compileall` (`EXIT=0`), `0` personal paths / `0` secrets, and `python -m tests.test_verify` (`EXIT=0`, 13 imports, 4 CLI `--help`, OS 512 MiB RAM cap blocked 1 GiB alloc, `RHT(512)` `max|Q^T Q - I|=5.96e-08`, E8 3-bit `err=0.00e+00 cos=0.98470`, E8 2-bit `err=0.00e+00 cos=0.94381`, GGUF v3 export + rebrand `INT32` tag + exact payload byte parity).
- **Docs to update:** `README.md`, `CHANGES.md`, `TICKETS.md`.
