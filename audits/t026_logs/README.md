# T-026 Benchmark & Test Methodology + Full Results (`Qwen4-35B-A3B` v5)

Verified across **all 7 OctaQuanta `v5` variants** (`e8p12`, `fast_mix`, `mix`, `qtip25`, `qtip30`, `ultra_lite`, `ultra`) with **zero skipped variants**, **zero manual `STRATA_*` / `ODCE8_*` environment variables**, and **zero personal paths**.

## 1. Environment & Builds

- **Hardware:** 2× AMD Radeon RX 9070 XT (`gfx1201`, 16 GB VRAM each), Windows 11, 64 GB host RAM
- **Runtime:** ROCm/HIP (`TORCH_BLAS_PREFER_HIPBLASLT=1` enabled for RDNA4 WMMA)
- **Fat binaries:** 9-arch AMD builds covering `gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1151;gfx1200;gfx1201`
  - `Strata-odce8`: `build-q4lite-hip-rdna234` (`Tests A–N ALL PASS`, `Test K cpu_vs_gpu = 0.000000e+00` all 5 codecs)
  - `octaquanta-llama.cpp`: `build-hip-win-rdna234` (`scratch_ops=0` on `gfx1030`, `gfx1100`, `gfx1201`; 10 valid Flash Attention KV pairs compiled and verified)

## 2. T-026 Engine Fixes Verified

1. **Windows WDDM VRAM cliff fix (`Strata-odce8/engine/src/q4lite/q4_main.cpp`):**
   - Automatically adds Windows WDDM VRAM headroom (`min(1920 MiB, 12% of VRAM)`, overridable with `--vram-reserve` or `STRATA_WIN_WDDM_RESERVE_MB=0`) and defaults Windows 16 GB MTP prefill chunk to `512`.
   - Eliminates the ~13.8 GiB WDDM dense-trunk eviction cliff that previously collapsed `fast_mix`, `mix`, and `qtip25` with MTP from `~100–190 t/s` down to `2 t/s`.
   - Keeps Linux (`#ifndef _WIN32`) behavior completely unchanged.
2. **16K Auto-`k8v4` KV (`Strata-odce8/engine/src/q4lite/q4_main.cpp`):**
   - Automatically selects `--kv k8v4` (8-bit K + rotated 4-bit V) at `--max-ctx >= 16384` on `<= 18 GiB` GPUs when `--kv` is not explicitly set.
3. **Cross-vendor safety guards (`Strata-odce8/engine/src/q4lite/q4_engine.cu`):**
   - Guarded `specmoeoff` and Blackwell `bw_verify_moe` blocks with `!m_->odce8_rht &&` so ODCE8 models never run FWHT-128 `I.xr` on the wrong buffer.
4. **Vectorized 128-bit (`uint4`) LUT loads (`q4_moe.cu`, `odce8.cu`):**
   - Replaced scalar `e8p12_tab` and `qtip_lut` shared-memory loops with `alignas(16)` / `__align__(16)` `uint4` loads/stores.
   - Capped CUDA `row_dot` superblock unroll to `2` for `C >= 11` to avoid register bloat on NVIDIA/Blackwell.
5. **All normal Flash Attention KV pairs (`octaquanta-llama.cpp`):**
   - Compiled and verified all 10 valid FA KV pairs: `f16`, `bf16`, `q8_0`, `q8_0-q4_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `f16-q8_0`, `q8_0-f16`. (`f8_e4m3` is not a supported `llama-bench` CLI KV type.)

## 3. Exact Benchmark & Test Methodology

Reproducible script: [`benchmarks/bench_t026_all7_fa_kv.py`](../../benchmarks/bench_t026_all7_fa_kv.py)

1. **Strata-odce8 Regular 8K KV Sweep (`--max-ctx 8192`, zero manual `--vram-reserve` / `--max-tokens`):**
   - Plain baseline (`k8v4`, no MTP): `pp512` + `tg128`
   - MTP (`--spec 2` for `e8p12..qtip30`, `--spec 3` for `ultra_lite`/`ultra`): all 5 KV formats (`fp16`, `int8`, `fp8`, `k8v4`, `q4_0`)
   - 3K (`3,218` tokens) and 8K (`7,135` tokens) 5-needle memos run on `int8`, `k8v4`, and `q4_0`
2. **Strata-odce8 Usable 16K Real-Context Test (`--max-ctx 16384`):**
   - Runs `AUTO` (no `--kv`, confirms auto-`k8v4` on `<= 18 GiB` GPUs), explicit `q4_0`, and explicit `int8`
   - Reads the full **`14,855`-token memo** and generates 256 tokens greedily (`temp=0`)
3. **`octaquanta-llama.cpp` Flash Attention Benchmarks (`-fa 1`):**
   - Regular: `llama-bench -p 512,4096 -n 128 -fa 1 -r 3` for `f16`, `q8_0`, `q8_0-q4_0`, `q4_0`
   - Long context: `llama-bench -p 8192,16384 -n 128 -fa 1 -r 2` for `q8_0` and `q4_0`
   - Extra FA smoke (`fast_mix`): `bf16`, `q5_0`, `q5_1`, `q4_1`, `f16-q8_0`, `q8_0-f16`
4. **WikiText-2 Perplexity (Exact `60×512`):**
   - `llama-perplexity -c 512 --chunks 60 -fa 1 -ctk <k> -ctv <v> -ngl 99` across `q8_0`, `q8_0-q4_0`, and `q4_0`
   - Baseline: Official `Qwen4-35B-A3B-FP8` (`60.2 GB`, WT2 PPL `7.2061`)
5. **Buried-Needle Retrieval Checks (`temp=0`, 0 echo, 0 repetition loops):**
   - **3K memo (`3,218` tokens, `-c 4096`):** `HELIOS-742`, `83.5`, `4096 KB`, `17.5 ms`, `NOVA-9183`
   - **8K memo (`7,135` tokens, `-c 8192`):** `ORION-881`, `79.2`, `8192 KB`, `14.2 ms`, `VORTEX-4041`
   - **16K memo (`14,855` tokens, `-c 16384`):** `ATLAS-519`, `86.4`, `16384 KB`, `22.8 ms`, `QUASAR-7729`
   - Needles placed at **10%, 30%, 50%, 75%, and 93%** depth inside uniform telemetry filler. Every model must return all `5/5` exact values without echoing `Section 1` or triggering any 4/6/8-gram repetition loop (`>= 5` repeats).

## 4. Visual Charts

![Quality vs Size](../../assets/benchmarks/bench_quality_vs_size.png)
![Strata Speed](../../assets/benchmarks/bench_strata_speed.png)
![llama.cpp Speed](../../assets/benchmarks/bench_llamacpp_speed.png)
![Usable 8K and 16K Context](../../assets/benchmarks/bench_context_8k_16k.png)

## 5. Results Summary

### Regular Benchmarks (8K ctx / `llama-bench -fa 1`)

| Variant | Strata Plain `k8v4` (`pp512 / tg128`) | Strata MTP `fp16 / int8 / fp8 / k8v4 / q4_0` (`tg128`) | `llama.cpp` `q8_0` (`pp4096 / tg128`) | `llama.cpp` `q4_0` (`pp4096 / tg128`) | WT2 PPL (`q8_0 / q8v4 / q4_0`) | 3K Needles |
|---|---:|---:|---:|---:|---:|---:|
| **e8p12** (1×) | 2,971 / 104.0 | 191.2 / 192.0 / 193.4 / 190.3 / 188.4 | 2,492 / 102.8 | 2,492 / 102.1 | 7.4832 / 7.4830 / 7.4808 | 5/5 / 5/5 |
| **fast_mix** (1×) | 2,873 / 100.1 | 142.7 / 171.1 / 134.3 / 168.3 / 190.0 | 2,430 / 102.5 | 2,440 / 102.4 | 7.4015 / 7.3622 / 7.3663 | 5/5 / 5/5 |
| **mix** (1×) | 2,714 / 98.0 | 114.4 / 132.2 / 128.1 / 137.4 / 139.9 | 2,359 / 96.8 | 2,364 / 96.5 | 7.3213 / 7.3119 / 7.3243 | 5/5 / 5/5 |
| **qtip25** (1×) | 2,573 / 94.0 | 87.5 / 106.2 / 153.2 / 137.1 / 130.6 | 2,380 / 94.6 | 2,376 / 94.8 | 7.2809 / 7.2963 / 7.3055 | 5/5 / 5/5 |
| **qtip30** (S:1×/L:2×) | 139 / 41.4 | 35.5 / 26.9 / 25.7 / 33.2 / 29.7 | 3,229 / 74.6 | 3,244 / 74.1 | 7.1906 / 7.1815 / 7.1996 | 5/5 / 5/5 |
| **ultra_lite** (2×, sp3) | 2,445 / 76.1 | 113.8 / 125.9 / 109.7 / 184.5 / 121.1 | 3,270 / 84.1 | 3,275 / 83.6 | 7.2301 / 7.2256 / 7.2334 | 5/5 / 5/5 |
| **ultra** (2×, sp3) | 2,638 / 90.3 | 184.1 / 171.9 / 183.7 / 188.0 / 66.9* | 3,297 / 83.1 | 3,366 / 84.4 | 7.1689 / 7.1945 / 7.1876 | 5/5 / 5/5 |

*\*Short 128-tok `ultra` `q4_0` chat read `66.9` t/s, while its real 7.1K and 14.8K memo decode ran at `132.9` and `130.9` t/s.*

### Usable 8K (`7,135`-tok) & 16K (`14,855`-tok) Real-Context Benchmarks

| Variant | Strata 8K `k8v4` (`exp` \| `pp / tg` \| needles) | Strata 16K `AUTO=k8v4` (`exp` \| `pp / tg` \| needles) | Strata 16K `q4_0` (`exp` \| `pp / tg` \| needles) | `llama.cpp` 8K `q4_0` (`pp8192` \| 7K `tg` \| needles) | `llama.cpp` 16K `q4_0` (`pp16384` \| 14K `tg` \| needles) |
|---|---:|---:|---:|---:|---:|
| **e8p12** | 10240/10240 \| 2,179 / 174.1 \| 5/5 | 10240/10240 \| 2,081 / 161.7 \| 5/5 | 10240/10240 \| 2,072 / 174.9 \| 5/5 | 2,483 \| 92.4 \| 5/5 | 2,409 \| 88.6 \| 5/5 |
| **fast_mix** | 10237/10240 \| 2,101 / 152.8 \| 5/5 | 10136/10240 \| 1,202 / 150.5 \| 5/5 | 10179/10240 \| 1,430 / 156.3 \| 5/5 | 2,427 \| 91.8 \| 5/5 | 2,363 \| 86.1 \| 5/5 |
| **mix** | 10237/10240 \| 2,020 / 154.2 \| 5/5 | 10142/10240 \| 1,168 / 141.0 \| 5/5 | 10183/10240 \| 1,384 / 112.7 \| 5/5 | 2,362 \| 88.1 \| 5/5 | 2,294 \| 83.6 \| 5/5 |
| **qtip25** | 10080/10240 \| 752 / 120.7 \| 5/5 | 9995/10240 \| 581 / 103.8 \| 5/5 | 10032/10240 \| 638 / 112.5 \| 5/5 | 2,369 \| 87.6 \| 5/5 | 2,304 \| 83.9 \| 5/5 |
| **qtip30** | 8774/10240 \| 60.5 / 44.2 \| 5/5 | 8701/10240 \| 58.8 / 44.9 \| 5/5 | 8732/10240 \| 61.1 / 45.0 \| 5/5 | 3,334 \| 68.7 \| 5/5 | 3,314 \| 63.1 \| 5/5 |
| **ultra_lite** | 6144/6144 \| 1,455 / 130.2 \| 5/5 | 6144/6144 \| 1,423 / 123.0 \| 5/5 | 6144/6144 \| 1,422 / 126.8 \| 5/5 | 3,371 \| 70.6 \| 5/5 | 3,342 \| 70.9 \| 5/5 |
| **ultra** | 6144/6144 \| 1,452 / 135.5 \| 5/5 | 6144/6144 \| 1,431 / 133.6 \| 5/5 | 6144/6144 \| 1,417 / 130.9 \| 5/5 | 3,408 \| 75.9 \| 5/5 | 3,434 \| 72.5 \| 5/5 |

### Raw Logs & Audit JSON (`PERSONAL_PATH_HITS=0`)

- [`../t026_tuning_fa_kv4_all7.json`](../t026_tuning_fa_kv4_all7.json) — complete structured results JSON
- [`t026_all7_bench.log`](t026_all7_bench.log) — full all-7 benchmark console output
- [`t026_fast_mix_wddm_probe.log`](t026_fast_mix_wddm_probe.log) — WDDM headroom & 16K auto-`k8v4` verification probe
- [`t026_llama_bf16_smoke.log`](t026_llama_bf16_smoke.log) — `llama-bench -fa 1 -ctk bf16 -ctv bf16` smoke check (`1,909 / 97.2`)
- [`t026_odce8_isa_verify.log`](t026_odce8_isa_verify.log) — `odce8.cu` ISA verification (`scratch_ops=0` on `gfx1030`, `gfx1100`, `gfx1201`)
- [`t026_strata_rdna234_build.log`](t026_strata_rdna234_build.log) — 9-arch fat `Strata-odce8` build summary
- [`t026_strata_rdna234_tests.log`](t026_strata_rdna234_tests.log) — `q4_odce8_gpu_test` (`Tests A–N ALL PASS`), `q4_specmoeoff_cpu_test`, `q4_mtp_q4math_test`, and fat-binary `fast_mix` 16K auto-`k8v4` smoke
- [`t026_hc_parity_fix.log`](t026_hc_parity_fix.log) — `hc_read_fused_fn` MTP parity fix verification (**`14/14` / `2/2 IDENTICAL`, `rc=0`** on `fast_mix` across `fp16`/`int8`/`k8v4`/`q4_0` and on `e8p12`/`mix`/`qtip25` at `k8v4` with `STRATA_ODCE8_ACT_Q8=1` ON, plus 9-arch fat-binary confirmation)
