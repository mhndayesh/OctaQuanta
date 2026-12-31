# T-031 — `Muse-Glimmer-1.5-30B` Full OctaQuanta (ODCE8) Option C Report

**Source model:** `meta-models/Muse-Glimmer-1.5-30B` (27.85B Dense text LM + ~1.8B ViT-G/14 vision encoder, 52 layers, `H=6656`, `I=19968`, 32/2×128 16:1 GQA, untied `202048×6656` embed/lm_head)
**Hardware:** 2× AMD Radeon RX 9070 XT (16 GB GDDR6, `gfx1201`, Windows 11, ROCm)
**Engines:**
- `octaquanta-llama.cpp` (`GGUF v3`, Flash Attention, RDNA4 WMMA, `blk == 256` GPU RHT fix)
- `Strata-odce8 v2` (`.strata v2`, RDNA4 Dense WMMA, vectorized GQA decode/prefill, fused Dense FFN `inv_rht -> SwiGLU -> fwd_rht -> Q8`, HIP Graphs)
**Calibration:** `--calib-seqs 64 --calib-len 512 --qep-alpha 0.75 --alt-rounds 2 --cd-sweeps 2 --format both --embed-type q8_0`
**Zero regression:** ZERO Qwen4 `v1.1` MoE files touched in `Strata-odce8`.

---

## 1. File Sizes, WikiText-2 `60×512` PPL, Exact KLD & Top-1 Agreement vs BF16

*(Decimal **GB** shown first to match Unsloth's published docs; binary **GiB** in parentheses. Our KLD/Top-1 runs use open **WikiText-2 `60×512`** via `llama-perplexity --kl-divergence` against locally converted official BF16 reference logits.)*

| Variant | Codec | GGUF Size | `.strata` Size | WikiText-2 `60×512` PPL | Mean KLD vs BF16 | Median KLD | Top-1 (`Same top p`) | PPL Corr vs BF16 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Meta Official BF16** | BF16 | `55.73 GB` (`51.90 GiB`) | — | **`6.6908 ± 0.1397`** | `0.0000` *(base)* | `0.0000` | `100.000%` | `100.00%` |
| **`muse15_s4k`** | `S4_K` (4-bit) | **`16.14 GB`** (`15.04 GiB`) | `16.02 GB` (`14.92 GiB`) | **`6.7648 ± 0.1411`** | **`0.027295 ± 0.000775`** | `0.007567` | **`93.614%`** | **`99.35%`** |
| **`muse15_qtip30`** | `QTIP-3.0` | **`13.02 GB`** (`12.13 GiB`) | `12.90 GB` (`12.02 GiB`) | **`6.9349 ± 0.1447`** | **`0.063781 ± 0.001676`** | `0.018863` | **`90.693%`** | **`98.48%`** |
| **`muse15_qtip_mix`** | `2.5/3.0 Mix` | **`12.29 GB`** (`11.45 GiB`) | `12.17 GB` (`11.33 GiB`) | **`7.0264 ± 0.1466`** | **`0.085887 ± 0.002013`** | `0.026158` | **`88.980%`** | **`97.86%`** |
| **`muse15_qtip25`** | `QTIP-2.5` | **`11.46 GB`** (`10.67 GiB`) | `11.34 GB` (`10.56 GiB`) | **`7.2371 ± 0.1515`** | **`0.124117 ± 0.002728`** | `0.039359` | **`86.993%`** | **`97.03%`** |
| **`muse15_e8p12`** | `E8P12` (2-bit) | **`9.90 GB`** (`9.22 GiB`) | `9.78 GB` (`9.11 GiB`) | **`8.0604 ± 0.1691`** | **`0.270531 ± 0.004793`** | `0.096346` | **`80.229%`** | **`93.17%`** |
| `mmproj-F16` | F16 ViT-G/14 | `3.59 GB` (`3.34 GiB`) | — | — | — | — | — | — |

### Reference Context — Unsloth Published Docs (`unsloth.ai/docs/models/muse-glimmer`)
*(Note: Unsloth's KLD uses their private internal multi-domain dataset and did not publish WikiText-2 PPL. Listed here for size & scale context only.)*

| Unsloth / Meta Variant | File Size (decimal GB) | Published Quality Metric |
| --- | :---: | --- |
| `Q8_0` | `29.61 GB` | KLD `0.0054` / `98.60%` top-1 |
| `Meta INT4-Q4_K` / `UD-Q4_K_XL` | `15.69 GB` | `-2.0%` avg acc vs BF16 / `99.90%` match to INT4 QAT |
| `UD-IQ4_XS` (from BF16) | `15.68 GB` | KLD `0.0312` / `94.86%` top-1 |
| `UD-Q3_K_XL` | `14.12 GB` | KLD `0.0454` / `93.35%` top-1 |
| `UD-IQ2_XS` | `11.51 GB` | KLD `0.0835` / `90.41%` top-1 |
| `UD-IQ2_XXS` | `10.74 GB` | KLD `0.1085` / `88.87%` top-1 |

*(All 5 OctaQuanta variants quantize directly from BF16 without QAT/QAD. `muse15_e8p12` at `9.90 GB` is `0.84 GB` smaller than Unsloth's smallest `UD-IQ2_XXS`, and `muse15_s4k` stays within `+0.074` PPL of full BF16!)*

---

## 2. Uncontended 1-GPU Benchmarks (`HIP_VISIBLE_DEVICES=0`, 1× RX 9070 XT 16 GB)

### A. `octaquanta-llama.cpp` (`-ngl 99 -fa 1 -ot "token_embd.weight=CPU"`)

| Variant | `pp512` | `pp1024` | `pp2048` | `tg128` | `8K q8kv pp512` | `8K q8kv tg64` | Peak Ded / Shared (std) | Peak Ded / Shared (8K) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`e8p12`** | **`475.16`** | **`473.01`** | **`471.25`** | **`42.19`** | **`459.13`** | **`40.00`** | `9.46 / 0.30 GB` | `9.33 / 0.18 GB` |
| **`qtip25`** | `388.64` | `387.15` | `385.79` | `23.03` | `378.73` | `22.29` | `10.92 / 0.30 GB` | `10.79 / 0.18 GB` |
| **`qtip_mix`** | `391.02` | `389.36` | `388.41` | `21.52` | `379.94` | `20.94` | `11.70 / 0.30 GB` | `11.56 / 0.18 GB` |
| **`qtip30`** | `391.62` | `389.91` | `388.85` | `20.24` | `380.25` | `19.74` | `12.37 / 0.30 GB` | `12.23 / 0.18 GB` |
| **`s4k`** | `416.41` | `415.14` | `413.62` | **`36.57`** | `404.68` | **`34.71`** | `15.28 / 0.30 GB` | `15.15 / 0.18 GB` |

- `s4k` all-on-GPU (without `-ot "token_embd.weight=CPU"`): `pp512 = 416.57 tok/s`, `tg64 = 36.60 tok/s`, Peak Ded `15.12 GB` / Shared `0.18 GB` (adapter max).

### B. `Strata-odce8 v2` (`--embed-host on`, `AFTER` Speed Enhancements vs `BEFORE`)

| Variant | `pp512` (Before → After) | `pp2048` (Before → After) | `tg128` (Before → After) | `int8 KV pp512 / tg64` | Peak Ded / Shared | `graph=on/off` 64-tok |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`e8p12`** | `325.20 →` **`348.17`** (`+7.1%`) | `282.96 →` **`289.63`** (`+2.4%`) | `34.19 →` **`34.37`** | `345.96 / 34.23` | `8.93 / 0.18 GB` | **MATCH (`True`)** |
| **`qtip25`** | `290.85 →` **`291.94`** | `254.15 →` **`257.29`** (`+1.2%`) | `21.63 →` **`21.74`** | `289.95 / 21.62` | `10.39 / 0.18 GB` | **MATCH (`True`)** |
| **`qtip_mix`** | `301.51 →` **`304.92`** (`+1.1%`) | `261.16 →` **`266.52`** (`+2.1%`) | `21.20 →` **`21.23`** | `302.40 / 21.24` | `11.17 / 0.18 GB` | **MATCH (`True`)** |
| **`qtip30`** | `308.63 →` **`313.16`** (`+1.5%`) | `266.91 →` **`272.55`** (`+2.1%`) | `20.90 →` **`20.97`** | `309.78 / 20.92` | `11.85 / 0.18 GB` | **MATCH (`True`)** |
| **`s4k`** | `328.84 →` **`331.23`** (`+0.7%`) | `280.26 →` **`286.53`** (`+2.2%`) | `30.57 →` **`30.80`** (`+0.8%`) | `329.79 / 30.82` | `14.76 / 0.29 GB` | **MATCH (`True`)** |

- **RDNA4 Dense WMMA Speedup (`Strata-odce8 v2`, `WMMA=1` vs `WMMA=0`):**
  - `qtip30`: `133.49 → 313.16 tok/s` (**`2.35×`**)
  - `s4k`: `136.08 → 331.23 tok/s` (**`2.43×`**)

---

## 3. Uncontended 2-GPU Benchmarks (`2× RX 9070 XT`, `octaquanta-llama.cpp -sm layer -ts 1/1`)

*(Note: Fixed `-ts 1,1` → `-ts 1/1` in `bench_t031_muse15.py` so `llama-bench` actually splits layers 50/50 across both GPUs — all weights including `token_embd` fit cleanly with zero spill!)*

| Variant | `pp512` | `pp2048` (vs 1-GPU) | `tg128` | `8K q8kv pp512 / tg64` | `16K q8kv pp512 / tg64` | Max Per-GPU Ded / Shared |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`e8p12`** | `477.34` | **`722.49`** (**`1.53×`**) | `33.71` | `461.29 / 30.12` | `456.40 / 29.71` | `9.26 / 0.32 GB` |
| **`qtip25`** | `390.63` | **`593.01`** (**`1.54×`**) | `19.29` | `380.66 / 18.65` | `374.87 / 18.44` | `9.96 / 0.32 GB` |
| **`qtip_mix`** | `393.15` | **`596.64`** (**`1.54×`**) | `18.38` | `382.24 / 17.84` | `376.57 / 17.65` | `10.33 / 0.32 GB` |
| **`qtip30`** | `394.27` | **`597.66`** (**`1.54×`**) | `17.83` | `382.66 / 17.12` | `378.06 / 17.24` | `10.65 / 0.32 GB` |
| **`s4k`** | `418.59` | **`633.81`** (**`1.53×`**) | `30.35` | `407.13 / 27.82` | `402.26 / 28.12` | `12.05 / 0.32 GB` |

---

## 4. Quality, Needle Retrieval & Qwen4 `v1.1` MoE Zero-Regression

- **All 5 variants passed `20 / 20` quality checks (`failures=0`, `rc=0`):**
  - `octaquanta-llama.cpp`: `memo_3k` (`5/5 PASS`), `memo_8k` (`5/5 PASS`), `coding` (`merge_intervals`, `PASS`) on all 5 variants (`--reasoning-effort low -n 512`, `q8_0` KV).
  - `Strata-odce8 v2`: `memo_3k` (`5/5 PASS`, `loop=False`) verified on all 5 variants **both before and after** Dense FFN fusion (`int8` KV).
- **Qwen4 `v1.1` MoE Zero-Regression:** `qwen4_v5_e8p12.strata` + PLE + MTP (`spec K=2`): **PASS (`rc=0`, `1/1 prompts IDENTICAL`)** — plain `101.24 tok/s`, spec `K=2` **`200.44 tok/s` (`x1.98`)**, `2.95 tokens/round`, acceptance `step1 0.977`, `step2 1.000`.

---

## 5. Optimization Audit Summary (Kept Wins vs Reverted Regressions)

### Kept (Verified Wins, `0` ISA Spills Across `gfx1030`/`gfx1100`/`gfx1201`)
1. **`octaquanta-llama.cpp` `blk == 256` RHT GPU fix (`ggml/src/ggml-cuda/ggml-cuda.cu`):** Stopped `417` CPU↔GPU graph splits per token. `qtip30`: `106 → 391.6 tok/s` `pp512`, `5.11 → 20.24 tok/s` `tg128`; `s4k`: **`416.4 tok/s` `pp512`, `36.57 tok/s` `tg128` (`537 GB/s`, 99% of RX 9070 XT peak!)**.
2. **`Strata-odce8 v2` vectorized `k_v2_gqa_decode_t<KV_FMT>` + hoisted ring slot (`v2_engine.cu`):** Cut `ctx=2048` attention overhead by **`2.4×`** (`qtip30` `ctx=2048` decode jumped `14.97 → 18.61 tok/s`, **`+24.3%`**).
3. **`Strata-odce8 v2` vectorized `k_v2_gqa_prefill_shared_kv` + dead-code RHT removal (`v2_engine.cu`):** `e8p12` `pp512` `325.20 → 337.02 tok/s` (`+3.6%`).
4. **`Strata-odce8 v2` fused Dense `k_odce8_v2_dense_act_rht_q8` (`q4_odce8_dense.{hpp,cu}`, `v2_engine.cu`):** Eliminated 156 kernel launches/tok + ~8.5 GB FP32 traffic per `pp512`; `64/64` bit-identical & `5/5` needles on all 5 variants.
5. **`Strata-odce8 v2` `E8P12` `kNT=2` WMMA default on `gfx1201` (`q4_odce8_dense.cu`):** Lifted `e8p12` `pp512` `339.34 → 348.17 tok/s` (**`+7.1%` total** vs baseline); kept `kNT=4` for `S4_K`.
6. **`Strata-odce8 v2` `d_s4k_unpack8_s8` SWAR + `sudot4` + `RB=1` default for non-`QTIP-3.0` (`q4_odce8_dense.cu`):** Eliminated `xs` load and improved `S4_K` decode (`28.5 → 30.8 tok/s`).
7. **`OctaQuanta` `_gptq_u_from_h_inv` memory fix (`export_odce8_qwen4_gguf.py`):** Removed wasted `Hs.clone()`, CPU-staged `Hs_out` on `>=12288^2`, and inverted `L` in-place so all 5 variants fit cleanly inside Display GPU 1's `<= 15.8 GB` total cap.

### Reverted (Caught by A/B Testing)
- `QTIP-3.0` 32 KiB global `pair_lut[16384]` (both engines): thrashed RDNA4 L0 vector cache (`-37%` decode: `20.36 → 12.91` / `19.53 → 12.48 tok/s`). Reverted to 256-byte LDS LUT.
- `octaquanta-llama.cpp` `NT=4` WMMA (`odce8.cu`): regressed `pp512` (`s4k`: `417 → 136 tok/s`). Reverted `odce8.cu` completely.
- `Strata-odce8 v2` `STRATA_V2_LMHEAD_Q8=1`: no-op (`12.48` vs `12.45 tok/s`). Removed.

---

## 6. Round 2 — LDS-Tiled `32×128` WMMA, Coalesced Decode & Persistent AutoTune Cache

### What Changed (ZERO Qwen4 `v1.1` MoE Edits in Either Engine)
1. **`32×128` / `32×64` LDS-Tiled Coalesced RDNA4/RDNA3 INT8 WMMA Prefill** (`Strata-odce8/engine/src/q4lite/q4_odce8_dense.cu`, `octaquanta-llama.cpp/ggml/src/ggml-cuda/odce8.cu`):
   - Eliminated 16× strided global `W` and `x_q` loads and cut weight reads/dequantizations by **4×** (`128` tokens/block vs `32`).
   - Bank-conflict-free LDS layout (`s_w[4][32][72]` + `s_xq[128][72]`, `0` ISA spills on `gfx1201`), 128-bit `uint4` coalesced `x_q` loads in `llama.cpp` (8-byte `uint2` in `Strata` to match `sizeof(Q8Blk) == 72`).
   - `QTIP-2.5` & `QTIP-3.0` prefill use the tiny `256 B` LDS `s_qlut` (`prefill_pairlut=0`) for **3× higher CU occupancy** (`3.11–3.21 ms`, `42.4–43.8 TFLOPS` on `[6656×19968, N=512]`, nearly **2× faster** than `6.3 ms`).
2. **Persistent Grid-Stride Decode GEMV + `16 KiB` LDS Pair-LUT** (`QTIP-2.5` / `QTIP-Mix` / `QTIP-3.0`):
   - Eliminated L0 vector-cache thrashing for `QTIP-2.5` (`16 KiB` LDS `s_p25` loaded once per block, `b=256 = 8 × WGP count` on 32-WGP `gfx1201`), lifting **`qtip25` decode `+15.4%`** (`23.03 → 26.58 tok/s`), **`qtip_mix` `+16.8%`** (`21.52 → 25.13 tok/s`), and **`qtip30` `+17.2%`** (`20.24 → 23.73 tok/s`) in `octaquanta-llama.cpp`.
   - Kept full-occupancy direct decode for `E8P12` (`42.42 tok/s`) and `S4_K` (`36.66 tok/s`) where it measurably beat persistent grid-stride.
3. **Hardware Auto-Detection & Persistent Disk AutoTune Cache** (`%LOCALAPPDATA%\OctaQuanta\cache` on Windows, `$XDG_CACHE_HOME/octaquanta` on Linux/macOS; override with `OCTAQUANTA_CACHE_DIR`):
   - Automatically detects GPU arch + WGP/CU count on first run, micro-benchmarks decode & prefill configs, saves `.cfg` profiles, and reloads in `< 1 ms` on subsequent runs (`STRATA_V2_AUTOTUNE=0|auto|force`, `ODCE8_AUTOTUNE=0|auto|force`).
   - Verified `ODCE8_GRAPH_STATS=1`: **`incompat=0, replays=259`** across all 5 variants in `octaquanta-llama.cpp`; **`5/5 graph_parity_64: True`** in `Strata-odce8 v2`.

### A. `octaquanta-llama.cpp` — Round 2 `BEFORE → AFTER` (1-GPU RX 9070 XT)

| Variant | `pp512` (R1 → R2) | `pp2048` (R1 → R2) | `tg128` (R1 → R2) | Full-GPU `pp512 / tg128` | `8K q8kv pp512 / tg64` |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`e8p12`** | `475.16 →` **`866.96 (+82.5%)`** | `471.25 →` **`859.52 (+82.4%)`** | `42.19 →` **`42.24`** | `868.65 / 42.42` | `820.68 / 40.30` |
| **`qtip25`** | `388.64 →` **`776.09 (+99.7%)`** | `385.79 →` **`771.93 (+100.1%)`** | `23.03 →` **`26.58 (+15.4%)`** | `777.06 / 26.50` | `740.82 / 25.79` |
| **`qtip_mix`** | `391.02 →` **`775.33 (+98.3%)`** | `388.41 →` **`770.47 (+98.4%)`** | `21.52 →` **`24.91 (+15.8%)`** | `777.03 / 25.13` | `739.91 / 24.35` |
| **`qtip30`** | `391.62 →` **`775.72 (+98.1%)`** | `388.85 →` **`769.83 (+98.0%)`** | `20.24 →` **`23.60 (+16.6%)`** | `776.51 / 23.73` | `739.35 / 23.03` |
| **`s4k`** | `416.41 →` **`897.19 (+115.5%)`** | `413.62 →` **`891.11 (+115.4%)`** | `36.57 →` **`36.66`** | — | `848.40 / 34.94` |

### B. `octaquanta-llama.cpp` — Round 2 `BEFORE → AFTER` (2-GPU `-sm layer -ts 1/1`)

| Variant | `pp512` (R1 → R2) | `pp2048` (R1 → R2) | `tg128` (R1 → R2) | `16K q8kv pp512 / tg64` |
| --- | :---: | :---: | :---: | :---: |
| **`e8p12`** | `477.34 →` **`877.59 (+83.8%)`** | `722.49 →` **`1301.51 (+80.1%)`** | `33.71 →` **`33.85`** | `808.72 / 31.40` |
| **`qtip25`** | `390.63 →` **`785.87 (+101.2%)`** | `593.01 →` **`1170.02 (+97.3%)`** | `19.29 →` **`21.64 (+12.2%)`** | `728.39 / 20.74` |
| **`qtip_mix`** | `393.15 →` **`784.69 (+99.6%)`** | `596.64 →` **`1169.69 (+96.0%)`** | `18.38 →` **`21.70 (+18.1%)`** | `729.62 / 20.28` |
| **`qtip30`** | `394.27 →` **`784.27 (+98.9%)`** | `597.66 →` **`1166.62 (+95.2%)`** | `17.83 →` **`21.07 (+18.2%)`** | `727.62 / 19.89` |
| **`s4k`** | `418.59 →` **`906.69 (+116.6%)`** | `633.81 →` **`1344.24 (+112.1%)`** | `30.35 →` **`30.41`** | `830.08 / 28.21` |

### C. `Strata-odce8 v2` — Round 2 `BEFORE → AFTER` (1-GPU RX 9070 XT)

| Variant | `pp512` (R1 → R2) | `pp2048` (R1 → R2) | `tg128` (R1 → R2) | `int8 KV pp512 / tg64` | `graph=on/off` |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`e8p12`** | `348.17 →` **`660.45 (+89.7%)`** | `289.63 →` **`490.28 (+69.3%)`** | `34.37 →` **`34.51`** | `654.48 / 34.87` | **PASS** |
| **`qtip25`** | `291.94 →` **`545.18 (+86.7%)`** | `257.29 →` **`429.99 (+67.1%)`** | `21.74 →` **`21.71`** *(`23.61` w/ `persist_rb2`)* | `540.72 / 21.81` | **PASS** |
| **`qtip_mix`** | `304.92 →` **`619.32 (+103.1%)`** | `266.52 →` **`463.63 (+73.9%)`** | `21.23 →` **`21.71 (+2.3%)`** | `613.49 / 21.88` | **PASS** |
| **`qtip30`** | `313.16 →` **`601.02 (+91.9%)`** *(cold `617.61`)* | `272.55 →` **`463.16 (+69.9%)`** | `20.97 →` **`21.52 (+2.6%)`** | `610.85 / 21.43` | **PASS** |
| **`s4k`** | `331.23 →` **`642.97 (+94.1%)`** | `286.53 →` **`476.94 (+66.5%)`** | `30.80 →` **`30.32`** | `636.76 / 30.78` | **PASS** |

### D. Round 2 Accuracy & Zero-Regression Checks
- **WikiText-2 `60×512` PPL Sanity (`llama-perplexity`):**
  - `muse15_e8p12`: **`8.0623 ± 0.16914`** *(R1: `8.0604 ± 0.1691` — identical within rounding)*
  - `muse15_qtip30`: **`6.9357 ± 0.14473`** *(R1: `6.9349 ± 0.1447` — identical within rounding)*
- **Qwen4 `v1.1` MoE Zero-Regression (`qwen4_v5_e8p12.strata` + PLE + MTP `spec K=2`):**
  - **`1 / 1 prompts IDENTICAL`** | plain **`106.85 tok/s`**, `verify 12.5 ms/round, mtp 2.0 ms/round`.
  - Zero Qwen4 `v1.1` MoE files touched in `Strata-odce8`; zero `k_odce8_t2_moe_*` kernels touched in `octaquanta-llama.cpp`.


---

## Round 3 + Round 4: Meta `INT4-Q4_K` Dissection, Large-Tile WMMA, Dense FFN Fusion & Lightweight `Q4_K` Embed/LM Head

### 1. Meta Official `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` Dissection
Binary & `ODCE8_PROFILE` analysis of Meta's official INT4 QAT release (`14.60 GiB` / `15.69 GB`) vs OctaQuanta Round 2 revealed:
- **Core 312 transformer matrices (`q`, `o`, `attn_gate`, `ffn_gate/up/down`):**
  - Meta `Q4_K` (4.50 bpw): **`13.09 GiB`** (`PPL = 6.8444 ± 0.14289`).
  - OctaQuanta `S4_K` (4.19 bpw): **`12.18 GiB`** — **already `0.91 GiB` smaller AND `-0.080` better PPL (`6.7648`)**.
- **Size & `lm_head` overhead in Round 2 OctaQuanta GGUFs:**
  - Meta stores `token_embd.weight` and `output.weight` (`lm_head`) in **`Q4_K`** (`756.5 MB` each = `1.41 GiB`, `lm_head = 1.26 ms/tok`), whereas OctaQuanta stored both in `Q8_0` (`1,428.9 MB` each = `2.66 GiB`, `lm_head = 2.94 ms/tok`).
  - **Fix (Round 4A):** Added `scripts/repack_gguf_embed_lmhead.py` (exact vectorized `Q4_K`/`Q6_K` packers) and updated `octaquanta/quantize_model.py` (`--embed-type q4_k`, `--lm-head-type`). Repacked all 5 Muse-Glimmer GGUFs directly from BF16 safetensors → **`-1.24 GiB` lighter on every variant** (all 5 now fit **100% in 16 GB VRAM** with zero `-ot` CPU offload!).
- **Prefill gap root causes (`INT4-Q4_K` `743.5 ms` vs Round 2 `s4k` `1,170.7 ms`):**
  1. `Q4_K` uses RDNA4 MMQ `128×128` tiling vs our Round 2 `32×128` (`2` C-tiles/warp). **Fix (Round 3):** Added `64×128` and `128×128` register-safe WMMA tiles + AutoTune cache **v2** (`schema=2`). AutoTune v2 selected `64×128` (`TILE=1`) in `octaquanta-llama.cpp` (`MUL_MAT[odce8_s4k](6656×19968)` `2.49 ms → 2.02 ms`, **`+26.0%` pp512**), and `32×128` (`TILE=0`) in `Strata-odce8 v2` (`2.87–3.19 ms`, `42.6–47.4 TFLOPS`).
  2. Unfused Dense FFN RHT in `octaquanta-llama.cpp` ran duplicate input RHTs + 3 separate `40.9 MB` intermediate RHTs + `GLU` (`72.1 ms`). **Fix (Round 3):** Added `ggml_odce8_rht_act_rht_split` and Dense fast path in `build_ffn` (0 MoE edits) → dropped to **`28.5 ms` (`-44 ms`)**, launches `2,510 → 2,094`, **100% identical greedy output** (`ODCE8_FUSED_DENSE_FFN=1` vs `0`).
  3. `Strata-odce8 v2` `k_v2_gqa_prefill_shared_kv` loaded 1 KV token per 2 barriers. **Fix (Round 3):** Added `BK=16` tiled KV loading (`16 KiB` LDS, `16×` fewer barriers) → **`pp2048` jumped `+17.7% to +19.8%` across variants**.
- **Critical Windows 16 GB WDDM setting:** Always use **`-ub 512`** (`-ub 1024` collapses `INT4-Q4_K` `pp2048` from `1,477.43 → 122.29 tok/s` due to the WDDM eviction cliff).

### 2. Final Head-to-Head: `octaquanta-llama.cpp` (Round 3+4) vs Meta Official `INT4-Q4_K`
*(RX 9070 XT 16 GB; 1-GPU FULL-VRAM, NO `-ot` CPU offload; 2-GPU `-sm layer -ts 1/1`; WikiText-2 `60×512`)*

| Variant | Size (GiB) | Δ vs Meta | WikiText-2 PPL | 1-GPU `pp512` | 1-GPU `pp2048` | 1-GPU `tg128` | 2-GPU `pp512` | 2-GPU `pp2048` | 2-GPU `tg128` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Meta Official `INT4-Q4_K`** | `14.60` | — | `6.8444 ± 0.14289` | `1,494.01` *(1,512.91 w/ `-ot`)* | `1,489.54` | `37.68` | `1,494.40` | `2,173.21` | `31.21` |
| **OctaQuanta `muse15_s4k` (e4l4)** | **`13.77`** | **`-0.83`** | **`6.7764 ± 0.14145`** | `1,127.80` | `1,115.40` | `37.22` | `1,130.22` | `1,674.87` | `28.21` |
| **OctaQuanta `muse15_qtip30` (e4l4)** | **`10.86`** | **`-3.74`** | `6.9520 ± 0.14520` | `911.10` | `902.16` | `23.69` | `899.94` | `1,355.75` | `20.52` |
| **OctaQuanta `muse15_qtip_mix` (e4l4)** | **`10.18`** | **`-4.42`** | `7.0435 ± 0.14714` | `940.66` | `931.35` | `24.77` | `943.42` | `1,403.01` | `21.95` |
| **OctaQuanta `muse15_qtip25` (e4l4)** | **`9.41`** | **`-5.19`** | `7.2505 ± 0.15183` | `989.67` | `980.50` | `26.17` | `996.88` | `1,471.53` | `21.62` |
| **OctaQuanta `muse15_e8p12` (e4l4)** | **`7.95`** | **`-6.65`** | `8.0740 ± 0.16941` | `1,024.26` | `1,014.25` | **`40.84`** | `994.66` | `1,504.84` | **`36.05`** |

*(Embed/lm_head A/B on `s4k`: `e4l6` `14.09 GiB` gave PPL `6.7592 ± 0.14093`, `tg128 = 36.46`; `e4l4` `13.77 GiB` won on size + decode speed while still beating Meta `INT4-Q4_K` by `-0.0680` PPL.)*

### 3. `Strata-odce8 v2` Round 3 (1-GPU RX 9070 XT, `BK=16` GQA Prefill + AutoTune v2)

| Variant | R2 `pp512` | R3 `pp512` | R2 `pp2048` | R3 `pp2048` (Gain) | R3 `tg128` (`pp512`) | `graph_parity_64` |
|---|---:|---:|---:|---:|---:|:---:|
| `muse15_e8p12` | `660.45` | **`698.14`** | `490.28` | **`587.28` (`+19.8%`)** | `27.59` | `True` |
| `muse15_qtip25` | `545.18` | **`580.51`** | `429.99` | **`506.24` (`+17.7%`)** | `21.09` | `True` |
| `muse15_qtip_mix` | `619.32` | **`658.78`** | `463.63` | **`548.32` (`+18.3%`)** | `20.92` | `True` |
| `muse15_qtip30` | `601.02` | `582.67` | `463.16` | **`505.58` (`+9.2%`)** | `20.78` | `True` |
| `muse15_s4k` | `642.97` | **`667.58`** | `476.94` | **`567.13` (`+18.9%`)** | `22.95` | `True` |

- **Zero-regression checks:** `q4_odce8_gpu_test.exe` **`ALL PASS`** (`max_diff = 4.77e-07` to `7.63e-06`); Qwen4 `v1.1` MoE (`qwen4_v5_e8p12.strata`) plain decode **`110.50 tok/s`**.
- **Commits:** Folded into the T-031 commits and local fast-forward merges across `OctaQuanta`, `Strata-odce8`, and `octaquanta-llama.cpp` (see Round 5 summary below).

---

## Round 5 — Zero-LDS Direct Decode, AutoTune v3 & `d_load_sb_and_unpack8` Fix

### 1. What Changed (ZERO Qwen4 `v1.1` MoE Edits)
- **`octaquanta-llama.cpp` (`odce8.cu`):**
  - Added ZERO-LDS, ZERO-`__syncthreads()`, ZERO-shuffle direct decode kernel `k_odce8_t2_mul_mat_vec_q8_nolut<TYPE, RB>` (`dmode=3/4`) with `__constant__ uint2 c_odce8_e8p12_tab_x2[256]`, `256 B` `__constant__ c_odce8_qtip_lut` (for `!UseLdsPairLut`), and no-double-load `S4_K`.
  - Vectorized `float4`/`uint32_t` `k_odce8_quant_x_i8_g64`.
  - Upgraded AutoTune cache to **v3** (`schema=3`, `llama_odce8_v3_*.cfg`, tuned at `tm=6656, tt=512`), fixing v2's slow `TILE=2` (`128×128`) choice on `E8P12` and `QTIP30`. Verified cache picks: `t47: 3,128,0,0,0,1`, `t48: 2,256,1,0,0,1`, `t49: 3,128,0,0,0,1`, `t50: 3,128,0,0,0,1`.
  - Reverted `kGChunk=2` (regressed LDS occupancy `4 → 3 WG/WGP`) and `32 KB` global `__ldg` `d_odce8_qtip30_pair` (thrashed RDNA4 `32 KB` L0 cache).
- **`Strata-odce8 v2` (`q4_odce8_dense.cu`):**
  - Added `c_d_e8p12_tab_x2`, `k_odce8_dense_gemv_q8_nolut<C, RB>`, AutoTune **v3** (`strata_v2_v3_*.cfg`), and removed the `S4_K` double-load.
  - Fixed a `nullptr` bug in `d_load_sb_and_unpack8<12/13>` by passing `reinterpret_cast<const uint32_t*>(c_d_qtip_lut)`. Verified `STRATA_V2_DMODE=0` vs `STRATA_V2_DMODE=3` on `muse15_qtip30`: **32/32 greedy token parity (`PARITY_MATCH=True`)**, realistic decode (`21.92` vs `21.97 tok/s`).
  - `q4_odce8_gpu_test.exe` **`ALL PASS`** — Muse 1.5 `[6656×19968]` prefill `N=512` WMMA: `E8P12` **`2.84 ms` (`47.9 TFLOPS`, `5.17×`)**, `QTIP25` **`3.12 ms` (`43.6 TFLOPS`, `4.99×`)**, `S4_K` **`3.18 ms` (`42.8 TFLOPS`, `5.02×`)**, `QTIP30` **`3.26 ms` (`41.8 TFLOPS`, `5.13×`)**.

### 2. Final Round 5: `octaquanta-llama.cpp` (`e4l4`, FULL-VRAM 1-GPU + 2-GPU vs Meta `INT4-Q4_K`)
*(RX 9070 XT 16 GB; 1-GPU FULL-VRAM without `-ot`; 2-GPU `-sm layer -ts 1/1`; exact WikiText-2 `60×512` PPL parity `0.0000`)*

| Variant | Size (GiB) | Δ vs Meta | WikiText-2 PPL | 1-GPU `pp512` | 1-GPU `pp2048` | 1-GPU `tg128` | 2-GPU `pp512` | 2-GPU `pp2048` | 2-GPU `tg128` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Meta Official `INT4-Q4_K`** | `14.60` | — | `6.8444 ± 0.14289` | `1,494.01` | `1,489.54` | `37.68` | `1,494.40` | `2,173.21` | `31.21` |
| **`muse15_s4k` (e4l4)** | **`13.77`** | **`-0.83`** | **`6.7764 ± 0.14145`** | `1,126.34` | `1,114.15` | `37.02` | `1,138.02` | `1,680.09` | `30.02` |
| **`muse15_qtip30` (e4l4)** | **`10.86`** | **`-3.74`** | `6.9520 ± 0.14520` | `1,008.83` | `1,000.71` | `23.21` | `1,017.66` | `1,506.99` | `20.74` |
| **`muse15_qtip_mix` (e4l4)** | **`10.18`** | **`-4.42`** | `7.0435 ± 0.14714` | `1,014.29` | `1,006.27` | `25.37` | `1,021.29` | `1,512.02` | `22.18` |
| **`muse15_qtip25` (e4l4)** | **`9.41`** | **`-5.19`** | `7.2505 ± 0.15183` | `1,016.94` | `1,006.57` | `28.44` | `1,022.09` | `1,511.87` | `23.58` |
| **`muse15_e8p12` (e4l4)** | **`7.95`** | **`-6.65`** | `8.0740 ± 0.16941` | **`1,182.10`** | **`1,170.29`** | **`43.99`** | **`1,182.94`** | **`1,753.36`** | **`39.26`** |

### 3. Final Round 5: `Strata-odce8 v2` (1-GPU RX 9070 XT, AutoTune v3)

| Variant | R3 `pp512` | R5 `pp512` | R3 `pp2048` | R5 `pp2048` | R3 `tg128` | R5 `tg128` (`pp512`) | `graph_parity_64` |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`muse15_e8p12`** | `698.14` | **`717.11`** | `587.28` | **`595.27`** | `27.59` | **`34.83 (+26.2%)`** | `True` |
| **`muse15_qtip25`** | `580.51` | `580.49` | `506.24` | **`518.08`** | `21.09` | **`21.96 (+4.1%)`** | `True` |
| **`muse15_qtip_mix`** | `658.78` | `618.27` | `548.32` | `530.48` | `20.92` | **`21.28 (+1.7%)`** | `True` |
| **`muse15_qtip30`** | `582.67` | **`638.52 (+9.6%)`** | `505.58` | **`544.78 (+7.8%)`** | `20.78` | **`20.82`** | `True` |
| **`muse15_s4k`** | `667.58` | **`682.37`** | `567.13` | **`571.10`** | `22.95` | **`30.23 (+31.7%)`** | `True` |

- **AutoTune v3 cache selections (`strata_v2_v3_gfx1201_cu32_*.cfg`):** `c4=0,256,0,0,0,0`, `c11=4,256,0,0,0,0`, `c12=3,256,0,1,0,1`, `c13=3,256,0,0,0,0` (mixed `m12288`: `c12=3,256,0,1,0,1`, `c13=0,256,0,0,0,0`).
- **Qwen4 `v1.1` MoE Zero-Regression:** `qwen4_v5_e8p12.strata` (`512` prompt, `32` gen): **`99.16 tok/s`** plain decode, `rc=0`, zero errors.
- **Note on `muse15_qtip_mix` `pp512+tg128`:** Re-ran once cleanly (`618.27 / 21.28 tok/s`) after an initial cold WDDM stutter (`3.57 tok/s`).

### 4. Hardware-Ceiling Analysis (RX 9070 XT 16 GB, ~550 GB/s HBM, `gfx1201`)
- **`S4_K` (`13.77 GiB`, `37.02 tok/s`):** Pinned at the RX 9070 XT's ~550 GB/s HBM bandwidth ceiling, effectively matching Meta `INT4-Q4_K` (`37.68 tok/s`) while being **`0.83 GiB` smaller** and **`-0.0680` better PPL** (`6.7764` vs `6.8444`).
- **`E8P12` (`7.95 GiB`, `43.99 tok/s` 1-GPU / `39.26 tok/s` 2-GPU, `1,182.10 tok/s` `pp512`):** Beats Meta `INT4-Q4_K` on decode by **`+16.7%` (1-GPU)** and **`+25.8%` (2-GPU)** at nearly half the file size (**`-6.65 GiB`**).
- **QTIP variants (`qtip30`, `qtip_mix`, `qtip25`):** Reached **`1,009–1,017 tok/s` `pp512`** (`+30–31%` vs Round 2) while saving **`3.74–5.19 GiB`** vs Meta `INT4-Q4_K`. Their single-GPU decode (`23.21–28.44 tok/s`) is ALU-bound by trellis/hash unpacking rather than HBM bandwidth.
- **Post-Round-5 CodeRabbit `uint2` LDS alignment fix:** Replacing misaligned 16-byte `uint4` LDS accesses on 72-byte rows with 8-byte aligned `uint2` pairs eliminated `gfx11` UB and lifted `octaquanta-llama.cpp` `muse15_e8p12` to `pp512 = 1,250.50 tok/s`, `tg128 = 44.16 tok/s`, and `Strata-odce8` `muse15_e8p12` to `pp512 = 715.82 tok/s`, `tg128 = 35.24 tok/s` (matching the 200 DPI charts below).
- **Commits:** Committed and locally fast-forward merged across `OctaQuanta` (`main`), `Strata-odce8` (`odce8-q4lite`), and `octaquanta-llama.cpp` (`octaquanta`) with zero Qwen4 `v1.1` MoE edits.

---

## T-035 Addendum — Planar `uint4` WMMA, Warp `FWHT-256`, `BS=512` Pair-LUT QTIP & AutoTune v4

Measured live on AMD Radeon RX 9070 XT 16 GB (`gfx1201`) with `T-035` AutoTune v4 (`llama_odce8_v4_*.cfg` / `strata_v2_v4_*.cfg`, zero Qwen4 `v1.1` MoE edits): pure 32-bit `__funnelshift_r` QTIP extractors, `BS=512` persistent pair-LUT decode (`dmode=5`), planar `uint4` RDNA3/4 Dense INT8 WMMA, 3-barrier warp-register `FWHT-256`, and `S8_K` Tensor Core prefill (`g_tc_min_n = 16`).

### `octaquanta-llama.cpp` (`e4l4` GGUF, `-ngl 99 -fa 1 -ub 512 -r 2`)

| Variant (`e4l4`) | Size (GiB) | WikiText-2 `60×512` PPL | 1-GPU `pp512 / tg128` | 2-GPU `pp2048 / tg128` (`-sm layer -ts 1/1`) |
| --- | :---: | :---: | :---: | :---: |
| **Meta Official `INT4-Q4_K`** | `14.60` | `6.8444` | `1,494.0 / 37.7` | `2,173.2 / 31.2` |
| **`muse15_s4k`** | `13.78` | **`6.7764`** *(beats Meta)* | `1,176.7 / 37.0` | `1,751.4 / 35.6` |
| **`muse15_qtip30`** | `10.87` | `6.9520` | `1,038.6 / 29.3` *(+26.2%)* | `1,547.9 / 28.5` *(+37.3%)* |
| **`muse15_qtip_mix`** | `10.19` | `7.0435` | `1,033.4 / 28.6` | `1,538.8 / 26.1` |
| **`muse15_qtip25`** | `9.42` | `7.2505` | `1,023.3 / 28.6` | `1,524.4 / 27.4` |
| **`muse15_e8p12`** | **`7.96`** | `8.0740` | **`1,247.1 / 42.4`** *(+12.5%)* | `1,850.3 / 41.9` *(+34.2%)* |

### `Strata-odce8 v2` (`.strata v2`, 1-GPU RX 9070 XT)

| Variant (`.strata v2`) | Size (GiB) | WikiText-2 `60×512` PPL | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`muse15_e8p12`** | **`9.11`** | `8.0740` | **`980.7`** *(+37.0%)* | **`804.2`** | **`35.2`** |
| **`muse15_s4k`** | `14.92` | **`6.7764`** *(beats Meta)* | `921.0` *(+35.0%)* | `725.5` | `29.9` |
| **`muse15_qtip30`** | `12.02` | `6.9520` | `850.9` *(+33.3%)* | `676.9` | `25.6` *(+22.9%)* |
| **`muse15_qtip_mix`** | `11.33` | `7.0435` | `788.3` *(+27.5%)* | `656.9` | `25.0` *(+17.4%)* |
| **`muse15_qtip25`** | `10.56` | `7.2505` | `846.6` *(+45.8%, 2.90× vs R1)* | `699.6` | `24.6` *(+12.0%)* |

---

## T-037 Addendum — Lossless Bit-Plane `lm_head` & Default Suffix-Copy Speculative Decode

Measured live on AMD Radeon RX 9070 XT 16 GB (`gfx1201`) with the 9-arch fat build (`build-q4lite-hip-rdna234`): **100% lossless (zero re-quantization, 128/128 bit-exact greedy parity vs `suffix=0` on all 5 variants)**.

### `Strata-odce8 v2` (`.strata v2`, 1-GPU RX 9070 XT, `--embed-host on --kv fp16`)

| Variant (`.strata v2`) | Size (GiB) | `vhead_bp` | `pp512` (tok/s) | `pp2048` (tok/s) | Plain `vhead_bp` `tg128` | Default `std512` `tg128` | Repeating `rep512` `tg128` | `PARITY_128` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`muse15_e8p12`** | **`9.11`** | `on` (`722.4 MiB`) | **`1,004.1`** | **`805.3`** | **`37.31`** | **`54.23`** *(82/82 acc)* | **`83.55`** *(2.24×, 112/112 acc)* | `True` |
| **`muse15_s4k`** | `14.92` | `off` *(VRAM guard)* | `927.8` | `726.7` | `30.80` | `44.71` *(82/82 acc)* | `73.05` *(2.37×, 109/110 acc)* | `True` |
| **`muse15_qtip30`** | `12.02` | `on` (`722.4 MiB`) | `849.6` | `675.3` | `26.41` | `33.81` *(80/80 acc)* | `60.50` *(2.29×, 109/110 acc)* | `True` |
| **`muse15_qtip_mix`** | `11.33` | `on` (`722.4 MiB`) | `790.7` | `657.3` | `25.97` | `34.97` *(82/82 acc)* | `61.98` *(2.39×, 109/110 acc)* | `True` |
| **`muse15_qtip25`** | `10.56` | `on` (`722.4 MiB`) | `846.4` | `703.1` | `25.61` | `36.30` *(82/82 acc)* | `62.95` *(2.46×, 109/110 acc)* | `True` |

---

## Visual Benchmark Charts (200 DPI, T-035/T-037 Verified)

![Muse-Glimmer-1.5-30B Size & Quality vs. Meta BF16 and INT4-Q4_K](../assets/benchmarks/muse15_quality_vs_size.png)

![octaquanta-llama.cpp Muse-Glimmer-1.5-30B Speed vs. Meta INT4-Q4_K](../assets/benchmarks/muse15_llamacpp_speed.png)

![Strata-odce8 v2 Muse-Glimmer-1.5-30B Prefill & Decode Progression](../assets/benchmarks/muse15_strata_speed.png)
