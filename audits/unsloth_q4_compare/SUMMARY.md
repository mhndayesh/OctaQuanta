# Unsloth `UD-Q4_K_M` vs. OctaQuanta `v5` - Identical-Methodology Benchmark & Real-Prompt Suite

![Unsloth UD-Q4_K_M vs. OctaQuanta v5](unsloth_vs_octaquanta_table.png)

- **Date (UTC):** `2026-12-27T17:15:37+00:00`
- **Platform:** `Windows-11-10.0.26300-SP0`
- **Hardware:** `2x AMD Radeon RX 9070 XT (gfx1201, 16 GB each), 64 GB RAM`
- **Env Rules:** `TORCH_BLAS_PREFER_HIPBLASLT=1`, zero manual `STRATA_*` / `ODCE8_*` overrides (all auto-defaults).
- **Methodology (identical across every model):**
  1. **WikiText-2 PPL:** `llama-perplexity -c 512 --chunks 60 -fa 1 -ngl 99` (+ `-sm layer` for 2x GPU).
  2. **llama.cpp Speed:** `llama-bench -p 128,512,4096 -n 128 -fa 1 -r 3` (+ `-sm layer` for 2x GPU).
  3. **llama.cpp MTP2:** `llama-speculative-simple --spec-type draft-mtp --spec-draft-n-max 2 -c 1024 -n 128 --temp 0`.
  4. **Real-World 8-Prompt Suite:** `llama-cli -ngl 99 -fa 1 -c 4096 --reasoning-budget 0 --temp 0 -st` on all 8 models, plus `strata-q4-lite --serve` on all 7 `.strata` models. Code prompts (`binary_search`, `longest_unique_substring`) are executed against real Python unit tests.

## Main Comparison Table

| Model | Format / Codec | Shard1 / Strata GB | GPUs (`llama` / `Strata`) | WT2 PPL (60×512) | `llama` `pp512` | `llama` `pp4096` | `llama` `tg128` | `llama` MTP2 | `Strata` `pp512` | `Strata` plain | `Strata` MTP | Prompts (`llama` / `Strata`) |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Unsloth UD-Q4_K_M** | UD-Q4_K_M | 23.66 | 2x / - | `7.1628` ± 0.1558 | 500.6 | 567.2 | 73.3 | 24.1 | - | - | - | **7/8** / - |
| **OctaQuanta v5 Ultra** | S4_K (4.0 bpw) | 20.26 / 19.92 | 2x / 2x | `7.1645` ± 0.1554 | 1861.9 | 2497.9 | 81.6 | 75.1 | 2558.1 | 89.8 | 186.8 (k=3) | **7/8** / **8/8** |
| **OctaQuanta v5 Ultra-Lite** | S4_K + E8P12 | 17.83 / 17.47 | 2x / 2x | `7.2461` ± 0.1571 | 1791.8 | 2440.0 | 81.7 | 74.4 | 2585.8 | 79.3 | 100.0 (k=3) | **7/8** / **6/8** |
| **OctaQuanta v5 QTIP-3.0** | QTIP-3.0 (3.0 bpw) | 16.52 / 15.89 | 2x / 1x | `7.1873` ± 0.1558 | 1803.0 | 2448.5 | 72.8 | 61.5 | 2707.9 | 93.7 | 107.6 (k=2) | **8/8** / **7/8** |
| **OctaQuanta v5 QTIP-2.5** | QTIP-2.5 (2.5 bpw) | 14.51 / 13.88 | 1x / 1x | `7.2621` ± 0.1574 | 1919.0 | 2326.1 | 94.5 | 95.1 | 2738.9 | 100.3 | 133.2 (k=2) | **6/8** / **6/8** |
| **OctaQuanta v5 Mix** | E8P12 + QTIP-3.0 | 14.34 / 13.71 | 1x / 1x | `7.3205` ± 0.1594 | 1909.2 | 2327.1 | 94.3 | 107.5 | 2871.2 | 103.1 | 136.6 (k=2) | **8/8** / **8/8** |
| **OctaQuanta v5 Fast-Mix** | E8P12 + S4_K | 14.06 / 13.71 | 1x / 1x | `7.3712` ± 0.1599 | 1886.3 | 2385.7 | 99.5 | 105.3 | 3028.1 | 104.0 | 176.9 (k=2) | **8/8** / **8/8** |
| **OctaQuanta v5 E8P12** | E8P12 (2.0 bpw) | 12.49 / 11.86 | 1x / 1x | `7.5095` ± 0.1633 | 1919.1 | 2424.8 | 99.5 | 100.8 | 3031.1 | 103.0 | 189.8 (k=2) | **8/8** / **6/8** |

## Real-World 8-Prompt Breakdown (`llama.cpp`)

| Model | `short_1` | `short_2` | `medium_lds_code` | `math_multi` | `logic_constraint` | `bug_fix_exec` | `json_strict` | `long_3k_needles` | 3k `pp` / `tg` t/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **Unsloth UD-Q4_K_M** | PASS | PASS | PASS (6/6) | PASS | PASS | PASS (7/7) | FAIL | PASS (5/5) | 2914.5 / 70.4 |
| **OctaQuanta v5 Ultra** | PASS | PASS | PASS (6/6) | PASS | FAIL | PASS (7/7) | PASS (raw) | PASS (5/5) | 2435.3 / 77.0 |
| **OctaQuanta v5 Ultra-Lite** | PASS | PASS | PASS (6/6) | PASS | FAIL | PASS (7/7) | PASS (raw) | PASS (5/5) | 2310.1 / 74.0 |
| **OctaQuanta v5 QTIP-3.0** | PASS | PASS | PASS (6/6) | PASS | PASS | PASS (7/7) | PASS (raw) | PASS (5/5) | 2363.5 / 70.2 |
| **OctaQuanta v5 QTIP-2.5** | PASS | PASS | FAIL (0/6) | PASS | PASS | PASS (7/7) | FAIL | PASS (5/5) | 2048.8 / 90.6 |
| **OctaQuanta v5 Mix** | PASS | PASS | PASS (6/6) | PASS | PASS | PASS (7/7) | PASS (raw) | PASS (5/5) | 2034.2 / 91.7 |
| **OctaQuanta v5 Fast-Mix** | PASS | PASS | PASS (6/6) | PASS | PASS | PASS (7/7) | PASS (raw) | PASS (5/5) | 2070.6 / 94.8 |
| **OctaQuanta v5 E8P12** | PASS | PASS | PASS (6/6) | PASS | PASS | PASS (7/7) | PASS (raw) | PASS (5/5) | 2109.7 / 93.7 |

## Real-World 8-Prompt Breakdown (`Strata-odce8`)

| Model | `short_1` | `short_2` | `medium_lds_code` | `math_multi` | `logic_constraint` | `bug_fix_exec` | `json_strict` | `long_3k_needles` | 3k `pp` / `tg` t/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **OctaQuanta v5 Ultra** | PASS | PASS | PASS (6/6) | PASS | PASS | PASS (7/7) | PASS (raw) | PASS (5/5) | 1934.7 / 126.3 |
| **OctaQuanta v5 Ultra-Lite** | PASS | PASS | PASS (6/6) | PASS | FAIL | PASS (7/7) | FAIL | PASS (5/5) | 1980.2 / 115.8 |
| **OctaQuanta v5 QTIP-3.0** | PASS | PASS | PASS (6/6) | PASS | PASS | PASS (7/7) | FAIL | PASS (5/5) | 596.6 / 102.7 |
| **OctaQuanta v5 QTIP-2.5** | PASS | PASS | PASS (6/6) | PASS | FAIL | PASS (7/7) | FAIL | PASS (5/5) | 1992.1 / 151.9 |
| **OctaQuanta v5 Mix** | PASS | PASS | PASS (6/6) | PASS | PASS | PASS (7/7) | PASS (raw) | PASS (5/5) | 2070.6 / 150.2 |
| **OctaQuanta v5 Fast-Mix** | PASS | PASS | PASS (6/6) | PASS | PASS | PASS (7/7) | PASS (raw) | PASS (5/5) | 2164.1 / 168.5 |
| **OctaQuanta v5 E8P12** | PASS | PASS | PASS (6/6) | PASS | FAIL | PASS (7/7) | FAIL | PASS (5/5) | 2187.4 / 164.5 |

## Runtime Logs Index

Every raw stdout/stderr runtime log (with local paths sanitized to placeholders) is stored under `logs/<model>/`:

- **`octaquanta_e8p12`:** `logs/octaquanta_e8p12/llama_bench.log`, `logs/octaquanta_e8p12/mtp2.log`, `logs/octaquanta_e8p12/perplexity.log`, `logs/octaquanta_e8p12/prompts_llamacpp.log`, `logs/octaquanta_e8p12/strata_mtp.log`, `logs/octaquanta_e8p12/strata_plain.log`
- **`octaquanta_fast_mix`:** `logs/octaquanta_fast_mix/llama_bench.log`, `logs/octaquanta_fast_mix/mtp2.log`, `logs/octaquanta_fast_mix/perplexity.log`, `logs/octaquanta_fast_mix/prompts_llamacpp.log`, `logs/octaquanta_fast_mix/strata_mtp.log`, `logs/octaquanta_fast_mix/strata_plain.log`
- **`octaquanta_mix`:** `logs/octaquanta_mix/llama_bench.log`, `logs/octaquanta_mix/mtp2.log`, `logs/octaquanta_mix/perplexity.log`, `logs/octaquanta_mix/prompts_llamacpp.log`, `logs/octaquanta_mix/strata_mtp.log`, `logs/octaquanta_mix/strata_plain.log`
- **`octaquanta_qtip25`:** `logs/octaquanta_qtip25/llama_bench.log`, `logs/octaquanta_qtip25/mtp2.log`, `logs/octaquanta_qtip25/perplexity.log`, `logs/octaquanta_qtip25/prompts_llamacpp.log`, `logs/octaquanta_qtip25/strata_mtp.log`, `logs/octaquanta_qtip25/strata_plain.log`
- **`octaquanta_qtip30`:** `logs/octaquanta_qtip30/llama_bench.log`, `logs/octaquanta_qtip30/mtp2.log`, `logs/octaquanta_qtip30/perplexity.log`, `logs/octaquanta_qtip30/prompts_llamacpp.log`, `logs/octaquanta_qtip30/strata_mtp.log`, `logs/octaquanta_qtip30/strata_plain.log`
- **`octaquanta_ultra`:** `logs/octaquanta_ultra/llama_bench.log`, `logs/octaquanta_ultra/mtp2.log`, `logs/octaquanta_ultra/perplexity.log`, `logs/octaquanta_ultra/prompts_llamacpp.log`, `logs/octaquanta_ultra/strata_mtp.log`, `logs/octaquanta_ultra/strata_plain.log`
- **`octaquanta_ultra_lite`:** `logs/octaquanta_ultra_lite/llama_bench.log`, `logs/octaquanta_ultra_lite/mtp2.log`, `logs/octaquanta_ultra_lite/perplexity.log`, `logs/octaquanta_ultra_lite/prompts_llamacpp.log`, `logs/octaquanta_ultra_lite/strata_mtp.log`, `logs/octaquanta_ultra_lite/strata_plain.log`
- **`unsloth_ud_q4_k_m`:** `logs/unsloth_ud_q4_k_m/llama_bench.log`, `logs/unsloth_ud_q4_k_m/mtp2.log`, `logs/unsloth_ud_q4_k_m/perplexity.log`, `logs/unsloth_ud_q4_k_m/prompts_llamacpp.log`
