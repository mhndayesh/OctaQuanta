# OctaQuanta

![Status: Experimental](https://img.shields.io/badge/status-experimental-orange)

> [!WARNING]
> **Experimental:** OctaQuanta (`ODCE8`) is under active development. GGUF tensor layouts, quantization presets, and benchmarks may evolve.

Companion Python toolkit for **OctaQuanta (`ODCE8`)** — an **architecture-general** low-bit vector & trellis quantization pipeline (**Tier 1:** 2-bit `E8/4E8` & 3-bit `E8/8E8` E8 Voronoi; **Tier 2:** Gaussian-matched `QuIP# E8P12`, `QTIP-2.5` & `QTIP-3.0` TCQ, and sensitivity-knapsack `Mix`) with matrix-free Kronecker Randomized Hadamard Transform (`RHT`), optional low-rank FP16 `H-SVD` residuals, streaming GGUF v3 export, and metadata rebranding.

- **Inference runtime fork (`llama.cpp`):** [`mhndayesh/octaquanta-llama.cpp`](https://github.com/mhndayesh/octaquanta-llama.cpp) (`octaquanta` branch — supports any Dense or MoE model generically)
- **Strata inference runtime fork:** [`mhndayesh/octaquanta-Strata`](https://github.com/mhndayesh/octaquanta-Strata) (`odce8-q4lite` branch — native `.strata v1.1` runtime with AMD ROCm/HIP, NVIDIA CUDA, Intel Arc SYCL, Apple Silicon Metal, and CPU support; up to **173.0 t/s** decode / **3,723.8 t/s** prefill on 1× RX 9070 XT)
- **Pre-quantized models (Hugging Face Collection):** [`mhndayesh/octaquanta`](https://huggingface.co/collections/mhndayesh/octaquanta) *(one repository per base model holding all its OctaQuanta variants)*
- **AI Agent Setup Prompt & Cross-Vendor Guide:** [`AGENT_SETUP.md`](AGENT_SETUP.md) *(copy-paste prompt for Claude Code / Cursor / Codex / Antigravity to auto-setup any GPU or CPU)*
- **Underlying research & ODC paper:** [`mhndayesh/AtomODM-on-demand-construct`](https://github.com/mhndayesh/AtomODM-on-demand-construct)
- Keeping the Python quantization & export pipeline separate from the C/C++/HIP/CUDA `llama.cpp` fork keeps the inference runtime lean and easy to rebase onto upstream `ggml-org/llama.cpp`.

## Available OctaQuanta Models

| Base Model | Type | Format | OctaQuanta Variants | Hugging Face Repo |
| --- | --- | --- | --- | --- |
| **`Qwen4-35B-A3B`** | MoE (`35B-A3B`) | GGUF (`llama.cpp`) | 5 variants (`OQ2_3_Compact` 22 GiB → `OQ3_HQ` 34 GiB, 1× 16 GB GPU) | [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) |
| **`Qwen4-35B-A3B`** | MoE (`35B-A3B`) | Strata (`.strata v1.1`) | 5 variants (`OQ2_3_Compact` 13.36 GB + 4× `OQ3` 15.89 GB + shared PLE & MTP) | [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) |

## How OctaQuanta (`ODCE8`) Works
1. **Kronecker `RHT` Rotation** — spreads outlier weights evenly across blocks in `O(d log d)` with zero extra matrix memory.
2. **8D Lattice & Trellis Quantization** — Tier 1 packs 8 rotated weights into 24-bit (`E8/8E8`, `3.03125 bpw`) or 16-bit (`E8/4E8`, `2.03125 bpw`) Voronoi points; Tier 2 adds Gaussian-matched **QuIP# `E8P12`** (`2.0 bpw`, `65,536/65,536` unique points) and **QTIP TCQ** (`2.5` & `3.0 bpw`, `S=256` trellis + `256 B` Gaussian LUT).
3. **Optional Low-Rank FP16 `H-SVD` Residual** — restores top singular directions for sensitive dense projections (`y = RHT_inv(W_e8 @ RHT(x)) + A @ B @ x`).
4. **Native Fused Runtime** — exports standard GGUF v3 shards with `odce8.rht_signs.<dim>`, `.odc_a`/`.odc_b`, and optional mixed-tier `.weight_2b` expert splits consumed automatically by `octaquanta-llama.cpp`.

## Algorithmic Upgrades & Fixes (Tier 1 & Tier 2)

Every upgrade below was verified by controlled A/B audits (`audits/t002..t010_*.json`, `audits/qwen4_v4_all4_*.json`) and `python -m tests.test_verify`.

### Tier 1 — Drop-In Quantization Fixes (Zero Format Change)
- **Exact Voronoi Boundary Projection + Multi-Pass LDL-CD (`T-003`):** Replaced the destructive `0.90×` shrink/zero boundary fallback with 3-track exact projection (`nearest_valid_voronoi_{3,2}bit`: iterative facet projection + 7-iter ray bisection + tangential D8 root polish) and Panel-64 exact Hessian block Coordinate Descent (`cd_sweeps=2` default).
- **Per-Group Hessian-Weighted Optimal Scales (`T-004`):** Replaced hardcoded per-row `c_opt / row_std` with fused GPU diagonal-Hessian scale search + 2-pass Gauss-Seidel Hessian scale refit over existing `.strata v1.1` per-64 (`fp16 D + 4× u8`) and GGUF per-512 scales (`zero` extra bytes).
- **Diverse Closed-Loop Calibration (`T-005`):** Replaced thin looped prompts with train-only diverse WikiText-2 calibration (`build_diverse_calib_ids`) and closed-loop quantized activation propagation (`calib_utils.py`). Optional `QEP`, `SmoothQuant`, and RHT-sign search are retained opt-in (rejected as defaults after A/B ablations).
- **Global Sensitivity Mixed-Precision MoE Knapsack (`T-006`):** Added exact lower-convex-hull Dyer-Zemel projection-level MCKP (`solve_projection_mckp` in `moe_knapsack.py`) allocating `gate/up` vs `down` separately across all layers by activation-weighted loss instead of fixed `30%/70%` `exp_counts`.
- **Opt-In Blockwise Healing (`T-007`):** Added `block_heal.py` (STE hardware-rounded continuous scale + RMSNorm healing with frozen discrete codes). Cut calibration MSE `2.50–4.18%` on `28/28` layers but overfit 16k tokens on held-out WT2 test PPL, so `heal_steps=0` remains the default.

### Tier 2 — Gaussian-Matched Codecs, Runtime Optimizations & Stability Fixes
- **QuIP# `E8P12` (`code 11` / GGML `47`, `T-008`):** Exact `4*(D8+1/2) ± 1` codebook with **`65,536/65,536` unique points**, `2 KiB` LDS bit-31 parity LUT, and `70 B / 256 w` (`2.0 bpw`). Replaced degenerate `Strata S2_E8P` (`code 7`), which collapsed to `13,185` unique points (`20.1%`) due to `±0` duplicates.
- **QTIP Trellis-Coded Quantization (`code 12/13` / GGML `48/49`, `T-009`):** `S=256`-state, `V=2` weights/step, `T=128`-step superblock TCQ (`2.5 bpw = 86 B/sb`, `3.0 bpw = 102 B/sb`), `256 B` symmetric `int8` Gaussian quantile LUT, 4-op pure-ALU hash, Block-256 Viterbi GPTQ + Hessian CD, plus `use_gptq=False` identity-Hessian fast path (zero `rocBLAS trsm` calls).
- **Frequency-Tiered Embeddings (`T-010`) & Runtime `S-004`/`S-005` Heads (`T-014`):** `INT8` hot prefix + `Q4_G64` cold middle + `INT8` special tail (`tiered_embed.py` + `ODCE8_TIERED_HEAD=32768`, `ODCE8_MTP_HEAD_Q4=1`). Verified **`0.00` WT2 PPL loss** on `Mix` (`7.4689` vs full `Q8_0` `7.4785`).
- **Cross-Vendor Portability & Streaming Exporter (`T-013`):** Pure-PyTorch CPU/XPU/MPS fallbacks for `E8P12` and `QTIP-2.0/2.5/3.0`; streaming `--from-strata` GGUF exporter with per-expert mixed-tier router permutation and batched `--mtp-codec qtip25` (`blk.40` MoE `553.65 → 270.53 MB`, `-283.12 MB` VRAM).
- **Critical Stability & Multi-GPU Fixes (`T-015`, `T-017`):**
  - Keyed GPU LUT/codebook caches (`qtip_hip.py`, `e8p_hip.py`) by `(device.type, index)` to prevent CPU host tensors from poisoning `cuda:0` HIP pointers; moved L39 rare-expert upgrade onto GPU (`93s → 11s`).
  - Added async D2D `h_nextn` persistence (`llama_copy_embeddings_nextn_row`) in `octaquanta-llama.cpp` (`0eef081`).
  - Fixed multi-GPU (`-sm layer`) `odce8_rht_signs` allocation in `octaquanta-llama.cpp` (`324b690`) to keep one sign copy per unique device buffer type + CPU (`QTIP-3.0` 2× GPU PPL `285015.85 → 7.2318`, `tg128` `27.48 → 77.36 t/s`, `2.82×` faster).

## Reference Benchmarks (`Qwen4-35B-A3B`)

Benchmarked on **1× 16 GB AMD Radeon RX 9070 XT (`gfx1201`)** vs **2× RX 9070 XT Unsloth `UD-Q4_K_M` (`-sm layer`)**.
- **WikiText-2 PPL:** `llama-perplexity`, `-c 512 --chunks 60` (`30,720` tokens)
- **GSM8K (`50q`) & 16-Prompt:** greedy `temp=0.0`, `enable_thinking=False` (`MTP(2)` enabled for OctaQuanta)

| Variant | Total Size (GiB) | WT2 PPL | `ΔPPL` vs Q4 | `GSM8K (50q)` | 16-Prompt | `MTP(2)` Dec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Unsloth `UD-Q4_K_M` (2 GPUs)* | `32.77` | `7.1628 ± 0.1558` | `0.00` (`0.0%`) | `47/50` (`94.0%`) | `16/16` (`0`) | `62.29–74.19 t/s` *(no MTP)* |
| **`OQ3_HQ`** (`-ctk/-ctv q8_0`) | `33.87` | **`7.5018 ± 0.1653`** | **`+0.34` (`+4.7%`)** | `46/50` (`92.0%`) | `16/16` (`0`) | **`81.16 t/s`** |
| **`OQ3_Balanced`** | `25.15` | `7.5597 ± 0.1668` | `+0.40` (`+5.5%`) | `47/50` (`94.0%`) | `16/16` (`0`) | `74.38 t/s` |
| **`OQ3_UltraSmall`** | **`21.87`** | `7.5750 ± 0.1673` | `+0.41` (`+5.8%`) | **`49/50` (`98.0%`)** | `16/16` (`0`) | `70.56 t/s` |
| **`OQ3_Light`** | `24.68` | `7.8506 ± 0.1746` | `+0.69` (`+9.6%`) | `48/50` (`96.0%`) | `16/16` (`0`) | `63.08 t/s` |
| **`OQ2_3_Compact`** | `22.32` | `8.0946 ± 0.1797` | `+0.93` (`+13.0%`) | `45/50` (`90.0%`) | `16/16` (`0`) | **`99.93 t/s`** |

### Tier 2 (`v4`) Upgrade Benchmarks (`Qwen4-35B-A3B` — `E8P12`, `QTIP-2.5`, `Mix`, `QTIP-3.0`)

Measured on the **exact same 60 × 512 WikiText-2 raw test split** (`n=15,360` second-half tokens) vs **official full-precision `Qwen4-35B-A3B-FP8`** and **Unsloth `UD-Q4_K_M`**:

| Variant | `.strata` (GB) | GGUF s1 (GiB) | `40L w_rel` | WT2 PPL (`± SE`) | `ΔPPL` vs FP8 | `ΔPPL` vs Q4 | Strata 1× GPU (`MTP2`) | `llama.cpp` (`tg128` / `MTP2`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Official `Qwen4-35B-A3B-FP8`* | — | `56.03` *(full)* | `0.00%` | `7.2061 ± 0.1576` | `0.0000` | `+0.0433` | — | — |
| *Unsloth `UD-Q4_K_M` (2× GPU)* | — | `22.04` | — | `7.1628 ± 0.1558` | `-0.0433` | `0.0000` | — | — |
| **`qwen4_v4_qtip30`** (`3.0 bpw`) | `15.89` | `15.12` | **`7.11%`** | **`7.2318 ± 0.1571`** | **`+0.0257`** (`+0.36%`) | **`+0.0690`** | `61.5 t/s` (`s6`, 715 spill) | 2× GPU: `77.36` / `48.69 t/s` |
| **`qwen4_v4_qtip25`** (`2.5 bpw`) | `13.88` | `13.25` | `10.03%` | **`7.3402 ± 0.1602`** | `+0.1341` (`+1.86%`) | `+0.1774` | `158.6 t/s` (`16/16`, S-005) | `96.55` / `100.17 t/s` (`Q5_K`) |
| **`qwen4_v4_mix_e8p12_qtip30`** | `13.71` | `13.09` | **`7.75%`** | `7.4689 ± 0.1619` *(S-004 32k)* | `+0.2628` (`+3.65%`) | `+0.3061` | `170.7 t/s` (`16/16`) | `98.99` / **`112.05 t/s`** (`Q5_K`) |
| **`qwen4_v4_e8p12`** (`2.0 bpw`) | **`11.86`** | **`11.37`** | `14.28%` | `7.7112 ± 0.1688` | `+0.5051` (`+7.01%`) | `+0.5484` | **`173.0 t/s`** (`16/16`, `pp512=3724`) | **`100.40`** / `106.63 t/s` |

- **`S-004` tiered 32k `lm_head`** had zero PPL loss on `Mix` (`7.4689 ± 0.1619` vs full `Q8_0` head `7.4785 ± 0.1624`).
- **Tier 2 vs Tier 1 highlights (from tables above):** `QTIP-3.0` (`7.2318`), `QTIP-2.5` (`7.3402`), and `Mix` (`7.4689`) all beat every Tier 1 `OQ*` model on WT2 PPL (`OQ3_HQ` `7.5018`) at smaller shard-1 size; 2.0-bit `E8P12` (`7.7112` PPL, `11.86 GB`) beats `OQ2_3_Compact` (`8.0946`) and `OQ3_Light` (`7.8506`) at the smallest size and highest speed (`173.0 t/s` Strata / `106.63 t/s` `llama.cpp`), while `QTIP-3.0` trades decode speed (`77.36 t/s` on 2× GPU vs `81.16 t/s` `OQ3_HQ` 1× GPU MTP) for near-FP8 PPL (`+0.0257`).

### Notes & Recommendations

- **Tier 2 (`v4`) variant selection (recommended):**
  - **`qwen4_v4_e8p12` (`11.86 GB` `.strata` / `11.37 GiB` GGUF s1):** Fastest & smallest 1× 16 GB GPU model (**`173.0 t/s`** Strata MTP, `pp512=3,723.8 t/s`, `16/16` with `0` loops; **`100.40 t/s`** plain / `106.63 t/s` MTP in `llama.cpp`; `7.7112` WT2 PPL — beats old Tier 1 `OQ2_3_Compact` by `-0.38` PPL).
  - **`qwen4_v4_mix_e8p12_qtip30` (`13.71 GB` / `13.09 GiB` s1):** Best 1× 16 GB all-rounder (`7.75%` `40L w_rel`, `170.7 t/s` Strata MTP, **`112.05 t/s`** `llama.cpp` MTP with `Q5_K blk.40`, `7.4689` WT2 PPL).
  - **`qwen4_v4_qtip25` (`13.88 GB` / `13.25 GiB` s1):** Best WT2 PPL on a single 16 GB GPU (**`7.3402`**, `+0.1341` vs FP8).
  - **`qwen4_v4_qtip30` (`15.89 GB` / `15.12 GiB` s1):** Near-lossless quality (**`7.2318`** WT2 PPL, **`+0.0257` / `+0.36%`** vs official FP8, **`6.92 GiB` smaller** than `UD-Q4_K_M`) for 24 GB+ or 2× 16 GB GPUs (`77.36 t/s` on 2× RX 9070 XT `-sm layer`).
- **MTP `blk.40` tradeoff (`--mtp-codec`):** Keeping `blk.40` verbatim `Q5_K` with device-resident `h_nextn` gives the highest `llama.cpp` MTP speed (`112.05 t/s`); `--mtp-codec qtip25` saves **`283.12 MB`** VRAM (`103.34 t/s`, `61.0%` accept) for tighter 16 GB budgets.
- **INT8 dictionary advantage (Tier 1):** Keeping the embedding / `lm_head` dictionary in `INT8` (`OQ3_UltraSmall` `7.5750` PPL, `OQ3_Balanced` `7.5597` PPL) saves **`~0.28–0.30` PPL** over the `INT4` dictionary in `OQ3_Light` (`7.8506` PPL).
- **Tier 1 variant selection:** **`OQ3_HQ`** for best Tier 1 quality (`+4.7%` PPL vs `UD-Q4_K_M`, `92.9 t/s` GSM8K); **`OQ3_UltraSmall`** for best disk-size-to-quality ratio (`21.87 GiB`, `49/50` = `98.0%` GSM8K); **`OQ3_Balanced`** for balanced 3-bit quality/speed; **`OQ2_3_Compact`** for lowest Tier 1 active VRAM (`12.45 GB`) and highest single-GPU headroom (`99.93 t/s` MTP(2) peak).
- **Thinking mode (`<think>`):** Quick smoke-verified on `OQ2_3_Compact` (`llama-server`, `enable_thinking=True`, `temp=0.0`, `max_tokens=1024`) — cleanly generated reasoning (`562` completion tokens, `finish_reason=stop`, `80.5 t/s`, `324/474` MTP(2) draft acceptance) and answered `$0.05` on the bat-and-ball test. Quantization calibration and primary benchmarks were run in non-thinking mode; long multi-thousand-token `<think>` chains are still lightly tested.

## Installation

```bash
pip install -e .
```

> Requires PyTorch (ROCm/HIP, CUDA, or CPU), `numpy`, `safetensors`, and `transformers`.

## Quickstart

### 1. Quantize a `Qwen4-35B-A3B-FP8` Model (1 Layer at a Time)

```bash
octaquanta-quantize-qwen4 \
  --src <path/to/Qwen4-35B-A3B-FP8> \
  --out ./checkpoints/odc_e8_qwen4_35b_v1_int4 \
  --calib-parquet <optional/wikitext-train.parquet>
```

### 2. Build All 5 `Qwen4-35B-A3B` Variants (Single-Pass, RAM-Capped)

```bash
octaquanta-build-all5 --src <path/to/Qwen4-35B-A3B-FP8>
```

*(Override default `./checkpoints` and `./audits` roots via `OCTAQUANTA_CKPT_ROOT` / `OCTAQUANTA_AUDIT_DIR` or CLI flags.)*

### 3. Export Quantized Checkpoints to GGUF v3

```bash
octaquanta-export-gguf \
  --model all \
  --src-gguf <path/to/reference-qwen4.gguf> \
  --fp8-src-dir <path/to/Qwen4-35B-A3B-FP8> \
  --ckpt-root ./checkpoints \
  --out-dir ./checkpoints/gguf_odce8
```

### 4. Rebrand GGUF Metadata for Release

```bash
octaquanta-rebrand-gguf \
  --src-dir ./checkpoints/gguf_odce8 \
  --dst-dir ./dist/octaquanta_gguf \
  --models all
```

Pass `--verify-only` to validate existing shards without rewriting payloads.

### 5. Build & Export Tier 2 (`v4`) Models (`.strata v1.1` + GGUF `47/48/49`)

```bash
# Build any Tier 2 .strata model (e8p12 | qtip25 | qtip30 | mix_e8p12_qtip30)
python -m octaquanta.build_qwen4_strata_v2 \
  --codec mix_e8p12_qtip30 \
  --trunk-strata ./checkpoints/strata_odce8/v2_int8.strata \
  --out ./checkpoints/strata_v2/qwen4_v4_mix_e8p12_qtip30.strata \
  --worker-gpu 1 --cd-sweeps 2

# Stream-export .strata -> 2-shard GGUF v3 (types 47/48/49; --mtp-codec copy|qtip25|e8p12)
python -m octaquanta.export_odce8_qwen4_gguf \
  --from-strata ./checkpoints/strata_v2/qwen4_v4_mix_e8p12_qtip30.strata \
  --out-dir ./checkpoints/gguf_t2 \
  --out-name qwen4_v4_mix_e8p12_qtip30_mtp25 \
  --src-gguf <path/to/reference-qwen4.gguf> \
  --ple-gguf ./checkpoints/strata_odce8/shared_engram_q4_0.gguf \
  --mtp-codec qtip25
```

## Verification

Run the end-to-end verification suite (imports, CLI `--help`, OS RAM guard subprocess cap, RHT orthogonality, E8 2-bit/3-bit roundtrip cosine similarity, and streaming GGUF v3 export + rebrand byte-parity roundtrip):

```bash
python -m tests.test_verify
```

## Package Architecture

| Module | Role |
| --- | --- |
| `octaquanta/odc_hw_backend.py` | Auto-detection (ROCm `hiprtc`, CUDA `nvrtc`, XPU, MPS, CPU) and atomic persistent kernel cache |
| `octaquanta/ram_guard.py` | OS-enforced host RAM cap (Windows JobObject / POSIX telemetry) |
| `octaquanta/e8_fused_hip.py` | Fused 3-bit `E8/8E8` Voronoi packer (exact boundary projection, Panel-64 LDL-CD, Gauss-Seidel scales) |
| `octaquanta/e8_2bit_hip.py` | Fused 2-bit `E8/4E8` Voronoi packer (exact boundary projection, Panel-64 LDL-CD, Gauss-Seidel scales) |
| `octaquanta/e8p_hip.py` | Exact QuIP# `E8P12` (`code 11`, `65,536/65,536` unique, `2 KiB` LDS LUT) & `S2_E8P` packers + CPU fallback |
| `octaquanta/qtip_hip.py` | QTIP TCQ (`code 12/13`, `2.0/2.5/3.0 bpw`, Block-256 Viterbi GPTQ + `use_gptq=False` fast path) + CPU fallback |
| `octaquanta/qtip_gpu_worker.py` | Isolated single-GPU worker subprocess for dual-GPU Windows WDDM-safe expert packing |
| `octaquanta/calib_utils.py` | Diverse train-only calibration, closed-loop propagation, opt-in QEP/SmoothQuant/RHT-sign helpers |
| `octaquanta/moe_knapsack.py` | Exact Dyer-Zemel lower-convex-hull projection-level MCKP mixed-precision MoE allocator |
| `octaquanta/block_heal.py` | Opt-in STE blockwise continuous scale + RMSNorm healing (frozen discrete codes) |
| `octaquanta/tiered_embed.py` | Frequency-tiered `INT8` hot + `INT4-g64` cold embedding / `lm_head` table |
| `octaquanta/build_qwen4_strata_v2.py` | Resumable single-layer Tier 2 `.strata v1.1` producer (`e8p12`, `qtip25`, `qtip30`, `mix_e8p12_qtip30`) |
| `octaquanta/odc_e8_runtime.py` | Matrix-free Kronecker RHT utilities and embedding quantizers |
| `octaquanta/qwen4_fast_attn_hip.py` | Fast attention helpers for Qwen4 calibration |
| `octaquanta/odc_qwen4_runtime.py` | CPU-resident Engram/PLE lookup and Qwen4 runtime helpers |
| `octaquanta/convert_8bit_to_odc_e8.py` | Safetensors streaming reader, FP8 block detection, and H-SVD decomposition |
| `octaquanta/convert_qwen4_35b_to_odc_e8.py` | 1-layer-at-a-time streaming `Qwen4-35B-A3B-FP8` → `ODCE8` converter |
| `octaquanta/build_qwen4_35b_all5.py` | Single-pass producer for all 5 `Qwen4-35B-A3B` Tier 1 OctaQuanta variants |
| `octaquanta/export_odce8_qwen4_gguf.py` | Streaming GGUF v3 exporter (Tier 1 `44/45/46`, Tier 2 `47/48/49`, `--from-strata`, `--mtp-codec`) |
| `octaquanta/rebrand_octaquanta_gguf.py` | Streaming 64 MiB atomic GGUF v3 metadata rewriter & verifier |

## License

See [LICENSE](LICENSE) (`MITNC-1.0`).
