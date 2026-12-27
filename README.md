# OctaQuanta

![Status: Experimental](https://img.shields.io/badge/status-experimental-orange) [![HF Collection](https://img.shields.io/badge/Hugging%20Face-Collection-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/collections/mhndayesh/octaquanta) [![HF GGUF Models](https://img.shields.io/badge/Hugging%20Face-GGUF%20Models-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) [![HF Strata Models](https://img.shields.io/badge/Hugging%20Face-Strata%20Models-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) [![GitHub Strata Fork](https://img.shields.io/badge/GitHub-octaquanta--Strata-181717?logo=github)](https://github.com/mhndayesh/octaquanta-Strata) [![GitHub llama.cpp Fork](https://img.shields.io/badge/GitHub-octaquanta--llama.cpp-181717?logo=github)](https://github.com/mhndayesh/octaquanta-llama.cpp)

![OctaQuanta (ODCE8) Tier 2 v5](assets/benchmarks/octaquanta_v5_hero.png)

> [!WARNING]
> **Experimental:** OctaQuanta (`ODCE8`) is under active development. GGUF tensor layouts, quantization presets, and benchmarks may evolve.

> [!NOTE]
> **AMD CDNA, RDNA1, RDNA2 & RDNA3/3.5 Support (`T-021`/`T-022`) — No Real Non-RDNA4 Benchmarks Yet:**
> Codepath, build, and **13-arch `hiprtc` cross-compile support (`65/65 PASS`)** covers **AMD CDNA** (`gfx906`, `gfx90a`, `gfx942`), **RDNA1** (`gfx1010`), **RDNA2** (`gfx1030`–`gfx1036`, RX 6600–6950 XT), and **RDNA3 / RDNA3.5** (`gfx1100`–`gfx1103`, `gfx1151`, RX 7600–7900 XTX, Strix Halo) using the **exact same `v5` `.strata` and `.gguf` model files** (`sdot4` / LDS-tiled `dp4a` prefill on RDNA2, dual-arch `WMMA` on RDNA3/3.5, `float16` safe default on `gfx10*`).
> **Limitation:** **No real RDNA1/2/3 or CDNA hardware benchmarks have been measured yet** — all published live speed and PPL numbers were measured on **AMD RDNA4 (`RX 9070 XT`, `gfx1201`)**. Other arches were verified via cross-compilation, ISA inspection, host-emulated WMMA fragment tests, and forced-kernel execution on RDNA4. Community benchmark reports are welcome.

Companion Python toolkit for **OctaQuanta (`ODCE8`)** — an **architecture-general** low-bit vector & trellis quantization pipeline (**Tier 1:** 2-bit `E8/4E8` & 3-bit `E8/8E8` E8 Voronoi; **Tier 2:** Gaussian-matched `QuIP# E8P12`, `QTIP-2.5` & `QTIP-3.0` TCQ, and sensitivity-knapsack `Mix`) with matrix-free Kronecker Randomized Hadamard Transform (`RHT`), optional low-rank FP16 `H-SVD` residuals, streaming GGUF v3 export, and metadata rebranding.

- **Inference runtime fork (`llama.cpp`):** [`mhndayesh/octaquanta-llama.cpp`](https://github.com/mhndayesh/octaquanta-llama.cpp) (`octaquanta` branch — supports any Dense or MoE model generically)
- **Strata inference runtime fork:** [`mhndayesh/octaquanta-Strata`](https://github.com/mhndayesh/octaquanta-Strata) (`odce8-q4lite` branch — native `.strata v1.1` runtime with AMD ROCm/HIP, NVIDIA CUDA, Intel Arc SYCL, Apple Silicon Metal, and CPU support; up to **160.6 t/s** avg16 decode, **3,177 t/s** prefill on 1× RX 9070 XT, **16/16 (0 loops)** across all 4 `v5` variants)
- **Pre-quantized models (Hugging Face Collection):** [`mhndayesh/octaquanta`](https://huggingface.co/collections/mhndayesh/octaquanta) *(one repository per base model holding all its OctaQuanta variants)*
- **AI Agent Setup Prompt & Cross-Vendor Guide:** [`AGENT_SETUP.md`](AGENT_SETUP.md) *(copy-paste prompt for Claude Code / Cursor / Codex / Antigravity to auto-setup any GPU or CPU)*
- **Underlying research & ODC paper:** [`mhndayesh/AtomODM-on-demand-construct`](https://github.com/mhndayesh/AtomODM-on-demand-construct)
- Keeping the Python quantization & export pipeline separate from the C/C++/HIP/CUDA `llama.cpp` fork keeps the inference runtime lean and easy to rebase onto upstream `ggml-org/llama.cpp`.

## Available OctaQuanta Models

| Base Model | Type | Format | OctaQuanta Variants | Hugging Face Repo |
| --- | --- | --- | --- | --- |
| **`Qwen4-35B-A3B`** | MoE (`35B-A3B`) | GGUF (`llama.cpp`) | 5 Tier 2 (`v5`) variants (9 folders: `Q5_K`, `_mtp25`, + `qwen4_v5_ultra`) | [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) |
| **`Qwen4-35B-A3B`** | MoE (`35B-A3B`) | Strata (`.strata v1.1`) | 5 Tier 2 (`v5`) `.strata` variants (incl. `qwen4_v5_ultra`) + shared PLE & MTP | [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) |

## How OctaQuanta (`ODCE8`) Works
1. **Kronecker `RHT` Rotation** — spreads outlier weights evenly across blocks in `O(d log d)` with zero extra matrix memory.
2. **8D Lattice & Trellis Quantization** — Tier 1 packs 8 rotated weights into 24-bit (`E8/8E8`, `3.03125 bpw`) or 16-bit (`E8/4E8`, `2.03125 bpw`) Voronoi points; Tier 2 adds Gaussian-matched **QuIP# `E8P12`** (`2.0 bpw`, `65,536/65,536` unique points) and **QTIP TCQ** (`2.5` & `3.0 bpw`, `S=256` trellis + `256 B` Gaussian LUT).
3. **Optional Low-Rank FP16 `H-SVD` Residual** — restores top singular directions for sensitive dense projections (`y = RHT_inv(W_e8 @ RHT(x)) + A @ B @ x`).
4. **Native Fused Runtime** — exports standard GGUF v3 shards with `odce8.rht_signs.<dim>`, `.odc_a`/`.odc_b`, and optional mixed-tier `.weight_2b` expert splits consumed automatically by `octaquanta-llama.cpp`.

## Algorithmic Upgrades & Fixes (Tier 1 & Tier 2)

Every upgrade below was verified by controlled A/B audits (`audits/t002..t010_*.json`, `audits/t020_qwen4_v5_*.json`) and `python -m tests.test_verify`.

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
- **Drop-In `v5` Quality Upgrades (`T-020`, Zero Size / Format / Runtime Change):**
  - **Multi-domain train-only calibration (`calib_utils.py`):** `256×512 = 131,072` tokens (~70% WikiText-103 train, ~15% GSM8K train, ~15% code/SQL/JSON/math/chat) with dataset-relative split filtering, full-offset short-row sampling, and optional `pyarrow` guard.
  - **Alternating scale/CD (`alt_rounds=2`):** Runs alternating `(Hessian scale refit ↔ CD)` sweeps finishing with an exact scale polish in `qtip_hip.py` and `e8p_hip.py`.
  - **Shared `pack_single_expert` (`qtip_gpu_worker.py`):** Routing-weighted Hessians (`route_weight_hessian=True`) + sequential `gate/up → down` QEP (`qep_alpha=0.75`).
  - **Jacobian `Mix` knapsack (`build_qwen4_strata_v2.py`) + 4-bucket exporter (`export_odce8_qwen4_gguf.py`):** Flipped `Mix` from `v4` (`154` `down_proj` at `QTIP-3.0`) to `v5` (`4,832` `down_proj` at `QTIP-3.0`), cutting `Mix` WT2 PPL from `7.4689 → 7.3310`.
- **Hessian-calibrated `blk.40` MTP (`calibrate_mtp.py`):** Quantizes `blk.40` directly from FP8 → `QTIP-2.5` using real L39 activations (`-283.12 MB` VRAM, `54.0–67.0%` acceptance on `_mtp25`).
- **`qwen4_v5_ultra` 4-Bit `S4_K` + Dual-GPU EP + 13-Arch AMD Verification (`T-022`):**
  - Added `octaquanta/s4k_hip.py` (`s4k_gptq_panel64_f32`, `code 4` / `GGML_TYPE_ODCE8_S4K=50`, `134 B/256 w`, **`w_rel=4.945%`**) and wired `s4k` into worker/builder/exporter (`audits/t022_dual_gpu_ep_and_ultra.json`).
  - Built **`qwen4_v5_ultra`** (`19.92 GB` `.strata`, `20.26 GB` s1 + `11.52 GB` s2 GGUF): exact 60-chunk **WikiText-2 PPL = `7.1832 ± 0.15620` — beats Official `Qwen4-35B-A3B-FP8` (`7.2061`) by `-0.0229`**.
  - Added Dual-GPU Expert-Parallel MoE `--ep-gpu2` in `octaquanta-Strata` (direct P2P on Linux ROCm/CUDA & Windows NVIDIA CUDA; use `--gpu2 1` on Windows ROCm WDDM) and expanded `tests.test_verify` `[7/7]` to **13 AMD generations (`65/65 hiprtc PASS`, `gfx906..gfx1201`)**.

## Visual Benchmarks (`Qwen4-35B-A3B` — Tier 2 `v5` vs. Official BF16 & FP8)

Measured live with zero manual `STRATA_*` / `ODCE8_*` env vars on AMD Radeon RX 9070 XT (`gfx1201`, ROCm/HIP). Raw JSON audits: [`audits/t022_dual_gpu_ep_and_ultra.json`](audits/t022_dual_gpu_ep_and_ultra.json), [`audits/t020_qwen4_v5_all4_bench.json`](audits/t020_qwen4_v5_all4_bench.json), [`audits/t020_qwen4_v5_l0_ablation.json`](audits/t020_qwen4_v5_l0_ablation.json), [`audits/qwen4_v4_all4_ppl.json`](audits/qwen4_v4_all4_ppl.json) *(Official FP8 baseline `7.2061`)*.

![Qwen4-35B-A3B Quality vs Size](assets/benchmarks/bench_quality_vs_size.png)

![Strata-odce8 Speed Benchmarks](assets/benchmarks/bench_strata_speed.png)

![octaquanta-llama.cpp Speed Benchmarks](assets/benchmarks/bench_llamacpp_speed.png)

### Quick Variant Picker (`v5`)
- **`qwen4_v5_e8p12` (`11.86 GB` `.strata` / `12.49 GB` GGUF s1):** Fastest & smallest (**`160.6 t/s`** avg16 Strata MTP, **`3,177 t/s`** `pp512`, `100.2 t/s` `llama.cpp` MTP `Q5_K`, **`7.489`** WT2 PPL — **`-44.1%` gap vs FP8** over `v4`!).
- **`qwen4_v5_mix_e8p12_qtip30` (`13.71 GB` / `14.34 GB` s1):** Best 1× 16 GB all-rounder (`123.7 t/s` `tg128` Strata MTP, `94.1 t/s` `llama.cpp` plain / **`98.3 t/s`** MTP2 `Q5_K`, **`7.331`** WT2 PPL — beats `v4 QTIP-2.5`!).
- **`qwen4_v5_qtip25` (`13.88 GB` / `14.51 GB` s1):** Best single-GPU perplexity & `llama.cpp` prefill (**`7.284`** WT2 PPL after `T-023`, **`+1.08%`** vs FP8; **`2,223 t/s` `pp512`**, **`98.2 t/s` plain / `100.4 t/s` `_mtp25`** on `llama.cpp`, `245 GB/s` microbench BW on Strata `T-023`!).
- **`qwen4_v5_qtip30` (`15.89 GB` / `16.52 GB` s1):** Near-lossless (**`7.216`** WT2 PPL after `T-023`, **`+0.14%`** vs FP8, 40L `w_rel=6.454%`; now fits cleanly on Strata 1× 16 GB at **`2,670 t/s` `pp512` / `84.8` plain / `109.7` MTP2**; `2,011 t/s` `pp512` fresh / `76.4` plain / `65.8` `_mtp25` on `llama.cpp` 2× 16 GB `-sm layer`).
- **`qwen4_v5_ultra` (`19.92 GB` / `20.26 GB` s1, `S4_K` 4-bit):** **Beats Official FP8** (**`7.178`** WT2 PPL after `T-024`, **`-0.39%`** vs FP8, 40L `w_rel=4.945%`; **`184.7 t/s` MTP `--spec 3`** / `91.6` plain / `2,626` `pp512` on Strata 2× 16 GB `--gpu2 1` with **32/32 exact match**, **`2,184 t/s` `pp512` / `85.1` plain / `79.9` MTP2** on `llama.cpp` 2× 16 GB `-sm layer`).
- **GGUF MTP flavors:** **`_mtp25`** (Hessian-calibrated `QTIP-2.5 blk.40`, `-283 MB` VRAM, **wins MTP acceptance on `Mix`, `QTIP-2.5`, & `QTIP-3.0`**) vs **`Q5_K blk.40`** (default folder, fastest on `E8P12`).

---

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

### 5. Build & Export Tier 2 (`v5`) Models (`.strata v1.1` + GGUF `47/48/49`)

```bash
# Build any Tier 2 v5 .strata model (e8p12 | qtip25 | qtip30 | mix_e8p12_qtip30 | s4k)
octaquanta-build-strata-v2 \
  --codec mix_e8p12_qtip30 \
  --trunk-strata <path/to/trunk-int8.strata> \
  --out ./checkpoints/strata_v5/qwen4_v5_mix_e8p12_qtip30.strata \
  --worker-gpu 1 --cd-sweeps 2 --alt-rounds 2 --qep-alpha 0.75

# Hessian-calibrate blk.40 MTP head directly from FP8 -> QTIP-2.5 (-283 MB VRAM)
octaquanta-calibrate-mtp \
  --src <path/to/Qwen4-35B-A3B-FP8> \
  --h-l39 ./checkpoints/strata_v5/mix_e8p12_qtip30_work/h_cur_after_L39.pt \
  --calib-ids ./checkpoints/strata_v5/mix_e8p12_qtip30_work/calib_ids.pt \
  --out ./checkpoints/strata_v5/mtp_qtip25_calibrated.npz

# Stream-export .strata -> 2-shard GGUF v3 (types 47/48/49; inject calibrated blk.40 MTP)
octaquanta-export-gguf \
  --from-strata ./checkpoints/strata_v5/qwen4_v5_mix_e8p12_qtip30.strata \
  --out-dir ./checkpoints/gguf_v5 \
  --out-name qwen4_v5_mix_e8p12_qtip30_mtp25 \
  --src-gguf <path/to/reference-qwen4.gguf> \
  --ple-gguf <path/to/Qwen4-35B-A3B-PLE-Q4_0.gguf> \
  --mtp-calibrated ./checkpoints/strata_v5/mtp_qtip25_calibrated.npz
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
| `octaquanta/s4k_hip.py` | 4-bit RHT+GPTQ `S4_K` packer (`code 4` / GGML `50`, `qwen4_v5_ultra`, `134 B/256 w`) + CPU fallback |
| `octaquanta/qtip_gpu_worker.py` | Shared `pack_single_expert` (routing-weighted Hessians, sequential QEP, `alt_rounds=2`) + isolated single-GPU worker subprocess |
| `octaquanta/calibrate_mtp.py` | Hessian-calibrated FP8 → `QTIP-2.5` quantizer for Qwen4's native `blk.40` MTP draft layer (`-283 MB` VRAM) |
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
