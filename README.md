# OctaQuanta

![Status: Experimental](https://img.shields.io/badge/status-experimental-orange)

> [!WARNING]
> **Experimental:** OctaQuanta (`ODCE8`) is under active development. GGUF tensor layouts, quantization presets, and benchmarks may evolve.

Companion Python toolkit for **OctaQuanta (`ODCE8`)** — an **architecture-general** 2-bit (`E8/4E8`) and 3-bit (`E8/8E8`) E8 Voronoi lattice vector quantization pipeline with matrix-free Kronecker Randomized Hadamard Transform (`RHT`), optional low-rank FP16 `H-SVD` residuals, streaming GGUF v3 export, and metadata rebranding.

- **Inference runtime fork (`llama.cpp`):** [`mhndayesh/octaquanta-llama.cpp`](https://github.com/mhndayesh/octaquanta-llama.cpp) (`octaquanta` branch — supports any Dense or MoE model generically)
- **Strata inference runtime fork:** [`mhndayesh/octaquanta-Strata`](https://github.com/mhndayesh/octaquanta-Strata) (`odce8-q4lite` branch — native `.strata v1.1` runtime with AMD ROCm/HIP, NVIDIA CUDA, Intel Arc SYCL, Apple Silicon Metal, and CPU support; up to **128.2 t/s** avg / **153.1 t/s** peak on 1× RX 9070 XT)
- **Pre-quantized models (Hugging Face Collection):** [`mhndayesh/octaquanta`](https://huggingface.co/collections/mhndayesh/octaquanta) *(one repository per base model holding all its OctaQuanta variants)*
- **Underlying research & ODC paper:** [`mhndayesh/AtomODM-on-demand-construct`](https://github.com/mhndayesh/AtomODM-on-demand-construct)
- Keeping the Python quantization & export pipeline separate from the C/C++/HIP/CUDA `llama.cpp` fork keeps the inference runtime lean and easy to rebase onto upstream `ggml-org/llama.cpp`.

## Available OctaQuanta Models

| Base Model | Type | Format | OctaQuanta Variants | Hugging Face Repo |
| --- | --- | --- | --- | --- |
| **`Qwen4-35B-A3B`** | MoE (`35B-A3B`) | GGUF (`llama.cpp`) | 5 variants (`OQ2_3_Compact` 22 GiB → `OQ3_HQ` 34 GiB, 1× 16 GB GPU) | [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) |
| **`Qwen4-35B-A3B`** | MoE (`35B-A3B`) | Strata (`.strata v1.1`) | 5 variants (`OQ2_3_Compact` 13.36 GB + 4× `OQ3` 15.89 GB + shared PLE & MTP) | [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) |

## How OctaQuanta (`ODCE8`) Works
1. **Kronecker `RHT` Rotation** — spreads outlier weights evenly across blocks in `O(d log d)` with zero extra matrix memory.
2. **8D E8 Voronoi Lattice Quantization** — jointly packs 8 rotated weights into 24-bit (`E8/8E8`, `3.03125 bpw`) or 16-bit (`E8/4E8`, `2.03125 bpw`) lattice points with GPTQ error feedback.
3. **Optional Low-Rank FP16 `H-SVD` Residual** — restores top singular directions for sensitive dense projections (`y = RHT_inv(W_e8 @ RHT(x)) + A @ B @ x`).
4. **Native Fused Runtime** — exports standard GGUF v3 shards with `odce8.rht_signs.<dim>`, `.odc_a`/`.odc_b`, and optional mixed `2B`/`3B` `.weight_2b` expert splits consumed automatically by `octaquanta-llama.cpp`.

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
| **`qwen4_v4_qtip25`** (`2.5 bpw`) | `13.88` | `13.25` | `10.03%` | **`7.3402 ± 0.1602`** | `+0.1341` (`+1.86%`) | `+0.1774` | `141.8 t/s` (`15/16`) | `96.55` / `100.17 t/s` (`Q5_K`) |
| **`qwen4_v4_mix_e8p12_qtip30`** | `13.71` | `13.09` | **`7.75%`** | `7.4689 ± 0.1619` *(S-004 32k)* | `+0.2628` (`+3.65%`) | `+0.3061` | `170.7 t/s` (`16/16`) | `98.99` / **`112.05 t/s`** (`Q5_K`) |
| **`qwen4_v4_e8p12`** (`2.0 bpw`) | **`11.86`** | **`11.37`** | `14.28%` | `7.7112 ± 0.1688` | `+0.5051` (`+7.01%`) | `+0.5484` | **`173.0 t/s`** (`16/16`, `pp512=3724`) | **`100.40`** / `106.63 t/s` |

- **`S-004` tiered 32k `lm_head`** had zero PPL loss on `Mix` (`7.4689 ± 0.1619` vs full `Q8_0` head `7.4785 ± 0.1624`).
- **Every Tier 2 model beats all Tier 1 `OQ*` models** on WikiText-2 PPL at smaller size and higher speed (e.g., `QTIP-3.0` `7.2318` vs old `OQ3_HQ` `7.5018`; `QTIP-2.5` `7.3402` vs old `OQ2_3_Compact` `8.0946`; even 2.0-bit `E8P12` `7.7112` beats old `OQ2_3_Compact` by `-0.38` PPL).

### Notes & Recommendations

- **INT8 dictionary advantage:** Keeping the embedding / `lm_head` dictionary in `INT8` (`OQ3_UltraSmall` `7.5750` PPL, `OQ3_Balanced` `7.5597` PPL) saves **`~0.28–0.30` PPL** over the `INT4` dictionary in `OQ3_Light` (`7.8506` PPL).
- **Variant selection:** **`OQ3_HQ`** for best quality (`+4.7%` PPL vs `UD-Q4_K_M`, `92.9 t/s` GSM8K); **`OQ3_UltraSmall`** for best disk-size-to-quality ratio (`21.87 GiB`, `49/50` = `98.0%` GSM8K); **`OQ3_Balanced`** for balanced 3-bit quality/speed; **`OQ2_3_Compact`** for lowest active VRAM (`12.45 GB`) and highest single-GPU headroom (`99.93 t/s` MTP(2) peak).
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
| `octaquanta/e8_fused_hip.py` | Fused 3-bit `E8/8E8` Voronoi packer and kernels |
| `octaquanta/e8_2bit_hip.py` | Fused 2-bit `E8/4E8` Voronoi packer and kernels |
| `octaquanta/odc_e8_runtime.py` | Matrix-free Kronecker RHT utilities and embedding quantizers |
| `octaquanta/qwen4_fast_attn_hip.py` | Fast attention helpers for Qwen4 calibration |
| `octaquanta/odc_qwen4_runtime.py` | CPU-resident Engram/PLE lookup and Qwen4 runtime helpers |
| `octaquanta/convert_8bit_to_odc_e8.py` | Safetensors streaming reader, FP8 block detection, and H-SVD decomposition |
| `octaquanta/convert_qwen4_35b_to_odc_e8.py` | 1-layer-at-a-time streaming `Qwen4-35B-A3B-FP8` → `ODCE8` converter |
| `octaquanta/build_qwen4_35b_all5.py` | Single-pass producer for all 5 `Qwen4-35B-A3B` OctaQuanta variants |
| `octaquanta/export_odce8_qwen4_gguf.py` | Streaming GGUF v3 exporter (`ODCE8_3B`, `ODCE8_2B`, `ODCE8_3B_128`, RHT signs, H-SVD, MTP) |
| `octaquanta/rebrand_octaquanta_gguf.py` | Streaming 64 MiB atomic GGUF v3 metadata rewriter & verifier |

## License

See [LICENSE](LICENSE) (`MITNC-1.0`).
