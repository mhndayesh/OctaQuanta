# OctaQuanta

![Status: Experimental](https://img.shields.io/badge/status-experimental-orange) [![HF Collection](https://img.shields.io/badge/Hugging%20Face-Collection-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/collections/mhndayesh/octaquanta) [![HF Qwen4 GGUF](https://img.shields.io/badge/HF-Qwen4--35B%20GGUF-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) [![HF Qwen4 Strata](https://img.shields.io/badge/HF-Qwen4--35B%20Strata-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) [![HF Muse-1.5 GGUF](https://img.shields.io/badge/HF-Muse--1.5--30B%20GGUF-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF) [![HF Muse-1.5 Strata](https://img.shields.io/badge/HF-Muse--1.5--30B%20Strata-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata) [![GitHub Strata Fork](https://img.shields.io/badge/GitHub-octaquanta--Strata-181717?logo=github)](https://github.com/mhndayesh/octaquanta-Strata) [![GitHub llama.cpp Fork](https://img.shields.io/badge/GitHub-octaquanta--llama.cpp-181717?logo=github)](https://github.com/mhndayesh/octaquanta-llama.cpp)

![OctaQuanta (ODCE8) Tier 2 v5](assets/benchmarks/octaquanta_v5_hero.png)

> [!WARNING]
> **Experimental:** OctaQuanta (`ODCE8`) is under active development. GGUF tensor layouts, quantization presets, and benchmarks may evolve.

> [!NOTE]
> **AMD CDNA, RDNA1, RDNA2 & RDNA3/3.5 Support (`T-021`/`T-022`) — No Real Non-RDNA4 Benchmarks Yet:**
> Codepath, build, and **13-arch `hiprtc` cross-compile support (`65/65 PASS`)** covers **AMD CDNA** (`gfx906`, `gfx90a`, `gfx942`), **RDNA1** (`gfx1010`), **RDNA2** (`gfx1030`–`gfx1036`, RX 6600–6950 XT), and **RDNA3 / RDNA3.5** (`gfx1100`–`gfx1103`, `gfx1151`, RX 7600–7900 XTX, Strix Halo) using the **exact same `v5` `.strata` and `.gguf` model files** (`sdot4` / LDS-tiled `dp4a` prefill on RDNA2, dual-arch `WMMA` on RDNA3/3.5, `float16` safe default on `gfx10*`).
> **Limitation:** **No real RDNA1/2/3 or CDNA hardware benchmarks have been measured yet** — all published live speed and PPL numbers were measured on **AMD RDNA4 (`RX 9070 XT`, `gfx1201`)**. Other arches were verified via cross-compilation, ISA inspection, host-emulated WMMA fragment tests, and forced-kernel execution on RDNA4. Community benchmark reports are welcome.

Companion Python toolkit for **OctaQuanta (`ODCE8`)** — an **architecture-general** low-bit vector & trellis quantization pipeline (**Tier 1:** 2-bit `E8/4E8` & 3-bit `E8/8E8` E8 Voronoi; **Tier 2:** Gaussian-matched `QuIP# E8P12`, `QTIP-2.5` & `QTIP-3.0` TCQ, and sensitivity-knapsack `Mix`) with matrix-free Kronecker Randomized Hadamard Transform (`RHT`), optional low-rank FP16 `H-SVD` residuals, streaming GGUF v3 export, and metadata rebranding.

- **Inference runtime fork (`llama.cpp`):** [`mhndayesh/octaquanta-llama.cpp`](https://github.com/mhndayesh/octaquanta-llama.cpp) (`octaquanta` branch — supports Dense, MoE, and DeepSeek MLA models generically with Block-256 RHT & GeGLU across **4 native GPU backends + CPU**: AMD ROCm/HIP, NVIDIA CUDA/IMMA, Apple Silicon Metal, Intel Arc SYCL, and CPU)
- **Strata inference runtime fork:** [`mhndayesh/octaquanta-Strata`](https://github.com/mhndayesh/octaquanta-Strata) (`odce8-q4lite` branch — native `.strata v2` & `.strata v1.1` runtime for Dense, MoE, DeepSeek MLA, and Qwen4 across AMD ROCm/HIP, NVIDIA CUDA, Intel Arc SYCL, Apple Silicon Metal, and CPU; up to **`5,548 t/s` `pp512` / `195.8 t/s` MTP / `175.3 t/s` @ 16K** on `e8p12`, `105/105` 3K/8K/16K memo checks passed, and `14/14` MTP greedy parity verified across all 7 `Qwen4-35B-A3B v5` variants)
- **Pre-quantized models (Hugging Face Collection):** [`mhndayesh/octaquanta`](https://huggingface.co/collections/mhndayesh/octaquanta) *(one repository per base model holding all its OctaQuanta variants)*
- **AI Agent Setup Prompt & Cross-Vendor Guide:** [`AGENT_SETUP.md`](AGENT_SETUP.md) *(copy-paste prompt for Claude Code / Cursor / Codex / Antigravity to auto-setup any GPU or CPU)*
- **Underlying research & ODC paper:** [`mhndayesh/AtomODM-on-demand-construct`](https://github.com/mhndayesh/AtomODM-on-demand-construct)
- Keeping the Python quantization & export pipeline separate from the C/C++/HIP/CUDA `llama.cpp` fork keeps the inference runtime lean and easy to rebase onto upstream `ggml-org/llama.cpp`.

## Supported Model Architectures (`.strata v2` & GGUF)

Use **`octaquanta-quantize`** (`python -m octaquanta.quantize_model`) to quantize **any** local Hugging Face checkpoint in the families below directly into `.strata v2` (`schema_version=2`), GGUF v3 (types `47–50`), or both:

| Category | Families (`model_type`) | Attention / Norm | FFN / Routing | Runtime |
| --- | --- | --- | --- | --- |
| **Dense** | `llama`, `mistral`, `qwen2`, `smollm3`, `qwen3`, `gemma2`, `gemma3`, `muse_glimmer` | GQA (optional QK-norm, `attn_gate`, `embed_norm`, `post_norm_eps`, softcap, SWA, NoPE, RoPE scaling), `rmsnorm` / `rmsnorm_plus1` | `dense_swiglu` / `dense_geglu` | `.strata v2` (`octaquanta-Strata`) & GGUF (`octaquanta-llama.cpp`) |
| **Generic MoE** | `qwen3_moe`, `mixtral` | GQA (QK-norm on Qwen3-MoE, SWA on Mixtral) | `moe_swiglu` (`softmax` top-k, uniform or mixed codecs) | `.strata v2` & GGUF |
| **DeepSeek MLA** | `deepseek_v2`, `deepseek_v3` | Absorbed MLA (`c_kv \| k_pe` latent cache, interleaved RoPE) | Leading dense layers + `sigmoid_bias`/grouped top-k MoE + shared expert | `.strata v2` & GGUF |
| **Hybrid MoE+GDN+PLE** | `qwen4_moe` (`Qwen4-35B-A3B` flagship) | GDN + QSA + 4-stream HC + PLE/Engram | `moe_swiglu` + MTP (`blk.40`) | `.strata v1.1` & GGUF |

## Published Flagship Models (Hugging Face)

Below is our published flagship benchmark suite. Any other supported Dense, MoE, or MLA model above can be quantized locally with `octaquanta-quantize`.

| Base Model | Type | Format | OctaQuanta Variants | Hugging Face Repo |
| --- | --- | --- | --- | --- |
| **`Qwen4-35B-A3B`** | MoE (`35B-A3B`) | GGUF (`llama.cpp`) | 7 Tier 2 (`v5`) variants (11 folders: 4×2 + `fast_mix`, `ultra_lite`, `ultra`) | [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) |
| **`Qwen4-35B-A3B`** | MoE (`35B-A3B`) | Strata (`.strata v1.1`) | 7 Tier 2 (`v5`) `.strata` variants (incl. `fast_mix`, `ultra_lite`, `ultra`) + shared PLE & MTP | [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) |
| **`Muse-Glimmer-1.5-30B`** | Dense (`30B`) | GGUF (`llama.cpp`) | 5 `e4l4` variants (`s4k`, `qtip30`, `qtip_mix`, `qtip25`, `e8p12`) + `mmproj-F16` | [`mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF) |
| **`Muse-Glimmer-1.5-30B`** | Dense (`30B`) | Strata (`.strata v2`) | 5 `.strata v2` variants (`s4k`, `qtip30`, `qtip_mix`, `qtip25`, `e8p12`) + tokenizer/config | [`mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata) |

## How OctaQuanta (`ODCE8`) Works
1. **Block-256 & Kronecker `RHT` Rotation** — spreads outlier weights evenly across blocks in `O(d log d)` with zero extra matrix memory. **Block-256 RHT** (`odce8.rht_block_size = 256`, `1 KiB` LDS) supports *any* projection dimension divisible by 256 (with legacy full-dim `m ∈ {1, 3} × 2^k` RHT retained for `.strata v1.1` compatibility).
2. **8D Lattice & Trellis Quantization** — Tier 1 packs 8 rotated weights into 24-bit (`E8/8E8`, `3.03125 bpw`) or 16-bit (`E8/4E8`, `2.03125 bpw`) Voronoi points; Tier 2 adds Gaussian-matched **QuIP# `E8P12`** (`2.0 bpw`, `65,536/65,536` unique points), **QTIP TCQ** (`2.5` & `3.0 bpw`, `S=256` trellis + `256 B` Gaussian LUT), and 4-bit **`S4_K`** (`4.1875 bpw`, `134 B/256 w`).
3. **Optional Low-Rank FP16 `H-SVD` Residual** — restores top singular directions for sensitive dense projections (`y = RHT_inv(W_e8 @ RHT(x)) + A @ B @ x`).
4. **Native Fused Runtime** — exports both **`.strata v2`** (`schema_version=2`, for `octaquanta-Strata`) and standard **GGUF v3** shards with `odce8.rht_block_size`, `odce8.rht_signs.<dim>`, `.odc_a`/`.odc_b`, and optional mixed-tier `.weight_2b` expert splits consumed automatically by `octaquanta-llama.cpp`.

## Algorithmic Upgrades & Fixes (Tier 1 & Tier 2)

Every upgrade below was verified by controlled A/B audits, [`audits/t025_all_models_master_verify.json`](audits/t025_all_models_master_verify.json), [`audits/t026_tuning_fa_kv4_all7.json`](audits/t026_tuning_fa_kv4_all7.json), and `python -m tests.test_verify`.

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
  - Added `octaquanta/s4k_hip.py` (`s4k_gptq_panel64_f32`, `code 4` / `GGML_TYPE_ODCE8_S4K=50`, `134 B/256 w`, **`w_rel=4.945%`**) and wired `s4k` into worker/builder/exporter.
  - Built **`qwen4_v5_ultra`** (`19.92 GB` `.strata`, `20.26 GB` s1 + `11.52 GB` s2 GGUF): exact 60-chunk **WikiText-2 PPL = `7.1832 ± 0.15620` — beats Official `Qwen4-35B-A3B-FP8` (`7.2061`) by `-0.0229`**.
  - Added Dual-GPU Expert-Parallel MoE `--ep-gpu2` in `octaquanta-Strata` (direct P2P on Linux ROCm/CUDA & Windows NVIDIA CUDA; use `--gpu2 1` on Windows ROCm WDDM) and expanded `tests.test_verify` `[7/7]` to **13 AMD generations (`65/65 hiprtc PASS`, `gfx906..gfx1201`)**.
- **Vectorized `QTIP` + `S4_K` SWAR + Promoted `fast_mix` & `ultra_lite` (`T-023`..`T-025`):**
  - `T-023`: 16 KiB `uint16_t` pair-LUT for `QTIP-2.5` decode (`46.3 → 34.5 µs` / `245 GB/s` in Strata) + 256 B LDS Gaussian LUT for prefill.
  - `T-024`: SWAR `S4_K` unpack + templated `WMMA_I8<WT_FIXED>` prefill (`+23.5–25.8%` `llama.cpp` `pp512`), `octaquanta/assemble_mix_strata.py` splicer, and `Ultra --spec 3` (`184.7 → 190.7 t/s`).
  - `T-025`: Master 7-model verification (`audits/t025_all_models_master_verify.json`) — **all 7 passed `28/28` Strata prompts (`5/5` needles @ `3,230` tokens)** and **`21/21` `llama.cpp` short/med + `7/7` `5/5` needles**. Promoted **`qwen4_v5_fast_mix`** (`13.71 GB`, **`109.9 t/s` `llama.cpp` MTP2 / `177.7 t/s` Strata**) and **`qwen4_v5_ultra_lite`** (`17.47 GB`, **PPL `7.199`, beats FP8!**).
- **WDDM Cliff Fix, 16K Auto-`k8v4`, Flash Attention 4-bit/8-bit KV & All-7 8K/16K Verification (`T-026`):**
  - Added automatic Windows WDDM VRAM headroom (`min(1920 MiB, 12% VRAM)`, override `--vram-reserve` / `STRATA_WIN_WDDM_RESERVE_MB=0`) + 16 GB MTP default chunk `512` + 16K auto-`--kv k8v4` in `Strata-odce8` (`q4_main.cpp`), eliminating the `2 t/s` eviction cliff on `Fast-Mix`, `Mix`, and `QTIP-2.5` with zero manual flags.
  - Guarded `specmoeoff` and Blackwell `bw_verify_moe` off ODCE8 (`!m_->odce8_rht`), vectorized `uint4` aligned `e8p12_tab`/`qtip_lut` loads (`q4_moe.cu`, `odce8.cu`), and enabled/verified all 10 valid `llama.cpp` Flash Attention KV pairs (`f16`, `bf16`, `q8_0`, `q8_0-q4_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `f16-q8_0`, `q8_0-f16`).
  - Full methodology, reproducible script, JSON & sanitized logs: [`audits/t026_logs/README.md`](audits/t026_logs/README.md) · [`benchmarks/bench_t026_all7_fa_kv.py`](benchmarks/bench_t026_all7_fa_kv.py) · [`audits/t026_tuning_fa_kv4_all7.json`](audits/t026_tuning_fa_kv4_all7.json).
  - **All 7 models passed `5/5` buried needles at 3K (`3,218`), 8K (`7,135`), and 16K (`14,855`) tokens on both engines (`0` echoes, `0` loops).**
- **Multi-Architecture `ArchAdapter`, Universal Quantizer & `.strata v2` (`T-028`):**
  - Added `octaquanta/arch_adapters.py`, `octaquanta/quantize_model.py` (`octaquanta-quantize` CLI), and `octaquanta/strata_v2_writer.py` (`schema_version=2`, ZSTD manifest, Section 1 trunk + Section 3/4 16 KiB-aligned MoE slabs) covering Dense (`llama`, `mistral`, `qwen2`, `smollm3`, `qwen3`, `gemma2`, `gemma3`), Generic MoE (`qwen3_moe`, `mixtral`), and DeepSeek MLA (`deepseek_v2`, `deepseek_v3`) with zero regression on Qwen4 `v1.1`.
  - Added **Block-256 RHT** & **GeGLU** across `OctaQuanta`, `Strata-odce8` (CUDA/HIP/SYCL/Metal + generic Dense/MoE/MLA runner with HIP/CUDA Graphs & `--kv fp16|int8|q4_0`), and `octaquanta-llama.cpp` (CPU/CUDA/HIP + LoRA/cur_rot guards). Verified `tests.test_arch_adapters` (`9/9 PASS`), `tests.test_verify` (`8/8 PASS`, `65/65 hiprtc`), `Strata-odce8` Tests A–S `ALL PASS`, and `16/16 EXACT` token parity across `qwen3_1.7b_s4k`, `qwen3_moe_s4k`, and `deepseek_v3_s4k`.
- **RDNA4 `gfx1201` Prefill Optimization Pass, Signed `q4_0` KV WMMA Fix & CodeRabbit Hardening (`T-029`, `v0.4.1`):**
  - Enabled RDNA4 fast prefill defaults in `Strata-odce8` (`STRATA_Q4_PF_I8=2`, `hc_read_prefill_halo`, `gdn_wmma_scan_y16`, fused `k_odce8_{rht,moe_act}_split_i8`, `attn_batch=128`, Windows `gfx12` `STRATA_HIP_WMMA`), fixed signed `block_q4_0.d` scaling (`fabsf(...)`) in `qsa_prompt_attn.cu`, and applied 4 CodeRabbit hardening fixes (`9d0f938`: `STRATA_Q4_PF_I8==1` guard, PLE reuse dim guard, `qkv_tc_ok`/`q_tc_ok` reuse gating, `grouped_tc_*` dim/signs guards; re-review `0` findings).
  - Full all-7 `Strata-odce8` re-benchmark (`audits/t029_all7_strata_prefill.json`, 9-arch fat build `9d0f938`, zero manual env vars): **`e8p12`** up to **`5,174 t/s` `pp512`** (`+100.6%`), **`196.9 t/s` `tg128`**, **`3,963 t/s` 8K prefill**, **`176.7 t/s` @ 16K**; **`ultra`** **`3,028 t/s` `pp512`** (`+76.3%`), **`191.9 t/s` MTP**, **`143.9 t/s` @ 16K**; **`105/105` 3K/8K/16K memo checks passed (`0` echoes, `0` loops)**.
- **Async PLE Prefetch Worker, Compact `Q4_0` GPU Dequant & Pageable WDDM Fix (`T-030`, `v0.4.2`):**
  - Added `PleTable::gather_raw_q4_0(...)` + parameterized GPU `k_ple_q4_0_dequant` (`72 B/row` H2D vs `512 B/row` FP32), persistent `PleBgWorker`, deferred Layer 1 PLE wait, and `eng.hint_next(...)` across all 3 `q4_mtp.cu` prefill loops, plus pageable `std::vector` double buffers & zero-event `ple_decode_host` for `N < 32` decode (`Strata-odce8` `577f9b3` + `fc7208d`, **Tests A–T `ALL PASS`**, `EXACT_IDENTICAL` greedy parity).
  - Full all-7 `Strata-odce8` re-benchmark (`audits/t030_all7_strata_prefill.json`, **`105/105` memo checks passed**): **`e8p12`** **`5,166` plain / `5,548 t/s` MTP `pp512`** (`+17.1%` / `+7.2%` vs `T-029`), **`fast_mix`** **`5,135` plain `pp512`**, **`mix`** **`4,806` plain `pp512`**, **`ultra_lite`** **`4,662` plain / `3,122` MTP `pp512`**, **`ultra`** **`3,140` MTP `pp512`**.
- **`Muse-Glimmer-1.5-30B` Dense Support, Meta `INT4-Q4_K` Dissection & RDNA3/4 Dense Optimizations (`T-031`, `v0.5.0`):**
  - Added `MuseGlimmerAdapter` (52L Dense, `H=6656`, `I=19968`, 16:1 GQA, `attn_gate`, `embed_norm`, `post_norm_eps`, global NoPE + sliding RoPE, RoPE scaling propagation).
  - Packaged `octaquanta/kquant_pack.py` (`--embed-type q4_k`, `--lm-head-type`, `-1.24 GiB` per GGUF so all 5 `e4l4` variants fit 100% in 16 GB VRAM, plus `q4_k`/`q6_k → q8_0` odd-dim fallback) and `QEP` non-SPD `linalg.solve` fallback in `calib_utils.py`.
  - Cross-engine Dense speedups (Block-256 GPU RHT, `64×128`/`128×128` & `32×128` RDNA3/4 INT8 WMMA prefill up to `48.4 TFLOPS`, fused Dense FFN RHT+SwiGLU+RHT, `BK=16` tiled GQA prefill, zero-LDS direct decode GEMV, persistent hardware AutoTune cache upgraded to v4 in `T-035` via `ODCE8_AUTOTUNE`/`STRATA_V2_AUTOTUNE`/`OCTAQUANTA_CACHE_DIR`, and zero Qwen4 `v1.1` MoE edits).
- **4-Vendor Native GPU Support (`T-032`):**
  - **`octaquanta-Strata`:** Added NVIDIA Tensor Core INT8 IMMA (`sm_75..sm_120`, `STRATA_V2_CUDA_IMMA=0` override), Intel Arc SYCL `.strata v2` dispatch (`q4_sy_v2.cpp`), and standalone Apple Silicon Metal runner `strata-v2-metal` (`v2_odce8.metal`, no `metal-cpp` required).
  - **`octaquanta-llama.cpp`:** Added NVIDIA Tensor Core INT8 IMMA (`sm_75+`, `ODCE8_CUDA_IMMA=0` override), Apple Silicon Metal (`ggml-metal/kernels/odce8.metal`, all 7 types `44..50` + 6 ops + `32×32` `simdgroup_float8x8`), Intel Arc SYCL (`ggml-sycl/odce8.{hpp,cpp}`, all 7 types `44..50` + 6 ops + SLM-tiled `32×32` GEMM), and `.github/workflows/octaquanta-4vendor-ci.yml`.
  - *Honest verification status:* **AMD RDNA4 (`gfx1201`)** is live-verified; **NVIDIA IMMA, Apple Metal, and Intel SYCL** are host-emulated math-parity verified & 4-vendor CI-wired (awaiting community hardware validation).
- **Hardening, SHA-256 Integrity, Planar `uint4` WMMA & AutoTune v4 (`T-034` / `T-035`):**
  - `T-034`: Atomic `StreamingGGUFWriter.finalize()`, safe `kquant_pack.py` divides + `tests/test_bugfix_integrity.py` (`OctaQuanta`); FIPS 180-4 SHA-256 verification (`--info --verify` / `STRATA_VERIFY_SHA256=1`), Windows WDDM `<= 18 GiB` `.strata v2` default clamp (`chunk=512, max_ctx=4096`), Metal `.strata v2` & SYCL LUT mutex hardening (`Strata-odce8`); AutoTune `TILE=2` rejection, header validation, 8-iter warmup, atomic `.tmp` + rename, and Windows `hipblas.dll` discovery (`octaquanta-llama.cpp`).
  - `T-035`: Pure 32-bit `__funnelshift_r` QTIP extractors, `BS=512` persistent pair-LUT decode (`dmode=5`), and AutoTune v4 (`strata_v2_v4_*.cfg` / `llama_odce8_v4_*.cfg`) across both engines, plus planar `uint4` RDNA3/4 Dense WMMA, 3-barrier warp-register `FWHT-256`, and `S8_K` Tensor Core prefill (`g_tc_min_n = 16`) in `Strata-odce8 v2` (zero Qwen4 `v1.1` MoE edits).
- **100% Lossless Speedup Stack — Bit-Plane `lm_head`, Default Suffix-Copy, `Tree16` & `DFlash-2` Auto-Detect (`T-037`):**
  - Unlocked lossless Cauchy-Schwarz bit-plane `lm_head` (`vhead_bp`) on AMD HIP RDNA3/4 for both **Qwen4 `v1.1`** (`242.5 MiB`, in-place `lm_head` stream-pack, eliminates old `tiered_head` cold-token loop) and **Muse 1.5 `.strata v2`** (`722.4 MiB`, exact FP32 scale/softcap tie-preserving argmax, auto-skips on `s4k`).
  - Enabled lossless **Suffix-Copy** speculative decode by default on both engines (`STRATA_Q4_SUFFIX=1`, `STRATA_V2_SUFFIX=1`), **1-Graph Zero-Doorbell MTP** + **49K BPE shortlist**, opt-in **`--tree 16`**, adaptive `1024`/`2048` Qwen4 prefill chunks, Windows Clang **AVX2+FMA+F16C** CPU MoE offload, and optional **`DFlash-2` companion auto-detect** (`*.dflash2.strata`) with silent Tier 1 fallback.
  - Hardened with CodeRabbit CLI (16 findings → 2 → **0 remaining**, 128/128 bit-exact greedy parity). Verified on RX 9070 XT: Qwen4 `e8p12` **`105.8–107.4` plain / `196.6–198.5 t/s` MTP2** (and **`5,851 t/s`** plain / **`5,535 t/s`** MTP `pp2048`); Muse 1.5 `.strata v2` **`e8p12` `1,004.1 pp512` / `37.3` plain / `54.2` std / `83.6 t/s` repeating** (`2.24×–2.46×` across all 5 variants!).
- **Cross-Vendor & All-AMD Lossless Speedup Stack + Strict CUDA/ARMv7 Portability (`T-040` / `T-041`, `v0.5.4`):**
  - **1-VGPR odd-symmetric `QTIP` `reglut` (`dmode=6/7`, AutoTune `v5`, `0 B` spill on `gfx1201`)** across CUDA/HIP, Metal, and SYCL; **per-graph `odce8_rht_cache`** in `octaquanta-llama.cpp`; **fused `.strata v2` `norm+RHT+Q8` / `add+norm+RHT+Q8` / `sigmoid_mul+RHT+Q8`**, **`G<=16` GQA KV-read halving**, 2-stage batched argmax, and `k_route_rdna23` in `octaquanta-Strata`.
  - **`2.00×` CPU AVX2/NEON `tg16`** (`e8p12` 28t: `pp64` `34.96 → 39.19`, `tg16` **`0.35 → 0.70`**), single-pass sliding QTIP edge decode, `32×68` Metal/SYCL tiled GEMM padding, and bounded 1-shard safetensors handle cache + pre-import `TORCH_BLAS_PREFER_HIPBLASLT=1` default in `octaquanta/quantize_model.py`.
  - **`T-041` portability polish:** file-scope `alignas(16) __device__ __constant__` QTIP half-LUT arrays for strict `nvcc` compatibility without `--expt-relaxed-constexpr`, and `__aarch64__` guard on `vaddvq_f32` for clean 32-bit ARMv7 fallback.

## Visual Benchmarks (`Qwen4-35B-A3B` — Tier 2 `v5` vs. Official BF16 & FP8)

Measured live with zero manual `STRATA_*` / `ODCE8_*` env vars on AMD Radeon RX 9070 XT (`gfx1201`, ROCm/HIP). Canonical audits & logs: [`audits/t030_all7_strata_prefill.json`](audits/t030_all7_strata_prefill.json), [`audits/t029_all7_strata_prefill.json`](audits/t029_all7_strata_prefill.json), [`audits/t026_logs/README.md`](audits/t026_logs/README.md), [`audits/t026_tuning_fa_kv4_all7.json`](audits/t026_tuning_fa_kv4_all7.json), [`audits/t025_all_models_master_verify.json`](audits/t025_all_models_master_verify.json), and [`audits/unsloth_q4_compare/SUMMARY.md`](audits/unsloth_q4_compare/SUMMARY.md) *(Official FP8 WT2 PPL baseline `7.2061`)*.

![Qwen4-35B-A3B Quality vs Size](assets/benchmarks/bench_quality_vs_size.png)

![Strata-odce8 Speed Benchmarks](assets/benchmarks/bench_strata_speed.png)

![octaquanta-llama.cpp Speed Benchmarks](assets/benchmarks/bench_llamacpp_speed.png)

![Usable 8K and 16K Real-Context Benchmarks](assets/benchmarks/bench_context_8k_16k.png)

### Quick Variant Picker (`v5` — `v0.4.2` / `T-030` Strata & `T-026` `llama.cpp`, 9-Arch Fat Build)
- **`qwen4_v5_e8p12` (`11.86 GB` `.strata` / `12.49 GB` GGUF s1):** Fastest & smallest (Strata **`5,166` plain `pp512`** / `103.9` plain / **`5,548 pp512`** MTP `int8` / **`195.8 t/s`** MTP `fp8` / **`3,944` 8K pf** / `177.0` @ 8K / **`175.3` @ 16K** `auto_16k`; **`T-037` default `e8p12` verified `105.8–107.4` plain / `196.6–198.5 t/s` MTP2 / `5,851` `pp2048`**, bit-exact; `llama.cpp` `102.8` plain / `92.4` @ 8K / `88.6–90.5` @ 16K; **`7.4808`** WT2 PPL `q4_0`).
- **`qwen4_v5_fast_mix` (`13.71 GB` / `14.06 GB` s1, `E8P12 + S4_K`, *promoted*):** Fastest 1× 16 GB all-around (Strata **`5,135` plain `pp512`** / `98.4` plain / **`167.3 t/s`** MTP `q4_0` / `2,488` 8K pf / `139.7` @ 8K / **`143.1` @ 16K** `q4_0`; `llama.cpp` `102.5` plain / `91.8` @ 8K / `86.1` @ 16K; **`7.3622`** WT2 PPL `q8v4`).
- **`qwen4_v5_mix_e8p12_qtip30` (`13.71 GB` / `14.34 GB` s1):** Balanced 1× 16 GB all-rounder (Strata **`4,806` plain `pp512`** / `99.3` plain / **`152.6 t/s`** MTP `q4_0` / `2,405` 8K pf / `136.4` @ 8K / `121.1` @ 16K; `llama.cpp` `96.8` plain / `88.1` @ 8K / `83.6` @ 16K; **`7.3119`** WT2 PPL `q8v4`).
- **`qwen4_v5_qtip25` (`13.88 GB` / `14.51 GB` s1):** Best 1× 16 GB perplexity (Strata **`4,443` plain `pp512`** / `95.4` plain / `125.9` MTP `q4_0` / `111.8` @ 8K / `108.4` @ 16K; `llama.cpp` `94.8` plain / `87.6` @ 8K / `83.9` @ 16K; **`7.2809`** WT2 PPL `q8_0`).
- **`qwen4_v5_qtip30` (`15.89 GB` / `16.52 GB` s1):** **Beats Official FP8** (**`7.1815`** WT2 PPL `q8v4`; Strata 1× spill `141.1 pp512` / `42.3` plain / `40.4–45.8` @ 8K/16K, 2× GPU recommended for peak speed; `llama.cpp` 2× `-sm layer` `74.6` plain / `68.7` @ 8K / `63.1–66.4` @ 16K, `3,314` `pp16384`).
- **`qwen4_v5_ultra_lite` (`17.47 GB` / `17.83 GB` s1, `QTIP-3.0 + S4_K`, *promoted*):** Near-Ultra 2× 16 GB (Strata **`4,662` plain `pp512`** / **`93.0` plain** / **`3,122` MTP `pp512`** / **`188.3 t/s`** `--spec 3` `k8v4` / `2,408` 8K pf / `123.7` @ 8K / **`130.0` @ 16K** `auto_16k`; `llama.cpp` `-sm layer` `84.1` plain / `70.6` @ 8K / `70.9` @ 16K, `3,342` `pp16384`; **`7.2256`** WT2 PPL).
- **`qwen4_v5_ultra` (`19.92 GB` / `20.26 GB` s1, `S4_K` 4-bit):** **Best quality — beats Official FP8** (**`7.1689`** WT2 PPL `q8_0` / `7.1656` `f16` vs FP8 `7.2061`; 2× 16 GB: Strata `4,145` plain `pp512` / **`3,140` MTP `pp512`** / **`186.1 t/s`** `--spec 3` `auto_16k` / `132.8` @ 8K `q4_0` / **`141.8` @ 16K** `auto_16k`; `llama.cpp` `-sm layer` `84.4` plain / `75.9` @ 8K / `72.5–73.9` @ 16K, **`3,434`** `pp16384`).
- **GGUF MTP flavors:** **`_mtp25`** (Hessian-calibrated `QTIP-2.5 blk.40`, `-283 MB` VRAM, **wins MTP acceptance on `Mix`, `QTIP-2.5`, & `QTIP-3.0`**) vs **`Q5_K blk.40`** (default folder, fastest on `E8P12`).

## Dense Benchmark Showcase — `Muse-Glimmer-1.5-30B` (`T-035` / `T-037` / `v0.5.2`)

Verified on `meta-models/Muse-Glimmer-1.5-30B` (27.85B Dense text LM, quantized directly from BF16 with `octaquanta-quantize` — no QAT). All 5 `e4l4` GGUFs fit **100% in 16 GB VRAM** (zero `-ot` CPU offload; use `-ub 512` on Windows 16 GB WDDM), pass **`20/20` needle/coding checks**, and pass **`5/5 graph_parity_64: True`**. `T-035` adds planar `uint4` Dense WMMA + 3-barrier warp FWHT-256 + `S8_K` Tensor Core prefill in `Strata-odce8 v2` and pure 32-bit `__funnelshift_r` QTIP + `BS=512` persistent pair-LUT decode (`dmode=5`) + AutoTune v4 across both engines; `T-037` adds lossless bit-plane `lm_head` (`vhead_bp`) and default Suffix-Copy speculative decode (`128/128` bit-exact across all 5 `.strata v2` variants). Full report: [`benchmarks/T031_MUSE15_REPORT.md`](benchmarks/T031_MUSE15_REPORT.md).

| Variant | Size (GiB) | WikiText-2 `60×512` PPL (KLD / Top-1) | `octaquanta-llama.cpp` 1G (`pp512 / tg128`) | `octaquanta-llama.cpp` 2G (`pp2048 / tg128`) | `Strata-odce8 v2` 1G `T-037` (`pp512 / std / rep`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Meta BF16** | `51.90` | `6.6908` *(base)* | — | — | — |
| **Meta Official `INT4-Q4_K`** | `14.60` | `6.8444` | `1,494.0 / 37.7` | `2,173.2 / 31.2` | — |
| **`muse15_s4k` (`e4l4`)** | **`13.78`** (`-0.82`) | **`6.7764`** *(beats Meta!, `0.027` / `93.6%`)* | `1,176.7 / 37.0` | `1,751.4 / 35.6` | `927.8 / 44.7 / 73.1` *(30.8 plain)* |
| **`muse15_qtip30` (`e4l4`)** | `10.87` (`-3.73`) | `6.9520` (`0.064` / `90.7%`) | `1,038.6 / 29.3` | `1,547.9 / 28.5` | `849.6 / 33.8 / 60.5` *(26.4 plain)* |
| **`muse15_qtip_mix` (`e4l4`)** | `10.19` (`-4.41`) | `7.0435` (`0.086` / `89.0%`) | `1,033.4 / 28.6` | `1,538.8 / 26.1` | `790.7 / 35.0 / 62.0` *(26.0 plain)* |
| **`muse15_qtip25` (`e4l4`)** | `9.42` (`-5.18`) | `7.2505` (`0.124` / `87.0%`) | `1,023.3 / 28.6` | `1,524.4 / 27.4` | `846.4 / 36.3 / 63.0` *(25.6 plain)* |
| **`muse15_e8p12` (`e4l4`)** | **`7.96`** (`-6.64`) | `8.0740` (`0.271` / `80.2%`) | **`1,247.1 / 42.4`** (`+12.5%` vs Meta) | `1,850.3 / 41.9` (`+34.2%` vs Meta) | **`1,004.1 / 54.2 / 83.6`** *(37.3 plain)* |

![Muse-Glimmer-1.5-30B Size & Quality vs. Meta BF16 and INT4-Q4_K](assets/benchmarks/muse15_quality_vs_size.png)

![octaquanta-llama.cpp Muse-Glimmer-1.5-30B Speed vs. Meta INT4-Q4_K](assets/benchmarks/muse15_llamacpp_speed.png)

![Strata-odce8 v2 Muse-Glimmer-1.5-30B Prefill & Decode Progression](assets/benchmarks/muse15_strata_speed.png)

---

## Installation

```bash
pip install -e .
```

> Requires PyTorch (ROCm/HIP, CUDA, or CPU), `numpy`, `safetensors`, `transformers`, and `zstandard`.

## Quickstart

### 1. Quantize Any Supported HF Model (`.strata v2` + GGUF `47/48/49/50`)

```bash
# Works for Dense (llama/mistral/qwen2/smollm3/qwen3/gemma2/gemma3/muse_glimmer),
# MoE (qwen3_moe/mixtral), and DeepSeek MLA (deepseek_v2/deepseek_v3)
octaquanta-quantize \
  --src <path/to/hf-model> \
  --out-dir ./out \
  --name my_model_qtip25 \
  --codec qtip25 \
  --format both
# (--codec: e8p12 | qtip25 | qtip30 | s4k | fast_mix | mix_e8p12_qtip30)
# (--format: gguf | strata | both; --embed-type defaults to q4_k for lightweight GGUF embeddings;
#  add --src-gguf or --llama-dir for vocab/metadata)
```

### 2. Build & Export `Qwen4-35B-A3B` Tier 2 (`v5`) Models (`.strata v1.1` + GGUF `47/48/49/50`)

```bash
# Build any Tier 2 v5 .strata model (e8p12 | qtip25 | qtip30 | mix_e8p12_qtip30 | s4k)
octaquanta-build-strata-v2 \
  --codec mix_e8p12_qtip30 \
  --trunk-strata <path/to/trunk-int8.strata> \
  --out ./checkpoints/strata_v5/qwen4_v5_mix_e8p12_qtip30.strata \
  --worker-gpu 1 --cd-sweeps 2 --alt-rounds 2 --qep-alpha 0.75

# Splice mixed-codec .strata variants (e.g., fast_mix or ultra_lite)
python -m octaquanta.assemble_mix_strata --help

# Hessian-calibrate blk.40 MTP head directly from FP8 -> QTIP-2.5 (-283 MB VRAM)
octaquanta-calibrate-mtp \
  --src <path/to/Qwen4-35B-A3B-FP8> \
  --h-l39 ./checkpoints/strata_v5/mix_e8p12_qtip30_work/h_cur_after_L39.pt \
  --calib-ids ./checkpoints/strata_v5/mix_e8p12_qtip30_work/calib_ids.pt \
  --out ./checkpoints/strata_v5/mtp_qtip25_calibrated.npz

# Stream-export .strata -> 2-shard GGUF v3 (types 47/48/49/50; inject calibrated blk.40 MTP)
octaquanta-export-gguf \
  --from-strata ./checkpoints/strata_v5/qwen4_v5_mix_e8p12_qtip30.strata \
  --out-dir ./checkpoints/gguf_v5 \
  --out-name qwen4_v5_mix_e8p12_qtip30_mtp25 \
  --src-gguf <path/to/reference-qwen4.gguf> \
  --ple-gguf <path/to/Qwen4-35B-A3B-PLE-Q4_0.gguf> \
  --mtp-calibrated ./checkpoints/strata_v5/mtp_qtip25_calibrated.npz
```

### 3. Rebrand GGUF Metadata for Release

```bash
octaquanta-rebrand-gguf \
  --src-dir ./checkpoints/gguf_v5 \
  --dst-dir ./dist/octaquanta_gguf \
  --models all
```

Pass `--verify-only` to validate existing shards without rewriting payloads.

### 4. Legacy Tier 1 (`E8/8E8` & `E8/4E8`)

The original single-layer Tier 1 quantizer (`octaquanta-quantize-qwen4`) and 5-variant producer (`octaquanta-build-all5`) remain available for research and regression compatibility (`--src <path/to/Qwen4-35B-A3B-FP8>`).

## Verification

Run the end-to-end verification and multi-architecture adapter suites (imports, CLI `--help`, OS RAM guard subprocess cap, RHT orthogonality, E8/E8P12/QTIP/S4_K roundtrips, `.strata v2` container parity, and streaming GGUF v3 export + rebrand byte-parity roundtrip):

```bash
python -m tests.test_arch_adapters
python -m tests.test_verify
```

## Package Architecture

| Module | Role |
| --- | --- |
| `octaquanta/arch_adapters.py` | Multi-architecture adapters (`llama`, `mistral`, `qwen2`, `smollm3`, `qwen3`, `gemma2/3`, `muse_glimmer`, `qwen3_moe`, `mixtral`, `deepseek_v2/v3`) |
| `octaquanta/quantize_model.py` | Universal streaming quantizer CLI (`octaquanta-quantize`) emitting `.strata v2`, GGUF v3, or both |
| `octaquanta/kquant_pack.py` | Vectorized `Q4_K` / `Q6_K` GGUF packers for lightweight `token_embd` & `lm_head` |
| `octaquanta/strata_v2_writer.py` | `.strata v2` (`schema_version=2`) container writer/reader (ZSTD manifest, Section 1 trunk, Section 3/4 MoE slabs) |
| `octaquanta/odc_hw_backend.py` | Auto-detection (ROCm `hiprtc`, CUDA `nvrtc`, XPU, MPS, CPU) and atomic persistent kernel cache |
| `octaquanta/ram_guard.py` | OS-enforced host RAM cap (Windows JobObject / POSIX telemetry) |
| `octaquanta/e8_fused_hip.py` | Fused 3-bit `E8/8E8` Voronoi packer (exact boundary projection, Panel-64 LDL-CD, Gauss-Seidel scales) |
| `octaquanta/e8_2bit_hip.py` | Fused 2-bit `E8/4E8` Voronoi packer (exact boundary projection, Panel-64 LDL-CD, Gauss-Seidel scales) |
| `octaquanta/e8p_hip.py` | Exact QuIP# `E8P12` (`code 11`, `65,536/65,536` unique, `2 KiB` LDS LUT) & `S2_E8P` packers + CPU fallback |
| `octaquanta/qtip_hip.py` | QTIP TCQ (`code 12/13`, `2.0/2.5/3.0 bpw`, Block-256 Viterbi GPTQ + `use_gptq=False` fast path) + CPU fallback |
| `octaquanta/s4k_hip.py` | 4-bit RHT+GPTQ `S4_K` packer (`code 4` / GGML `50`, `qwen4_v5_ultra`, `134 B/256 w`) + CPU fallback |
| `octaquanta/assemble_mix_strata.py` | Splices mixed-codec `.strata v1.1` models (e.g., `qwen4_v5_fast_mix`, `qwen4_v5_ultra_lite`) |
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
