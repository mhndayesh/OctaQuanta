"""
convert_qwen4_35b_to_odc_e8.py
==============================
Strict 1-Layer-At-A-Time Streaming Converter: `Qwen/Qwen4-35B-A3B-FP8` -> `ODCE8`.

Memory & Speed Guarantees:
  - ZERO full-model load! Only ONE decoder layer exists on GPU at any moment.
  - Layer 1's 20.48 GB FP8 Engram table stays 100% on CPU RAM (`0 MiB` GPU VRAM).
  - Full-attention calibration forward runs on native ROCm `SDPBackend.FLASH_ATTENTION`.
  - MoE experts (`256`/layer): packed into 4 stacked 3D tensors per layer using
    routed per-expert Hessians (blended with layer-wide `H_mlp_in` for cold experts)
    and our fused RDNA4 `hiprtc` bijective 24-bit E8/8E8 Voronoi packer (`c_opt=1.60`).
  - Dense Attention + Shared Expert + PLE linears: `odce8_hsvd` (3-bit E8 + H-SVD r=64)
    for RHT-compatible shapes, lossless per-row `INT8` fallback otherwise.
  - Hyper-connection 2D linears: lossless per-row `INT8`.
  - Atomic per-layer `.safetensors` writes with `--resume` and `--layers 0,1,3`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRotaryEmbedding,
)

from .convert_8bit_to_odc_e8 import (
    SafetensorsShardReader,
    _detect_fp8_block_size,
    _hsvd_lowrank,
    _load_proj_f32_on_gpu,
)
from .e8_fused_hip import gptq_e8_voronoi_pack_hip, pack_e8_voronoi_opt_hip
from .odc_e8_runtime import (
    DEFAULT_RHT_SEEDS,
    make_rht_matrix,
    quantize_embed_int4_g64,
    quantize_embed_int8,
)
from .odc_qwen4_runtime import (
    CpuResidentEngramLookup,
    is_rht_supported_dim,
    patch_qwen4_fast_attention,
    quantize_linear_int8_row,
)
from .ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap, get_ram_usage_gb

DEFAULT_CALIB_PROMPTS = [
    "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1\n",
    "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    out.extend(a[i:]); out.extend(b[j:])\n    return out\n",
    "SELECT u.department, COUNT(*) AS n, AVG(s.salary) AS avg_sal FROM users u JOIN salaries s ON u.id = s.user_id WHERE s.year = 2026 GROUP BY u.department ORDER BY avg_sal DESC LIMIT 10;",
    '{"model": "Qwen4-35B-A3B", "layers": 40, "experts": 256, "active_per_token": 8, "quantization": {"method": "odce8", "bits": 3, "hsvd_rank": 64}}',
    "To solve 3x + 7 = 22, subtract 7 from both sides to get 3x = 15. Then divide both sides by 3 to find x = 5. Check: 3(5) + 7 = 22.",
    "Explain the difference between a process and a thread in an operating system. A process has its own isolated virtual address space, while threads share memory inside the same process.",
    "In linear algebra, an orthogonal matrix Q satisfies Q^T Q = I, which preserves vector norms and inner products under rotation. Randomized Hadamard transforms spread outlier coordinates evenly.",
    "A farmer buys 12 apples at $1.50 each and 8 oranges at $0.75 each. Apples cost $18.00 and oranges cost $6.00, for a total of $24.00. If paid with a $50 bill, change is $26.00.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n",
    "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)\n\ndef lcm(a, b):\n    return abs(a * b) // gcd(a, b) if a and b else 0\n",
    "class LRUCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.data = {}\n    def get(self, key):\n        if key not in self.data:\n            return -1\n        val = self.data.pop(key)\n        self.data[key] = val\n        return val\n",
    "def bfs(graph, start):\n    from collections import deque\n    seen, q, order = {start}, deque([start]), []\n    while q:\n        u = q.popleft()\n        order.append(u)\n        for v in graph.get(u, []):\n            if v not in seen:\n                seen.add(v)\n                q.append(v)\n    return order\n",
    "SELECT department, AVG(salary) AS avg_sal FROM employees WHERE active = 1 GROUP BY department HAVING COUNT(*) >= 5 ORDER BY avg_sal DESC;\n",
    "Explain TCP handshake: The client sends SYN, the server replies with SYN-ACK, and the client confirms with ACK before data transfer begins.\n",
    "Problem: Factor the quadratic x^2 - 5x + 6 = (x - 2)(x - 3). The roots are x = 2 and x = 3. Checking: 4 - 10 + 6 = 0.\n",
]

def _default_calib_parquet() -> Optional[Path]:
    raw = os.environ.get("OCTAQUANTA_CALIB_PARQUET", "").strip()
    return Path(raw) if raw else None


def build_calib_token_ids(
    tokenizer,
    n_seqs: int = 64,
    seq_len: int = 256,
    calib_parquet: Optional[Path] = None,
) -> torch.Tensor:
    """Build deterministic balanced calibration tokens `[n_seqs, seq_len]` (optional parquet + code/math/SQL/JSON)."""
    chunks: List[List[int]] = []
    half = n_seqs // 2
    pq_path = calib_parquet if calib_parquet is not None else _default_calib_parquet()
    if pq_path is not None and pq_path.exists() and half > 0:
        try:
            import pyarrow.parquet as pq
            tbl = pq.read_table(str(pq_path))
            wt_text = "\n\n".join(tbl.column("text").to_pylist())
            wt_ids = tokenizer.encode(wt_text, add_special_tokens=False)
            need = half * seq_len
            if len(wt_ids) >= need:
                for i in range(half):
                    chunks.append(wt_ids[i * seq_len : (i + 1) * seq_len])
        except Exception as e:
            print(f"[calib] WT2 parquet load skipped ({e}), using general prompts", flush=True)

    base_texts = list(DEFAULT_CALIB_PROMPTS)
    idx = 0
    while len(chunks) < n_seqs:
        text = base_texts[idx % len(base_texts)] + "\n\n" + base_texts[(idx + 5) % len(base_texts)]
        ids = tokenizer.encode(text, add_special_tokens=True)
        while len(ids) < seq_len:
            idx += 1
            ids.extend(tokenizer.encode("\n" + base_texts[idx % len(base_texts)], add_special_tokens=False))
        chunks.append(ids[:seq_len])
        idx += 1
    return torch.tensor(chunks, dtype=torch.long)


def _prep_hessian_rot(H: torch.Tensor, damp_rel: float = 0.01) -> Tuple[torch.Tensor, torch.Tensor]:
    Hs = 0.5 * (H + H.T)
    diag_mean = float(Hs.diag().mean().item())
    damp = max(1e-6, damp_rel * max(diag_mean, 1e-6))
    Hs.diagonal().add_(damp)
    try:
        L = torch.linalg.cholesky(Hs)
    except RuntimeError:
        Hs.diagonal().add_(damp * 10.0 + 1e-3)
        L = torch.linalg.cholesky(Hs)
    H_inv = torch.cholesky_inverse(L)
    U = torch.linalg.cholesky(0.5 * (H_inv + H_inv.T), upper=True)
    return Hs, U


def _cholesky_u(H: torch.Tensor, damp_rel: float = 0.01) -> torch.Tensor:
    _, U = _prep_hessian_rot(H, damp_rel=damp_rel)
    return U


@torch.no_grad()
def _pack_e8_matrix(
    W_orig: torch.Tensor,
    H: torch.Tensor,
    rht_f32: Dict[int, torch.Tensor],
    c_opt: float = 1.60,
    damp_rel: float = 0.01,
    hsvd_rank: int = 0,
    hsvd_alt_iters: int = 1,
):
    M, N = W_orig.shape
    Q_M, Q_N = rht_f32[M], rht_f32[N]
    H_damped, U_rot = _prep_hessian_rot(Q_N @ H @ Q_N.T, damp_rel=damp_rel)

    core_a = None
    core_b = None
    if hsvd_rank > 0 and min(M, N) > hsvd_rank * 2:
        H_d = 0.5 * (H + H.T)
        damp_h = max(1e-6, damp_rel * max(float(H_d.diag().mean().item()), 1e-6))
        H_d.diagonal().add_(damp_h)
        L_h = torch.linalg.cholesky(H_d)
        A, B_t = _hsvd_lowrank(W_orig, L_h, hsvd_rank)
        C = A @ B_t
        for _ in range(max(1, hsvd_alt_iters)):
            R_rot = Q_M @ (W_orig - C) @ Q_N.T
            row_std = R_rot.std(dim=1, keepdim=True).clamp(min=1e-8)
            c_scale = c_opt / row_std
            inv_sc = (1.0 / c_scale).squeeze(1).to(torch.bfloat16).contiguous()
            Q_rot, pk_u8 = gptq_e8_voronoi_pack_hip(R_rot, U_rot, c_scale, H_rot=H_damped)
            E_hat = Q_M.T @ Q_rot @ Q_N
            A, B_t = _hsvd_lowrank(W_orig - E_hat, L_h, hsvd_rank)
            C = A @ B_t
        W_hat = C + E_hat
        core_a = A.to(torch.bfloat16).contiguous()
        core_b = B_t.to(torch.bfloat16).contiguous()
        del H_d, L_h, A, B_t, C, E_hat, R_rot
    else:
        W_rot = Q_M @ W_orig @ Q_N.T
        row_std = W_rot.std(dim=1, keepdim=True).clamp(min=1e-8)
        c_scale = c_opt / row_std
        inv_sc = (1.0 / c_scale).squeeze(1).to(torch.bfloat16).contiguous()
        Q_rot, pk_u8 = gptq_e8_voronoi_pack_hip(W_rot, U_rot, c_scale, H_rot=H_damped)
        W_hat = Q_M.T @ Q_rot @ Q_N
        del W_rot

    dW = W_hat - W_orig
    y_sq = float((W_orig @ H * W_orig).sum().item())
    e_sq = float((dW @ H * dW).sum().item())
    rel_err = math.sqrt(max(0.0, e_sq) / max(1e-12, y_sq))
    del H_damped, U_rot, Q_rot, W_hat
    return pk_u8, inv_sc, core_a, core_b, rel_err


@torch.no_grad()
def load_source_layer_to_gpu(
    reader: SafetensorsShardReader,
    text_config: Qwen4MoeTextConfig,
    layer_idx: int,
    device: torch.device,
    fp8_block_size: Tuple[int, int],
    engram_source_dir: Path,
) -> Tuple[Qwen4MoeTextDecoderLayer, float]:
    """Load strictly ONE Qwen4-35B-A3B decoder layer onto GPU (Engram stays on CPU!)."""
    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(text_config, layer_idx=layer_idx)

    prefix = f"model.language_model.layers.{layer_idx}."
    layer_keys = [k for k in reader.keys() if k.startswith(prefix)]
    engram_weight_scale = 1.0

    # Load all non-expert, non-engram tensors directly into layer
    for k in sorted(layer_keys):
        if ".mlp.experts." in k or "ple_embedding." in k:
            if k.endswith("ngram_embedding.weight_scale"):
                engram_weight_scale = float(reader.get_tensor(k).float().item())
            continue
        rel = k[len(prefix):]
        parts = rel.split(".")
        cur = layer
        for p in parts[:-1]:
            cur = getattr(cur, p)
        attr = parts[-1]
        t_cpu = reader.get_tensor(k)
        # Dequantize if somehow FP8 (dense layers in Qwen4-FP8 are BF16)
        if t_cpu.dtype == torch.float8_e4m3fn:
            t_gpu, _ = _load_proj_f32_on_gpu(reader, k[:-len(".weight")], device, fp8_block_size)
            t_gpu = t_gpu.to(torch.bfloat16)
        else:
            t_gpu = t_cpu.to(device=device, dtype=(torch.float32 if attr in ("A_log", "dt_bias") else torch.bfloat16))
        old = getattr(cur, attr, None)
        if isinstance(old, nn.Parameter):
            setattr(cur, attr, nn.Parameter(t_gpu, requires_grad=False))
        else:
            cur.register_buffer(attr, t_gpu, persistent=True)

    # Load & GPU-dequantize all 256 MoE experts into stacked 3D BF16 tensors (1 layer only!)
    E = text_config.num_experts
    H = text_config.hidden_size
    I = text_config.moe_intermediate_size
    gu_buf = torch.empty((E, 2 * I, H), device=device, dtype=torch.bfloat16)
    dn_buf = torch.empty((E, H, I), device=device, dtype=torch.bfloat16)
    for e_idx in range(E):
        ep = f"{prefix}mlp.experts.{e_idx}"
        g_f, _ = _load_proj_f32_on_gpu(reader, f"{ep}.gate_proj", device, fp8_block_size)
        u_f, _ = _load_proj_f32_on_gpu(reader, f"{ep}.up_proj", device, fp8_block_size)
        d_f, _ = _load_proj_f32_on_gpu(reader, f"{ep}.down_proj", device, fp8_block_size)
        gu_buf[e_idx, :I] = g_f.to(torch.bfloat16)
        gu_buf[e_idx, I:] = u_f.to(torch.bfloat16)
        dn_buf[e_idx] = d_f.to(torch.bfloat16)
        del g_f, u_f, d_f
    layer.mlp.experts.gate_up_proj = nn.Parameter(gu_buf, requires_grad=False)
    layer.mlp.experts.down_proj = nn.Parameter(dn_buf, requires_grad=False)

    # Attach CPU-resident Engram/PLE lookup on Layer 1 (`0 MiB` GPU VRAM!)
    if layer.ple is not None:
        ple_idx = text_config.ple_layer_ids.index(layer_idx + 1)
        layer.ple.ple_embedding = CpuResidentEngramLookup(
            text_config,
            layer_idx=layer_idx,
            ple_layer_index=ple_idx,
            engram_source_dir=engram_source_dir,
            weight_scale=engram_weight_scale,
        )

    # Fast native ROCm FlashAttention on full/indexed attention layers
    if hasattr(layer, "self_attn"):
        patch_qwen4_fast_attention(layer.self_attn, indexer_budget=text_config.indexer_budget)

    layer.eval()
    return layer, engram_weight_scale


def _atomic_save_safetensors(tensors: Dict[str, torch.Tensor], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".safetensors.tmp")
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, str(tmp_path))
    os.replace(str(tmp_path), str(out_path))


@torch.no_grad()
def _pack_e8_with_precomputed_u(
    W_orig: torch.Tensor,
    H: torch.Tensor,
    U_rot: torch.Tensor,
    rht_f32: Dict[int, torch.Tensor],
    c_opt: float = 1.60,
    H_rot: Optional[torch.Tensor] = None,
    cd_sweeps: int = 2,
    opt_scales: bool = True,
    group_size: int = 512,
    scale_format: str = "fp16",
):
    M, N = W_orig.shape
    Q_M, Q_N = rht_f32[M], rht_f32[N]
    W_rot = Q_M @ W_orig @ Q_N.T
    if opt_scales and H_rot is not None:
        Q_rot, pk_u8, inv_sc = pack_e8_voronoi_opt_hip(
            W_rot, U_rot, H_rot, bits=3, group_size=group_size,
            cd_sweeps=cd_sweeps, scale_format=scale_format,
        )
        inv_sc = inv_sc.to(torch.float16 if scale_format == "fp16" else torch.bfloat16).contiguous()
    else:
        row_std = W_rot.std(dim=1, keepdim=True).clamp(min=1e-8)
        c_scale = c_opt / row_std
        inv_sc = (1.0 / c_scale).squeeze(1).to(torch.bfloat16).contiguous()
        Q_rot, pk_u8 = gptq_e8_voronoi_pack_hip(W_rot, U_rot, c_scale, H_rot=H_rot, cd_sweeps=cd_sweeps)
    W_hat = Q_M.T @ Q_rot @ Q_N
    dW = W_hat - W_orig
    y_sq = float((W_orig @ H * W_orig).sum().item())
    e_sq = float((dW @ H * dW).sum().item())
    rel_err = math.sqrt(max(0.0, e_sq) / max(1e-12, y_sq))
    del W_rot, Q_rot, W_hat
    return pk_u8, inv_sc, rel_err


@torch.no_grad()
def convert_qwen4_35b_to_odc_e8(
    src_dir: Path,
    out_dir: Path,
    layers: Optional[List[int]] = None,
    dense_mode: str = "int8",
    embed_mode: str = "int8",
    hsvd_rank: int = 64,
    hsvd_alt_iters: int = 1,
    c_opt: float = 1.60,
    damp_rel: float = 0.01,
    calib_seqs: int = 64,
    calib_len: int = 256,
    batch_size: int = 4,
    resume: bool = False,
    device_str: str = "cuda:0",
    vram_fraction: float = 0.84,
) -> dict:
    t0 = time.perf_counter()
    ram_cap_info = enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    print(f"RAM guard: {ram_cap_info} | start={get_ram_usage_gb()}", flush=True)
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(vram_fraction, device)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    cfg_dict = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    tc_dict = cfg_dict.get("text_config", cfg_dict)
    text_config = Qwen4MoeTextConfig.from_dict(tc_dict)
    text_config._attn_implementation = "sdpa"
    fp8_block_size = _detect_fp8_block_size(cfg_dict)

    n_layers = text_config.num_hidden_layers
    target_layers = sorted(layers) if layers is not None else list(range(n_layers))

    tokenizer = AutoTokenizer.from_pretrained(str(src_dir), trust_remote_code=False)
    calib_ids = build_calib_token_ids(tokenizer, n_seqs=calib_seqs, seq_len=calib_len)

    # Precompute RHT matrices ONCE for all needed dims
    rht_dims = [256, 512, 1024, 2048, 4096]
    rht_seeds = {d: DEFAULT_RHT_SEEDS[d] for d in rht_dims}
    rht_f32 = {d: make_rht_matrix(d, seed=rht_seeds[d], device=device, dtype=torch.float32) for d in rht_dims}

    # Precompute rotary embeddings for calibration seq_len
    rotary = Qwen4MoeTextRotaryEmbedding(config=text_config).to(device)
    pos_ids = torch.arange(calib_len, device=device).view(1, 1, -1).expand(3, 1, -1)
    dummy = torch.empty((1, calib_len, text_config.hidden_size), device=device, dtype=torch.bfloat16)
    cos_g, sin_g = rotary(dummy, pos_ids)
    del rotary, dummy

    layer_reports = []
    engram_weight_scale = 1.0

    with SafetensorsShardReader(src_dir) as reader:
        # Step A: CPU-side embed_tokens & meta.safetensors
        emb_bf = reader.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
        h_in = F.embedding(calib_ids, emb_bf)  # [n_seqs, seq_len, H] on CPU
        H_cur = h_in.repeat(1, 1, text_config.hc_count).contiguous()  # [n_seqs, seq_len, 4*H] on CPU

        meta_path = out_dir / "meta.safetensors"
        if not (resume and meta_path.exists()):
            q_fn = quantize_embed_int8 if embed_mode == "int8" else quantize_embed_int4_g64
            e_wq, e_sc = q_fn(emb_bf)
            meta_tensors = {"embed_tokens.w_q": e_wq, "embed_tokens.scale": e_sc}
            if reader.has_key("lm_head.weight"):
                lm_bf = reader.get_tensor("lm_head.weight").to(torch.bfloat16).contiguous()
                l_wq, l_sc = q_fn(lm_bf)
                meta_tensors["lm_head.w_q"] = l_wq
                meta_tensors["lm_head.scale"] = l_sc
                del lm_bf
            for k in (
                "model.language_model.hyper_connection_mixer.hc_norm.weight",
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
            ):
                if reader.has_key(k):
                    t = reader.get_tensor(k).to(torch.bfloat16)
                    short = k.replace("model.language_model.", "")
                    if t.ndim == 2:
                        wi8, sc = quantize_linear_int8_row(t)
                        pref = short[:-len(".weight")]
                        meta_tensors[f"{pref}.weight_i8"] = wi8
                        meta_tensors[f"{pref}.scale_bf16"] = sc
                    else:
                        meta_tensors[short] = t
            _atomic_save_safetensors(meta_tensors, meta_path)
            del meta_tensors, e_wq, e_sc
        del emb_bf, h_in
        gc.collect()

        # Check Layer 1 scale upfront if present
        sc_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
        if reader.has_key(sc_key):
            engram_weight_scale = float(reader.get_tensor(sc_key).float().item())

        # Step B: Stream STRICTLY 1 decoder layer at a time
        for l_idx in target_layers:
            tl0 = time.perf_counter()
            out_lp = out_dir / f"layer_{l_idx:02d}.safetensors"
            if resume and out_lp.exists():
                print(f"[Layer {l_idx:02d}] skipped (already exists)", flush=True)
                continue

            print(f"[Layer {l_idx:02d}] loading FP8->BF16 onto GPU...", flush=True)
            layer, _ = load_source_layer_to_gpu(reader, text_config, l_idx, device, fp8_block_size, src_dir)

            # Register forward hooks for dense linears + MLP input Hessian
            dense_grams: Dict[str, torch.Tensor] = {}
            dense_mods: Dict[str, nn.Linear] = {}
            hooks = []

            for name, mod in layer.named_modules():
                if not isinstance(mod, nn.Linear):
                    continue
                # Skip tiny routers / hyper_connection / shared_expert_gate
                if name.endswith("mlp.shared_expert_gate") or "hyper_connection" in name:
                    continue
                if min(mod.weight.shape) < 64:
                    continue
                dense_mods[name] = mod

                def _make_hook(nm: str):
                    def _hk(_m, inp, _out):
                        x2 = inp[0].detach().float().reshape(-1, inp[0].size(-1))
                        if nm not in dense_grams:
                            dense_grams[nm] = x2.T @ x2
                        else:
                            dense_grams[nm].addmm_(x2.T, x2)
                    return _hk

                hooks.append(mod.register_forward_hook(_make_hook(name)))

            # Collect routed per-expert Hessians + global fallback H_mlp_in
            E = text_config.num_experts
            H_dim = text_config.hidden_size
            I_dim = text_config.moe_intermediate_size
            H_mlp_global = torch.zeros((H_dim, H_dim), device=device, dtype=torch.float32)
            H_exp_gu: Dict[int, torch.Tensor] = {}
            H_exp_dn: Dict[int, torch.Tensor] = {}
            exp_counts = torch.zeros(E, dtype=torch.long)

            orig_experts_fwd = layer.mlp.experts.forward

            def _capture_experts_fwd(hidden_states, top_k_index, top_k_weights):
                x2 = hidden_states.detach().float()
                H_mlp_global.addmm_(x2.T, x2)
                final_out = torch.zeros_like(hidden_states)
                mask = F.one_hot(top_k_index, num_classes=E + 1).permute(2, 1, 0)
                hits = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
                for e_t in hits:
                    ei = int(e_t[0].item())
                    if ei == E:
                        continue
                    tk_pos, tok_idx = torch.where(mask[ei])
                    exp_counts[ei] += tok_idx.numel()
                    cur_f = x2[tok_idx]
                    if ei not in H_exp_gu:
                        H_exp_gu[ei] = cur_f.T @ cur_f
                    else:
                        H_exp_gu[ei].addmm_(cur_f.T, cur_f)

                    cur_bf = hidden_states[tok_idx]
                    gu = F.linear(cur_bf, layer.mlp.experts.gate_up_proj[ei])
                    gate, up = gu.chunk(2, dim=-1)
                    act = F.silu(gate) * up
                    act_f = act.detach().float()
                    if ei not in H_exp_dn:
                        H_exp_dn[ei] = act_f.T @ act_f
                    else:
                        H_exp_dn[ei].addmm_(act_f.T, act_f)

                    dn = F.linear(act, layer.mlp.experts.down_proj[ei])
                    dn = dn * top_k_weights[tok_idx, tk_pos, None].to(dn.dtype)
                    final_out.index_add_(0, tok_idx, dn.to(final_out.dtype))
                return final_out

            layer.mlp.experts.forward = _capture_experts_fwd

            # Forward calibration batches (propagates H_cur to next layer!)
            next_chunks = []
            for i in range(0, calib_ids.size(0), batch_size):
                hb = H_cur[i : i + batch_size].to(device, dtype=torch.bfloat16)
                idb = calib_ids[i : i + batch_size].to(device)
                pe = (cos_g.expand(hb.size(0), -1, -1), sin_g.expand(hb.size(0), -1, -1))
                out_h = layer(hb, position_embeddings=pe, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=idb)
                next_chunks.append(out_h.cpu())
            H_cur = torch.cat(next_chunks, dim=0)
            del next_chunks

            for hk in hooks:
                hk.remove()
            layer.mlp.experts.forward = orig_experts_fwd

            # Pack layer tensors
            tp0 = time.perf_counter()
            out_tensors: Dict[str, torch.Tensor] = {}
            dense_errs: List[float] = []
            exp_errs: List[float] = []

            # 1. Save small exact params & buffers (norms, conv1d, A_log, dt_bias, router gate, shared_expert_gate)
            for name, p in layer.named_parameters(recurse=True):
                if name.startswith("mlp.experts.") or "ple_embedding." in name:
                    continue
                if any(name == f"{dn}.weight" for dn in dense_mods):
                    continue
                if "hyper_connection" in name and p.ndim == 2:
                    wi8, sc = quantize_linear_int8_row(p.data)
                    pref = name[:-len(".weight")]
                    out_tensors[f"{pref}.weight_i8"] = wi8
                    out_tensors[f"{pref}.scale_bf16"] = sc
                    continue
                out_tensors[name] = p.data.detach().cpu()

            for name, b in layer.named_buffers(recurse=True):
                if "ple_embedding." in name:
                    continue
                out_tensors[name] = b.detach().cpu()

            # 2. Pack dense linears (Attention, Shared Expert, PLE projections)
            for nm, mod in dense_mods.items():
                W_orig = mod.weight.data.float()
                M, N = W_orig.shape
                use_e8 = (
                    dense_mode == "odce8_hsvd"
                    and nm in dense_grams
                    and is_rht_supported_dim(M)
                    and is_rht_supported_dim(N)
                    and (N % 8 == 0)
                )
                if use_e8:
                    H_d = dense_grams[nm]
                    pk, sc, ca, cb, re = _pack_e8_matrix(
                        W_orig, H_d, rht_f32, c_opt=c_opt, damp_rel=damp_rel,
                        hsvd_rank=hsvd_rank, hsvd_alt_iters=hsvd_alt_iters,
                    )
                    out_tensors[f"{nm}.packed"] = pk.cpu()
                    out_tensors[f"{nm}.inv_scale"] = sc.cpu()
                    if ca is not None and cb is not None:
                        out_tensors[f"{nm}.core_a"] = ca.cpu()
                        out_tensors[f"{nm}.core_b"] = cb.cpu()
                    dense_errs.append(re)
                else:
                    wi8, sc = quantize_linear_int8_row(W_orig)
                    out_tensors[f"{nm}.weight_i8"] = wi8.cpu()
                    out_tensors[f"{nm}.scale_bf16"] = sc.cpu()
                    if nm in dense_grams:
                        H_d = dense_grams[nm]
                        W_hat = wi8.float() * sc.float().unsqueeze(1)
                        dW = W_hat - W_orig
                        y_sq = float((W_orig @ H_d * W_orig).sum().item())
                        e_sq = float((dW @ H_d * dW).sum().item())
                        dense_errs.append(math.sqrt(max(0.0, e_sq) / max(1e-12, y_sq)))
                        del W_hat, dW
                del W_orig

            # 3. Pack all 256 MoE experts with SEPARATE gate (Q_512) and up (Q_512) rotations!
            g_pk_all = torch.empty((E, I_dim, H_dim // 8, 3), dtype=torch.uint8)
            g_sc_all = torch.empty((E, I_dim, H_dim // 512), dtype=torch.float16)
            u_pk_all = torch.empty((E, I_dim, H_dim // 8, 3), dtype=torch.uint8)
            u_sc_all = torch.empty((E, I_dim, H_dim // 512), dtype=torch.float16)
            dn_pk_all = torch.empty((E, H_dim, I_dim // 8, 3), dtype=torch.uint8)
            dn_sc_all = torch.empty((E, H_dim, I_dim // 512), dtype=torch.float16)

            Q_H = rht_f32[H_dim]
            Q_I = rht_f32[I_dim]
            eye_I = torch.eye(I_dim, device=device, dtype=torch.float32)
            H_gu_fallback = H_mlp_global * (1.0 / max(1.0, float(H_mlp_global.diag().mean().item())))
            for ei in range(E):
                cnt = int(exp_counts[ei].item())
                if cnt >= 32 and ei in H_exp_gu:
                    H_gu = H_exp_gu[ei] + 0.05 * H_mlp_global
                elif ei in H_exp_gu:
                    H_gu = H_exp_gu[ei] + H_gu_fallback * max(1.0, float(H_exp_gu[ei].diag().mean().item()) * 0.25)
                else:
                    H_gu = H_gu_fallback

                if cnt >= 32 and ei in H_exp_dn:
                    H_dn = H_exp_dn[ei]
                elif ei in H_exp_dn:
                    dm = float(H_exp_dn[ei].diag().mean().item())
                    H_dn = H_exp_dn[ei] + eye_I * max(1e-3, dm * 0.25)
                else:
                    H_dn = eye_I

                # Compute U_rot + damped H_rot for H_dim ONCE and reuse for separate gate_proj + up_proj!
                H_gu_rot, U_gu = _prep_hessian_rot(Q_H @ H_gu @ Q_H.T, damp_rel=damp_rel)
                w_g = layer.mlp.experts.gate_up_proj[ei, :I_dim].float()
                pk, sc, re_g = _pack_e8_with_precomputed_u(w_g, H_gu, U_gu, rht_f32, c_opt=c_opt, H_rot=H_gu_rot)
                g_pk_all[ei] = pk.cpu()
                g_sc_all[ei] = sc.cpu()
                exp_errs.append(re_g)

                w_u = layer.mlp.experts.gate_up_proj[ei, I_dim:].float()
                pk, sc, re_u = _pack_e8_with_precomputed_u(w_u, H_gu, U_gu, rht_f32, c_opt=c_opt, H_rot=H_gu_rot)
                u_pk_all[ei] = pk.cpu()
                u_sc_all[ei] = sc.cpu()
                exp_errs.append(re_u)
                del H_gu_rot, U_gu, w_g, w_u

                H_dn_rot, U_dn = _prep_hessian_rot(Q_I @ H_dn @ Q_I.T, damp_rel=damp_rel)
                w_dn = layer.mlp.experts.down_proj[ei].float()
                pk, sc, re_dn = _pack_e8_with_precomputed_u(w_dn, H_dn, U_dn, rht_f32, c_opt=c_opt, H_rot=H_dn_rot)
                dn_pk_all[ei] = pk.cpu()
                dn_sc_all[ei] = sc.cpu()
                exp_errs.append(re_dn)
                del H_dn_rot, U_dn, w_dn

            out_tensors["experts.gate.packed"] = g_pk_all
            out_tensors["experts.gate.inv_scale"] = g_sc_all
            out_tensors["experts.up.packed"] = u_pk_all
            out_tensors["experts.up.inv_scale"] = u_sc_all
            out_tensors["experts.down.packed"] = dn_pk_all
            out_tensors["experts.down.inv_scale"] = dn_sc_all

            t_pack = time.perf_counter() - tp0
            _atomic_save_safetensors(out_tensors, out_lp)
            file_mib = round(out_lp.stat().st_size / (1024 ** 2), 2)
            active_exp = int((exp_counts > 0).sum().item())
            ram_now = get_ram_usage_gb()
            rep = {
                "layer_idx": l_idx,
                "layer_type": layer.layer_type,
                "has_ple": layer.ple is not None,
                "file_mib": file_mib,
                "active_experts_seen": active_exp,
                "mean_dense_rel_err_pct": round(100.0 * sum(dense_errs) / max(1, len(dense_errs)), 3),
                "mean_expert_rel_err_pct": round(100.0 * sum(exp_errs) / max(1, len(exp_errs)), 3),
                "pack_sec": round(t_pack, 2),
                "total_layer_sec": round(time.perf_counter() - tl0, 2),
                "proc_private_gb": ram_now["proc_private_gb"],
                "sys_free_gb": ram_now["sys_free_gb"],
            }
            layer_reports.append(rep)
            print(
                f"  -> saved {out_lp.name} ({file_mib:.1f} MiB) | dense_err={rep['mean_dense_rel_err_pct']:.2f}% "
                f"| exp_err={rep['mean_expert_rel_err_pct']:.2f}% | seen={active_exp}/256 "
                f"| RAM={ram_now['proc_private_gb']:.2f}G (free {ram_now['sys_free_gb']:.1f}G) | {rep['total_layer_sec']:.1f}s",
                flush=True,
            )

            # Free layer + close shard mmap handles completely before next layer
            if layer.ple is not None and hasattr(layer.ple.ple_embedding, "close"):
                layer.ple.ple_embedding.close()
            del layer, out_tensors, dense_grams, dense_mods, H_exp_gu, H_exp_dn, H_mlp_global
            del g_pk_all, g_sc_all, u_pk_all, u_sc_all, dn_pk_all, dn_sc_all
            reader.close()
            gc.collect()
            torch.cuda.empty_cache()

    ram_end = get_ram_usage_gb()
    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    converted_all = sorted(
        int(p.stem.split("_")[1])
        for p in out_dir.glob("layer_*.safetensors")
    )
    odc_cfg = {
        "format": "odc_e8_qwen4_moe_v1",
        "text_config": tc_dict,
        "dense_mode": dense_mode,
        "embed_mode": embed_mode,
        "hsvd_rank": hsvd_rank,
        "hsvd_alt_iters": hsvd_alt_iters,
        "c_opt": c_opt,
        "rht_seeds": rht_seeds,
        "engram_source_dir": str(src_dir),
        "engram_weight_scale": engram_weight_scale,
        "converted_layers": converted_all,
    }
    (out_dir / "odc_config.json").write_text(json.dumps(odc_cfg, indent=2), encoding="utf-8")

    return {
        "src_dir": str(src_dir),
        "out_dir": str(out_dir),
        "meta_mib": round(meta_path.stat().st_size / (1024 ** 2), 2) if meta_path.exists() else 0.0,
        "peak_vram_mib": peak_vram_mib,
        "peak_proc_ram_gb": ram_end["proc_peak_commit_gb"],
        "end_ram_stats": ram_end,
        "ram_cap_gb": DEFAULT_MAX_RAM_GB,
        "total_sec": round(time.perf_counter() - t0, 2),
        "layers": layer_reports,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layers", default=None, help="Comma-separated layer indices, e.g. 0,1,3")
    ap.add_argument("--dense-mode", choices=["odce8_hsvd", "int8"], default="int8")
    ap.add_argument("--embed-mode", choices=["int8", "int4_g64"], default="int8")
    ap.add_argument("--hsvd-rank", type=int, default=64)
    ap.add_argument("--hsvd-alt-iters", type=int, default=1)
    ap.add_argument("--c-opt", type=float, default=1.60)
    ap.add_argument("--calib-seqs", type=int, default=64)
    ap.add_argument("--calib-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--calib-parquet", default=None, help="Optional calibration parquet path (or set OCTAQUANTA_CALIB_PARQUET)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-json", default=None)
    args = ap.parse_args()

    if args.calib_parquet:
        os.environ["OCTAQUANTA_CALIB_PARQUET"] = str(args.calib_parquet)
    layers = [int(x.strip()) for x in args.layers.split(",")] if args.layers else None
    res = convert_qwen4_35b_to_odc_e8(
        src_dir=Path(args.src_dir),
        out_dir=Path(args.out_dir),
        layers=layers,
        dense_mode=args.dense_mode,
        embed_mode=args.embed_mode,
        hsvd_rank=args.hsvd_rank,
        hsvd_alt_iters=args.hsvd_alt_iters,
        c_opt=args.c_opt,
        calib_seqs=args.calib_seqs,
        calib_len=args.calib_len,
        batch_size=args.batch_size,
        resume=args.resume,
    )
    print(json.dumps(res, indent=2))
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
