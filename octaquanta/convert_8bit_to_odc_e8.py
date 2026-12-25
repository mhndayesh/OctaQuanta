"""
convert_8bit_to_odc_e8.py
=========================
Branch A6: Strict 1-Layer-At-A-Time Streaming Converter Directly From 8-Bit
(`FP8 [128x128]` or per-channel `INT8`) `.safetensors` Checkpoints -> `ODCE8`.

Key Guarantee:
  - ZERO full-model load!
  - ZERO full BF16 copy in GPU VRAM or System RAM!
  - Only ONE decoder layer exists in VRAM at any moment (dequantized on GPU via
    our fused RDNA4 `hiprtc` kernels `dequant_fp8_block_to_f32` / `dequant_int8_row_to_f32`),
    calibrated forward in BF16 (propagating activations layer-by-layer on CPU),
    and immediately packed to 24-bit bijective E8/8E8 Voronoi shards.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb

from .e8_fused_hip import (
    dequant_fp8_block_to_f32_hip,
    dequant_int8_row_to_f32_hip,
    gptq_e8_voronoi_pack_hip,
)
from .odc_e8_runtime import (
    DEFAULT_RHT_SEEDS,
    HKEY_MAP,
    PROJ_KEYS,
    _safe_key,
    make_rht_matrix,
    quantize_embed_int4_g64,
    quantize_embed_int8,
)


class SafetensorsShardReader:
    """Lazy tensor reader over single or sharded `.safetensors` directories."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: Dict[str, str] = idx["weight_map"]
        else:
            single = self.model_dir / "model.safetensors"
            assert single.exists(), f"No model.safetensors or index found in {self.model_dir}"
            with safe_open(str(single), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles = {}

    def has_key(self, key: str) -> bool:
        return key in self.weight_map

    def keys(self):
        return self.weight_map.keys()

    def _handle(self, fname: str):
        if fname not in self._handles:
            h = safe_open(str(self.model_dir / fname), framework="pt", device="cpu")
            self._handles[fname] = h
        return self._handles[fname]

    def get_tensor(self, key: str) -> torch.Tensor:
        fname = self.weight_map[key]
        return self._handle(fname).get_tensor(key)

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def _detect_fp8_block_size(cfg_dict: dict) -> Tuple[int, int]:
    qc = cfg_dict.get("quantization_config") or {}
    bs = qc.get("weight_block_size")
    if isinstance(bs, (list, tuple)) and len(bs) == 2:
        return int(bs[0]), int(bs[1])
    return (128, 128)


def _load_proj_f32_on_gpu(
    reader: SafetensorsShardReader,
    prefix: str,
    device: torch.device,
    fp8_block_size: Tuple[int, int],
) -> Tuple[torch.Tensor, str]:
    """Read ONE projection tensor from disk & dequantize straight to FP32 on GPU."""
    w_key = f"{prefix}.weight"
    w_cpu = reader.get_tensor(w_key)

    if w_cpu.dtype == torch.float8_e4m3fn:
        sc_key = f"{prefix}.weight_scale_inv"
        if not reader.has_key(sc_key):
            sc_key = f"{prefix}.weight_scale"
        sc_cpu = reader.get_tensor(sc_key)
        w_gpu = w_cpu.to(device)
        sc_gpu = sc_cpu.to(device, dtype=torch.float32)
        out = dequant_fp8_block_to_f32_hip(w_gpu, sc_gpu, block_size=fp8_block_size)
        del w_gpu, sc_gpu
        return out, "fp8_e4m3fn"

    if w_cpu.dtype == torch.int8:
        sc_key = f"{prefix}.weight_scale"
        if not reader.has_key(sc_key):
            sc_key = f"{prefix}.weight_scale_inv"
        sc_cpu = reader.get_tensor(sc_key)
        w_gpu = w_cpu.to(device)
        sc_gpu = sc_cpu.to(device, dtype=torch.float32)
        out = dequant_int8_row_to_f32_hip(w_gpu, sc_gpu)
        del w_gpu, sc_gpu
        return out, "int8"

    # Mixed/unquantized fallback (only for this single tensor)
    return w_cpu.to(device, dtype=torch.float32), str(w_cpu.dtype)


def _rms_norm_w(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (w.size(0),), w.to(x.dtype), eps)


def _hsvd_lowrank(W_target: torch.Tensor, L: torch.Tensor, r: int):
    M, N = W_target.shape
    W_w = W_target @ L
    q = min(r + 16, min(M, N))
    U_s, S_s, V_s = torch.svd_lowrank(W_w, q=q, niter=4)
    A = (U_s[:, :r] * S_s[:r].unsqueeze(0)).contiguous()
    B_t = torch.linalg.solve_triangular(L.T, V_s[:, :r], upper=True).T.contiguous()
    return A, B_t


@torch.no_grad()
def convert_8bit_dir_to_odc_e8(
    src_dir: Path,
    out_ckpt_path: Path,
    calib_chunks: torch.Tensor,
    device: torch.device,
    c_opt: float = 1.80,
    damp_rel: float = 0.01,
    batch_size: int = 4,
    embed_quant_mode: Optional[str] = None,
    hsvd_rank: int = 0,
    hsvd_alt_iters: int = 1,
) -> dict:
    """
    Strictly stream 1 layer at a time from an 8-bit safetensors directory into a
    standalone deduplicated `odc_e8_voronoi_3bit_v1` checkpoint.
    """
    t0 = time.perf_counter()
    src_dir = Path(src_dir)
    out_ckpt_path = Path(out_ckpt_path)
    cfg_dict = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    # Remove source quantization_config before creating ODCE8 skeleton config
    clean_cfg_dict = {k: v for k, v in cfg_dict.items() if k != "quantization_config"}
    cfg = Qwen3Config.from_dict(clean_cfg_dict)
    cfg._attn_implementation = "sdpa"
    fp8_block_size = _detect_fp8_block_size(cfg_dict)

    n_layers = cfg.num_hidden_layers
    d = cfg.hidden_size
    d_ff = cfg.intermediate_size
    n_q = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hd = cfg.head_dim
    eps = cfg.rms_norm_eps
    tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))

    n_seq, seq_len = calib_chunks.shape
    proj_shapes = {
        "self_attn.q_proj": (n_q * hd, d),
        "self_attn.k_proj": (n_kv * hd, d),
        "self_attn.v_proj": (n_kv * hd, d),
        "self_attn.o_proj": (d, n_q * hd),
        "mlp.gate_proj": (d_ff, d),
        "mlp.up_proj": (d_ff, d),
        "mlp.down_proj": (d, d_ff),
    }
    dims = sorted({dim for shp in proj_shapes.values() for dim in shp})
    rht_seeds = {dim: DEFAULT_RHT_SEEDS.get(dim, 20000 + dim) for dim in dims}

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    non_layer_sd: Dict[str, torch.Tensor] = {}
    packed_shards_cpu: Dict[str, torch.Tensor] = {}
    inv_scales_cpu: Dict[str, torch.Tensor] = {}
    core_a_cpu: Dict[str, torch.Tensor] = {}
    core_b_cpu: Dict[str, torch.Tensor] = {}
    rel_errs: List[float] = []
    seen_dtypes = set()
    t_pack = 0.0

    with SafetensorsShardReader(src_dir) as reader:
        # Step A: Embed on CPU so large BF16 embed_tokens never enters GPU VRAM during conversion!
        emb_cpu = reader.get_tensor("model.embed_tokens.weight").to(torch.bfloat16).contiguous()
        H_cur = F.embedding(calib_chunks.cpu().long(), emb_cpu)  # [n_seq, seq_len, d] BF16 on CPU
        non_layer_sd["model.embed_tokens.weight"] = emb_cpu
        if reader.has_key("model.norm.weight"):
            non_layer_sd["model.norm.weight"] = reader.get_tensor("model.norm.weight").to(torch.bfloat16).contiguous()
        if not tie_emb and reader.has_key("lm_head.weight"):
            non_layer_sd["lm_head.weight"] = reader.get_tensor("lm_head.weight").to(torch.bfloat16).contiguous()
        torch.cuda.empty_cache()

        # Precompute RoPE & RHT matrices ONCE on GPU
        rotary = Qwen3RotaryEmbedding(config=cfg, device=device)
        pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        dummy = torch.empty((1, seq_len, d), device=device, dtype=torch.bfloat16)
        cos_g, sin_g = rotary(dummy, pos)
        cos_g = cos_g.to(torch.bfloat16).contiguous()
        sin_g = sin_g.to(torch.bfloat16).contiguous()
        del rotary, dummy

        rht_f32 = {dim: make_rht_matrix(dim, seed=rht_seeds[dim], device=device, dtype=torch.float32) for dim in dims}

        # Step B: Stream STRICTLY 1 decoder layer at a time!
        for l_idx in range(n_layers):
            lp = f"model.layers.{l_idx}"
            # Norms for layer l
            in_ln = reader.get_tensor(f"{lp}.input_layernorm.weight").to(torch.bfloat16).contiguous()
            post_ln = reader.get_tensor(f"{lp}.post_attention_layernorm.weight").to(torch.bfloat16).contiguous()
            q_ln = reader.get_tensor(f"{lp}.self_attn.q_norm.weight").to(torch.bfloat16).contiguous()
            k_ln = reader.get_tensor(f"{lp}.self_attn.k_norm.weight").to(torch.bfloat16).contiguous()
            non_layer_sd[f"{lp}.input_layernorm.weight"] = in_ln
            non_layer_sd[f"{lp}.post_attention_layernorm.weight"] = post_ln
            non_layer_sd[f"{lp}.self_attn.q_norm.weight"] = q_ln
            non_layer_sd[f"{lp}.self_attn.k_norm.weight"] = k_ln

            in_ln_g = in_ln.to(device)
            post_ln_g = post_ln.to(device)
            q_ln_g = q_ln.to(device)
            k_ln_g = k_ln.to(device)

            # Dequantize JUST this 1 layer's 7 projections on GPU via fused hiprtc kernels
            W_f32: Dict[str, torch.Tensor] = {}
            W_bf: Dict[str, torch.Tensor] = {}
            for pk in PROJ_KEYS:
                w_g, dt_tag = _load_proj_f32_on_gpu(reader, f"{lp}.{pk}", device, fp8_block_size)
                seen_dtypes.add(dt_tag)
                W_f32[pk] = w_g
                W_bf[pk] = w_g.to(torch.bfloat16)

            # Forward layer l across calibration batches to collect exact Grams + H_next
            grams: Dict[str, torch.Tensor] = {}
            def _accum_gram(name: str, x_t: torch.Tensor):
                x2 = x_t.float().reshape(-1, x_t.size(-1))
                if name not in grams:
                    grams[name] = x2.T @ x2
                else:
                    grams[name].addmm_(x2.T, x2)

            next_chunks = []
            for i in range(0, n_seq, batch_size):
                h = H_cur[i : i + batch_size].to(device, dtype=torch.bfloat16)
                B_i, S_i, _ = h.shape
                res = h
                hn = _rms_norm_w(h, in_ln_g, eps)
                _accum_gram("x_attn", hn)

                q = F.linear(hn, W_bf["self_attn.q_proj"]).view(B_i, S_i, n_q, hd)
                k = F.linear(hn, W_bf["self_attn.k_proj"]).view(B_i, S_i, n_kv, hd)
                v = F.linear(hn, W_bf["self_attn.v_proj"]).view(B_i, S_i, n_kv, hd)
                q = _rms_norm_w(q, q_ln_g, eps).transpose(1, 2)
                k = _rms_norm_w(k, k_ln_g, eps).transpose(1, 2)
                v = v.transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos_g, sin_g)
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True, enable_gqa=True)
                a = a.transpose(1, 2).contiguous().view(B_i, S_i, n_q * hd)
                _accum_gram("x_o", a)
                h = res + F.linear(a, W_bf["self_attn.o_proj"])

                res = h
                hn = _rms_norm_w(h, post_ln_g, eps)
                _accum_gram("x_mlp", hn)
                g = F.linear(hn, W_bf["mlp.gate_proj"])
                u = F.linear(hn, W_bf["mlp.up_proj"])
                act = F.silu(g) * u
                _accum_gram("x_dn", act)
                h = res + F.linear(act, W_bf["mlp.down_proj"])
                next_chunks.append(h.cpu())

            H_cur = torch.cat(next_chunks, dim=0)
            del W_bf, next_chunks, in_ln_g, post_ln_g, q_ln_g, k_ln_g

            # Pack all 7 projections of layer l immediately to 24-bit E8 Voronoi
            t_q0 = time.perf_counter()
            for pk in PROJ_KEYS:
                W_orig = W_f32.pop(pk)
                M, N = W_orig.shape
                H = grams[HKEY_MAP[pk]]
                Q_M, Q_N = rht_f32[M], rht_f32[N]

                H_rot = Q_N @ H @ Q_N.T
                H_rot = 0.5 * (H_rot + H_rot.T)
                damp_r = damp_rel * (H_rot.diag().mean().item() + 1e-8)
                H_rot.diagonal().add_(damp_r)
                L_hr = torch.linalg.cholesky(H_rot)
                H_inv = torch.cholesky_inverse(L_hr)
                U_rot = torch.linalg.cholesky(0.5 * (H_inv + H_inv.T), upper=True)
                del L_hr, H_inv

                if hsvd_rank > 0:
                    H_d = 0.5 * (H + H.T)
                    damp_h = damp_rel * (H_d.diag().mean().item() + 1e-8)
                    H_d.diagonal().add_(damp_h)
                    L_h = torch.linalg.cholesky(H_d)
                    A, B_t = _hsvd_lowrank(W_orig, L_h, hsvd_rank)
                    C = A @ B_t
                    for _ in range(max(1, hsvd_alt_iters)):
                        R_rot = Q_M @ (W_orig - C) @ Q_N.T
                        row_std = R_rot.std(dim=1, keepdim=True).clamp(min=1e-8)
                        c_scale = c_opt / row_std
                        inv_sc = (1.0 / c_scale).squeeze(1).to(torch.bfloat16).contiguous()
                        Q_rot, pk_u8 = gptq_e8_voronoi_pack_hip(R_rot, U_rot, c_scale, H_rot=H_rot)
                        E_hat = Q_M.T @ Q_rot @ Q_N
                        A, B_t = _hsvd_lowrank(W_orig - E_hat, L_h, hsvd_rank)
                        C = A @ B_t
                    W_hat = C + E_hat
                    sk = _safe_key(l_idx, pk)
                    core_a_cpu[sk] = A.to(torch.bfloat16).cpu()
                    core_b_cpu[sk] = B_t.to(torch.bfloat16).cpu()
                    del H_d, L_h, A, B_t, C, E_hat, R_rot
                else:
                    W_rot = Q_M @ W_orig @ Q_N.T
                    row_std = W_rot.std(dim=1, keepdim=True).clamp(min=1e-8)
                    c_scale = c_opt / row_std
                    inv_sc = (1.0 / c_scale).squeeze(1).to(torch.bfloat16).contiguous()
                    Q_rot, pk_u8 = gptq_e8_voronoi_pack_hip(W_rot, U_rot, c_scale, H_rot=H_rot)
                    W_hat = Q_M.T @ Q_rot @ Q_N
                    sk = _safe_key(l_idx, pk)
                    del W_rot
                del H_rot

                dW = W_hat - W_orig
                y_sq = (W_orig @ H * W_orig).sum().item()
                e_sq = (dW @ H * dW).sum().item()
                rel_errs.append(math.sqrt(max(0.0, e_sq) / max(1e-12, y_sq)))

                packed_shards_cpu[sk] = pk_u8.cpu()
                inv_scales_cpu[sk] = inv_sc.cpu()
                del W_orig, Q_rot, U_rot, W_hat, pk_u8, inv_sc
            t_pack += time.perf_counter() - t_q0

            del grams, W_f32
            if d_ff >= 12288 or (l_idx + 1) % 4 == 0:
                torch.cuda.empty_cache()

        del rht_f32, H_cur, cos_g, sin_g
        gc.collect()
        torch.cuda.empty_cache()

    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)

    # Assert ZERO dense layer keys & ZERO duplicate tied lm_head
    dense_found = [
        k for k in non_layer_sd
        if "model.layers." in k and any(p in k for p in (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.", ".gate_proj.", ".up_proj.", ".down_proj."))
    ]
    assert len(dense_found) == 0, f"Dense layer keys leaked into checkpoint: {dense_found[:5]}"
    if tie_emb:
        non_layer_sd.pop("lm_head.weight", None)

    embed_quant_payload = None
    embed_bytes = 0
    if embed_quant_mode is not None:
        assert embed_quant_mode in ("int8", "int4_g64"), f"Unsupported embed_quant_mode: {embed_quant_mode}"
        q_fn = quantize_embed_int8 if embed_quant_mode == "int8" else quantize_embed_int4_g64
        emb_bf = non_layer_sd.pop("model.embed_tokens.weight")
        V_e, d_e = emb_bf.shape
        wq, sc = q_fn(emb_bf)
        embed_quant_payload = {
            "mode": embed_quant_mode,
            "vocab_size": int(V_e),
            "hidden_size": int(d_e),
            "weight": wq.cpu(),
            "scale": sc.cpu(),
        }
        embed_bytes += wq.numel() + sc.numel() * 2
        if "lm_head.weight" in non_layer_sd:
            lm_bf = non_layer_sd.pop("lm_head.weight")
            lwq, lsc = q_fn(lm_bf)
            embed_quant_payload["lm_weight"] = lwq.cpu()
            embed_quant_payload["lm_scale"] = lsc.cpu()
            embed_bytes += lwq.numel() + lsc.numel() * 2
    else:
        embed_bytes += non_layer_sd["model.embed_tokens.weight"].numel() * 2
        if "lm_head.weight" in non_layer_sd:
            embed_bytes += non_layer_sd["lm_head.weight"].numel() * 2

    payload = {
        "format": "odc_e8_voronoi_3bit_v1",
        "config_dict": cfg.to_dict(),
        "proj_shapes": proj_shapes,
        "rht_seeds": rht_seeds,
        "non_layer_state_dict": non_layer_sd,
        "packed_shards": packed_shards_cpu,
        "inv_scales": inv_scales_cpu,
    }
    if embed_quant_payload is not None:
        payload["embed_quant"] = embed_quant_payload
    if hsvd_rank > 0:
        payload["core_a"] = core_a_cpu
        payload["core_b"] = core_b_cpu
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_ckpt_path))
    packed_body_bytes = (
        sum(t.numel() for t in packed_shards_cpu.values())
        + sum(t.numel() * 2 for t in inv_scales_cpu.values())
        + sum(t.numel() * 2 for t in core_a_cpu.values())
        + sum(t.numel() * 2 for t in core_b_cpu.values())
    )
    core_bytes = sum(t.numel() * 2 for t in core_a_cpu.values()) + sum(t.numel() * 2 for t in core_b_cpu.values())

    return {
        "src_dir": str(src_dir),
        "out_ckpt": str(out_ckpt_path),
        "source_dtypes": sorted(seen_dtypes),
        "embed_mode": embed_quant_mode or "bf16",
        "embed_mib": round(embed_bytes / (1024 ** 2), 2),
        "hsvd_rank": int(hsvd_rank),
        "hsvd_alt_iters": int(hsvd_alt_iters) if hsvd_rank > 0 else 0,
        "core_mib": round(core_bytes / (1024 ** 2), 2),
        "untied_embeddings": not tie_emb,
        "peak_vram_mib": peak_vram_mib,
        "pack_sec": round(t_pack, 2),
        "total_convert_sec": round(time.perf_counter() - t0, 2),
        "file_mib": round(out_ckpt_path.stat().st_size / (1024 ** 2), 2),
        "packed_body_mib": round(packed_body_bytes / (1024 ** 2), 2),
        "dense_layer_keys": 0,
        "mean_rel_out_err_pct": round(100.0 * sum(rel_errs) / len(rel_errs), 3),
        "max_rel_out_err_pct": round(100.0 * max(rel_errs), 3),
    }


@torch.no_grad()
def export_qwen3_to_8bit_safetensors(
    bf16_model_dir: Path,
    out_dir: Path,
    mode: str,
    block_size: Tuple[int, int] = (128, 128),
) -> dict:
    """
    Create an authentic HF-compatible 8-bit safetensors checkpoint (`fp8` blockwise
    or `int8` per-channel) from a BF16 Qwen3 directory for offline Branch A6 testing.
    """
    assert mode in ("fp8", "int8")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = json.loads((Path(bf16_model_dir) / "config.json").read_text(encoding="utf-8"))
    bm, bn = block_size
    tensors_out: Dict[str, torch.Tensor] = {}

    with SafetensorsShardReader(Path(bf16_model_dir)) as reader:
        for k in reader.keys():
            t = reader.get_tensor(k)
            is_layer_proj = ("model.layers." in k) and any(p in k for p in (".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight", ".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"))
            if not is_layer_proj:
                tensors_out[k] = t.contiguous()
                continue

            wf = t.float()
            M, N = wf.shape
            if mode == "fp8":
                assert M % bm == 0 and N % bn == 0, f"Shape {(M, N)} not divisible by {block_size}"
                blocks = wf.view(M // bm, bm, N // bn, bn).permute(0, 2, 1, 3)  # [mb, nb, bm, bn]
                amax = blocks.abs().amax(dim=(2, 3)).clamp(min=1e-12)
                sc_inv = (amax / 448.0).to(torch.float32)  # [mb, nb]
                q_blk = (blocks / sc_inv.unsqueeze(-1).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                w_fp8 = q_blk.permute(0, 2, 1, 3).contiguous().view(M, N)
                tensors_out[k] = w_fp8
                tensors_out[k.replace(".weight", ".weight_scale_inv")] = sc_inv.contiguous()
            else:
                amax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
                sc = (amax / 127.0).squeeze(1).to(torch.float32)  # [M]
                w_i8 = (wf / sc.unsqueeze(1)).round().clamp(-127.0, 127.0).to(torch.int8).contiguous()
                tensors_out[k] = w_i8
                tensors_out[k.replace(".weight", ".weight_scale")] = sc.contiguous()

    if mode == "fp8":
        cfg_dict["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [bm, bn],
        }
    else:
        cfg_dict["quantization_config"] = {"quant_method": "int8_per_channel"}

    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    sf_path = out_dir / "model.safetensors"
    save_file(tensors_out, str(sf_path))
    return {
        "mode": mode,
        "out_dir": str(out_dir),
        "safetensors_mib": round(sf_path.stat().st_size / (1024 ** 2), 2),
        "num_tensors": len(tensors_out),
    }
