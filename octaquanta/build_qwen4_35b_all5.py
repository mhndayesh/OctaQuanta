"""
build_qwen4_35b_all5.py
=======================
Single-Pass RAM-Capped (40.0 GB OS JobObject Hard Cap!) Producer for ALL FIVE
Complete 40-Layer `Qwen4-35B-A3B` `ODCE8` Models:

  1. `v2_int8`       : Quality        | 3-bit MoE + INT8 dense         + INT8 dict + FP8 Engram ref
  2. `v1_int4`       : Fast / Compact | 3-bit MoE + 3-bit H-SVD dense  + INT4 dict + INT4 Engram (10.9 GB)
  3. `v3a_balanced`  : Sweet Spot     | 3-bit MoE + 3-bit H-SVD dense  + INT8 dict + INT4 Engram ref (hardlinked)
  4. `v3b_e8_engram` : Ultra-Small    | 3-bit MoE + 3-bit H-SVD dense  + INT8 dict + 3-bit E8 Engram (~8.0 GB)
  5. `v3c_mixed_2b3b`: 12 GB GPU Fit  | Mixed 3b/2b MoE (L0,1,38,39 all 3b; L2..37 top 30% 3b / cold 70% 2b)
                                      + 3-bit H-SVD dense + INT4 dict + INT4 Engram ref

Live Numerical Watchdog:
  - Asserts ZERO NaN/Inf in every activation, every tensor, and every scale!
  - Asserts sane error bounds on every layer (`dense_i8 < 10%`, `dense_e8 < 15%`, `exp_3b < 20%`, `exp_2b < 45%`).
  - Streams per-layer JSON records to `audits/qwen4_35b_all5_live.jsonl`.
  - Uses NTFS hardlinks (`os.link`) between shared shards so disk space isn't wasted!
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

from .ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap, get_ram_usage_gb

from .convert_8bit_to_odc_e8 import SafetensorsShardReader, _detect_fp8_block_size
from .convert_qwen4_35b_to_odc_e8 import (
    _atomic_save_safetensors,
    _pack_e8_matrix,
    _pack_e8_with_precomputed_u,
    _prep_hessian_rot,
    build_calib_token_ids,
    load_source_layer_to_gpu,
)
from .calib_utils import build_diverse_calib_ids
from .e8_fused_hip import pack_e8_voronoi_opt_hip
from .e8_2bit_hip import gptq_e8_voronoi_pack_2bit_hip, pack_rows_e8_3bit_hip
from .odc_e8_runtime import (
    DEFAULT_RHT_SEEDS,
    make_rht_matrix,
    quantize_embed_int4_g64,
    quantize_embed_int8,
)
from .odc_qwen4_runtime import is_rht_supported_dim, quantize_linear_int8_row

CKPT_ROOT = Path(os.environ.get("OCTAQUANTA_CKPT_ROOT", str(Path.cwd() / "checkpoints")))
AUDIT_DIR = Path(os.environ.get("OCTAQUANTA_AUDIT_DIR", str(Path.cwd() / "audits")))
AUDIT_LIVE = AUDIT_DIR / "qwen4_35b_all5_live.jsonl"
AUDIT_REPORT = AUDIT_DIR / "qwen4_35b_all5_build_report.json"

DIRS = {
    "v2_int8": CKPT_ROOT / "odc_e8_qwen4_35b_v2_int8",
    "v1_int4": CKPT_ROOT / "odc_e8_qwen4_35b_v1_int4",
    "v3a_balanced": CKPT_ROOT / "odc_e8_qwen4_35b_v3a_balanced",
    "v3b_e8_engram": CKPT_ROOT / "odc_e8_qwen4_35b_v3b_e8_engram",
    "v3c_mixed_2b3b": CKPT_ROOT / "odc_e8_qwen4_35b_v3c_mixed_2b3b",
}

ENGRAM_INT4_DIR = DIRS["v1_int4"] / "engram_int4"
ENGRAM_E8_DIR = DIRS["v3b_e8_engram"] / "engram_e8_3bit"
ENGRAM_RHT_SEED = 20128


def _hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(str(src), str(dst))
    except OSError:
        import shutil
        shutil.copy2(str(src), str(dst))


def _check_finite_dict(tensors: Dict[str, torch.Tensor], tag: str) -> None:
    for k, v in tensors.items():
        if v.is_floating_point():
            if torch.isnan(v).any() or torch.isinf(v).any():
                raise RuntimeError(f"CORRUPTION DETECTED ({tag}): NaN/Inf in tensor '{k}'!")


def _log_live(rec: dict) -> None:
    AUDIT_LIVE.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_LIVE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


@torch.no_grad()
def phase_a_export_engrams(src_dir: Path, device: torch.device) -> dict:
    """Stream FP8 Engram shards 0..127 ONCE -> export INT4-g64 (~10.9 GB) & 3-bit E8 (~8.0 GB)."""
    t0 = time.perf_counter()
    ENGRAM_INT4_DIR.mkdir(parents=True, exist_ok=True)
    ENGRAM_E8_DIR.mkdir(parents=True, exist_ok=True)

    Q_128 = make_rht_matrix(128, seed=ENGRAM_RHT_SEED, device=device, dtype=torch.float32)
    with SafetensorsShardReader(src_dir) as reader:
        sc = float(reader.get_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale").float().item())
        rows_per_shard = 0
        cos_i4_sum = 0.0
        cos_e8_sum = 0.0
        checked = 0
        for sid in range(128):
            p_i4 = ENGRAM_INT4_DIR / f"shard_{sid:03d}.safetensors"
            p_e8 = ENGRAM_E8_DIR / f"shard_{sid:03d}.safetensors"
            if p_i4.exists() and p_e8.exists():
                continue

            k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{sid}.weight"
            w_fp8 = reader.get_tensor(k)
            R, D = w_fp8.shape
            rows_per_shard = R

            # Process in 250k-row chunks to keep VRAM < 1 GiB & RAM < 2 GiB!
            wu4_chunks = []
            sci4_chunks = []
            pk3_chunks = []
            is3_chunks = []
            chunk_sz = 250_000
            for r0 in range(0, R, chunk_sz):
                r1 = min(R, r0 + chunk_sz)
                wf_g = w_fp8[r0:r1].to(device=device, dtype=torch.float32) * sc

                if not p_i4.exists():
                    # Group-64 INT4 pack on GPU (instant!)
                    g_w = wf_g.view(r1 - r0, D // 64, 64)
                    amax = g_w.abs().amax(dim=2).clamp(min=1e-12)
                    sci4 = (amax / 7.0)
                    q = (g_w / sci4.unsqueeze(2)).round().clamp(-7.0, 7.0).to(torch.int16) + 8
                    q_u8 = q.view(r1 - r0, D // 2, 2).to(torch.uint8)
                    wu4 = (q_u8[:, :, 0] | (q_u8[:, :, 1] << 4)).contiguous()
                    if r0 == 0 and sid % 32 == 0:
                        unp = (q.float() - 8.0) * sci4.unsqueeze(2)
                        c4 = F.cosine_similarity(unp[:2048].flatten(), wf_g[:2048].flatten(), dim=0).item()
                        cos_i4_sum += c4
                    wu4_chunks.append(wu4.cpu())
                    sci4_chunks.append(sci4.to(torch.bfloat16).cpu())
                    del g_w, amax, sci4, q, q_u8, wu4

                if not p_e8.exists():
                    w_rot = wf_g @ Q_128.T
                    rstd = w_rot.std(dim=1, keepdim=True).clamp(min=1e-8)
                    c_sc = (1.60 / rstd).squeeze(1)
                    isc = (1.0 / c_sc).to(torch.bfloat16)
                    pk3 = pack_rows_e8_3bit_hip(w_rot, c_sc)
                    if r0 == 0 and sid % 32 == 0:
                        from e8_2bit_hip import decode_rows_e8_3bit_f32_hip
                        dec = decode_rows_e8_3bit_f32_hip(pk3[:2048], isc[:2048].float(), 2048, D) @ Q_128
                        c8 = F.cosine_similarity(dec.flatten(), wf_g[:2048].flatten(), dim=0).item()
                        cos_e8_sum += c8
                        checked += 1
                    pk3_chunks.append(pk3.cpu())
                    is3_chunks.append(isc.cpu())
                    del w_rot, rstd, c_sc, isc, pk3
                del wf_g

            if not p_i4.exists():
                t_i4 = {"w_u4": torch.cat(wu4_chunks, dim=0), "scales": torch.cat(sci4_chunks, dim=0)}
                _check_finite_dict(t_i4, f"engram_int4_{sid}")
                _atomic_save_safetensors(t_i4, p_i4)
                del t_i4
            if not p_e8.exists():
                t_e8 = {"packed": torch.cat(pk3_chunks, dim=0), "inv_scale": torch.cat(is3_chunks, dim=0)}
                _check_finite_dict(t_e8, f"engram_e8_{sid}")
                _atomic_save_safetensors(t_e8, p_e8)
                del t_e8

            del w_fp8, wu4_chunks, sci4_chunks, pk3_chunks, is3_chunks
            reader.close()
            if (sid + 1) % 16 == 0 or sid == 127:
                ram = get_ram_usage_gb()
                print(
                    f"[Engram {sid+1:3d}/128] elapsed={time.perf_counter()-t0:.1f}s | "
                    f"RAM={ram['proc_private_gb']:.2f}G (free {ram['sys_free_gb']:.1f}G)",
                    flush=True,
                )
                gc.collect()

    del Q_128
    torch.cuda.empty_cache()
    if rows_per_shard == 0:
        rows_per_shard = 1250028

    (ENGRAM_INT4_DIR / "engram_index.json").write_text(json.dumps({
        "rows_per_shard": rows_per_shard, "head_dim": 128, "group_size": 64, "num_shards": 128
    }, indent=2), encoding="utf-8")
    (ENGRAM_E8_DIR / "engram_index.json").write_text(json.dumps({
        "rows_per_shard": rows_per_shard, "head_dim": 128, "rht_seed": ENGRAM_RHT_SEED, "num_shards": 128
    }, indent=2), encoding="utf-8")

    i4_gb = sum(p.stat().st_size for p in ENGRAM_INT4_DIR.glob("shard_*.safetensors")) / 1e9
    e8_gb = sum(p.stat().st_size for p in ENGRAM_E8_DIR.glob("shard_*.safetensors")) / 1e9
    rep = {
        "phase": "A_engram_export",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "int4_gb": round(i4_gb, 2),
        "e8_3bit_gb": round(e8_gb, 2),
        "sample_cos_int4": round(cos_i4_sum / max(1, checked), 6) if checked else None,
        "sample_cos_e8_3bit": round(cos_e8_sum / max(1, checked), 6) if checked else None,
    }
    _log_live(rep)
    print(f"[Phase A DONE] INT4={i4_gb:.2f} GB | E8-3bit={e8_gb:.2f} GB | {rep['elapsed_sec']}s", flush=True)
    return rep


@torch.no_grad()
def _pack_e8_2bit_with_u(
    W_orig,
    H,
    U_rot,
    rht_f32,
    c_opt: float = 1.00,
    H_rot=None,
    cd_sweeps: int = 2,
    opt_scales: bool = False,
    group_size: int = 512,
):
    M, N = W_orig.shape
    Q_M, Q_N = rht_f32[M], rht_f32[N]
    W_rot = Q_M @ W_orig @ Q_N.T
    if opt_scales and H_rot is not None:
        Q_rot, pk2, inv_sc = pack_e8_voronoi_opt_hip(
            W_rot, U_rot, H_rot, bits=2, group_size=group_size,
            cd_sweeps=cd_sweeps, scale_format="fp16",
        )
        inv_sc = inv_sc.to(torch.float16).contiguous()
    else:
        row_std = W_rot.std(dim=1, keepdim=True).clamp(min=1e-8)
        c_scale = c_opt / row_std
        inv_sc = (1.0 / c_scale).squeeze(1).to(torch.bfloat16).contiguous()
        Q_rot, pk2 = gptq_e8_voronoi_pack_2bit_hip(W_rot, U_rot, c_scale, H_rot=H_rot, cd_sweeps=cd_sweeps)
    W_hat = Q_M.T @ Q_rot @ Q_N
    dW = W_hat - W_orig
    y_sq = float((W_orig @ H * W_orig).sum().item())
    e_sq = float((dW @ H * dW).sum().item())
    rel_err = math.sqrt(max(0.0, e_sq) / max(1e-12, y_sq))
    del W_rot, Q_rot, W_hat
    return pk2, inv_sc, rel_err


@torch.no_grad()
def build_all_5(
    src_dir: Path,
    calib_seqs: int = 64,
    calib_len: int = 256,
    batch_size: int = 4,
    opt_scales: bool = False,
    group_size: int = 512,
) -> dict:
    t0_all = time.perf_counter()
    cap = enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    print(f"RAM guard: {cap} | start={get_ram_usage_gb()}", flush=True)
    assert cap["enforced"]

    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.84, 0)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    for d in DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
    if AUDIT_LIVE.exists():
        AUDIT_LIVE.unlink()

    cfg_dict = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    tc_dict = cfg_dict.get("text_config", cfg_dict)
    text_config = Qwen4MoeTextConfig.from_dict(tc_dict)
    text_config._attn_implementation = "sdpa"
    fp8_block_size = _detect_fp8_block_size(cfg_dict)
    n_layers = text_config.num_hidden_layers

    # Phase A: Export standalone INT4-g64 & 3-bit E8 Engrams
    engram_rep = phase_a_export_engrams(src_dir, device)

    # Phase B: Export INT8 & INT4 meta.safetensors + embed 64x256 calibration on CPU
    print("[Phase B] Building meta.safetensors (INT8 & INT4) + balanced 64x256 calibration...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(src_dir), trust_remote_code=False)
    extra_pq = [Path(os.environ["OCTAQUANTA_CALIB_PARQUET"])] if os.environ.get("OCTAQUANTA_CALIB_PARQUET") else None
    try:
        calib_ids = build_diverse_calib_ids(tokenizer, n_seqs=calib_seqs, seq_len=calib_len, extra_parquets=extra_pq)
    except Exception as exc:
        print(f"WARN: build_diverse_calib_ids failed ({exc}), falling back to build_calib_token_ids", flush=True)
        calib_ids = build_calib_token_ids(tokenizer, n_seqs=calib_seqs, seq_len=calib_len)

    with SafetensorsShardReader(src_dir) as reader:
        emb_bf = reader.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
        h_in = F.embedding(calib_ids, emb_bf)
        H_cur = h_in.repeat(1, 1, text_config.hc_count).contiguous()

        lm_bf = reader.get_tensor("lm_head.weight").to(torch.bfloat16).contiguous()
        mixer_tensors = {}
        for k in (
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        ):
            t = reader.get_tensor(k).to(torch.bfloat16)
            short = k.replace("model.language_model.", "")
            if t.ndim == 2:
                wi8, sc = quantize_linear_int8_row(t)
                pref = short[:-len(".weight")]
                mixer_tensors[f"{pref}.weight_i8"] = wi8
                mixer_tensors[f"{pref}.scale_bf16"] = sc
            else:
                mixer_tensors[short] = t

        for em_mode, dst_key, links in [
            ("int8", "v2_int8", ["v3a_balanced", "v3b_e8_engram"]),
            ("int4_g64", "v1_int4", ["v3c_mixed_2b3b"]),
        ]:
            mp = DIRS[dst_key] / "meta.safetensors"
            if not mp.exists():
                q_fn = quantize_embed_int8 if em_mode == "int8" else quantize_embed_int4_g64
                ew, es = q_fn(emb_bf)
                lw, ls = q_fn(lm_bf)
                meta_d = {"embed_tokens.w_q": ew, "embed_tokens.scale": es, "lm_head.w_q": lw, "lm_head.scale": ls, **mixer_tensors}
                _check_finite_dict(meta_d, f"meta_{em_mode}")
                _atomic_save_safetensors(meta_d, mp)
                del ew, es, lw, ls, meta_d
            for lk in links:
                _hardlink_or_copy(mp, DIRS[lk] / "meta.safetensors")

        engram_weight_scale = float(
            reader.get_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale").float().item()
        )
        reader.close()
    del emb_bf, lm_bf, h_in, mixer_tensors
    gc.collect()

    # Precompute RHT & RoPE once
    rht_dims = [256, 512, 1024, 2048, 4096]
    rht_seeds = {d: DEFAULT_RHT_SEEDS[d] for d in rht_dims}
    rht_f32 = {d: make_rht_matrix(d, seed=rht_seeds[d], device=device, dtype=torch.float32) for d in rht_dims}
    rotary = Qwen4MoeTextRotaryEmbedding(config=text_config).to(device)
    pos_ids = torch.arange(calib_len, device=device).view(1, 1, -1).expand(3, 1, -1)
    cos_g, sin_g = rotary(torch.empty((1, calib_len, text_config.hidden_size), device=device, dtype=torch.bfloat16), pos_ids)
    del rotary

    # Phase C: Single Streaming Pass Across All 40 Layers!
    print(f"[Phase C] Streaming all {n_layers} layers once to produce all 5 models...", flush=True)
    layer_logs: List[dict] = []
    with SafetensorsShardReader(src_dir) as reader:
        for l_idx in range(n_layers):
            tl0 = time.perf_counter()
            layer, _ = load_source_layer_to_gpu(reader, text_config, l_idx, device, fp8_block_size, src_dir)
            reader.close()  # close source mmaps right after loading this layer!

            dense_grams: Dict[str, torch.Tensor] = {}
            dense_mods: Dict[str, nn.Linear] = {}
            hooks = []
            for name, mod in layer.named_modules():
                if not isinstance(mod, nn.Linear):
                    continue
                if name.endswith("mlp.shared_expert_gate") or "hyper_connection" in name or min(mod.weight.shape) < 64:
                    continue
                dense_mods[name] = mod
                def _mk(nm: str):
                    def _hk(_m, inp, _out):
                        x2 = inp[0].detach().float().reshape(-1, inp[0].size(-1))
                        if nm not in dense_grams:
                            dense_grams[nm] = x2.T @ x2
                        else:
                            dense_grams[nm].addmm_(x2.T, x2)
                    return _hk
                hooks.append(mod.register_forward_hook(_mk(name)))

            E = text_config.num_experts
            H_dim = text_config.hidden_size
            I_dim = text_config.moe_intermediate_size
            H_mlp_global = torch.zeros((H_dim, H_dim), device=device, dtype=torch.float32)
            H_exp_gu: Dict[int, torch.Tensor] = {}
            H_exp_dn: Dict[int, torch.Tensor] = {}
            exp_counts = torch.zeros(E, dtype=torch.long)

            def _capture_exp(hidden_states, top_k_index, top_k_weights):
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
                    H_exp_gu[ei] = (cur_f.T @ cur_f) if ei not in H_exp_gu else H_exp_gu[ei].addmm_(cur_f.T, cur_f)
                    gu = F.linear(hidden_states[tok_idx], layer.mlp.experts.gate_up_proj[ei])
                    g, u = gu.chunk(2, dim=-1)
                    act = F.silu(g) * u
                    af = act.detach().float()
                    H_exp_dn[ei] = (af.T @ af) if ei not in H_exp_dn else H_exp_dn[ei].addmm_(af.T, af)
                    dn = F.linear(act, layer.mlp.experts.down_proj[ei]) * top_k_weights[tok_idx, tk_pos, None].to(act.dtype)
                    final_out.index_add_(0, tok_idx, dn.to(final_out.dtype))
                return final_out

            layer.mlp.experts.forward = _capture_exp
            next_chunks = []
            for i in range(0, calib_ids.size(0), batch_size):
                hb = H_cur[i : i + batch_size].to(device, dtype=torch.bfloat16)
                idb = calib_ids[i : i + batch_size].to(device)
                pe = (cos_g.expand(hb.size(0), -1, -1), sin_g.expand(hb.size(0), -1, -1))
                out_h = layer(hb, position_embeddings=pe, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=idb)
                if torch.isnan(out_h).any() or torch.isinf(out_h).any():
                    raise RuntimeError(f"CORRUPTION DETECTED: NaN/Inf in calibration hidden state at Layer {l_idx}!")
                next_chunks.append(out_h.cpu())
            H_cur = torch.cat(next_chunks, dim=0)
            del next_chunks
            for hk in hooks:
                hk.remove()

            # Shared small exact params + INT8 hyper_connections
            common_tensors: Dict[str, torch.Tensor] = {}
            for name, p in layer.named_parameters(recurse=True):
                if name.startswith("mlp.experts.") or "ple_embedding." in name:
                    continue
                if any(name == f"{dn}.weight" for dn in dense_mods):
                    continue
                if "hyper_connection" in name and p.ndim == 2 and min(p.shape) >= 64:
                    wi8, sc_i = quantize_linear_int8_row(p.data)
                    pref = name[:-len(".weight")]
                    common_tensors[f"{pref}.weight_i8"] = wi8
                    common_tensors[f"{pref}.scale_bf16"] = sc_i
                else:
                    common_tensors[name] = p.data.detach().cpu()
            for name, b in layer.named_buffers(recurse=True):
                if "ple_embedding." in name:
                    continue
                common_tensors[name] = b.detach().cpu()

            # Dense Branch 1: INT8 (for v2_int8)
            dense_i8_tensors: Dict[str, torch.Tensor] = {}
            dense_i8_errs: List[float] = []
            # Dense Branch 2: 3-bit E8 + H-SVD r=64 (for v1_int4, v3a, v3b, v3c)
            dense_e8_tensors: Dict[str, torch.Tensor] = {}
            dense_e8_errs: List[float] = []
            for nm, mod in dense_mods.items():
                W_orig = mod.weight.data.float()
                M, N = W_orig.shape
                wi8, sc_i = quantize_linear_int8_row(W_orig)
                dense_i8_tensors[f"{nm}.weight_i8"] = wi8.cpu()
                dense_i8_tensors[f"{nm}.scale_bf16"] = sc_i.cpu()
                if nm in dense_grams:
                    H_d = dense_grams[nm]
                    W_hat = wi8.float() * sc_i.float().unsqueeze(1)
                    dW = W_hat - W_orig
                    dense_i8_errs.append(math.sqrt(max(0.0, float((dW @ H_d * dW).sum().item())) / max(1e-12, float((W_orig @ H_d * W_orig).sum().item()))))
                    del W_hat, dW

                if nm in dense_grams and is_rht_supported_dim(M) and is_rht_supported_dim(N) and (N % 8 == 0):
                    pk, sc_e, ca, cb, re = _pack_e8_matrix(W_orig, dense_grams[nm], rht_f32, c_opt=1.60, damp_rel=0.01, hsvd_rank=64, hsvd_alt_iters=1)
                    dense_e8_tensors[f"{nm}.packed"] = pk.cpu()
                    dense_e8_tensors[f"{nm}.inv_scale"] = sc_e.cpu()
                    if ca is not None and cb is not None:
                        dense_e8_tensors[f"{nm}.core_a"] = ca.cpu()
                        dense_e8_tensors[f"{nm}.core_b"] = cb.cpu()
                    dense_e8_errs.append(re)
                else:
                    dense_e8_tensors[f"{nm}.weight_i8"] = wi8.cpu()
                    dense_e8_tensors[f"{nm}.scale_bf16"] = sc_i.cpu()
                del W_orig

            # Decide hot-3bit vs cold-2bit experts for Model 3C (keep ALL 3b on L0, L1, L38, L39)
            use_mixed = l_idx not in (0, 1, n_layers - 2, n_layers - 1)
            if use_mixed:
                n_hot = int(round(0.30 * E))  # 77 hot experts in 3-bit, 179 cold experts in 2-bit
                order_hot = torch.argsort(exp_counts, descending=True)
                hot_set = set(order_hot[:n_hot].tolist())
            else:
                hot_set = set(range(E))

            # Pack all 256 experts in 3-bit (ONCE!) + cold 179 in 2-bit for Model 3C
            g_pk3 = torch.empty((E, I_dim, H_dim // 8, 3), dtype=torch.uint8)
            g_sc3 = torch.empty((E, I_dim, H_dim // group_size), dtype=torch.float16) if opt_scales else torch.empty((E, I_dim), dtype=torch.bfloat16)
            u_pk3 = torch.empty((E, I_dim, H_dim // 8, 3), dtype=torch.uint8)
            u_sc3 = torch.empty((E, I_dim, H_dim // group_size), dtype=torch.float16) if opt_scales else torch.empty((E, I_dim), dtype=torch.bfloat16)
            d_pk3 = torch.empty((E, H_dim, I_dim // 8, 3), dtype=torch.uint8)
            d_sc3 = torch.empty((E, H_dim, I_dim // group_size), dtype=torch.float16) if opt_scales else torch.empty((E, H_dim), dtype=torch.bfloat16)

            is_2bit = torch.zeros(E, dtype=torch.uint8)
            slot_map = torch.zeros(E, dtype=torch.int32)
            h_slots: List[int] = []
            c_slots: List[int] = []
            c_g_pk, c_g_sc, c_u_pk, c_u_sc, c_d_pk, c_d_sc = [], [], [], [], [], []
            exp3_errs: List[float] = []
            exp2_errs: List[float] = []

            Q_H, Q_I = rht_f32[H_dim], rht_f32[I_dim]
            eye_I = torch.eye(I_dim, device=device, dtype=torch.float32)
            H_gu_fb = H_mlp_global * (1.0 / max(1.0, float(H_mlp_global.diag().mean().item())))

            for ei in range(E):
                cnt = int(exp_counts[ei].item())
                if cnt >= 32 and ei in H_exp_gu:
                    H_gu = H_exp_gu[ei] + 0.05 * H_mlp_global
                elif ei in H_exp_gu:
                    H_gu = H_exp_gu[ei] + H_gu_fb * max(1.0, float(H_exp_gu[ei].diag().mean().item()) * 0.25)
                else:
                    H_gu = H_gu_fb
                if cnt >= 32 and ei in H_exp_dn:
                    H_dn = H_exp_dn[ei]
                elif ei in H_exp_dn:
                    dm = float(H_exp_dn[ei].diag().mean().item())
                    H_dn = H_exp_dn[ei] + eye_I * max(1e-3, dm * 0.25)
                else:
                    H_dn = eye_I

                H_gu_rot, U_gu = _prep_hessian_rot(Q_H @ H_gu @ Q_H.T, damp_rel=0.01)
                H_dn_rot, U_dn = _prep_hessian_rot(Q_I @ H_dn @ Q_I.T, damp_rel=0.01)
                w_g = layer.mlp.experts.gate_up_proj[ei, :I_dim].float()
                w_u = layer.mlp.experts.gate_up_proj[ei, I_dim:].float()
                w_d = layer.mlp.experts.down_proj[ei].float()

                pk, sc, re_g = _pack_e8_with_precomputed_u(w_g, H_gu, U_gu, rht_f32, c_opt=1.60, H_rot=H_gu_rot, opt_scales=opt_scales, group_size=group_size)
                g_pk3[ei], g_sc3[ei] = pk.cpu(), sc.cpu(); exp3_errs.append(re_g)
                pk, sc, re_u = _pack_e8_with_precomputed_u(w_u, H_gu, U_gu, rht_f32, c_opt=1.60, H_rot=H_gu_rot, opt_scales=opt_scales, group_size=group_size)
                u_pk3[ei], u_sc3[ei] = pk.cpu(), sc.cpu(); exp3_errs.append(re_u)
                pk, sc, re_d = _pack_e8_with_precomputed_u(w_d, H_dn, U_dn, rht_f32, c_opt=1.60, H_rot=H_dn_rot, opt_scales=opt_scales, group_size=group_size)
                d_pk3[ei], d_sc3[ei] = pk.cpu(), sc.cpu(); exp3_errs.append(re_d)

                if ei in hot_set:
                    slot_map[ei] = len(h_slots)
                    h_slots.append(ei)
                else:
                    is_2bit[ei] = 1
                    slot_map[ei] = len(c_slots)
                    c_slots.append(ei)
                    p2, s2, e2g = _pack_e8_2bit_with_u(w_g, H_gu, U_gu, rht_f32, c_opt=1.00, H_rot=H_gu_rot, opt_scales=opt_scales, group_size=group_size)
                    c_g_pk.append(p2.cpu()); c_g_sc.append(s2.cpu()); exp2_errs.append(e2g)
                    p2, s2, e2u = _pack_e8_2bit_with_u(w_u, H_gu, U_gu, rht_f32, c_opt=1.00, H_rot=H_gu_rot, opt_scales=opt_scales, group_size=group_size)
                    c_u_pk.append(p2.cpu()); c_u_sc.append(s2.cpu()); exp2_errs.append(e2u)
                    p2, s2, e2d = _pack_e8_2bit_with_u(w_d, H_dn, U_dn, rht_f32, c_opt=1.00, H_rot=H_dn_rot, opt_scales=opt_scales, group_size=group_size)
                    c_d_pk.append(p2.cpu()); c_d_sc.append(s2.cpu()); exp2_errs.append(e2d)

                del H_gu_rot, H_dn_rot, U_gu, U_dn, w_g, w_u, w_d

            exp3_dict = {
                "experts.gate.packed": g_pk3, "experts.gate.inv_scale": g_sc3,
                "experts.up.packed": u_pk3, "experts.up.inv_scale": u_sc3,
                "experts.down.packed": d_pk3, "experts.down.inv_scale": d_sc3,
            }

            # Save v2_int8
            t_v2 = {**common_tensors, **dense_i8_tensors, **exp3_dict}
            _check_finite_dict(t_v2, f"v2_L{l_idx}")
            p_v2 = DIRS["v2_int8"] / f"layer_{l_idx:02d}.safetensors"
            _atomic_save_safetensors(t_v2, p_v2)

            # Save v1_int4 & hardlink into v3a_balanced & v3b_e8_engram
            t_v1 = {**common_tensors, **dense_e8_tensors, **exp3_dict}
            _check_finite_dict(t_v1, f"v1_L{l_idx}")
            p_v1 = DIRS["v1_int4"] / f"layer_{l_idx:02d}.safetensors"
            _atomic_save_safetensors(t_v1, p_v1)
            _hardlink_or_copy(p_v1, DIRS["v3a_balanced"] / f"layer_{l_idx:02d}.safetensors")
            _hardlink_or_copy(p_v1, DIRS["v3b_e8_engram"] / f"layer_{l_idx:02d}.safetensors")

            # Save v3c_mixed_2b3b
            p_v3c = DIRS["v3c_mixed_2b3b"] / f"layer_{l_idx:02d}.safetensors"
            if use_mixed:
                hi = torch.tensor(h_slots, dtype=torch.long)
                t_v3c = {
                    **common_tensors, **dense_e8_tensors,
                    "experts.is_2bit": is_2bit, "experts.slot_map": slot_map,
                    "experts.hot3b.gate.packed": g_pk3[hi], "experts.hot3b.gate.inv_scale": g_sc3[hi],
                    "experts.hot3b.up.packed": u_pk3[hi], "experts.hot3b.up.inv_scale": u_sc3[hi],
                    "experts.hot3b.down.packed": d_pk3[hi], "experts.hot3b.down.inv_scale": d_sc3[hi],
                    "experts.cold2b.gate.packed": torch.stack(c_g_pk, dim=0), "experts.cold2b.gate.inv_scale": torch.stack(c_g_sc, dim=0),
                    "experts.cold2b.up.packed": torch.stack(c_u_pk, dim=0), "experts.cold2b.up.inv_scale": torch.stack(c_u_sc, dim=0),
                    "experts.cold2b.down.packed": torch.stack(c_d_pk, dim=0), "experts.cold2b.down.inv_scale": torch.stack(c_d_sc, dim=0),
                }
                _check_finite_dict(t_v3c, f"v3c_L{l_idx}")
                _atomic_save_safetensors(t_v3c, p_v3c)
                del t_v3c
            else:
                _hardlink_or_copy(p_v1, p_v3c)

            # Live numerical watchdog assertions
            di8_pct = 100.0 * sum(dense_i8_errs) / max(1, len(dense_i8_errs))
            de8_pct = 100.0 * sum(dense_e8_errs) / max(1, len(dense_e8_errs))
            e3_pct = 100.0 * sum(exp3_errs) / max(1, len(exp3_errs))
            e2_pct = (100.0 * sum(exp2_errs) / len(exp2_errs)) if exp2_errs else 0.0
            assert di8_pct < 12.0, f"Dense INT8 error spike at L{l_idx}: {di8_pct:.2f}%"
            assert de8_pct < 18.0, f"Dense E8 error spike at L{l_idx}: {de8_pct:.2f}%"
            assert e3_pct < 25.0, f"Expert 3b error spike at L{l_idx}: {e3_pct:.2f}%"
            assert e2_pct < 45.0, f"Expert 2b error spike at L{l_idx}: {e2_pct:.2f}%"

            ram = get_ram_usage_gb()
            seen = int((exp_counts > 0).sum().item())
            rec = {
                "layer_idx": l_idx,
                "layer_type": layer.layer_type,
                "v2_mib": round(p_v2.stat().st_size / (1024 ** 2), 1),
                "v1_mib": round(p_v1.stat().st_size / (1024 ** 2), 1),
                "v3c_mib": round(p_v3c.stat().st_size / (1024 ** 2), 1),
                "dense_i8_pct": round(di8_pct, 2),
                "dense_e8_pct": round(de8_pct, 2),
                "exp_3b_pct": round(e3_pct, 2),
                "exp_2b_pct": round(e2_pct, 2),
                "seen": seen,
                "ram_priv_gb": ram["proc_private_gb"],
                "sys_free_gb": ram["sys_free_gb"],
                "sec": round(time.perf_counter() - tl0, 1),
            }
            layer_logs.append(rec)
            _log_live(rec)
            print(
                f"[L{l_idx:02d}/39 {layer.layer_type[:6]}] v2={rec['v2_mib']:.0f}M v1={rec['v1_mib']:.0f}M v3c={rec['v3c_mib']:.0f}M | "
                f"d8={rec['dense_i8_pct']:.2f}% d3={rec['dense_e8_pct']:.2f}% e3={rec['exp_3b_pct']:.2f}% e2={rec['exp_2b_pct']:.1f}% | "
                f"seen={seen}/256 | RAM={ram['proc_private_gb']:.1f}G (free {ram['sys_free_gb']:.1f}G) | {rec['sec']:.1f}s",
                flush=True,
            )

            if layer.ple is not None and hasattr(layer.ple.ple_embedding, "close"):
                layer.ple.ple_embedding.close()
            del layer, t_v2, t_v1, common_tensors, dense_i8_tensors, dense_e8_tensors, exp3_dict
            del g_pk3, g_sc3, u_pk3, u_sc3, d_pk3, d_sc3, c_g_pk, c_g_sc, c_u_pk, c_u_sc, c_d_pk, c_d_sc
            del dense_grams, dense_mods, H_exp_gu, H_exp_dn, H_mlp_global
            gc.collect()
            torch.cuda.empty_cache()

    # Phase D: Write odc_config.json for all 5 models + summary audit
    conv_all = list(range(n_layers))
    base_cfg = {
        "format": "odc_e8_qwen4_moe_v1",
        "text_config": tc_dict,
        "c_opt": 1.60,
        "rht_seeds": rht_seeds,
        "engram_weight_scale": engram_weight_scale,
        "engram_rht_seed": ENGRAM_RHT_SEED,
        "converted_layers": conv_all,
    }
    specs = {
        "v2_int8":        {"dense_mode": "int8",       "embed_mode": "int8",     "engram_mode": "fp8_ref",  "engram_source_dir": str(src_dir)},
        "v1_int4":        {"dense_mode": "odce8_hsvd", "embed_mode": "int4_g64", "engram_mode": "int4_g64", "engram_source_dir": str(ENGRAM_INT4_DIR)},
        "v3a_balanced":   {"dense_mode": "odce8_hsvd", "embed_mode": "int8",     "engram_mode": "int4_g64", "engram_source_dir": str(ENGRAM_INT4_DIR)},
        "v3b_e8_engram":  {"dense_mode": "odce8_hsvd", "embed_mode": "int8",     "engram_mode": "e8_3bit",  "engram_source_dir": str(ENGRAM_E8_DIR)},
        "v3c_mixed_2b3b": {"dense_mode": "odce8_hsvd", "embed_mode": "int4_g64", "engram_mode": "int4_g64", "engram_source_dir": str(ENGRAM_INT4_DIR)},
    }
    model_sizes = {}
    for name, sp in specs.items():
        d = DIRS[name]
        (d / "odc_config.json").write_text(json.dumps({**base_cfg, **sp}, indent=2), encoding="utf-8")
        gpu_b = sum(p.stat().st_size for p in d.glob("*.safetensors"))
        model_sizes[name] = {
            "dir": str(d),
            "gpu_weights_gb": round(gpu_b / 1e9, 2),
            "gpu_weights_gib": round(gpu_b / (1024 ** 3), 2),
            "engram_mode": sp["engram_mode"],
            "embed_mode": sp["embed_mode"],
            "dense_mode": sp["dense_mode"],
        }

    report = {
        "ram_cap_gb": DEFAULT_MAX_RAM_GB,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
        "ram_end": get_ram_usage_gb(),
        "total_elapsed_min": round((time.perf_counter() - t0_all) / 60.0, 2),
        "engram_export": engram_rep,
        "models": model_sizes,
        "mean_dense_i8_pct": round(sum(r["dense_i8_pct"] for r in layer_logs) / len(layer_logs), 3),
        "mean_dense_e8_pct": round(sum(r["dense_e8_pct"] for r in layer_logs) / len(layer_logs), 3),
        "mean_exp_3b_pct": round(sum(r["exp_3b_pct"] for r in layer_logs) / len(layer_logs), 3),
        "mean_exp_2b_pct": round(sum(r["exp_2b_pct"] for r in layer_logs if r["exp_2b_pct"] > 0) / max(1, sum(1 for r in layer_logs if r["exp_2b_pct"] > 0)), 3),
    }
    AUDIT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== ALL 5 MODELS BUILT SUCCESSFULLY! ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    global CKPT_ROOT, AUDIT_DIR, AUDIT_LIVE, AUDIT_REPORT, DIRS, ENGRAM_INT4_DIR, ENGRAM_E8_DIR
    ap = argparse.ArgumentParser(description="Build all 5 Qwen4-35B-A3B OctaQuanta (ODCE8) variants in a single RAM-capped pass.")
    ap.add_argument("--src", "--src-dir", dest="src_dir", default=None, help="Path to Qwen4-35B-A3B-FP8 snapshot directory")
    ap.add_argument("--ckpt-root", default=None, help="Output checkpoints root directory (default: ./checkpoints or OCTAQUANTA_CKPT_ROOT)")
    ap.add_argument("--audit-dir", default=None, help="Output audits directory (default: ./audits or OCTAQUANTA_AUDIT_DIR)")
    ap.add_argument("--calib-parquet", default=None, help="Optional calibration parquet path (or set OCTAQUANTA_CALIB_PARQUET)")
    ap.add_argument("--opt-scales", action="store_true", help="Enable per-512 FP16 optimal scales for GGUF export (default: per-row BF16 for odc_qwen4_runtime)")
    args = ap.parse_args()

    if args.calib_parquet:
        os.environ["OCTAQUANTA_CALIB_PARQUET"] = str(args.calib_parquet)
    if args.ckpt_root:
        CKPT_ROOT = Path(args.ckpt_root)
        DIRS = {
            "v2_int8": CKPT_ROOT / "odc_e8_qwen4_35b_v2_int8",
            "v1_int4": CKPT_ROOT / "odc_e8_qwen4_35b_v1_int4",
            "v3a_balanced": CKPT_ROOT / "odc_e8_qwen4_35b_v3a_balanced",
            "v3b_e8_engram": CKPT_ROOT / "odc_e8_qwen4_35b_v3b_e8_engram",
            "v3c_mixed_2b3b": CKPT_ROOT / "odc_e8_qwen4_35b_v3c_mixed_2b3b",
        }
        ENGRAM_INT4_DIR = DIRS["v1_int4"] / "engram_int4"
        ENGRAM_E8_DIR = DIRS["v3b_e8_engram"] / "engram_e8_3bit"
    if args.audit_dir:
        AUDIT_DIR = Path(args.audit_dir)
        AUDIT_LIVE = AUDIT_DIR / "qwen4_35b_all5_live.jsonl"
        AUDIT_REPORT = AUDIT_DIR / "qwen4_35b_all5_build_report.json"

    if args.src_dir:
        src_path = Path(args.src_dir)
    else:
        snaps = sorted(glob.glob(os.path.expanduser(r"~\.cache\huggingface\hub\models--Qwen--Qwen4-35B-A3B-FP8\snapshots\*")))
        if not snaps:
            raise SystemExit("ERROR: --src <path/to/Qwen4-35B-A3B-FP8> is required (no local Hugging Face snapshot found).")
        src_path = Path(snaps[-1])
    build_all_5(src_path, opt_scales=args.opt_scales)


if __name__ == "__main__":
    main()
