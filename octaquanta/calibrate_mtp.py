"""
calibrate_mtp.py
================
Hessian-calibrated QTIP-2.5 quantization for Qwen4-35B-A3B's native MTP draft
layer (`blk.40`, `mtp.layers.0.mlp.experts.*`).

Instead of blind Q5_K -> QTIP-2.5 (`cd_sweeps=0`, identity Hessian), this script:
  1. Loads `h_cur_after_L39.pt` (`[B, T, 8192]`) and `calib_ids.pt` (`[B, T]`)
     from the layer-39 output of a build run.
  2. Runs the exact Qwen4 MTP input fusion (`pre_fc_norm_hidden`, `fc_hidden`,
     `pre_fc_norm_embedding`, `fc_embedding`) matching `qwen4exp.cpp:693-706`.
  3. Runs `mtp.layers.0` (standard full-attention QSA layer, no PLE) on GPU to
     capture real per-token `(x_mlp, top_k_idx, top_k_wt, H_mlp_global)`.
  4. Quantizes all 256 `mtp.layers.0.mlp.experts` directly from official FP8
     into `GGML_TYPE_ODCE8_QTIP25` (86 B/sb) using the exact same shared
     `pack_single_expert(...)` helper (GPTQ + CD + alternating scale refit + QEP).
  5. Writes `mtp_qtip25_calibrated.npz` ready for `export_odce8_qwen4_gguf.py --mtp-calibrated`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextRotaryEmbedding,
)

from .convert_8bit_to_odc_e8 import SafetensorsShardReader, _detect_fp8_block_size, _load_proj_f32_on_gpu
from .odc_e8_runtime import DEFAULT_RHT_SEEDS, make_rht_matrix
from .qtip_gpu_worker import pack_single_expert, pack_strata_sb_bytes
from .ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap


def _default_hf_snapshot(repo_folder: str) -> Path:
    env_p = os.environ.get("OCTAQUANTA_FP8_SRC_DIR")
    if env_p:
        return Path(env_p)
    snaps = sorted((Path.home() / ".cache" / "huggingface" / "hub" / repo_folder / "snapshots").glob("*"))
    return snaps[-1] if snaps else Path(".")


def _rms_norm_qwen4(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + float(eps))
    return (y * (1.0 + weight.float())).to(x.dtype)


def _load_mtp_layer_to_gpu(
    reader: SafetensorsShardReader,
    text_config: Qwen4MoeTextConfig,
    device: torch.device,
    fp8_block_size: Tuple[int, int],
) -> Qwen4MoeTextDecoderLayer:
    # Full-attention QSA layer index (layer 3 is full attention in Qwen4-35B-A3B, no PLE)
    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(text_config, layer_idx=3)

    prefix = "mtp.layers.0."
    layer_keys = [k for k in reader.keys() if k.startswith(prefix)]
    for k in sorted(layer_keys):
        if ".mlp.experts." in k or k.endswith("_scale_inv") or k.endswith("_scale"):
            continue
        rel = k[len(prefix):]
        parts = rel.split(".")
        cur = layer
        for p in parts[:-1]:
            cur = getattr(cur, p)
        attr = parts[-1]
        t_cpu = reader.get_tensor(k)
        if t_cpu.dtype == torch.float8_e4m3fn:
            t_cpu, _ = _load_proj_f32_on_gpu(reader, k[:-len(".weight")], device, fp8_block_size)
            t_cpu = t_cpu.to(torch.bfloat16)
        else:
            t_cpu = t_cpu.to(device=device, dtype=torch.bfloat16)
        setattr(cur, attr, nn.Parameter(t_cpu, requires_grad=False))

    E = int(text_config.num_experts)
    D = int(text_config.hidden_size)
    I_dim = int(text_config.moe_intermediate_size)
    gu_buf = torch.empty((E, 2 * I_dim, D), device=device, dtype=torch.bfloat16)
    dn_buf = torch.empty((E, D, I_dim), device=device, dtype=torch.bfloat16)
    for ei in range(E):
        ep = f"{prefix}mlp.experts.{ei}"
        gw, _ = _load_proj_f32_on_gpu(reader, f"{ep}.gate_proj", device, fp8_block_size)
        gu_buf[ei, :I_dim].copy_(gw.to(torch.bfloat16))
        uw, _ = _load_proj_f32_on_gpu(reader, f"{ep}.up_proj", device, fp8_block_size)
        gu_buf[ei, I_dim:].copy_(uw.to(torch.bfloat16))
        dw, _ = _load_proj_f32_on_gpu(reader, f"{ep}.down_proj", device, fp8_block_size)
        dn_buf[ei].copy_(dw.to(torch.bfloat16))
        del gw, uw, dw
    layer.mlp.experts.gate_up_proj = nn.Parameter(gu_buf, requires_grad=False)
    layer.mlp.experts.down_proj = nn.Parameter(dn_buf, requires_grad=False)
    layer.eval()
    return layer


@torch.no_grad()
def calibrate_mtp_qtip25(
    src_dir: Path,
    h_l39_path: Path,
    calib_ids_path: Path,
    out_npz: Path,
    *,
    batch_size: int = 4,
    cd_sweeps: int = 2,
    alt_rounds: int = 2,
    qep_alpha: float = 0.75,
    up_down_balance: float = 0.0,
    route_weight_hessian: bool = True,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.84, 0)

    cfg_dict = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    tc_dict = cfg_dict.get("text_config", cfg_dict)
    text_config = Qwen4MoeTextConfig.from_dict(tc_dict)
    text_config._attn_implementation = "sdpa"
    fp8_block_size = _detect_fp8_block_size(cfg_dict)
    E = int(text_config.num_experts)
    D = int(text_config.hidden_size)
    I_dim = int(text_config.moe_intermediate_size)
    hc = int(text_config.hc_count)
    eps = float(text_config.rms_norm_eps)

    h_l39 = torch.load(h_l39_path, map_location="cpu")  # [B, T, hc*D]
    calib_ids = torch.load(calib_ids_path, map_location="cpu")  # [B, T]
    B, T = int(calib_ids.size(0)), int(calib_ids.size(1))
    assert T >= 2, f"Need seq_len >= 2 for MTP calibration, got {T}"
    assert h_l39.shape == (B, T, hc * D), f"Unexpected h_l39 shape {tuple(h_l39.shape)}"
    T_mtp = T - 1

    print(f"[calibrate_mtp] Loading MTP fusion + layer from {src_dir.name} | B={B} T_mtp={T_mtp}", flush=True)
    with SafetensorsShardReader(src_dir) as reader:
        emb_bf = reader.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
        e_next = F.embedding(calib_ids[:, 1:], emb_bf)  # [B, T-1, D]
        del emb_bf
        norm_h_w = reader.get_tensor("mtp.pre_fc_norm_hidden.weight").to(device=device, dtype=torch.bfloat16)
        norm_e_w = reader.get_tensor("mtp.pre_fc_norm_embedding.weight").to(device=device, dtype=torch.bfloat16)
        fc_h_w = reader.get_tensor("mtp.fc_hidden.weight").to(device=device, dtype=torch.bfloat16)
        fc_e_w = reader.get_tensor("mtp.fc_embedding.weight").to(device=device, dtype=torch.bfloat16)
        mtp_layer = _load_mtp_layer_to_gpu(reader, text_config, device, fp8_block_size)
        reader.close()

    # Exact Qwen4 MTP input fusion matching qwen4exp.cpp:693-706
    h_in_chunks: List[torch.Tensor] = []
    for i in range(0, B, batch_size):
        hb = h_l39[i : i + batch_size, :-1, :].to(device=device, dtype=torch.bfloat16)
        eb = e_next[i : i + batch_size].to(device=device, dtype=torch.bfloat16)
        hn = _rms_norm_qwen4(hb, norm_h_w, eps).view(hb.size(0), T_mtp, hc, D)
        en = _rms_norm_qwen4(eb, norm_e_w, eps).unsqueeze(2).expand(-1, -1, hc, -1)
        res_hc = (F.linear(en, fc_e_w) + F.linear(hn, fc_h_w)).reshape(hb.size(0), T_mtp, hc * D)
        h_in_chunks.append(res_hc.cpu())
        del hb, eb, hn, en, res_hc
    h_mtp_in = torch.cat(h_in_chunks, dim=0)
    del h_in_chunks, h_l39, e_next, norm_h_w, norm_e_w, fc_h_w, fc_e_w
    gc.collect()

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_config).to(device)
    pos_ids = torch.arange(T_mtp, device=device).view(1, 1, -1).expand(3, 1, -1)
    cos_g, sin_g = rotary(torch.empty((1, T_mtp, D), device=device, dtype=torch.bfloat16), pos_ids)
    del rotary

    H_mlp_global = torch.zeros((D, D), device=device, dtype=torch.float32)
    x_chunks: List[torch.Tensor] = []
    topk_chunks: List[torch.Tensor] = []
    topw_chunks: List[torch.Tensor] = []

    def _capture_mtp_exp(hidden_states, top_k_index, top_k_weights):
        x2 = hidden_states.detach().float()
        H_mlp_global.addmm_(x2.T, x2)
        x_chunks.append(hidden_states.detach().to(torch.bfloat16).cpu())
        topk_chunks.append(top_k_index.detach().to(torch.int16).cpu())
        topw_chunks.append(top_k_weights.detach().to(torch.float16).cpu())
        return torch.zeros_like(hidden_states)

    mtp_layer.mlp.experts.forward = _capture_mtp_exp
    attn_mask_1d = torch.arange(T_mtp + 1, device=device, dtype=torch.long)
    for i in range(0, B, batch_size):
        hb = h_mtp_in[i : i + batch_size].to(device=device, dtype=torch.bfloat16)
        am = attn_mask_1d.unsqueeze(0).expand(hb.size(0), -1).contiguous()
        pe = (cos_g.expand(hb.size(0), -1, -1), sin_g.expand(hb.size(0), -1, -1))
        out_h = mtp_layer(hb, position_embeddings=pe, attention_mask=am, conv_mask=None, cache=None, ple_input_ids=None)
        if not torch.isfinite(out_h).all():
            raise RuntimeError("Non-finite activation during MTP calibration forward pass!")
        del hb, am, pe, out_h
    del h_mtp_in, cos_g, sin_g
    gc.collect()

    x_mlp_gpu = torch.cat(x_chunks, dim=0).to(device=device, dtype=torch.bfloat16)
    topk_gpu = torch.cat(topk_chunks, dim=0).to(device=device, dtype=torch.int32)
    topw_gpu = torch.cat(topw_chunks, dim=0).to(device=device, dtype=torch.float32)
    x_chunks.clear()
    topk_chunks.clear()
    topw_chunks.clear()

    Q_2048 = make_rht_matrix(D, seed=DEFAULT_RHT_SEEDS[D], device=device, dtype=torch.float32)
    Q_512 = make_rht_matrix(I_dim, seed=DEFAULT_RHT_SEEDS[I_dim], device=device, dtype=torch.float32)
    eye_I = torch.eye(I_dim, device=device, dtype=torch.float32)
    H_gu_fb = H_mlp_global * (1.0 / max(1.0, float(H_mlp_global.diag().mean().item())))

    g_parts: List[bytes] = []
    u_parts: List[bytes] = []
    d_parts: List[bytes] = []
    w_err_num = 0.0
    w_err_den = 0.0
    moe_err_num = 0.0
    moe_err_den = 0.0
    seen = 0
    gu_row_b = I_dim * (D // 256) * 86

    for ei in range(E):
        hit = topk_gpu == ei
        tok_idx, tk_pos = torch.where(hit)
        cnt = int(tok_idx.numel())
        if cnt > 0:
            seen += 1
        x_sel = x_mlp_gpu[tok_idx] if cnt > 0 else None
        w_sel = topw_gpu[tok_idx, tk_pos] if cnt > 0 else None
        w_g = mtp_layer.mlp.experts.gate_up_proj[ei, :I_dim]
        w_u = mtp_layer.mlp.experts.gate_up_proj[ei, I_dim:]
        w_d = mtp_layer.mlp.experts.down_proj[ei]

        res = pack_single_expert(
            x_sel, w_sel, cnt, H_mlp_global, H_gu_fb, w_g, w_u, w_d,
            Q_2048, Q_512, eye_I, "qtip25", "qtip25",
            cd_sweeps=cd_sweeps, alt_rounds=alt_rounds,
            qep_alpha=qep_alpha, up_down_balance=up_down_balance,
            route_weight_hessian=route_weight_hessian,
        )
        gu_b = pack_strata_sb_bytes(res["pk_gu"], res["inv_gu"], "qtip25")
        dn_b = pack_strata_sb_bytes(res["pk_dn"], res["inv_dn"], "qtip25")
        g_parts.append(gu_b[:gu_row_b])
        u_parts.append(gu_b[gu_row_b:])
        d_parts.append(dn_b)
        w_err_num += float(res["w_err_num"])
        w_err_den += float(res["w_err_den"])
        moe_err_num += float(res["moe_err_num"])
        moe_err_den += float(res["moe_err_den"])
        del x_sel, w_sel, res

    del x_mlp_gpu, topk_gpu, topw_gpu, mtp_layer, H_mlp_global, H_gu_fb
    gc.collect()
    torch.cuda.empty_cache()

    g_arr = np.frombuffer(b"".join(g_parts), dtype=np.uint8)
    u_arr = np.frombuffer(b"".join(u_parts), dtype=np.uint8)
    d_arr = np.frombuffer(b"".join(d_parts), dtype=np.uint8)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez(
        str(tmp_npz),
        **{
            "blk.40.ffn_gate_exps.weight": g_arr,
            "blk.40.ffn_up_exps.weight": u_arr,
            "blk.40.ffn_down_exps.weight": d_arr,
        },
    )
    tmp_npz.replace(out_npz)

    w_rel = 100.0 * math.sqrt(w_err_num / max(1e-12, w_err_den))
    moe_rel = 100.0 * math.sqrt(moe_err_num / max(1e-12, moe_err_den))
    sec = time.perf_counter() - t0
    stats = {
        "out_npz": str(out_npz),
        "total_bytes": int(g_arr.nbytes + u_arr.nbytes + d_arr.nbytes),
        "seen_experts": seen,
        "w_rel_pct": round(w_rel, 3),
        "moe_rel_pct": round(moe_rel, 3),
        "sec": round(sec, 1),
        "cd_sweeps": cd_sweeps,
        "alt_rounds": alt_rounds,
        "qep_alpha": qep_alpha,
        "up_down_balance": up_down_balance,
        "route_weight_hessian": route_weight_hessian,
    }
    print(
        f"[calibrate_mtp] DONE {out_npz.name}: {stats['total_bytes']/1e6:.2f} MB | "
        f"seen={seen}/{E} | moe_rel={moe_rel:.3f}% | w_rel={w_rel:.3f}% | {sec:.1f}s",
        flush=True,
    )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=_default_hf_snapshot("models--Qwen--Qwen4-35B-A3B-FP8"))
    ap.add_argument("--h-l39", type=Path, required=True)
    ap.add_argument("--calib-ids", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--cd-sweeps", type=int, default=2)
    ap.add_argument("--alt-rounds", type=int, default=2)
    ap.add_argument("--qep-alpha", type=float, default=0.75)
    ap.add_argument("--up-down-balance", type=float, default=0.0)
    ap.add_argument("--route-weight-hessian", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    calibrate_mtp_qtip25(
        args.src,
        args.h_l39,
        args.calib_ids,
        args.out,
        batch_size=args.batch_size,
        cd_sweeps=args.cd_sweeps,
        alt_rounds=args.alt_rounds,
        qep_alpha=args.qep_alpha,
        up_down_balance=args.up_down_balance,
        route_weight_hessian=args.route_weight_hessian,
    )


if __name__ == "__main__":
    main()
