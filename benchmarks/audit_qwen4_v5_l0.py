"""
audit_qwen4_v5_l0.py
====================
Controlled Layer-0 held-out A/B audit on real `Qwen4-35B-A3B` (256 experts, top-8).
Measures TRUE held-out MoE output relative L2 error:
    ||MLP_q(x_val) - MLP_fp8(x_val)||_F / ||MLP_fp8(x_val)||_F
on unseen WikiText-2 validation sequences (zero leakage!).

Tests every T-020 lever incrementally on E8P12, QTIP-2.5, and QTIP-3.0:
  1. v4_baseline:    64x256, alt=1, rw=False, bal=0.0, qep=0.0
  2. +alt2:          alt=2
  3. +route_wt:      rw=True
  4. +bal025/bal050: bal=0.25, 0.50
  5. +qep050/075/100: qep=0.50, 0.75, 1.00
  6. +calib256x512:  256x512 diverse multi-domain calibration (131,072 tokens)
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

from octaquanta.calib_utils import build_diverse_calib_ids
from octaquanta.convert_8bit_to_odc_e8 import SafetensorsShardReader, _detect_fp8_block_size
from octaquanta.convert_qwen4_35b_to_odc_e8 import load_source_layer_to_gpu
from octaquanta.odc_e8_runtime import DEFAULT_RHT_SEEDS, make_rht_matrix
from octaquanta.qtip_gpu_worker import pack_single_expert
from octaquanta.ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap


def _default_src() -> Path:
    env_p = os.environ.get("OCTAQUANTA_FP8_SRC_DIR")
    if env_p:
        return Path(env_p)
    snaps = sorted((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots").glob("*"))
    return snaps[-1]


def _load_val_ids(tokenizer, n_seqs: int = 32, seq_len: int = 256) -> torch.Tensor:
    hits = sorted((Path.home() / ".cache/huggingface/hub").glob("datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/validation-*.parquet"))
    if not hits:
        hits = sorted((Path.home() / ".cache/huggingface/hub").glob("datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/test-*.parquet"))
    assert hits, "No wikitext-2 validation/test parquet found!"
    tbl = pq.read_table(str(hits[0]), columns=["text"])
    rows = [t for t in tbl.column("text").to_pylist() if isinstance(t, str) and len(t.strip()) > 40]
    buf: List[int] = []
    chunks: List[List[int]] = []
    for r in rows:
        buf.extend(tokenizer.encode(r + "\n\n", add_special_tokens=False))
        while len(buf) >= seq_len and len(chunks) < n_seqs:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(chunks) >= n_seqs:
            break
    return torch.tensor(chunks, dtype=torch.long)


@torch.no_grad()
def _capture_l0(layer, emb_bf, ids, cos_g, sin_g, text_config, device, batch_size=4):
    B, T = ids.shape
    D = int(text_config.hidden_size)
    E = int(text_config.num_experts)
    H_global = torch.zeros((D, D), device=device, dtype=torch.float32)
    x_chunks, idx_chunks, wt_chunks = [], [], []
    y_fp_chunks = []

    def _cap(hidden_states, top_k_index, top_k_weights):
        x2 = hidden_states.detach().float()
        H_global.addmm_(x2.T, x2)
        x_chunks.append(hidden_states.detach().to(torch.bfloat16).cpu())
        idx_chunks.append(top_k_index.detach().to(torch.int16).cpu())
        wt_chunks.append(top_k_weights.detach().to(torch.float16).cpu())
        final_out = torch.zeros_like(hidden_states)
        mask = F.one_hot(top_k_index, num_classes=E + 1).permute(2, 1, 0)
        hits = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e_t in hits:
            ei = int(e_t[0].item())
            if ei == E:
                continue
            tk_pos, tok_idx = torch.where(mask[ei])
            gu = F.linear(hidden_states[tok_idx], layer.mlp.experts.gate_up_proj[ei])
            g, u = gu.chunk(2, dim=-1)
            act = F.silu(g) * u
            dn = F.linear(act, layer.mlp.experts.down_proj[ei]) * top_k_weights[tok_idx, tk_pos, None].to(act.dtype)
            final_out.index_add_(0, tok_idx, dn.to(final_out.dtype))
        y_fp_chunks.append(final_out.detach().to(torch.bfloat16).cpu())
        return final_out

    orig_fwd = layer.mlp.experts.forward
    layer.mlp.experts.forward = _cap
    for i in range(0, B, batch_size):
        idb = ids[i : i + batch_size]
        hb = F.embedding(idb, emb_bf).repeat(1, 1, text_config.hc_count).to(device=device, dtype=torch.bfloat16)
        pe = (cos_g[:T].expand(hb.size(0), -1, -1), sin_g[:T].expand(hb.size(0), -1, -1))
        _ = layer(hb, position_embeddings=pe, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=idb.to(device))
        del hb, pe
    layer.mlp.experts.forward = orig_fwd
    return (
        torch.cat(x_chunks, dim=0),
        torch.cat(idx_chunks, dim=0),
        torch.cat(wt_chunks, dim=0),
        H_global,
        torch.cat(y_fp_chunks, dim=0),
    )


@torch.no_grad()
def _eval_config(
    label: str,
    codec: str,
    layer,
    x_cal, idx_cal, wt_cal, H_cal,
    x_val, idx_val, wt_val,
    Q_D, Q_I, eye_I, device,
    *,
    alt_rounds: int,
    route_weight_hessian: bool,
    up_down_balance: float,
    qep_alpha: float,
    cd_sweeps: int = 2,
) -> dict:
    t0 = time.perf_counter()
    E, I_dim = layer.mlp.experts.gate_up_proj.size(0), layer.mlp.experts.down_proj.size(2)
    H_fb = H_cal * (1.0 / max(1.0, float(H_cal.diag().mean().item())))
    x_cal_g = x_cal.to(device=device, dtype=torch.bfloat16)
    idx_cal_g = idx_cal.to(device=device, dtype=torch.int32)
    wt_cal_g = wt_cal.to(device=device, dtype=torch.float32)

    x_val_g = x_val.to(device=device, dtype=torch.bfloat16)
    idx_val_g = idx_val.to(device=device, dtype=torch.int32)
    wt_val_g = wt_val.to(device=device, dtype=torch.float32)

    err_num = 0.0
    err_den = 0.0
    y_fp_all = torch.zeros_like(x_val_g, dtype=torch.float32)
    y_q_all = torch.zeros_like(x_val_g, dtype=torch.float32)
    seen = 0
    w_num = 0.0
    w_den = 0.0

    for ei in range(E):
        tok_c, pos_c = torch.where(idx_cal_g == ei)
        cnt_c = int(tok_c.numel())
        if cnt_c > 0:
            seen += 1
        w_g = layer.mlp.experts.gate_up_proj[ei, :I_dim]
        w_u = layer.mlp.experts.gate_up_proj[ei, I_dim:]
        w_d = layer.mlp.experts.down_proj[ei]

        res = pack_single_expert(
            x_cal_g[tok_c] if cnt_c > 0 else None,
            wt_cal_g[tok_c, pos_c] if cnt_c > 0 else None,
            cnt_c, H_cal, H_fb, w_g, w_u, w_d,
            Q_D, Q_I, eye_I, codec, codec,
            cd_sweeps=cd_sweeps, alt_rounds=alt_rounds,
            qep_alpha=qep_alpha, up_down_balance=up_down_balance,
            route_weight_hessian=route_weight_hessian,
        )
        w_num += float(res["w_err_num"])
        w_den += float(res["w_err_den"])

        tok_v, pos_v = torch.where(idx_val_g == ei)
        if tok_v.numel() > 0:
            xv = x_val_g[tok_v].float()
            wv = wt_val_g[tok_v, pos_v, None]
            af = F.silu(xv @ w_g.float().T) * (xv @ w_u.float().T)
            yf = (af @ w_d.float().T) * wv
            aq = F.silu(xv @ res["w_g_hat"].T) * (xv @ res["w_u_hat"].T)
            yq = (aq @ res["w_d_hat"].T) * wv
            y_fp_all.index_add_(0, tok_v, yf)
            y_q_all.index_add_(0, tok_v, yq)
        del res

    err_num = float((y_q_all - y_fp_all).pow(2).sum().item())
    err_den = float(y_fp_all.pow(2).sum().item())
    val_moe_rel = 100.0 * math.sqrt(err_num / max(1e-12, err_den))
    cal_w_rel = 100.0 * math.sqrt(w_num / max(1e-12, w_den))
    dt = time.perf_counter() - t0
    del x_cal_g, idx_cal_g, wt_cal_g, x_val_g, idx_val_g, wt_val_g, y_fp_all, y_q_all
    return {
        "label": label,
        "codec": codec,
        "val_moe_rel_pct": round(val_moe_rel, 4),
        "cal_w_rel_pct": round(cal_w_rel, 4),
        "seen_experts": seen,
        "sec": round(dt, 1),
    }


def main() -> None:
    enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    src = _default_src()
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.84, 0)

    cfg_dict = json.loads((src / "config.json").read_text(encoding="utf-8"))
    tc_dict = cfg_dict.get("text_config", cfg_dict)
    text_config = Qwen4MoeTextConfig.from_dict(tc_dict)
    text_config._attn_implementation = "sdpa"
    fp8_block_size = _detect_fp8_block_size(cfg_dict)
    D, I_dim = int(text_config.hidden_size), int(text_config.moe_intermediate_size)

    tokenizer = AutoTokenizer.from_pretrained(str(src), trust_remote_code=False)
    ids_small = build_diverse_calib_ids(tokenizer, n_seqs=64, seq_len=256)
    ids_big = build_diverse_calib_ids(tokenizer, n_seqs=256, seq_len=512)
    ids_val = _load_val_ids(tokenizer, n_seqs=32, seq_len=256)

    with SafetensorsShardReader(src) as reader:
        emb_bf = reader.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
        layer, _ = load_source_layer_to_gpu(reader, text_config, 0, device, fp8_block_size, src)
        reader.close()

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_config).to(device)
    pos_ids = torch.arange(512, device=device).view(1, 1, -1).expand(3, 1, -1)
    cos_g, sin_g = rotary(torch.empty((1, 512, D), device=device, dtype=torch.bfloat16), pos_ids)
    del rotary

    print("=== Capturing Layer-0 Calibration & Held-Out Val Sets ===", flush=True)
    x_s, i_s, w_s, H_s, _ = _capture_l0(layer, emb_bf, ids_small, cos_g, sin_g, text_config, device, batch_size=4)
    x_b, i_b, w_b, H_b, _ = _capture_l0(layer, emb_bf, ids_big, cos_g, sin_g, text_config, device, batch_size=4)
    x_v, i_v, w_v, _, _ = _capture_l0(layer, emb_bf, ids_val, cos_g, sin_g, text_config, device, batch_size=4)
    del emb_bf, cos_g, sin_g
    gc.collect()

    Q_D = make_rht_matrix(D, seed=DEFAULT_RHT_SEEDS[D], device=device, dtype=torch.float32)
    Q_I = make_rht_matrix(I_dim, seed=DEFAULT_RHT_SEEDS[I_dim], device=device, dtype=torch.float32)
    eye_I = torch.eye(I_dim, device=device, dtype=torch.float32)

    configs = [
        ("v4_baseline", dict(alt_rounds=1, route_weight_hessian=False, up_down_balance=0.0, qep_alpha=0.0), False),
        ("alt2",        dict(alt_rounds=2, route_weight_hessian=False, up_down_balance=0.0, qep_alpha=0.0), False),
        ("alt2_rw",     dict(alt_rounds=2, route_weight_hessian=True,  up_down_balance=0.0, qep_alpha=0.0), False),
        ("alt2_bal025", dict(alt_rounds=2, route_weight_hessian=False, up_down_balance=0.25, qep_alpha=0.0), False),
        ("alt2_bal050", dict(alt_rounds=2, route_weight_hessian=False, up_down_balance=0.50, qep_alpha=0.0), False),
        ("alt2_qep050", dict(alt_rounds=2, route_weight_hessian=False, up_down_balance=0.0, qep_alpha=0.50), False),
        ("alt2_qep075", dict(alt_rounds=2, route_weight_hessian=False, up_down_balance=0.0, qep_alpha=0.75), False),
        ("alt2_qep100", dict(alt_rounds=2, route_weight_hessian=False, up_down_balance=0.0, qep_alpha=1.00), False),
        ("big_v4base",  dict(alt_rounds=1, route_weight_hessian=False, up_down_balance=0.0, qep_alpha=0.0), True),
        ("big_combo",   dict(alt_rounds=2, route_weight_hessian=True,  up_down_balance=0.25, qep_alpha=0.50), True),
        ("big_qep075",  dict(alt_rounds=2, route_weight_hessian=True,  up_down_balance=0.0, qep_alpha=0.75), True),
    ]

    results = {}
    for codec in ("e8p12", "qtip25", "qtip30"):
        print(f"\n--- Codec: {codec} ---", flush=True)
        results[codec] = []
        base_val = None
        for label, kw, use_big in configs:
            rec = _eval_config(
                label, codec, layer,
                x_b if use_big else x_s,
                i_b if use_big else i_s,
                w_b if use_big else w_s,
                H_b if use_big else H_s,
                x_v, i_v, w_v,
                Q_D, Q_I, eye_I, device, **kw,
            )
            if base_val is None:
                base_val = rec["val_moe_rel_pct"]
            delta = rec["val_moe_rel_pct"] - base_val
            rec["delta_vs_v4_pct"] = round(delta, 4)
            results[codec].append(rec)
            print(
                f"  {label:12s} | val_moe_rel={rec['val_moe_rel_pct']:.4f}% ({delta:+.4f}%) | "
                f"cal_w_rel={rec['cal_w_rel_pct']:.3f}% | seen={rec['seen_experts']}/256 | {rec['sec']:.1f}s",
                flush=True,
            )

    out_p = Path(__file__).resolve().parent.parent / "audits" / "t020_qwen4_v5_l0_ablation.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}", flush=True)


if __name__ == "__main__":
    main()
