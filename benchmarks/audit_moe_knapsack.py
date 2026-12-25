"""
audit_moe_knapsack.py
=====================
Iso-byte A/B audit of global sensitivity-based mixed-precision MoE allocation
across 4 real streamed layers (`L0, L1, L2, L3`) of `Qwen4-35B-A3B-FP8`.

Strict zero-leakage protocol:
  - Calibration (`64 x 256` from WT2 train + default prompts) produces Hessians
    and per-(layer, expert, cfg) errors used ONLY by the knapsack solvers.
  - Held-out Validation (`32 x 256` from WT2 validation) scores every chosen
    allocation via exact weighted per-expert nonlinear SwiGLU output MSE
    (summed across experts; ignores cross-expert error cancellation).

Compares 4 exact iso-byte strategies at the `v3c` 30%-3b / 70%-2b budget:
  1. `v3c_30_70_counts`      : top 77/layer by calibration routing counts
  2. `expert_sens_per_layer` : top 77/layer by calibration nonlinear MSE gain
  3. `expert_sens_global`    : global cross-layer binary expert knapsack
  4. `proj_mckp_global`      : global cross-layer + per-proj `(gu, dn)` MCKP
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from octaquanta.convert_8bit_to_odc_e8 import SafetensorsShardReader, _detect_fp8_block_size
from octaquanta.convert_qwen4_35b_to_odc_e8 import (
    _prep_hessian_rot,
    build_calib_token_ids,
    load_source_layer_to_gpu,
)
from octaquanta.e8_fused_hip import pack_e8_voronoi_opt_hip
from octaquanta.moe_knapsack import CFG_NAMES, solve_expert_knapsack, solve_projection_mckp
from octaquanta.odc_e8_runtime import DEFAULT_RHT_SEEDS, make_rht_matrix
from octaquanta.ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap, get_ram_usage_gb

_HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
DEFAULT_QWEN4_DIR = _HF_HUB / "models--Qwen--Qwen4-35B-A3B-FP8" / "snapshots" / "96ea0a8503cae69ab63ba4710bce595e50d2998e"
DEFAULT_WT2_TRAIN = _HF_HUB / "datasets--Salesforce--wikitext" / "snapshots" / "b08601e04326c79dfdd32d625aee71d232d685c3" / "wikitext-2-raw-v1" / "train-00000-of-00001.parquet"
DEFAULT_WT2_VAL = _HF_HUB / "datasets--Salesforce--wikitext" / "snapshots" / "b08601e04326c79dfdd32d625aee71d232d685c3" / "wikitext-2-raw-v1" / "validation-00000-of-00001.parquet"


def _load_parquet_chunks(path: Path, tokenizer, n_seqs: int, seq_len: int) -> torch.Tensor:
    tbl = pq.read_table(str(path), columns=["text"])
    text = "\n\n".join(tbl.column("text").to_pylist())
    ids = tokenizer.encode(text, add_special_tokens=False)
    need = n_seqs * seq_len
    assert len(ids) >= need, f"Need {need} tokens from {path}, got {len(ids)}"
    return torch.tensor(ids[:need], dtype=torch.long).view(n_seqs, seq_len).contiguous()


def _strata_sb_bytes(out_d: int, in_d: int, bits: int) -> int:
    # .strata v1.1 superblock: 256 weights -> 102 B (3b) or 70 B (2b)
    return (out_d * in_d // 256) * (102 if bits == 3 else 70)


@torch.no_grad()
def _score_expert_mse(
    x_cpu: torch.Tensor,
    w_cpu: torch.Tensor,
    y_fp_cpu: torch.Tensor,
    g_3b: torch.Tensor,
    u_3b: torch.Tensor,
    d_3b: torch.Tensor,
    g_2b: torch.Tensor,
    u_2b: torch.Tensor,
    d_2b: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Compute weighted nonlinear output MSE for all 4 (gu, dn) configs: 22, 23, 32, 33."""
    if x_cpu.size(0) == 0:
        return np.zeros(4, dtype=np.float64)
    x = x_cpu.to(device, dtype=torch.float32)
    w = w_cpu.to(device, dtype=torch.float32).unsqueeze(1)
    y_fp = y_fp_cpu.to(device, dtype=torch.float32)

    a_2 = F.silu(F.linear(x, g_2b)) * F.linear(x, u_2b)
    a_3 = F.silu(F.linear(x, g_3b)) * F.linear(x, u_3b)

    y_22 = F.linear(a_2, d_2b) * w
    y_23 = F.linear(a_2, d_3b) * w
    y_32 = F.linear(a_3, d_2b) * w
    y_33 = F.linear(a_3, d_3b) * w

    return np.array([
        float((y_22 - y_fp).pow(2).sum().item()),
        float((y_23 - y_fp).pow(2).sum().item()),
        float((y_32 - y_fp).pow(2).sum().item()),
        float((y_33 - y_fp).pow(2).sum().item()),
    ], dtype=np.float64)


@torch.no_grad()
def run_audit(
    qwen4_dir: Path,
    wt2_train: Path,
    wt2_val: Path,
    layers: List[int],
    calib_seqs: int = 64,
    val_seqs: int = 32,
    seq_len: int = 256,
    batch_size: int = 4,
    budget_frac: float = 0.30,
) -> dict:
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    os.environ["OCTAQUANTA_CALIB_PARQUET"] = str(wt2_train)

    cfg_dict = json.loads((qwen4_dir / "config.json").read_text(encoding="utf-8"))
    tc_dict = cfg_dict.get("text_config", cfg_dict)
    text_config = Qwen4MoeTextConfig.from_dict(tc_dict)
    text_config._attn_implementation = "sdpa"
    fp8_block_size = _detect_fp8_block_size(cfg_dict)
    E = text_config.num_experts
    H_dim = text_config.hidden_size
    I_dim = text_config.moe_intermediate_size

    tokenizer = AutoTokenizer.from_pretrained(str(qwen4_dir), trust_remote_code=False)
    calib_ids = build_calib_token_ids(tokenizer, n_seqs=calib_seqs, seq_len=seq_len, calib_parquet=wt2_train)
    val_ids = _load_parquet_chunks(wt2_val, tokenizer, val_seqs, seq_len)

    with SafetensorsShardReader(qwen4_dir) as reader:
        emb_bf = reader.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
        H_cal = F.embedding(calib_ids, emb_bf).repeat(1, 1, text_config.hc_count).contiguous()
        H_val = F.embedding(val_ids, emb_bf).repeat(1, 1, text_config.hc_count).contiguous()
        del emb_bf
        reader.close()

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_config).to(device)
    pos_ids = torch.arange(seq_len, device=device).view(1, 1, -1).expand(3, 1, -1)
    cos_g, sin_g = rotary(torch.empty((1, seq_len, H_dim), device=device, dtype=torch.bfloat16), pos_ids)
    del rotary

    rht_f32 = {
        H_dim: make_rht_matrix(H_dim, seed=DEFAULT_RHT_SEEDS[H_dim], device=device, dtype=torch.float32),
        I_dim: make_rht_matrix(I_dim, seed=DEFAULT_RHT_SEEDS[I_dim], device=device, dtype=torch.float32),
    }
    Q_H, Q_I = rht_f32[H_dim], rht_f32[I_dim]
    eye_I = torch.eye(I_dim, device=device, dtype=torch.float32)

    # Exact `.strata v1.1` byte costs per expert config: 0=(22), 1=(23), 2=(32), 3=(33)
    gu_2b = 2 * _strata_sb_bytes(I_dim, H_dim, 2)
    gu_3b = 2 * _strata_sb_bytes(I_dim, H_dim, 3)
    dn_2b = _strata_sb_bytes(H_dim, I_dim, 2)
    dn_3b = _strata_sb_bytes(H_dim, I_dim, 3)
    cfg_costs_single = np.array([gu_2b + dn_2b, gu_2b + dn_3b, gu_3b + dn_2b, gu_3b + dn_3b], dtype=np.int64)

    if layers != list(range(len(layers))):
        raise ValueError(
            f"--layers must be a contiguous prefix starting at 0 (got {layers}); "
            "omitted intermediate layers cannot be skipped without propagating activations."
        )
    n_L = len(layers)
    all_counts = np.zeros((n_L, E), dtype=np.int64)
    E_cal_norm = np.zeros((n_L, E, 4), dtype=np.float64)
    E_val_norm = np.zeros((n_L, E, 4), dtype=np.float64)
    cal_layer_ysq = np.zeros(n_L, dtype=np.float64)
    val_layer_ysq = np.zeros(n_L, dtype=np.float64)

    for li_pos, l_idx in enumerate(layers):
        tl0 = time.perf_counter()
        print(f"[knapsack] Streaming Layer {l_idx} ({li_pos+1}/{n_L}) ...", flush=True)
        with SafetensorsShardReader(qwen4_dir) as reader:
            layer, _ = load_source_layer_to_gpu(reader, text_config, l_idx, device, fp8_block_size, qwen4_dir)
            reader.close()

        # Pass 1: Calibration forward (collect Hessians + routed CPU caches for exact MSE scoring)
        H_mlp_global = torch.zeros((H_dim, H_dim), device=device, dtype=torch.float32)
        H_exp_gu: Dict[int, torch.Tensor] = {}
        H_exp_dn: Dict[int, torch.Tensor] = {}
        exp_counts = np.zeros(E, dtype=np.int64)
        cal_x: List[List[torch.Tensor]] = [[] for _ in range(E)]
        cal_w: List[List[torch.Tensor]] = [[] for _ in range(E)]
        cal_y: List[List[torch.Tensor]] = [[] for _ in range(E)]

        def _cap_cal(hidden_states, top_k_index, top_k_weights):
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
                tw = top_k_weights[tok_idx, tk_pos]
                dn = F.linear(act, layer.mlp.experts.down_proj[ei]) * tw.unsqueeze(1).to(act.dtype)
                final_out.index_add_(0, tok_idx, dn.to(final_out.dtype))
                # Store capped subset on CPU (max 256 tokens/expert) for fast exact MSE scoring
                if sum(t.size(0) for t in cal_x[ei]) < 256:
                    cal_x[ei].append(hidden_states[tok_idx].detach().cpu())
                    cal_w[ei].append(tw.detach().cpu())
                    cal_y[ei].append(dn.detach().cpu())
            return final_out

        layer.mlp.experts.forward = _cap_cal
        next_cal = []
        for i in range(0, calib_ids.size(0), batch_size):
            hb = H_cal[i : i + batch_size].to(device, dtype=torch.bfloat16)
            idb = calib_ids[i : i + batch_size].to(device)
            pe = (cos_g.expand(hb.size(0), -1, -1), sin_g.expand(hb.size(0), -1, -1))
            next_cal.append(layer(hb, position_embeddings=pe, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=idb).cpu())
        H_cal = torch.cat(next_cal, dim=0)
        del next_cal

        # Pass 2: Held-out Validation forward (ZERO influence on Hessians or packing!)
        val_x: List[List[torch.Tensor]] = [[] for _ in range(E)]
        val_w: List[List[torch.Tensor]] = [[] for _ in range(E)]
        val_y: List[List[torch.Tensor]] = [[] for _ in range(E)]

        def _cap_val(hidden_states, top_k_index, top_k_weights):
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
                tw = top_k_weights[tok_idx, tk_pos]
                dn = F.linear(act, layer.mlp.experts.down_proj[ei]) * tw.unsqueeze(1).to(act.dtype)
                final_out.index_add_(0, tok_idx, dn.to(final_out.dtype))
                val_x[ei].append(hidden_states[tok_idx].detach().cpu())
                val_w[ei].append(tw.detach().cpu())
                val_y[ei].append(dn.detach().cpu())
            return final_out

        layer.mlp.experts.forward = _cap_val
        next_val = []
        for i in range(0, val_ids.size(0), batch_size):
            hb = H_val[i : i + batch_size].to(device, dtype=torch.bfloat16)
            idb = val_ids[i : i + batch_size].to(device)
            pe = (cos_g.expand(hb.size(0), -1, -1), sin_g.expand(hb.size(0), -1, -1))
            next_val.append(layer(hb, position_embeddings=pe, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=idb).cpu())
        H_val = torch.cat(next_val, dim=0)
        del next_val

        # Compute exact layer FP energies & per-expert 4-config nonlinear MSE
        H_gu_fb = H_mlp_global * (1.0 / max(1.0, float(H_mlp_global.diag().mean().item())))
        raw_cal = np.zeros((E, 4), dtype=np.float64)
        raw_val = np.zeros((E, 4), dtype=np.float64)
        y_cal_e = np.zeros(E, dtype=np.float64)
        y_val_e = np.zeros(E, dtype=np.float64)

        for ei in range(E):
            cnt = int(exp_counts[ei])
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

            H_gu_r, U_gu = _prep_hessian_rot(Q_H @ H_gu @ Q_H.T, damp_rel=0.01)
            H_dn_r, U_dn = _prep_hessian_rot(Q_I @ H_dn @ Q_I.T, damp_rel=0.01)

            w_g = layer.mlp.experts.gate_up_proj[ei, :I_dim].float()
            w_u = layer.mlp.experts.gate_up_proj[ei, I_dim:].float()
            w_d = layer.mlp.experts.down_proj[ei].float()

            g3, _, _ = pack_e8_voronoi_opt_hip(Q_I @ w_g @ Q_H.T, U_gu, H_gu_r, bits=3, group_size=64, cd_sweeps=2, scale_format="strata_u8")
            u3, _, _ = pack_e8_voronoi_opt_hip(Q_I @ w_u @ Q_H.T, U_gu, H_gu_r, bits=3, group_size=64, cd_sweeps=2, scale_format="strata_u8")
            d3, _, _ = pack_e8_voronoi_opt_hip(Q_H @ w_d @ Q_I.T, U_dn, H_dn_r, bits=3, group_size=64, cd_sweeps=2, scale_format="strata_u8")

            g2, _, _ = pack_e8_voronoi_opt_hip(Q_I @ w_g @ Q_H.T, U_gu, H_gu_r, bits=2, group_size=64, cd_sweeps=2, scale_format="strata_u8")
            u2, _, _ = pack_e8_voronoi_opt_hip(Q_I @ w_u @ Q_H.T, U_gu, H_gu_r, bits=2, group_size=64, cd_sweeps=2, scale_format="strata_u8")
            d2, _, _ = pack_e8_voronoi_opt_hip(Q_H @ w_d @ Q_I.T, U_dn, H_dn_r, bits=2, group_size=64, cd_sweeps=2, scale_format="strata_u8")

            # Unrotate once for fast exact nonlinear scoring
            g3h, u3h, d3h = (Q_I.T @ g3 @ Q_H), (Q_I.T @ u3 @ Q_H), (Q_H.T @ d3 @ Q_I)
            g2h, u2h, d2h = (Q_I.T @ g2 @ Q_H), (Q_I.T @ u2 @ Q_H), (Q_H.T @ d2 @ Q_I)

            if cal_x[ei]:
                xc = torch.cat(cal_x[ei], dim=0)
                wc = torch.cat(cal_w[ei], dim=0)
                yc = torch.cat(cal_y[ei], dim=0)
                raw_cal[ei] = _score_expert_mse(xc, wc, yc, g3h, u3h, d3h, g2h, u2h, d2h, device)
                y_cal_e[ei] = float(yc.float().pow(2).sum().item())
                # Scale capped calibration error up to full expert token count so counts aren't skewed
                scale_tok = float(cnt) / max(1, xc.size(0))
                raw_cal[ei] *= scale_tok
                y_cal_e[ei] *= scale_tok
            if val_x[ei]:
                xv = torch.cat(val_x[ei], dim=0)
                wv = torch.cat(val_w[ei], dim=0)
                yv = torch.cat(val_y[ei], dim=0)
                raw_val[ei] = _score_expert_mse(xv, wv, yv, g3h, u3h, d3h, g2h, u2h, d2h, device)
                y_val_e[ei] = float(yv.float().pow(2).sum().item())

            del H_gu_r, U_gu, H_dn_r, U_dn, w_g, w_u, w_d, g3, u3, d3, g2, u2, d2, g3h, u3h, d3h, g2h, u2h, d2h

        all_counts[li_pos] = exp_counts
        cal_layer_ysq[li_pos] = max(float(y_cal_e.sum()), 1e-12)
        val_layer_ysq[li_pos] = max(float(y_val_e.sum()), 1e-12)
        E_cal_norm[li_pos] = raw_cal / cal_layer_ysq[li_pos]
        E_val_norm[li_pos] = raw_val / val_layer_ysq[li_pos]

        print(
            f"  -> L{l_idx}: done in {time.perf_counter()-tl0:.1f}s | "
            f"cal_rmse 2b={100*math.sqrt(E_cal_norm[li_pos,:,0].sum()):.2f}% 3b={100*math.sqrt(E_cal_norm[li_pos,:,3].sum()):.2f}% | "
            f"val_rmse 2b={100*math.sqrt(E_val_norm[li_pos,:,0].sum()):.2f}% 3b={100*math.sqrt(E_val_norm[li_pos,:,3].sum()):.2f}%",
            flush=True,
        )

        if layer.ple is not None and hasattr(layer.ple.ple_embedding, "close"):
            layer.ple.ple_embedding.close()
        del layer, H_mlp_global, H_exp_gu, H_exp_dn, cal_x, cal_w, cal_y, val_x, val_w, val_y
        gc.collect()
        torch.cuda.empty_cache()

    # Exact iso-byte budget matching `v3c` 30%-3b / 70%-2b across all `n_L` layers
    n_hot_per_layer = int(round(budget_frac * E))
    n_items = n_L * E
    base_bytes = n_items * int(cfg_costs_single[0])
    extra_per_exp = int(cfg_costs_single[3] - cfg_costs_single[0])
    extra_budget = n_L * n_hot_per_layer * extra_per_exp
    total_budget = base_bytes + extra_budget

    lids = np.repeat(np.array(layers, dtype=np.int32), E)
    E_cal_flat = E_cal_norm.reshape(n_items, 4)
    E_val_flat = E_val_norm.reshape(n_items, 4)
    costs_flat = np.tile(cfg_costs_single[None, :], (n_items, 1))

    def _eval_alloc(name: str, chosen_cfg: np.ndarray, used_bytes: int, extra_info: dict | None = None) -> dict:
        assert used_bytes <= total_budget, f"{name} exceeded budget: {used_bytes} > {total_budget}"
        cal_l = [math.sqrt(float(E_cal_flat[lids == l, :][np.arange(E), chosen_cfg[lids == l]].sum())) for l in layers]
        val_l = [math.sqrt(float(E_val_flat[lids == l, :][np.arange(E), chosen_cfg[lids == l]].sum())) for l in layers]
        rec = {
            "used_bytes": int(used_bytes),
            "budget_bytes": int(total_budget),
            "cal_mean_rel_rmse_pct": round(100.0 * float(np.mean(cal_l)), 3),
            "val_mean_rel_rmse_pct": round(100.0 * float(np.mean(val_l)), 3),
            "val_per_layer_rmse_pct": {str(l): round(100.0 * v, 3) for l, v in zip(layers, val_l)},
            "config_counts": {CFG_NAMES[c]: int((chosen_cfg == c).sum()) for c in range(4)},
        }
        if extra_info:
            rec.update(extra_info)
        return rec

    # Reference endpoints
    all_2b = np.zeros(n_items, dtype=np.int32)
    all_3b = np.full(n_items, 3, dtype=np.int32)

    # 1. Baseline v3c_30_70_counts (top 77/layer by calibration routing counts)
    c1 = np.zeros((n_L, E), dtype=np.int32)
    for li_pos in range(n_L):
        hot = np.argsort(-all_counts[li_pos])[:n_hot_per_layer]
        c1[li_pos, hot] = 3
    c1_flat = c1.reshape(-1)

    # 2. expert_sens_per_layer (top 77/layer by calibration nonlinear MSE reduction)
    c2 = np.zeros((n_L, E), dtype=np.int32)
    for li_pos in range(n_L):
        gain = E_cal_norm[li_pos, :, 0] - E_cal_norm[li_pos, :, 3]
        hot = np.argsort(-gain)[:n_hot_per_layer]
        c2[li_pos, hot] = 3
    c2_flat = c2.reshape(-1)

    # 3. expert_sens_global (global cross-layer binary expert knapsack)
    deltas = E_cal_flat[:, 0] - E_cal_flat[:, 3]
    db = np.full(n_items, extra_per_exp, dtype=np.int64)
    k3 = solve_expert_knapsack(deltas, db, extra_budget, layer_ids=lids)
    c3_flat = np.where(k3["use_3b"], 3, 0).astype(np.int32)

    # 4. proj_mckp_global (global cross-layer + per-proj gu vs dn MCKP)
    k4 = solve_projection_mckp(costs_flat, E_cal_flat, total_budget, layer_ids=lids)
    c4_flat = k4["chosen_cfg"]

    results = {
        "layers": layers,
        "calib_tokens": int(calib_seqs * seq_len),
        "val_tokens": int(val_seqs * seq_len),
        "budget_frac": budget_frac,
        "all_2b_ref": {
            "cal_mean_rel_rmse_pct": round(100.0 * float(np.mean([math.sqrt(E_cal_norm[i, :, 0].sum()) for i in range(n_L)])), 3),
            "val_mean_rel_rmse_pct": round(100.0 * float(np.mean([math.sqrt(E_val_norm[i, :, 0].sum()) for i in range(n_L)])), 3),
            "total_bytes": int(base_bytes),
        },
        "all_3b_ref": {
            "cal_mean_rel_rmse_pct": round(100.0 * float(np.mean([math.sqrt(E_cal_norm[i, :, 3].sum()) for i in range(n_L)])), 3),
            "val_mean_rel_rmse_pct": round(100.0 * float(np.mean([math.sqrt(E_val_norm[i, :, 3].sum()) for i in range(n_L)])), 3),
            "total_bytes": int(n_items * int(cfg_costs_single[3])),
        },
        "v3c_30_70_counts": _eval_alloc("v3c_30_70_counts", c1_flat, total_budget),
        "expert_sens_per_layer": _eval_alloc("expert_sens_per_layer", c2_flat, total_budget),
        "expert_sens_global": _eval_alloc(
            "expert_sens_global", c3_flat, base_bytes + k3["used_extra_bytes"],
            {"per_layer_3b_counts": k3["per_layer_3b_counts"]},
        ),
        "proj_mckp_global": _eval_alloc(
            "proj_mckp_global", c4_flat, k4["used_bytes"],
            {"per_layer_counts": k4["per_layer_counts"]},
        ),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ram_end": get_ram_usage_gb(),
    }

    for key in ("v3c_30_70_counts", "expert_sens_per_layer", "expert_sens_global", "proj_mckp_global"):
        r = results[key]
        print(
            f"[RESULT] {key:24s} | cal={r['cal_mean_rel_rmse_pct']:.3f}% | "
            f"VAL={r['val_mean_rel_rmse_pct']:.3f}% | cfgs={r['config_counts']}",
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen4-dir", default=str(DEFAULT_QWEN4_DIR))
    ap.add_argument("--wt2-train", default=str(DEFAULT_WT2_TRAIN))
    ap.add_argument("--wt2-val", default=str(DEFAULT_WT2_VAL))
    ap.add_argument("--layers", default="0,1,2,3")
    ap.add_argument("--out", default="audits/t006_moe_knapsack.json")
    args = ap.parse_args()

    cap = enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    torch.cuda.set_per_process_memory_fraction(0.84, 0)
    print(f"[knapsack] RAM cap: {cap}", flush=True)

    layers = [int(x.strip()) for x in args.layers.split(",")]
    res = run_audit(Path(args.qwen4_dir), Path(args.wt2_train), Path(args.wt2_val), layers)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[knapsack] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
