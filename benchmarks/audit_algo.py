"""
audit_algo.py
=============
Deterministic A/B algorithmic audit harness for OctaQuanta (ODCE8).

Measures untouched baseline metrics across two suites:
  1. `qwen3`     : Qwen3-1.7B WikiText-2 test PPL (60 x 512 = 30,720 tokens),
                   Hessian-weighted relative output error, roundtrip error,
                   all-zero packed block rate, and Voronoi boundary overflow rate.
  2. `moe_layer` : Qwen4-35B-A3B-FP8 Layer 0 routed MoE experts (256 experts x 3 projs)
                   with real calibration routing counts & per-expert Hessians,
                   plus v3c 30%/70% mixed-precision routing-weighted MSE baseline.

Usage:
  python benchmarks/audit_algo.py --suite all --out audits/t002_baseline.json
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
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3ForCausalLM
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

# Ensure repo root is importable when run directly as a script
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from octaquanta.block_heal import heal_qwen3_block
from octaquanta.calib_utils import (
    build_diverse_calib_ids,
    compute_qep_target,
    compute_smooth_scales,
    optimize_rht_signs,
)
from octaquanta.convert_8bit_to_odc_e8 import SafetensorsShardReader, _detect_fp8_block_size
from octaquanta.convert_qwen4_35b_to_odc_e8 import (
    _cholesky_u,
    build_calib_token_ids,
    load_source_layer_to_gpu,
)
from octaquanta.e8_2bit_hip import (
    _nearest_e8_cpu,
    decode_e8_voronoi_2bit_f32_hip,
    gptq_e8_voronoi_pack_2bit_hip,
)
from octaquanta.e8p_hip import (
    decode_e8p12_2bit_f32_hip,
    decode_e8p_2bit_f32_hip,
    gptq_e8p12_pack_2bit_hip,
    gptq_e8p_pack_2bit_hip,
    pack_e8p12_2bit_opt_hip,
    pack_e8p_2bit_opt_hip,
)
from octaquanta.qtip_hip import (
    decode_qtip_f32_hip,
    pack_qtip_opt_hip,
)
from octaquanta.e8_fused_hip import (
    decode_e8_voronoi_f32_hip,
    gptq_e8_voronoi_pack_hip,
    pack_e8_voronoi_opt_hip,
)
from octaquanta.odc_e8_runtime import (
    DEFAULT_RHT_SEEDS,
    HKEY_MAP,
    PROJ_KEYS,
    make_rht_matrix,
)
from octaquanta.ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap, get_ram_usage_gb

_HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
DEFAULT_QWEN3_DIR = _HF_HUB / "models--Qwen--Qwen3-1.7B" / "snapshots" / "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
DEFAULT_QWEN4_DIR = _HF_HUB / "models--Qwen--Qwen4-35B-A3B-FP8" / "snapshots" / "96ea0a8503cae69ab63ba4710bce595e50d2998e"
DEFAULT_WT2_TRAIN = _HF_HUB / "datasets--Salesforce--wikitext" / "snapshots" / "b08601e04326c79dfdd32d625aee71d232d685c3" / "wikitext-2-raw-v1" / "train-00000-of-00001.parquet"
DEFAULT_WT2_TEST = _HF_HUB / "datasets--Salesforce--wikitext" / "snapshots" / "b08601e04326c79dfdd32d625aee71d232d685c3" / "wikitext-2-raw-v1" / "test-00000-of-00001.parquet"


def _load_parquet_chunks(parquet_path: Path, tokenizer, n_chunks: int, seq_len: int) -> torch.Tensor:
    tbl = pq.read_table(str(parquet_path))
    text = "\n\n".join(tbl.column("text").to_pylist())
    ids = tokenizer.encode(text, add_special_tokens=False)
    need = n_chunks * seq_len
    assert len(ids) >= need, f"Need {need} tokens from {parquet_path}, got {len(ids)}"
    return torch.tensor(ids[:need], dtype=torch.long).view(n_chunks, seq_len).contiguous()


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


def _cholesky_upper_inv(H: torch.Tensor, damp_rel: float = 0.01) -> torch.Tensor:
    _, U = _prep_hessian_rot(H, damp_rel=damp_rel)
    return U


@torch.no_grad()
def _eval_wt2_ppl(model: Qwen3ForCausalLM, eval_chunks: torch.Tensor, device: torch.device, batch_size: int = 4) -> float:
    total_nll = 0.0
    total_toks = 0
    for i in range(0, eval_chunks.size(0), batch_size):
        ids = eval_chunks[i : i + batch_size].to(device)
        logits = model(input_ids=ids, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = ids[:, 1:]
        loss_sum = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="sum",
        ).item()
        total_nll += loss_sum
        total_toks += shift_labels.numel()
        del logits, shift_logits, shift_labels
    mean_nll = total_nll / max(1, total_toks)
    return float(math.exp(mean_nll))


@torch.no_grad()
def _voronoi_overflow_rate(W_rot: torch.Tensor, c_opt: float, bits: int) -> float:
    """Measure fraction of 8D blocks failing exact direct Voronoi encode->decode roundtrip."""
    assert bits in (2, 3)
    mod_val = 4 if bits == 2 else 8
    row_std = W_rot.std(dim=1, keepdim=True).clamp(min=1e-8)
    y = (W_rot.float() * (c_opt / row_std)).reshape(-1, 8).cpu()
    p = _nearest_e8_cpu(y)
    h = p[:, 7]
    u7 = torch.round(2.0 * h).to(torch.int32)
    u6 = torch.round(p[:, 6] - h).to(torch.int32)
    u5 = torch.round(p[:, 5] - h).to(torch.int32) + u6
    u4 = torch.round(p[:, 4] - h).to(torch.int32) + u5
    u3 = torch.round(p[:, 3] - h).to(torch.int32) + u4
    u2 = torch.round(p[:, 2] - h).to(torch.int32) + u3
    u1 = torch.round(p[:, 1] - h).to(torch.int32) + u2
    u0 = torch.div(torch.round(p[:, 0] - h).to(torch.int32) + u1, 2, rounding_mode="trunc")
    u = torch.stack([u0, u1, u2, u3, u4, u5, u6, u7], dim=-1) % mod_val
    uf = u.float()
    hf = 0.5 * uf[:, 7]
    q = torch.empty_like(uf)
    q[:, 0] = (2.0 * uf[:, 0] - uf[:, 1]) + hf
    q[:, 1] = (uf[:, 1] - uf[:, 2]) + hf
    q[:, 2] = (uf[:, 2] - uf[:, 3]) + hf
    q[:, 3] = (uf[:, 3] - uf[:, 4]) + hf
    q[:, 4] = (uf[:, 4] - uf[:, 5]) + hf
    q[:, 5] = (uf[:, 5] - uf[:, 6]) + hf
    q[:, 6] = uf[:, 6] + hf
    q[:, 7] = hf
    c = _nearest_e8_cpu(q / float(mod_val))
    pd = q - float(mod_val) * c
    diff2 = ((p - pd) ** 2).sum(dim=-1)
    return float((diff2 >= 1e-6).float().mean().item())


def _get_proj(layer, key: str):
    grp, nm = key.split(".")
    return getattr(getattr(layer, grp), nm)


@torch.no_grad()
def _collect_qwen3_grams(model: Qwen3ForCausalLM, calib_chunks: torch.Tensor, device: torch.device, batch_size: int = 4):
    n_layers = len(model.model.layers)
    grams_gpu: List[Dict[str, torch.Tensor]] = [{} for _ in range(n_layers)]
    hooks = []

    def mk(l_idx: int, name: str):
        def _fn(_mod, inp, _out):
            x2 = inp[0].detach().float().reshape(-1, inp[0].size(-1))
            if name not in grams_gpu[l_idx]:
                grams_gpu[l_idx][name] = x2.T @ x2
            else:
                grams_gpu[l_idx][name].addmm_(x2.T, x2)
        return _fn

    for l_idx, lyr in enumerate(model.model.layers):
        hooks.append(lyr.self_attn.q_proj.register_forward_hook(mk(l_idx, "x_attn")))
        hooks.append(lyr.self_attn.o_proj.register_forward_hook(mk(l_idx, "x_o")))
        hooks.append(lyr.mlp.gate_proj.register_forward_hook(mk(l_idx, "x_mlp")))
        hooks.append(lyr.mlp.down_proj.register_forward_hook(mk(l_idx, "x_dn")))
    try:
        for i in range(0, calib_chunks.size(0), batch_size):
            model(input_ids=calib_chunks[i : i + batch_size].to(device), use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()
    grams_cpu = [{k: v.cpu() for k, v in d.items()} for d in grams_gpu]
    del grams_gpu
    gc.collect()
    torch.cuda.empty_cache()
    return grams_cpu


def _qwen3_rms_w(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (w.size(0),), w.to(x.dtype), eps)


@torch.no_grad()
def _run_qwen3_closed_loop(
    model: Qwen3ForCausalLM,
    orig_weights_cpu: Dict[Tuple[int, str], torch.Tensor],
    orig_norms_cpu: Dict[Tuple[int, str], torch.Tensor],
    calib_chunks: torch.Tensor,
    rht_f32: Dict[int, torch.Tensor],
    device: torch.device,
    bits: int,
    c_opt: float,
    cd_sweeps: int,
    opt_scales: bool,
    group_size: int,
    scale_format: str,
    qep_alpha: float = 0.0,
    smooth_alpha: float = 0.0,
    heal_steps: int = 0,
    codec2b: str = "voronoi",
    qtip_bits: float = 0.0,
    batch_size: int = 4,
) -> dict:
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb

    cfg = model.config
    n_layers = len(model.model.layers)
    n_q = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hd = cfg.head_dim
    d = cfg.hidden_size
    eps = cfg.rms_norm_eps
    n_seq, seq_len = calib_chunks.shape

    rotary = model.model.rotary_emb
    pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    cos_g, sin_g = rotary(torch.empty((1, seq_len, d), device=device, dtype=torch.bfloat16), pos)
    cos_g = cos_g.to(torch.bfloat16).contiguous()
    sin_g = sin_g.to(torch.bfloat16).contiguous()

    H_q_cur = F.embedding(calib_chunks.cpu().long(), model.model.embed_tokens.weight.detach().cpu().to(torch.bfloat16))
    need_fp = (qep_alpha > 0.0) or (heal_steps > 0)
    H_fp_cur = H_q_cur.clone() if need_fp else None
    rht_bf16 = {k: v.to(torch.bfloat16).contiguous() for k, v in rht_f32.items()} if heal_steps > 0 else {}
    heal_drops: List[float] = []
    heal_accepted = 0

    rel_errs: List[float] = []
    max_rt_err = 0.0
    zero_blks = 0
    total_blks = 0
    tp0 = time.perf_counter()

    def _pack_one_full(W_orig: torch.Tensor, W_target: torch.Tensor, H_mat: torch.Tensor):
        nonlocal max_rt_err, zero_blks, total_blks
        M, N = W_orig.shape
        Q_M, Q_N = rht_f32[M], rht_f32[N]
        W_rot = Q_M @ W_target @ Q_N.T
        H_damped, U = _prep_hessian_rot(Q_N @ H_mat @ Q_N.T, damp_rel=0.01)
        if qtip_bits > 0.0:
            Q_rot, pk_u8, inv_sc = pack_qtip_opt_hip(
                W_rot, U, H_damped, bits=qtip_bits, group_size=group_size,
                cd_sweeps=cd_sweeps, scale_format=scale_format,
            )
            Q_dec = decode_qtip_f32_hip(pk_u8, inv_sc, M, N, bits=qtip_bits)
        elif opt_scales:
            if bits == 2 and codec2b == "e8p12":
                Q_rot, pk_u8, inv_sc = pack_e8p12_2bit_opt_hip(
                    W_rot, U, H_damped, group_size=group_size,
                    cd_sweeps=cd_sweeps, scale_format=scale_format,
                )
                Q_dec = decode_e8p12_2bit_f32_hip(pk_u8, inv_sc, M, N)
            elif bits == 2 and codec2b == "e8p":
                Q_rot, pk_u8, inv_sc = pack_e8p_2bit_opt_hip(
                    W_rot, U, H_damped, group_size=group_size,
                    cd_sweeps=cd_sweeps, scale_format=scale_format,
                )
                Q_dec = decode_e8p_2bit_f32_hip(pk_u8, inv_sc, M, N)
            else:
                Q_rot, pk_u8, inv_sc = pack_e8_voronoi_opt_hip(
                    W_rot, U, H_damped, bits=bits, group_size=group_size,
                    cd_sweeps=cd_sweeps, scale_format=scale_format,
                )
                Q_dec = decode_e8_voronoi_f32_hip(pk_u8, inv_sc, M, N) if bits == 3 else decode_e8_voronoi_2bit_f32_hip(pk_u8, inv_sc, M, N)
        else:
            row_std = W_rot.std(dim=1, keepdim=True).clamp(min=1e-8)
            cs = c_opt / row_std
            inv_sc = (1.0 / cs).squeeze(1).contiguous()
            if bits == 3:
                Q_rot, pk_u8 = gptq_e8_voronoi_pack_hip(W_rot, U, cs, H_rot=H_damped, cd_sweeps=cd_sweeps)
                Q_dec = decode_e8_voronoi_f32_hip(pk_u8, inv_sc, M, N)
            elif codec2b == "e8p12":
                Q_rot, pk_u8 = gptq_e8p12_pack_2bit_hip(W_rot, U, cs, H_rot=H_damped, cd_sweeps=cd_sweeps)
                Q_dec = decode_e8p12_2bit_f32_hip(pk_u8, inv_sc, M, N)
            elif codec2b == "e8p":
                Q_rot, pk_u8 = gptq_e8p_pack_2bit_hip(W_rot, U, cs, H_rot=H_damped, cd_sweeps=cd_sweeps)
                Q_dec = decode_e8p_2bit_f32_hip(pk_u8, inv_sc, M, N)
            else:
                Q_rot, pk_u8 = gptq_e8_voronoi_pack_2bit_hip(W_rot, U, cs, H_rot=H_damped, cd_sweeps=cd_sweeps)
                Q_dec = decode_e8_voronoi_2bit_f32_hip(pk_u8, inv_sc, M, N)
        rt_err = float((Q_rot - Q_dec).abs().max().item())
        if rt_err > max_rt_err:
            max_rt_err = rt_err
        bz = (pk_u8 == 0).all(dim=-1)
        zero_blks += int(bz.sum().item())
        total_blks += int(bz.numel())
        W_hat = Q_M.T @ Q_rot @ Q_N
        dW = W_hat - W_orig
        y_sq = float((W_orig @ H_mat * W_orig).sum().item())
        e_sq = float((dW @ H_mat * dW).sum().item())
        rel_e = math.sqrt(max(0.0, e_sq) / max(1e-12, y_sq))
        return W_hat, rel_e, Q_rot, pk_u8, inv_sc

    def _pack_one(W_orig: torch.Tensor, W_target: torch.Tensor, H_mat: torch.Tensor) -> Tuple[torch.Tensor, float]:
        wh, re, _, _, _ = _pack_one_full(W_orig, W_target, H_mat)
        return wh, re

    for l_idx in range(n_layers):
        lyr = model.model.layers[l_idx]
        in_ln = orig_norms_cpu[(l_idx, "in_ln")].to(device, dtype=torch.float32).clone()
        post_ln = orig_norms_cpu[(l_idx, "post_ln")].to(device, dtype=torch.float32).clone()
        q_ln = lyr.self_attn.q_norm.weight.detach().to(device, dtype=torch.bfloat16)
        k_ln = lyr.self_attn.k_norm.weight.detach().to(device, dtype=torch.bfloat16)

        W_o = {pk: orig_weights_cpu[(l_idx, pk)].to(device, dtype=torch.float32).clone() for pk in PROJ_KEYS}
        pk_cache: Dict[str, torch.Tensor] = {}
        prot_cache: Dict[str, torch.Tensor] = {}
        inv_cache: Dict[str, torch.Tensor] = {}

        def _store_pack(pk: str, Q_rot: torch.Tensor, pk_u8: torch.Tensor, inv_sc: torch.Tensor) -> None:
            if heal_steps <= 0:
                return
            M, N = Q_rot.shape
            sc_2d = inv_sc.unsqueeze(1) if inv_sc.ndim == 1 else inv_sc
            gs = N // sc_2d.size(1)
            prot_cache[pk] = (Q_rot / sc_2d.repeat_interleave(gs, dim=1).clamp(min=1e-12)).cpu()
            pk_cache[pk] = pk_u8.cpu()
            inv_cache[pk] = sc_2d.cpu()

        # 1) Attention input Gram (and optional FP cross-Gram for QEP)
        H_attn = torch.zeros((d, d), device=device, dtype=torch.float32)
        C_attn = torch.zeros((d, d), device=device, dtype=torch.float32) if qep_alpha > 0.0 else None
        for i in range(0, n_seq, batch_size):
            xq = _qwen3_rms_w(H_q_cur[i : i + batch_size].to(device, dtype=torch.bfloat16), in_ln.to(torch.bfloat16), eps).float().reshape(-1, d)
            H_attn.addmm_(xq.T, xq)
            if C_attn is not None:
                xf = _qwen3_rms_w(H_fp_cur[i : i + batch_size].to(device, dtype=torch.bfloat16), in_ln.to(torch.bfloat16), eps).float().reshape(-1, d)
                C_attn.addmm_((xf - xq).T, xq)

        # Optional SmoothQuant fold: input_layernorm -> {q, k, v}
        if smooth_alpha > 0.0:
            s_attn = compute_smooth_scales(H_attn.diagonal(), [W_o["self_attn.q_proj"], W_o["self_attn.k_proj"], W_o["self_attn.v_proj"]], alpha=smooth_alpha)
            in_ln = in_ln / s_attn
            for pk in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                W_o[pk] = W_o[pk] * s_attn.unsqueeze(0)
            H_attn = H_attn / (s_attn.unsqueeze(1) * s_attn.unsqueeze(0))
            if C_attn is not None:
                C_attn = C_attn / (s_attn.unsqueeze(1) * s_attn.unsqueeze(0))
            lyr.input_layernorm.weight.data.copy_(in_ln.to(torch.bfloat16))

        W_hat = {}
        for pk in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
            Wt = compute_qep_target(W_o[pk], H_attn, C_attn, alpha_qep=qep_alpha) if C_attn is not None else W_o[pk]
            wh, re, qr, pku, isc = _pack_one_full(W_o[pk], Wt, H_attn)
            _store_pack(pk, qr, pku, isc)
            W_hat[pk] = wh.to(torch.bfloat16)
            rel_errs.append(re)
            _get_proj(lyr, pk).weight.data.copy_(W_hat[pk])
        del H_attn, C_attn

        # 2) Compute quantized attention output x_o (and FP x_o if QEP)
        H_o = torch.zeros((n_q * hd, n_q * hd), device=device, dtype=torch.float32)
        C_o = torch.zeros((n_q * hd, n_q * hd), device=device, dtype=torch.float32) if qep_alpha > 0.0 else None
        a_q_chunks, a_fp_chunks = [], []
        in_ln_bf = in_ln.to(torch.bfloat16)
        for i in range(0, n_seq, batch_size):
            hq = H_q_cur[i : i + batch_size].to(device, dtype=torch.bfloat16)
            Bi, Si, _ = hq.shape
            hn = _qwen3_rms_w(hq, in_ln_bf, eps)
            q = _qwen3_rms_w(F.linear(hn, W_hat["self_attn.q_proj"]).view(Bi, Si, n_q, hd), q_ln, eps).transpose(1, 2)
            k = _qwen3_rms_w(F.linear(hn, W_hat["self_attn.k_proj"]).view(Bi, Si, n_kv, hd), k_ln, eps).transpose(1, 2)
            v = F.linear(hn, W_hat["self_attn.v_proj"]).view(Bi, Si, n_kv, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos_g, sin_g)
            aq = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True, enable_gqa=True).transpose(1, 2).contiguous().view(Bi, Si, n_q * hd)
            aq_f = aq.float().reshape(-1, n_q * hd)
            H_o.addmm_(aq_f.T, aq_f)
            a_q_chunks.append(aq.cpu())
            if need_fp:
                hf = H_fp_cur[i : i + batch_size].to(device, dtype=torch.bfloat16)
                hnf = _qwen3_rms_w(hf, in_ln_bf, eps)
                qf = _qwen3_rms_w(F.linear(hnf, W_o["self_attn.q_proj"].to(torch.bfloat16)).view(Bi, Si, n_q, hd), q_ln, eps).transpose(1, 2)
                kf = _qwen3_rms_w(F.linear(hnf, W_o["self_attn.k_proj"].to(torch.bfloat16)).view(Bi, Si, n_kv, hd), k_ln, eps).transpose(1, 2)
                vf = F.linear(hnf, W_o["self_attn.v_proj"].to(torch.bfloat16)).view(Bi, Si, n_kv, hd).transpose(1, 2)
                qf, kf = apply_rotary_pos_emb(qf, kf, cos_g, sin_g)
                af = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=None, is_causal=True, enable_gqa=True).transpose(1, 2).contiguous().view(Bi, Si, n_q * hd)
                if C_o is not None:
                    af_f = af.float().reshape(-1, n_q * hd)
                    C_o.addmm_((af_f - aq_f).T, aq_f)
                a_fp_chunks.append(af.cpu())

        Wt_o = compute_qep_target(W_o["self_attn.o_proj"], H_o, C_o, alpha_qep=qep_alpha) if C_o is not None else W_o["self_attn.o_proj"]
        wh_o, re_o, qr_o, pku_o, isc_o = _pack_one_full(W_o["self_attn.o_proj"], Wt_o, H_o)
        _store_pack("self_attn.o_proj", qr_o, pku_o, isc_o)
        W_hat["self_attn.o_proj"] = wh_o.to(torch.bfloat16)
        rel_errs.append(re_o)
        _get_proj(lyr, "self_attn.o_proj").weight.data.copy_(W_hat["self_attn.o_proj"])
        del H_o, C_o

        # Residual after attention
        a_q_all = torch.cat(a_q_chunks, dim=0)
        mid_q_chunks = []
        for i in range(0, n_seq, batch_size):
            hq = H_q_cur[i : i + batch_size].to(device, dtype=torch.bfloat16)
            aq = a_q_all[i : i + batch_size].to(device, dtype=torch.bfloat16)
            mid_q_chunks.append((hq + F.linear(aq, W_hat["self_attn.o_proj"])).cpu())
        H_mid_q = torch.cat(mid_q_chunks, dim=0)
        del a_q_all, a_q_chunks, mid_q_chunks

        H_mid_fp = None
        if need_fp:
            a_fp_all = torch.cat(a_fp_chunks, dim=0)
            w_o_bf = W_o["self_attn.o_proj"].to(torch.bfloat16)
            mid_fp_chunks = []
            for i in range(0, n_seq, batch_size):
                hf = H_fp_cur[i : i + batch_size].to(device, dtype=torch.bfloat16)
                af = a_fp_all[i : i + batch_size].to(device, dtype=torch.bfloat16)
                mid_fp_chunks.append((hf + F.linear(af, w_o_bf)).cpu())
            H_mid_fp = torch.cat(mid_fp_chunks, dim=0)
            del a_fp_all, a_fp_chunks, mid_fp_chunks

        # 3) MLP input Gram (and optional QEP cross-Gram)
        H_mlp = torch.zeros((d, d), device=device, dtype=torch.float32)
        C_mlp = torch.zeros((d, d), device=device, dtype=torch.float32) if qep_alpha > 0.0 else None
        for i in range(0, n_seq, batch_size):
            xq = _qwen3_rms_w(H_mid_q[i : i + batch_size].to(device, dtype=torch.bfloat16), post_ln.to(torch.bfloat16), eps).float().reshape(-1, d)
            H_mlp.addmm_(xq.T, xq)
            if C_mlp is not None:
                xf = _qwen3_rms_w(H_mid_fp[i : i + batch_size].to(device, dtype=torch.bfloat16), post_ln.to(torch.bfloat16), eps).float().reshape(-1, d)
                C_mlp.addmm_((xf - xq).T, xq)

        if smooth_alpha > 0.0:
            s_mlp = compute_smooth_scales(H_mlp.diagonal(), [W_o["mlp.gate_proj"], W_o["mlp.up_proj"]], alpha=smooth_alpha)
            post_ln = post_ln / s_mlp
            for pk in ("mlp.gate_proj", "mlp.up_proj"):
                W_o[pk] = W_o[pk] * s_mlp.unsqueeze(0)
            H_mlp = H_mlp / (s_mlp.unsqueeze(1) * s_mlp.unsqueeze(0))
            if C_mlp is not None:
                C_mlp = C_mlp / (s_mlp.unsqueeze(1) * s_mlp.unsqueeze(0))
            lyr.post_attention_layernorm.weight.data.copy_(post_ln.to(torch.bfloat16))

        for pk in ("mlp.gate_proj", "mlp.up_proj"):
            Wt = compute_qep_target(W_o[pk], H_mlp, C_mlp, alpha_qep=qep_alpha) if C_mlp is not None else W_o[pk]
            wh, re, qr, pku, isc = _pack_one_full(W_o[pk], Wt, H_mlp)
            _store_pack(pk, qr, pku, isc)
            W_hat[pk] = wh.to(torch.bfloat16)
            rel_errs.append(re)
            _get_proj(lyr, pk).weight.data.copy_(W_hat[pk])
        del H_mlp, C_mlp

        # 4) Quantized MLP intermediate x_dn
        d_ff = cfg.intermediate_size
        H_dn = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32)
        C_dn = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32) if qep_alpha > 0.0 else None
        act_q_chunks, act_fp_chunks = [], []
        post_ln_bf = post_ln.to(torch.bfloat16)
        for i in range(0, n_seq, batch_size):
            hn = _qwen3_rms_w(H_mid_q[i : i + batch_size].to(device, dtype=torch.bfloat16), post_ln_bf, eps)
            aq = F.silu(F.linear(hn, W_hat["mlp.gate_proj"])) * F.linear(hn, W_hat["mlp.up_proj"])
            aq_f = aq.float().reshape(-1, d_ff)
            H_dn.addmm_(aq_f.T, aq_f)
            act_q_chunks.append(aq.cpu())
            if need_fp:
                hnf = _qwen3_rms_w(H_mid_fp[i : i + batch_size].to(device, dtype=torch.bfloat16), post_ln_bf, eps)
                af = F.silu(F.linear(hnf, W_o["mlp.gate_proj"].to(torch.bfloat16))) * F.linear(hnf, W_o["mlp.up_proj"].to(torch.bfloat16))
                if C_dn is not None:
                    af_f = af.float().reshape(-1, d_ff)
                    C_dn.addmm_((af_f - aq_f).T, aq_f)
                act_fp_chunks.append(af.cpu())

        # Optional SmoothQuant fold: up_proj (rows) -> down_proj (cols)
        act_q_all = torch.cat(act_q_chunks, dim=0)
        if smooth_alpha > 0.0:
            s_dn = compute_smooth_scales(H_dn.diagonal(), [W_o["mlp.down_proj"]], alpha=smooth_alpha)
            W_hat["mlp.up_proj"] = (W_hat["mlp.up_proj"].float() / s_dn.unsqueeze(1)).to(torch.bfloat16)
            _get_proj(lyr, "mlp.up_proj").weight.data.copy_(W_hat["mlp.up_proj"])
            if heal_steps > 0 and "mlp.up_proj" in inv_cache:
                inv_cache["mlp.up_proj"] = inv_cache["mlp.up_proj"] / s_dn.cpu().unsqueeze(1)
            W_o["mlp.down_proj"] = W_o["mlp.down_proj"] * s_dn.unsqueeze(0)
            H_dn = H_dn / (s_dn.unsqueeze(1) * s_dn.unsqueeze(0))
            if C_dn is not None:
                C_dn = C_dn / (s_dn.unsqueeze(1) * s_dn.unsqueeze(0))
            act_q_all = (act_q_all.float() / s_dn.cpu().view(1, 1, -1)).to(torch.bfloat16)
            if need_fp:
                act_fp_chunks = [(t.float() / s_dn.cpu().view(1, 1, -1)).to(torch.bfloat16) for t in act_fp_chunks]
                W_o["mlp.up_proj"] = W_o["mlp.up_proj"] / s_dn.unsqueeze(1)

        Wt_dn = compute_qep_target(W_o["mlp.down_proj"], H_dn, C_dn, alpha_qep=qep_alpha) if C_dn is not None else W_o["mlp.down_proj"]
        wh_dn, re_dn, qr_dn, pku_dn, isc_dn = _pack_one_full(W_o["mlp.down_proj"], Wt_dn, H_dn)
        _store_pack("mlp.down_proj", qr_dn, pku_dn, isc_dn)
        W_hat["mlp.down_proj"] = wh_dn.to(torch.bfloat16)
        rel_errs.append(re_dn)
        _get_proj(lyr, "mlp.down_proj").weight.data.copy_(W_hat["mlp.down_proj"])
        del H_dn, C_dn

        # FP teacher output for this layer (used by both QEP and blockwise healing)
        next_fp_all = None
        if need_fp:
            act_fp_all = torch.cat(act_fp_chunks, dim=0)
            w_dn_bf = W_o["mlp.down_proj"].to(torch.bfloat16)
            next_fp = []
            for i in range(0, n_seq, batch_size):
                hf = H_mid_fp[i : i + batch_size].to(device, dtype=torch.bfloat16)
                af = act_fp_all[i : i + batch_size].to(device, dtype=torch.bfloat16)
                next_fp.append((hf + F.linear(af, w_dn_bf)).cpu())
            next_fp_all = torch.cat(next_fp, dim=0)
            del act_fp_all, act_fp_chunks, H_mid_fp, next_fp

        # Optional Tier 1.5 blockwise continuous healing (frozen discrete codes!)
        if heal_steps > 0:
            healed_sc, healed_nm, h_stats = heal_qwen3_block(
                lyr, cfg, prot_cache, inv_cache, rht_bf16,
                H_q_cur, next_fp_all, cos_g, sin_g, device,
                scale_format=scale_format, steps=heal_steps, batch_size=batch_size,
            )
            if h_stats["accepted"]:
                heal_accepted += 1
            heal_drops.append(h_stats["rel_drop_pct"])
            lyr.input_layernorm.weight.data.copy_(healed_nm["in_ln"])
            lyr.post_attention_layernorm.weight.data.copy_(healed_nm["post_ln"])
            lyr.self_attn.q_norm.weight.data.copy_(healed_nm["q_ln"])
            lyr.self_attn.k_norm.weight.data.copy_(healed_nm["k_ln"])
            for pk in PROJ_KEYS:
                pk_g = pk_cache[pk].to(device)
                sc_g = healed_sc[pk].to(device)
                M_p, N_p = orig_weights_cpu[(l_idx, pk)].shape
                Q_dec = (
                    decode_qtip_f32_hip(pk_g, sc_g, M_p, N_p, bits=qtip_bits)
                    if qtip_bits > 0.0
                    else (
                        decode_e8_voronoi_f32_hip(pk_g, sc_g, M_p, N_p)
                        if bits == 3
                        else (
                            decode_e8p12_2bit_f32_hip(pk_g, sc_g, M_p, N_p)
                            if codec2b == "e8p12"
                            else (decode_e8p_2bit_f32_hip(pk_g, sc_g, M_p, N_p) if codec2b == "e8p" else decode_e8_voronoi_2bit_f32_hip(pk_g, sc_g, M_p, N_p))
                        )
                    )
                )
                W_hat_p = rht_f32[M_p].T @ Q_dec @ rht_f32[N_p]
                _get_proj(lyr, pk).weight.data.copy_(W_hat_p.to(torch.bfloat16))
            # Recompute H_q_cur from healed layer for next layer
            next_q = []
            for i in range(0, n_seq, batch_size):
                hb = H_q_cur[i : i + batch_size].to(device, dtype=torch.bfloat16)
                pe = (cos_g.expand(hb.size(0), -1, -1), sin_g.expand(hb.size(0), -1, -1))
                out_h = lyr(hb, position_embeddings=pe, attention_mask=None, use_cache=False)
                if isinstance(out_h, tuple):
                    out_h = out_h[0]
                next_q.append(out_h.cpu())
            H_q_cur = torch.cat(next_q, dim=0)
            del act_q_all, act_q_chunks, H_mid_q, next_q
        else:
            # Residual after MLP -> H_q_cur for next layer
            next_q = []
            for i in range(0, n_seq, batch_size):
                hq = H_mid_q[i : i + batch_size].to(device, dtype=torch.bfloat16)
                aq = act_q_all[i : i + batch_size].to(device, dtype=torch.bfloat16)
                next_q.append((hq + F.linear(aq, W_hat["mlp.down_proj"])).cpu())
            H_q_cur = torch.cat(next_q, dim=0)
            del act_q_all, act_q_chunks, H_mid_q, next_q

        if need_fp:
            H_fp_cur = next_fp_all
        del W_o, W_hat, pk_cache, prot_cache, inv_cache

    pack_sec = time.perf_counter() - tp0
    return {
        "pack_sec": pack_sec,
        "rel_errs": rel_errs,
        "max_rt_err": max_rt_err,
        "zero_blks": zero_blks,
        "total_blks": total_blks,
        "heal_accepted_layers": heal_accepted,
        "heal_mean_mse_drop_pct": round(sum(heal_drops) / len(heal_drops), 3) if heal_drops else 0.0,
    }


@torch.no_grad()
def run_qwen3_suite(
    model_dir: Path,
    wt2_train: Path,
    wt2_test: Path,
    device: torch.device,
    eval_seqs: int = 60,
    eval_len: int = 512,
    calib_seqs: int = 64,
    calib_len: int = 256,
    batch_size: int = 4,
    cd_sweeps: int = 2,
    opt_scales: bool = False,
    group_size: int = 0,
    scale_format: str = "fp16",
    closed_loop: bool = False,
    qep_alpha: float = 0.0,
    smooth_alpha: float = 0.0,
    opt_rht_signs: bool = False,
    heal_steps: int = 0,
    codec2b: str = "voronoi",
    only_2bit: bool = False,
    qtip_bits: str = "none",
) -> dict:
    t0 = time.perf_counter()
    print(f"[qwen3] Loading {model_dir} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    eval_chunks = _load_parquet_chunks(wt2_test, tokenizer, eval_seqs, eval_len)
    calib_chunks = _load_parquet_chunks(wt2_train, tokenizer, calib_seqs, calib_len)

    model = Qwen3ForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device).eval()

    # Keep original decoder projection weights & norms on CPU so we never hold 2 GPU copies or leak folding
    orig_weights_cpu: Dict[Tuple[int, str], torch.Tensor] = {}
    orig_norms_cpu: Dict[Tuple[int, str], torch.Tensor] = {}
    for l_idx, lyr in enumerate(model.model.layers):
        for pk in PROJ_KEYS:
            orig_weights_cpu[(l_idx, pk)] = _get_proj(lyr, pk).weight.detach().cpu().clone()
        orig_norms_cpu[(l_idx, "in_ln")] = lyr.input_layernorm.weight.detach().cpu().clone()
        orig_norms_cpu[(l_idx, "post_ln")] = lyr.post_attention_layernorm.weight.detach().cpu().clone()
        orig_norms_cpu[(l_idx, "q_ln")] = lyr.self_attn.q_norm.weight.detach().cpu().clone()
        orig_norms_cpu[(l_idx, "k_ln")] = lyr.self_attn.k_norm.weight.detach().cpu().clone()

    print(f"[qwen3] Evaluating bf16_ref on {eval_seqs}x{eval_len} WT2 test...", flush=True)
    bf16_ppl = _eval_wt2_ppl(model, eval_chunks, device, batch_size=batch_size)
    print(f"  -> bf16_ref WT2 PPL = {bf16_ppl:.4f}", flush=True)

    grams_cpu = None
    if not closed_loop:
        print(f"[qwen3] Collecting open-loop Grams on {calib_seqs}x{calib_len} WT2 train...", flush=True)
        grams_cpu = _collect_qwen3_grams(model, calib_chunks, device, batch_size=batch_size)

    # Precompute RHT matrices once (optionally optimizing sign vectors for min kurtosis)
    proj_shapes = {pk: tuple(_get_proj(model.model.layers[0], pk).weight.shape) for pk in PROJ_KEYS}
    dims = sorted({d for shp in proj_shapes.values() for d in shp})
    rht_seeds = {d: DEFAULT_RHT_SEEDS.get(d, 20000 + d) for d in dims}
    rht_kurtosis_ratios = {}
    if opt_rht_signs:
        sample_layers = sorted({0, min(14, len(model.model.layers) - 1), len(model.model.layers) - 1})
        for d_dim in dims:
            samples = [
                orig_weights_cpu[(li, pk)]
                for li in sample_layers
                for pk in PROJ_KEYS
                if d_dim in proj_shapes[pk]
            ][:6]
            _, best_sd, k_ratio = optimize_rht_signs(d_dim, samples, device, n_candidates=16)
            rht_seeds[d_dim] = best_sd
            rht_kurtosis_ratios[str(d_dim)] = round(k_ratio, 5)
            print(f"  [rht_opt] dim={d_dim} seed={best_sd} kurt_ratio={k_ratio:.5f}", flush=True)
    rht_f32 = {d: make_rht_matrix(d, seed=rht_seeds[d], device=device, dtype=torch.float32) for d in dims}

    # Measure Voronoi boundary overflow rate on sample rotated weights (L0 & L14 gate/down)
    overflow_samples = {}
    for l_idx in (0, min(14, len(model.model.layers) - 1)):
        for pk in ("mlp.gate_proj", "mlp.down_proj"):
            W_orig = orig_weights_cpu[(l_idx, pk)].to(device, dtype=torch.float32)
            M, N = W_orig.shape
            W_rot = rht_f32[M] @ W_orig @ rht_f32[N].T
            overflow_samples[f"L{l_idx}.{pk}"] = {
                "overflow_3b_c1.80_pct": round(100.0 * _voronoi_overflow_rate(W_rot, 1.80, bits=3), 4),
                "overflow_2b_c1.00_pct": round(100.0 * _voronoi_overflow_rate(W_rot, 1.00, bits=2), 4),
            }
            del W_orig, W_rot

    results = {
        "model_dir": str(model_dir),
        "eval_tokens": int(eval_seqs * eval_len),
        "calib_tokens": int(calib_seqs * calib_len),
        "bf16_ref": {"wt2_ppl": round(bf16_ppl, 4)},
        "rht_kurtosis_ratios": rht_kurtosis_ratios,
        "voronoi_overflow_samples": overflow_samples,
    }

    modes = []
    if qtip_bits != "none":
        qlist = [2.0, 2.5, 3.0] if qtip_bits == "all" else [float(qtip_bits)]
        for qb in qlist:
            modes.append((f"qtip_{qb:.1f}bit", 0, qb))
    else:
        if not only_2bit:
            modes.append(("odce8_3bit_baseline", 3, 1.80))
        if codec2b == "e8p12":
            modes.append(("e8p12_2bit", 2, 4.20))
        elif codec2b == "e8p":
            modes.append(("e8p_2bit", 2, 1.60))
        else:
            modes.append(("odce8_2bit_baseline", 2, 1.00))

    for mode_name, bits, c_opt in modes:
        cur_qtip = float(c_opt) if bits == 0 else 0.0
        # Restore clean norms before each mode run so SmoothQuant/healing never leaks
        for l_idx, lyr in enumerate(model.model.layers):
            lyr.input_layernorm.weight.data.copy_(orig_norms_cpu[(l_idx, "in_ln")].to(device))
            lyr.post_attention_layernorm.weight.data.copy_(orig_norms_cpu[(l_idx, "post_ln")].to(device))
            lyr.self_attn.q_norm.weight.data.copy_(orig_norms_cpu[(l_idx, "q_ln")].to(device))
            lyr.self_attn.k_norm.weight.data.copy_(orig_norms_cpu[(l_idx, "k_ln")].to(device))

        print(f"[qwen3] Running {mode_name} (c_opt={c_opt}, closed_loop={closed_loop}, qep={qep_alpha}, smooth={smooth_alpha}, heal={heal_steps})...", flush=True)
        heal_info = {}
        if not closed_loop and (heal_steps > 0 or qep_alpha > 0.0 or smooth_alpha > 0.0):
            raise ValueError(
                "Options --heal-steps, --qep-alpha, and --smooth-alpha require --closed-loop."
            )
        if closed_loop:
            cl = _run_qwen3_closed_loop(
                model, orig_weights_cpu, orig_norms_cpu, calib_chunks, rht_f32, device,
                bits=bits, c_opt=c_opt, cd_sweeps=cd_sweeps, opt_scales=opt_scales,
                group_size=group_size, scale_format=scale_format,
                qep_alpha=qep_alpha, smooth_alpha=smooth_alpha,
                heal_steps=heal_steps, codec2b=codec2b, qtip_bits=cur_qtip, batch_size=batch_size,
            )
            pack_sec = cl["pack_sec"]
            rel_errs = cl["rel_errs"]
            max_rt_err = cl["max_rt_err"]
            zero_blks = cl["zero_blks"]
            total_blks = cl["total_blks"]
            if heal_steps > 0:
                heal_info = {
                    "heal_accepted_layers": cl["heal_accepted_layers"],
                    "heal_mean_mse_drop_pct": cl["heal_mean_mse_drop_pct"],
                }
        else:
            tp0 = time.perf_counter()
            rel_errs = []
            max_rt_err = 0.0
            zero_blks = 0
            total_blks = 0
            n_layers = len(model.model.layers)

            for l_idx in range(n_layers):
                lyr = model.model.layers[l_idx]
                for pk in PROJ_KEYS:
                    W_orig = orig_weights_cpu[(l_idx, pk)].to(device, dtype=torch.float32)
                    M, N = W_orig.shape
                    H = grams_cpu[l_idx][HKEY_MAP[pk]].to(device, dtype=torch.float32)
                    Q_M, Q_N = rht_f32[M], rht_f32[N]

                    W_rot = Q_M @ W_orig @ Q_N.T
                    row_std = W_rot.std(dim=1, keepdim=True).clamp(min=1e-8)
                    c_scale = c_opt / row_std
                    inv_sc_f32 = (1.0 / c_scale).squeeze(1).contiguous()

                    H_damped, U = _prep_hessian_rot(Q_N @ H @ Q_N.T, damp_rel=0.01)

                    if cur_qtip > 0.0:
                        Q_rot, pk_u8, inv_sc = pack_qtip_opt_hip(
                            W_rot, U, H_damped, bits=cur_qtip, group_size=group_size,
                            cd_sweeps=cd_sweeps, scale_format=scale_format,
                        )
                        Q_dec = decode_qtip_f32_hip(pk_u8, inv_sc, M, N, bits=cur_qtip)
                    elif opt_scales:
                        if bits == 2 and codec2b == "e8p12":
                            Q_rot, pk_u8, inv_sc_check = pack_e8p12_2bit_opt_hip(
                                W_rot, U, H_damped, group_size=group_size,
                                cd_sweeps=cd_sweeps, scale_format=scale_format,
                            )
                            Q_dec = decode_e8p12_2bit_f32_hip(pk_u8, inv_sc_check, M, N)
                        elif bits == 2 and codec2b == "e8p":
                            Q_rot, pk_u8, inv_sc_check = pack_e8p_2bit_opt_hip(
                                W_rot, U, H_damped, group_size=group_size,
                                cd_sweeps=cd_sweeps, scale_format=scale_format,
                            )
                            Q_dec = decode_e8p_2bit_f32_hip(pk_u8, inv_sc_check, M, N)
                        else:
                            Q_rot, pk_u8, inv_sc_check = pack_e8_voronoi_opt_hip(
                                W_rot, U, H_damped, bits=bits, group_size=group_size,
                                cd_sweeps=cd_sweeps, scale_format=scale_format,
                            )
                            if bits == 3:
                                Q_dec = decode_e8_voronoi_f32_hip(pk_u8, inv_sc_check, M, N)
                            else:
                                Q_dec = decode_e8_voronoi_2bit_f32_hip(pk_u8, inv_sc_check, M, N)
                    elif bits == 3:
                        Q_rot, pk_u8 = gptq_e8_voronoi_pack_hip(W_rot, U, c_scale, H_rot=H_damped, cd_sweeps=cd_sweeps)
                        Q_dec = decode_e8_voronoi_f32_hip(pk_u8, inv_sc_f32, M, N)
                    elif codec2b == "e8p12":
                        Q_rot, pk_u8 = gptq_e8p12_pack_2bit_hip(W_rot, U, c_scale, H_rot=H_damped, cd_sweeps=cd_sweeps)
                        Q_dec = decode_e8p12_2bit_f32_hip(pk_u8, inv_sc_f32, M, N)
                    elif codec2b == "e8p":
                        Q_rot, pk_u8 = gptq_e8p_pack_2bit_hip(W_rot, U, c_scale, H_rot=H_damped, cd_sweeps=cd_sweeps)
                        Q_dec = decode_e8p_2bit_f32_hip(pk_u8, inv_sc_f32, M, N)
                    else:
                        Q_rot, pk_u8 = gptq_e8_voronoi_pack_2bit_hip(W_rot, U, c_scale, H_rot=H_damped, cd_sweeps=cd_sweeps)
                        Q_dec = decode_e8_voronoi_2bit_f32_hip(pk_u8, inv_sc_f32, M, N)
                    del H_damped

                    rt_err = float((Q_rot - Q_dec).abs().max().item())
                    if rt_err > max_rt_err:
                        max_rt_err = rt_err

                    blk_zero = (pk_u8 == 0).all(dim=-1)
                    zero_blks += int(blk_zero.sum().item())
                    total_blks += int(blk_zero.numel())

                    W_hat = Q_M.T @ Q_rot @ Q_N
                    dW = W_hat - W_orig
                    y_sq = float((W_orig @ H * W_orig).sum().item())
                    e_sq = float((dW @ H * dW).sum().item())
                    rel_errs.append(math.sqrt(max(0.0, e_sq) / max(1e-12, y_sq)))

                    _get_proj(lyr, pk).weight.data.copy_(W_hat.to(torch.bfloat16))
                    del W_orig, H, W_rot, U, Q_rot, Q_dec, pk_u8, W_hat, dW

            pack_sec = time.perf_counter() - tp0
        ppl = _eval_wt2_ppl(model, eval_chunks, device, batch_size=batch_size)
        rec = {
            "c_opt": c_opt,
            "wt2_ppl": round(ppl, 4),
            "delta_ppl_vs_bf16": round(ppl - bf16_ppl, 4),
            "mean_rel_err_pct": round(100.0 * sum(rel_errs) / len(rel_errs), 3),
            "max_rel_err_pct": round(100.0 * max(rel_errs), 3),
            "max_roundtrip_err": float(max_rt_err),
            "zero_code_block_pct": round(100.0 * zero_blks / max(1, total_blks), 4),
            "pack_sec": round(pack_sec, 2),
        }
        rec.update(heal_info)
        results[mode_name] = rec
        print(
            f"  -> {mode_name}: PPL={rec['wt2_ppl']:.4f} (dPPL={rec['delta_ppl_vs_bf16']:+.4f}) "
            f"| mean_err={rec['mean_rel_err_pct']:.3f}% | zero_blk={rec['zero_code_block_pct']:.4f}% "
            f"| rt_err={rec['max_roundtrip_err']:.2e} | {rec['pack_sec']:.1f}s",
            flush=True,
        )

    del rht_f32, grams_cpu, orig_weights_cpu, orig_norms_cpu, model
    gc.collect()
    torch.cuda.empty_cache()
    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return results


@torch.no_grad()
def run_moe_layer_suite(
    qwen4_dir: Path,
    wt2_train: Path,
    device: torch.device,
    layer_idx: int = 0,
    calib_seqs: int = 64,
    calib_len: int = 256,
    batch_size: int = 4,
    cd_sweeps: int = 2,
    opt_scales: bool = False,
    group_size: int = 0,
    scale_format: str = "fp16",
    diverse_calib: bool = False,
    codec2b: str = "voronoi",
    qtip_bits: str = "none",
) -> dict:
    t0 = time.perf_counter()
    print(f"[moe_layer] Loading Qwen4-35B-A3B-FP8 Layer {layer_idx} ...", flush=True)
    os.environ["OCTAQUANTA_CALIB_PARQUET"] = str(wt2_train)

    cfg_dict = json.loads((qwen4_dir / "config.json").read_text(encoding="utf-8"))
    tc_dict = cfg_dict.get("text_config", cfg_dict)
    text_config = Qwen4MoeTextConfig.from_dict(tc_dict)
    text_config._attn_implementation = "sdpa"
    fp8_block_size = _detect_fp8_block_size(cfg_dict)

    tokenizer = AutoTokenizer.from_pretrained(str(qwen4_dir), trust_remote_code=False)
    if diverse_calib:
        calib_ids = build_diverse_calib_ids(tokenizer, n_seqs=calib_seqs, seq_len=calib_len, extra_parquets=[wt2_train])
    else:
        calib_ids = build_calib_token_ids(tokenizer, n_seqs=calib_seqs, seq_len=calib_len, calib_parquet=wt2_train)

    with SafetensorsShardReader(qwen4_dir) as reader:
        emb_bf = reader.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
        H_cur = F.embedding(calib_ids, emb_bf).repeat(1, 1, text_config.hc_count).contiguous()
        del emb_bf
        layer, _ = load_source_layer_to_gpu(reader, text_config, layer_idx, device, fp8_block_size, qwen4_dir)
        reader.close()

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_config).to(device)
    pos_ids = torch.arange(calib_len, device=device).view(1, 1, -1).expand(3, 1, -1)
    cos_g, sin_g = rotary(
        torch.empty((1, calib_len, text_config.hidden_size), device=device, dtype=torch.bfloat16), pos_ids
    )
    del rotary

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
    for i in range(0, calib_ids.size(0), batch_size):
        hb = H_cur[i : i + batch_size].to(device, dtype=torch.bfloat16)
        idb = calib_ids[i : i + batch_size].to(device)
        pe = (cos_g.expand(hb.size(0), -1, -1), sin_g.expand(hb.size(0), -1, -1))
        _ = layer(hb, position_embeddings=pe, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=idb)
    del H_cur, cos_g, sin_g

    active_seen = int((exp_counts > 0).sum().item())
    cold_lt32 = int((exp_counts < 32).sum().item())
    print(
        f"[moe_layer] Layer {layer_idx} routed stats: active={active_seen}/{E}, cold(<32)={cold_lt32}/{E}, "
        f"min/med/max count={int(exp_counts.min())}/{int(exp_counts.median())}/{int(exp_counts.max())}",
        flush=True,
    )

    rht_f32 = {
        H_dim: make_rht_matrix(H_dim, seed=DEFAULT_RHT_SEEDS[H_dim], device=device, dtype=torch.float32),
        I_dim: make_rht_matrix(I_dim, seed=DEFAULT_RHT_SEEDS[I_dim], device=device, dtype=torch.float32),
    }
    Q_H, Q_I = rht_f32[H_dim], rht_f32[I_dim]
    eye_I = torch.eye(I_dim, device=device, dtype=torch.float32)
    H_gu_fb = H_mlp_global * (1.0 / max(1.0, float(H_mlp_global.diag().mean().item())))

    rel3_list: List[float] = []
    rel2_list: List[float] = []
    e3_ysq = np.zeros(E, dtype=np.float64)
    e3_esq = np.zeros(E, dtype=np.float64)
    e2_esq = np.zeros(E, dtype=np.float64)
    qtip_list = ([2.0, 2.5, 3.0] if qtip_bits == "all" else [float(qtip_bits)]) if qtip_bits != "none" else []
    qt_rel = {qb: [] for qb in qtip_list}
    qt_esq = {qb: np.zeros(E, dtype=np.float64) for qb in qtip_list}
    qt_rt = {qb: 0.0 for qb in qtip_list}
    z3, tot3 = 0, 0
    z2, tot2 = 0, 0
    max_rt3, max_rt2 = 0.0, 0.0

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

        projs = [
            (layer.mlp.experts.gate_up_proj[ei, :I_dim].float(), H_gu, H_gu_rot, U_gu, H_dim, I_dim),
            (layer.mlp.experts.gate_up_proj[ei, I_dim:].float(), H_gu, H_gu_rot, U_gu, H_dim, I_dim),
            (layer.mlp.experts.down_proj[ei].float(), H_dn, H_dn_rot, U_dn, I_dim, H_dim),
        ]
        for W_orig, H_mat, H_rot_mat, U_mat, in_d, out_d in projs:
            Q_M, Q_N = rht_f32[out_d], rht_f32[in_d]
            W_rot = Q_M @ W_orig @ Q_N.T
            row_std = W_rot.std(dim=1, keepdim=True).clamp(min=1e-8)
            y_sq = float((W_orig @ H_mat * W_orig).sum().item())
            e3_ysq[ei] += y_sq

            # 3-bit
            if opt_scales:
                Q_r3, pk3, inv3 = pack_e8_voronoi_opt_hip(
                    W_rot, U_mat, H_rot_mat, bits=3, group_size=group_size,
                    cd_sweeps=cd_sweeps, scale_format=scale_format,
                )
                Qd3 = decode_e8_voronoi_f32_hip(pk3, inv3, out_d, in_d)
            else:
                cs3 = 1.60 / row_std
                Q_r3, pk3 = gptq_e8_voronoi_pack_hip(W_rot, U_mat, cs3, H_rot=H_rot_mat, cd_sweeps=cd_sweeps)
                Qd3 = decode_e8_voronoi_f32_hip(pk3, (1.0 / cs3).squeeze(1).contiguous(), out_d, in_d)
            max_rt3 = max(max_rt3, float((Q_r3 - Qd3).abs().max().item()))
            bz3 = (pk3 == 0).all(dim=-1)
            z3 += int(bz3.sum().item())
            tot3 += int(bz3.numel())
            dW3 = (Q_M.T @ Q_r3 @ Q_N) - W_orig
            es3 = float((dW3 @ H_mat * dW3).sum().item())
            e3_esq[ei] += es3
            rel3_list.append(math.sqrt(max(0.0, es3) / max(1e-12, y_sq)))

            # 2-bit
            if opt_scales:
                if codec2b == "e8p12":
                    Q_r2, pk2, inv2 = pack_e8p12_2bit_opt_hip(
                        W_rot, U_mat, H_rot_mat, group_size=group_size,
                        cd_sweeps=cd_sweeps, scale_format=scale_format,
                    )
                    Qd2 = decode_e8p12_2bit_f32_hip(pk2, inv2, out_d, in_d)
                elif codec2b == "e8p":
                    Q_r2, pk2, inv2 = pack_e8p_2bit_opt_hip(
                        W_rot, U_mat, H_rot_mat, group_size=group_size,
                        cd_sweeps=cd_sweeps, scale_format=scale_format,
                    )
                    Qd2 = decode_e8p_2bit_f32_hip(pk2, inv2, out_d, in_d)
                else:
                    Q_r2, pk2, inv2 = pack_e8_voronoi_opt_hip(
                        W_rot, U_mat, H_rot_mat, bits=2, group_size=group_size,
                        cd_sweeps=cd_sweeps, scale_format=scale_format,
                    )
                    Qd2 = decode_e8_voronoi_2bit_f32_hip(pk2, inv2, out_d, in_d)
            elif codec2b == "e8p12":
                cs2 = 4.20 / row_std
                Q_r2, pk2 = gptq_e8p12_pack_2bit_hip(W_rot, U_mat, cs2, H_rot=H_rot_mat, cd_sweeps=cd_sweeps)
                Qd2 = decode_e8p12_2bit_f32_hip(pk2, (1.0 / cs2).squeeze(1).contiguous(), out_d, in_d)
            elif codec2b == "e8p":
                cs2 = 1.60 / row_std
                Q_r2, pk2 = gptq_e8p_pack_2bit_hip(W_rot, U_mat, cs2, H_rot=H_rot_mat, cd_sweeps=cd_sweeps)
                Qd2 = decode_e8p_2bit_f32_hip(pk2, (1.0 / cs2).squeeze(1).contiguous(), out_d, in_d)
            else:
                cs2 = 1.00 / row_std
                Q_r2, pk2 = gptq_e8_voronoi_pack_2bit_hip(W_rot, U_mat, cs2, H_rot=H_rot_mat, cd_sweeps=cd_sweeps)
                Qd2 = decode_e8_voronoi_2bit_f32_hip(pk2, (1.0 / cs2).squeeze(1).contiguous(), out_d, in_d)
            max_rt2 = max(max_rt2, float((Q_r2 - Qd2).abs().max().item()))
            bz2 = (pk2 == 0).all(dim=-1)
            z2 += int(bz2.sum().item())
            tot2 += int(bz2.numel())
            dW2 = (Q_M.T @ Q_r2 @ Q_N) - W_orig
            es2 = float((dW2 @ H_mat * dW2).sum().item())
            e2_esq[ei] += es2
            rel2_list.append(math.sqrt(max(0.0, es2) / max(1e-12, y_sq)))

            for qb in qtip_list:
                Q_rq, pkq, invq = pack_qtip_opt_hip(
                    W_rot, U_mat, H_rot_mat, bits=qb, group_size=group_size,
                    cd_sweeps=cd_sweeps, scale_format=scale_format,
                )
                Qdq = decode_qtip_f32_hip(pkq, invq, out_d, in_d, bits=qb)
                qt_rt[qb] = max(qt_rt[qb], float((Q_rq - Qdq).abs().max().item()))
                dWq = (Q_M.T @ Q_rq @ Q_N) - W_orig
                esq = float((dWq @ H_mat * dWq).sum().item())
                qt_esq[qb][ei] += esq
                qt_rel[qb].append(math.sqrt(max(0.0, esq) / max(1e-12, y_sq)))
                del Q_rq, Qdq, pkq, dWq

            del W_rot, Q_r3, Qd3, pk3, dW3, Q_r2, Qd2, pk2, dW2
        del H_gu_rot, H_dn_rot, U_gu, U_dn

    counts_np = exp_counts.numpy().astype(np.float64)
    w_tot_y = float(np.sum(counts_np * e3_ysq))
    w_rel3 = math.sqrt(max(0.0, float(np.sum(counts_np * e3_esq))) / max(1e-12, w_tot_y))
    w_rel2 = math.sqrt(max(0.0, float(np.sum(counts_np * e2_esq))) / max(1e-12, w_tot_y))

    n_hot = int(round(0.30 * E))
    hot_idx = torch.argsort(exp_counts, descending=True)[:n_hot].numpy()
    is_hot = np.zeros(E, dtype=bool)
    is_hot[hot_idx] = True
    mix_esq = np.where(is_hot, e3_esq, e2_esq)
    w_rel_mix = math.sqrt(max(0.0, float(np.sum(counts_np * mix_esq))) / max(1e-12, w_tot_y))

    # Byte accounting for 3 matrices per expert ([I, H], [I, H], [H, I]) including selected scale header format
    n_blocks_per_exp = (3 * H_dim * I_dim) // 8
    n_weights_per_exp = 3 * H_dim * I_dim
    if opt_scales and scale_format == "strata_u8":
        scale_bytes_per_exp = (n_weights_per_exp // 256) * 6
    elif opt_scales:
        scale_bytes_per_exp = (n_weights_per_exp // group_size) * 2
    else:
        scale_bytes_per_exp = (2 * I_dim + H_dim) * 2
    bytes_3b = E * (n_blocks_per_exp * 3 + scale_bytes_per_exp)
    bytes_2b = E * (n_blocks_per_exp * 2 + scale_bytes_per_exp)
    bytes_mix = n_hot * (n_blocks_per_exp * 3 + scale_bytes_per_exp) + (E - n_hot) * (
        n_blocks_per_exp * 2 + scale_bytes_per_exp
    )

    out = {
        "qwen4_dir": str(qwen4_dir),
        "layer_idx": layer_idx,
        "num_experts": E,
        "active_experts_seen": active_seen,
        "cold_experts_lt32": cold_lt32,
        "counts_min_med_max": [int(exp_counts.min()), int(exp_counts.median()), int(exp_counts.max())],
        "exp_3b": {
            "c_opt": 1.60,
            "mean_rel_err_pct": round(100.0 * float(np.mean(rel3_list)), 3),
            "p95_rel_err_pct": round(100.0 * float(np.percentile(rel3_list, 95)), 3),
            "max_rel_err_pct": round(100.0 * float(np.max(rel3_list)), 3),
            "routing_weighted_rel_err_pct": round(100.0 * w_rel3, 3),
            "zero_code_block_pct": round(100.0 * z3 / max(1, tot3), 4),
            "max_roundtrip_err": float(max_rt3),
            "total_bytes": int(bytes_3b),
        },
        "exp_2b": {
            "codec": codec2b,
            "c_opt": 4.20 if codec2b == "e8p12" else (1.60 if codec2b == "e8p" else 1.00),
            "mean_rel_err_pct": round(100.0 * float(np.mean(rel2_list)), 3),
            "p95_rel_err_pct": round(100.0 * float(np.percentile(rel2_list, 95)), 3),
            "max_rel_err_pct": round(100.0 * float(np.max(rel2_list)), 3),
            "routing_weighted_rel_err_pct": round(100.0 * w_rel2, 3),
            "zero_code_block_pct": round(100.0 * z2 / max(1, tot2), 4),
            "max_roundtrip_err": float(max_rt2),
            "total_bytes": int(bytes_2b),
        },
        "v3c_mixed_30_70_baseline": {
            "n_hot_3b": n_hot,
            "n_cold_2b": E - n_hot,
            "routing_weighted_rel_err_pct": round(100.0 * w_rel_mix, 3),
            "total_bytes": int(bytes_mix),
        },
        "qtip_experts": {
            f"{qb:.1f}b": {
                "mean_rel_err_pct": round(100.0 * float(np.mean(qt_rel[qb])), 3),
                "p95_rel_err_pct": round(100.0 * float(np.percentile(qt_rel[qb], 95)), 3),
                "routing_weighted_rel_err_pct": round(
                    100.0 * math.sqrt(max(0.0, float(np.sum(counts_np * qt_esq[qb]))) / max(1e-12, w_tot_y)), 3
                ),
                "max_roundtrip_err": float(qt_rt[qb]),
                "bytes_per_sb256": int((128 * ({2.0: 4, 2.5: 5, 3.0: 6}[qb])) // 8 + 6),
                "layer_total_bytes": int(E * ((3 * H_dim * I_dim) // 256) * (((128 * ({2.0: 4, 2.5: 5, 3.0: 6}[qb])) // 8) + 6)),
            }
            for qb in qtip_list
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    del layer, rht_f32, H_mlp_global, H_exp_gu, H_exp_dn
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"  -> exp_3b: mean={out['exp_3b']['mean_rel_err_pct']:.3f}% w_rel={out['exp_3b']['routing_weighted_rel_err_pct']:.3f}% "
        f"zero={out['exp_3b']['zero_code_block_pct']:.4f}% rt={out['exp_3b']['max_roundtrip_err']:.2e}",
        flush=True,
    )
    print(
        f"  -> exp_2b: mean={out['exp_2b']['mean_rel_err_pct']:.3f}% w_rel={out['exp_2b']['routing_weighted_rel_err_pct']:.3f}% "
        f"zero={out['exp_2b']['zero_code_block_pct']:.4f}% rt={out['exp_2b']['max_roundtrip_err']:.2e}",
        flush=True,
    )
    print(
        f"  -> v3c_30_70: w_rel={out['v3c_mixed_30_70_baseline']['routing_weighted_rel_err_pct']:.3f}% "
        f"({out['v3c_mixed_30_70_baseline']['total_bytes']/1e6:.1f} MB)",
        flush=True,
    )
    for kq, vq in out["qtip_experts"].items():
        print(
            f"  -> qtip_{kq}: mean={vq['mean_rel_err_pct']:.3f}% w_rel={vq['routing_weighted_rel_err_pct']:.3f}% "
            f"rt={vq['max_roundtrip_err']:.2e} ({vq['layer_total_bytes']/1e6:.1f} MB/layer, {vq['bytes_per_sb256']} B/sb)",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="OctaQuanta ODCE8 A/B algorithmic audit harness")
    ap.add_argument("--suite", choices=["qwen3", "moe_layer", "all"], default="all")
    ap.add_argument("--out", default="audits/t002_baseline.json")
    ap.add_argument("--qwen3-dir", default=str(DEFAULT_QWEN3_DIR))
    ap.add_argument("--qwen4-dir", default=str(DEFAULT_QWEN4_DIR))
    ap.add_argument("--wt2-train", default=str(DEFAULT_WT2_TRAIN))
    ap.add_argument("--wt2-test", default=str(DEFAULT_WT2_TEST))
    ap.add_argument("--cd-sweeps", type=int, default=2)
    ap.add_argument("--opt-scales", action="store_true")
    ap.add_argument("--group-size", type=int, default=0)
    ap.add_argument("--scale-format", choices=["fp16", "bf16", "strata_u8", "f32"], default="fp16")
    ap.add_argument("--closed-loop", action="store_true")
    ap.add_argument("--qep-alpha", type=float, default=0.0)
    ap.add_argument("--smooth-alpha", type=float, default=0.0)
    ap.add_argument("--opt-rht-signs", action="store_true")
    ap.add_argument("--calib-seqs", type=int, default=64)
    ap.add_argument("--diverse-calib", action="store_true")
    ap.add_argument("--heal-steps", type=int, default=0)
    ap.add_argument("--codec2b", choices=["voronoi", "e8p", "e8p12"], default="voronoi")
    ap.add_argument("--only-2bit", action="store_true")
    ap.add_argument("--qtip-bits", choices=["none", "2.0", "2.5", "3.0", "all"], default="none")
    args = ap.parse_args()

    cap = enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.84, 0)
    print(
        f"[audit] RAM cap: {cap} | device={torch.cuda.get_device_name(0)} | "
        f"cd_sweeps={args.cd_sweeps} opt_scales={args.opt_scales} group_size={args.group_size} scale_format={args.scale_format} "
        f"closed_loop={args.closed_loop} qep={args.qep_alpha} smooth={args.smooth_alpha} opt_rht={args.opt_rht_signs} "
        f"heal_steps={args.heal_steps} calib_seqs={args.calib_seqs} diverse={args.diverse_calib}",
        flush=True,
    )

    report = {
        "suite": args.suite,
        "cd_sweeps": args.cd_sweeps,
        "opt_scales": bool(args.opt_scales),
        "group_size": int(args.group_size),
        "scale_format": args.scale_format,
        "closed_loop": bool(args.closed_loop),
        "qep_alpha": float(args.qep_alpha),
        "smooth_alpha": float(args.smooth_alpha),
        "opt_rht_signs": bool(args.opt_rht_signs),
        "heal_steps": int(args.heal_steps),
        "codec2b": args.codec2b,
        "only_2bit": bool(args.only_2bit),
        "qtip_bits": args.qtip_bits,
        "calib_seqs": int(args.calib_seqs),
        "diverse_calib": bool(args.diverse_calib),
        "device": torch.cuda.get_device_name(0),
        "ram_start": get_ram_usage_gb(),
    }
    if args.suite in ("qwen3", "all"):
        report["qwen3"] = run_qwen3_suite(
            Path(args.qwen3_dir), Path(args.wt2_train), Path(args.wt2_test), device,
            calib_seqs=args.calib_seqs,
            cd_sweeps=args.cd_sweeps, opt_scales=args.opt_scales,
            group_size=args.group_size, scale_format=args.scale_format,
            closed_loop=args.closed_loop, qep_alpha=args.qep_alpha,
            smooth_alpha=args.smooth_alpha, opt_rht_signs=args.opt_rht_signs,
            heal_steps=args.heal_steps,
            codec2b=args.codec2b,
            only_2bit=args.only_2bit,
            qtip_bits=args.qtip_bits,
        )
    if args.suite in ("moe_layer", "all"):
        report["moe_layer"] = run_moe_layer_suite(
            Path(args.qwen4_dir), Path(args.wt2_train), device,
            calib_seqs=args.calib_seqs,
            cd_sweeps=args.cd_sweeps, opt_scales=args.opt_scales,
            group_size=args.group_size, scale_format=args.scale_format,
            diverse_calib=args.diverse_calib,
            codec2b=args.codec2b,
            qtip_bits=args.qtip_bits,
        )
    report["ram_end"] = get_ram_usage_gb()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[audit] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
