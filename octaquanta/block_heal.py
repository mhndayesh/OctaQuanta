"""
block_heal.py
=============
Tier 1.5: Blockwise Post-Quantization Continuous Healing for OctaQuanta (ODCE8).

Optimizes ONLY continuous parameters already present in GGUF & `.strata v1.1`:
  - Per-group quantization scales (`inv_scale`) via Straight-Through Estimator
    (STE) rounded to the exact target hardware precision (`fp16` / `strata_u8`).
  - Layer RMSNorm weights (`input_layernorm`, `post_attention_layernorm`,
    `q_norm`, `k_norm`).

Discrete E8 Voronoi codes stay 100% frozen -> zero format change, zero extra bytes!
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from .e8_fused_hip import quantize_strata_subscales_f32


def _round_scales_hw(s: torch.Tensor, scale_format: str) -> torch.Tensor:
    s_pos = s.clamp(min=1e-7)
    if scale_format == "fp16":
        return s_pos.to(torch.float16).float()
    if scale_format == "bf16":
        return s_pos.to(torch.bfloat16).float()
    if scale_format == "strata_u8":
        eff, _, _ = quantize_strata_subscales_f32(s_pos)
        return eff
    if scale_format == "f32":
        return s_pos
    raise ValueError(f"Unsupported scale_format={scale_format!r}")


def _ste_round_scales(s: torch.Tensor, scale_format: str) -> torch.Tensor:
    s_pos = s.clamp(min=1e-7)
    with torch.no_grad():
        s_q = _round_scales_hw(s_pos, scale_format)
    return s_pos + (s_q - s_pos).detach()


def _rms_w(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (w.size(0),), w.to(x.dtype), eps)


def _forward_qwen3_block_e8(
    h_in: torch.Tensor,
    P_rot_bf: Dict[str, torch.Tensor],
    inv_scales_eff: Dict[str, torch.Tensor],
    rht_bf: Dict[int, torch.Tensor],
    in_ln_w: torch.Tensor,
    post_ln_w: torch.Tensor,
    q_ln_w: torch.Tensor,
    k_ln_w: torch.Tensor,
    cos_g: torch.Tensor,
    sin_g: torch.Tensor,
    n_q: int,
    n_kv: int,
    hd: int,
    eps: float,
) -> torch.Tensor:
    B, S, d = h_in.shape

    def _proj_from_xrot(x_rot: torch.Tensor, pk: str) -> torch.Tensor:
        P_b = P_rot_bf[pk]
        sc = inv_scales_eff[pk]
        M, N = P_b.shape
        n_grp = sc.size(1)
        gs = N // n_grp
        W_rot_q = P_b * sc.repeat_interleave(gs, dim=1).to(torch.bfloat16)
        y_rot = F.linear(x_rot, W_rot_q)
        return y_rot @ rht_bf[M]

    # Attention
    hn = _rms_w(h_in, in_ln_w, eps)
    x_attn_rot = hn @ rht_bf[d].T
    q = _rms_w(_proj_from_xrot(x_attn_rot, "self_attn.q_proj").view(B, S, n_q, hd), q_ln_w, eps).transpose(1, 2)
    k = _rms_w(_proj_from_xrot(x_attn_rot, "self_attn.k_proj").view(B, S, n_kv, hd), k_ln_w, eps).transpose(1, 2)
    v = _proj_from_xrot(x_attn_rot, "self_attn.v_proj").view(B, S, n_kv, hd).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos_g, sin_g)
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True, enable_gqa=True)
    a = a.transpose(1, 2).contiguous().view(B, S, n_q * hd)
    o_rot = a @ rht_bf[n_q * hd].T
    h = h_in + _proj_from_xrot(o_rot, "self_attn.o_proj")

    # MLP
    hn2 = _rms_w(h, post_ln_w, eps)
    x_mlp_rot = hn2 @ rht_bf[d].T
    g = _proj_from_xrot(x_mlp_rot, "mlp.gate_proj")
    u = _proj_from_xrot(x_mlp_rot, "mlp.up_proj")
    act = F.silu(g) * u
    d_ff = act.size(-1)
    act_rot = act @ rht_bf[d_ff].T
    return h + _proj_from_xrot(act_rot, "mlp.down_proj")


def heal_qwen3_block(
    lyr,
    cfg,
    P_rot_dict: Dict[str, torch.Tensor],
    inv_scales_init: Dict[str, torch.Tensor],
    rht_bf16: Dict[int, torch.Tensor],
    X_q_cpu: torch.Tensor,
    Y_fp_cpu: torch.Tensor,
    cos_g: torch.Tensor,
    sin_g: torch.Tensor,
    device: torch.device,
    scale_format: str = "strata_u8",
    steps: int = 32,
    batch_size: int = 4,
    lr_scale: float = 2e-3,
    lr_norm: float = 1e-3,
    l2_reg: float = 1e-4,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], dict]:
    """Heal continuous scales & RMSNorm weights of a single Qwen3 block against FP teacher output.

    Strictly reverts to initial hardware-rounded parameters if full-pass MSE does not decrease.
    """
    n_seq = X_q_cpu.size(0)
    n_q = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hd = cfg.head_dim
    eps = cfg.rms_norm_eps

    proj_keys = list(P_rot_dict.keys())
    P_bf = {pk: P_rot_dict[pk].to(device=device, dtype=torch.bfloat16).detach() for pk in proj_keys}
    s_init = {pk: inv_scales_init[pk].to(device=device, dtype=torch.float32).detach() for pk in proj_keys}
    if s_init[proj_keys[0]].ndim == 1:
        s_init = {pk: v.unsqueeze(1) for pk, v in s_init.items()}

    # Continuous learnable deltas initialized to 0
    delta_s = {pk: torch.zeros_like(s_init[pk], requires_grad=True) for pk in proj_keys}
    in_ln_w = lyr.input_layernorm.weight.detach().to(device=device, dtype=torch.float32).clone().requires_grad_(True)
    post_ln_w = lyr.post_attention_layernorm.weight.detach().to(device=device, dtype=torch.float32).clone().requires_grad_(True)
    q_ln_w = lyr.self_attn.q_norm.weight.detach().to(device=device, dtype=torch.float32).clone().requires_grad_(True)
    k_ln_w = lyr.self_attn.k_norm.weight.detach().to(device=device, dtype=torch.float32).clone().requires_grad_(True)

    @torch.no_grad()
    def _eval_full_mse(scales_cur: Dict[str, torch.Tensor], n_in, n_post, n_q_w, n_k_w) -> float:
        err_sum = 0.0
        ref_sum = 0.0
        for i in range(0, n_seq, batch_size):
            xb = X_q_cpu[i : i + batch_size].to(device=device, dtype=torch.bfloat16)
            yb = Y_fp_cpu[i : i + batch_size].to(device=device, dtype=torch.float32)
            out = _forward_qwen3_block_e8(
                xb, P_bf, scales_cur, rht_bf16, n_in, n_post, n_q_w, n_k_w,
                cos_g, sin_g, n_q, n_kv, hd, eps,
            ).float()
            err_sum += float((out - yb).pow(2).sum().item())
            ref_sum += float(yb.pow(2).sum().item())
        return err_sum / max(ref_sum, 1e-12)

    s_pre_hw = {pk: _round_scales_hw(s_init[pk], scale_format) for pk in proj_keys}
    mse_before = _eval_full_mse(s_pre_hw, in_ln_w.detach(), post_ln_w.detach(), q_ln_w.detach(), k_ln_w.detach())

    opt = torch.optim.Adam(
        [
            {"params": list(delta_s.values()), "lr": float(lr_scale)},
            {"params": [in_ln_w, post_ln_w, q_ln_w, k_ln_w], "lr": float(lr_norm)},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)))

    with torch.enable_grad():
        n_batches = max(1, (n_seq + batch_size - 1) // batch_size)
        for step in range(int(steps)):
            bi = (step % n_batches) * batch_size
            xb = X_q_cpu[bi : bi + batch_size].to(device=device, dtype=torch.bfloat16)
            yb = Y_fp_cpu[bi : bi + batch_size].to(device=device, dtype=torch.float32)

            s_eff = {pk: _ste_round_scales(s_init[pk] * (1.0 + delta_s[pk]), scale_format) for pk in proj_keys}
            out = _forward_qwen3_block_e8(
                xb, P_bf, s_eff, rht_bf16, in_ln_w, post_ln_w, q_ln_w, k_ln_w,
                cos_g, sin_g, n_q, n_kv, hd, eps,
            ).float()
            mse = (out - yb).pow(2).mean() / yb.pow(2).mean().clamp(min=1e-8)
            reg = sum(d.pow(2).mean() for d in delta_s.values()) * (float(l2_reg) / len(proj_keys))
            loss = mse + reg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(delta_s.values()) + [in_ln_w, post_ln_w, q_ln_w, k_ln_w], 1.0)
            opt.step()
            sched.step()

    with torch.no_grad():
        s_post_hw = {pk: _round_scales_hw(s_init[pk] * (1.0 + delta_s[pk]), scale_format).contiguous() for pk in proj_keys}
        mse_after = _eval_full_mse(s_post_hw, in_ln_w.detach(), post_ln_w.detach(), q_ln_w.detach(), k_ln_w.detach())

        if math.isfinite(mse_after) and mse_after < mse_before:
            accepted = True
            healed_scales = s_post_hw
            healed_norms = {
                "in_ln": in_ln_w.detach().to(torch.bfloat16).contiguous(),
                "post_ln": post_ln_w.detach().to(torch.bfloat16).contiguous(),
                "q_ln": q_ln_w.detach().to(torch.bfloat16).contiguous(),
                "k_ln": k_ln_w.detach().to(torch.bfloat16).contiguous(),
            }
            mse_final = mse_after
        else:
            accepted = False
            healed_scales = s_pre_hw
            healed_norms = {
                "in_ln": lyr.input_layernorm.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous(),
                "post_ln": lyr.post_attention_layernorm.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous(),
                "q_ln": lyr.self_attn.q_norm.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous(),
                "k_ln": lyr.self_attn.k_norm.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous(),
            }
            mse_final = mse_before

    return healed_scales, healed_norms, {
        "accepted": accepted,
        "mse_before": mse_before,
        "mse_after": mse_final,
        "rel_drop_pct": round(100.0 * (mse_before - mse_final) / max(mse_before, 1e-12), 3),
    }
