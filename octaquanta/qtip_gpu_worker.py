"""
qtip_gpu_worker.py
==================
Shared single-expert packer (`pack_single_expert`) plus isolated single-GPU
worker process (physical GPU 1 via `HIP_VISIBLE_DEVICES=1` / `CUDA_VISIBLE_DEVICES=1`)
for lossless 2-GPU parallel expert packing inside `build_qwen4_strata_v2.py`.

Zero multi-threaded 2-GPU in one process, zero P2P copies, strictly WDDM-safe
(VRAM capped at 80% on display GPU 1, ~2.5 GiB typical usage).
"""

from __future__ import annotations

import gc
import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .calib_utils import compute_qep_target
from .convert_qwen4_35b_to_odc_e8 import _prep_hessian_rot
from .e8p_hip import pack_e8p12_2bit_opt_hip, quantize_e8p_strata_subscales_f32
from .odc_e8_runtime import DEFAULT_RHT_SEEDS, make_rht_matrix
from .qtip_hip import build_qtip_gauss_lut_i8, pack_qtip_opt_hip, quantize_qtip_strata_subscales_f32
from .ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap
from .s4k_hip import pack_s4k_opt_hip, quantize_s4k_strata_subscales_f32

CODEC_SPECS = {
    "e8p12": {"code_id": 11, "bits": 2.0, "pb": 64, "sb_bytes": 70},
    "qtip25": {"code_id": 12, "bits": 2.5, "pb": 80, "sb_bytes": 86},
    "qtip30": {"code_id": 13, "bits": 3.0, "pb": 96, "sb_bytes": 102},
    "s4k": {"code_id": 4, "bits": 4.0, "pb": 128, "sb_bytes": 134},
}


def pack_strata_sb_bytes(pk_u8: torch.Tensor, inv_eff: torch.Tensor, codec: str) -> bytes:
    spec = CODEC_SPECS[codec]
    if codec == "e8p12" and pk_u8.ndim == 3 and pk_u8.shape[2] == 2 and pk_u8.shape[1] % 32 == 0:
        pk_u8 = pk_u8.contiguous().reshape(pk_u8.shape[0], pk_u8.shape[1] // 32, 64)
    M, n_sb, pb = pk_u8.shape
    assert pb == spec["pb"]
    if codec == "e8p12":
        _, D_f16, u8 = quantize_e8p_strata_subscales_f32(inv_eff)
    elif codec == "s4k":
        _, D_f16, u8 = quantize_s4k_strata_subscales_f32(inv_eff)
    else:
        _, _, sc_i8 = build_qtip_gauss_lut_i8()
        _, D_f16, u8 = quantize_qtip_strata_subscales_f32(inv_eff, sc_i8)
    d_np = D_f16.cpu().numpy().astype(np.float16)
    d_b = np.ascontiguousarray(d_np).view(np.uint8).reshape(M, n_sb, 2)
    u_b = u8.cpu().numpy().astype(np.uint8).reshape(M, n_sb, 4)
    p_b = pk_u8.cpu().numpy().astype(np.uint8).reshape(M, n_sb, pb)
    out = np.empty((M, n_sb, 6 + pb), dtype=np.uint8)
    out[..., :2] = d_b
    out[..., 2:6] = u_b
    out[..., 6:] = p_b
    return out.tobytes()


@torch.no_grad()
def pack_single_expert(
    x_sel: Optional[torch.Tensor],
    w_sel: Optional[torch.Tensor],
    cnt: int,
    H_mlp_global: torch.Tensor,
    H_gu_fb: torch.Tensor,
    w_g: torch.Tensor,
    w_u: torch.Tensor,
    w_d: torch.Tensor,
    Q_D: torch.Tensor,
    Q_I: torch.Tensor,
    eye_I: torch.Tensor,
    gu_c: str,
    dn_c: str,
    *,
    cd_sweeps: int = 2,
    alt_rounds: int = 2,
    qep_alpha: float = 0.0,
    up_down_balance: float = 0.0,
    route_weight_hessian: bool = True,
) -> Dict[str, object]:
    """Shared bit-exact single-expert quantizer used identically by GPU 0, GPU 1, L0 audit, and MTP calibrator.

    Supports:
      - `route_weight_hessian`: weights Hessian rows by normalized MoE routing weights `w_sel`.
      - `up_down_balance`: algebra-preserving `W_dn/s @ (SiLU(g) * (s*u))` diagonal balancing prior to RHT.
      - `qep_alpha`: sequential `gate/up -> down` ridge-compensated QEP (when `cnt >= 64`).
      - `alt_rounds`: alternating `(scale refit <-> CD)` sweeps with final exact scale polish.
    """
    I_dim = w_g.shape[0]
    w_g_f = w_g.float()
    w_u_f = w_u.float()
    w_d_f = w_d.float()

    # Optional algebra-preserving up_proj <-> down_proj diagonal balancing (0 runtime cost)
    s_bal: Optional[torch.Tensor] = None
    if up_down_balance > 0.0:
        d_col = w_d_f.pow(2).sum(dim=0).sqrt().clamp(min=1e-8)
        u_row = w_u_f.pow(2).sum(dim=1).sqrt().clamp(min=1e-8)
        s_raw = (d_col / u_row).pow(float(up_down_balance))
        s_gm = s_raw.clamp(min=1e-8).log().mean().exp()
        s_bal = (s_raw / s_gm).clamp(min=0.25, max=4.0)
        w_u_bal = w_u_f * s_bal.unsqueeze(1)
        w_d_bal = w_d_f / s_bal.unsqueeze(0)
    else:
        w_u_bal = w_u_f
        w_d_bal = w_d_f

    # Prepare token routing weights (normalized so RMS=1 preserves Hessian damping scale)
    has_toks = cnt > 0 and x_sel is not None and x_sel.numel() > 0
    if has_toks:
        xf = x_sel.float()
        if route_weight_hessian and w_sel is not None and w_sel.numel() == xf.size(0):
            ws = w_sel.float().reshape(-1, 1).clamp(min=0.0)
            ws_rms = ws.pow(2).mean().clamp(min=1e-12).sqrt()
            wt_norm = ws / ws_rms
        else:
            ws = w_sel.float().reshape(-1, 1) if (w_sel is not None and w_sel.numel() == xf.size(0)) else None
            wt_norm = None
        xf_w = (xf * wt_norm) if wt_norm is not None else xf
        H_gu_loc = xf_w.T @ xf_w
        if cnt >= 32:
            H_gu = H_gu_loc + 0.05 * H_mlp_global
        else:
            H_gu = H_gu_loc + H_gu_fb * max(1.0, float(H_gu_loc.diag().mean().item()) * 0.25)
    else:
        xf = None
        ws = None
        wt_norm = None
        H_gu = H_gu_fb

    # 1. Quantize gate_proj + up_proj together in rotated space
    H_gu_rot, U_gu = _prep_hessian_rot(Q_D @ H_gu @ Q_D.T, damp_rel=0.01)
    w_gu_rot = torch.cat([Q_I @ w_g_f @ Q_D.T, Q_I @ w_u_bal @ Q_D.T], dim=0)
    gu_spec = CODEC_SPECS[gu_c]
    if gu_c == "e8p12":
        Q_gu_rot, pk_gu, inv_gu = pack_e8p12_2bit_opt_hip(
            w_gu_rot, U_gu, H_gu_rot, group_size=64, cd_sweeps=cd_sweeps, scale_format="strata_u8", alt_rounds=alt_rounds
        )
    elif gu_c == "s4k":
        Q_gu_rot, pk_gu, inv_gu = pack_s4k_opt_hip(
            w_gu_rot, U_gu, H_gu_rot, group_size=64, alt_rounds=alt_rounds
        )
    else:
        Q_gu_rot, pk_gu, inv_gu = pack_qtip_opt_hip(
            w_gu_rot, U_gu, H_gu_rot, bits=gu_spec["bits"], group_size=64, cd_sweeps=cd_sweeps,
            scale_format="strata_u8", alt_rounds=alt_rounds
        )

    w_g_hat = (Q_I.T @ Q_gu_rot[:I_dim]) @ Q_D
    w_u_hat_bal = (Q_I.T @ Q_gu_rot[I_dim:]) @ Q_D

    # 2. Build down_proj Hessian (and optional sequential gate/up -> down QEP target)
    w_d_target = w_d_bal
    A_fp = None
    A_q = None
    if has_toks and xf is not None:
        A_fp = F.silu(xf @ w_g_f.T) * (xf @ w_u_bal.T)
        if qep_alpha > 0.0 and cnt >= 64:
            A_q = F.silu(xf @ w_g_hat.T) * (xf @ w_u_hat_bal.T)
            Aq_w = (A_q * wt_norm) if wt_norm is not None else A_q
            Ad_w = ((A_fp - A_q) * wt_norm) if wt_norm is not None else (A_fp - A_q)
            H_dn_loc = Aq_w.T @ Aq_w
            C_diff = Ad_w.T @ Aq_w
            w_d_target = compute_qep_target(w_d_bal, H_dn_loc, C_diff, alpha_qep=qep_alpha, damp_rel=0.05, max_rel_shift=0.25)
            H_dn = H_dn_loc
        else:
            A_w = (A_fp * wt_norm) if wt_norm is not None else A_fp
            H_dn_loc = A_w.T @ A_w
            if cnt >= 32:
                H_dn = H_dn_loc
            else:
                dm = float(H_dn_loc.diag().mean().item())
                H_dn = H_dn_loc + eye_I * max(1e-3, dm * 0.25)
    else:
        H_dn = eye_I

    # 3. Quantize down_proj
    H_dn_rot, U_dn = _prep_hessian_rot(Q_I @ H_dn @ Q_I.T, damp_rel=0.01)
    w_dn_rot = Q_D @ w_d_target @ Q_I.T
    dn_spec = CODEC_SPECS[dn_c]
    if dn_c == "e8p12":
        Q_dn_rot, pk_dn, inv_dn = pack_e8p12_2bit_opt_hip(
            w_dn_rot, U_dn, H_dn_rot, group_size=64, cd_sweeps=cd_sweeps, scale_format="strata_u8", alt_rounds=alt_rounds
        )
    elif dn_c == "s4k":
        Q_dn_rot, pk_dn, inv_dn = pack_s4k_opt_hip(
            w_dn_rot, U_dn, H_dn_rot, group_size=64, alt_rounds=alt_rounds
        )
    else:
        Q_dn_rot, pk_dn, inv_dn = pack_qtip_opt_hip(
            w_dn_rot, U_dn, H_dn_rot, bits=dn_spec["bits"], group_size=64, cd_sweeps=cd_sweeps,
            scale_format="strata_u8", alt_rounds=alt_rounds
        )

    w_d_hat_bal = (Q_D.T @ Q_dn_rot) @ Q_I

    # Un-balance for closed-loop error measurement & next-layer propagation
    if s_bal is not None:
        w_u_hat_orig = w_u_hat_bal / s_bal.unsqueeze(1)
        w_d_hat_orig = w_d_hat_bal * s_bal.unsqueeze(0)
    else:
        w_u_hat_orig = w_u_hat_bal
        w_d_hat_orig = w_d_hat_bal

    # Per-matrix Hessian-weighted error metrics (legacy comparable) + true end-to-end MoE output error
    wt_cnt = float(max(1, cnt))
    rel_errs = []
    w_err_num = 0.0
    w_err_den = 0.0
    for orig_m, hat_m, H_m in ((w_g_f, w_g_hat, H_gu), (w_u_bal, w_u_hat_bal, H_gu), (w_d_bal, w_d_hat_bal, H_dn)):
        dW = hat_m - orig_m
        e_sq = float((dW @ H_m * dW).sum().item())
        y_sq = float((orig_m @ H_m * orig_m).sum().item())
        rel_errs.append(math.sqrt(max(0.0, e_sq) / max(1e-12, y_sq)))
        w_err_num += wt_cnt * max(0.0, e_sq)
        w_err_den += wt_cnt * max(1e-12, y_sq)

    moe_err_num = 0.0
    moe_err_den = 0.0
    if has_toks and xf is not None and A_fp is not None:
        if A_q is None:
            A_q = F.silu(xf @ w_g_hat.T) * (xf @ w_u_hat_bal.T)
        y_fp = A_fp @ w_d_bal.T
        y_q = A_q @ w_d_hat_bal.T
        if ws is not None:
            diff_y = (y_q - y_fp) * ws
            ref_y = y_fp * ws
        else:
            diff_y = y_q - y_fp
            ref_y = y_fp
        moe_err_num = float(diff_y.pow(2).sum().item())
        moe_err_den = float(ref_y.pow(2).sum().item())

    return {
        "Q_gu_rot": Q_gu_rot,
        "pk_gu": pk_gu,
        "inv_gu": inv_gu,
        "Q_dn_rot": Q_dn_rot,
        "pk_dn": pk_dn,
        "inv_dn": inv_dn,
        "w_g_hat": w_g_hat,
        "w_u_hat": w_u_hat_orig,
        "w_d_hat": w_d_hat_orig,
        "rel_errs": rel_errs,
        "w_err_num": w_err_num,
        "w_err_den": w_err_den,
        "moe_err_num": moe_err_num,
        "moe_err_den": moe_err_den,
    }


def _pack_strata_sb_bytes(pk_u8: torch.Tensor, inv_eff: torch.Tensor, codec: str) -> bytes:
    return pack_strata_sb_bytes(pk_u8, inv_eff, codec)


@torch.no_grad()
def _process_job(job_path: Path, out_slabs: Path, out_hat: Path, device: torch.device, Q_cache: dict) -> None:
    job = torch.load(job_path, map_location="cpu")
    codec = job["codec"]
    gu_codecs = job.get("gu_codecs")
    dn_codecs = job.get("dn_codecs")
    cd_sweeps = int(job["cd_sweeps"])
    alt_rounds = int(job.get("alt_rounds", 2))
    qep_alpha = float(job.get("qep_alpha", 0.0))
    up_down_balance = float(job.get("up_down_balance", 0.0))
    route_weight_hessian = bool(job.get("route_weight_hessian", True))
    e_start = int(job["e_start"])
    e_end = int(job["e_end"])
    n_local = e_end - e_start
    D = int(job["D"])
    I_dim = int(job["I_dim"])
    meta_out = []

    if (D, I_dim) not in Q_cache:
        Q_cache[(D, I_dim)] = (
            make_rht_matrix(D, seed=DEFAULT_RHT_SEEDS[D], device=device, dtype=torch.float32),
            make_rht_matrix(I_dim, seed=DEFAULT_RHT_SEEDS[I_dim], device=device, dtype=torch.float32),
            torch.eye(I_dim, device=device, dtype=torch.float32),
        )
    Q_D, Q_I, eye_I = Q_cache[(D, I_dim)]

    x_mlp = job["x_mlp"].to(device=device, dtype=torch.bfloat16)
    top_k_idx = job["top_k_idx"].to(device=device, dtype=torch.int32)
    top_k_wt = job["top_k_wt"].to(device=device, dtype=torch.float32) if "top_k_wt" in job and job["top_k_wt"] is not None else None
    H_mlp_global = job["H_mlp_global"].to(device=device, dtype=torch.float32)
    gate_up_cpu = job["gate_up_proj"]
    down_cpu = job["down_proj"]

    H_gu_fb = H_mlp_global * (1.0 / max(1.0, float(H_mlp_global.diag().mean().item())))
    sxd_bytes = np.ones(I_dim, dtype=np.float16).tobytes()

    gu_hat_out = torch.empty((n_local, 2 * I_dim, D), dtype=torch.bfloat16)
    dn_hat_out = torch.empty((n_local, D, I_dim), dtype=torch.bfloat16)
    rel_errs = []
    w_err_num = 0.0
    w_err_den = 0.0
    moe_err_num = 0.0
    moe_err_den = 0.0

    sl_tmp = out_slabs.with_suffix(".bin.tmp")
    with open(sl_tmp, "wb") as sf:
        for loc in range(n_local):
            ei = e_start + loc
            hit = top_k_idx == ei
            tok_idx, tk_pos = torch.where(hit)
            cnt = int(tok_idx.numel())

            w_gu_bf = gate_up_cpu[loc].to(device=device, dtype=torch.bfloat16)
            w_d_bf = down_cpu[loc].to(device=device, dtype=torch.bfloat16)
            x_sel = x_mlp[tok_idx] if cnt > 0 else None
            w_sel = top_k_wt[tok_idx, tk_pos] if (cnt > 0 and top_k_wt is not None) else None

            gu_c = gu_codecs[loc] if gu_codecs is not None else codec
            dn_c = dn_codecs[loc] if dn_codecs is not None else codec
            gu_spec = CODEC_SPECS[gu_c]
            dn_spec = CODEC_SPECS[dn_c]

            res = pack_single_expert(
                x_sel,
                w_sel,
                cnt,
                H_mlp_global,
                H_gu_fb,
                w_gu_bf[:I_dim],
                w_gu_bf[I_dim:],
                w_d_bf,
                Q_D,
                Q_I,
                eye_I,
                gu_c,
                dn_c,
                cd_sweeps=cd_sweeps,
                alt_rounds=alt_rounds,
                qep_alpha=qep_alpha,
                up_down_balance=up_down_balance,
                route_weight_hessian=route_weight_hessian,
            )

            gu_bytes = pack_strata_sb_bytes(res["pk_gu"], res["inv_gu"], gu_c)
            dn_bytes = pack_strata_sb_bytes(res["pk_dn"], res["inv_dn"], dn_c)
            dn_off_e = len(sxd_bytes) + len(gu_bytes)
            slab_bytes_e = (dn_off_e + len(dn_bytes) + 16383) & ~16383
            pad_len = slab_bytes_e - (dn_off_e + len(dn_bytes))
            sf.write(sxd_bytes)
            sf.write(gu_bytes)
            sf.write(dn_bytes)
            if pad_len > 0:
                sf.write(b"\x00" * pad_len)
            meta_out.append({
                "eid": ei,
                "gu_code_id": gu_spec["code_id"],
                "dn_code_id": dn_spec["code_id"],
                "body_bytes": slab_bytes_e,
                "dn_offset": dn_off_e,
            })

            rel_errs.extend(res["rel_errs"])
            w_err_num += float(res["w_err_num"])
            w_err_den += float(res["w_err_den"])
            moe_err_num += float(res["moe_err_num"])
            moe_err_den += float(res["moe_err_den"])

            gu_hat_out[loc, :I_dim].copy_(res["w_g_hat"].to(torch.bfloat16).cpu())
            gu_hat_out[loc, I_dim:].copy_(res["w_u_hat"].to(torch.bfloat16).cpu())
            dn_hat_out[loc].copy_(res["w_d_hat"].to(torch.bfloat16).cpu())

            del w_gu_bf, w_d_bf, x_sel, w_sel, res

    sl_tmp.replace(out_slabs)
    hat_tmp = out_hat.with_suffix(".pt.tmp")
    torch.save(
        {
            "gate_up_hat": gu_hat_out,
            "down_hat": dn_hat_out,
            "rel_errs": rel_errs,
            "w_err_num": w_err_num,
            "w_err_den": w_err_den,
            "moe_err_num": moe_err_num,
            "moe_err_den": moe_err_den,
            "meta": meta_out,
        },
        hat_tmp,
    )
    hat_tmp.replace(out_hat)
    del job, x_mlp, top_k_idx, top_k_wt, H_mlp_global, H_gu_fb, gu_hat_out, dn_hat_out
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.80, 0)
    Q_cache: dict = {}
    _ = torch.zeros(1, device=device)
    print("READY", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        parts = line.split("\t")
        if parts[0] == "PACK" and len(parts) == 4:
            try:
                _process_job(Path(parts[1]), Path(parts[2]), Path(parts[3]), device, Q_cache)
                print("DONE", flush=True)
            except Exception as exc:
                print(f"ERR\t{type(exc).__name__}: {exc}", flush=True)
        else:
            print(f"ERR\tbad_cmd: {line}", flush=True)


if __name__ == "__main__":
    main()
