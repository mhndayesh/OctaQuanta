"""
qtip_gpu_worker.py
==================
Isolated single-GPU worker process (physical GPU 1 via `HIP_VISIBLE_DEVICES=1`)
for lossless 2-GPU parallel expert packing inside `build_qwen4_strata_v2.py`.

Zero multi-threaded 2-GPU in one process, zero P2P copies, strictly WDDM-safe
(VRAM capped at 80% on display GPU 1, ~2.5 GiB typical usage).
"""

from __future__ import annotations

import gc
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .convert_qwen4_35b_to_odc_e8 import _prep_hessian_rot
from .e8p_hip import pack_e8p12_2bit_opt_hip, quantize_e8p_strata_subscales_f32
from .odc_e8_runtime import DEFAULT_RHT_SEEDS, make_rht_matrix
from .qtip_hip import build_qtip_gauss_lut_i8, pack_qtip_opt_hip, quantize_qtip_strata_subscales_f32
from .ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap

CODEC_SPECS = {
    "e8p12": {"code_id": 11, "bits": 2.0, "pb": 64, "sb_bytes": 70},
    "qtip25": {"code_id": 12, "bits": 2.5, "pb": 80, "sb_bytes": 86},
    "qtip30": {"code_id": 13, "bits": 3.0, "pb": 96, "sb_bytes": 102},
}


def _pack_strata_sb_bytes(pk_u8: torch.Tensor, inv_eff: torch.Tensor, codec: str) -> bytes:
    spec = CODEC_SPECS[codec]
    if codec == "e8p12" and pk_u8.ndim == 3 and pk_u8.shape[2] == 2 and pk_u8.shape[1] % 32 == 0:
        pk_u8 = pk_u8.contiguous().reshape(pk_u8.shape[0], pk_u8.shape[1] // 32, 64)
    M, n_sb, pb = pk_u8.shape
    assert pb == spec["pb"]
    if codec == "e8p12":
        _, D_f16, u8 = quantize_e8p_strata_subscales_f32(inv_eff)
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
def _process_job(job_path: Path, out_slabs: Path, out_hat: Path, device: torch.device, Q_cache: dict) -> None:
    job = torch.load(job_path, map_location="cpu")
    codec = job["codec"]
    gu_codecs = job.get("gu_codecs")
    dn_codecs = job.get("dn_codecs")
    cd_sweeps = int(job["cd_sweeps"])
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

    # Pre-bucket token indices per local expert
    sl_tmp = out_slabs.with_suffix(".bin.tmp")
    with open(sl_tmp, "wb") as sf:
        for loc in range(n_local):
            ei = e_start + loc
            tok_mask = (top_k_idx == ei).any(dim=1)
            tok_idx = torch.nonzero(tok_mask, as_tuple=False).squeeze(1)
            cnt = int((top_k_idx == ei).sum().item())

            w_gu_bf = gate_up_cpu[loc].to(device=device, dtype=torch.bfloat16)
            w_d_bf = down_cpu[loc].to(device=device, dtype=torch.bfloat16)

            if cnt > 0 and tok_idx.numel() > 0:
                x_sel = x_mlp[tok_idx]
                xf = x_sel.float()
                H_gu_loc = xf.T @ xf
                if cnt >= 32:
                    H_gu = H_gu_loc + 0.05 * H_mlp_global
                else:
                    H_gu = H_gu_loc + H_gu_fb * max(1.0, float(H_gu_loc.diag().mean().item()) * 0.25)

                gu_act = F.linear(x_sel, w_gu_bf)
                g_a, u_a = gu_act.chunk(2, dim=-1)
                act_f = (F.silu(g_a) * u_a).float()
                H_dn_loc = act_f.T @ act_f
                if cnt >= 32:
                    H_dn = H_dn_loc
                else:
                    dm = float(H_dn_loc.diag().mean().item())
                    H_dn = H_dn_loc + eye_I * max(1e-3, dm * 0.25)
                del x_sel, xf, H_gu_loc, gu_act, g_a, u_a, act_f, H_dn_loc
            else:
                H_gu = H_gu_fb
                H_dn = eye_I

            H_gu_rot, U_gu = _prep_hessian_rot(Q_D @ H_gu @ Q_D.T, damp_rel=0.01)
            H_dn_rot, U_dn = _prep_hessian_rot(Q_I @ H_dn @ Q_I.T, damp_rel=0.01)

            w_g = w_gu_bf[:I_dim].float()
            w_u = w_gu_bf[I_dim:].float()
            w_d = w_d_bf.float()
            w_gu_rot = torch.cat([Q_I @ w_g @ Q_D.T, Q_I @ w_u @ Q_D.T], dim=0)
            w_dn_rot = Q_D @ w_d @ Q_I.T

            gu_c = gu_codecs[loc] if gu_codecs is not None else codec
            dn_c = dn_codecs[loc] if dn_codecs is not None else codec
            gu_spec = CODEC_SPECS[gu_c]
            dn_spec = CODEC_SPECS[dn_c]

            if gu_c == "e8p12":
                Q_gu_rot, pk_gu, inv_gu = pack_e8p12_2bit_opt_hip(
                    w_gu_rot, U_gu, H_gu_rot, group_size=64, cd_sweeps=cd_sweeps, scale_format="strata_u8"
                )
            else:
                Q_gu_rot, pk_gu, inv_gu = pack_qtip_opt_hip(
                    w_gu_rot, U_gu, H_gu_rot, bits=gu_spec["bits"], group_size=64, cd_sweeps=cd_sweeps, scale_format="strata_u8"
                )
            if dn_c == "e8p12":
                Q_dn_rot, pk_dn, inv_dn = pack_e8p12_2bit_opt_hip(
                    w_dn_rot, U_dn, H_dn_rot, group_size=64, cd_sweeps=cd_sweeps, scale_format="strata_u8"
                )
            else:
                Q_dn_rot, pk_dn, inv_dn = pack_qtip_opt_hip(
                    w_dn_rot, U_dn, H_dn_rot, bits=dn_spec["bits"], group_size=64, cd_sweeps=cd_sweeps, scale_format="strata_u8"
                )

            gu_bytes = _pack_strata_sb_bytes(pk_gu, inv_gu, gu_c)
            dn_bytes = _pack_strata_sb_bytes(pk_dn, inv_dn, dn_c)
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

            w_g_hat = (Q_I.T @ Q_gu_rot[:I_dim]) @ Q_D
            w_u_hat = (Q_I.T @ Q_gu_rot[I_dim:]) @ Q_D
            w_d_hat = (Q_D.T @ Q_dn_rot) @ Q_I

            wt = float(max(1, cnt))
            for orig_m, hat_m, H_m in ((w_g, w_g_hat, H_gu), (w_u, w_u_hat, H_gu), (w_d, w_d_hat, H_dn)):
                dW = hat_m - orig_m
                e_sq = float((dW @ H_m * dW).sum().item())
                y_sq = float((orig_m @ H_m * orig_m).sum().item())
                rel_errs.append(math.sqrt(max(0.0, e_sq) / max(1e-12, y_sq)))
                w_err_num += wt * max(0.0, e_sq)
                w_err_den += wt * max(1e-12, y_sq)

            gu_hat_out[loc, :I_dim].copy_(w_g_hat.to(torch.bfloat16).cpu())
            gu_hat_out[loc, I_dim:].copy_(w_u_hat.to(torch.bfloat16).cpu())
            dn_hat_out[loc].copy_(w_d_hat.to(torch.bfloat16).cpu())

            del w_gu_bf, w_d_bf, H_gu_rot, H_dn_rot, U_gu, U_dn, w_g, w_u, w_d, w_gu_rot, w_dn_rot
            del Q_gu_rot, pk_gu, inv_gu, Q_dn_rot, pk_dn, inv_dn, w_g_hat, w_u_hat, w_d_hat

    sl_tmp.replace(out_slabs)
    hat_tmp = out_hat.with_suffix(".pt.tmp")
    torch.save(
        {
            "gate_up_hat": gu_hat_out,
            "down_hat": dn_hat_out,
            "rel_errs": rel_errs,
            "w_err_num": w_err_num,
            "w_err_den": w_err_den,
            "meta": meta_out,
        },
        hat_tmp,
    )
    hat_tmp.replace(out_hat)
    del job, x_mlp, top_k_idx, H_mlp_global, H_gu_fb, gu_hat_out, dn_hat_out
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.80, 0)
    Q_cache: dict = {}
    # Warm up device context before signaling READY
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
