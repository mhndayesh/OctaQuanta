"""Vectorized GGML Q4_K / Q6_K packers packaged inside `octaquanta`."""
from __future__ import annotations

import numpy as np

GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14


def pack_q4_k_np(w: np.ndarray, chunk_rows: int = 8192) -> np.ndarray:
    """Vectorized GGML Q4_K (144 bytes per 256 elements) matching dequantize_row_q4_K exactly."""
    assert w.ndim == 2 and (w.shape[1] % 256) == 0
    rows, cols = w.shape
    nb_per_row = cols // 256
    out = np.empty((rows * nb_per_row, 144), dtype=np.uint8)
    b_off = 0
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        x = w[r0:r1].astype(np.float32, copy=False).reshape(-1, 8, 32)
        nb = x.shape[0]
        # Per 32-elem sub-block min/max (non-negative mins convention matching q4_K)
        x_min = np.minimum(0.0, x.min(axis=2))   # <= 0
        x_max = x.max(axis=2)
        span = x_max - x_min
        scales = span / 15.0                      # (nb, 8) >= 0
        mins = -x_min                             # (nb, 8) >= 0

        # Quantize 8 scales and 8 mins to 6-bit uint8 in [0..63]
        max_sc = scales.max(axis=1, keepdims=True)
        max_m = mins.max(axis=1, keepdims=True)
        d = np.where(max_sc > 0.0, max_sc / 63.0, 0.0)
        dmin = np.where(max_m > 0.0, max_m / 63.0, 0.0)
        inv_d = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0.0)
        inv_dmin = np.divide(1.0, dmin, out=np.zeros_like(dmin), where=dmin > 0.0)
        sc_q = np.clip(np.round(scales * inv_d), 0, 63).astype(np.uint8)     # (nb, 8)
        m_q = np.clip(np.round(mins * inv_dmin), 0, 63).astype(np.uint8)     # (nb, 8)

        # Effective sub-block scale & min using fp16-rounded d / dmin
        d_f16 = d.astype(np.float16)
        dmin_f16 = dmin.astype(np.float16)
        eff_sc = d_f16.astype(np.float32) * sc_q.astype(np.float32)          # (nb, 8)
        eff_m = dmin_f16.astype(np.float32) * m_q.astype(np.float32)         # (nb, 8)
        inv_eff = np.divide(1.0, eff_sc, out=np.zeros_like(eff_sc), where=eff_sc > 0.0)
        q = np.clip(np.round((x + eff_m[:, :, None]) * inv_eff[:, :, None]), 0, 15).astype(np.uint8)

        # Pack scales[12] per GGML get_scale_min_k4 layout:
        # j < 4: scales[j] = sc[j] | ((sc[j+4] >> 4) << 6), scales[j+4] = m[j] | ((m[j+4] >> 4) << 6)
        # j >= 4: scales[j+4] = (sc[j] & 0xF) | ((m[j] & 0xF) << 4)
        sc12 = np.empty((nb, 12), dtype=np.uint8)
        sc12[:, 0:4] = (sc_q[:, 0:4] & 0x3F) | (((sc_q[:, 4:8] >> 4) & 0x03) << 6)
        sc12[:, 4:8] = (m_q[:, 0:4] & 0x3F) | (((m_q[:, 4:8] >> 4) & 0x03) << 6)
        sc12[:, 8:12] = (sc_q[:, 4:8] & 0x0F) | ((m_q[:, 4:8] & 0x0F) << 4)

        # Pack qs[128]: pairs of sub-blocks (2g, 2g+1) into low/high nibbles
        qs = np.empty((nb, 128), dtype=np.uint8)
        for g in range(4):
            qs[:, g * 32:(g + 1) * 32] = (q[:, 2 * g, :] & 0x0F) | ((q[:, 2 * g + 1, :] & 0x0F) << 4)

        blk = out[b_off:b_off + nb]
        blk[:, 0:2] = d_f16.view(np.uint8).reshape(nb, 2)
        blk[:, 2:4] = dmin_f16.view(np.uint8).reshape(nb, 2)
        blk[:, 4:16] = sc12
        blk[:, 16:144] = qs
        b_off += nb
    assert b_off == rows * nb_per_row
    return out


def pack_q6_k_np(w: np.ndarray, chunk_rows: int = 8192) -> np.ndarray:
    """Vectorized GGML Q6_K (210 bytes per 256 elements) matching dequantize_row_q6_K exactly."""
    assert w.ndim == 2 and (w.shape[1] % 256) == 0
    rows, cols = w.shape
    nb_per_row = cols // 256
    out = np.empty((rows * nb_per_row, 210), dtype=np.uint8)
    b_off = 0
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        x = w[r0:r1].astype(np.float32, copy=False).reshape(-1, 16, 16)
        nb = x.shape[0]
        amax = np.abs(x).max(axis=2)                  # (nb, 16)
        # Signed 8-bit scales in [-127..127] (positive here since max is abs)
        sc_f = amax / 31.0                            # (nb, 16)
        max_sc = sc_f.max(axis=1, keepdims=True)
        d = np.where(max_sc > 0.0, max_sc / 127.0, 0.0)
        d_f16 = d.astype(np.float16)
        d_r = d_f16.astype(np.float32)
        inv_d = np.divide(1.0, d_r, out=np.zeros_like(d_r), where=d_r > 0.0)
        scales_i8 = np.clip(np.round(sc_f * inv_d), 0, 127).astype(np.int8)
        eff = d_r * scales_i8.astype(np.float32)      # (nb, 16)
        inv_eff = np.divide(1.0, eff, out=np.zeros_like(eff), where=eff > 0.0)
        q = np.clip(np.round(x * inv_eff[:, :, None]), -32, 31).astype(np.int32) + 32  # [0..63]
        q256 = q.reshape(nb, 2, 4, 32).astype(np.uint8)  # 2 halves of 128, 4 groups of 32

        ql = np.empty((nb, 128), dtype=np.uint8)
        qh = np.empty((nb, 64), dtype=np.uint8)
        for h in range(2):
            q0 = q256[:, h, 0, :]
            q1 = q256[:, h, 1, :]
            q2 = q256[:, h, 2, :]
            q3 = q256[:, h, 3, :]
            ql[:, h * 64 + 0:h * 64 + 32] = (q0 & 0x0F) | ((q2 & 0x0F) << 4)
            ql[:, h * 64 + 32:h * 64 + 64] = (q1 & 0x0F) | ((q3 & 0x0F) << 4)
            qh[:, h * 32:(h + 1) * 32] = (
                ((q0 >> 4) & 0x03)
                | (((q1 >> 4) & 0x03) << 2)
                | (((q2 >> 4) & 0x03) << 4)
                | (((q3 >> 4) & 0x03) << 6)
            )
        blk = out[b_off:b_off + nb]
        blk[:, 0:128] = ql
        blk[:, 128:192] = qh
        blk[:, 192:208] = scales_i8.view(np.uint8)
        blk[:, 208:210] = d_f16.view(np.uint8).reshape(nb, 2)
        b_off += nb
    assert b_off == rows * nb_per_row
    return out
