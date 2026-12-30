"""
qtip_hip.py
===========
Native RDNA4 (gfx1201) Fused HIP C++ Kernels for **QTIP** Trellis-Coded Quantization
(`S = 256` states, `V = 2` weights/step, `T = 128` steps = exact `256`-weight `.strata v1.1`
superblock, fixed `s_0 = 0`, `256`-byte `int8` Gaussian quantile LUT + 4-op pure-ALU hash):

  - `2.0 bpw` (`K = 4`, `L = 12`): `64 B` payload + `6 B` header = `70 B / 256 weights`
  - `2.5 bpw` (`K = 5`, `L = 13`): `80 B` payload + `6 B` header = `86 B / 256 weights` (true 2.5-bit tier!)
  - `3.0 bpw` (`K = 6`, `L = 14`): `96 B` payload + `6 B` header = `102 B / 256 weights`

Because `B_state = 8 <= 2*K` for all `K in {4, 5, 6}`, decoding any step `t` is O(1)
random-access using only `(e_{t-2}, e_{t-1}, e_t)` (zero-padded for `t < 2`) and a
tiny `256`-byte L1/constant Gaussian table.

Compiled & persistently cached via `odc_hw_backend.CompiledKernelModule`.
"""

from __future__ import annotations

import argparse
import ctypes
import math
from typing import Dict, Optional, Tuple

import torch

from .e8p_hip import quantize_e8p_strata_subscales_f32
from .odc_hw_backend import CompiledKernelModule, apply_hardware_env, detect_hardware
from .ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap

_QTIP_KERNELS = [
    "qtip_viterbi_sb256_k4_f32",
    "qtip_viterbi_sb256_k5_f32",
    "qtip_viterbi_sb256_k6_f32",
    "qtip_decode_sb256_k4_to_f32",
    "qtip_decode_sb256_k5_to_f32",
    "qtip_decode_sb256_k6_to_f32",
]

_QTIP_HDR = r"""
extern "C" {

__device__ __forceinline__ void qtip_hash_decode(
    unsigned int u,
    const float sh_lut[256],
    float* w0,
    float* w1
) {
    unsigned int h = u * 0x9E3779B1U;
    h ^= (h >> 16);
    h *= 0x85EBCA6BU;
    h ^= (h >> 13);
    *w0 = sh_lut[h & 0xFFU];
    *w1 = sh_lut[(h >> 8) & 0xFFU];
}

__device__ __forceinline__ void qtip_pack_edges_k4(const unsigned char e[128], unsigned char* dst) {
    for (int k = 0; k < 64; ++k) {
        dst[k] = (unsigned char)((e[2 * k] & 0xFU) | ((e[2 * k + 1] & 0xFU) << 4));
    }
}

__device__ __forceinline__ void qtip_pack_edges_k5(const unsigned char e[128], unsigned char* dst) {
    for (int g = 0; g < 16; ++g) {
        int b = g * 8;
        unsigned long long v =
              ((unsigned long long)(e[b + 0] & 0x1FU))
            | ((unsigned long long)(e[b + 1] & 0x1FU) << 5)
            | ((unsigned long long)(e[b + 2] & 0x1FU) << 10)
            | ((unsigned long long)(e[b + 3] & 0x1FU) << 15)
            | ((unsigned long long)(e[b + 4] & 0x1FU) << 20)
            | ((unsigned long long)(e[b + 5] & 0x1FU) << 25)
            | ((unsigned long long)(e[b + 6] & 0x1FU) << 30)
            | ((unsigned long long)(e[b + 7] & 0x1FU) << 35);
        int o = g * 5;
        dst[o + 0] = (unsigned char)(v & 0xFFULL);
        dst[o + 1] = (unsigned char)((v >> 8) & 0xFFULL);
        dst[o + 2] = (unsigned char)((v >> 16) & 0xFFULL);
        dst[o + 3] = (unsigned char)((v >> 24) & 0xFFULL);
        dst[o + 4] = (unsigned char)((v >> 32) & 0xFFULL);
    }
}

__device__ __forceinline__ void qtip_pack_edges_k6(const unsigned char e[128], unsigned char* dst) {
    for (int g = 0; g < 32; ++g) {
        int b = g * 4;
        unsigned int v =
              ((unsigned int)(e[b + 0] & 0x3FU))
            | ((unsigned int)(e[b + 1] & 0x3FU) << 6)
            | ((unsigned int)(e[b + 2] & 0x3FU) << 12)
            | ((unsigned int)(e[b + 3] & 0x3FU) << 18);
        int o = g * 3;
        dst[o + 0] = (unsigned char)(v & 0xFFU);
        dst[o + 1] = (unsigned char)((v >> 8) & 0xFFU);
        dst[o + 2] = (unsigned char)((v >> 16) & 0xFFU);
    }
}

__device__ __forceinline__ unsigned int qtip_get_edge_k4(const unsigned char* src, int t) {
    if (t < 0) return 0U;
    unsigned int byte = (unsigned int)src[t >> 1];
    return (t & 1) ? ((byte >> 4) & 0xFU) : (byte & 0xFU);
}

__device__ __forceinline__ unsigned int qtip_get_edge_k5(const unsigned char* src, int t) {
    if (t < 0) return 0U;
    int g = t >> 3;
    int r = t & 7;
    int o = g * 5;
    unsigned long long v =
          ((unsigned long long)src[o + 0])
        | ((unsigned long long)src[o + 1] << 8)
        | ((unsigned long long)src[o + 2] << 16)
        | ((unsigned long long)src[o + 3] << 24)
        | ((unsigned long long)src[o + 4] << 32);
    return (unsigned int)((v >> (5 * r)) & 0x1FULL);
}

__device__ __forceinline__ unsigned int qtip_get_edge_k6(const unsigned char* src, int t) {
    if (t < 0) return 0U;
    int g = t >> 2;
    int r = t & 3;
    int o = g * 3;
    unsigned int v =
          ((unsigned int)src[o + 0])
        | ((unsigned int)src[o + 1] << 8)
        | ((unsigned int)src[o + 2] << 16);
    return (v >> (6 * r)) & 0x3FU;
}
"""


def _gen_qtip_kernels() -> str:
    parts = [_QTIP_HDR]
    for K in (4, 5, 6):
        E = 1 << K
        PB = (128 * K) // 8
        parts.append(f"""
__global__ void qtip_viterbi_sb256_k{K}_f32(
    const float* __restrict__ W_sb, const float* __restrict__ h_diag_sb,
    const float* __restrict__ c_scale, const float* __restrict__ lut_unit,
    float* __restrict__ Q_sb_out, unsigned char* __restrict__ pk_sb_out,
    int M, int N, int j0, int n_grp
) {{
    __shared__ float sh_lut[256];
    __shared__ float sh_x[256];
    __shared__ float sh_h[256];
    __shared__ float sh_dp[2][256];
    __shared__ unsigned char sh_bp[128][256];
    __shared__ float sh_inv_sc[4];
    __shared__ unsigned char sh_e[128];

    const int row = blockIdx.x;
    const int s = threadIdx.x;
    if (row >= M) return;

    sh_lut[s] = lut_unit[s];
    sh_x[s] = W_sb[(size_t)row * 256 + (size_t)s];
    sh_h[s] = fmaxf(h_diag_sb[s], 1e-12f);
    if (s < 4) {{
        const int grp_cols = N / n_grp;
        const int g = (j0 + s * 64) / grp_cols;
        sh_inv_sc[s] = 1.0f / c_scale[(size_t)row * (size_t)n_grp + (size_t)g];
    }}

    sh_dp[0][s] = (s == 0) ? 0.0f : 1e30f;
    __syncthreads();

    for (int t = 0; t < 128; ++t) {{
        const int cur = t & 1;
        const int nxt = cur ^ 1;
        const float inv_sc = sh_inv_sc[t >> 5];
        const float x0 = sh_x[2 * t];
        const float x1 = sh_x[2 * t + 1];
        const float h0 = sh_h[2 * t];
        const float h1 = sh_h[2 * t + 1];

        float best_cost = 1e32f;
        int best_p = 0;
        for (int p = 0; p < {E}; ++p) {{
            unsigned int u = ((unsigned int)p << 8) | (unsigned int)s;
            unsigned int prev_s = u >> {K};
            float w0, w1;
            qtip_hash_decode(u, sh_lut, &w0, &w1);
            float d0 = x0 - w0 * inv_sc;
            float d1 = x1 - w1 * inv_sc;
            float cost = sh_dp[cur][prev_s] + h0 * d0 * d0 + h1 * d1 * d1;
            if (cost < best_cost) {{
                best_cost = cost;
                best_p = p;
            }}
        }}
        sh_dp[nxt][s] = best_cost;
        sh_bp[t][s] = (unsigned char)best_p;
        __syncthreads();
    }}

    if (s == 0) {{
        int cur_s = 0;
        float best_end = sh_dp[0][0];
        for (int k = 1; k < 256; ++k) {{
            if (sh_dp[0][k] < best_end) {{
                best_end = sh_dp[0][k];
                cur_s = k;
            }}
        }}
        float* q_dst = Q_sb_out + (size_t)row * 256;
        for (int t = 127; t >= 0; --t) {{
            unsigned int p = (unsigned int)sh_bp[t][cur_s];
            unsigned int u = (p << 8) | (unsigned int)cur_s;
            sh_e[t] = (unsigned char)(u & {E - 1}U);
            float w0, w1;
            qtip_hash_decode(u, sh_lut, &w0, &w1);
            float inv_sc = sh_inv_sc[t >> 5];
            q_dst[2 * t] = w0 * inv_sc;
            q_dst[2 * t + 1] = w1 * inv_sc;
            cur_s = (int)(u >> {K});
        }}
        qtip_pack_edges_k{K}(sh_e, pk_sb_out + (size_t)row * {PB}U);
    }}
}}

__global__ void qtip_decode_sb256_k{K}_to_f32(
    const unsigned char* __restrict__ packed_in, const float* __restrict__ inv_scale,
    const float* __restrict__ lut_unit, float* __restrict__ out_f32, int M, int n_sb, int n_grp
) {{
    __shared__ float sh_lut[256];
    sh_lut[threadIdx.x] = lut_unit[threadIdx.x];
    __syncthreads();

    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = M * n_sb * 128;
    if (idx >= total) return;

    const int sb_idx = idx >> 7;
    const int t = idx & 127;
    const int row = sb_idx / n_sb;
    const int sb = sb_idx - row * n_sb;
    const int grp_cols_64 = (n_sb * 4) / n_grp;
    const int g = (sb * 4 + (t >> 5)) / grp_cols_64;
    const float sc = inv_scale[(size_t)row * (size_t)n_grp + (size_t)g];

    const unsigned char* src = packed_in + (size_t)sb_idx * {PB}U;
    unsigned int e0 = qtip_get_edge_k{K}(src, t - 2);
    unsigned int e1 = qtip_get_edge_k{K}(src, t - 1);
    unsigned int e2 = qtip_get_edge_k{K}(src, t);
    unsigned int prev_s = ((e0 << {K}) | e1) & 0xFFU;
    unsigned int u = (prev_s << {K}) | e2;
    float w0, w1;
    qtip_hash_decode(u, sh_lut, &w0, &w1);
    float* dst = out_f32 + ((size_t)idx << 1);
    dst[0] = w0 * sc;
    dst[1] = w1 * sc;
}}
""")
    parts.append("\n} // extern \"C\"\n")
    return "\n".join(parts)


_QTIP_SRC = _gen_qtip_kernels()

_QTIP_SUITE = None
_LUT_CPU_CACHE: Optional[Tuple[torch.Tensor, torch.Tensor, float]] = None
_LUT_DEV_CACHE: Dict[Tuple[str, int], torch.Tensor] = {}


def build_qtip_gauss_lut_i8() -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Build exact 256-byte `int8` symmetric Gaussian quantile LUT.
    Returns `(lut_i8 [256], lut_unit_f32 [256], sc_i8)`.
    """
    global _LUT_CPU_CACHE
    if _LUT_CPU_CACHE is not None:
        return _LUT_CPU_CACHE
    u_grid = (torch.arange(256, dtype=torch.float64) + 0.5) / 256.0
    g_f32 = (math.sqrt(2.0) * torch.erfinv(2.0 * u_grid - 1.0)).float()
    g_f32 = g_f32 / g_f32.pow(2).mean().sqrt()
    sc_i8 = 127.0 / float(g_f32.abs().max().item())
    lut_i8 = torch.round(g_f32 * sc_i8).clamp(-127, 127).to(torch.int8).contiguous()
    lut_unit = (lut_i8.float() / sc_i8).contiguous()
    _LUT_CPU_CACHE = (lut_i8, lut_unit, sc_i8)
    return _LUT_CPU_CACHE


def _get_lut_unit_gpu(device: torch.device) -> torch.Tensor:
    key = (device.type, int(device.index if device.index is not None else 0))
    cached = _LUT_DEV_CACHE.get(key)
    if cached is not None:
        return cached
    _, lut_unit, _ = build_qtip_gauss_lut_i8()
    t = lut_unit.to(device=device).contiguous()
    _LUT_DEV_CACHE[key] = t
    return t


def get_qtip_suite():
    global _QTIP_SUITE
    if _QTIP_SUITE is None:
        hw = detect_hardware()
        apply_hardware_env(hw)
        _QTIP_SUITE = CompiledKernelModule(
            module_name="qtip_tcq_suite",
            source=_QTIP_SRC,
            function_names=_QTIP_KERNELS,
            profile=hw,
        )
    return _QTIP_SUITE


def _bits_to_k(bits: float) -> int:
    if abs(float(bits) - 2.0) < 1e-3:
        return 4
    if abs(float(bits) - 2.5) < 1e-3:
        return 5
    if abs(float(bits) - 3.0) < 1e-3:
        return 6
    raise ValueError(f"QTIP bits must be 2.0, 2.5, or 3.0, got {bits}")


def quantize_qtip_strata_subscales_f32(
    inv_scale_unit_2d: torch.Tensor,
    sc_i8: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize QTIP scales to `.strata v1.1` `fp16 D + 4 x u8` format for `int8` LUT values."""
    inv_i8 = inv_scale_unit_2d.float() / float(sc_i8)
    eff_i8, D_f16, u8 = quantize_e8p_strata_subscales_f32(inv_i8)
    return (eff_i8 * float(sc_i8)).contiguous(), D_f16, u8


@torch.no_grad()
def _round_inv_scales_qtip(inv_unit: torch.Tensor, scale_format: str) -> torch.Tensor:
    _, _, sc_i8 = build_qtip_gauss_lut_i8()
    if scale_format == "strata_u8":
        eff, _, _ = quantize_qtip_strata_subscales_f32(inv_unit, sc_i8)
        return eff
    if scale_format == "fp16":
        return ((inv_unit / sc_i8).clamp(min=1e-7).to(torch.float16).float() * sc_i8).contiguous()
    if scale_format == "bf16":
        return ((inv_unit / sc_i8).clamp(min=1e-7).to(torch.bfloat16).float() * sc_i8).contiguous()
    if scale_format == "f32":
        return inv_unit.clamp(min=1e-7).contiguous()
    raise ValueError(f"Unsupported scale_format={scale_format!r}")


def _fb_viterbi_sb256(
    W_sb: torch.Tensor,
    h_diag_sb: torch.Tensor,
    c_scale_2d: torch.Tensor,
    K: int,
    N_total: int,
    j0: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch Viterbi fallback (Intel XPU / Apple MPS / CPU) matching the exact GPU trellis hash."""
    dev = W_sb.device
    M = W_sb.size(0)
    n_grp = c_scale_2d.size(1)
    gs = N_total // n_grp
    n_e = 1 << K
    n_states = 256
    pb = (128 * K) // 8
    lut_u = _get_lut_unit_gpu(dev).to(device=dev, dtype=torch.float32)

    # Precompute emission table [256 states, n_e edges, 2] and next state [256, n_e]
    s_idx = torch.arange(n_states, device=dev, dtype=torch.int64).unsqueeze(1)
    e_idx = torch.arange(n_e, device=dev, dtype=torch.int64).unsqueeze(0)
    u = ((s_idx << K) | e_idx) & 0xFFFFFFFF
    h = (u * 0x9E3779B1) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h = h ^ (h >> 13)
    em0 = lut_u[h & 0xFF]        # [256, n_e]
    em1 = lut_u[(h >> 8) & 0xFF] # [256, n_e]
    next_s = ((s_idx << K) | e_idx) & 0xFF  # [256, n_e]

    # Map each target state to its predecessor (state, edge) pairs for vectorized push/pull
    W_c = W_sb.to(torch.float32)
    hd_c = h_diag_sb.to(device=dev, dtype=torch.float32)
    sc_g = torch.empty((M, 256), device=dev, dtype=torch.float32)
    for col in range(0, 256, 64):
        g = (j0 + col) // gs
        sc_g[:, col : col + 64] = c_scale_2d[:, g : g + 1]
    inv_g = 1.0 / sc_g.clamp(min=1e-12)

    INF = 1e30
    dp = torch.full((M, n_states), INF, device=dev, dtype=torch.float32)
    dp[:, 0] = 0.0
    bp_state = torch.empty((128, M, n_states), device=dev, dtype=torch.uint8)
    bp_edge = torch.empty((128, M, n_states), device=dev, dtype=torch.uint8)

    # Flattened transitions: 256 * n_e
    src_flat = s_idx.expand(n_states, n_e).reshape(-1)
    edge_flat = e_idx.expand(n_states, n_e).reshape(-1)
    dst_flat = next_s.reshape(-1)
    order = torch.argsort(dst_flat)
    n_pred = n_e  # Every dst state has exactly n_e predecessors (since K <= 8)
    pred_s = src_flat[order].reshape(n_states, n_pred)
    pred_e = edge_flat[order].reshape(n_states, n_pred)
    em0_p = em0.reshape(-1)[order].reshape(n_states, n_pred)
    em1_p = em1.reshape(-1)[order].reshape(n_states, n_pred)

    for t in range(128):
        x0 = W_c[:, 2 * t]
        x1 = W_c[:, 2 * t + 1]
        inv0 = inv_g[:, 2 * t].view(M, 1, 1)
        inv1 = inv_g[:, 2 * t + 1].view(M, 1, 1)
        h0 = hd_c[2 * t]
        h1 = hd_c[2 * t + 1]
        # Gather predecessor dp [M, 256, n_e] in original weight space (matching native kernel)
        dp_prev = dp[:, pred_s]  # [M, 256, n_e]
        d0 = x0.view(M, 1, 1) - em0_p.unsqueeze(0) * inv0
        d1 = x1.view(M, 1, 1) - em1_p.unsqueeze(0) * inv1
        cost = dp_prev + h0 * d0 * d0 + h1 * d1 * d1
        best_cost, best_p = cost.min(dim=2)
        dp = best_cost
        bp_state[t] = pred_s[torch.arange(n_states, device=dev).unsqueeze(0), best_p].to(torch.uint8)
        bp_edge[t] = pred_e[torch.arange(n_states, device=dev).unsqueeze(0), best_p].to(torch.uint8)

    cur_s = dp.argmin(dim=1)  # [M]
    edges = torch.empty((M, 128), device=dev, dtype=torch.int64)
    Q_sb = torch.empty((M, 256), device=dev, dtype=torch.float32)
    m_ar = torch.arange(M, device=dev)
    for t in range(127, -1, -1):
        e_t = bp_edge[t, m_ar, cur_s].to(torch.int64)
        p_t = bp_state[t, m_ar, cur_s].to(torch.int64)
        edges[:, t] = e_t
        Q_sb[:, 2 * t] = em0[p_t, e_t] * inv_g[:, 2 * t]
        Q_sb[:, 2 * t + 1] = em1[p_t, e_t] * inv_g[:, 2 * t + 1]
        cur_s = p_t

    # Pack 128 edges of K bits into pb bytes (exact match to qtip_get_edge_k5/k6)
    edges_np = edges.detach().cpu().numpy()
    pk_sb = torch.zeros((M, pb), dtype=torch.uint8)
    pk_np = pk_sb.numpy()
    if K == 5:
        for g in range(16):
            o = g * 5
            e = edges_np[:, g * 8 : g * 8 + 8]
            v = e[:, 0] | (e[:, 1] << 5) | (e[:, 2] << 10) | (e[:, 3] << 15) | (e[:, 4] << 20) | (e[:, 5] << 25) | (e[:, 6] << 30) | (e[:, 7] << 35)
            for b in range(5):
                pk_np[:, o + b] = (v >> (8 * b)) & 0xFF
    elif K == 6:
        for g in range(32):
            o = g * 3
            e = edges_np[:, g * 4 : g * 4 + 4]
            v = e[:, 0] | (e[:, 1] << 6) | (e[:, 2] << 12) | (e[:, 3] << 18)
            for b in range(3):
                pk_np[:, o + b] = (v >> (8 * b)) & 0xFF
    else:  # K == 4
        e0 = edges_np[:, 0::2]
        e1 = edges_np[:, 1::2]
        pk_np[:] = (e0 | (e1 << 4)) & 0xFF
    return Q_sb, pk_sb.to(dev)


@torch.no_grad()
def _viterbi_sb256(
    W_sb: torch.Tensor,
    h_diag_sb: torch.Tensor,
    c_scale_2d: torch.Tensor,
    K: int,
    N_total: int,
    j0: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not W_sb.is_cuda:
        return _fb_viterbi_sb256(W_sb, h_diag_sb, c_scale_2d, K, N_total, j0)
    suite = get_qtip_suite()
    if suite.backend == "pytorch_fallback":
        return _fb_viterbi_sb256(W_sb, h_diag_sb, c_scale_2d, K, N_total, j0)
    M = W_sb.size(0)
    n_grp = c_scale_2d.size(1)
    pb = (128 * K) // 8
    W_c = W_sb.to(torch.float32).contiguous()
    hd_c = h_diag_sb.to(device=W_c.device, dtype=torch.float32).contiguous()
    sc_c = c_scale_2d.to(device=W_c.device, dtype=torch.float32).contiguous()
    lut_u = _get_lut_unit_gpu(W_c.device)
    Q_sb = torch.empty((M, 256), device=W_c.device, dtype=torch.float32)
    pk_sb = torch.empty((M, pb), device=W_c.device, dtype=torch.uint8)
    p_w = ctypes.c_void_p(W_c.data_ptr())
    p_h = ctypes.c_void_p(hd_c.data_ptr())
    p_sc = ctypes.c_void_p(sc_c.data_ptr())
    p_l = ctypes.c_void_p(lut_u.data_ptr())
    p_q = ctypes.c_void_p(Q_sb.data_ptr())
    p_pk = ctypes.c_void_p(pk_sb.data_ptr())
    c_M, c_N, c_j0, c_ng = ctypes.c_int(M), ctypes.c_int(N_total), ctypes.c_int(j0), ctypes.c_int(n_grp)
    params = (ctypes.c_void_p * 10)(
        ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_h), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_l), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_q), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_j0), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
    )
    suite.launch(f"qtip_viterbi_sb256_k{K}_f32", (M, 1, 1), (256, 1, 1), params, device_index=W_c.device.index)
    return Q_sb, pk_sb


@torch.no_grad()
def refine_scales_hessian_qtip(
    W_rot: torch.Tensor,
    Q_rot: torch.Tensor,
    c_scale_2d: torch.Tensor,
    H_rot: torch.Tensor,
    scale_format: str = "strata_u8",
    sweeps: int = 2,
    tile_groups: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2-pass blocked-G Gauss-Seidel exact Hessian scale refit over frozen QTIP trellis codes."""
    M, N = W_rot.shape
    n_grp = c_scale_2d.size(1)
    gs = N // n_grp
    H_c = H_rot.to(device=W_rot.device, dtype=torch.float32).contiguous()
    W_f = W_rot.to(device=W_rot.device, dtype=torch.float32)
    P = (Q_rot * c_scale_2d.repeat_interleave(gs, dim=1)).contiguous()
    inv_sc = (1.0 / c_scale_2d.clamp(min=1e-12)).clone()
    G = torch.mm(Q_rot - W_f, H_c)
    tg = max(1, int(tile_groups))

    for _ in range(max(1, int(sweeps))):
        for g_start in range(0, n_grp, tg):
            g_end = min(n_grp, g_start + tg)
            t0 = g_start * gs
            t1 = g_end * gs
            G_tile = G[:, t0:t1].clone()
            D_tile = torch.zeros((M, t1 - t0), device=W_f.device, dtype=torch.float32)
            for g in range(g_start, g_end):
                j0 = g * gs
                j1 = j0 + gs
                loc0 = j0 - t0
                loc1 = loc0 + gs
                P_g = P[:, j0:j1]
                G_g = G_tile[:, loc0:loc1]
                H_gg = H_c[j0:j1, j0:j1]
                num = (P_g * G_g).sum(dim=1)
                den = (torch.mm(P_g, H_gg) * P_g).sum(dim=1).clamp(min=1e-12)
                s_old = inv_sc[:, g]
                s_new = (s_old - num / den).clamp(min=1e-7)
                ds = s_new - s_old
                dL = ds * (2.0 * num + ds * den)
                acc = torch.where(dL < -1e-12, ds, torch.zeros_like(ds))
                inv_sc[:, g] = s_old + acc
                D_g = P_g * acc.unsqueeze(1)
                D_tile[:, loc0:loc1] = D_g
                G_tile.addmm_(D_g, H_c[j0:j1, t0:t1], beta=1.0, alpha=1.0)
            if t0 > 0:
                G[:, :t0].addmm_(D_tile, H_c[t0:t1, :t0], beta=1.0, alpha=1.0)
            if t1 < N:
                G[:, t1:].addmm_(D_tile, H_c[t0:t1, t1:], beta=1.0, alpha=1.0)
            G[:, t0:t1].copy_(G_tile)

    del G
    inv_eff = _round_inv_scales_qtip(inv_sc, scale_format)
    c_new = (1.0 / inv_eff.clamp(min=1e-12)).contiguous()
    Q_out = (P * inv_eff.repeat_interleave(gs, dim=1)).contiguous()
    del P
    return Q_out, c_new, inv_eff


@torch.no_grad()
def _run_cd_sweeps_qtip(
    Q_rot: torch.Tensor,
    W_rot: torch.Tensor,
    packed_out: torch.Tensor,
    c_scale_2d: torch.Tensor,
    H_c: torch.Tensor,
    K: int,
    cd_sweeps: int,
    tile_sbs: int = 4,
) -> None:
    if cd_sweeps <= 0:
        return
    M, N = W_rot.shape
    n_sb = N // 256
    h_diag = H_c.diagonal().clamp(min=1e-12)
    G = torch.mm(Q_rot - W_rot.to(device=W_rot.device, dtype=torch.float32), H_c)
    tsb = max(1, int(tile_sbs))
    for _ in range(int(cd_sweeps)):
        for sb_start in range(0, n_sb, tsb):
            sb_end = min(n_sb, sb_start + tsb)
            t0 = sb_start * 256
            t1 = sb_end * 256
            G_tile = G[:, t0:t1].clone()
            D_tile = torch.zeros((M, t1 - t0), device=W_rot.device, dtype=torch.float32)
            for sb in range(sb_start, sb_end):
                j0 = sb * 256
                j1 = j0 + 256
                loc0 = j0 - t0
                loc1 = loc0 + 256
                hd_sb = h_diag[j0:j1]
                G_sb = G_tile[:, loc0:loc1]
                X_cand = Q_rot[:, j0:j1] - G_sb / hd_sb.unsqueeze(0)
                Q_cand, pk_cand = _viterbi_sb256(X_cand, hd_sb, c_scale_2d, K, N, j0)
                D = Q_cand - Q_rot[:, j0:j1]
                H_sub = H_c[j0:j1, j0:j1]
                dL = (D * (2.0 * G_sb + torch.mm(D, H_sub))).sum(dim=1)
                mask = (dL < -1e-12).unsqueeze(1)
                D_acc = torch.where(mask, D, torch.zeros_like(D))
                Q_rot[:, j0:j1] = torch.where(mask, Q_cand, Q_rot[:, j0:j1])
                packed_out[:, sb, :] = torch.where(mask, pk_cand, packed_out[:, sb, :])
                D_tile[:, loc0:loc1] = D_acc
                G_tile.addmm_(D_acc, H_c[j0:j1, t0:t1], beta=1.0, alpha=1.0)
            if t0 > 0:
                G[:, :t0].addmm_(D_tile, H_c[t0:t1, :t0], beta=1.0, alpha=1.0)
            if t1 < N:
                G[:, t1:].addmm_(D_tile, H_c[t0:t1, t1:], beta=1.0, alpha=1.0)
            G[:, t0:t1].copy_(G_tile)
    del G


@torch.no_grad()
def pack_qtip_opt_hip(
    W_rot: torch.Tensor,
    U: Optional[torch.Tensor],
    H_rot: Optional[torch.Tensor],
    bits: float = 2.5,
    group_size: int = 64,
    cd_sweeps: int = 2,
    scale_format: str = "strata_u8",
    use_gptq: bool = True,
    alt_rounds: int = 2,
    release_u: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified QTIP Block-256 GPTQ + Hessian Block CD + alternating Gauss-Seidel scale refit.
    When `use_gptq=False` (or `U`/`H_rot` is None), runs the identity-Hessian fast path
    with zero `rocBLAS trsm` / `N x N` matmul calls and closed-form group-64 scale refit.
    Returns `(Q_rot_f32 [M, N], packed_u8 [M, N//256, pb], inv_scale_unit_eff [M, n_grp])`.
    """
    K = _bits_to_k(bits)
    M, N = W_rot.shape
    assert N % 256 == 0, f"QTIP requires N divisible by 256, got {N}"
    gs = N if group_size <= 0 else int(group_size)
    assert N % gs == 0 and gs % 64 == 0
    n_grp = N // gs
    n_sb = N // 256
    pb = (128 * K) // 8

    W_work = W_rot.to(torch.float32).contiguous()

    # Initial unit-RMS scale per group (exact match to unit-variance Gaussian LUT)
    rms = W_work.view(M, n_grp, gs).pow(2).mean(dim=-1).clamp(min=1e-16).sqrt()
    c_init = (1.0 / rms).contiguous()

    Q_rot = torch.empty_like(W_work)
    packed_out = torch.empty((M, n_sb, pb), device=W_work.device, dtype=torch.uint8)

    do_gptq = bool(use_gptq and U is not None and H_rot is not None)
    if not do_gptq:
        h_ones = torch.ones(256, device=W_work.device, dtype=torch.float32)
        for sb, j0 in enumerate(range(0, N, 256)):
            j1 = j0 + 256
            Q_sb, pk_sb = _viterbi_sb256(W_work[:, j0:j1], h_ones, c_init, K, N, j0)
            Q_rot[:, j0:j1] = Q_sb
            packed_out[:, sb, :] = pk_sb
        P = (Q_rot * c_init.repeat_interleave(gs, dim=1)).view(M, n_grp, gs)
        Wf = W_work.view(M, n_grp, gs)
        inv_sc = ((P * Wf).sum(dim=-1) / (P * P).sum(dim=-1).clamp(min=1e-12)).clamp(min=1e-7)
        inv_eff = _round_inv_scales_qtip(inv_sc, scale_format)
        Q_rot = (P * inv_eff.unsqueeze(-1)).reshape(M, N).contiguous()
        return Q_rot, packed_out, inv_eff

    U_c = U.to(device=W_work.device, dtype=torch.float32).contiguous()
    W_work = W_work.clone()
    I_256 = torch.eye(256, device=W_work.device, dtype=torch.float32)

    for sb, j0 in enumerate(range(0, N, 256)):
        j1 = j0 + 256
        U_sub = U_c[j0:j1, j0:j1].contiguous()
        h_gptq = (1.0 / U_sub.diagonal().clamp(min=1e-6).pow(2)).contiguous()
        Q_sb, pk_sb = _viterbi_sb256(W_work[:, j0:j1], h_gptq, c_init, K, N, j0)
        Q_rot[:, j0:j1] = Q_sb
        packed_out[:, sb, :] = pk_sb
        if j1 < N:
            U_inv = torch.linalg.solve_triangular(U_sub, I_256, upper=True)
            Err_s = torch.mm(W_work[:, j0:j1] - Q_sb, U_inv)
            W_work[:, j1:].addmm_(Err_s, U_c[j0:j1, j1:], beta=1.0, alpha=-1.0)

    del W_work, I_256
    if release_u and U_c.is_cuda:
        U_c.untyped_storage().resize_(0)
    del U_c
    if N >= 12288 and W_rot.is_cuda:
        torch.cuda.empty_cache()

    H_c = H_rot.to(device=W_rot.device, dtype=torch.float32).contiguous()

    if cd_sweeps > 0:
        _run_cd_sweeps_qtip(Q_rot, W_rot, packed_out, c_init, H_c, K, cd_sweeps)

    c_cur = c_init
    n_alt = max(1, int(alt_rounds))
    for _ in range(n_alt):
        Q_rot, c_cur, inv_eff = refine_scales_hessian_qtip(
            W_rot, Q_rot, c_cur, H_c, scale_format=scale_format, sweeps=2
        )
        if cd_sweeps > 0:
            _run_cd_sweeps_qtip(Q_rot, W_rot, packed_out, c_cur, H_c, K, 1)
    if cd_sweeps > 0:
        # Always finish with exact scale polish for the final stored codes
        Q_rot, c_cur, inv_eff = refine_scales_hessian_qtip(
            W_rot, Q_rot, c_cur, H_c, scale_format=scale_format, sweeps=2
        )

    return Q_rot, packed_out, inv_eff


def _fb_decode_qtip_f32(
    packed_u8: torch.Tensor,
    inv_scale: torch.Tensor,
    M: int,
    N: int,
    bits: float = 2.5,
) -> torch.Tensor:
    """Device-agnostic pure-PyTorch exact QTIP decoder matching the HIP kernel bit-for-bit."""
    K = _bits_to_k(bits)
    n_sb = N // 256
    dev = packed_u8.device
    _, lut_unit, _ = build_qtip_gauss_lut_i8()
    lut = lut_unit.to(device=dev, dtype=torch.float32)

    pk = packed_u8.view(M, n_sb, (128 * K) // 8).to(torch.int64)
    if K == 4:
        e = torch.empty((M, n_sb, 128), device=dev, dtype=torch.int64)
        e[..., 0::2] = pk & 0xF
        e[..., 1::2] = (pk >> 4) & 0xF
    elif K == 5:
        pg = pk.view(M, n_sb, 16, 5)
        v = pg[..., 0] | (pg[..., 1] << 8) | (pg[..., 2] << 16) | (pg[..., 3] << 24) | (pg[..., 4] << 32)
        e = torch.stack([((v >> (5 * r)) & 0x1F) for r in range(8)], dim=-1).view(M, n_sb, 128)
    else:
        pg = pk.view(M, n_sb, 32, 3)
        v = pg[..., 0] | (pg[..., 1] << 8) | (pg[..., 2] << 16)
        e = torch.stack([((v >> (6 * r)) & 0x3F) for r in range(4)], dim=-1).view(M, n_sb, 128)

    pad = torch.zeros((M, n_sb, 2), device=dev, dtype=torch.int64)
    ep = torch.cat([pad, e], dim=-1)
    e0 = ep[..., :-2]
    e1 = ep[..., 1:-1]
    e2 = ep[..., 2:]
    prev_s = ((e0 << K) | e1) & 0xFF
    u = (prev_s << K) | e2
    h = (u * 0x9E3779B1) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h = (h ^ (h >> 13)) & 0xFFFFFFFF
    w0 = lut[h & 0xFF]
    w1 = lut[(h >> 8) & 0xFF]
    w = torch.stack([w0, w1], dim=-1).view(M, N)

    if inv_scale.ndim == 2:
        n_grp = inv_scale.size(1)
        sc = inv_scale.to(device=dev, dtype=torch.float32).repeat_interleave(N // n_grp, dim=1)
    else:
        sc = inv_scale.to(device=dev, dtype=torch.float32).reshape(M, 1)
    return w * sc


@torch.no_grad()
def decode_qtip_f32_hip(
    packed_u8: torch.Tensor,
    inv_scale_f32: torch.Tensor,
    M: int,
    N: int,
    bits: float = 2.5,
) -> torch.Tensor:
    K = _bits_to_k(bits)
    n_sb = N // 256
    n_grp = 1 if inv_scale_f32.ndim == 1 else int(inv_scale_f32.size(1))
    sc = inv_scale_f32.to(device=packed_u8.device, dtype=torch.float32).contiguous()
    if not packed_u8.is_cuda:
        return _fb_decode_qtip_f32(packed_u8, sc, M, N, bits=bits)
    suite = get_qtip_suite()
    if suite.backend == "pytorch_fallback":
        return _fb_decode_qtip_f32(packed_u8, sc, M, N, bits=bits)
    lut_u = _get_lut_unit_gpu(packed_u8.device)
    out = torch.empty((M, N), device=packed_u8.device, dtype=torch.float32)
    p_pk = ctypes.c_void_p(packed_u8.data_ptr())
    p_sc = ctypes.c_void_p(sc.data_ptr())
    p_l = ctypes.c_void_p(lut_u.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_M, c_nsb, c_ng = ctypes.c_int(M), ctypes.c_int(n_sb), ctypes.c_int(n_grp)
    params = (ctypes.c_void_p * 7)(
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_l), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_nsb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
    )
    total = M * n_sb * 128
    suite.launch(f"qtip_decode_sb256_k{K}_to_f32", ((total + 255) // 256, 1, 1), (256, 1, 1), params, device_index=packed_u8.device.index)
    return out


def _self_test() -> None:
    import time
    import torch.nn.functional as F
    from .e8_fused_hip import decode_e8_voronoi_f32_hip, pack_e8_voronoi_opt_hip
    from .e8p_hip import decode_e8p12_2bit_f32_hip, pack_e8p12_2bit_opt_hip

    enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    torch.manual_seed(7)
    dev = torch.device("cuda:0")
    suite = get_qtip_suite()
    print(f"Backend: {suite.backend} | cache_hit={suite.cache_hit} | compile_ms={suite.compile_ms:.1f} | load_ms={suite.load_ms:.2f}")

    M, N = 512, 2048
    W = torch.randn(M, N, device=dev, dtype=torch.float32) * 0.05
    H = torch.eye(N, device=dev, dtype=torch.float32)

    _, pk_e12, inv_e12 = pack_e8p12_2bit_opt_hip(W, H, H, group_size=64, cd_sweeps=2, scale_format="strata_u8")
    W_e12 = decode_e8p12_2bit_f32_hip(pk_e12, inv_e12, M, N)
    cos_e12 = float(F.cosine_similarity(W.flatten(), W_e12.flatten(), dim=0).item())
    rel_e12 = float((W - W_e12).norm().item() / W.norm().item())

    _, pk_o3, inv_o3 = pack_e8_voronoi_opt_hip(W, H, H, bits=3, group_size=64, cd_sweeps=2, scale_format="strata_u8")
    W_o3 = decode_e8_voronoi_f32_hip(pk_o3, inv_o3, M, N)
    cos_o3 = float(F.cosine_similarity(W.flatten(), W_o3.flatten(), dim=0).item())
    rel_o3 = float((W - W_o3).norm().item() / W.norm().item())

    print(f"Ref E8P12   (2.0 bpw, 70 B/sb): cos={cos_e12:.5f} rel={100*rel_e12:.2f}%")
    print(f"Ref ODCE8_3B(3.0 bpw,102 B/sb): cos={cos_o3:.5f} rel={100*rel_o3:.2f}%")

    q_cos = {}
    for bits in (2.0, 2.5, 3.0):
        t0 = time.perf_counter()
        Qq, pkq, invq = pack_qtip_opt_hip(W, H, H, bits=bits, group_size=64, cd_sweeps=2, scale_format="strata_u8")
        dt = time.perf_counter() - t0
        dec_g = decode_qtip_f32_hip(pkq, invq, M, N, bits=bits)
        dec_c = _fb_decode_qtip_f32(pkq.cpu(), invq.cpu(), M, N, bits=bits)
        rt = float((Qq - dec_g).abs().max().item())
        cd = float((dec_g.cpu() - dec_c).abs().max().item())
        cos = float(F.cosine_similarity(W.flatten(), dec_g.flatten(), dim=0).item())
        rel = float((W - dec_g).norm().item() / W.norm().item())
        q_cos[bits] = cos
        print(f"QTIP {bits:.1f} bpw ({pkq.shape[-1]+6:3d} B/sb): cos={cos:.5f} rel={100*rel:.2f}% rt={rt:.2e} cpu_diff={cd:.2e} ({dt*1000:.1f} ms)")
        assert rt <= 1e-6 and cd <= 1e-6, f"QTIP {bits} roundtrip failed: rt={rt} cd={cd}"

    assert q_cos[2.0] > cos_e12, f"QTIP-2.0 ({q_cos[2.0]:.5f}) <= E8P12 ({cos_e12:.5f})"
    assert q_cos[2.5] > 0.978, f"QTIP-2.5 ({q_cos[2.5]:.5f}) too low"
    assert q_cos[3.0] > cos_o3, f"QTIP-3.0 ({q_cos[3.0]:.5f}) <= ODCE8_3B ({cos_o3:.5f})"
    print("ALL QTIP (2.0 / 2.5 / 3.0 BPW) KERNEL TESTS PASSED!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.test:
        _self_test()
