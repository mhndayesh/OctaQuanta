"""
e8_fused_hip.py
===============
Native RDNA4 (gfx1201) Fused HIP C++ E8 Lattice & Exact Bijective E8/8E8 Voronoi Kernels,
compiled at runtime via AMD's bundled `hiprtc0715.dll` + `amdhip64_7.dll`
with on-disk `.hsaco` caching (~2 ms reload, zero Visual Studio / zero Triton).

Kernels included in one `.hsaco` module:
  1. `e8_gptq_panel64_f32`           : Panel-64 LDS E8 + local GPTQ (sphere-bounded, benchmark compat).
  2. `e8_voronoi_gptq_panel64_f32`   : Panel-64 LDS GPTQ enforcing exact E8/8E8 Voronoi cell membership
                                       + direct exact B_E8^{-1} 24-bit packing (3 bytes per 8 weights!).
  3. `e8_voronoi_decode_3bit_to_bf16`: Regime 2 fused unpack from 24-bit codes -> reusable BF16 scratch.
  4. `e8_voronoi_decode_3bit_to_f32` : Exact FP32 decode for bit-exact `0.000000` round-trip verification.
  5. `e8_voronoi_gemv_bf16`          : Regime 1 zero-materialization register-only fused GEMV (B <= 8,
                                       0 MiB unpacked matrix written to HBM!).
"""

from __future__ import annotations

import ctypes
import hashlib
import sys
from pathlib import Path
from typing import Optional

import torch

_E8_KERNEL_SRC = r"""
extern "C" {

__device__ __forceinline__ float bf16_to_f(unsigned short h) {
    unsigned int u = ((unsigned int)h) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned short f_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ void nearest_d8_reg(const float x[8], float z[8]) {
    float sum_z = 0.0f;
    float max_abs_diff = -1.0f;
    int max_idx = 0;
    float max_diff = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float zi = rintf(x[i]);
        float d = x[i] - zi;
        float ad = fabsf(d);
        z[i] = zi;
        sum_z += zi;
        if (ad > max_abs_diff) {
            max_abs_diff = ad;
            max_idx = i;
            max_diff = d;
        }
    }
    int si = (int)rintf(sum_z);
    if (si & 1) {
        z[max_idx] += (max_diff >= 0.0f) ? 1.0f : -1.0f;
    }
}

__device__ __forceinline__ void nearest_e8_reg(const float x[8], float p[8]) {
    float p1[8], p2[8], xm[8];
    nearest_d8_reg(x, p1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) xm[i] = x[i] - 0.5f;
    nearest_d8_reg(xm, p2);
    float d1 = 0.0f, d2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p2[i] += 0.5f;
        float e1 = x[i] - p1[i];
        float e2 = x[i] - p2[i];
        d1 += e1 * e1;
        d2 += e2 * e2;
    }
    if (d1 <= d2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) p[i] = p1[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) p[i] = p2[i];
    }
}

__device__ __forceinline__ float vec8_norm2(const float v[8]) {
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s += v[i] * v[i];
    return s;
}

__device__ __forceinline__ void encode_e8_to_3bytes(const float p[8], unsigned char out3[3]) {
    float h = p[7];
    int u7 = (int)rintf(2.0f * h);
    int u6 = (int)rintf(p[6] - h);
    int u5 = (int)rintf(p[5] - h) + u6;
    int u4 = (int)rintf(p[4] - h) + u5;
    int u3 = (int)rintf(p[3] - h) + u4;
    int u2 = (int)rintf(p[2] - h) + u3;
    int u1 = (int)rintf(p[1] - h) + u2;
    int u0 = ((int)rintf(p[0] - h) + u1) / 2;
    unsigned int bits24 = ((unsigned int)(u0 & 7))
                        | ((unsigned int)(u1 & 7) << 3)
                        | ((unsigned int)(u2 & 7) << 6)
                        | ((unsigned int)(u3 & 7) << 9)
                        | ((unsigned int)(u4 & 7) << 12)
                        | ((unsigned int)(u5 & 7) << 15)
                        | ((unsigned int)(u6 & 7) << 18)
                        | ((unsigned int)(u7 & 7) << 21);
    out3[0] = (unsigned char)(bits24 & 0xFFU);
    out3[1] = (unsigned char)((bits24 >> 8) & 0xFFU);
    out3[2] = (unsigned char)((bits24 >> 16) & 0xFFU);
}

__device__ __forceinline__ void decode_3bytes_to_e8(unsigned char b0, unsigned char b1, unsigned char b2, float p[8]) {
    unsigned int bits24 = (unsigned int)b0 | ((unsigned int)b1 << 8) | ((unsigned int)b2 << 16);
    int c0 = (int)(bits24 & 7U);
    int c1 = (int)((bits24 >> 3) & 7U);
    int c2 = (int)((bits24 >> 6) & 7U);
    int c3 = (int)((bits24 >> 9) & 7U);
    int c4 = (int)((bits24 >> 12) & 7U);
    int c5 = (int)((bits24 >> 15) & 7U);
    int c6 = (int)((bits24 >> 18) & 7U);
    int c7 = (int)((bits24 >> 21) & 7U);

    float h = 0.5f * (float)c7;
    float q[8], q8[8], n8[8];
    q[0] = (float)(2 * c0 - c1) + h;
    q[1] = (float)(c1 - c2) + h;
    q[2] = (float)(c2 - c3) + h;
    q[3] = (float)(c3 - c4) + h;
    q[4] = (float)(c4 - c5) + h;
    q[5] = (float)(c5 - c6) + h;
    q[6] = (float)c6 + h;
    q[7] = h;

    #pragma unroll
    for (int i = 0; i < 8; ++i) q8[i] = q[i] * 0.125f;
    nearest_e8_reg(q8, n8);
    #pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = q[i] - 8.0f * n8[i];
}

__device__ __forceinline__ float vec8_dist2(const float a[8], const float b[8]) {
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

__device__ __forceinline__ float vec8_dot(const float a[8], const float b[8]) {
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s += a[i] * b[i];
    return s;
}

__device__ __forceinline__ void try_voronoi_cand_3bit(
    const float y[8],
    const float cand[8],
    float best_p[8],
    unsigned char best_code[3],
    float& best_d2
) {
    unsigned char tc[3];
    float td[8];
    encode_e8_to_3bytes(cand, tc);
    decode_3bytes_to_e8(tc[0], tc[1], tc[2], td);
    float d2 = vec8_dist2(y, td);
    if (d2 < best_d2) {
        best_d2 = d2;
        #pragma unroll
        for (int i = 0; i < 8; ++i) best_p[i] = td[i];
        best_code[0] = tc[0];
        best_code[1] = tc[1];
        best_code[2] = tc[2];
    }
}

__device__ __forceinline__ void nearest_valid_voronoi_3bit(
    const float y[8],
    float p_out[8],
    unsigned char code_out[3]
) {
    float p[8], pd[8];
    unsigned char code[3];
    nearest_e8_reg(y, p);
    encode_e8_to_3bytes(p, code);
    decode_3bytes_to_e8(code[0], code[1], code[2], pd);
    if (vec8_dist2(p, pd) < 1e-6f) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) p_out[i] = pd[i];
        code_out[0] = code[0];
        code_out[1] = code[1];
        code_out[2] = code[2];
        return;
    }

    float best_p[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) best_p[i] = 0.0f;
    unsigned char best_code[3] = {0, 0, 0};
    float best_d2 = vec8_norm2(y);

    try_voronoi_cand_3bit(y, p, best_p, best_code, best_d2);

    // Track 1: Iterative orthogonal Voronoi facet projection (6 iters)
    float v[8], cand[8], c[8], v8[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = y[i];
    for (int it = 0; it < 6; ++it) {
        nearest_e8_reg(v, cand);
        try_voronoi_cand_3bit(y, cand, best_p, best_code, best_d2);
        #pragma unroll
        for (int i = 0; i < 8; ++i) v8[i] = v[i] * 0.125f;
        nearest_e8_reg(v8, c);
        float c2 = vec8_norm2(c);
        if (c2 < 0.5f) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) v8[i] = cand[i] * 0.125f;
            nearest_e8_reg(v8, c);
            c2 = vec8_norm2(c);
        }
        if (c2 < 0.5f) break;
        float dot_vc = vec8_dot(v, c);
        float target = 4.0f * c2 - (0.05f + 0.08f * (float)it);
        float alpha;
        if (dot_vc > target) {
            alpha = (dot_vc - target) / c2;
        } else {
            alpha = (0.15f + 0.10f * (float)it) * rsqrtf(c2);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] -= alpha * c[i];
    }

    // Track 2: Exact ray bisection (7 iters)
    float lo = 0.0f, hi = 1.0f;
    for (int it = 0; it < 7; ++it) {
        float mid = 0.5f * (lo + hi);
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = mid * y[i];
        nearest_e8_reg(v, cand);
        unsigned char tc[3];
        float td[8];
        encode_e8_to_3bytes(cand, tc);
        decode_3bytes_to_e8(tc[0], tc[1], tc[2], td);
        float d2 = vec8_dist2(y, td);
        if (d2 < best_d2) {
            best_d2 = d2;
            #pragma unroll
            for (int i = 0; i < 8; ++i) best_p[i] = td[i];
            best_code[0] = tc[0];
            best_code[1] = tc[1];
            best_code[2] = tc[2];
        }
        if (vec8_dist2(cand, td) < 1e-6f) lo = mid;
        else hi = mid;
    }

    // Track 3: Tangential E8 (D8 subset) root polish around best_p
    int i1 = 0, i2 = 1;
    float a1 = -1.0f, a2 = -1.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float ai = fabsf(y[i] - best_p[i]);
        if (ai > a1) {
            a2 = a1; i2 = i1;
            a1 = ai; i1 = i;
        } else if (ai > a2) {
            a2 = ai; i2 = i;
        }
    }
    const float signs[4][2] = {{1.0f, 1.0f}, {1.0f, -1.0f}, {-1.0f, 1.0f}, {-1.0f, -1.0f}};
    for (int k = 0; k < 4; ++k) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) cand[i] = best_p[i];
        cand[i1] += signs[k][0];
        cand[i2] += signs[k][1];
        try_voronoi_cand_3bit(y, cand, best_p, best_code, best_d2);
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) p_out[i] = best_p[i];
    code_out[0] = best_code[0];
    code_out[1] = best_code[1];
    code_out[2] = best_code[2];
}

// =========================================================================
// Kernel 1: Legacy sphere-bounded Panel-64 E8 GPTQ (benchmark compat)
// =========================================================================
__global__ void e8_gptq_panel64_f32(
    const float* __restrict__ W_in,
    const float* __restrict__ U_sub,
    const float* __restrict__ U_diag_inv,
    const float* __restrict__ c_scale,
    float* __restrict__ Q_out,
    float* __restrict__ Err_scaled,
    int M, int N, int j0, float r2_max
) {
    const int tid = threadIdx.x;
    const int m = blockIdx.x * 64 + tid;

    __shared__ float sh_U[64][64];
    __shared__ float sh_Uinv[8][8][8];
    __shared__ float sh_w[64][65];

    #pragma unroll 4
    for (int r = 0; r < 64; ++r) sh_U[r][tid] = U_sub[r * 64 + tid];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = k * 64 + tid;
        sh_Uinv[idx >> 6][(idx & 63) >> 3][idx & 7] = U_diag_inv[idx];
    }
    __syncthreads();
    if (m >= M) return;

    const float* w_row = W_in + (size_t)m * (size_t)N + j0;
    float* q_row = Q_out + (size_t)m * (size_t)N + j0;
    float* e_row = Err_scaled + (size_t)m * 64;

    #pragma unroll 4
    for (int c = 0; c < 64; ++c) sh_w[tid][c] = w_row[c];

    const float sc = c_scale[m];
    const float inv_sc = 1.0f / sc;
    const float r_lim = sqrtf(r2_max) * 0.985f;
    const float r_safe = sqrtf(r2_max) * 0.85f;

    for (int b = 0; b < 8; ++b) {
        const int base_c = b * 8;
        float x[8], y[8], p[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = sh_w[tid][base_c + i];
            y[i] = x[i] * sc;
        }
        nearest_e8_reg(y, p);
        float r2 = vec8_norm2(p);
        if (r2 > r2_max) {
            for (int it = 0; it < 6 && r2 > r2_max; ++it) {
                float shrink = r_lim * rsqrtf(fmaxf(r2, 1e-12f));
                #pragma unroll
                for (int i = 0; i < 8; ++i) y[i] *= shrink;
                nearest_e8_reg(y, p);
                r2 = vec8_norm2(p);
            }
            if (r2 > r2_max) {
                float shrink = r_safe * rsqrtf(fmaxf(r2, 1e-12f));
                #pragma unroll
                for (int i = 0; i < 8; ++i) y[i] = p[i] * shrink;
                nearest_e8_reg(y, p);
            }
        }
        float err[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float qi = p[i] * inv_sc;
            q_row[base_c + i] = qi;
            err[i] = x[i] - qi;
        }
        float err_s[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc += err[i] * sh_Uinv[b][i][j];
            err_s[j] = acc;
            e_row[base_c + j] = acc;
        }
        for (int c = base_c + 8; c < 64; ++c) {
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc += err_s[i] * sh_U[base_c + i][c];
            sh_w[tid][c] -= acc;
        }
    }
}

// =========================================================================
// Kernel 2: Exact Bijective E8/8E8 Voronoi Panel-64 GPTQ + 24-bit Packer
// =========================================================================
__global__ void e8_voronoi_gptq_panel64_f32(
    const float* __restrict__ W_in,
    const float* __restrict__ U_sub,
    const float* __restrict__ U_diag_inv,
    const float* __restrict__ c_scale,
    float* __restrict__ Q_out,
    float* __restrict__ Err_scaled,
    unsigned char* __restrict__ packed_out, // [M, N/8, 3] raw 24-bit Voronoi codes
    int M, int N, int j0, int n_grp
) {
    const int tid = threadIdx.x;
    const int m = blockIdx.x * 64 + tid;

    __shared__ float sh_U[64][64];
    __shared__ float sh_Uinv[8][8][8];
    __shared__ float sh_w[64][65];

    #pragma unroll 4
    for (int r = 0; r < 64; ++r) sh_U[r][tid] = U_sub[r * 64 + tid];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = k * 64 + tid;
        sh_Uinv[idx >> 6][(idx & 63) >> 3][idx & 7] = U_diag_inv[idx];
    }
    __syncthreads();
    if (m >= M) return;

    const int n_blk = N >> 3;
    const int blk_j0 = j0 >> 3;
    const float* w_row = W_in + (size_t)m * (size_t)N + j0;
    float* q_row = Q_out + (size_t)m * (size_t)N + j0;
    float* e_row = Err_scaled + (size_t)m * 64;
    unsigned char* p_row = packed_out + ((size_t)m * (size_t)n_blk + (size_t)blk_j0) * 3;

    #pragma unroll 4
    for (int c = 0; c < 64; ++c) sh_w[tid][c] = w_row[c];

    const int grp_cols = N / n_grp;
    const int g = j0 / grp_cols;
    const float sc = c_scale[(size_t)m * (size_t)n_grp + (size_t)g];
    const float inv_sc = 1.0f / sc;

    for (int b = 0; b < 8; ++b) {
        const int base_c = b * 8;
        float x[8], y[8], p[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = sh_w[tid][base_c + i];
            y[i] = x[i] * sc;
        }
        unsigned char code3[3];
        nearest_valid_voronoi_3bit(y, p, code3);

        // Direct exact bijective 24-bit code pack (3 raw bytes per 8 weights!)
        p_row[b * 3 + 0] = code3[0];
        p_row[b * 3 + 1] = code3[1];
        p_row[b * 3 + 2] = code3[2];

        float err[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float qi = p[i] * inv_sc;
            q_row[base_c + i] = qi;
            err[i] = x[i] - qi;
        }
        float err_s[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc += err[i] * sh_Uinv[b][i][j];
            err_s[j] = acc;
            e_row[base_c + j] = acc;
        }
        for (int c = base_c + 8; c < 64; ++c) {
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc += err_s[i] * sh_U[base_c + i][c];
            sh_w[tid][c] -= acc;
        }
    }
}

// =========================================================================
// Kernel 2b: Panel-64 Exact Hessian Block Coordinate Descent (3-bit E8/8E8)
// =========================================================================
__global__ void e8_voronoi_cd_panel64_f32(
    float* __restrict__ Q_io,
    const float* __restrict__ G_in,
    const float* __restrict__ H_sub,
    const float* __restrict__ H_inv8,
    const float* __restrict__ c_scale,
    float* __restrict__ Delta_out,
    unsigned char* __restrict__ packed_io,
    int M, int N, int j0, int n_grp
) {
    const int tid = threadIdx.x;
    const int m = blockIdx.x * 64 + tid;

    __shared__ float sh_H[64][64];
    __shared__ float sh_Hinv[8][8][8];
    __shared__ float sh_g[64][65];

    #pragma unroll 4
    for (int r = 0; r < 64; ++r) sh_H[r][tid] = H_sub[r * 64 + tid];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = k * 64 + tid;
        sh_Hinv[idx >> 6][(idx & 63) >> 3][idx & 7] = H_inv8[idx];
    }
    if (m < M) {
        const float* g_row = G_in + (size_t)m * (size_t)N + j0;
        #pragma unroll 4
        for (int c = 0; c < 64; ++c) sh_g[tid][c] = g_row[c];
    }
    __syncthreads();
    if (m >= M) return;

    const int n_blk = N >> 3;
    const int blk_j0 = j0 >> 3;
    float* q_row = Q_io + (size_t)m * (size_t)N + j0;
    float* d_row = Delta_out + (size_t)m * 64;
    unsigned char* p_row = packed_io + ((size_t)m * (size_t)n_blk + (size_t)blk_j0) * 3;

    const int grp_cols = N / n_grp;
    const int g = j0 / grp_cols;
    const float sc = c_scale[(size_t)m * (size_t)n_grp + (size_t)g];
    const float inv_sc = 1.0f / sc;

    for (int b = 0; b < 8; ++b) {
        const int base_c = b * 8;
        float q_old[8], g_b[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_old[i] = q_row[base_c + i];
            g_b[i] = sh_g[tid][base_c + i];
        }

        // Candidate 1: Exact 8x8 block Newton step
        float y1[8], p1[8], d1[8];
        unsigned char c1[3];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float step = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) step += g_b[i] * sh_Hinv[b][i][j];
            y1[j] = (q_old[j] - step) * sc;
        }
        nearest_valid_voronoi_3bit(y1, p1, c1);
        float dL1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) d1[i] = p1[i] * inv_sc - q_old[i];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float hd = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) hd += sh_H[base_c + i][base_c + j] * d1[j];
            dL1 += d1[i] * (2.0f * g_b[i] + hd);
        }

        // Candidate 2: Diagonal Hessian step
        float y2[8], p2[8], d2[8];
        unsigned char c2[3];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float hjj = fmaxf(sh_H[base_c + j][base_c + j], 1e-12f);
            y2[j] = (q_old[j] - g_b[j] / hjj) * sc;
        }
        nearest_valid_voronoi_3bit(y2, p2, c2);
        float dL2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) d2[i] = p2[i] * inv_sc - q_old[i];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float hd = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) hd += sh_H[base_c + i][base_c + j] * d2[j];
            dL2 += d2[i] * (2.0f * g_b[i] + hd);
        }

        float best_dL = (dL1 <= dL2) ? dL1 : dL2;
        if (best_dL < -1e-12f) {
            float best_d[8];
            if (dL1 <= dL2) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    best_d[i] = d1[i];
                    q_row[base_c + i] = p1[i] * inv_sc;
                    d_row[base_c + i] = d1[i];
                }
                p_row[b * 3 + 0] = c1[0];
                p_row[b * 3 + 1] = c1[1];
                p_row[b * 3 + 2] = c1[2];
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    best_d[i] = d2[i];
                    q_row[base_c + i] = p2[i] * inv_sc;
                    d_row[base_c + i] = d2[i];
                }
                p_row[b * 3 + 0] = c2[0];
                p_row[b * 3 + 1] = c2[1];
                p_row[b * 3 + 2] = c2[2];
            }
            for (int c = base_c + 8; c < 64; ++c) {
                float acc = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc += best_d[i] * sh_H[base_c + i][c];
                sh_g[tid][c] += acc;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) d_row[base_c + i] = 0.0f;
        }
    }
}

// =========================================================================
// Kernel 2c: Per-group Diagonal-Hessian-Weighted Optimal Scale Search (3-bit)
// =========================================================================
__global__ void e8_voronoi_opt_scale_3bit_f32(
    const float* __restrict__ W_rot,
    const float* __restrict__ h_diag,
    float* __restrict__ c_scale_out,
    int M, int N, int grp_size
) {
    const int n_grp = N / grp_size;
    const int tid = blockIdx.x * 256 + threadIdx.x;
    const int total = M * n_grp;
    if (tid >= total) return;
    const int m = tid / n_grp;
    const int g = tid - m * n_grp;
    const int col0 = g * grp_size;
    const float* w_grp = W_rot + (size_t)m * (size_t)N + (size_t)col0;
    const float* h_grp = h_diag + col0;

    float sum_sq = 0.0f;
    for (int k = 0; k < grp_size; ++k) sum_sq += w_grp[k] * w_grp[k];
    float rms = sqrtf(fmaxf(sum_sq / (float)grp_size, 1e-16f));

    const float c_grid[7] = {1.45f, 1.65f, 1.85f, 2.05f, 2.25f, 2.45f, 2.70f};
    const int n_blk_grp = grp_size >> 3;
    float best_err = 3.402823466e+38f;
    float best_sc = 1.80f / rms;

    for (int ci = 0; ci < 7; ++ci) {
        float sc = c_grid[ci] / rms;
        float inv_sc = 1.0f / sc;
        float err = 0.0f;
        for (int b = 0; b < n_blk_grp; ++b) {
            int off = b << 3;
            float y[8], p[8];
            unsigned char code[3];
            #pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = w_grp[off + i] * sc;
            nearest_valid_voronoi_3bit(y, p, code);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float d = w_grp[off + i] - p[i] * inv_sc;
                err += h_grp[off + i] * d * d;
            }
        }
        if (err < best_err) {
            best_err = err;
            best_sc = sc;
        }
    }
    c_scale_out[tid] = best_sc;
}

// =========================================================================
// Kernel 3a: Regime-2 Fast Fused 24-bit E8 Voronoi Decode -> BF16 Scratch
// =========================================================================
__global__ void e8_voronoi_decode_3bit_to_bf16(
    const unsigned char* __restrict__ packed_in, // [M, N/8, 3]
    const unsigned short* __restrict__ inv_scale, // [M, n_grp] BF16
    unsigned short* __restrict__ out_bf16,        // [M, N] BF16
    int M, int n_blk, int n_grp
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = M * n_blk;
    if (idx >= total) return;

    const int m = idx / n_blk;
    const int blk_col = idx - m * n_blk;
    const int blk_per_grp = n_blk / n_grp;
    const int g = blk_col / blk_per_grp;
    const float sc = bf16_to_f(inv_scale[(size_t)m * (size_t)n_grp + (size_t)g]);
    const int p_off = idx * 3;
    float p[8];
    decode_3bytes_to_e8(packed_in[p_off], packed_in[p_off + 1], packed_in[p_off + 2], p);

    unsigned short* dst = out_bf16 + ((size_t)idx << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = f_to_bf16(p[i] * sc);
    }
}

// =========================================================================
// Kernel 3b: Exact FP32 Decode for Bit-Exact `0.000000` Round-Trip Audit
// =========================================================================
__global__ void e8_voronoi_decode_3bit_to_f32(
    const unsigned char* __restrict__ packed_in,
    const float* __restrict__ inv_scale,
    float* __restrict__ out_f32,
    int M, int n_blk, int n_grp
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = M * n_blk;
    if (idx >= total) return;

    const int m = idx / n_blk;
    const int blk_col = idx - m * n_blk;
    const int blk_per_grp = n_blk / n_grp;
    const int g = blk_col / blk_per_grp;
    const float sc = inv_scale[(size_t)m * (size_t)n_grp + (size_t)g];
    const int p_off = idx * 3;
    float p[8];
    decode_3bytes_to_e8(packed_in[p_off], packed_in[p_off + 1], packed_in[p_off + 2], p);

    float* dst = out_f32 + ((size_t)idx << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = p[i] * sc;
    }
}

// =========================================================================
// Kernel 4: Regime-1 Zero-Materialization Fused E8 Voronoi GEMV (B <= 8)
//           Decodes 24-bit E8 codes straight into registers & dots with x_rot!
//           ZERO unpacked weight bytes written to HBM!
// =========================================================================
__global__ void e8_voronoi_gemv_bf16(
    const unsigned short* __restrict__ x_rot,     // [B, N] BF16
    const unsigned char* __restrict__ packed_in,  // [M, N/8, 3]
    const unsigned short* __restrict__ inv_scale, // [M] BF16
    unsigned short* __restrict__ y_out,           // [B, M] BF16
    int M, int n_blk
) {
    const int m = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 0..63
    const int N = n_blk << 3;

    const unsigned short* xr = x_rot + (size_t)b * (size_t)N;
    const unsigned char* pr = packed_in + (size_t)m * (size_t)n_blk * 3;

    float acc = 0.0f;
    for (int blk = tid; blk < n_blk; blk += 64) {
        const int p_off = blk * 3;
        float p[8];
        decode_3bytes_to_e8(pr[p_off], pr[p_off + 1], pr[p_off + 2], p);
        const int x_off = blk << 3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc += p[i] * bf16_to_f(xr[x_off + i]);
        }
    }

    __shared__ float sdata[64];
    sdata[tid] = acc;
    __syncthreads();
    if (tid < 32) sdata[tid] += sdata[tid + 32];
    __syncthreads();
    if (tid < 16) sdata[tid] += sdata[tid + 16];
    __syncthreads();
    if (tid < 8)  sdata[tid] += sdata[tid + 8];
    __syncthreads();
    if (tid < 4)  sdata[tid] += sdata[tid + 4];
    __syncthreads();
    if (tid < 2)  sdata[tid] += sdata[tid + 2];
    __syncthreads();
    if (tid == 0) {
        float sum_val = (sdata[0] + sdata[1]) * bf16_to_f(inv_scale[m]);
        y_out[(size_t)b * (size_t)M + m] = f_to_bf16(sum_val);
    }
}

// =========================================================================
// Kernel 5: Matrix-Free Fused Kronecker RHT (DCT-II_m x FWHT_p2 x diag(s))
//           Replaces dense Q matrices with tiny int8 signs!
//           Supports m in {1, 3}, p2 in {1024, 2048, 4096} (dims up to 12288).
// =========================================================================
__global__ void rht_kronecker_bf16(
    const unsigned short* __restrict__ x,      // [B, m*p2] BF16
    const signed char* __restrict__ signs,     // [m*p2] int8 (+1 / -1)
    unsigned short* __restrict__ out,          // [B, m*p2] BF16
    int B, int m, int p2, int inv
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x; // 0..255
    const int dim = m * p2;
    const float inv_sqrt_p2 = rsqrtf((float)p2);

    __shared__ float sh[3][4096];

    const unsigned short* xb = x + (size_t)b * (size_t)dim;
    unsigned short* ob = out + (size_t)b * (size_t)dim;

    // Load into LDS (apply signs on load for forward pass)
    for (int j = tid; j < p2; j += 256) {
        if (inv == 0) {
            for (int r = 0; r < m; ++r) {
                int idx = r * p2 + j;
                sh[r][j] = bf16_to_f(xb[idx]) * (float)signs[idx];
            }
        } else {
            for (int r = 0; r < m; ++r) {
                sh[r][j] = bf16_to_f(xb[r * p2 + j]);
            }
        }
    }
    __syncthreads();

    // Inverse pass: apply DCT-II^T across m before FWHT
    if (inv != 0 && m == 3) {
        const float c00 = 0.5773502691896258f;  // 1/sqrt(3)
        const float c10 = 0.7071067811865475f;  // 1/sqrt(2)
        const float c20 = 0.4082482904638630f;  // 1/sqrt(6)
        const float c21 = -0.8164965809277260f; // -2/sqrt(6)
        for (int j = tid; j < p2; j += 256) {
            float y0 = sh[0][j];
            float y1 = sh[1][j];
            float y2 = sh[2][j];
            sh[0][j] = c00 * y0 + c10 * y1 + c20 * y2;
            sh[1][j] = c00 * y0            + c21 * y2;
            sh[2][j] = c00 * y0 - c10 * y1 + c20 * y2;
        }
        __syncthreads();
    }

    // In-LDS 1D Fast Walsh-Hadamard Transform along p2 (power of 2)
    const int half_p2 = p2 >> 1;
    int step_shift = 0;
    for (int step = 1; step < p2; step <<= 1, ++step_shift) {
        const int mask = step - 1;
        for (int pair_idx = tid; pair_idx < half_p2; pair_idx += 256) {
            int i0 = ((pair_idx >> step_shift) << (step_shift + 1)) | (pair_idx & mask);
            int i1 = i0 + step;
            if (m == 1) {
                float a = sh[0][i0];
                float c = sh[0][i1];
                sh[0][i0] = a + c;
                sh[0][i1] = a - c;
            } else {
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    float a = sh[r][i0];
                    float c = sh[r][i1];
                    sh[r][i0] = a + c;
                    sh[r][i1] = a - c;
                }
            }
        }
        __syncthreads();
    }

    // Store out (forward: apply DCT-II across m; inverse: apply signs)
    for (int j = tid; j < p2; j += 256) {
        if (inv == 0) {
            if (m == 1) {
                ob[j] = f_to_bf16(sh[0][j] * inv_sqrt_p2);
            } else {
                const float c00 = 0.5773502691896258f;  // 1/sqrt(3)
                const float c10 = 0.7071067811865475f;  // 1/sqrt(2)
                const float c20 = 0.4082482904638630f;  // 1/sqrt(6)
                const float c21 = -0.8164965809277260f; // -2/sqrt(6)
                float v0 = sh[0][j] * inv_sqrt_p2;
                float v1 = sh[1][j] * inv_sqrt_p2;
                float v2 = sh[2][j] * inv_sqrt_p2;
                ob[j]            = f_to_bf16(c00 * (v0 + v1 + v2));
                ob[p2 + j]       = f_to_bf16(c10 * (v0 - v2));
                ob[2 * p2 + j]   = f_to_bf16(c20 * (v0 + v2) + c21 * v1);
            }
        } else {
            for (int r = 0; r < m; ++r) {
                int idx = r * p2 + j;
                ob[idx] = f_to_bf16(sh[r][j] * inv_sqrt_p2 * (float)signs[idx]);
            }
        }
    }
}

// =========================================================================
// Kernel 6: Bit-exact OCP FP8 (E4M3FN) blockwise dequant -> FP32
// =========================================================================
__device__ __forceinline__ float fp8_e4m3fn_to_f(unsigned char b) {
    unsigned int s = (b >> 7) & 1U;
    unsigned int e = (b >> 3) & 0xFU;
    unsigned int m = b & 0x7U;
    if (e == 0) {
        float v = (float)m * (1.0f / 512.0f);
        return s ? -v : v;
    }
    if (e == 15 && m == 7) {
        return __uint_as_float(0x7FC00000U);
    }
    unsigned int bits = (s << 31) | ((e + 120U) << 23) | (m << 20);
    return __uint_as_float(bits);
}

__global__ void dequant_fp8_block_to_f32(
    const unsigned char* __restrict__ w_fp8,
    const float* __restrict__ scale_inv,
    float* __restrict__ out_f32,
    int M, int N, int blk_m, int blk_n, int s_cols
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = M * N;
    if (idx >= total) return;
    const int m = idx / N;
    const int n = idx - m * N;
    const float sc = scale_inv[(m / blk_m) * s_cols + (n / blk_n)];
    out_f32[idx] = fp8_e4m3fn_to_f(w_fp8[idx]) * sc;
}

// =========================================================================
// Kernel 7: Bit-exact per-row INT8 dequant -> FP32
// =========================================================================
__global__ void dequant_int8_row_to_f32(
    const signed char* __restrict__ w_i8,
    const float* __restrict__ scale,
    float* __restrict__ out_f32,
    int M, int N
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = M * N;
    if (idx >= total) return;
    const int m = idx / N;
    out_f32[idx] = (float)w_i8[idx] * scale[m];
}

// =========================================================================
// Kernel 8: Compressed INT8 per-row embedding lookup -> BF16
// =========================================================================
__global__ void embed_lookup_int8_bf16(
    const long long* __restrict__ ids,
    const signed char* __restrict__ w_i8,
    const unsigned short* __restrict__ scale_bf16,
    unsigned short* __restrict__ out_bf16,
    int N_tok, int d
) {
    const int tok = blockIdx.x;
    if (tok >= N_tok) return;
    const int tid = threadIdx.x;
    const long long v = ids[tok];
    const float sc = bf16_to_f(scale_bf16[v]);
    const signed char* src = w_i8 + (size_t)v * (size_t)d;
    unsigned short* dst = out_bf16 + (size_t)tok * (size_t)d;
    for (int c = tid; c < d; c += 256) {
        dst[c] = f_to_bf16((float)src[c] * sc);
    }
}

// =========================================================================
// Kernel 9: Chunked INT8 per-row decode -> reusable BF16 scratchpad
// =========================================================================
__global__ void decode_int8_rows_to_bf16(
    const signed char* __restrict__ w_i8,
    const unsigned short* __restrict__ scale_bf16,
    unsigned short* __restrict__ out_bf16,
    int v0, int n_rows, int d
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = n_rows * d;
    if (idx >= total) return;
    const int r = idx / d;
    const float sc = bf16_to_f(scale_bf16[v0 + r]);
    out_bf16[idx] = f_to_bf16((float)w_i8[(size_t)(v0 + r) * (size_t)d + (size_t)(idx - r * d)] * sc);
}

// =========================================================================
// Kernel 10: Regime-1 Zero-Materialization INT8 LM-Head GEMV (B <= 4)
// =========================================================================
__global__ void lm_head_gemv_int8_bf16(
    const unsigned short* __restrict__ x_bf16,     // [B, d]
    const signed char* __restrict__ w_i8,          // [V, d]
    const unsigned short* __restrict__ scale_bf16, // [V]
    unsigned short* __restrict__ out_bf16,         // [B, V]
    int V, int d
) {
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 (4 sub-groups of 32)
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int v = blockIdx.x * 4 + sg;

    __shared__ float sh_x[4096];
    __shared__ float sh_red[4][32];

    const unsigned short* xb = x_bf16 + (size_t)b * (size_t)d;
    for (int c = tid; c < d; c += 128) {
        sh_x[c] = bf16_to_f(xb[c]);
    }
    __syncthreads();

    float acc = 0.0f;
    if (v < V) {
        const signed char* wr = w_i8 + (size_t)v * (size_t)d;
        for (int c = lane; c < d; c += 32) {
            acc += (float)wr[c] * sh_x[c];
        }
    }
    sh_red[sg][lane] = acc;
    __syncthreads();
    if (lane < 16) sh_red[sg][lane] += sh_red[sg][lane + 16];
    __syncthreads();
    if (lane < 8)  sh_red[sg][lane] += sh_red[sg][lane + 8];
    __syncthreads();
    if (lane < 4)  sh_red[sg][lane] += sh_red[sg][lane + 4];
    __syncthreads();
    if (lane < 2)  sh_red[sg][lane] += sh_red[sg][lane + 2];
    __syncthreads();
    if (lane == 0 && v < V) {
        out_bf16[(size_t)b * (size_t)V + (size_t)v] = f_to_bf16((sh_red[sg][0] + sh_red[sg][1]) * bf16_to_f(scale_bf16[v]));
    }
}

// =========================================================================
// Kernel 11: Compressed INT4 group-64 embedding lookup -> BF16
//            Packing: q in [-7..7] stored as nibble (q + 8) in [1..15].
//            2 weights per byte: lo=(b & 0xF)-8, hi=(b >> 4)-8.
// =========================================================================
__global__ void embed_lookup_int4_g64_bf16(
    const long long* __restrict__ ids,
    const unsigned char* __restrict__ w_u4,        // [V, d/2]
    const unsigned short* __restrict__ scales_bf16,// [V, d/64]
    unsigned short* __restrict__ out_bf16,         // [N_tok, d]
    int N_tok, int d
) {
    const int tok = blockIdx.x;
    if (tok >= N_tok) return;
    const int tid = threadIdx.x;
    const long long v = ids[tok];
    const int half_d = d >> 1;
    const int n_grp = d >> 6;
    const unsigned char* src = w_u4 + (size_t)v * (size_t)half_d;
    const unsigned short* sc_row = scales_bf16 + (size_t)v * (size_t)n_grp;
    unsigned short* dst = out_bf16 + (size_t)tok * (size_t)d;

    for (int p = tid; p < half_d; p += 256) {
        int g = p >> 5; // 32 packed bytes = 64 weights
        float sc = bf16_to_f(sc_row[g]);
        unsigned char byte_val = src[p];
        float lo = (float)((int)(byte_val & 0x0FU) - 8) * sc;
        float hi = (float)((int)(byte_val >> 4) - 8) * sc;
        dst[p * 2]     = f_to_bf16(lo);
        dst[p * 2 + 1] = f_to_bf16(hi);
    }
}

// =========================================================================
// Kernel 12: Chunked INT4 group-64 decode -> reusable BF16 scratchpad
// =========================================================================
__global__ void decode_int4_g64_rows_to_bf16(
    const unsigned char* __restrict__ w_u4,
    const unsigned short* __restrict__ scales_bf16,
    unsigned short* __restrict__ out_bf16,
    int v0, int n_rows, int d
) {
    const int half_d = d >> 1;
    const int n_grp = d >> 6;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = n_rows * half_d;
    if (idx >= total) return;
    const int r = idx / half_d;
    const int p = idx - r * half_d;
    const int g = p >> 5;
    const float sc = bf16_to_f(scales_bf16[(size_t)(v0 + r) * (size_t)n_grp + (size_t)g]);
    const unsigned char byte_val = w_u4[(size_t)(v0 + r) * (size_t)half_d + (size_t)p];
    const size_t out_off = (size_t)r * (size_t)d + (size_t)(p * 2);
    out_bf16[out_off]     = f_to_bf16((float)((int)(byte_val & 0x0FU) - 8) * sc);
    out_bf16[out_off + 1] = f_to_bf16((float)((int)(byte_val >> 4) - 8) * sc);
}

// =========================================================================
// Kernel 13: Regime-1 Zero-Materialization INT4 group-64 LM-Head GEMV (B <= 4)
// =========================================================================
__global__ void lm_head_gemv_int4_g64_bf16(
    const unsigned char* __restrict__ w_u4,        // [V, d/2]
    const unsigned short* __restrict__ scales_bf16,// [V, d/64]
    const unsigned short* __restrict__ x_bf16,     // [B, d]
    unsigned short* __restrict__ out_bf16,         // [B, V]
    int V, int d
) {
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 (4 sub-groups of 32)
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int v = blockIdx.x * 4 + sg;
    const int half_d = d >> 1;
    const int n_grp = d >> 6;

    __shared__ float sh_x[4096];
    __shared__ float sh_red[4][32];

    const unsigned short* xb = x_bf16 + (size_t)b * (size_t)d;
    for (int c = tid; c < d; c += 128) {
        sh_x[c] = bf16_to_f(xb[c]);
    }
    __syncthreads();

    float acc = 0.0f;
    if (v < V) {
        const unsigned char* wr = w_u4 + (size_t)v * (size_t)half_d;
        const unsigned short* sc_row = scales_bf16 + (size_t)v * (size_t)n_grp;
        for (int g = 0; g < n_grp; ++g) {
            float sc = bf16_to_f(sc_row[g]);
            unsigned char byte_val = wr[g * 32 + lane];
            int x_base = g * 64 + lane * 2;
            float dot = (float)((int)(byte_val & 0x0FU) - 8) * sh_x[x_base]
                      + (float)((int)(byte_val >> 4) - 8) * sh_x[x_base + 1];
            acc += dot * sc;
        }
    }
    sh_red[sg][lane] = acc;
    __syncthreads();
    if (lane < 16) sh_red[sg][lane] += sh_red[sg][lane + 16];
    __syncthreads();
    if (lane < 8)  sh_red[sg][lane] += sh_red[sg][lane + 8];
    __syncthreads();
    if (lane < 4)  sh_red[sg][lane] += sh_red[sg][lane + 4];
    __syncthreads();
    if (lane < 2)  sh_red[sg][lane] += sh_red[sg][lane + 2];
    __syncthreads();
    if (lane == 0 && v < V) {
        out_bf16[(size_t)b * (size_t)V + (size_t)v] = f_to_bf16(sh_red[sg][0] + sh_red[sg][1]);
    }
}

} // extern "C"
"""


from .odc_hw_backend import CompiledKernelModule, HardwareProfile, apply_hardware_env, detect_hardware

_E8_KERNEL_FUNCS = (
    "e8_gptq_panel64_f32",
    "e8_voronoi_gptq_panel64_f32",
    "e8_voronoi_cd_panel64_f32",
    "e8_voronoi_opt_scale_3bit_f32",
    "e8_voronoi_decode_3bit_to_bf16",
    "e8_voronoi_decode_3bit_to_f32",
    "e8_voronoi_gemv_bf16",
    "rht_kronecker_bf16",
    "dequant_fp8_block_to_f32",
    "dequant_int8_row_to_f32",
    "embed_lookup_int8_bf16",
    "decode_int8_rows_to_bf16",
    "lm_head_gemv_int8_bf16",
    "embed_lookup_int4_g64_bf16",
    "decode_int4_g64_rows_to_bf16",
    "lm_head_gemv_int4_g64_bf16",
)


class _HipE8Suite:
    """Multi-backend kernel suite powered by `odc_hw_backend` (hiprtc / nvrtc / pytorch_fallback)."""

    def __init__(
        self,
        profile: Optional[HardwareProfile] = None,
        force_backend: Optional[str] = None,
        cache_dir: Optional[Path] = None,
    ):
        self.profile = profile if profile is not None else detect_hardware()
        apply_hardware_env(self.profile)
        self.mod = CompiledKernelModule(
            module_name="e8_suite",
            source=_E8_KERNEL_SRC,
            function_names=_E8_KERNEL_FUNCS,
            profile=self.profile,
            cache_dir=cache_dir,
            force_backend=force_backend,
        )
        self.backend = self.mod.backend
        self.funcs = self.mod.funcs

    @property
    def status(self) -> dict:
        return self.mod.status

    def _launch(self, fn_name: str, grid, block, params, device_index: Optional[int] = None) -> None:
        self.mod.launch(fn_name, grid, block, params, device_index=device_index)


_SUITE_CACHE: _HipE8Suite | None = None


def get_e8_suite(force_backend: Optional[str] = None, cache_dir: Optional[Path] = None) -> _HipE8Suite:
    global _SUITE_CACHE
    if force_backend is not None or cache_dir is not None:
        return _HipE8Suite(force_backend=force_backend, cache_dir=cache_dir)
    if _SUITE_CACHE is None:
        _SUITE_CACHE = _HipE8Suite()
    return _SUITE_CACHE


def _use_native(suite: _HipE8Suite, tensor: torch.Tensor, require_bf16: bool = False) -> bool:
    if suite.backend == "pytorch_fallback" or not tensor.is_cuda:
        return False
    if require_bf16 and tensor.dtype != torch.bfloat16:
        return False
    return True


# =========================================================================
# Universal Pure-PyTorch Fallback Helpers (Intel XPU / MPS / CPU / Old GPUs)
# =========================================================================

def _fb_nearest_d8(x: torch.Tensor) -> torch.Tensor:
    z = torch.round(x)
    d = x - z
    s = z.sum(dim=-1)
    odd = (torch.round(s).to(torch.int64) & 1) != 0
    if odd.any():
        idx = d.abs().argmax(dim=-1, keepdim=True)
        chosen = torch.gather(d, -1, idx)
        delta = torch.where(chosen >= 0, torch.ones_like(chosen), -torch.ones_like(chosen))
        z_odd = z.clone()
        z_odd.scatter_add_(-1, idx, delta)
        z = torch.where(odd.unsqueeze(-1), z_odd, z)
    return z


def _fb_nearest_e8(x: torch.Tensor) -> torch.Tensor:
    p1 = _fb_nearest_d8(x)
    p2 = _fb_nearest_d8(x - 0.5) + 0.5
    e1 = ((x - p1) ** 2).sum(dim=-1, keepdim=True)
    e2 = ((x - p2) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(e1 <= e2, p1, p2)


def _fb_decode_e8_voronoi_f32(packed_u8: torch.Tensor, inv_scale: torch.Tensor, M: int, N: int) -> torch.Tensor:
    n_blk = N >> 3
    b = packed_u8.view(M, n_blk, 3).to(torch.int32)
    bits24 = b[:, :, 0] | (b[:, :, 1] << 8) | (b[:, :, 2] << 16)
    c = [(bits24 >> (3 * i)) & 7 for i in range(8)]
    h = 0.5 * c[7].float()
    q = torch.stack([
        (2 * c[0] - c[1]).float() + h,
        (c[1] - c[2]).float() + h,
        (c[2] - c[3]).float() + h,
        (c[3] - c[4]).float() + h,
        (c[4] - c[5]).float() + h,
        (c[5] - c[6]).float() + h,
        c[6].float() + h,
        h,
    ], dim=-1)
    n8 = _fb_nearest_e8(q * 0.125)
    p = q - 8.0 * n8
    if inv_scale.ndim == 2:
        n_grp = inv_scale.size(1)
        sc = inv_scale.float().repeat_interleave(n_blk // n_grp, dim=1).unsqueeze(-1)
    else:
        sc = inv_scale.float().view(M, 1, 1)
    return (p * sc).reshape(M, N)


def _fb_rht_kronecker(x_2d: torch.Tensor, signs_i8: torch.Tensor, m: int, p2: int, inv: int) -> torch.Tensor:
    import math as _m
    orig_dtype = x_2d.dtype
    device = x_2d.device
    B = x_2d.size(0)
    xf = x_2d.float()
    sg = signs_i8.to(device=device, dtype=torch.float32)
    if inv == 0:
        xf = xf * sg.unsqueeze(0)
    sh = xf.view(B, m, p2)
    if inv != 0 and m == 3:
        c00 = 0.5773502691896258
        c10 = 0.7071067811865475
        c20 = 0.4082482904638630
        c21 = -0.8164965809277260
        y0, y1, y2 = sh[:, 0, :], sh[:, 1, :], sh[:, 2, :]
        sh = torch.stack([
            c00 * y0 + c10 * y1 + c20 * y2,
            c00 * y0 + c21 * y2,
            c00 * y0 - c10 * y1 + c20 * y2,
        ], dim=1)
    # 1D FWHT along p2
    h = sh.reshape(B * m, p2)
    step = 1
    while step < p2:
        h = h.view(B * m, -1, 2, step)
        a = h[:, :, 0, :]
        c = h[:, :, 1, :]
        h = torch.stack([a + c, a - c], dim=2).reshape(B * m, p2)
        step <<= 1
    sh = h.view(B, m, p2) * (1.0 / _m.sqrt(p2))
    if inv == 0 and m == 3:
        c00 = 0.5773502691896258
        c10 = 0.7071067811865475
        c20 = 0.4082482904638630
        c21 = -0.8164965809277260
        v0, v1, v2 = sh[:, 0, :], sh[:, 1, :], sh[:, 2, :]
        sh = torch.stack([
            c00 * (v0 + v1 + v2),
            c10 * (v0 - v2),
            c20 * (v0 + v2) + c21 * v1,
        ], dim=1)
    out = sh.reshape(B, m * p2)
    if inv != 0:
        out = out * sg.unsqueeze(0)
    return out.to(orig_dtype)


def _fb_dequant_fp8_block_to_f32(w_fp8_u8_or_f8: torch.Tensor, scale_inv_f32: torch.Tensor, block_size: tuple[int, int]) -> torch.Tensor:
    M, N = w_fp8_u8_or_f8.shape
    wf = w_fp8_u8_or_f8.view(torch.float8_e4m3fn).float() if w_fp8_u8_or_f8.dtype == torch.uint8 else w_fp8_u8_or_f8.float()
    sc = scale_inv_f32.to(device=wf.device, dtype=torch.float32)
    if sc.numel() == 1:
        return wf * sc.reshape(1, 1)
    if sc.ndim == 1 or (sc.ndim == 2 and sc.size(1) == 1 and sc.size(0) == M):
        return wf * sc.view(M, 1)
    bm, bn = int(block_size[0]), int(block_size[1])
    return wf * sc.repeat_interleave(bm, dim=0).repeat_interleave(bn, dim=1)


def _fb_dequant_int8_row_to_f32(w_i8: torch.Tensor, scale_f32: torch.Tensor) -> torch.Tensor:
    return w_i8.float() * scale_f32.to(device=w_i8.device, dtype=torch.float32).view(-1, 1)


def _fb_embed_lookup_int8(ids: torch.Tensor, w_i8: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    rows = w_i8[ids.to(torch.long)].float()
    scs = scale[ids.to(torch.long)].float().unsqueeze(-1)
    return (rows * scs).to(out_dtype)


def _fb_lm_head_int8(x_2d: torch.Tensor, w_i8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out_dtype = x_2d.dtype
    w = (w_i8.float() * scale.float().unsqueeze(1)).to(out_dtype)
    return torch.mm(x_2d, w.t())


def _fb_embed_lookup_int4_g64(ids: torch.Tensor, w_u4: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    orig_shape = ids.shape
    d = w_u4.size(1) * 2
    b = w_u4[ids.to(torch.long)]
    lo = ((b & 0x0F).to(torch.int16) - 8).float()
    hi = ((b >> 4).to(torch.int16) - 8).float()
    w = torch.stack([lo, hi], dim=-1).view(*orig_shape, d // 64, 64)
    sc = scales[ids.to(torch.long)].float().unsqueeze(-1)
    return (w * sc).view(*orig_shape, d).to(out_dtype)


def _fb_lm_head_int4_g64(x_2d: torch.Tensor, w_u4: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    out_dtype = x_2d.dtype
    V = w_u4.size(0)
    d = w_u4.size(1) * 2
    lo = ((w_u4 & 0x0F).to(torch.int16) - 8).float()
    hi = ((w_u4 >> 4).to(torch.int16) - 8).float()
    w = (torch.stack([lo, hi], dim=-1).view(V, d // 64, 64) * scales.float().unsqueeze(-1)).view(V, d).to(out_dtype)
    return torch.mm(x_2d, w.t())


def _preinvert_u_diag8(U: torch.Tensor) -> torch.Tensor:
    N = U.size(0)
    n_blk = N // 8
    idx_base = torch.arange(8, device=U.device)
    blk_offsets = torch.arange(n_blk, device=U.device).view(-1, 1, 1) * 8
    U_diag = U[blk_offsets + idx_base.view(1, 8, 1), blk_offsets + idx_base.view(1, 1, 8)]
    I8 = torch.eye(8, device=U.device, dtype=torch.float32).unsqueeze(0).expand(n_blk, 8, 8)
    return torch.linalg.solve_triangular(U_diag, I8, upper=True).contiguous()


@torch.no_grad()
def gptq_e8_fused_hip(W_rot: torch.Tensor, U: torch.Tensor, r2_max: float, c_scale: torch.Tensor) -> torch.Tensor:
    M, N = W_rot.shape
    assert N % 64 == 0
    suite = get_e8_suite()
    W_work = W_rot.contiguous().clone()
    Q_rot = torch.empty_like(W_work)
    Err_scaled = torch.empty((M, 64), device=W_work.device, dtype=torch.float32)
    c_scale_1d = c_scale.reshape(-1).contiguous()
    U_diag_inv = _preinvert_u_diag8(U)

    for j0 in range(0, N, 64):
        j1 = j0 + 64
        U_sub = U[j0:j1, j0:j1].contiguous()
        U_inv_sub = U_diag_inv[j0 // 8 : j1 // 8].contiguous()
        p_W, p_U, p_Uinv = ctypes.c_void_p(W_work.data_ptr()), ctypes.c_void_p(U_sub.data_ptr()), ctypes.c_void_p(U_inv_sub.data_ptr())
        p_sc, p_Q, p_E = ctypes.c_void_p(c_scale_1d.data_ptr()), ctypes.c_void_p(Q_rot.data_ptr()), ctypes.c_void_p(Err_scaled.data_ptr())
        c_M, c_N, c_j0, c_r2 = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(j0), ctypes.c_float(float(r2_max))
        params = (ctypes.c_void_p * 10)(
            ctypes.cast(ctypes.byref(p_W), ctypes.c_void_p), ctypes.cast(ctypes.byref(p_U), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_Uinv), ctypes.c_void_p), ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_Q), ctypes.c_void_p), ctypes.cast(ctypes.byref(p_E), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p), ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_j0), ctypes.c_void_p), ctypes.cast(ctypes.byref(c_r2), ctypes.c_void_p),
        )
        suite._launch("e8_gptq_panel64_f32", ((M + 63) // 64, 1, 1), (64, 1, 1), params, device_index=W_work.device.index)
        if j1 < N:
            W_work[:, j1:].addmm_(Err_scaled, U[j0:j1, j1:], beta=1.0, alpha=-1.0)
    return Q_rot


def _preinvert_h_diag8(H: torch.Tensor) -> torch.Tensor:
    N = H.size(0)
    n_blk = N // 8
    idx_base = torch.arange(8, device=H.device)
    blk_offsets = torch.arange(n_blk, device=H.device).view(-1, 1, 1) * 8
    H_diag = H[blk_offsets + idx_base.view(1, 8, 1), blk_offsets + idx_base.view(1, 1, 8)]
    return torch.linalg.inv(H_diag).contiguous()


def _parse_c_scale_2d(c_scale: torch.Tensor, M: int, N: int, device: torch.device) -> tuple[torch.Tensor, int]:
    sc = c_scale.to(device=device, dtype=torch.float32)
    if sc.ndim == 1 or (sc.ndim == 2 and sc.size(1) == 1):
        return sc.reshape(M, 1).contiguous(), 1
    assert sc.ndim == 2 and sc.size(0) == M, f"Expected c_scale [{M}, n_grp], got {tuple(sc.shape)}"
    n_grp = int(sc.size(1))
    assert N % n_grp == 0 and (N // n_grp) % 64 == 0, f"group_size={N // n_grp} must be divisible by 64"
    return sc.contiguous(), n_grp


def quantize_strata_subscales_f32(inv_scale_g64: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [M, N//64] inv_scale to exact .strata v1.1 headers (fp16 D + 4x u8 sub-scales)."""
    M, n_grp = inv_scale_g64.shape
    assert n_grp % 4 == 0, f"n_grp={n_grp} must be divisible by 4 for 256-weight superblocks"
    n_sb = n_grp // 4
    half_sc = (0.5 * inv_scale_g64.float()).view(M, n_sb, 4)
    D_f16 = half_sc.amax(dim=-1).clamp(min=1e-7).to(torch.float16)
    D_f32 = D_f16.float()
    u8 = torch.round((half_sc / D_f32.unsqueeze(-1)) * 255.0).clamp(1.0, 255.0).to(torch.uint8)
    inv_scale_eff = (2.0 * D_f32.unsqueeze(-1) * (u8.float() / 255.0)).reshape(M, n_grp).contiguous()
    return inv_scale_eff, D_f16, u8


@torch.no_grad()
def opt_scale_e8_3bit_hip(W_rot: torch.Tensor, h_diag: torch.Tensor, group_size: int = 0) -> torch.Tensor:
    """GPU diagonal-Hessian-weighted optimal scale grid search for 3-bit E8/8E8."""
    M, N = W_rot.shape
    gs = N if group_size <= 0 else int(group_size)
    assert N % gs == 0 and gs % 64 == 0, f"N={N}, group_size={gs} must be divisible by 64"
    n_grp = N // gs
    W_c = W_rot.to(torch.float32).contiguous()
    hd_c = h_diag.to(device=W_c.device, dtype=torch.float32).clamp(min=1e-12).reshape(N).contiguous()
    out = torch.empty((M, n_grp), device=W_c.device, dtype=torch.float32)
    suite = get_e8_suite()
    p_w = ctypes.c_void_p(W_c.data_ptr())
    p_h = ctypes.c_void_p(hd_c.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_M, c_N, c_gs = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(gs)
    params = (ctypes.c_void_p * 6)(
        ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_h), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_gs), ctypes.c_void_p),
    )
    suite._launch("e8_voronoi_opt_scale_3bit_f32", ((M * n_grp + 255) // 256, 1, 1), (256, 1, 1), params, device_index=W_c.device.index)
    return out


@torch.no_grad()
def _round_inv_scales(inv_sc: torch.Tensor, scale_format: str) -> torch.Tensor:
    if scale_format == "fp16":
        return inv_sc.clamp(min=1e-7).to(torch.float16).float().contiguous()
    if scale_format == "bf16":
        return inv_sc.clamp(min=1e-7).to(torch.bfloat16).float().contiguous()
    if scale_format == "strata_u8":
        eff, _, _ = quantize_strata_subscales_f32(inv_sc)
        return eff
    if scale_format == "f32":
        return inv_sc.clamp(min=1e-7).contiguous()
    raise ValueError(f"Unsupported scale_format={scale_format!r}")


@torch.no_grad()
def refine_scales_hessian_e8(
    W_rot: torch.Tensor,
    Q_rot: torch.Tensor,
    c_scale_2d: torch.Tensor,
    H_rot: torch.Tensor,
    scale_format: str = "fp16",
    sweeps: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2-pass Gauss-Seidel Hessian scale refit over frozen E8 lattice codes.
    Returns (Q_rot_new, c_scale_new, inv_scale_eff).
    """
    M, N = W_rot.shape
    n_grp = c_scale_2d.size(1)
    gs = N // n_grp
    H_c = H_rot.to(device=W_rot.device, dtype=torch.float32).contiguous()
    W_f = W_rot.to(device=W_rot.device, dtype=torch.float32)
    P = (Q_rot * c_scale_2d.repeat_interleave(gs, dim=1)).contiguous()
    inv_sc = (1.0 / c_scale_2d.clamp(min=1e-12)).clone()
    Q_cur = Q_rot.clone()
    G = torch.mm(Q_cur - W_f, H_c)

    for _ in range(max(1, int(sweeps))):
        for g in range(n_grp):
            j0 = g * gs
            j1 = j0 + gs
            P_g = P[:, j0:j1]
            G_g = G[:, j0:j1]
            H_gg = H_c[j0:j1, j0:j1]
            num = (P_g * G_g).sum(dim=1)
            den = (torch.mm(P_g, H_gg) * P_g).sum(dim=1).clamp(min=1e-12)
            s_old = inv_sc[:, g]
            s_new = (s_old - num / den).clamp(min=1e-7)
            ds = s_new - s_old
            dL = ds * (2.0 * num + ds * den)
            acc = torch.where(dL < -1e-12, ds, torch.zeros_like(ds))
            if bool((acc != 0).any().item()):
                inv_sc[:, g] = s_old + acc
                Q_cur[:, j0:j1] = P_g * inv_sc[:, g : g + 1]
                G.addmm_(P_g * acc.unsqueeze(1), H_c[j0:j1, :], beta=1.0, alpha=1.0)

    inv_eff = _round_inv_scales(inv_sc, scale_format)
    c_new = (1.0 / inv_eff.clamp(min=1e-12)).contiguous()
    Q_out = (P * inv_eff.repeat_interleave(gs, dim=1)).contiguous()
    return Q_out, c_new, inv_eff


@torch.no_grad()
def _run_cd_sweeps_3bit(
    Q_rot: torch.Tensor,
    W_rot: torch.Tensor,
    packed_out: torch.Tensor,
    c_scale_2d: torch.Tensor,
    H_c: torch.Tensor,
    H_inv8: torch.Tensor,
    cd_sweeps: int,
) -> None:
    if cd_sweeps <= 0:
        return
    M, N = W_rot.shape
    n_grp = c_scale_2d.size(1)
    suite = get_e8_suite()
    G = torch.mm(Q_rot - W_rot.to(device=W_rot.device, dtype=torch.float32), H_c)
    Delta = torch.empty((M, 64), device=W_rot.device, dtype=torch.float32)
    p_Q = ctypes.c_void_p(Q_rot.data_ptr())
    p_G = ctypes.c_void_p(G.data_ptr())
    p_sc = ctypes.c_void_p(c_scale_2d.data_ptr())
    p_D = ctypes.c_void_p(Delta.data_ptr())
    p_pk = ctypes.c_void_p(packed_out.data_ptr())
    c_M, c_N, c_ng = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(n_grp)
    for _ in range(int(cd_sweeps)):
        for j0 in range(0, N, 64):
            j1 = j0 + 64
            H_sub = H_c[j0:j1, j0:j1].contiguous()
            H_inv_sub = H_inv8[j0 // 8 : j1 // 8].contiguous()
            p_Hs = ctypes.c_void_p(H_sub.data_ptr())
            p_Hi = ctypes.c_void_p(H_inv_sub.data_ptr())
            c_j0 = ctypes.c_int(j0)
            params = (ctypes.c_void_p * 11)(
                ctypes.cast(ctypes.byref(p_Q), ctypes.c_void_p), ctypes.cast(ctypes.byref(p_G), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_Hs), ctypes.c_void_p), ctypes.cast(ctypes.byref(p_Hi), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p), ctypes.cast(ctypes.byref(p_D), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p), ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p), ctypes.cast(ctypes.byref(c_j0), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
            )
            suite._launch("e8_voronoi_cd_panel64_f32", ((M + 63) // 64, 1, 1), (64, 1, 1), params, device_index=Q_rot.device.index)
            G.addmm_(Delta, H_c[j0:j1, :], beta=1.0, alpha=1.0)


@torch.no_grad()
def gptq_e8_voronoi_pack_hip(
    W_rot: torch.Tensor,
    U: torch.Tensor,
    c_scale: torch.Tensor,
    H_rot: Optional[torch.Tensor] = None,
    cd_sweeps: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact bijective E8/8E8 Voronoi Panel-64 GPTQ + optional multi-pass Hessian
    Block Coordinate Descent + real 24-bit uint8 packer.
    Supports both 1D per-row `c_scale [M]` and 2D per-group `c_scale [M, n_grp]`.
    Returns (Q_rot_f32 [M, N], packed_u8 [M, N//8, 3]).
    """
    M, N = W_rot.shape
    assert N % 64 == 0, f"N={N} must be divisible by 64"
    suite = get_e8_suite()
    W_work = W_rot.to(torch.float32).contiguous().clone()
    Q_rot = torch.empty_like(W_work)
    Err_scaled = torch.empty((M, 64), device=W_work.device, dtype=torch.float32)
    packed_out = torch.empty((M, N // 8, 3), device=W_work.device, dtype=torch.uint8)
    c_scale_2d, n_grp = _parse_c_scale_2d(c_scale, M, N, W_work.device)
    U_diag_inv = _preinvert_u_diag8(U)

    for j0 in range(0, N, 64):
        j1 = j0 + 64
        U_sub = U[j0:j1, j0:j1].contiguous()
        U_inv_sub = U_diag_inv[j0 // 8 : j1 // 8].contiguous()
        p_W, p_U, p_Uinv = ctypes.c_void_p(W_work.data_ptr()), ctypes.c_void_p(U_sub.data_ptr()), ctypes.c_void_p(U_inv_sub.data_ptr())
        p_sc, p_Q, p_E = ctypes.c_void_p(c_scale_2d.data_ptr()), ctypes.c_void_p(Q_rot.data_ptr()), ctypes.c_void_p(Err_scaled.data_ptr())
        p_pk = ctypes.c_void_p(packed_out.data_ptr())
        c_M, c_N, c_j0, c_ng = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(j0), ctypes.c_int(n_grp)
        params = (ctypes.c_void_p * 11)(
            ctypes.cast(ctypes.byref(p_W), ctypes.c_void_p), ctypes.cast(ctypes.byref(p_U), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_Uinv), ctypes.c_void_p), ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_Q), ctypes.c_void_p), ctypes.cast(ctypes.byref(p_E), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p), ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p), ctypes.cast(ctypes.byref(c_j0), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
        )
        suite._launch("e8_voronoi_gptq_panel64_f32", ((M + 63) // 64, 1, 1), (64, 1, 1), params, device_index=W_rot.device.index)
        if j1 < N:
            W_work[:, j1:].addmm_(Err_scaled, U[j0:j1, j1:], beta=1.0, alpha=-1.0)

    if H_rot is not None and cd_sweeps > 0:
        H_c = H_rot.to(device=W_work.device, dtype=torch.float32).contiguous()
        H_inv8 = _preinvert_h_diag8(H_c)
        _run_cd_sweeps_3bit(Q_rot, W_rot, packed_out, c_scale_2d, H_c, H_inv8, cd_sweeps)
    return Q_rot, packed_out


@torch.no_grad()
def pack_e8_voronoi_opt_hip(
    W_rot: torch.Tensor,
    U: torch.Tensor,
    H_rot: torch.Tensor,
    bits: int = 3,
    group_size: int = 512,
    cd_sweeps: int = 2,
    scale_format: str = "fp16",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified optimal-scale + exact boundary projection + CD + Hessian scale refit packer.
    Returns (Q_rot_f32 [M, N], packed_u8 [M, N//8, bits], inv_scale_eff [M, n_grp]).
    """
    M, N = W_rot.shape
    H_c = H_rot.to(device=W_rot.device, dtype=torch.float32).contiguous()
    h_diag = H_c.diagonal().clamp(min=1e-12)
    if bits == 3:
        c_init = opt_scale_e8_3bit_hip(W_rot, h_diag, group_size=group_size)
        Q_rot, pk_u8 = gptq_e8_voronoi_pack_hip(W_rot, U, c_init, H_rot=H_c, cd_sweeps=cd_sweeps)
        Q_rot, c_new, inv_eff = refine_scales_hessian_e8(W_rot, Q_rot, c_init, H_c, scale_format=scale_format, sweeps=2)
        if cd_sweeps > 0:
            H_inv8 = _preinvert_h_diag8(H_c)
            _run_cd_sweeps_3bit(Q_rot, W_rot, pk_u8, c_new, H_c, H_inv8, 1)
        return Q_rot, pk_u8, inv_eff
    if bits == 2:
        from .e8_2bit_hip import _preinvert_h_diag8 as _p8_2b, _run_cd_sweeps_2bit, gptq_e8_voronoi_pack_2bit_hip, opt_scale_e8_2bit_hip
        c_init = opt_scale_e8_2bit_hip(W_rot, h_diag, group_size=group_size)
        Q_rot, pk_u8 = gptq_e8_voronoi_pack_2bit_hip(W_rot, U, c_init, H_rot=H_c, cd_sweeps=cd_sweeps)
        Q_rot, c_new, inv_eff = refine_scales_hessian_e8(W_rot, Q_rot, c_init, H_c, scale_format=scale_format, sweeps=2)
        if cd_sweeps > 0:
            H_inv8 = _p8_2b(H_c)
            _run_cd_sweeps_2bit(Q_rot, W_rot, pk_u8, c_new, H_c, H_inv8, 1)
        return Q_rot, pk_u8, inv_eff
    raise ValueError(f"bits must be 2 or 3, got {bits}")


@torch.no_grad()
def decode_e8_voronoi_bf16_hip(
    packed_u8: torch.Tensor,
    inv_scale_bf16: torch.Tensor,
    M: int,
    N: int,
    out_bf16: torch.Tensor | None = None,
) -> torch.Tensor:
    """Regime 2: Fast fused 24-bit E8 Voronoi unpack straight into reusable BF16 scratchpad."""
    n_blk = N >> 3
    n_grp = 1 if inv_scale_bf16.ndim == 1 else int(inv_scale_bf16.size(1))
    sc_c = inv_scale_bf16.contiguous()
    if out_bf16 is None:
        out_bf16 = torch.empty((M, N), device=packed_u8.device, dtype=torch.bfloat16)
    suite = get_e8_suite()
    if not _use_native(suite, packed_u8) or out_bf16.dtype != torch.bfloat16:
        out_bf16.copy_(_fb_decode_e8_voronoi_f32(packed_u8, sc_c, M, N).to(out_bf16.dtype))
        return out_bf16
    p_pk = ctypes.c_void_p(packed_u8.data_ptr())
    p_sc = ctypes.c_void_p(sc_c.data_ptr())
    p_out = ctypes.c_void_p(out_bf16.data_ptr())
    c_M, c_nb, c_ng = ctypes.c_int(M), ctypes.c_int(n_blk), ctypes.c_int(n_grp)
    params = (ctypes.c_void_p * 6)(
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_nb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
    )
    total = M * n_blk
    suite._launch("e8_voronoi_decode_3bit_to_bf16", ((total + 255) // 256, 1, 1), (256, 1, 1), params, device_index=packed_u8.device.index)
    return out_bf16


@torch.no_grad()
def decode_e8_voronoi_f32_hip(
    packed_u8: torch.Tensor,
    inv_scale_f32: torch.Tensor,
    M: int,
    N: int,
) -> torch.Tensor:
    """Exact FP32 decode for bit-exact `0.000000` round-trip verification."""
    n_blk = N >> 3
    n_grp = 1 if inv_scale_f32.ndim == 1 else int(inv_scale_f32.size(1))
    sc_c = inv_scale_f32.to(device=packed_u8.device, dtype=torch.float32).contiguous()
    suite = get_e8_suite()
    if not _use_native(suite, packed_u8):
        return _fb_decode_e8_voronoi_f32(packed_u8, sc_c, M, N)
    out_f32 = torch.empty((M, N), device=packed_u8.device, dtype=torch.float32)
    p_pk = ctypes.c_void_p(packed_u8.data_ptr())
    p_sc = ctypes.c_void_p(sc_c.data_ptr())
    p_out = ctypes.c_void_p(out_f32.data_ptr())
    c_M, c_nb, c_ng = ctypes.c_int(M), ctypes.c_int(n_blk), ctypes.c_int(n_grp)
    params = (ctypes.c_void_p * 6)(
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_nb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
    )
    total = M * n_blk
    suite._launch("e8_voronoi_decode_3bit_to_f32", ((total + 255) // 256, 1, 1), (256, 1, 1), params, device_index=packed_u8.device.index)
    return out_f32


@torch.no_grad()
def gemv_e8_voronoi_bf16_hip(
    x_rot_bf16: torch.Tensor,
    packed_u8: torch.Tensor,
    inv_scale_bf16: torch.Tensor,
    M: int,
    N: int,
    out_bf16: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Regime 1: Zero-materialization fused E8 Voronoi GEMV (B <= 8).
    Decodes 24-bit E8 codes straight into registers & dots with x_rot — ZERO unpacked matrix in HBM!
    """
    x_2d = x_rot_bf16.contiguous()
    B = x_2d.size(0)
    n_blk = N >> 3
    if out_bf16 is None:
        out_bf16 = torch.empty((B, M), device=packed_u8.device, dtype=x_2d.dtype)
    suite = get_e8_suite()
    if not _use_native(suite, packed_u8) or x_2d.dtype != torch.bfloat16 or out_bf16.dtype != torch.bfloat16:
        w = _fb_decode_e8_voronoi_f32(packed_u8, inv_scale_bf16, M, N).to(x_2d.dtype)
        torch.mm(x_2d, w.t(), out=out_bf16)
        return out_bf16
    p_x = ctypes.c_void_p(x_2d.data_ptr())
    p_pk = ctypes.c_void_p(packed_u8.data_ptr())
    p_sc = ctypes.c_void_p(inv_scale_bf16.data_ptr())
    p_y = ctypes.c_void_p(out_bf16.data_ptr())
    c_M, c_nb = ctypes.c_int(M), ctypes.c_int(n_blk)
    params = (ctypes.c_void_p * 6)(
        ctypes.cast(ctypes.byref(p_x), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_y), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_nb), ctypes.c_void_p),
    )
    suite._launch("e8_voronoi_gemv_bf16", (M, B, 1), (64, 1, 1), params, device_index=packed_u8.device.index)
    return out_bf16


@torch.no_grad()
def _rht_kronecker_bf16_hip(
    x_2d: torch.Tensor,
    signs_i8: torch.Tensor,
    m: int,
    p2: int,
    inv: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    x_c = x_2d.contiguous()
    B = x_c.size(0)
    suite = get_e8_suite()
    if not _use_native(suite, x_c, require_bf16=True):
        res = _fb_rht_kronecker(x_c, signs_i8, m, p2, inv)
        if out is not None:
            out.copy_(res)
            return out
        return res
    if out is None:
        out = torch.empty_like(x_c)
    p_x = ctypes.c_void_p(x_c.data_ptr())
    p_s = ctypes.c_void_p(signs_i8.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_B, c_m, c_p2, c_inv = ctypes.c_int(B), ctypes.c_int(m), ctypes.c_int(p2), ctypes.c_int(inv)
    params = (ctypes.c_void_p * 7)(
        ctypes.cast(ctypes.byref(p_x), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_B), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_m), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_p2), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_inv), ctypes.c_void_p),
    )
    suite._launch("rht_kronecker_bf16", (B, 1, 1), (256, 1, 1), params, device_index=x_c.device.index)
    return out


@torch.no_grad()
def rht_fwd_bf16_hip(
    x_2d: torch.Tensor,
    signs_i8: torch.Tensor,
    m: int,
    p2: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Matrix-free forward Kronecker RHT: y = (DCT-II_m x FWHT_p2) (signs * x)."""
    return _rht_kronecker_bf16_hip(x_2d, signs_i8, m, p2, inv=0, out=out)


@torch.no_grad()
def rht_inv_bf16_hip(
    y_2d: torch.Tensor,
    signs_i8: torch.Tensor,
    m: int,
    p2: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Matrix-free inverse Kronecker RHT: x = signs * ((DCT-II_m^T x FWHT_p2) y)."""
    return _rht_kronecker_bf16_hip(y_2d, signs_i8, m, p2, inv=1, out=out)


@torch.no_grad()
def dequant_fp8_block_to_f32_hip(
    w_fp8_u8_or_f8: torch.Tensor,
    scale_inv_f32: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact OCP float8_e4m3fn blockwise/rowwise/per-tensor dequant -> FP32 on RDNA4."""
    assert w_fp8_u8_or_f8.ndim == 2
    M, N = w_fp8_u8_or_f8.shape
    w_u8 = w_fp8_u8_or_f8.view(torch.uint8).contiguous()
    sc = scale_inv_f32.to(device=w_u8.device, dtype=torch.float32).contiguous()

    if sc.numel() == 1:
        blk_m, blk_n, s_cols = M, N, 1
    elif sc.ndim == 1 or (sc.ndim == 2 and sc.size(1) == 1 and sc.size(0) == M):
        blk_m, blk_n, s_cols = 1, N, 1
    else:
        assert sc.ndim == 2
        blk_m, blk_n = int(block_size[0]), int(block_size[1])
        s_cols = sc.size(1)

    if out is None:
        out = torch.empty((M, N), device=w_u8.device, dtype=torch.float32)

    suite = get_e8_suite()
    if not _use_native(suite, w_u8):
        res = _fb_dequant_fp8_block_to_f32(w_fp8_u8_or_f8, sc, block_size)
        if out is not None:
            out.copy_(res)
            return out
        return res
    p_w = ctypes.c_void_p(w_u8.data_ptr())
    p_s = ctypes.c_void_p(sc.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_M, c_N = ctypes.c_int(M), ctypes.c_int(N)
    c_bm, c_bn, c_sc = ctypes.c_int(blk_m), ctypes.c_int(blk_n), ctypes.c_int(s_cols)
    params = (ctypes.c_void_p * 8)(
        ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_bm), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_bn), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_sc), ctypes.c_void_p),
    )
    total = M * N
    suite._launch("dequant_fp8_block_to_f32", ((total + 255) // 256, 1, 1), (256, 1, 1), params, device_index=w_u8.device.index)
    return out


@torch.no_grad()
def dequant_int8_row_to_f32_hip(
    w_i8: torch.Tensor,
    scale_f32: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact per-row INT8 dequant -> FP32 on RDNA4."""
    assert w_i8.ndim == 2
    M, N = w_i8.shape
    w_c = w_i8.to(dtype=torch.int8).contiguous()
    sc = scale_f32.to(device=w_c.device, dtype=torch.float32).reshape(-1).contiguous()
    assert sc.numel() == M, f"Expected scale len {M}, got {sc.numel()}"
    if out is None:
        out = torch.empty((M, N), device=w_c.device, dtype=torch.float32)

    suite = get_e8_suite()
    if not _use_native(suite, w_c):
        res = _fb_dequant_int8_row_to_f32(w_c, sc)
        if out is not None:
            out.copy_(res)
            return out
        return res
    p_w = ctypes.c_void_p(w_c.data_ptr())
    p_s = ctypes.c_void_p(sc.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_M, c_N = ctypes.c_int(M), ctypes.c_int(N)
    params = (ctypes.c_void_p * 5)(
        ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
    )
    total = M * N
    suite._launch("dequant_int8_row_to_f32", ((total + 255) // 256, 1, 1), (256, 1, 1), params, device_index=w_c.device.index)
    return out


# =========================================================================
# Python wrappers for compressed tied embeddings / LM-Head (INT8 & INT4-g64)
# =========================================================================

@torch.no_grad()
def embed_lookup_int8_bf16_hip(ids: torch.Tensor, w_i8: torch.Tensor, scale_bf16: torch.Tensor) -> torch.Tensor:
    orig_shape = ids.shape
    ids_flat = ids.to(dtype=torch.long).reshape(-1).contiguous()
    N_tok = ids_flat.numel()
    d = w_i8.size(1)
    suite = get_e8_suite()
    if not _use_native(suite, w_i8) or scale_bf16.dtype != torch.bfloat16:
        return _fb_embed_lookup_int8(ids_flat, w_i8, scale_bf16, scale_bf16.dtype).view(*orig_shape, d)
    out = torch.empty((N_tok, d), device=w_i8.device, dtype=torch.bfloat16)
    p_id = ctypes.c_void_p(ids_flat.data_ptr())
    p_w = ctypes.c_void_p(w_i8.data_ptr())
    p_s = ctypes.c_void_p(scale_bf16.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_N, c_d = ctypes.c_int(N_tok), ctypes.c_int(d)
    params = (ctypes.c_void_p * 6)(
        ctypes.cast(ctypes.byref(p_id), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_d), ctypes.c_void_p),
    )
    suite._launch("embed_lookup_int8_bf16", (N_tok, 1, 1), (256, 1, 1), params, device_index=w_i8.device.index)
    return out.view(*orig_shape, d)


@torch.no_grad()
def lm_head_int8_bf16_hip(
    x_bf16: torch.Tensor,
    w_i8: torch.Tensor,
    scale_bf16: torch.Tensor,
    scratch_bf16: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_shape = x_bf16.shape[:-1]
    x_2d = x_bf16.reshape(-1, x_bf16.size(-1)).contiguous()
    B, d = x_2d.shape
    V = w_i8.size(0)
    suite = get_e8_suite()
    if not _use_native(suite, w_i8) or x_2d.dtype != torch.bfloat16 or scale_bf16.dtype != torch.bfloat16:
        res = _fb_lm_head_int8(x_2d, w_i8, scale_bf16)
        if out is not None:
            out.copy_(res)
            return out.view(*orig_shape, V)
        return res.view(*orig_shape, V)
    if out is None:
        out = torch.empty((B, V), device=w_i8.device, dtype=torch.bfloat16)
    if B <= 4 and d <= 4096:
        p_x = ctypes.c_void_p(x_2d.data_ptr())
        p_w = ctypes.c_void_p(w_i8.data_ptr())
        p_s = ctypes.c_void_p(scale_bf16.data_ptr())
        p_o = ctypes.c_void_p(out.data_ptr())
        c_V, c_d = ctypes.c_int(V), ctypes.c_int(d)
        params = (ctypes.c_void_p * 6)(
            ctypes.cast(ctypes.byref(p_x), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_V), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_d), ctypes.c_void_p),
        )
        suite._launch("lm_head_gemv_int8_bf16", ((V + 3) // 4, B, 1), (128, 1, 1), params, device_index=w_i8.device.index)
    else:
        chunk_rows = scratch_bf16.numel() // d
        assert chunk_rows >= 1
        p_w = ctypes.c_void_p(w_i8.data_ptr())
        p_s = ctypes.c_void_p(scale_bf16.data_ptr())
        c_d = ctypes.c_int(d)
        for v0 in range(0, V, chunk_rows):
            nr = min(chunk_rows, V - v0)
            w_view = scratch_bf16[: nr * d].view(nr, d)
            p_o = ctypes.c_void_p(w_view.data_ptr())
            c_v0, c_nr = ctypes.c_int(v0), ctypes.c_int(nr)
            params = (ctypes.c_void_p * 6)(
                ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_v0), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_nr), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_d), ctypes.c_void_p),
            )
            suite._launch("decode_int8_rows_to_bf16", ((nr * d + 255) // 256, 1, 1), (256, 1, 1), params, device_index=w_i8.device.index)
            torch.mm(x_2d, w_view.t(), out=out[:, v0 : v0 + nr])
    return out.view(*orig_shape, V)


@torch.no_grad()
def embed_lookup_int4_g64_bf16_hip(ids: torch.Tensor, w_u4: torch.Tensor, scales_bf16: torch.Tensor) -> torch.Tensor:
    orig_shape = ids.shape
    ids_flat = ids.to(dtype=torch.long).reshape(-1).contiguous()
    N_tok = ids_flat.numel()
    d = w_u4.size(1) * 2
    suite = get_e8_suite()
    if not _use_native(suite, w_u4) or scales_bf16.dtype != torch.bfloat16:
        return _fb_embed_lookup_int4_g64(ids_flat, w_u4, scales_bf16, scales_bf16.dtype).view(*orig_shape, d)
    out = torch.empty((N_tok, d), device=w_u4.device, dtype=torch.bfloat16)
    p_id = ctypes.c_void_p(ids_flat.data_ptr())
    p_w = ctypes.c_void_p(w_u4.data_ptr())
    p_s = ctypes.c_void_p(scales_bf16.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_N, c_d = ctypes.c_int(N_tok), ctypes.c_int(d)
    params = (ctypes.c_void_p * 6)(
        ctypes.cast(ctypes.byref(p_id), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_d), ctypes.c_void_p),
    )
    suite._launch("embed_lookup_int4_g64_bf16", (N_tok, 1, 1), (256, 1, 1), params, device_index=w_u4.device.index)
    return out.view(*orig_shape, d)


@torch.no_grad()
def lm_head_int4_g64_bf16_hip(
    x_bf16: torch.Tensor,
    w_u4: torch.Tensor,
    scales_bf16: torch.Tensor,
    scratch_bf16: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_shape = x_bf16.shape[:-1]
    x_2d = x_bf16.reshape(-1, x_bf16.size(-1)).contiguous()
    B, d = x_2d.shape
    V = w_u4.size(0)
    suite = get_e8_suite()
    if not _use_native(suite, w_u4) or x_2d.dtype != torch.bfloat16 or scales_bf16.dtype != torch.bfloat16:
        res = _fb_lm_head_int4_g64(x_2d, w_u4, scales_bf16)
        if out is not None:
            out.copy_(res)
            return out.view(*orig_shape, V)
        return res.view(*orig_shape, V)
    if out is None:
        out = torch.empty((B, V), device=w_u4.device, dtype=torch.bfloat16)
    if B <= 4 and d <= 4096:
        p_w = ctypes.c_void_p(w_u4.data_ptr())
        p_s = ctypes.c_void_p(scales_bf16.data_ptr())
        p_x = ctypes.c_void_p(x_2d.data_ptr())
        p_o = ctypes.c_void_p(out.data_ptr())
        c_V, c_d = ctypes.c_int(V), ctypes.c_int(d)
        params = (ctypes.c_void_p * 6)(
            ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_x), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_V), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_d), ctypes.c_void_p),
        )
        suite._launch("lm_head_gemv_int4_g64_bf16", ((V + 3) // 4, B, 1), (128, 1, 1), params, device_index=w_u4.device.index)
    else:
        chunk_rows = scratch_bf16.numel() // d
        assert chunk_rows >= 1
        half_d = d >> 1
        p_w = ctypes.c_void_p(w_u4.data_ptr())
        p_s = ctypes.c_void_p(scales_bf16.data_ptr())
        c_d = ctypes.c_int(d)
        for v0 in range(0, V, chunk_rows):
            nr = min(chunk_rows, V - v0)
            w_view = scratch_bf16[: nr * d].view(nr, d)
            p_o = ctypes.c_void_p(w_view.data_ptr())
            c_v0, c_nr = ctypes.c_int(v0), ctypes.c_int(nr)
            params = (ctypes.c_void_p * 6)(
                ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_v0), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_nr), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_d), ctypes.c_void_p),
            )
            suite._launch("decode_int4_g64_rows_to_bf16", ((nr * half_d + 255) // 256, 1, 1), (256, 1, 1), params, device_index=w_u4.device.index)
            torch.mm(x_2d, w_view.t(), out=out[:, v0 : v0 + nr])
    return out.view(*orig_shape, V)
