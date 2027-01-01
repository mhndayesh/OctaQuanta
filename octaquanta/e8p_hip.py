"""
e8p_hip.py
==========
Native RDNA4 (gfx1201) Fused HIP C++ Kernels for Gaussian-matched 2-bit
`S2_E8P` (`Strata` `kCodeE8P = 7`, exact `70 B / 256 weights`, `2.000 bpw` payload):

  - Byte 0: 8-bit codebook index `idx` (0..255) into the exact `256 x 8`
            non-negative integer magnitude table from `q4_codec.hpp::build_e8p_codebook`.
  - Byte 1: 8-bit sign mask `sg` (`bit j == 1` => negative `-cb[idx][j]`,
            `bit j == 0` => `+cb[idx][j]`).
  - Header (`.strata v1.1` `code 7`): `fp16 D + 4 x u8 u[0..3]` (one per 64 weights).
    Decoded weight is `q * D * (u[g] / 255.0)` — **NO** `0.5x` / `2.0x` factor
    (unlike `ODCE8` codes `9`/`10`, `S2_E8P` stores integer magnitudes directly).

Because `256 x 8` magnitudes fit in just `2 KiB` of L1/LDS, exact global
nearest-neighbor search over all `65,536` lattice points is simply sign
extraction + 256 dot products — zero Voronoi boundary overflow, zero shrinking
or zeroing fallbacks.

Compiled & persistently cached via `odc_hw_backend.CompiledKernelModule`.
"""

from __future__ import annotations

import argparse
import ctypes
import itertools
from typing import Dict, Optional, Tuple

import torch

from .odc_hw_backend import CompiledKernelModule, apply_hardware_env, detect_hardware
from .ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap

_E8P_KERNELS = [
    "e8p_opt_scale_2bit_f32",
    "e8p_gptq_panel64_2bit_f32",
    "e8p_cd_panel64_2bit_f32",
    "e8p_decode_2bit_to_bf16",
    "e8p_decode_2bit_to_f32",
    "e8p12_opt_scale_2bit_f32",
    "e8p12_gptq_panel64_2bit_f32",
    "e8p12_cd_panel64_2bit_f32",
    "e8p12_decode_2bit_to_bf16",
    "e8p12_decode_2bit_to_f32",
]

_E8P_SRC = r"""
extern "C" {

__device__ __forceinline__ float bf16_to_f(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ unsigned short f_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return (unsigned short)(u >> 16);
}

// Exact global nearest-neighbor search over all 65,536 S2_E8P points
// (sign extraction + 256 magnitude dot products from 2 KiB LDS codebook).
__device__ __forceinline__ void nearest_e8p_lds(
    const float y[8],
    const unsigned char sh_cb[256][8],
    const float sh_cb_n2[256],
    float p_out[8],
    unsigned char code_out[2]
) {
    float ay[8];
    unsigned int sg = 0U;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = y[j];
        if (v < 0.0f) {
            sg |= (1U << j);
            ay[j] = -v;
        } else {
            ay[j] = v;
        }
    }

    int best_idx = 0;
    float best_obj = sh_cb_n2[0]; // 0.0f
    for (int idx = 1; idx < 256; ++idx) {
        const unsigned char* c = sh_cb[idx];
        float dot = ay[0] * (float)c[0]
                  + ay[1] * (float)c[1]
                  + ay[2] * (float)c[2]
                  + ay[3] * (float)c[3]
                  + ay[4] * (float)c[4]
                  + ay[5] * (float)c[5]
                  + ay[6] * (float)c[6]
                  + ay[7] * (float)c[7];
        float obj = sh_cb_n2[idx] - 2.0f * dot;
        if (obj < best_obj) {
            best_obj = obj;
            best_idx = idx;
        }
    }

    const unsigned char* bc = sh_cb[best_idx];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float mag = (float)bc[j];
        p_out[j] = ((sg >> j) & 1U) ? -mag : mag;
    }
    code_out[0] = (unsigned char)best_idx;
    code_out[1] = (unsigned char)sg;
}

// =========================================================================
// Kernel 1: Per-group Diagonal-Hessian Optimal Scale Search (S2_E8P 2-bit)
// =========================================================================
__global__ void e8p_opt_scale_2bit_f32(
    const float* __restrict__ W_rot,
    const float* __restrict__ h_diag,
    const unsigned char* __restrict__ cb_u8,
    const float* __restrict__ cb_n2,
    float* __restrict__ c_scale_out,
    int M, int N, int grp_size
) {
    __shared__ unsigned char sh_cb[256][8];
    __shared__ float sh_cb_n2[256];

    const int ltid = threadIdx.x;
    for (int k = ltid; k < 256 * 8; k += 256) {
        sh_cb[k >> 3][k & 7] = cb_u8[k];
    }
    sh_cb_n2[ltid] = cb_n2[ltid];
    __syncthreads();

    const int n_grp = N / grp_size;
    const int tid = blockIdx.x * 256 + ltid;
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

    const float c_grid[9] = {1.05f, 1.20f, 1.35f, 1.50f, 1.65f, 1.80f, 1.95f, 2.15f, 2.35f};
    const int n_blk_grp = grp_size >> 3;
    float best_err = 3.402823466e+38f;
    float best_sc = 1.65f / rms;

    for (int ci = 0; ci < 9; ++ci) {
        float sc = c_grid[ci] / rms;
        float inv_sc = 1.0f / sc;
        float err = 0.0f;
        for (int b = 0; b < n_blk_grp; ++b) {
            int off = b << 3;
            float y[8], p[8];
            unsigned char code[2];
            #pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = w_grp[off + i] * sc;
            nearest_e8p_lds(y, sh_cb, sh_cb_n2, p, code);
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
// Kernel 2: Panel-64 LDS S2_E8P GPTQ Packer (exact 65,536-pt search)
// =========================================================================
__global__ void e8p_gptq_panel64_2bit_f32(
    const float* __restrict__ W_in,
    const float* __restrict__ U_sub,
    const float* __restrict__ U_inv8,
    const float* __restrict__ c_scale,
    const unsigned char* __restrict__ cb_u8,
    const float* __restrict__ cb_n2,
    float* __restrict__ Q_out,
    float* __restrict__ E_out,
    unsigned char* __restrict__ packed_out, // [M, N/8, 2]
    int M, int N, int j0, int n_grp
) {
    __shared__ float sh_U[64][64];
    __shared__ float sh_Uinv[8][8][8];
    __shared__ float sh_w[64][64];
    __shared__ unsigned char sh_cb[256][8];
    __shared__ float sh_cb_n2[256];

    const int tid = threadIdx.x;
    const int row = blockIdx.x * 64 + tid;

    for (int k = tid; k < 64 * 64; k += 64) {
        sh_U[k >> 6][k & 63] = U_sub[k];
    }
    for (int k = tid; k < 8 * 8 * 8; k += 64) {
        sh_Uinv[k >> 6][(k >> 3) & 7][k & 7] = U_inv8[k];
    }
    for (int k = tid; k < 256 * 8; k += 64) {
        sh_cb[k >> 3][k & 7] = cb_u8[k];
    }
    for (int k = tid; k < 256; k += 64) {
        sh_cb_n2[k] = cb_n2[k];
    }
    if (row < M) {
        const float* src = W_in + (size_t)row * (size_t)N + (size_t)j0;
        #pragma unroll
        for (int c = 0; c < 64; ++c) sh_w[tid][c] = src[c];
    }
    __syncthreads();
    if (row >= M) return;

    const int grp_cols = N / n_grp;
    const int g = j0 / grp_cols;
    const float sc = c_scale[(size_t)row * (size_t)n_grp + (size_t)g];
    const float inv_sc = 1.0f / sc;
    float* q_row = Q_out + (size_t)row * (size_t)N + (size_t)j0;
    float* e_row = E_out + (size_t)row * 64;
    unsigned char* p_row = packed_out + ((size_t)row * (size_t)(N >> 3) + (size_t)(j0 >> 3)) * 2;

    for (int b = 0; b < 8; ++b) {
        int base_c = b << 3;
        float x[8], y[8], p[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = sh_w[tid][base_c + i];
            y[i] = x[i] * sc;
        }
        unsigned char code2[2];
        nearest_e8p_lds(y, sh_cb, sh_cb_n2, p, code2);
        p_row[b * 2 + 0] = code2[0];
        p_row[b * 2 + 1] = code2[1];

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
// Kernel 3: Panel-64 Exact Hessian Block Coordinate Descent (S2_E8P 2-bit)
// =========================================================================
__global__ void e8p_cd_panel64_2bit_f32(
    float* __restrict__ Q_io,
    const float* __restrict__ G_in,
    const float* __restrict__ H_sub,
    const float* __restrict__ H_inv8,
    const float* __restrict__ c_scale,
    const unsigned char* __restrict__ cb_u8,
    const float* __restrict__ cb_n2,
    float* __restrict__ Delta_out,
    unsigned char* __restrict__ packed_io,
    int M, int N, int j0, int n_grp
) {
    __shared__ float sh_H[64][64];
    __shared__ float sh_Hinv[8][8][8];
    __shared__ float sh_g[64][65];
    __shared__ unsigned char sh_cb[256][8];
    __shared__ float sh_cb_n2[256];

    const int tid = threadIdx.x;
    const int m = blockIdx.x * 64 + tid;

    #pragma unroll 4
    for (int r = 0; r < 64; ++r) sh_H[r][tid] = H_sub[r * 64 + tid];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = k * 64 + tid;
        sh_Hinv[idx >> 6][(idx & 63) >> 3][idx & 7] = H_inv8[idx];
    }
    for (int k = tid; k < 256 * 8; k += 64) {
        sh_cb[k >> 3][k & 7] = cb_u8[k];
    }
    for (int k = tid; k < 256; k += 64) {
        sh_cb_n2[k] = cb_n2[k];
    }
    if (m < M) {
        const float* g_row = G_in + (size_t)m * (size_t)N + (size_t)j0;
        #pragma unroll 4
        for (int c = 0; c < 64; ++c) sh_g[tid][c] = g_row[c];
    }
    __syncthreads();
    if (m >= M) return;

    const int n_blk = N >> 3;
    const int blk_j0 = j0 >> 3;
    float* q_row = Q_io + (size_t)m * (size_t)N + (size_t)j0;
    float* d_row = Delta_out + (size_t)m * 64;
    unsigned char* p_row = packed_io + ((size_t)m * (size_t)n_blk + (size_t)blk_j0) * 2;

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
        unsigned char c1[2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float step = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) step += g_b[i] * sh_Hinv[b][i][j];
            y1[j] = (q_old[j] - step) * sc;
        }
        nearest_e8p_lds(y1, sh_cb, sh_cb_n2, p1, c1);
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
        unsigned char c2[2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float hjj = fmaxf(sh_H[base_c + j][base_c + j], 1e-12f);
            y2[j] = (q_old[j] - g_b[j] / hjj) * sc;
        }
        nearest_e8p_lds(y2, sh_cb, sh_cb_n2, p2, c2);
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
                p_row[b * 2 + 0] = c1[0];
                p_row[b * 2 + 1] = c1[1];
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    best_d[i] = d2[i];
                    q_row[base_c + i] = p2[i] * inv_sc;
                    d_row[base_c + i] = d2[i];
                }
                p_row[b * 2 + 0] = c2[0];
                p_row[b * 2 + 1] = c2[1];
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
// Kernel 4a: Fast S2_E8P Decode -> BF16
// =========================================================================
__global__ void e8p_decode_2bit_to_bf16(
    const unsigned char* __restrict__ packed_in,
    const unsigned short* __restrict__ inv_scale,
    const unsigned char* __restrict__ cb_u8,
    unsigned short* __restrict__ out_bf16,
    int M, int n_blk, int n_grp
) {
    __shared__ unsigned char sh_cb[256][8];
    const int ltid = threadIdx.x;
    for (int k = ltid; k < 256 * 8; k += 256) {
        sh_cb[k >> 3][k & 7] = cb_u8[k];
    }
    __syncthreads();

    const int idx = blockIdx.x * 256 + ltid;
    const int total = M * n_blk;
    if (idx >= total) return;
    const int m = idx / n_blk;
    const int blk_col = idx - m * n_blk;
    const int blk_per_grp = n_blk / n_grp;
    const int g = blk_col / blk_per_grp;
    const float sc = bf16_to_f(inv_scale[(size_t)m * (size_t)n_grp + (size_t)g]);
    const int p_off = idx * 2;
    const unsigned char c_idx = packed_in[p_off];
    const unsigned int sg = (unsigned int)packed_in[p_off + 1];
    const unsigned char* mag = sh_cb[c_idx];
    unsigned short* dst = out_bf16 + ((size_t)idx << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float q = ((sg >> i) & 1U) ? -(float)mag[i] : (float)mag[i];
        dst[i] = f_to_bf16(q * sc);
    }
}

// =========================================================================
// Kernel 4b: Exact S2_E8P Decode -> FP32
// =========================================================================
__global__ void e8p_decode_2bit_to_f32(
    const unsigned char* __restrict__ packed_in,
    const float* __restrict__ inv_scale,
    const unsigned char* __restrict__ cb_u8,
    float* __restrict__ out_f32,
    int M, int n_blk, int n_grp
) {
    __shared__ unsigned char sh_cb[256][8];
    const int ltid = threadIdx.x;
    for (int k = ltid; k < 256 * 8; k += 256) {
        sh_cb[k >> 3][k & 7] = cb_u8[k];
    }
    __syncthreads();

    const int idx = blockIdx.x * 256 + ltid;
    const int total = M * n_blk;
    if (idx >= total) return;
    const int m = idx / n_blk;
    const int blk_col = idx - m * n_blk;
    const int blk_per_grp = n_blk / n_grp;
    const int g = blk_col / blk_per_grp;
    const float sc = inv_scale[(size_t)m * (size_t)n_grp + (size_t)g];
    const int p_off = idx * 2;
    const unsigned char c_idx = packed_in[p_off];
    const unsigned int sg = (unsigned int)packed_in[p_off + 1];
    const unsigned char* mag = sh_cb[c_idx];
    float* dst = out_f32 + ((size_t)idx << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float q = ((sg >> i) & 1U) ? -(float)mag[i] : (float)mag[i];
        dst[i] = q * sc;
    }
}

// =========================================================================
// Exact QuIP# E8P12: 4*(D8 + 1/2) +/- 1  (65,536 UNIQUE points, 2 KiB LUT)
//   byte 0 = idx (0..255) into 256 smallest-norm odd vectors in {1,3,5,7}^8
//   byte 1 = flags = (sg & 0x7F) | (shift_neg << 7)
//   bit 7 of sg is reconstructed bijectively via parity:
//     bit7 = (popc(sg & 0x7F) ^ cb_par[idx]) & 1
//   q[j] = (sg_j ? -2*cb[idx][j] : +2*cb[idx][j]) + (shift_neg ? -1 : +1)
// =========================================================================
__device__ __forceinline__ void nearest_e8p12_lds(
    const float y[8],
    const unsigned char sh_cb[256][8],
    const unsigned char sh_par[256],
    const float sh_n2[256],
    float p_out[8],
    unsigned char code_out[2]
) {
    float best_d2 = 3.402823466e+38f;
    int best_idx = 0;
    int best_sh = 0;
    unsigned int best_s0 = 0U;

    for (int sh = 0; sh < 2; ++sh) {
        const float sgn_shift = (sh == 0) ? 1.0f : -1.0f;
        float ay[8];
        float t_norm2 = 0.0f;
        unsigned int s0 = 0U;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float t = y[j] - sgn_shift;
            t_norm2 += t * t;
            if (t < 0.0f) {
                s0 |= (1U << j);
                ay[j] = -t;
            } else {
                ay[j] = t;
            }
        }
        const int s0_par = __popc(s0) & 1;

        for (int idx = 0; idx < 256; ++idx) {
            const unsigned char* c = sh_cb[idx];
            float t0 = ay[0] * (float)c[0];
            float t1 = ay[1] * (float)c[1];
            float t2 = ay[2] * (float)c[2];
            float t3 = ay[3] * (float)c[3];
            float t4 = ay[4] * (float)c[4];
            float t5 = ay[5] * (float)c[5];
            float t6 = ay[6] * (float)c[6];
            float t7 = ay[7] * (float)c[7];
            float dot = t0 + t1 + t2 + t3 + t4 + t5 + t6 + t7;
            if (s0_par ^ (int)sh_par[idx]) {
                float mn = fminf(fminf(fminf(t0, t1), fminf(t2, t3)), fminf(fminf(t4, t5), fminf(t6, t7)));
                dot -= 2.0f * mn;
            }
            float d2 = t_norm2 + sh_n2[idx] - 4.0f * dot;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_idx = idx;
                best_sh = sh;
                best_s0 = s0;
            }
        }
    }

    const float sgn_shift = (best_sh == 0) ? 1.0f : -1.0f;
    const unsigned char* bc = sh_cb[best_idx];
    unsigned int sg = best_s0;
    if ((__popc(sg) ^ (int)sh_par[best_idx]) & 1) {
        int flip_j = 0;
        float min_val = 3.402823466e+38f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = fabsf(y[j] - sgn_shift) * (float)bc[j];
            if (v < min_val) {
                min_val = v;
                flip_j = j;
            }
        }
        sg ^= (1U << flip_j);
    }

    code_out[0] = (unsigned char)best_idx;
    code_out[1] = (unsigned char)((sg & 0x7FU) | ((unsigned int)best_sh << 7));
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float mag2 = 2.0f * (float)bc[j];
        p_out[j] = (((sg >> j) & 1U) ? -mag2 : mag2) + sgn_shift;
    }
}

__global__ void e8p12_opt_scale_2bit_f32(
    const float* __restrict__ W_rot,
    const float* __restrict__ h_diag,
    const unsigned char* __restrict__ cb_u8,
    const unsigned char* __restrict__ cb_par,
    const float* __restrict__ cb_n2,
    float* __restrict__ c_scale_out,
    int M, int N, int grp_size
) {
    __shared__ unsigned char sh_cb[256][8];
    __shared__ unsigned char sh_par[256];
    __shared__ float sh_n2[256];

    const int ltid = threadIdx.x;
    for (int k = ltid; k < 256 * 8; k += 256) {
        sh_cb[k >> 3][k & 7] = cb_u8[k];
    }
    sh_par[ltid] = cb_par[ltid];
    sh_n2[ltid] = cb_n2[ltid];
    __syncthreads();

    const int n_grp = N / grp_size;
    const int tid = blockIdx.x * 256 + ltid;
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

    const float c_grid[9] = {3.00f, 3.40f, 3.80f, 4.10f, 4.40f, 4.80f, 5.20f, 5.60f, 6.20f};
    const int n_blk_grp = grp_size >> 3;
    float best_err = 3.402823466e+38f;
    float best_sc = 4.20f / rms;

    for (int ci = 0; ci < 9; ++ci) {
        float sc = c_grid[ci] / rms;
        float inv_sc = 1.0f / sc;
        float err = 0.0f;
        for (int b = 0; b < n_blk_grp; ++b) {
            int off = b << 3;
            float y[8], p[8];
            unsigned char code[2];
            #pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = w_grp[off + i] * sc;
            nearest_e8p12_lds(y, sh_cb, sh_par, sh_n2, p, code);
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

__global__ void e8p12_gptq_panel64_2bit_f32(
    const float* __restrict__ W_in,
    const float* __restrict__ U_sub,
    const float* __restrict__ U_inv8,
    const float* __restrict__ c_scale,
    const unsigned char* __restrict__ cb_u8,
    const unsigned char* __restrict__ cb_par,
    const float* __restrict__ cb_n2,
    float* __restrict__ Q_out,
    float* __restrict__ E_out,
    unsigned char* __restrict__ packed_out,
    int M, int N, int j0, int n_grp
) {
    __shared__ float sh_U[64][64];
    __shared__ float sh_Uinv[8][8][8];
    __shared__ float sh_w[64][64];
    __shared__ unsigned char sh_cb[256][8];
    __shared__ unsigned char sh_par[256];
    __shared__ float sh_n2[256];

    const int tid = threadIdx.x;
    const int row = blockIdx.x * 64 + tid;

    for (int k = tid; k < 64 * 64; k += 64) {
        sh_U[k >> 6][k & 63] = U_sub[k];
    }
    for (int k = tid; k < 8 * 8 * 8; k += 64) {
        sh_Uinv[k >> 6][(k >> 3) & 7][k & 7] = U_inv8[k];
    }
    for (int k = tid; k < 256 * 8; k += 64) {
        sh_cb[k >> 3][k & 7] = cb_u8[k];
    }
    for (int k = tid; k < 256; k += 64) {
        sh_par[k] = cb_par[k];
        sh_n2[k] = cb_n2[k];
    }
    if (row < M) {
        const float* src = W_in + (size_t)row * (size_t)N + (size_t)j0;
        #pragma unroll
        for (int c = 0; c < 64; ++c) sh_w[tid][c] = src[c];
    }
    __syncthreads();
    if (row >= M) return;

    const int grp_cols = N / n_grp;
    const int g = j0 / grp_cols;
    const float sc = c_scale[(size_t)row * (size_t)n_grp + (size_t)g];
    const float inv_sc = 1.0f / sc;
    float* q_row = Q_out + (size_t)row * (size_t)N + (size_t)j0;
    float* e_row = E_out + (size_t)row * 64;
    unsigned char* p_row = packed_out + ((size_t)row * (size_t)(N >> 3) + (size_t)(j0 >> 3)) * 2;

    for (int b = 0; b < 8; ++b) {
        int base_c = b << 3;
        float x[8], y[8], p[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = sh_w[tid][base_c + i];
            y[i] = x[i] * sc;
        }
        unsigned char code2[2];
        nearest_e8p12_lds(y, sh_cb, sh_par, sh_n2, p, code2);
        p_row[b * 2 + 0] = code2[0];
        p_row[b * 2 + 1] = code2[1];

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

__global__ void e8p12_cd_panel64_2bit_f32(
    float* __restrict__ Q_io,
    const float* __restrict__ G_in,
    const float* __restrict__ H_sub,
    const float* __restrict__ H_inv8,
    const float* __restrict__ c_scale,
    const unsigned char* __restrict__ cb_u8,
    const unsigned char* __restrict__ cb_par,
    const float* __restrict__ cb_n2,
    float* __restrict__ Delta_out,
    unsigned char* __restrict__ packed_io,
    int M, int N, int j0, int n_grp
) {
    __shared__ float sh_H[64][64];
    __shared__ float sh_Hinv[8][8][8];
    __shared__ float sh_g[64][65];
    __shared__ unsigned char sh_cb[256][8];
    __shared__ unsigned char sh_par[256];
    __shared__ float sh_n2[256];

    const int tid = threadIdx.x;
    const int m = blockIdx.x * 64 + tid;

    #pragma unroll 4
    for (int r = 0; r < 64; ++r) sh_H[r][tid] = H_sub[r * 64 + tid];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = k * 64 + tid;
        sh_Hinv[idx >> 6][(idx & 63) >> 3][idx & 7] = H_inv8[idx];
    }
    for (int k = tid; k < 256 * 8; k += 64) {
        sh_cb[k >> 3][k & 7] = cb_u8[k];
    }
    for (int k = tid; k < 256; k += 64) {
        sh_par[k] = cb_par[k];
        sh_n2[k] = cb_n2[k];
    }
    if (m < M) {
        const float* g_row = G_in + (size_t)m * (size_t)N + (size_t)j0;
        #pragma unroll 4
        for (int c = 0; c < 64; ++c) sh_g[tid][c] = g_row[c];
    }
    __syncthreads();
    if (m >= M) return;

    const int n_blk = N >> 3;
    const int blk_j0 = j0 >> 3;
    float* q_row = Q_io + (size_t)m * (size_t)N + (size_t)j0;
    float* d_row = Delta_out + (size_t)m * 64;
    unsigned char* p_row = packed_io + ((size_t)m * (size_t)n_blk + (size_t)blk_j0) * 2;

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
        unsigned char c1[2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float step = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) step += g_b[i] * sh_Hinv[b][i][j];
            y1[j] = (q_old[j] - step) * sc;
        }
        nearest_e8p12_lds(y1, sh_cb, sh_par, sh_n2, p1, c1);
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
        unsigned char c2[2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float hjj = fmaxf(sh_H[base_c + j][base_c + j], 1e-12f);
            y2[j] = (q_old[j] - g_b[j] / hjj) * sc;
        }
        nearest_e8p12_lds(y2, sh_cb, sh_par, sh_n2, p2, c2);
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
                p_row[b * 2 + 0] = c1[0];
                p_row[b * 2 + 1] = c1[1];
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    best_d[i] = d2[i];
                    q_row[base_c + i] = p2[i] * inv_sc;
                    d_row[base_c + i] = d2[i];
                }
                p_row[b * 2 + 0] = c2[0];
                p_row[b * 2 + 1] = c2[1];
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

__global__ void e8p12_decode_2bit_to_bf16(
    const unsigned char* __restrict__ packed_in,
    const unsigned short* __restrict__ inv_scale,
    const unsigned char* __restrict__ cb_u8,
    const unsigned char* __restrict__ cb_par,
    unsigned short* __restrict__ out_bf16,
    int M, int n_blk, int n_grp
) {
    __shared__ unsigned char sh_cb[256][8];
    __shared__ unsigned char sh_par[256];
    const int ltid = threadIdx.x;
    for (int k = ltid; k < 256 * 8; k += 256) {
        sh_cb[k >> 3][k & 7] = cb_u8[k];
    }
    sh_par[ltid] = cb_par[ltid];
    __syncthreads();

    const int idx = blockIdx.x * 256 + ltid;
    const int total = M * n_blk;
    if (idx >= total) return;
    const int m = idx / n_blk;
    const int blk_col = idx - m * n_blk;
    const int blk_per_grp = n_blk / n_grp;
    const int g = blk_col / blk_per_grp;
    const float sc = bf16_to_f(inv_scale[(size_t)m * (size_t)n_grp + (size_t)g]);
    const int p_off = idx * 2;
    const unsigned char c_idx = packed_in[p_off];
    const unsigned int flags = (unsigned int)packed_in[p_off + 1];
    const unsigned int sg7 = flags & 0x7FU;
    const float sgn_shift = (flags & 0x80U) ? -1.0f : 1.0f;
    const unsigned int bit7 = (__popc(sg7) ^ (unsigned int)sh_par[c_idx]) & 1U;
    const unsigned int sg = sg7 | (bit7 << 7);
    const unsigned char* mag = sh_cb[c_idx];
    unsigned short* dst = out_bf16 + ((size_t)idx << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float mag2 = 2.0f * (float)mag[i];
        float q = (((sg >> i) & 1U) ? -mag2 : mag2) + sgn_shift;
        dst[i] = f_to_bf16(q * sc);
    }
}

__global__ void e8p12_decode_2bit_to_f32(
    const unsigned char* __restrict__ packed_in,
    const float* __restrict__ inv_scale,
    const unsigned char* __restrict__ cb_u8,
    const unsigned char* __restrict__ cb_par,
    float* __restrict__ out_f32,
    int M, int n_blk, int n_grp
) {
    __shared__ unsigned char sh_cb[256][8];
    __shared__ unsigned char sh_par[256];
    const int ltid = threadIdx.x;
    for (int k = ltid; k < 256 * 8; k += 256) {
        sh_cb[k >> 3][k & 7] = cb_u8[k];
    }
    sh_par[ltid] = cb_par[ltid];
    __syncthreads();

    const int idx = blockIdx.x * 256 + ltid;
    const int total = M * n_blk;
    if (idx >= total) return;
    const int m = idx / n_blk;
    const int blk_col = idx - m * n_blk;
    const int blk_per_grp = n_blk / n_grp;
    const int g = blk_col / blk_per_grp;
    const float sc = inv_scale[(size_t)m * (size_t)n_grp + (size_t)g];
    const int p_off = idx * 2;
    const unsigned char c_idx = packed_in[p_off];
    const unsigned int flags = (unsigned int)packed_in[p_off + 1];
    const unsigned int sg7 = flags & 0x7FU;
    const float sgn_shift = (flags & 0x80U) ? -1.0f : 1.0f;
    const unsigned int bit7 = (__popc(sg7) ^ (unsigned int)sh_par[c_idx]) & 1U;
    const unsigned int sg = sg7 | (bit7 << 7);
    const unsigned char* mag = sh_cb[c_idx];
    float* dst = out_f32 + ((size_t)idx << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float mag2 = 2.0f * (float)mag[i];
        float q = (((sg >> i) & 1U) ? -mag2 : mag2) + sgn_shift;
        dst[i] = q * sc;
    }
}

} // extern "C"
"""

_E8P_SUITE = None
_CB_CPU_CACHE: Optional[torch.Tensor] = None
_CB_DEV_CACHE: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]] = {}
_CB12_CPU_CACHE: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
_CB12_DEV_CACHE: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def build_e8p_codebook_u8() -> torch.Tensor:
    """Exact port of `strata::q4lite::build_e8p_codebook` from `q4_codec.hpp`.
    Returns `[256, 8]` `torch.uint8` tensor of non-negative integer magnitudes.
    """
    global _CB_CPU_CACHE
    if _CB_CPU_CACHE is not None:
        return _CB_CPU_CACHE

    rows = []
    rows.append([0, 0, 0, 0, 0, 0, 0, 0])
    for a in range(8):
        for b in range(a + 1, 8):
            v = [0] * 8
            v[a] = 2
            v[b] = 2
            rows.append(v)
    rows.append([1, 1, 1, 1, 1, 1, 1, 1])
    for a in range(8):
        v = [0] * 8
        v[a] = 4
        rows.append(v)
    for a in range(8):
        for b in range(a + 1, 8):
            for c in range(b + 1, 8):
                for d in range(c + 1, 8):
                    v = [0] * 8
                    v[a] = v[b] = v[c] = v[d] = 2
                    rows.append(v)
    for a in range(8):
        v = [1] * 8
        v[a] = 3
        rows.append(v)
    for a in range(8):
        for b in range(a + 1, 8):
            for c in range(b + 1, 8):
                for d in range(c + 1, 8):
                    for e in range(d + 1, 8):
                        for f in range(e + 1, 8):
                            v = [0] * 8
                            v[a] = v[b] = v[c] = v[d] = v[e] = v[f] = 2
                            rows.append(v)
    for a in range(8):
        for b in range(a + 1, 8):
            v = [1] * 8
            v[a] = 3
            v[b] = 3
            rows.append(v)
    for p4 in range(8):
        rem = [i for i in range(8) if i != p4]
        for i in range(7):
            for j in range(i + 1, 7):
                if ((p4 + rem[i] + rem[j]) % 2) == 0:
                    v = [0] * 8
                    v[p4] = 4
                    v[rem[i]] = 2
                    v[rem[j]] = 2
                    rows.append(v)
    assert len(rows) == 256, f"Expected 256 E8P codebook entries, got {len(rows)}"
    _CB_CPU_CACHE = torch.tensor(rows, dtype=torch.uint8).contiguous()
    return _CB_CPU_CACHE


def _get_e8p_cb_gpu(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (device.type, int(device.index if device.index is not None else 0))
    cached = _CB_DEV_CACHE.get(key)
    if cached is not None:
        return cached
    cb_u8 = build_e8p_codebook_u8().to(device=device).contiguous()
    cb_n2 = (cb_u8.float() ** 2).sum(dim=1).contiguous()
    _CB_DEV_CACHE[key] = (cb_u8, cb_n2)
    return cb_u8, cb_n2


def build_e8p12_codebook_u8() -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact QuIP# E8P12 base codebook: 256 smallest-norm odd vectors in {1,3,5,7}^8.
    Returns `(cb256_u8 [256, 8], cb256_par_u8 [256])` where
    `par[idx] = XOR_{j=0..7} ((cb[idx][j] >> 1) & 1)` encodes the `2*(D8+1/2)` sign parity.
    """
    global _CB12_CPU_CACHE
    if _CB12_CPU_CACHE is not None:
        return _CB12_CPU_CACHE
    cands = []
    for v in itertools.product((1, 3, 5, 7), repeat=8):
        n2 = sum(t * t for t in v)
        if n2 <= 48:
            cands.append((n2, v))
    cands.sort()
    assert len(cands) >= 256
    rows = [v for _, v in cands[:256]]
    cb_u8 = torch.tensor(rows, dtype=torch.uint8).contiguous()
    par = []
    for v in rows:
        p = 0
        for t in v:
            p ^= (t >> 1) & 1
        par.append(p)
    cb_par = torch.tensor(par, dtype=torch.uint8).contiguous()
    _CB12_CPU_CACHE = (cb_u8, cb_par)
    return _CB12_CPU_CACHE


def _get_e8p12_cb_gpu(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, int(device.index if device.index is not None else 0))
    cached = _CB12_DEV_CACHE.get(key)
    if cached is not None:
        return cached
    cb_cpu, par_cpu = build_e8p12_codebook_u8()
    cb_u8 = cb_cpu.to(device=device).contiguous()
    cb_par = par_cpu.to(device=device).contiguous()
    cb_n2 = ((2.0 * cb_u8.float()) ** 2).sum(dim=1).contiguous()
    _CB12_DEV_CACHE[key] = (cb_u8, cb_par, cb_n2)
    return cb_u8, cb_par, cb_n2


def get_e8p_suite():
    global _E8P_SUITE
    if _E8P_SUITE is None:
        hw = detect_hardware()
        apply_hardware_env(hw)
        _E8P_SUITE = CompiledKernelModule(
            module_name="e8p_2bit_suite",
            source=_E8P_SRC,
            function_names=_E8P_KERNELS,
            profile=hw,
        )
    return _E8P_SUITE


def _preinvert_u_diag8(U: torch.Tensor) -> torch.Tensor:
    N = U.size(0)
    nb = N >> 3
    idx_base = torch.arange(8, device=U.device)
    blk_offsets = torch.arange(nb, device=U.device).view(-1, 1, 1) * 8
    U_diag = U[blk_offsets + idx_base.view(1, 8, 1), blk_offsets + idx_base.view(1, 1, 8)]
    I8 = torch.eye(8, device=U.device, dtype=torch.float32).unsqueeze(0).expand(nb, 8, 8)
    return torch.linalg.solve_triangular(U_diag, I8, upper=True).contiguous()


def _preinvert_h_diag8(H: torch.Tensor) -> torch.Tensor:
    N = H.size(0)
    nb = N >> 3
    idx_base = torch.arange(8, device=H.device)
    blk_offsets = torch.arange(nb, device=H.device).view(-1, 1, 1) * 8
    H_diag = H[blk_offsets + idx_base.view(1, 8, 1), blk_offsets + idx_base.view(1, 1, 8)]
    return torch.linalg.inv(H_diag).contiguous()


def _parse_c_scale_2d(c_scale: torch.Tensor, M: int, N: int, device: torch.device) -> Tuple[torch.Tensor, int]:
    sc = c_scale.to(device=device, dtype=torch.float32)
    if sc.ndim == 1 or (sc.ndim == 2 and sc.size(1) == 1):
        return sc.reshape(M, 1).contiguous(), 1
    assert sc.ndim == 2 and sc.size(0) == M, f"Expected c_scale [{M}, n_grp], got {tuple(sc.shape)}"
    n_grp = int(sc.size(1))
    assert N % n_grp == 0 and (N // n_grp) % 64 == 0, f"group_size={N // n_grp} must be divisible by 64"
    return sc.contiguous(), n_grp


def quantize_e8p_strata_subscales_f32(
    inv_scale_2d: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `.strata v1.1` `code 7` (`S2_E8P`) superblock header quantizer:
    `fp16 D + 4 x u8 u[0..3]` per 256-weight superblock (4 groups of 64 weights).

    Unlike `ODCE8` codes 9/10, `S2_E8P` decodes integer magnitudes directly,
    so `eff = D_f16 * (u8 / 255.0)` with NO `0.5x` / `2.0x` factor.
    """
    M, n_grp = inv_scale_2d.shape
    assert n_grp % 4 == 0, f"strata_u8 requires n_grp divisible by 4, got {n_grp}"
    n_sb = n_grp // 4
    inv4 = inv_scale_2d.float().reshape(M, n_sb, 4).clamp(min=1e-7)
    D_f16 = inv4.amax(dim=-1).clamp(min=1e-7).to(torch.float16)
    D_f32 = D_f16.float()
    u8 = torch.round((inv4 / D_f32.unsqueeze(-1).clamp(min=1e-12)) * 255.0).clamp(1.0, 255.0).to(torch.uint8)
    inv_scale_eff = (D_f32.unsqueeze(-1) * (u8.float() / 255.0)).reshape(M, n_grp).contiguous()
    return inv_scale_eff, D_f16, u8


@torch.no_grad()
def _round_inv_scales_e8p(inv_sc: torch.Tensor, scale_format: str) -> torch.Tensor:
    if scale_format == "fp16":
        return inv_sc.clamp(min=1e-7).to(torch.float16).float().contiguous()
    if scale_format == "bf16":
        return inv_sc.clamp(min=1e-7).to(torch.bfloat16).float().contiguous()
    if scale_format == "strata_u8":
        eff, _, _ = quantize_e8p_strata_subscales_f32(inv_sc)
        return eff
    if scale_format == "f32":
        return inv_sc.clamp(min=1e-7).contiguous()
    raise ValueError(f"Unsupported scale_format={scale_format!r}")


def _fb_nearest_e8p(y: torch.Tensor, cb_f: torch.Tensor, cb_n2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch fallback for exact 65,536-pt S2_E8P nearest-neighbor search.
    `y`: [..., 8] float32. Returns `(p [..., 8] float32, code [..., 2] uint8)`.
    """
    orig = y.shape[:-1]
    yf = y.reshape(-1, 8)
    neg = yf < 0.0
    ay = yf.abs()
    obj = cb_n2.unsqueeze(0) - 2.0 * torch.mm(ay, cb_f.t())
    idx = obj.argmin(dim=1)
    mag = cb_f[idx]
    p = torch.where(neg, -mag, mag)
    bits = (1 << torch.arange(8, device=y.device, dtype=torch.int32)).unsqueeze(0)
    sg = (neg.to(torch.int32) * bits).sum(dim=1).to(torch.uint8)
    code = torch.stack([idx.to(torch.uint8), sg], dim=-1)
    return p.reshape(*orig, 8), code.reshape(*orig, 2)


def _fb_nearest_e8p12(
    y: torch.Tensor, cb_f: torch.Tensor, cb_par: torch.Tensor, cb_n2: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch fallback for exact 65,536-pt QuIP# E8P12 nearest-neighbor search."""
    orig = y.shape[:-1]
    yf = y.reshape(-1, 8)
    cb2 = cb_f * 2.0
    cb2_n2 = cb_n2
    best_obj = torch.full((yf.size(0),), float("inf"), device=y.device, dtype=torch.float32)
    best_p = torch.empty_like(yf)
    best_idx = torch.zeros((yf.size(0),), device=y.device, dtype=torch.uint8)
    best_flags = torch.zeros((yf.size(0),), device=y.device, dtype=torch.uint8)
    bits8 = (1 << torch.arange(8, device=y.device, dtype=torch.int32)).unsqueeze(0)
    cb_par_i = cb_par.to(torch.int32)
    for is_neg in (0, 1):
        shift = -1.0 if is_neg else 1.0
        ys = yf - shift
        neg = ys < 0.0
        ay = ys.abs()
        # Include parity-mismatch flip penalty before argmin (exact match to native HIP kernel)
        dots = torch.mm(ay, cb2.t())
        sg_raw = (neg.to(torch.int32) * bits8).sum(dim=1)
        pc = neg.to(torch.int32).sum(dim=1) & 1
        mismatch = (pc.unsqueeze(1) ^ cb_par_i.unsqueeze(0)).bool()
        if mismatch.any():
            min_prod = (ay.unsqueeze(1) * cb2.unsqueeze(0)).amin(dim=2)
            dots = torch.where(mismatch, dots - 2.0 * min_prod, dots)
        obj = cb2_n2.unsqueeze(0) - 2.0 * dots
        idx = obj.argmin(dim=1)
        need_flip = (pc ^ cb_par_i[idx]).bool()
        if need_flip.any():
            # Flip coordinate with minimal penalty: 2 * |ys[j]| * cb2[idx, j]
            c_sel = cb2[idx]
            pen = 2.0 * ay * c_sel
            fj = pen.argmin(dim=1)
            sg_fix = sg_raw ^ (1 << fj)
            sg_raw = torch.where(need_flip, sg_fix, sg_raw)
        neg_f = ((sg_raw.unsqueeze(1) & bits8) != 0)
        mag = cb2[idx]
        p = torch.where(neg_f, -mag, mag) + shift
        err = (yf - p).pow(2).sum(dim=1)
        better = err < best_obj
        if better.any():
            best_obj = torch.where(better, err, best_obj)
            best_p = torch.where(better.unsqueeze(1), p, best_p)
            best_idx = torch.where(better, idx.to(torch.uint8), best_idx)
            flags = ((sg_raw & 0x7F) | (is_neg << 7)).to(torch.uint8)
            best_flags = torch.where(better, flags, best_flags)
    code = torch.stack([best_idx, best_flags], dim=-1)
    return best_p.reshape(*orig, 8), code.reshape(*orig, 2)


def _fb_opt_scale_e8p(W_rot: torch.Tensor, h_diag: torch.Tensor, gs: int, is_e8p12: bool = False) -> torch.Tensor:
    M, N = W_rot.shape
    n_grp = N // gs
    Wg = W_rot.to(torch.float32).reshape(M, n_grp, gs)
    hg = h_diag.to(device=Wg.device, dtype=torch.float32).clamp(min=1e-12).reshape(n_grp, gs)
    rms = Wg.pow(2).mean(dim=-1).clamp(min=1e-16).sqrt()
    if is_e8p12:
        cb_u8, cb_par, cb_n2 = _get_e8p12_cb_gpu(Wg.device)
        c_grid = (1.60, 1.90, 2.20, 2.50, 2.80, 3.10, 3.40, 3.80, 4.20)
        best_sc = (2.80 / rms).clone()
    else:
        cb_u8, cb_n2 = _get_e8p_cb_gpu(Wg.device)
        cb_par = None
        c_grid = (1.05, 1.20, 1.35, 1.50, 1.65, 1.80, 1.95, 2.15, 2.35)
        best_sc = (1.65 / rms).clone()
    cb_f = cb_u8.to(device=Wg.device, dtype=torch.float32)
    cb_n2 = cb_n2.to(device=Wg.device, dtype=torch.float32)
    if cb_par is not None:
        cb_par = cb_par.to(device=Wg.device)
    best_err = torch.full((M, n_grp), float("inf"), device=Wg.device, dtype=torch.float32)
    for c in c_grid:
        sc = c / rms
        inv_sc = 1.0 / sc
        y = (Wg * sc.unsqueeze(-1)).reshape(M, n_grp, gs // 8, 8)
        if is_e8p12:
            p, _ = _fb_nearest_e8p12(y, cb_f, cb_par, cb_n2)
        else:
            p, _ = _fb_nearest_e8p(y, cb_f, cb_n2)
        d = Wg - p.reshape(M, n_grp, gs) * inv_sc.unsqueeze(-1)
        err = (d.pow(2) * hg.unsqueeze(0)).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_sc = torch.where(better, sc, best_sc)
    return best_sc.contiguous()


def _fb_gptq_e8p_pack(
    W_rot: torch.Tensor,
    U: torch.Tensor,
    c_2d: torch.Tensor,
    n_grp: int,
    H_rot: Optional[torch.Tensor],
    cd_sweeps: int,
    is_e8p12: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    M, N = W_rot.shape
    gs = N // n_grp
    W_work = W_rot.to(torch.float32).contiguous().clone()
    Q_rot = torch.empty_like(W_work)
    packed_out = torch.empty((M, N >> 3, 2), device=W_work.device, dtype=torch.uint8)
    U_c = U.to(device=W_work.device, dtype=torch.float32).contiguous()
    if is_e8p12:
        cb_u8, cb_par, cb_n2 = _get_e8p12_cb_gpu(W_work.device)
    else:
        cb_u8, cb_n2 = _get_e8p_cb_gpu(W_work.device)
        cb_par = None
    cb_f = cb_u8.to(device=W_work.device, dtype=torch.float32)
    cb_n2 = cb_n2.to(device=W_work.device, dtype=torch.float32)
    if cb_par is not None:
        cb_par = cb_par.to(device=W_work.device)
    for b in range(0, N, 8):
        b1 = b + 8
        g = b // gs
        sc = c_2d[:, g : g + 1]
        inv_sc = 1.0 / sc
        xb = W_work[:, b:b1]
        yb = xb * sc
        if is_e8p12:
            pb, code = _fb_nearest_e8p12(yb, cb_f, cb_par, cb_n2)
        else:
            pb, code = _fb_nearest_e8p(yb, cb_f, cb_n2)
        qb = pb * inv_sc
        Q_rot[:, b:b1] = qb
        packed_out[:, b >> 3, :] = code
        if b1 < N:
            U_bb = U_c[b:b1, b:b1]
            err = torch.linalg.solve_triangular(U_bb.t(), (xb - qb).t(), upper=False).t()
            W_work[:, b1:].addmm_(err, U_c[b:b1, b1:], beta=1.0, alpha=-1.0)
    if H_rot is not None and cd_sweeps > 0:
        H_c = H_rot.to(device=W_work.device, dtype=torch.float32).contiguous()
        hd = H_c.diagonal().clamp(min=1e-12)
        G = torch.mm(Q_rot - W_rot.to(device=W_work.device, dtype=torch.float32), H_c)
        for _ in range(int(cd_sweeps)):
            for b in range(0, N, 8):
                b1 = b + 8
                g = b // gs
                sc = c_2d[:, g : g + 1]
                inv_sc = 1.0 / sc
                xb = Q_rot[:, b:b1] - G[:, b:b1] / hd[b:b1].unsqueeze(0)
                if is_e8p12:
                    pb, code = _fb_nearest_e8p12(xb * sc, cb_f, cb_par, cb_n2)
                else:
                    pb, code = _fb_nearest_e8p(xb * sc, cb_f, cb_n2)
                qb = pb * inv_sc
                D = qb - Q_rot[:, b:b1]
                H_bb = H_c[b:b1, b:b1]
                dL = (D * (2.0 * G[:, b:b1] + torch.mm(D, H_bb))).sum(dim=1)
                mask = (dL < -1e-12).unsqueeze(1)
                D_acc = torch.where(mask, D, torch.zeros_like(D))
                Q_rot[:, b:b1] = torch.where(mask, qb, Q_rot[:, b:b1])
                packed_out[:, b >> 3, :] = torch.where(mask, code, packed_out[:, b >> 3, :])
                G.addmm_(D_acc, H_c[b:b1, :], beta=1.0, alpha=1.0)
    return Q_rot, packed_out


@torch.no_grad()
def opt_scale_e8p_2bit_hip(W_rot: torch.Tensor, h_diag: torch.Tensor, group_size: int = 0) -> torch.Tensor:
    """Diagonal-Hessian-weighted optimal scale grid search for 2-bit S2_E8P (HIP/CUDA + PyTorch fallback)."""
    M, N = W_rot.shape
    gs = N if group_size <= 0 else int(group_size)
    assert N % gs == 0 and gs % 64 == 0, f"N={N}, group_size={gs} must be divisible by 64"
    n_grp = N // gs
    W_c = W_rot.to(torch.float32).contiguous()
    hd_c = h_diag.to(device=W_c.device, dtype=torch.float32).clamp(min=1e-12).reshape(N).contiguous()
    suite = get_e8p_suite()
    if suite.backend == "pytorch_fallback" or not W_c.is_cuda:
        return _fb_opt_scale_e8p(W_c, hd_c, gs, is_e8p12=False)
    cb_u8, cb_n2 = _get_e8p_cb_gpu(W_c.device)
    out = torch.empty((M, n_grp), device=W_c.device, dtype=torch.float32)
    p_w = ctypes.c_void_p(W_c.data_ptr())
    p_h = ctypes.c_void_p(hd_c.data_ptr())
    p_cb = ctypes.c_void_p(cb_u8.data_ptr())
    p_n2 = ctypes.c_void_p(cb_n2.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_M, c_N, c_gs = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(gs)
    params = (ctypes.c_void_p * 8)(
        ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_h), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_cb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_n2), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_gs), ctypes.c_void_p),
    )
    suite.launch("e8p_opt_scale_2bit_f32", ((M * n_grp + 255) // 256, 1, 1), (256, 1, 1), params, device_index=W_rot.device.index)
    return out


@torch.no_grad()
def _run_cd_sweeps_e8p(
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
    cb_u8, cb_n2 = _get_e8p_cb_gpu(W_rot.device)
    suite = get_e8p_suite()
    G = torch.mm(Q_rot - W_rot.to(device=W_rot.device, dtype=torch.float32), H_c)
    Delta = torch.empty((M, 64), device=W_rot.device, dtype=torch.float32)
    p_Q = ctypes.c_void_p(Q_rot.data_ptr())
    p_G = ctypes.c_void_p(G.data_ptr())
    p_sc = ctypes.c_void_p(c_scale_2d.data_ptr())
    p_cb = ctypes.c_void_p(cb_u8.data_ptr())
    p_n2 = ctypes.c_void_p(cb_n2.data_ptr())
    p_D = ctypes.c_void_p(Delta.data_ptr())
    p_pk = ctypes.c_void_p(packed_out.data_ptr())
    c_M, c_N, c_ng = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(n_grp)
    for _ in range(int(cd_sweeps)):
        for j0 in range(0, N, 64):
            j1 = j0 + 64
            H_sub = H_c[j0:j1, j0:j1].contiguous()
            H_inv_sub = H_inv8[j0 >> 3 : j1 >> 3].contiguous()
            p_Hs = ctypes.c_void_p(H_sub.data_ptr())
            p_Hi = ctypes.c_void_p(H_inv_sub.data_ptr())
            c_j0 = ctypes.c_int(j0)
            params = (ctypes.c_void_p * 13)(
                ctypes.cast(ctypes.byref(p_Q), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_G), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_Hs), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_Hi), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_cb), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_n2), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_D), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_j0), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
            )
            suite.launch("e8p_cd_panel64_2bit_f32", ((M + 63) // 64, 1, 1), (64, 1, 1), params, device_index=Q_rot.device.index)
            G.addmm_(Delta, H_c[j0:j1, :], beta=1.0, alpha=1.0)


@torch.no_grad()
def gptq_e8p_pack_2bit_hip(
    W_rot: torch.Tensor,
    U: torch.Tensor,
    c_scale: torch.Tensor,
    H_rot: Optional[torch.Tensor] = None,
    cd_sweeps: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact S2_E8P Panel-64 GPTQ + optional multi-pass Hessian Block CD."""
    M, N = W_rot.shape
    assert N % 64 == 0
    W_work = W_rot.to(torch.float32).contiguous().clone()
    Q_rot = torch.empty_like(W_work)
    Err_scaled = torch.empty((M, 64), device=W_work.device, dtype=torch.float32)
    packed_out = torch.empty((M, N >> 3, 2), device=W_work.device, dtype=torch.uint8)
    c_2d, n_grp = _parse_c_scale_2d(c_scale, M, N, W_work.device)
    U_c = U.to(device=W_work.device, dtype=torch.float32).contiguous()
    suite = get_e8p_suite()
    if suite.backend == "pytorch_fallback" or not W_work.is_cuda:
        return _fb_gptq_e8p_pack(W_work, U_c, c_2d, n_grp, H_rot, cd_sweeps, is_e8p12=False)
    U_diag_inv = _preinvert_u_diag8(U_c)
    cb_u8, cb_n2 = _get_e8p_cb_gpu(W_work.device)

    for j0 in range(0, N, 64):
        j1 = j0 + 64
        U_sub = U_c[j0:j1, j0:j1].contiguous()
        U_inv_sub = U_diag_inv[j0 >> 3 : j1 >> 3].contiguous()
        p_W = ctypes.c_void_p(W_work.data_ptr())
        p_U = ctypes.c_void_p(U_sub.data_ptr())
        p_Ui = ctypes.c_void_p(U_inv_sub.data_ptr())
        p_sc = ctypes.c_void_p(c_2d.data_ptr())
        p_cb = ctypes.c_void_p(cb_u8.data_ptr())
        p_n2 = ctypes.c_void_p(cb_n2.data_ptr())
        p_Q = ctypes.c_void_p(Q_rot.data_ptr())
        p_E = ctypes.c_void_p(Err_scaled.data_ptr())
        p_pk = ctypes.c_void_p(packed_out.data_ptr())
        c_M, c_N, c_j0, c_ng = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(j0), ctypes.c_int(n_grp)
        params = (ctypes.c_void_p * 13)(
            ctypes.cast(ctypes.byref(p_W), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_U), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_Ui), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_cb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_n2), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_Q), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_E), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_j0), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
        )
        suite.launch("e8p_gptq_panel64_2bit_f32", ((M + 63) // 64, 1, 1), (64, 1, 1), params, device_index=W_work.device.index)
        if j1 < N:
            W_work[:, j1:].addmm_(Err_scaled, U_c[j0:j1, j1:], beta=1.0, alpha=-1.0)

    if H_rot is not None and cd_sweeps > 0:
        H_c = H_rot.to(device=W_work.device, dtype=torch.float32).contiguous()
        H_inv8 = _preinvert_h_diag8(H_c)
        _run_cd_sweeps_e8p(Q_rot, W_rot, packed_out, c_2d, H_c, H_inv8, cd_sweeps)
    return Q_rot, packed_out


@torch.no_grad()
def refine_scales_hessian_e8p(
    W_rot: torch.Tensor,
    Q_rot: torch.Tensor,
    c_scale_2d: torch.Tensor,
    H_rot: torch.Tensor,
    scale_format: str = "strata_u8",
    sweeps: int = 2,
    tile_groups: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2-pass blocked-G Gauss-Seidel Hessian scale refit over frozen S2_E8P codes.
    Returns `(Q_rot_new, c_scale_new, inv_scale_eff)`.
    """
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
    inv_eff = _round_inv_scales_e8p(inv_sc, scale_format)
    c_new = (1.0 / inv_eff.clamp(min=1e-12)).contiguous()
    Q_out = (P * inv_eff.repeat_interleave(gs, dim=1)).contiguous()
    del P
    return Q_out, c_new, inv_eff


@torch.no_grad()
def pack_e8p_2bit_opt_hip(
    W_rot: torch.Tensor,
    U: torch.Tensor,
    H_rot: torch.Tensor,
    group_size: int = 64,
    cd_sweeps: int = 2,
    scale_format: str = "strata_u8",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified optimal-scale + exact 65,536-pt S2_E8P GPTQ + CD + Hessian scale refit.
    Returns `(Q_rot_f32 [M, N], packed_u8 [M, N//8, 2], inv_scale_eff [M, n_grp])`.
    """
    H_c = H_rot.to(device=W_rot.device, dtype=torch.float32).contiguous()
    h_diag = H_c.diagonal().clamp(min=1e-12)
    c_init = opt_scale_e8p_2bit_hip(W_rot, h_diag, group_size=group_size)
    Q_rot, pk_u8 = gptq_e8p_pack_2bit_hip(W_rot, U, c_init, H_rot=H_c, cd_sweeps=cd_sweeps)
    Q_rot, c_new, inv_eff = refine_scales_hessian_e8p(
        W_rot, Q_rot, c_init, H_c, scale_format=scale_format, sweeps=2
    )
    if cd_sweeps > 0:
        H_inv8 = _preinvert_h_diag8(H_c)
        _run_cd_sweeps_e8p(Q_rot, W_rot, pk_u8, c_new, H_c, H_inv8, 1)
    return Q_rot, pk_u8, inv_eff


def _fb_decode_e8p_2bit_f32(
    packed_u8: torch.Tensor,
    inv_scale: torch.Tensor,
    M: int,
    N: int,
) -> torch.Tensor:
    """Device-agnostic pure-PyTorch S2_E8P decoder matching `q4_codec.hpp` bit-for-bit."""
    n_blk = N >> 3
    dev = packed_u8.device
    cb = build_e8p_codebook_u8().to(device=dev, dtype=torch.float32)
    pk = packed_u8.view(M, n_blk, 2).long()
    idx = pk[..., 0]
    sg = pk[..., 1]
    mag = cb[idx]  # [M, n_blk, 8]
    bit_pos = torch.arange(8, device=dev, dtype=torch.long).view(1, 1, 8)
    is_neg = ((sg.unsqueeze(-1) >> bit_pos) & 1) != 0
    q = torch.where(is_neg, -mag, mag)
    if inv_scale.ndim == 2:
        n_grp = inv_scale.size(1)
        sc = inv_scale.to(device=dev, dtype=torch.float32).repeat_interleave(n_blk // n_grp, dim=1).unsqueeze(-1)
    else:
        sc = inv_scale.to(device=dev, dtype=torch.float32).reshape(M, 1, 1)
    return (q * sc).reshape(M, N)


@torch.no_grad()
def decode_e8p_2bit_bf16_hip(
    packed_u8: torch.Tensor,
    inv_scale_bf16: torch.Tensor,
    M: int,
    N: int,
    out_bf16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    n_blk = N >> 3
    n_grp = 1 if inv_scale_bf16.ndim == 1 else int(inv_scale_bf16.size(1))
    sc_c = inv_scale_bf16.contiguous()
    if out_bf16 is None:
        out_bf16 = torch.empty((M, N), device=packed_u8.device, dtype=torch.bfloat16)
    suite = get_e8p_suite()
    if suite.backend == "pytorch_fallback" or not packed_u8.is_cuda or out_bf16.dtype != torch.bfloat16:
        out_bf16.copy_(_fb_decode_e8p_2bit_f32(packed_u8, sc_c, M, N).to(out_bf16.dtype))
        return out_bf16
    cb_u8, _ = _get_e8p_cb_gpu(packed_u8.device)
    p_pk = ctypes.c_void_p(packed_u8.data_ptr())
    p_sc = ctypes.c_void_p(sc_c.data_ptr())
    p_cb = ctypes.c_void_p(cb_u8.data_ptr())
    p_out = ctypes.c_void_p(out_bf16.data_ptr())
    c_M, c_nb, c_ng = ctypes.c_int(M), ctypes.c_int(n_blk), ctypes.c_int(n_grp)
    params = (ctypes.c_void_p * 7)(
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_cb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_nb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
    )
    suite.launch(
        "e8p_decode_2bit_to_bf16",
        ((M * n_blk + 255) // 256, 1, 1),
        (256, 1, 1),
        params,
        device_index=packed_u8.device.index,
    )
    return out_bf16


@torch.no_grad()
def decode_e8p_2bit_f32_hip(
    packed_u8: torch.Tensor,
    inv_scale_f32: torch.Tensor,
    M: int,
    N: int,
) -> torch.Tensor:
    n_blk = N >> 3
    n_grp = 1 if inv_scale_f32.ndim == 1 else int(inv_scale_f32.size(1))
    sc = inv_scale_f32.to(device=packed_u8.device, dtype=torch.float32).contiguous()
    suite = get_e8p_suite()
    if suite.backend == "pytorch_fallback" or not packed_u8.is_cuda:
        return _fb_decode_e8p_2bit_f32(packed_u8, sc, M, N)
    cb_u8, _ = _get_e8p_cb_gpu(packed_u8.device)
    out_f = torch.empty((M, N), device=packed_u8.device, dtype=torch.float32)
    p_pk = ctypes.c_void_p(packed_u8.data_ptr())
    p_sc = ctypes.c_void_p(sc.data_ptr())
    p_cb = ctypes.c_void_p(cb_u8.data_ptr())
    p_out = ctypes.c_void_p(out_f.data_ptr())
    c_M, c_nb, c_ng = ctypes.c_int(M), ctypes.c_int(n_blk), ctypes.c_int(n_grp)
    params = (ctypes.c_void_p * 7)(
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_cb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_nb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
    )
    suite.launch(
        "e8p_decode_2bit_to_f32",
        ((M * n_blk + 255) // 256, 1, 1),
        (256, 1, 1),
        params,
        device_index=packed_u8.device.index,
    )
    return out_f


# =========================================================================
# Exact QuIP# E8P12 Python Wrappers (65,536 UNIQUE points, 2 KiB LUT)
# =========================================================================
@torch.no_grad()
def opt_scale_e8p12_2bit_hip(W_rot: torch.Tensor, h_diag: torch.Tensor, group_size: int = 0) -> torch.Tensor:
    """Diagonal-Hessian-weighted optimal scale grid search for 2-bit QuIP# E8P12 (HIP/CUDA + PyTorch fallback)."""
    M, N = W_rot.shape
    gs = N if group_size <= 0 else int(group_size)
    assert N % gs == 0 and gs % 64 == 0, f"N={N}, group_size={gs} must be divisible by 64"
    n_grp = N // gs
    W_c = W_rot.to(torch.float32).contiguous()
    hd_c = h_diag.to(device=W_c.device, dtype=torch.float32).clamp(min=1e-12).reshape(N).contiguous()
    suite = get_e8p_suite()
    if suite.backend == "pytorch_fallback" or not W_c.is_cuda:
        return _fb_opt_scale_e8p(W_c, hd_c, gs, is_e8p12=True)
    cb_u8, cb_par, cb_n2 = _get_e8p12_cb_gpu(W_c.device)
    out = torch.empty((M, n_grp), device=W_c.device, dtype=torch.float32)
    p_w = ctypes.c_void_p(W_c.data_ptr())
    p_h = ctypes.c_void_p(hd_c.data_ptr())
    p_cb = ctypes.c_void_p(cb_u8.data_ptr())
    p_pr = ctypes.c_void_p(cb_par.data_ptr())
    p_n2 = ctypes.c_void_p(cb_n2.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_M, c_N, c_gs = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(gs)
    params = (ctypes.c_void_p * 9)(
        ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_h), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_cb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_pr), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_n2), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_gs), ctypes.c_void_p),
    )
    suite.launch("e8p12_opt_scale_2bit_f32", ((M * n_grp + 255) // 256, 1, 1), (256, 1, 1), params, device_index=W_rot.device.index)
    return out


@torch.no_grad()
def _run_cd_sweeps_e8p12(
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
    cb_u8, cb_par, cb_n2 = _get_e8p12_cb_gpu(W_rot.device)
    suite = get_e8p_suite()
    G = torch.mm(Q_rot - W_rot.to(device=W_rot.device, dtype=torch.float32), H_c)
    Delta = torch.empty((M, 64), device=W_rot.device, dtype=torch.float32)
    p_Q = ctypes.c_void_p(Q_rot.data_ptr())
    p_G = ctypes.c_void_p(G.data_ptr())
    p_sc = ctypes.c_void_p(c_scale_2d.data_ptr())
    p_cb = ctypes.c_void_p(cb_u8.data_ptr())
    p_pr = ctypes.c_void_p(cb_par.data_ptr())
    p_n2 = ctypes.c_void_p(cb_n2.data_ptr())
    p_D = ctypes.c_void_p(Delta.data_ptr())
    p_pk = ctypes.c_void_p(packed_out.data_ptr())
    c_M, c_N, c_ng = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(n_grp)
    for _ in range(int(cd_sweeps)):
        for j0 in range(0, N, 64):
            j1 = j0 + 64
            H_sub = H_c[j0:j1, j0:j1].contiguous()
            H_inv_sub = H_inv8[j0 >> 3 : j1 >> 3].contiguous()
            p_Hs = ctypes.c_void_p(H_sub.data_ptr())
            p_Hi = ctypes.c_void_p(H_inv_sub.data_ptr())
            c_j0 = ctypes.c_int(j0)
            params = (ctypes.c_void_p * 14)(
                ctypes.cast(ctypes.byref(p_Q), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_G), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_Hs), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_Hi), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_cb), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_pr), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_n2), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_D), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_j0), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
            )
            suite.launch("e8p12_cd_panel64_2bit_f32", ((M + 63) // 64, 1, 1), (64, 1, 1), params, device_index=Q_rot.device.index)
            G.addmm_(Delta, H_c[j0:j1, :], beta=1.0, alpha=1.0)


@torch.no_grad()
def gptq_e8p12_pack_2bit_hip(
    W_rot: torch.Tensor,
    U: torch.Tensor,
    c_scale: torch.Tensor,
    H_rot: Optional[torch.Tensor] = None,
    cd_sweeps: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact QuIP# E8P12 Panel-64 GPTQ + optional multi-pass Hessian Block CD."""
    M, N = W_rot.shape
    assert N % 64 == 0
    W_work = W_rot.to(torch.float32).contiguous().clone()
    Q_rot = torch.empty_like(W_work)
    Err_scaled = torch.empty((M, 64), device=W_work.device, dtype=torch.float32)
    packed_out = torch.empty((M, N >> 3, 2), device=W_work.device, dtype=torch.uint8)
    c_2d, n_grp = _parse_c_scale_2d(c_scale, M, N, W_work.device)
    U_c = U.to(device=W_work.device, dtype=torch.float32).contiguous()
    suite = get_e8p_suite()
    if suite.backend == "pytorch_fallback" or not W_work.is_cuda:
        return _fb_gptq_e8p_pack(W_work, U_c, c_2d, n_grp, H_rot, cd_sweeps, is_e8p12=True)
    U_diag_inv = _preinvert_u_diag8(U_c)
    cb_u8, cb_par, cb_n2 = _get_e8p12_cb_gpu(W_work.device)

    for j0 in range(0, N, 64):
        j1 = j0 + 64
        U_sub = U_c[j0:j1, j0:j1].contiguous()
        U_inv_sub = U_diag_inv[j0 >> 3 : j1 >> 3].contiguous()
        p_W = ctypes.c_void_p(W_work.data_ptr())
        p_U = ctypes.c_void_p(U_sub.data_ptr())
        p_Ui = ctypes.c_void_p(U_inv_sub.data_ptr())
        p_sc = ctypes.c_void_p(c_2d.data_ptr())
        p_cb = ctypes.c_void_p(cb_u8.data_ptr())
        p_pr = ctypes.c_void_p(cb_par.data_ptr())
        p_n2 = ctypes.c_void_p(cb_n2.data_ptr())
        p_Q = ctypes.c_void_p(Q_rot.data_ptr())
        p_E = ctypes.c_void_p(Err_scaled.data_ptr())
        p_pk = ctypes.c_void_p(packed_out.data_ptr())
        c_M, c_N, c_j0, c_ng = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(j0), ctypes.c_int(n_grp)
        params = (ctypes.c_void_p * 14)(
            ctypes.cast(ctypes.byref(p_W), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_U), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_Ui), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_cb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pr), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_n2), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_Q), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_E), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_j0), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
        )
        suite.launch("e8p12_gptq_panel64_2bit_f32", ((M + 63) // 64, 1, 1), (64, 1, 1), params, device_index=W_work.device.index)
        if j1 < N:
            W_work[:, j1:].addmm_(Err_scaled, U_c[j0:j1, j1:], beta=1.0, alpha=-1.0)

    del W_work, Err_scaled, U_diag_inv, U_c
    if H_rot is not None and cd_sweeps > 0:
        H_c = H_rot.to(device=Q_rot.device, dtype=torch.float32).contiguous()
        H_inv8 = _preinvert_h_diag8(H_c)
        _run_cd_sweeps_e8p12(Q_rot, W_rot, packed_out, c_2d, H_c, H_inv8, cd_sweeps)
    return Q_rot, packed_out


@torch.no_grad()
def pack_e8p12_2bit_opt_hip(
    W_rot: torch.Tensor,
    U: torch.Tensor,
    H_rot: torch.Tensor,
    group_size: int = 64,
    cd_sweeps: int = 2,
    scale_format: str = "strata_u8",
    alt_rounds: int = 2,
    release_u: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified optimal-scale + exact 65,536-pt QuIP# E8P12 GPTQ + CD + alternating Hessian scale refit."""
    h_diag = H_rot.diagonal().to(device=W_rot.device, dtype=torch.float32).clamp(min=1e-12)
    c_init = opt_scale_e8p12_2bit_hip(W_rot, h_diag, group_size=group_size)
    Q_rot, pk_u8 = gptq_e8p12_pack_2bit_hip(W_rot, U, c_init, H_rot=None, cd_sweeps=0)
    if release_u and U.is_cuda:
        U.untyped_storage().resize_(0)
    if W_rot.shape[1] >= 12288 and W_rot.is_cuda:
        torch.cuda.empty_cache()
    H_c = H_rot.to(device=W_rot.device, dtype=torch.float32).contiguous()
    H_inv8 = _preinvert_h_diag8(H_c) if cd_sweeps > 0 else None
    if cd_sweeps > 0 and H_inv8 is not None:
        _run_cd_sweeps_e8p12(Q_rot, W_rot, pk_u8, c_init, H_c, H_inv8, cd_sweeps)
    c_cur = c_init
    n_alt = max(1, int(alt_rounds))
    for _ in range(n_alt):
        Q_rot, c_cur, inv_eff = refine_scales_hessian_e8p(
            W_rot, Q_rot, c_cur, H_c, scale_format=scale_format, sweeps=2
        )
        if cd_sweeps > 0 and H_inv8 is not None:
            _run_cd_sweeps_e8p12(Q_rot, W_rot, pk_u8, c_cur, H_c, H_inv8, 1)
    if cd_sweeps > 0 and H_inv8 is not None:
        # Always finish with exact scale polish for the final stored codes
        Q_rot, c_cur, inv_eff = refine_scales_hessian_e8p(
            W_rot, Q_rot, c_cur, H_c, scale_format=scale_format, sweeps=2
        )
    return Q_rot, pk_u8, inv_eff


def _fb_decode_e8p12_2bit_f32(
    packed_u8: torch.Tensor,
    inv_scale: torch.Tensor,
    M: int,
    N: int,
) -> torch.Tensor:
    """Device-agnostic pure-PyTorch exact QuIP# E8P12 decoder."""
    n_blk = N >> 3
    dev = packed_u8.device
    cb_cpu, par_cpu = build_e8p12_codebook_u8()
    cb = cb_cpu.to(device=dev, dtype=torch.float32)
    par = par_cpu.to(device=dev, dtype=torch.long)
    pk = packed_u8.view(M, n_blk, 2).long()
    idx = pk[..., 0]
    flags = pk[..., 1]
    sg7 = flags & 0x7F
    shift_neg = (flags >> 7) & 1
    sgn_shift = torch.where(shift_neg != 0, -1.0, 1.0).unsqueeze(-1)
    # popcount of 7-bit sg7
    pc = torch.zeros_like(sg7)
    for b in range(7):
        pc = pc + ((sg7 >> b) & 1)
    bit7 = (pc ^ par[idx]) & 1
    sg = sg7 | (bit7 << 7)
    mag2 = 2.0 * cb[idx]
    bit_pos = torch.arange(8, device=dev, dtype=torch.long).view(1, 1, 8)
    is_neg = ((sg.unsqueeze(-1) >> bit_pos) & 1) != 0
    q = torch.where(is_neg, -mag2, mag2) + sgn_shift
    if inv_scale.ndim == 2:
        n_grp = inv_scale.size(1)
        sc = inv_scale.to(device=dev, dtype=torch.float32).repeat_interleave(n_blk // n_grp, dim=1).unsqueeze(-1)
    else:
        sc = inv_scale.to(device=dev, dtype=torch.float32).reshape(M, 1, 1)
    return (q * sc).reshape(M, N)


@torch.no_grad()
def decode_e8p12_2bit_bf16_hip(
    packed_u8: torch.Tensor,
    inv_scale_bf16: torch.Tensor,
    M: int,
    N: int,
    out_bf16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    n_blk = N >> 3
    n_grp = 1 if inv_scale_bf16.ndim == 1 else int(inv_scale_bf16.size(1))
    sc_c = inv_scale_bf16.contiguous()
    if out_bf16 is None:
        out_bf16 = torch.empty((M, N), device=packed_u8.device, dtype=torch.bfloat16)
    suite = get_e8p_suite()
    if suite.backend == "pytorch_fallback" or not packed_u8.is_cuda or out_bf16.dtype != torch.bfloat16:
        out_bf16.copy_(_fb_decode_e8p12_2bit_f32(packed_u8, sc_c, M, N).to(out_bf16.dtype))
        return out_bf16
    cb_u8, cb_par, _ = _get_e8p12_cb_gpu(packed_u8.device)
    p_pk = ctypes.c_void_p(packed_u8.data_ptr())
    p_sc = ctypes.c_void_p(sc_c.data_ptr())
    p_cb = ctypes.c_void_p(cb_u8.data_ptr())
    p_pr = ctypes.c_void_p(cb_par.data_ptr())
    p_out = ctypes.c_void_p(out_bf16.data_ptr())
    c_M, c_nb, c_ng = ctypes.c_int(M), ctypes.c_int(n_blk), ctypes.c_int(n_grp)
    params = (ctypes.c_void_p * 8)(
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_cb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_pr), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_nb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
    )
    suite.launch(
        "e8p12_decode_2bit_to_bf16",
        ((M * n_blk + 255) // 256, 1, 1),
        (256, 1, 1),
        params,
        device_index=packed_u8.device.index,
    )
    return out_bf16


@torch.no_grad()
def decode_e8p12_2bit_f32_hip(
    packed_u8: torch.Tensor,
    inv_scale_f32: torch.Tensor,
    M: int,
    N: int,
) -> torch.Tensor:
    n_blk = N >> 3
    n_grp = 1 if inv_scale_f32.ndim == 1 else int(inv_scale_f32.size(1))
    sc = inv_scale_f32.to(device=packed_u8.device, dtype=torch.float32).contiguous()
    suite = get_e8p_suite()
    if suite.backend == "pytorch_fallback" or not packed_u8.is_cuda:
        return _fb_decode_e8p12_2bit_f32(packed_u8, sc, M, N)
    cb_u8, cb_par, _ = _get_e8p12_cb_gpu(packed_u8.device)
    out_f = torch.empty((M, N), device=packed_u8.device, dtype=torch.float32)
    p_pk = ctypes.c_void_p(packed_u8.data_ptr())
    p_sc = ctypes.c_void_p(sc.data_ptr())
    p_cb = ctypes.c_void_p(cb_u8.data_ptr())
    p_pr = ctypes.c_void_p(cb_par.data_ptr())
    p_out = ctypes.c_void_p(out_f.data_ptr())
    c_M, c_nb, c_ng = ctypes.c_int(M), ctypes.c_int(n_blk), ctypes.c_int(n_grp)
    params = (ctypes.c_void_p * 8)(
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_cb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_pr), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_nb), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ng), ctypes.c_void_p),
    )
    suite.launch(
        "e8p12_decode_2bit_to_f32",
        ((M * n_blk + 255) // 256, 1, 1),
        (256, 1, 1),
        params,
        device_index=packed_u8.device.index,
    )
    return out_f


def _self_test() -> None:
    import torch.nn.functional as F
    from .e8_2bit_hip import decode_e8_voronoi_2bit_f32_hip
    from .e8_fused_hip import pack_e8_voronoi_opt_hip

    enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    torch.manual_seed(7)
    dev = torch.device("cuda:0")
    suite = get_e8p_suite()
    print(f"Backend: {suite.backend} | cache_hit={suite.cache_hit} | compile_ms={suite.compile_ms:.1f} | load_ms={suite.load_ms:.2f}")

    cb = build_e8p_codebook_u8()
    n2 = (cb.long() ** 2).sum(dim=1).tolist()
    counts = {k: n2.count(k) for k in sorted(set(n2))}
    uniq_s2 = int((2 ** (cb > 0).sum(dim=1).long()).sum().item())
    print(f"[1] S2_E8P codebook shape={tuple(cb.shape)} shell_counts={counts} unique_pts={uniq_s2}/65536 ({100*uniq_s2/65536:.1f}%)")
    assert cb.shape == (256, 8) and counts == {0: 1, 8: 29, 16: 86, 24: 140} and uniq_s2 == 13185

    M, N = 512, 2048
    W = torch.randn(M, N, device=dev, dtype=torch.float32) * 0.05
    H = torch.eye(N, device=dev, dtype=torch.float32)

    Q_e8p, pk_e8p, inv_e8p = pack_e8p_2bit_opt_hip(W, H, H, group_size=64, cd_sweeps=2, scale_format="strata_u8")
    dec_gpu = decode_e8p_2bit_f32_hip(pk_e8p, inv_e8p, M, N)
    dec_cpu = _fb_decode_e8p_2bit_f32(pk_e8p.cpu(), inv_e8p.cpu(), M, N)
    rt_diff = float((Q_e8p - dec_gpu).abs().max().item())
    cpu_diff = float((dec_gpu.cpu() - dec_cpu).abs().max().item())
    cos_e8p = float(F.cosine_similarity(W.flatten(), dec_gpu.flatten(), dim=0).item())
    rel_e8p = float((W - dec_gpu).norm().item() / W.norm().item())

    Q_vor, pk_vor, inv_vor = pack_e8_voronoi_opt_hip(W, H, H, bits=2, group_size=64, cd_sweeps=2, scale_format="strata_u8")
    dec_vor = decode_e8_voronoi_2bit_f32_hip(pk_vor, inv_vor, M, N)
    cos_vor = float(F.cosine_similarity(W.flatten(), dec_vor.flatten(), dim=0).item())
    rel_vor = float((W - dec_vor).norm().item() / W.norm().item())

    Q_e12, pk_e12, inv_e12 = pack_e8p12_2bit_opt_hip(W, H, H, group_size=64, cd_sweeps=2, scale_format="strata_u8")
    dec12_gpu = decode_e8p12_2bit_f32_hip(pk_e12, inv_e12, M, N)
    dec12_cpu = _fb_decode_e8p12_2bit_f32(pk_e12.cpu(), inv_e12.cpu(), M, N)
    rt12_diff = float((Q_e12 - dec12_gpu).abs().max().item())
    cpu12_diff = float((dec12_gpu.cpu() - dec12_cpu).abs().max().item())
    cos_e12 = float(F.cosine_similarity(W.flatten(), dec12_gpu.flatten(), dim=0).item())
    rel_e12 = float((W - dec12_gpu).norm().item() / W.norm().item())

    print(
        f"[2] Gaussian 512x2048 g64-strata:\n"
        f"    S2_E8P (code 7, 13185 uniq): cos={cos_e8p:.5f} rel={100*rel_e8p:.2f}% rt={rt_diff:.2e} cpu_diff={cpu_diff:.2e}\n"
        f"    ODCE8_2B (E8/4E8 Voronoi)  : cos={cos_vor:.5f} rel={100*rel_vor:.2f}%\n"
        f"    E8P12 (QuIP# 65536 uniq)   : cos={cos_e12:.5f} rel={100*rel_e12:.2f}% rt={rt12_diff:.2e} cpu_diff={cpu12_diff:.2e}"
    )
    assert rt_diff <= 1e-6 and cpu_diff <= 1e-6 and cos_e8p >= 0.92
    assert rt12_diff <= 1e-6 and cpu12_diff == 0.0
    assert cos_e12 > cos_vor, f"Expected E8P12 cos ({cos_e12:.5f}) > ODCE8_2B cos ({cos_vor:.5f})"
    print("ALL S2_E8P & QUIP# E8P12 KERNEL TESTS PASSED!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.test:
        _self_test()
