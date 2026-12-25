"""
e8_2bit_hip.py
==============
Native RDNA4 (gfx1201) Fused HIP C++ Kernels for:
  1. `2-bit` Bijective `E8 / 4E8` Voronoi Lattice (16 bits = 2 bytes per 8 weights, 2.000 bpw):
     - `e8_voronoi_gptq_panel64_2bit_f32` : Panel-64 LDS GPTQ + exact round-trip pack
     - `e8_voronoi_decode_2bit_to_bf16`   : Regime-2 scratchpad unpack
     - `e8_voronoi_decode_2bit_to_f32`    : Exact FP32 decode for 0.000000 audit
     - `e8_voronoi_gemv_2bit_bf16`        : Regime-1 zero-materialization register GEMV
  2. Fast `3-bit` Bijective `E8 / 8E8` Row Packer (`e8_voronoi_pack_rows_3bit_f32` +
     CPU decoder helper) for compressing the 20.48B-entry `Qwen4-35B-A3B` Engram table
     into `~8.00 GB` (`48 bytes` packed + `2 bytes` BF16 scale per 128-dim row).

Compiled & persistently cached via `odc_hw_backend.CompiledKernelModule`.
"""

from __future__ import annotations

import argparse
import ctypes
import math
from typing import Optional, Tuple

import torch

from .odc_hw_backend import CompiledKernelModule, apply_hardware_env, detect_hardware
from .ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap

_E8_2BIT_KERNELS = [
    "e8_voronoi_gptq_panel64_2bit_f32",
    "e8_voronoi_decode_2bit_to_bf16",
    "e8_voronoi_decode_2bit_to_f32",
    "e8_voronoi_gemv_2bit_bf16",
    "e8_voronoi_pack_rows_3bit_f32",
    "e8_voronoi_decode_rows_3bit_to_f32",
]

_E8_2BIT_SRC = r"""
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

// ---------- 2-bit Bijective E8 / 4E8 (16 bits = 2 bytes per 8 weights) ----------
__device__ __forceinline__ void encode_e8_to_2bytes(const float p[8], unsigned char out2[2]) {
    float h = p[7];
    int u7 = (int)rintf(2.0f * h);
    int u6 = (int)rintf(p[6] - h);
    int u5 = (int)rintf(p[5] - h) + u6;
    int u4 = (int)rintf(p[4] - h) + u5;
    int u3 = (int)rintf(p[3] - h) + u4;
    int u2 = (int)rintf(p[2] - h) + u3;
    int u1 = (int)rintf(p[1] - h) + u2;
    int u0 = ((int)rintf(p[0] - h) + u1) / 2;
    unsigned int bits16 = ((unsigned int)(u0 & 3))
                        | ((unsigned int)(u1 & 3) << 2)
                        | ((unsigned int)(u2 & 3) << 4)
                        | ((unsigned int)(u3 & 3) << 6)
                        | ((unsigned int)(u4 & 3) << 8)
                        | ((unsigned int)(u5 & 3) << 10)
                        | ((unsigned int)(u6 & 3) << 12)
                        | ((unsigned int)(u7 & 3) << 14);
    out2[0] = (unsigned char)(bits16 & 0xFFU);
    out2[1] = (unsigned char)((bits16 >> 8) & 0xFFU);
}

__device__ __forceinline__ void decode_2bytes_to_e8(unsigned char b0, unsigned char b1, float out8[8]) {
    unsigned int bits = ((unsigned int)b0) | ((unsigned int)b1 << 8);
    float u0 = (float)(bits & 3U);
    float u1 = (float)((bits >> 2) & 3U);
    float u2 = (float)((bits >> 4) & 3U);
    float u3 = (float)((bits >> 6) & 3U);
    float u4 = (float)((bits >> 8) & 3U);
    float u5 = (float)((bits >> 10) & 3U);
    float u6 = (float)((bits >> 12) & 3U);
    float u7 = (float)((bits >> 14) & 3U);

    float q[8], q4[8], c[8];
    q[0] = 2.0f * u0 - u1;
    q[1] = u1 - u2;
    q[2] = u2 - u3;
    q[3] = u3 - u4;
    q[4] = u4 - u5;
    q[5] = u5 - u6;
    q[6] = u6;
    float h = 0.5f * u7;
    #pragma unroll
    for (int i = 0; i < 7; ++i) q[i] += h;
    q[7] = h;
    #pragma unroll
    for (int i = 0; i < 8; ++i) q4[i] = q[i] * 0.25f;
    nearest_e8_reg(q4, c);
    #pragma unroll
    for (int i = 0; i < 8; ++i) out8[i] = q[i] - 4.0f * c[i];
}

// ---------- 3-bit Bijective E8 / 8E8 (24 bits = 3 bytes per 8 weights) ----------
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

__device__ __forceinline__ void decode_3bytes_to_e8(unsigned char b0, unsigned char b1, unsigned char b2, float out8[8]) {
    unsigned int bits = ((unsigned int)b0) | ((unsigned int)b1 << 8) | ((unsigned int)b2 << 16);
    float u0 = (float)(bits & 7U);
    float u1 = (float)((bits >> 3) & 7U);
    float u2 = (float)((bits >> 6) & 7U);
    float u3 = (float)((bits >> 9) & 7U);
    float u4 = (float)((bits >> 12) & 7U);
    float u5 = (float)((bits >> 15) & 7U);
    float u6 = (float)((bits >> 18) & 7U);
    float u7 = (float)((bits >> 21) & 7U);

    float q[8], q8[8], c[8];
    q[0] = 2.0f * u0 - u1;
    q[1] = u1 - u2;
    q[2] = u2 - u3;
    q[3] = u3 - u4;
    q[4] = u4 - u5;
    q[5] = u5 - u6;
    q[6] = u6;
    float h = 0.5f * u7;
    #pragma unroll
    for (int i = 0; i < 7; ++i) q[i] += h;
    q[7] = h;
    #pragma unroll
    for (int i = 0; i < 8; ++i) q8[i] = q[i] * 0.125f;
    nearest_e8_reg(q8, c);
    #pragma unroll
    for (int i = 0; i < 8; ++i) out8[i] = q[i] - 8.0f * c[i];
}

// =========================================================================
// Kernel 1: Panel-64 LDS 2-bit E8/4E8 Voronoi GPTQ Packer
// =========================================================================
__global__ void e8_voronoi_gptq_panel64_2bit_f32(
    const float* __restrict__ W_in,
    const float* __restrict__ U_sub,
    const float* __restrict__ U_inv8,
    const float* __restrict__ c_scale,
    float* __restrict__ Q_out,
    float* __restrict__ E_out,
    unsigned char* __restrict__ packed_out, // [M, N/8, 2]
    int M, int N, int j0
) {
    __shared__ float sh_U[64][64];
    __shared__ float sh_Uinv[8][8][8];
    __shared__ float sh_w[64][64];

    const int tid = threadIdx.x;
    const int row = blockIdx.x * 64 + tid;

    for (int k = tid; k < 64 * 64; k += 64) {
        sh_U[k >> 6][k & 63] = U_sub[k];
    }
    for (int k = tid; k < 8 * 8 * 8; k += 64) {
        sh_Uinv[k >> 6][(k >> 3) & 7][k & 7] = U_inv8[k];
    }
    if (row < M) {
        const float* src = W_in + (size_t)row * N + j0;
        #pragma unroll
        for (int c = 0; c < 64; ++c) sh_w[tid][c] = src[c];
    }
    __syncthreads();
    if (row >= M) return;

    const float sc = c_scale[row];
    const float inv_sc = 1.0f / sc;
    float* q_row = Q_out + (size_t)row * N + j0;
    float* e_row = E_out + (size_t)row * 64;
    unsigned char* p_row = packed_out + ((size_t)row * (N >> 3) + (j0 >> 3)) * 2;

    for (int b = 0; b < 8; ++b) {
        int base_c = b << 3;
        float x[8], y[8], p[8], pd[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = sh_w[tid][base_c + i];
            y[i] = x[i] * sc;
        }
        nearest_e8_reg(y, p);
        unsigned char code2[2];
        encode_e8_to_2bytes(p, code2);
        decode_2bytes_to_e8(code2[0], code2[1], pd);
        float diff2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float d = p[i] - pd[i];
            diff2 += d * d;
        }
        if (diff2 >= 1e-6f) {
            for (int it = 0; it < 10 && diff2 >= 1e-6f; ++it) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) y[i] *= 0.90f;
                nearest_e8_reg(y, p);
                encode_e8_to_2bytes(p, code2);
                decode_2bytes_to_e8(code2[0], code2[1], pd);
                diff2 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float d = p[i] - pd[i];
                    diff2 += d * d;
                }
            }
            if (diff2 >= 1e-6f) {
                float r2 = vec8_norm2(p);
                float shrink = sqrtf(6.0f) * rsqrtf(fmaxf(r2, 1e-12f));
                #pragma unroll
                for (int i = 0; i < 8; ++i) y[i] = p[i] * shrink;
                nearest_e8_reg(y, p);
                encode_e8_to_2bytes(p, code2);
                // Safe zero fallback if still boundary
                decode_2bytes_to_e8(code2[0], code2[1], pd);
                float d2f = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) { float d = p[i] - pd[i]; d2f += d * d; }
                if (d2f >= 1e-6f) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) p[i] = 0.0f;
                    code2[0] = 0; code2[1] = 0;
                }
            }
        }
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
// Kernel 2a: Regime-2 Fast 2-bit Decode -> BF16 Scratch
// =========================================================================
__global__ void e8_voronoi_decode_2bit_to_bf16(
    const unsigned char* __restrict__ packed_in,
    const unsigned short* __restrict__ inv_scale,
    unsigned short* __restrict__ out_bf16,
    int M, int n_blk
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = M * n_blk;
    if (idx >= total) return;
    const int m = idx / n_blk;
    const float sc = bf16_to_f(inv_scale[m]);
    const int p_off = idx * 2;
    float p[8];
    decode_2bytes_to_e8(packed_in[p_off], packed_in[p_off + 1], p);
    unsigned short* dst = out_bf16 + ((size_t)idx << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = f_to_bf16(p[i] * sc);
}

// =========================================================================
// Kernel 2b: Exact 2-bit Decode -> FP32 (for 0.000000 audit)
// =========================================================================
__global__ void e8_voronoi_decode_2bit_to_f32(
    const unsigned char* __restrict__ packed_in,
    const float* __restrict__ inv_scale,
    float* __restrict__ out_f32,
    int M, int n_blk
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = M * n_blk;
    if (idx >= total) return;
    const int m = idx / n_blk;
    const float sc = inv_scale[m];
    const int p_off = idx * 2;
    float p[8];
    decode_2bytes_to_e8(packed_in[p_off], packed_in[p_off + 1], p);
    float* dst = out_f32 + ((size_t)idx << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = p[i] * sc;
}

// =========================================================================
// Kernel 3: Regime-1 Zero-Materialization 2-bit E8 Voronoi GEMV
// =========================================================================
__global__ void e8_voronoi_gemv_2bit_bf16(
    const unsigned short* __restrict__ x_rot,
    const unsigned char* __restrict__ packed_in,
    const unsigned short* __restrict__ inv_scale,
    unsigned short* __restrict__ y_rot,
    int B, int M, int n_blk
) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int lane64 = threadIdx.x & 63;
    if (row >= M) return;
    const float sc = bf16_to_f(inv_scale[row]);
    const int N = n_blk << 3;
    const unsigned char* p_row = packed_in + (size_t)row * n_blk * 2;

    for (int b = 0; b < B; ++b) {
        const unsigned short* x_b = x_rot + (size_t)b * N;
        float acc = 0.0f;
        for (int blk = lane64; blk < n_blk; blk += 64) {
            float p[8];
            decode_2bytes_to_e8(p_row[blk * 2], p_row[blk * 2 + 1], p);
            const unsigned short* xb = x_b + (blk << 3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc += p[i] * bf16_to_f(xb[i]);
        }
        // Wave32/64 reduction via shared memory
        __shared__ float smem[4][64];
        const int rloc = threadIdx.x >> 6;
        smem[rloc][lane64] = acc;
        __syncthreads();
        if (lane64 == 0) {
            float s = 0.0f;
            for (int k = 0; k < 64; ++k) s += smem[rloc][k];
            y_rot[(size_t)b * M + row] = f_to_bf16(s * sc);
        }
        __syncthreads();
    }
}

// =========================================================================
// Kernel 4: Fast Row-wise 3-bit E8/8E8 Packer (for 20.48B Engram -> ~8 GB)
// =========================================================================
__global__ void e8_voronoi_pack_rows_3bit_f32(
    const float* __restrict__ W_rot,         // [R, N]
    const float* __restrict__ c_scale,       // [R]
    unsigned char* __restrict__ packed_out,  // [R, N/8, 3]
    int R, int n_blk
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = R * n_blk;
    if (idx >= total) return;
    const int r = idx / n_blk;
    const float sc = c_scale[r];
    const float* src = W_rot + ((size_t)idx << 3);
    float y[8], p[8], pd[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = src[i] * sc;
    nearest_e8_reg(y, p);
    unsigned char code3[3];
    encode_e8_to_3bytes(p, code3);
    decode_3bytes_to_e8(code3[0], code3[1], code3[2], pd);
    float diff2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { float d = p[i] - pd[i]; diff2 += d * d; }
    if (diff2 >= 1e-6f) {
        for (int it = 0; it < 10 && diff2 >= 1e-6f; ++it) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) y[i] *= 0.90f;
            nearest_e8_reg(y, p);
            encode_e8_to_3bytes(p, code3);
            decode_3bytes_to_e8(code3[0], code3[1], code3[2], pd);
            diff2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { float d = p[i] - pd[i]; diff2 += d * d; }
        }
        if (diff2 >= 1e-6f) {
            float r2 = vec8_norm2(p);
            float shrink = sqrtf(24.0f) * rsqrtf(fmaxf(r2, 1e-12f));
            #pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = p[i] * shrink;
            nearest_e8_reg(y, p);
            encode_e8_to_3bytes(p, code3);
            decode_3bytes_to_e8(code3[0], code3[1], code3[2], pd);
            float d2f = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { float d = p[i] - pd[i]; d2f += d * d; }
            if (d2f >= 1e-6f) {
                code3[0] = 0; code3[1] = 0; code3[2] = 0;
            }
        }
    }
    unsigned char* dst = packed_out + (size_t)idx * 3;
    dst[0] = code3[0];
    dst[1] = code3[1];
    dst[2] = code3[2];
}

__global__ void e8_voronoi_decode_rows_3bit_to_f32(
    const unsigned char* __restrict__ packed_in,
    const float* __restrict__ inv_scale,
    float* __restrict__ out_f32,
    int R, int n_blk
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = R * n_blk;
    if (idx >= total) return;
    const int r = idx / n_blk;
    const float sc = inv_scale[r];
    float p[8];
    decode_3bytes_to_e8(packed_in[(size_t)idx * 3], packed_in[(size_t)idx * 3 + 1], packed_in[(size_t)idx * 3 + 2], p);
    float* dst = out_f32 + ((size_t)idx << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = p[i] * sc;
}

} // extern "C"
"""

_SUITE2 = None


def get_e8_2bit_suite():
    global _SUITE2
    if _SUITE2 is None:
        hw = detect_hardware()
        apply_hardware_env(hw)
        _SUITE2 = CompiledKernelModule(
            module_name="e8_2bit_and_rows",
            source=_E8_2BIT_SRC,
            function_names=_E8_2BIT_KERNELS,
            profile=hw,
        )
    return _SUITE2


def _preinvert_u_diag8(U: torch.Tensor) -> torch.Tensor:
    N = U.size(0)
    nb = N >> 3
    out = torch.empty((nb, 8, 8), device=U.device, dtype=torch.float32)
    I8 = torch.eye(8, device=U.device, dtype=torch.float32)
    for b in range(nb):
        blk = U[b * 8 : (b + 1) * 8, b * 8 : (b + 1) * 8]
        out[b] = torch.linalg.solve_triangular(blk, I8, upper=True)
    return out.contiguous()


@torch.no_grad()
def gptq_e8_voronoi_pack_2bit_hip(
    W_rot: torch.Tensor,
    U: torch.Tensor,
    c_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    M, N = W_rot.shape
    assert N % 64 == 0
    W_work = W_rot.to(torch.float32).contiguous().clone()
    Q_rot = torch.empty_like(W_work)
    Err_scaled = torch.empty((M, 64), device=W_work.device, dtype=torch.float32)
    packed_out = torch.empty((M, N >> 3, 2), device=W_work.device, dtype=torch.uint8)
    c_1d = c_scale.to(device=W_work.device, dtype=torch.float32).reshape(-1).contiguous()
    U_c = U.to(device=W_work.device, dtype=torch.float32).contiguous()
    U_diag_inv = _preinvert_u_diag8(U_c)
    suite = get_e8_2bit_suite()
    assert suite.backend in ("hiprtc", "nvrtc"), f"Native GPU backend required for 2-bit GPTQ, got {suite.backend}"

    for j0 in range(0, N, 64):
        j1 = j0 + 64
        U_sub = U_c[j0:j1, j0:j1].contiguous()
        U_inv_sub = U_diag_inv[j0 >> 3 : j1 >> 3].contiguous()
        p_W = ctypes.c_void_p(W_work.data_ptr())
        p_U = ctypes.c_void_p(U_sub.data_ptr())
        p_Ui = ctypes.c_void_p(U_inv_sub.data_ptr())
        p_sc = ctypes.c_void_p(c_1d.data_ptr())
        p_Q = ctypes.c_void_p(Q_rot.data_ptr())
        p_E = ctypes.c_void_p(Err_scaled.data_ptr())
        p_pk = ctypes.c_void_p(packed_out.data_ptr())
        c_M, c_N, c_j0 = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(j0)
        params = (ctypes.c_void_p * 10)(
            ctypes.cast(ctypes.byref(p_W), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_U), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_Ui), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_Q), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_E), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_N), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_j0), ctypes.c_void_p),
        )
        suite.launch("e8_voronoi_gptq_panel64_2bit_f32", ((M + 63) // 64, 1, 1), (64, 1, 1), params)
        if j1 < N:
            W_work[:, j1:].addmm_(Err_scaled, U_c[j0:j1, j1:], beta=1.0, alpha=-1.0)
    return Q_rot, packed_out


def _fb_decode_e8_voronoi_2bit_f32(packed_u8: torch.Tensor, inv_scale: torch.Tensor, M: int, N: int) -> torch.Tensor:
    """Device-agnostic pure-PyTorch 2-bit E8/4E8 decoder (CPU / Intel XPU / MPS / old GPUs)."""
    n_blk = N >> 3
    b = packed_u8.view(M, n_blk, 2).to(torch.int32)
    bits = b[..., 0] | (b[..., 1] << 8)
    u = torch.stack([((bits >> (2 * k)) & 3).float() for k in range(8)], dim=-1)
    q = torch.empty_like(u)
    q[..., 0] = 2.0 * u[..., 0] - u[..., 1]
    q[..., 1] = u[..., 1] - u[..., 2]
    q[..., 2] = u[..., 2] - u[..., 3]
    q[..., 3] = u[..., 3] - u[..., 4]
    q[..., 4] = u[..., 4] - u[..., 5]
    q[..., 5] = u[..., 5] - u[..., 6]
    q[..., 6] = u[..., 6]
    h = 0.5 * u[..., 7]
    q[..., :7] = q[..., :7] + h.unsqueeze(-1)
    q[..., 7] = h
    c = _nearest_e8_cpu(q * 0.25)
    p = q - 4.0 * c
    sc = inv_scale.to(device=packed_u8.device, dtype=torch.float32).reshape(M, 1, 1)
    return (p * sc).reshape(M, N)


@torch.no_grad()
def decode_e8_voronoi_2bit_bf16_hip(
    packed_u8: torch.Tensor,
    inv_scale_bf16: torch.Tensor,
    M: int,
    N: int,
    out_bf16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    n_blk = N >> 3
    if out_bf16 is None:
        out_bf16 = torch.empty((M, N), device=packed_u8.device, dtype=torch.bfloat16)
    suite = get_e8_2bit_suite()
    if suite.backend == "pytorch_fallback" or not packed_u8.is_cuda or out_bf16.dtype != torch.bfloat16:
        out_bf16.copy_(_fb_decode_e8_voronoi_2bit_f32(packed_u8, inv_scale_bf16, M, N).to(out_bf16.dtype))
        return out_bf16
    p_pk = ctypes.c_void_p(packed_u8.data_ptr())
    p_sc = ctypes.c_void_p(inv_scale_bf16.data_ptr())
    p_out = ctypes.c_void_p(out_bf16.data_ptr())
    c_M, c_nb = ctypes.c_int(M), ctypes.c_int(n_blk)
    params = (ctypes.c_void_p * 5)(
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_nb), ctypes.c_void_p),
    )
    suite.launch("e8_voronoi_decode_2bit_to_bf16", ((M * n_blk + 255) // 256, 1, 1), (256, 1, 1), params, device_index=packed_u8.device.index)
    return out_bf16


@torch.no_grad()
def decode_e8_voronoi_2bit_f32_hip(
    packed_u8: torch.Tensor,
    inv_scale_f32: torch.Tensor,
    M: int,
    N: int,
) -> torch.Tensor:
    n_blk = N >> 3
    suite = get_e8_2bit_suite()
    if suite.backend == "pytorch_fallback" or not packed_u8.is_cuda:
        return _fb_decode_e8_voronoi_2bit_f32(packed_u8, inv_scale_f32, M, N)
    sc = inv_scale_f32.to(device=packed_u8.device, dtype=torch.float32).reshape(-1).contiguous()
    out_f = torch.empty((M, N), device=packed_u8.device, dtype=torch.float32)
    p_pk = ctypes.c_void_p(packed_u8.data_ptr())
    p_sc = ctypes.c_void_p(sc.data_ptr())
    p_out = ctypes.c_void_p(out_f.data_ptr())
    c_M, c_nb = ctypes.c_int(M), ctypes.c_int(n_blk)
    params = (ctypes.c_void_p * 5)(
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_nb), ctypes.c_void_p),
    )
    suite.launch("e8_voronoi_decode_2bit_to_f32", ((M * n_blk + 255) // 256, 1, 1), (256, 1, 1), params, device_index=packed_u8.device.index)
    return out_f


@torch.no_grad()
def gemv_e8_voronoi_2bit_bf16_hip(
    x_rot_2d: torch.Tensor,
    packed_u8: torch.Tensor,
    inv_scale_bf16: torch.Tensor,
    M: int,
    N: int,
) -> torch.Tensor:
    x_c = x_rot_2d.contiguous()
    B = x_c.size(0)
    n_blk = N >> 3
    suite = get_e8_2bit_suite()
    if suite.backend == "pytorch_fallback" or not packed_u8.is_cuda or x_c.dtype != torch.bfloat16:
        w = _fb_decode_e8_voronoi_2bit_f32(packed_u8, inv_scale_bf16, M, N).to(x_c.dtype)
        return torch.mm(x_c, w.t())
    out = torch.empty((B, M), device=x_c.device, dtype=torch.bfloat16)
    p_x = ctypes.c_void_p(x_c.data_ptr())
    p_pk = ctypes.c_void_p(packed_u8.data_ptr())
    p_sc = ctypes.c_void_p(inv_scale_bf16.data_ptr())
    p_y = ctypes.c_void_p(out.data_ptr())
    c_B, c_M, c_nb = ctypes.c_int(B), ctypes.c_int(M), ctypes.c_int(n_blk)
    params = (ctypes.c_void_p * 7)(
        ctypes.cast(ctypes.byref(p_x), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_sc), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_y), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_B), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_M), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_nb), ctypes.c_void_p),
    )
    suite.launch("e8_voronoi_gemv_2bit_bf16", ((M + 3) // 4, 1, 1), (256, 1, 1), params, device_index=x_c.device.index)
    return out


@torch.no_grad()
def pack_rows_e8_3bit_hip(
    W_rot_f32: torch.Tensor,
    c_scale_f32: torch.Tensor,
) -> torch.Tensor:
    R, N = W_rot_f32.shape
    assert N % 8 == 0
    n_blk = N >> 3
    W_c = W_rot_f32.to(torch.float32).contiguous()
    sc_c = c_scale_f32.to(device=W_c.device, dtype=torch.float32).reshape(-1).contiguous()
    pk = torch.empty((R, n_blk, 3), device=W_c.device, dtype=torch.uint8)
    suite = get_e8_2bit_suite()
    p_w = ctypes.c_void_p(W_c.data_ptr())
    p_s = ctypes.c_void_p(sc_c.data_ptr())
    p_pk = ctypes.c_void_p(pk.data_ptr())
    c_R, c_nb = ctypes.c_int(R), ctypes.c_int(n_blk)
    params = (ctypes.c_void_p * 5)(
        ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_R), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_nb), ctypes.c_void_p),
    )
    suite.launch("e8_voronoi_pack_rows_3bit_f32", ((R * n_blk + 255) // 256, 1, 1), (256, 1, 1), params)
    return pk


@torch.no_grad()
def decode_rows_e8_3bit_f32_hip(
    packed_u8: torch.Tensor,
    inv_scale_f32: torch.Tensor,
    R: int,
    N: int,
) -> torch.Tensor:
    n_blk = N >> 3
    sc = inv_scale_f32.to(device=packed_u8.device, dtype=torch.float32).reshape(-1).contiguous()
    out = torch.empty((R, N), device=packed_u8.device, dtype=torch.float32)
    suite = get_e8_2bit_suite()
    p_pk = ctypes.c_void_p(packed_u8.data_ptr())
    p_s = ctypes.c_void_p(sc.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_R, c_nb = ctypes.c_int(R), ctypes.c_int(n_blk)
    params = (ctypes.c_void_p * 5)(
        ctypes.cast(ctypes.byref(p_pk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_R), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_nb), ctypes.c_void_p),
    )
    suite.launch("e8_voronoi_decode_rows_3bit_to_f32", ((R * n_blk + 255) // 256, 1, 1), (256, 1, 1), params)
    return out


# Pure-PyTorch CPU decoder for tiny Engram byte-seek batches (`16` rows/token -> microseconds!)
def _nearest_d8_cpu(x: torch.Tensor) -> torch.Tensor:
    z = torch.round(x)
    d = x - z
    odd = (z.sum(dim=-1).to(torch.int64) & 1).bool()
    if odd.any():
        idx = d.abs().argmax(dim=-1)
        sgn = torch.where(d.gather(-1, idx.unsqueeze(-1)).squeeze(-1) >= 0, 1.0, -1.0)
        z_odd = z[odd].clone()
        ii = idx[odd]
        z_odd[torch.arange(z_odd.size(0)), ii] += sgn[odd]
        z = z.clone()
        z[odd] = z_odd
    return z


def _nearest_e8_cpu(x: torch.Tensor) -> torch.Tensor:
    p1 = _nearest_d8_cpu(x)
    p2 = _nearest_d8_cpu(x - 0.5) + 0.5
    d1 = ((x - p1) ** 2).sum(dim=-1, keepdim=True)
    d2 = ((x - p2) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d1 <= d2, p1, p2)


def decode_rows_e8_3bit_cpu(packed_u8: torch.Tensor, inv_scale_bf16: torch.Tensor) -> torch.Tensor:
    """Exact CPU decoder for `[R, N/8, 3]` uint8 + `[R]` bf16 -> `[R, N]` float32."""
    R, n_blk, _ = packed_u8.shape
    b0 = packed_u8[..., 0].to(torch.int32)
    b1 = packed_u8[..., 1].to(torch.int32)
    b2 = packed_u8[..., 2].to(torch.int32)
    bits = b0 | (b1 << 8) | (b2 << 16)
    u = torch.stack([((bits >> (3 * k)) & 7).float() for k in range(8)], dim=-1)
    q = torch.empty_like(u)
    q[..., 0] = 2.0 * u[..., 0] - u[..., 1]
    q[..., 1] = u[..., 1] - u[..., 2]
    q[..., 2] = u[..., 2] - u[..., 3]
    q[..., 3] = u[..., 3] - u[..., 4]
    q[..., 4] = u[..., 4] - u[..., 5]
    q[..., 5] = u[..., 5] - u[..., 6]
    q[..., 6] = u[..., 6]
    h = 0.5 * u[..., 7]
    q[..., :7] = q[..., :7] + h.unsqueeze(-1)
    q[..., 7] = h
    c = _nearest_e8_cpu(q * 0.125)
    p = q - 8.0 * c
    return (p.view(R, n_blk * 8) * inv_scale_bf16.float().unsqueeze(1))


def _self_test() -> None:
    import torch.nn.functional as F
    enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    torch.manual_seed(7)
    dev = torch.device("cuda:0")
    suite = get_e8_2bit_suite()
    print(f"Backend: {suite.backend} | cache_hit={suite.cache_hit} | compile_ms={suite.compile_ms:.1f} | load_ms={suite.load_ms:.2f}")

    # 1. 2-bit E8 GPTQ round-trip & quality
    M, N = 512, 2048
    W = torch.randn(M, N, device=dev, dtype=torch.float32) * 0.05
    U = torch.eye(N, device=dev, dtype=torch.float32)
    row_std = W.std(dim=1, keepdim=True).clamp(min=1e-8)
    c_scale = 1.00 / row_std
    inv_sc_f = (1.0 / c_scale).squeeze(1)
    inv_sc_bf = inv_sc_f.to(torch.bfloat16)

    Q_rot, pk2 = gptq_e8_voronoi_pack_2bit_hip(W, U, c_scale)
    dec_f = decode_e8_voronoi_2bit_f32_hip(pk2, inv_sc_f, M, N)
    rt_diff = (Q_rot - dec_f).abs().max().item()
    rel_err = (W - Q_rot).norm().item() / W.norm().item()
    print(f"[1] 2-bit E8 GPTQ (512x2048): roundtrip_max_diff={rt_diff:.6f} | gauss_rel_err={100*rel_err:.2f}% | nan={bool(torch.isnan(Q_rot).any())}")
    assert rt_diff == 0.0 and rel_err < 0.35

    # 2. 2-bit GEMV vs decode+linear parity
    x = torch.randn(1, N, device=dev, dtype=torch.bfloat16)
    y_gemv = gemv_e8_voronoi_2bit_bf16_hip(x, pk2, inv_sc_bf, M, N)
    w_bf = decode_e8_voronoi_2bit_bf16_hip(pk2, inv_sc_bf, M, N)
    y_ref = F.linear(x, w_bf)
    g_cos = F.cosine_similarity(y_gemv.float().flatten(), y_ref.float().flatten(), dim=0).item()
    g_diff = (y_gemv.float() - y_ref.float()).abs().max().item()
    print(f"[2] 2-bit GEMV vs Decode+Linear: cos={g_cos:.6f} max_diff={g_diff:.5f}")
    assert g_cos >= 0.9999 and g_diff < 5e-2

    # 3. 3-bit E8 Engram row packer + CPU decoder parity
    R, D = 1024, 128
    Wr = torch.randn(R, D, device=dev, dtype=torch.float32) * 0.1
    rs = Wr.std(dim=1, keepdim=True).clamp(min=1e-8)
    cs = (1.60 / rs).squeeze(1)
    isc = (1.0 / cs)
    pk3 = pack_rows_e8_3bit_hip(Wr, cs)
    dec_gpu = decode_rows_e8_3bit_f32_hip(pk3, isc.to(torch.bfloat16).float(), R, D)
    dec_cpu = decode_rows_e8_3bit_cpu(pk3.cpu(), isc.to(torch.bfloat16).cpu())
    cpu_diff = (dec_gpu.cpu() - dec_cpu).abs().max().item()
    row_cos = F.cosine_similarity(Wr.flatten(), dec_gpu.flatten(), dim=0).item()
    print(f"[3] 3-bit E8 Engram row pack (1024x128): gpu_vs_cpu_diff={cpu_diff:.6f} | cos={row_cos:.6f}")
    assert cpu_diff < 1e-6 and row_cos >= 0.985
    print("ALL E8 2-BIT & ENGRAM 3-BIT KERNEL TESTS PASSED!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.test:
        _self_test()
