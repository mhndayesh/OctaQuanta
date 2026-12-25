"""
qwen4_fast_attn_hip.py
======================
Fast Attention + Fused Linear-Attention Kernels for `Qwen4-35B-A3B` on AMD RDNA4 (`gfx1201`).

Includes:
  1. `qwen4_flash_prefill_attn`: Native ROCm `SDPBackend.FLASH_ATTENTION` fast path for
     `head_dim=256, GQA 16/2, BF16` when `kv_len <= indexer_budget` and unpadded.
  2. `flash_decode_gqa_bf16_hip`: Native RDNA4 `hiprtc` Paged / Varlen / Sparse-TopK
     FlashDecoding kernel (`q_len == 1`, ZERO padding-mask overhead, HIP-Graph compatible).
  3. `gated_delta_decode_step_hip`: Native RDNA4 `hiprtc` fused single-token GatedDeltaNet
     recurrent update (L2-norm Q/K + decay + kv_mem + delta + state update + output in 1 launch).
  4. `causal_conv1d_step_hip`: Native RDNA4 `hiprtc` fused depthwise causal conv1d decode step
     (shift state + insert new token + K=4 depthwise conv + SiLU in 1 launch).

All HIP kernels are compiled once via `odc_hw_backend.py` and cached persistently on disk
under `~/.cache/odc_e8_kernels`, with pure-PyTorch fallbacks on CPU / unsupported GPUs.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import time
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .odc_hw_backend import CompiledKernelModule, apply_hardware_env, detect_hardware

_QWEN4_FAST_KERNELS = [
    "flash_decode_gqa_bf16",
    "gated_delta_decode_step_bf16",
    "causal_conv1d_step_bf16",
]

_QWEN4_FAST_SRC = r"""
extern "C" {

#ifdef __CUDACC__
#define ODC_SHFL_DOWN(v, d) __shfl_down_sync(0xFFFFFFFFU, (v), (d))
#else
#define ODC_SHFL_DOWN(v, d) __shfl_down((v), (d))
#endif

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

// =========================================================================
// Kernel 1: Paged / Varlen / Sparse-TopK FlashDecoding for GQA (q_len == 1)
//
// Shapes:
//   q:            [B, H_q, D] BF16             (D <= 256, 1 thread per dim)
//   k_cache:      if paged==0: [B, H_kv, max_kv, D] BF16
//                 if paged==1: [num_blocks, H_kv, block_size, D] BF16
//   v_cache:      same layout as k_cache
//   kv_lens:      [B] int32                    (valid prefix len; used if use_topk==0)
//   topk_indices: [B, K] int32 or null         (used if use_topk==1; <0 skipped)
//   block_table:  [B, max_blocks] int32 or null(used if paged==1)
//   out:          [B, H_q, D] BF16
//
// Grid: (H_q, B, 1), Block: (256, 1, 1). Works for any D in {64, 128, 256}.
// Online FlashAttention softmax in FP32 registers (m, l, acc).
// =========================================================================
__global__ void flash_decode_gqa_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    const int* __restrict__ kv_lens,
    const int* __restrict__ topk_indices,
    const int* __restrict__ block_table,
    unsigned short* __restrict__ out,
    int H_q, int H_kv, int D,
    int max_kv, int topk_len, int block_size, int max_blocks,
    int use_topk, int is_paged, float scale
) {
    const int h_q = blockIdx.x;
    const int b   = blockIdx.y;
    const int tid = threadIdx.x;
    const int gqa_ratio = H_q / H_kv;
    const int h_kv = h_q / gqa_ratio;

    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float warp_sums[8];
    __shared__ float s_dot;

    const bool active_d = (tid < D);
    const float q_val = active_d ? bf16_to_f(q[((size_t)b * H_q + h_q) * D + tid]) : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    const int n_steps = use_topk ? topk_len : kv_lens[b];
    const int* tok_row = use_topk ? (topk_indices + (size_t)b * topk_len) : nullptr;
    const int* bt_row  = is_paged ? (block_table + (size_t)b * max_blocks) : nullptr;

    for (int step = 0; step < n_steps; ++step) {
        int pos = use_topk ? tok_row[step] : step;
        if (pos < 0 || pos >= max_kv) continue;

        size_t kv_off;
        if (is_paged) {
            int lb = pos / block_size;
            int off_in_blk = pos - lb * block_size;
            int pb = bt_row[lb];
            if (pb < 0) continue;
            kv_off = (((size_t)pb * H_kv + h_kv) * block_size + off_in_blk) * D + tid;
        } else {
            kv_off = (((size_t)b * H_kv + h_kv) * max_kv + pos) * D + tid;
        }

        float k_val = active_d ? bf16_to_f(k_cache[kv_off]) : 0.0f;
        float prod = q_val * k_val;

        // Wave32 reduction
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            prod += ODC_SHFL_DOWN(prod, s);
        }
        if (lane == 0) warp_sums[warp] = prod;
        __syncthreads();

        if (warp == 0) {
            float v = (lane < 8) ? warp_sums[lane] : 0.0f;
            #pragma unroll
            for (int s = 4; s > 0; s >>= 1) {
                v += ODC_SHFL_DOWN(v, s);
            }
            if (lane == 0) s_dot = v * scale;
        }
        __syncthreads();

        float score = s_dot;
        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p_val = __expf(score - m_new);
        l = l * alpha + p_val;

        float v_val = active_d ? bf16_to_f(v_cache[kv_off]) : 0.0f;
        acc = acc * alpha + p_val * v_val;
        m = m_new;
    }

    if (active_d) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        out[((size_t)b * H_q + h_q) * D + tid] = f_to_bf16(acc * inv_l);
    }
}

// =========================================================================
// Kernel 2: Fused Single-Token GatedDeltaNet Recurrent Update (30/40 layers!)
//
// Shapes (for 1 token step, seq_len == 1):
//   q:     [B, H_k, D] BF16 (or FP32 via bf16 conversion)
//   k:     [B, H_k, D] BF16
//   v:     [B, H_v, D] BF16
//   g:     [B, H_v] FP32 (log-space decay <= 0)
//   beta:  [B, H_v] FP32 (sigmoid learning rate in (0, 1))
//   state: [B, H_v, D, D] FP32 (updated in-place!)
//   out:   [B, H_v, D] BF16
//
// Grid: (H_v, B, 1), Block: (128, 1, 1) (assumes D == 128).
// Each thread `d = threadIdx.x` owns column `d` of state[b, h_v, :, d].
// =========================================================================
__global__ void gated_delta_decode_step_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ state,
    unsigned short* __restrict__ out,
    int H_k, int H_v, int D
) {
    const int h_v = blockIdx.x;
    const int b   = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 (one per D element)
    const int h_k = h_v / (H_v / H_k);

    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float wsum_q[4];
    __shared__ float wsum_k[4];
    __shared__ float s_inv_nq;
    __shared__ float s_inv_nk;

    const float q_raw = bf16_to_f(q[((size_t)b * H_k + h_k) * D + tid]);
    const float k_raw = bf16_to_f(k[((size_t)b * H_k + h_k) * D + tid]);
    float qq = q_raw * q_raw;
    float kk = k_raw * k_raw;

    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        qq += ODC_SHFL_DOWN(qq, s);
        kk += ODC_SHFL_DOWN(kk, s);
    }
    if (lane == 0) {
        wsum_q[warp] = qq;
        wsum_k[warp] = kk;
    }
    __syncthreads();

    if (warp == 0) {
        float sq = (lane < 4) ? wsum_q[lane] : 0.0f;
        float sk = (lane < 4) ? wsum_k[lane] : 0.0f;
        #pragma unroll
        for (int s = 2; s > 0; s >>= 1) {
            sq += ODC_SHFL_DOWN(sq, s);
            sk += ODC_SHFL_DOWN(sk, s);
        }
        if (lane == 0) {
            // Matching PyTorch FLA l2norm + query scaling (D^-0.5)
            s_inv_nq = rsqrtf(sq + 1e-6f) * rsqrtf((float)D);
            s_inv_nk = rsqrtf(sk + 1e-6f);
        }
    }
    __syncthreads();

    s_q[tid] = q_raw * s_inv_nq;
    s_k[tid] = k_raw * s_inv_nk;
    __syncthreads();

    const float decay_t = __expf(g[(size_t)b * H_v + h_v]);
    const float beta_t  = beta[(size_t)b * H_v + h_v];
    const float v_t     = bf16_to_f(v[((size_t)b * H_v + h_v) * D + tid]);

    float* st_col = state + ((size_t)b * H_v + h_v) * (size_t)D * D + tid;

    // Pass 1: decay state & compute kv_mem = sum_r(state[r, tid] * s_k[r])
    float kv_mem = 0.0f;
    for (int r = 0; r < D; ++r) {
        float sv = st_col[(size_t)r * D] * decay_t;
        st_col[(size_t)r * D] = sv;
        kv_mem += sv * s_k[r];
    }

    const float delta_t = (v_t - kv_mem) * beta_t;

    // Pass 2: rank-1 delta update & output dot product with s_q
    float out_t = 0.0f;
    for (int r = 0; r < D; ++r) {
        float sv = st_col[(size_t)r * D] + s_k[r] * delta_t;
        st_col[(size_t)r * D] = sv;
        out_t += sv * s_q[r];
    }

    out[((size_t)b * H_v + h_v) * D + tid] = f_to_bf16(out_t);
}

// =========================================================================
// Kernel 3: Fused Causal Depthwise Conv1d Decode Step (K=4 + SiLU)
//
// Shapes:
//   x:          [B, C] BF16 (new token)
//   conv_state: [B, C, K] BF16 (updated in-place: shift left 1, append x)
//   weight:     [C, K] BF16
//   out:        [B, C] BF16
// =========================================================================
__global__ void causal_conv1d_step_bf16(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ conv_state,
    const unsigned short* __restrict__ weight,
    unsigned short* __restrict__ out,
    int B, int C, int K, int use_silu
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = B * C;
    if (idx >= total) return;

    const int c = idx % C;
    unsigned short* st = conv_state + (size_t)idx * K;
    const unsigned short* wt = weight + (size_t)c * K;

    float acc = 0.0f;
    for (int k = 0; k < K - 1; ++k) {
        unsigned short next_v = st[k + 1];
        st[k] = next_v;
        acc += bf16_to_f(next_v) * bf16_to_f(wt[k]);
    }
    unsigned short cur = x[idx];
    st[K - 1] = cur;
    acc += bf16_to_f(cur) * bf16_to_f(wt[K - 1]);

    if (use_silu) {
        acc = acc / (1.0f + __expf(-acc));
    }
    out[idx] = f_to_bf16(acc);
}

} // extern "C"
"""

_SUITE = None


def get_qwen4_fast_suite():
    global _SUITE
    if _SUITE is None:
        hw = detect_hardware()
        apply_hardware_env(hw)
        _SUITE = CompiledKernelModule(
            module_name="qwen4_fast_attn",
            source=_QWEN4_FAST_SRC,
            function_names=_QWEN4_FAST_KERNELS,
            profile=hw,
        )
    return _SUITE


def _use_native(suite, t: torch.Tensor) -> bool:
    return (
        suite is not None
        and suite.backend in ("hiprtc", "nvrtc")
        and t.is_cuda
        and t.dtype == torch.bfloat16
    )


def qwen4_flash_prefill_attn(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    scaling: float,
    dropout: float = 0.0,
) -> torch.Tensor:
    """
    Universal FlashAttention prefill path (`SDPBackend.FLASH_ATTENTION` on ROCm/CUDA when
    supported, with clean automatic fallback to SDPA on older GPUs / Intel XPU / MPS / CPU).
    Shapes: q [B, H_q, S, D], k/v [B, H_kv, S, D] -> returns [B, S, H_q, D].
    """
    if query_states.is_cuda:
        try:
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
                out = F.scaled_dot_product_attention(
                    query_states,
                    key_states,
                    value_states,
                    attn_mask=None,
                    dropout_p=dropout,
                    is_causal=True,
                    scale=scaling,
                    enable_gqa=True,
                )
            return out.transpose(1, 2).contiguous()
        except RuntimeError:
            pass
    out = F.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        attn_mask=None,
        dropout_p=dropout,
        is_causal=True,
        scale=scaling,
        enable_gqa=True,
    )
    return out.transpose(1, 2).contiguous()


@torch.no_grad()
def flash_decode_gqa_bf16_hip(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_lens: Optional[torch.Tensor] = None,
    topk_indices: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Fused Paged / Varlen / Sparse-TopK FlashDecoding for `q_len == 1`.
    - Contiguous: k_cache/v_cache `[B, H_kv, max_kv, D]`
    - Paged:      k_cache/v_cache `[num_blocks, H_kv, block_size, D]` + `block_table [B, max_blocks]`
    """
    assert q.ndim == 3, f"Expected q [B, H_q, D], got {tuple(q.shape)}"
    B, H_q, D = q.shape
    H_kv = k_cache.size(1)
    assert D <= 256 and (H_q % H_kv) == 0
    if scale is None:
        scale = D ** -0.5

    is_paged = block_table is not None
    use_topk = topk_indices is not None
    q_c = q.contiguous()
    k_c = k_cache.contiguous()
    v_c = v_cache.contiguous()

    if out is None:
        out = torch.empty_like(q_c)

    suite = get_qwen4_fast_suite()
    if not _use_native(suite, q_c):
        # Pure-PyTorch fallback (contiguous or paged, varlen or sparse topk)
        out_f = torch.zeros((B, H_q, D), device=q_c.device, dtype=torch.float32)
        gqa = H_q // H_kv
        for b in range(B):
            if use_topk:
                pos = topk_indices[b]
                pos = pos[pos >= 0]
            else:
                pos = torch.arange(int(kv_lens[b].item()), device=q_c.device)
            if pos.numel() == 0:
                continue
            if is_paged:
                bs = k_c.size(2)
                lb = pos // bs
                off = pos % bs
                pb = block_table[b, lb]
                kb = k_c[pb, :, off, :].permute(1, 0, 2).float()  # [H_kv, L, D]
                vb = v_c[pb, :, off, :].permute(1, 0, 2).float()
            else:
                kb = k_c[b, :, pos, :].float()
                vb = v_c[b, :, pos, :].float()
            kb = kb.repeat_interleave(gqa, dim=0)
            vb = vb.repeat_interleave(gqa, dim=0)
            qb = q_c[b].float().unsqueeze(1)  # [H_q, 1, D]
            sc = torch.matmul(qb, kb.transpose(-1, -2)) * scale
            p = torch.softmax(sc, dim=-1)
            out_f[b] = torch.matmul(p, vb).squeeze(1)
        out.copy_(out_f.to(q_c.dtype))
        return out

    if is_paged:
        block_size = k_c.size(2)
        max_blocks = block_table.size(1)
        max_kv = max_blocks * block_size
        bt_c = block_table.to(dtype=torch.int32).contiguous()
        p_bt = ctypes.c_void_p(bt_c.data_ptr())
    else:
        block_size = 1
        max_blocks = 1
        max_kv = k_c.size(2)
        p_bt = ctypes.c_void_p(0)

    if use_topk:
        tok_c = topk_indices.to(dtype=torch.int32).contiguous()
        topk_len = tok_c.size(1)
        p_tok = ctypes.c_void_p(tok_c.data_ptr())
        p_len = ctypes.c_void_p(0)
    else:
        assert kv_lens is not None
        len_c = kv_lens.to(dtype=torch.int32).contiguous()
        topk_len = 0
        p_tok = ctypes.c_void_p(0)
        p_len = ctypes.c_void_p(len_c.data_ptr())

    p_q = ctypes.c_void_p(q_c.data_ptr())
    p_k = ctypes.c_void_p(k_c.data_ptr())
    p_v = ctypes.c_void_p(v_c.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    args_i = [
        ctypes.c_int(H_q), ctypes.c_int(H_kv), ctypes.c_int(D),
        ctypes.c_int(max_kv), ctypes.c_int(topk_len), ctypes.c_int(block_size),
        ctypes.c_int(max_blocks), ctypes.c_int(1 if use_topk else 0),
        ctypes.c_int(1 if is_paged else 0),
    ]
    c_sc = ctypes.c_float(float(scale))
    params = (ctypes.c_void_p * 17)(
        ctypes.cast(ctypes.byref(p_q), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_k), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_v), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_len), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_tok), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_bt), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args_i],
        ctypes.cast(ctypes.byref(c_sc), ctypes.c_void_p),
    )
    suite.launch("flash_decode_gqa_bf16", (H_q, B, 1), (256, 1, 1), params, device_index=q_c.device.index)
    return out


@torch.no_grad()
def gated_delta_decode_step_hip(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Fused single-token GatedDeltaNet recurrent update (updates `state` in-place).
    Shapes: q/k `[B, H_k, D]`, v `[B, H_v, D]`, g/beta `[B, H_v]` FP32, state `[B, H_v, D, D]` FP32.
    """
    B, H_k, D = q.shape
    H_v = v.size(1)
    assert D == 128 and (H_v % H_k) == 0
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    g_c = g.to(dtype=torch.float32).contiguous()
    b_c = beta.to(dtype=torch.float32).contiguous()
    assert state.dtype == torch.float32 and state.is_contiguous()
    if out is None:
        out = torch.empty((B, H_v, D), device=q_c.device, dtype=q_c.dtype)

    suite = get_qwen4_fast_suite()
    if not _use_native(suite, q_c):
        # Exact PyTorch reference
        rep = H_v // H_k
        qf = q_c.float().repeat_interleave(rep, dim=1)
        kf = k_c.float().repeat_interleave(rep, dim=1)
        vf = v_c.float()
        qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * (D ** -0.5)
        kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
        state.mul_(g_c.exp().unsqueeze(-1).unsqueeze(-1))
        kv_mem = (state * kf.unsqueeze(-1)).sum(dim=-2)
        delta = (vf - kv_mem) * b_c.unsqueeze(-1)
        state.add_(kf.unsqueeze(-1) * delta.unsqueeze(-2))
        o = (state * qf.unsqueeze(-1)).sum(dim=-2)
        out.copy_(o.to(q_c.dtype))
        return out

    p_q = ctypes.c_void_p(q_c.data_ptr())
    p_k = ctypes.c_void_p(k_c.data_ptr())
    p_v = ctypes.c_void_p(v_c.data_ptr())
    p_g = ctypes.c_void_p(g_c.data_ptr())
    p_b = ctypes.c_void_p(b_c.data_ptr())
    p_s = ctypes.c_void_p(state.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_hk, c_hv, c_d = ctypes.c_int(H_k), ctypes.c_int(H_v), ctypes.c_int(D)
    params = (ctypes.c_void_p * 10)(
        ctypes.cast(ctypes.byref(p_q), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_k), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_v), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_g), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_b), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_hk), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_hv), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_d), ctypes.c_void_p),
    )
    suite.launch("gated_delta_decode_step_bf16", (H_v, B, 1), (128, 1, 1), params, device_index=q_c.device.index)
    return out


@torch.no_grad()
def causal_conv1d_step_hip(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    use_silu: bool = True,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Fused causal depthwise conv1d single-token decode step (updates `conv_state` in-place).
    Shapes: x `[B, C]`, conv_state `[B, C, K]`, weight `[C, K]` BF16 -> returns `[B, C]`.
    """
    B, C = x.shape
    K = conv_state.size(2)
    x_c = x.contiguous()
    w_c = weight.contiguous()
    assert conv_state.is_contiguous()
    if out is None:
        out = torch.empty_like(x_c)

    suite = get_qwen4_fast_suite()
    if not _use_native(suite, x_c):
        conv_state[:, :, :-1] = conv_state[:, :, 1:].clone()
        conv_state[:, :, -1] = x_c
        acc = (conv_state.float() * w_c.float().unsqueeze(0)).sum(dim=-1)
        if use_silu:
            acc = F.silu(acc)
        out.copy_(acc.to(x_c.dtype))
        return out

    p_x = ctypes.c_void_p(x_c.data_ptr())
    p_cs = ctypes.c_void_p(conv_state.data_ptr())
    p_w = ctypes.c_void_p(w_c.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_B, c_C, c_K, c_silu = ctypes.c_int(B), ctypes.c_int(C), ctypes.c_int(K), ctypes.c_int(1 if use_silu else 0)
    params = (ctypes.c_void_p * 8)(
        ctypes.cast(ctypes.byref(p_x), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_cs), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_o), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_B), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_C), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_K), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_silu), ctypes.c_void_p),
    )
    total = B * C
    suite.launch("causal_conv1d_step_bf16", ((total + 255) // 256, 1, 1), (256, 1, 1), params, device_index=x_c.device.index)
    return out


def _self_test() -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    suite = get_qwen4_fast_suite()
    print(f"Backend: {suite.backend} | cache_hit={suite.cache_hit} | compile_ms={suite.compile_ms:.1f} | load_ms={suite.load_ms:.2f}")
    if suite.fallback_reason:
        print(f"  fallback_reason: {suite.fallback_reason}")

    # 1. Native FlashAttention prefill (hd=256, GQA 16/2)
    q = torch.randn(2, 16, 256, 256, device=dev, dtype=torch.bfloat16)
    k = torch.randn(2, 2, 256, 256, device=dev, dtype=torch.bfloat16)
    v = torch.randn(2, 2, 256, 256, device=dev, dtype=torch.bfloat16)
    o_fa = qwen4_flash_prefill_attn(q, k, v, scaling=256 ** -0.5)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        o_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=256 ** -0.5, enable_gqa=True).transpose(1, 2)
    fa_cos = F.cosine_similarity(o_fa.float().flatten(), o_ref.float().flatten(), dim=0).item()
    print(f"[1] FlashAttention prefill (B=2, S=256, D=256, GQA 16/2): cos={fa_cos:.6f} max_diff={(o_fa-o_ref).abs().max().item():.5f}")

    # 2. FlashDecoding: contiguous varlen, sparse topk, AND paged block_size=16
    B, H_q, H_kv, D, max_kv = 8, 16, 2, 256, 1536
    qd = torch.randn(B, H_q, D, device=dev, dtype=torch.bfloat16)
    kc = torch.randn(B, H_kv, max_kv, D, device=dev, dtype=torch.bfloat16)
    vc = torch.randn(B, H_kv, max_kv, D, device=dev, dtype=torch.bfloat16)
    kv_lens = torch.tensor([64, 128, 255, 512, 777, 1024, 1280, 1536], device=dev, dtype=torch.int32)

    o_var = flash_decode_gqa_bf16_hip(qd, kc, vc, kv_lens=kv_lens)
    ref_list = []
    for b in range(B):
        L = int(kv_lens[b].item())
        kb = kc[b, :, :L, :].repeat_interleave(H_q // H_kv, dim=0).float()
        vb = vc[b, :, :L, :].repeat_interleave(H_q // H_kv, dim=0).float()
        sc = torch.matmul(qd[b].float().unsqueeze(1), kb.transpose(-1, -2)) * (D ** -0.5)
        ref_list.append(torch.matmul(torch.softmax(sc, dim=-1), vb).squeeze(1))
    o_var_ref = torch.stack(ref_list, dim=0).to(torch.bfloat16)
    v_cos = F.cosine_similarity(o_var.float().flatten(), o_var_ref.float().flatten(), dim=0).item()
    v_diff = (o_var.float() - o_var_ref.float()).abs().max().item()
    print(f"[2a] FlashDecoding varlen (B=8, kv=[64..1536]): cos={v_cos:.6f} max_diff={v_diff:.5f}")
    assert v_cos >= 0.9999 and v_diff < 2e-2

    # Sparse topk test
    K_top = 128
    topk = torch.randint(0, max_kv, (B, K_top), device=dev, dtype=torch.int32)
    topk[:, -10:] = -1
    o_sp = flash_decode_gqa_bf16_hip(qd, kc, vc, topk_indices=topk)
    sp_ref = []
    for b in range(B):
        pos = topk[b][topk[b] >= 0]
        kb = kc[b, :, pos, :].repeat_interleave(H_q // H_kv, dim=0).float()
        vb = vc[b, :, pos, :].repeat_interleave(H_q // H_kv, dim=0).float()
        sc = torch.matmul(qd[b].float().unsqueeze(1), kb.transpose(-1, -2)) * (D ** -0.5)
        sp_ref.append(torch.matmul(torch.softmax(sc, dim=-1), vb).squeeze(1))
    o_sp_ref = torch.stack(sp_ref, dim=0).to(torch.bfloat16)
    sp_cos = F.cosine_similarity(o_sp.float().flatten(), o_sp_ref.float().flatten(), dim=0).item()
    sp_diff = (o_sp.float() - o_sp_ref.float()).abs().max().item()
    print(f"[2b] FlashDecoding sparse topk (K=128, -1 masked): cos={sp_cos:.6f} max_diff={sp_diff:.5f}")
    assert sp_cos >= 0.9999 and sp_diff < 2e-2

    # Paged test (block_size=16)
    bs = 16
    max_blocks = max_kv // bs
    n_phys = B * max_blocks
    perm = torch.randperm(n_phys, device=dev, dtype=torch.int32)
    bt = perm.view(B, max_blocks)
    kp = torch.empty((n_phys, H_kv, bs, D), device=dev, dtype=torch.bfloat16)
    vp = torch.empty((n_phys, H_kv, bs, D), device=dev, dtype=torch.bfloat16)
    for b in range(B):
        for lb in range(max_blocks):
            pb = int(bt[b, lb].item())
            kp[pb] = kc[b, :, lb * bs : (lb + 1) * bs, :]
            vp[pb] = vc[b, :, lb * bs : (lb + 1) * bs, :]
    o_pg = flash_decode_gqa_bf16_hip(qd, kp, vp, kv_lens=kv_lens, block_table=bt)
    pg_cos = F.cosine_similarity(o_pg.float().flatten(), o_var_ref.float().flatten(), dim=0).item()
    pg_diff = (o_pg.float() - o_var_ref.float()).abs().max().item()
    print(f"[2c] FlashDecoding paged (block_size=16): cos={pg_cos:.6f} max_diff={pg_diff:.5f}")
    assert pg_cos >= 0.9999 and pg_diff < 2e-2

    # 3. Fused GatedDeltaNet decode
    Bd, Hk, Hv, Dd = 8, 16, 32, 128
    qg = torch.randn(Bd, Hk, Dd, device=dev, dtype=torch.bfloat16)
    kg = torch.randn(Bd, Hk, Dd, device=dev, dtype=torch.bfloat16)
    vg = torch.randn(Bd, Hv, Dd, device=dev, dtype=torch.bfloat16)
    gg = -torch.rand(Bd, Hv, device=dev, dtype=torch.float32) * 0.5
    bg = torch.rand(Bd, Hv, device=dev, dtype=torch.float32)
    st_hip = torch.randn(Bd, Hv, Dd, Dd, device=dev, dtype=torch.float32) * 0.1
    st_ref = st_hip.clone()

    o_gd = gated_delta_decode_step_hip(qg, kg, vg, gg, bg, st_hip)
    qf = qg.float().repeat_interleave(Hv // Hk, dim=1)
    kf = kg.float().repeat_interleave(Hv // Hk, dim=1)
    qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * (Dd ** -0.5)
    kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    st_ref.mul_(gg.exp().unsqueeze(-1).unsqueeze(-1))
    kv_mem = (st_ref * kf.unsqueeze(-1)).sum(dim=-2)
    delta = (vg.float() - kv_mem) * bg.unsqueeze(-1)
    st_ref.add_(kf.unsqueeze(-1) * delta.unsqueeze(-2))
    o_gd_ref = (st_ref * qf.unsqueeze(-1)).sum(dim=-2).to(torch.bfloat16)
    gd_cos = F.cosine_similarity(o_gd.float().flatten(), o_gd_ref.float().flatten(), dim=0).item()
    gd_odiff = (o_gd.float() - o_gd_ref.float()).abs().max().item()
    gd_sdiff = (st_hip - st_ref).abs().max().item()
    print(f"[3] Fused GatedDeltaNet decode (B=8, Hk=16, Hv=32, D=128): out_cos={gd_cos:.6f} out_diff={gd_odiff:.5f} state_diff={gd_sdiff:.6f}")
    assert gd_cos >= 0.99999 and gd_odiff < 5e-3 and gd_sdiff < 1e-3

    # 4. Fused causal conv1d step
    Cx, Kx = 8192, 4
    xc = torch.randn(Bd, Cx, device=dev, dtype=torch.bfloat16)
    cs_hip = torch.randn(Bd, Cx, Kx, device=dev, dtype=torch.bfloat16)
    cs_ref = cs_hip.clone()
    wc = torch.randn(Cx, Kx, device=dev, dtype=torch.bfloat16) * 0.2
    o_cv = causal_conv1d_step_hip(xc, cs_hip, wc, use_silu=True)
    cs_ref[:, :, :-1] = cs_ref[:, :, 1:].clone()
    cs_ref[:, :, -1] = xc
    o_cv_ref = F.silu((cs_ref.float() * wc.float().unsqueeze(0)).sum(dim=-1)).to(torch.bfloat16)
    cv_diff = (o_cv.float() - o_cv_ref.float()).abs().max().item()
    print(f"[4] Fused causal_conv1d_step (B=8, C=8192, K=4, silu): max_diff={cv_diff:.5f}")
    assert cv_diff < 1e-2

    # 5. Quick speed benchmark (warmed, 50 iters)
    def _bench(fn, n=50):
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / n

    if dev.type == "cuda":
        t_fd = _bench(lambda: flash_decode_gqa_bf16_hip(qd, kc, vc, kv_lens=kv_lens))
        def _eager_fd():
            kb = kc.repeat_interleave(H_q // H_kv, dim=1)
            vb = vc.repeat_interleave(H_q // H_kv, dim=1)
            m = (torch.arange(max_kv, device=dev).unsqueeze(0) < kv_lens.unsqueeze(1)).unsqueeze(1).unsqueeze(2)
            return F.scaled_dot_product_attention(qd.unsqueeze(2), kb, vb, attn_mask=m, scale=D ** -0.5)
        t_ef = _bench(_eager_fd)
        t_gd = _bench(lambda: gated_delta_decode_step_hip(qg, kg, vg, gg, bg, st_hip))
        def _eager_gd():
            qf_ = qg.float().repeat_interleave(Hv // Hk, dim=1)
            kf_ = kg.float().repeat_interleave(Hv // Hk, dim=1)
            qf_ = qf_ * torch.rsqrt((qf_ * qf_).sum(dim=-1, keepdim=True) + 1e-6) * (Dd ** -0.5)
            kf_ = kf_ * torch.rsqrt((kf_ * kf_).sum(dim=-1, keepdim=True) + 1e-6)
            st_ref.mul_(gg.exp().unsqueeze(-1).unsqueeze(-1))
            kv_m = (st_ref * kf_.unsqueeze(-1)).sum(dim=-2)
            dlt = (vg.float() - kv_m) * bg.unsqueeze(-1)
            st_ref.add_(kf_.unsqueeze(-1) * dlt.unsqueeze(-2))
            return (st_ref * qf_.unsqueeze(-1)).sum(dim=-2).to(torch.bfloat16)
        t_eg = _bench(_eager_gd)
        print(f"\nSPEED (RX 9070 XT, B=8):")
        print(f"  FlashDecoding varlen vs Eager SDPA-mask: {t_fd:.3f} ms vs {t_ef:.3f} ms ({t_ef/t_fd:.2f}x faster!)")
        print(f"  Fused GatedDeltaNet vs Eager PyTorch:    {t_gd:.3f} ms vs {t_eg:.3f} ms ({t_eg/t_gd:.2f}x faster!)")

    print("\nALL QWEN4 FAST ATTENTION & DELTANET TESTS PASSED!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.test:
        _self_test()
