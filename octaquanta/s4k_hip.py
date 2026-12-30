"""
s4k_hip.py
==========
Exact Strata `S4_K` (code_id=4, 134 B per 256-weight superblock) 4-bit RHT+GPTQ
quantizer and decoder — GPU-vectorized PyTorch (ROCm/HIP, CUDA, and CPU fallback).

Superblock layout (exact parity with `Strata-odce8` `code 4` and `octaquanta-llama.cpp`
`GGML_TYPE_ODCE8_S4K = 50`):
  - Header  (6 B): `fp16 D` (2 B) | `4 x uint8 u[0..3]` (4 B, one per 64-weight group)
  - Payload (128 B): 4-bit unsigned `q in [0..15]`, packed `pl[i] = q[2*i] | (q[2*i+1] << 4)`
  - Effective step scale per group g in [0..3]: `eff[g] = float(D) * (u[g] / 255.0)`
  - Decoded weight: `w = eff[g] * (q - 7.5) = (0.5 * eff[g]) * (2 * q - 15)`
"""

from __future__ import annotations

import ctypes
from typing import Optional, Tuple

import torch

from .odc_hw_backend import CompiledKernelModule, apply_hardware_env, detect_hardware

QK_S4K_SB = 256
S4K_GROUP_SIZE = 64
S4K_HALF = 7.5
S4K_PAYLOAD_BYTES = 128
S4K_SB_BYTES = 134
_CLIP_GRID = (0.78, 0.84, 0.89, 0.94, 0.97, 1.00)

_S4K_KERNELS = ["s4k_gptq_panel64_f32"]

_S4K_SRC = r"""
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define S4K_SHFL(v, src) __shfl((v), (src), 32)
#else
#define S4K_SHFL(v, src) __shfl_sync(0xFFFFFFFFu, (v), (src), 32)
#endif

extern "C" __global__ void __launch_bounds__(128) s4k_gptq_panel64_f32(
    const float* __restrict__ W_blk,     // [M, 64]
    const float* __restrict__ U_blk,     // [64, 64] upper triangular Cholesky of H^-1
    const float* __restrict__ s_g,       // [M] step scale for this 64-col group
    const float* __restrict__ inv_g,     // [M] inverse step scale
    unsigned char* __restrict__ Q_int,   // [M, 64] uint8 q in [0..15]
    float* __restrict__ Err,             // [M, 64] GPTQ error panel
    int M
) {
    __shared__ float sU[64][64];
    const int tid = threadIdx.x;
    for (int idx = tid; idx < 4096; idx += 128) {
        sU[idx >> 6][idx & 63] = U_blk[idx];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= M) return;

    const float sc = s_g[r];
    const float isc = inv_g[r];
    const int row_off = r * 64;
    float w0 = W_blk[row_off + lane];
    float w1 = W_blk[row_off + lane + 32];

    for (int j = 0; j < 64; ++j) {
        const int owner = j & 31;
        const float w_cand = (j < 32) ? w0 : w1;
        float err_j = 0.0f;
        if (lane == owner) {
            float q_u = floorf(w_cand * isc + 8.0f);
            if (q_u < 0.0f) q_u = 0.0f;
            if (q_u > 15.0f) q_u = 15.0f;
            const float q_f = (q_u - 7.5f) * sc;
            float d_j = sU[j][j];
            if (d_j < 1e-12f) d_j = 1e-12f;
            err_j = (w_cand - q_f) / d_j;
            Q_int[row_off + j] = (unsigned char)q_u;
            Err[row_off + j] = err_j;
        }
        err_j = S4K_SHFL(err_j, owner);
        if (lane > j) {
            w0 -= err_j * sU[j][lane];
        }
        if ((lane + 32) > j) {
            w1 -= err_j * sU[j][lane + 32];
        }
    }
}
"""

_S4K_SUITE: Optional[CompiledKernelModule] = None


def get_s4k_suite() -> CompiledKernelModule:
    global _S4K_SUITE
    if _S4K_SUITE is None:
        hw = detect_hardware()
        apply_hardware_env(hw)
        _S4K_SUITE = CompiledKernelModule(
            module_name="s4k_gptq_suite",
            source=_S4K_SRC,
            function_names=_S4K_KERNELS,
            profile=hw,
        )
    return _S4K_SUITE


def quantize_s4k_strata_subscales_f32(
    inv_eff: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize per-64 inverse step scales `[M, n_grp]` to exact `.strata v1.1` `fp16 D + 4x u8`.

    Returns `(eff_q [M, n_grp], D_f16 [M, n_sb], u8 [M, n_sb, 4])` where
    `eff_q = float(D_f16) * (u8 / 255.0)`.
    """
    M, n_grp = inv_eff.shape
    assert n_grp % 4 == 0, f"n_grp must be divisible by 4, got {n_grp}"
    n_sb = n_grp // 4
    s = inv_eff.float().clamp(min=0.0).reshape(M, n_sb, 4)
    d_max = s.max(dim=-1).values
    D_f16 = d_max.to(torch.float16)
    D_f32 = D_f16.float()
    denom = torch.where(D_f32 > 0.0, D_f32, torch.ones_like(D_f32)).unsqueeze(-1)
    u = torch.round((s / denom) * 255.0).clamp(0.0, 255.0)
    u = torch.where((s > 0.0) & (u < 1.0), torch.ones_like(u), u)
    u = torch.where(D_f32.unsqueeze(-1) > 0.0, u, torch.zeros_like(u))
    u8 = u.to(torch.uint8)
    eff_q = (D_f32.unsqueeze(-1) * (u8.float() / 255.0)).reshape(M, n_grp)
    return eff_q, D_f16, u8


def _pack_q_u8_to_bytes(q_u8: torch.Tensor) -> torch.Tensor:
    """Pack `[M, N]` uint8 nibbles `q in [0..15]` into `[M, N // 256, 128]` uint8 bytes."""
    M, N = q_u8.shape
    assert N % QK_S4K_SB == 0
    q2 = q_u8.reshape(M, N // QK_S4K_SB, 128, 2)
    return (q2[..., 0] | (q2[..., 1] << 4)).contiguous().to(torch.uint8)


def _unpack_bytes_to_q_f32(pk_u8: torch.Tensor, M: int, N: int) -> torch.Tensor:
    """Unpack `[M, N // 256, 128]` uint8 bytes into `[M, N]` float32 `q in [0..15]`."""
    pk = pk_u8.reshape(M, N // QK_S4K_SB, 128)
    lo = (pk & 0x0F).float()
    hi = ((pk >> 4) & 0x0F).float()
    return torch.stack((lo, hi), dim=-1).reshape(M, N)


@torch.no_grad()
def decode_s4k_f32_hip(pk_u8: torch.Tensor, eff_f32: torch.Tensor, M: int, N: int) -> torch.Tensor:
    """Decode packed S4_K `[M, N//256, 128]` bytes + `[M, N//64]` step scales to `[M, N]` FP32."""
    q = _unpack_bytes_to_q_f32(pk_u8, M, N)
    eff = eff_f32.float().reshape(M, N // S4K_GROUP_SIZE, 1)
    return ((q - S4K_HALF).reshape(M, N // S4K_GROUP_SIZE, S4K_GROUP_SIZE) * eff).reshape(M, N)


@torch.no_grad()
def opt_scale_s4k_hip(
    W: torch.Tensor,
    H_diag: Optional[torch.Tensor] = None,
    group_size: int = S4K_GROUP_SIZE,
) -> torch.Tensor:
    """Hessian-weighted clipping grid search returning optimal step scale `eff [M, N // group_size]`."""
    assert group_size == S4K_GROUP_SIZE
    Wf = W.float()
    M, N = Wf.shape
    n_grp = N // group_size
    Wg = Wf.reshape(M, n_grp, group_size)
    if H_diag is not None:
        Hg = H_diag.float().clamp(min=1e-12).reshape(1, n_grp, group_size)
    else:
        Hg = torch.ones((1, n_grp, group_size), device=Wf.device, dtype=torch.float32)

    amax = Wg.abs().amax(dim=-1, keepdim=True)  # [M, n_grp, 1]
    best_err = torch.full((M, n_grp), float("inf"), device=Wf.device, dtype=torch.float32)
    best_s = (amax / S4K_HALF).squeeze(-1)

    for c in _CLIP_GRID:
        s = (amax * float(c)) / S4K_HALF
        inv = torch.where(s > 0.0, 1.0 / s.clamp(min=1e-12), torch.zeros_like(s))
        q = torch.floor(Wg * inv + (S4K_HALF + 0.5)).clamp(0.0, 15.0)
        dq = (q - S4K_HALF) * s - Wg
        err = (dq * dq * Hg).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s.squeeze(-1), best_s)
    return best_s


@torch.no_grad()
def _gptq_pass_s4k(
    W: torch.Tensor,
    U_gptq: torch.Tensor,
    eff: torch.Tensor,
    group_size: int = S4K_GROUP_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single block-64 Cholesky GPTQ pass for S4_K with fixed per-64 step scales `eff [M, n_grp]`."""
    M, N = W.shape
    W_work = W.float().clone()
    Q_int = torch.empty((M, N), device=W.device, dtype=torch.uint8)
    Q_val = torch.empty((M, N), device=W.device, dtype=torch.float32)
    inv_eff = torch.where(eff > 0.0, 1.0 / eff.clamp(min=1e-12), torch.zeros_like(eff))

    suite = get_s4k_suite() if W.is_cuda else None
    use_gpu_kernel = (suite is not None and suite.backend in ("hiprtc", "nvrtc") and group_size == S4K_GROUP_SIZE)

    if use_gpu_kernel:
        Q_blk_buf = torch.empty((M, group_size), device=W.device, dtype=torch.uint8)
        Err_buf = torch.empty((M, group_size), device=W.device, dtype=torch.float32)
        U_f = U_gptq.float().contiguous()
        grid = ((M + 3) // 4, 1, 1)
        block = (128, 1, 1)
        for i1 in range(0, N, group_size):
            i2 = i1 + group_size
            g = i1 // group_size
            s_g = eff[:, g].contiguous()
            inv_g = inv_eff[:, g].contiguous()
            W_blk = W_work[:, i1:i2].contiguous()
            U_blk = U_f[i1:i2, i1:i2].contiguous()
            p_w = ctypes.c_void_p(W_blk.data_ptr())
            p_u = ctypes.c_void_p(U_blk.data_ptr())
            p_s = ctypes.c_void_p(s_g.data_ptr())
            p_i = ctypes.c_void_p(inv_g.data_ptr())
            p_q = ctypes.c_void_p(Q_blk_buf.data_ptr())
            p_e = ctypes.c_void_p(Err_buf.data_ptr())
            c_m = ctypes.c_int(M)
            params = (ctypes.c_void_p * 7)(
                ctypes.cast(ctypes.byref(p_w), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_u), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_s), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_i), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_q), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(p_e), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_m), ctypes.c_void_p),
            )
            suite.launch("s4k_gptq_panel64_f32", grid, block, params, device_index=W.device.index)
            Q_int[:, i1:i2] = Q_blk_buf
            Q_val[:, i1:i2] = (Q_blk_buf.float() - S4K_HALF) * s_g.unsqueeze(-1)
            if i2 < N:
                W_work[:, i2:] -= Err_buf @ U_f[i1:i2, i2:]
        return Q_val, Q_int

    for i1 in range(0, N, group_size):
        i2 = i1 + group_size
        g = i1 // group_size
        s_g = eff[:, g : g + 1]
        inv_g = inv_eff[:, g : g + 1]
        W_blk = W_work[:, i1:i2].clone()
        Err = torch.zeros_like(W_blk)
        U_blk = U_gptq[i1:i2, i1:i2]
        d_blk = U_blk.diagonal()
        for j in range(group_size):
            w_col = W_blk[:, j : j + 1]
            q_u = torch.floor(w_col * inv_g + (S4K_HALF + 0.5)).clamp(0.0, 15.0)
            q_f = (q_u - S4K_HALF) * s_g
            Q_int[:, i1 + j] = q_u.squeeze(-1).to(torch.uint8)
            Q_val[:, i1 + j] = q_f.squeeze(-1)
            err_j = (w_col - q_f) / d_blk[j].clamp(min=1e-12)
            Err[:, j] = err_j.squeeze(-1)
            if j + 1 < group_size:
                W_blk[:, j + 1 :] -= err_j @ U_blk[j : j + 1, j + 1 :]
        if i2 < N:
            W_work[:, i2:] -= Err @ U_gptq[i1:i2, i2:]

    return Q_val, Q_int


@torch.no_grad()
def _refit_s4k_scales_hessian(
    W_orig: torch.Tensor,
    Q_int: torch.Tensor,
    H_diag: torch.Tensor,
    eff_cur: torch.Tensor,
    group_size: int = S4K_GROUP_SIZE,
) -> torch.Tensor:
    """Closed-form diagonal-Hessian least-squares step-scale refit per 64-weight group."""
    M, N = W_orig.shape
    n_grp = N // group_size
    Wg = W_orig.float().reshape(M, n_grp, group_size)
    Cg = (Q_int.float() - S4K_HALF).reshape(M, n_grp, group_size)
    Hg = H_diag.float().clamp(min=1e-12).reshape(1, n_grp, group_size)
    num = (Hg * Wg * Cg).sum(dim=-1)
    den = (Hg * Cg * Cg).sum(dim=-1)
    s_new = torch.where(den > 1e-12, (num / den.clamp(min=1e-12)).clamp(min=0.0), eff_cur)
    return torch.where(s_new > 0.0, s_new, eff_cur)


@torch.no_grad()
def pack_s4k_opt_hip(
    W: torch.Tensor,
    U_gptq: Optional[torch.Tensor],
    H_rot: Optional[torch.Tensor],
    group_size: int = S4K_GROUP_SIZE,
    alt_rounds: int = 2,
    use_gptq: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[M, N]` rotated weights into exact Strata `S4_K` (`code 4`, `134 B/256`).

    Returns `(Q_f32 [M, N], pk_u8 [M, N//256, 128], eff_q [M, N//64])` where `Q_f32`
    matches exact hardware-rounded `fp16 D * (u8 / 255.0)` superblock decoding.
    """
    Wf = W.float()
    M, N = Wf.shape
    assert N % QK_S4K_SB == 0, f"S4_K requires N % 256 == 0, got {N}"
    assert group_size == S4K_GROUP_SIZE

    H_diag = H_rot.diagonal().to(device=Wf.device, dtype=torch.float32) if H_rot is not None else torch.ones(N, device=Wf.device, dtype=torch.float32)
    eff = opt_scale_s4k_hip(Wf, H_diag, group_size=group_size)
    eff_q, _, _ = quantize_s4k_strata_subscales_f32(eff)

    if use_gptq and U_gptq is not None:
        U_f = U_gptq.float()
        rounds = max(1, int(alt_rounds) + 1)
        Q_int = torch.empty((M, N), device=Wf.device, dtype=torch.uint8)
        for r in range(rounds):
            _, Q_int = _gptq_pass_s4k(Wf, U_f, eff_q, group_size=group_size)
            if r + 1 < rounds:
                eff = _refit_s4k_scales_hessian(Wf, Q_int, H_diag, eff_q, group_size=group_size)
                eff_q, _, _ = quantize_s4k_strata_subscales_f32(eff)
        # Final exact Hessian scale polish with frozen codes
        eff = _refit_s4k_scales_hessian(Wf, Q_int, H_diag, eff_q, group_size=group_size)
        eff_q, _, _ = quantize_s4k_strata_subscales_f32(eff)
    else:
        n_grp = N // group_size
        inv = torch.where(eff_q > 0.0, 1.0 / eff_q.clamp(min=1e-12), torch.zeros_like(eff_q)).unsqueeze(-1)
        Q_int = torch.floor(Wf.reshape(M, n_grp, group_size) * inv + (S4K_HALF + 0.5)).clamp(0.0, 15.0).to(torch.uint8).reshape(M, N)

    pk_u8 = _pack_q_u8_to_bytes(Q_int)
    Q_f32 = decode_s4k_f32_hip(pk_u8, eff_q, M, N)
    return Q_f32, pk_u8, eff_q
