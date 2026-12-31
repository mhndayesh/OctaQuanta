"""
export_odce8_qwen4_gguf.py
==========================
Streaming RAM-Capped (40.0 GB OS JobObject Hard Cap!) GGUF v3 Exporter for all 5
verified `Qwen4-35B-A3B` `ODCE8` checkpoints into native C++ `llama.cpp` format.

Outputs 2-shard GGUF pairs under `checkpoints/gguf_odce8/<model>/`:
  - `<model>-00001-of-00002.gguf` (all 40 transformer layers + ODCE8 KV signs)
  - `<model>-00002-of-00002.gguf` (`per_layer_token_embd.weight` 160,003,584 x 128)

Engram shard sharing via NTFS hardlinks:
  - `v1_int4`, `v3a_balanced`, `v3c_mixed_2b3b` -> `shared_engram_q4_0.gguf` (11.52 GB, Q4_0)
  - `v3b_e8_engram` -> `ODCE8_3B_128` (8.00 GB exact!)
  - `v2_int8`       -> `F8_E4M3` (20.48 GB + scalar `per_layer_token_embd.scale` in shard 1)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

from .ram_guard import enforce_ram_cap, get_ram_usage_gb
from .odc_e8_runtime import make_rht_signs_i8

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_I8 = 24
GGML_TYPE_BF16 = 30
GGML_TYPE_F8_E4M3 = 43
GGML_TYPE_ODCE8_3B = 44
GGML_TYPE_ODCE8_2B = 45
GGML_TYPE_ODCE8_3B_128 = 46
GGML_TYPE_ODCE8_E8P12 = 47   # QuIP# E8P12 2.0-bit Gaussian lattice (QK=256, 70 B/sb)
GGML_TYPE_ODCE8_QTIP25 = 48  # QTIP 2.5-bit Trellis-Coded Quantization (QK=256, 86 B/sb)
GGML_TYPE_ODCE8_QTIP30 = 49  # QTIP 3.0-bit Trellis-Coded Quantization (QK=256, 102 B/sb)
GGML_TYPE_ODCE8_S4K = 50     # Strata S4_K 4.0-bit rotated+GPTQ (QK=256, 134 B/sb)

GGML_TYPE_FROM_STRATA_CODE: Dict[int, int] = {
    4: GGML_TYPE_ODCE8_S4K,
    11: GGML_TYPE_ODCE8_E8P12,
    12: GGML_TYPE_ODCE8_QTIP25,
    13: GGML_TYPE_ODCE8_QTIP30,
}

STRATA_SB_BYTES: Dict[int, int] = {
    4: 134,
    11: 70,
    12: 86,
    13: 102,
}


def repack_strata_tier2_to_gguf(strata_bytes: bytes | np.ndarray, codec_code: int) -> Tuple[np.ndarray, int]:
    """Validate and pass through exact Tier 2 .strata superblocks (codes 4/11/12/13) as GGML types 50/47/48/49."""
    if codec_code not in GGML_TYPE_FROM_STRATA_CODE:
        raise ValueError(f"Unsupported Tier 2 strata codec_code={codec_code} (expected 4, 11, 12, or 13)")
    raw = np.frombuffer(strata_bytes, dtype=np.uint8) if not isinstance(strata_bytes, np.ndarray) else strata_bytes.reshape(-1)
    sb_sz = STRATA_SB_BYTES[codec_code]
    if raw.size % sb_sz != 0:
        raise ValueError(f"Byte length {raw.size} is not a multiple of superblock size {sb_sz} for code {codec_code}")
    return np.ascontiguousarray(raw), GGML_TYPE_FROM_STRATA_CODE[codec_code]


def _pack_strata_tier2_hdr(inv_scale_64: np.ndarray, payload: np.ndarray, sb_bytes: int) -> np.ndarray:
    """Pack [M, N//256, 4] float32 per-64 inverse scales + [M, N//256, pb] uint8 payload into exact 256-w superblocks."""
    M, n_sb, _ = inv_scale_64.shape
    pb = payload.shape[-1]
    assert sb_bytes == 6 + pb
    d_max = np.max(inv_scale_64, axis=-1).astype(np.float16)
    d_f32 = d_max.astype(np.float32)
    u = np.zeros_like(inv_scale_64, dtype=np.uint8)
    nz = d_f32 > 0.0
    if nz.any():
        ratio = np.zeros_like(inv_scale_64)
        ratio[nz] = inv_scale_64[nz] / d_f32[nz, None]
        u[nz] = np.clip(np.rint(ratio[nz] * 255.0), 1, 255).astype(np.uint8)
    out = np.empty((M, n_sb, sb_bytes), dtype=np.uint8)
    out[..., :2] = d_max.view(np.uint8).reshape(M, n_sb, 2)
    out[..., 2:6] = u
    out[..., 6:] = payload
    return out.reshape(-1)


def _gptq_u_from_h_inv(H_rot: torch.Tensor, damp_rel: float = 0.01, release_input: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build damped symmetric Hessian Hs and upper Cholesky factor U of Hs^-1 (matches _prep_hessian_rot)."""
    Hs = 0.5 * (H_rot + H_rot.T)
    if release_input and H_rot.is_cuda:
        H_rot.untyped_storage().resize_(0)
    diag_mean = float(Hs.diag().mean().item())
    damp = max(1e-6, damp_rel * max(diag_mean, 1e-6))
    Hs.diagonal().add_(damp)
    big_cpu_stage = Hs.is_cuda and Hs.numel() >= (12288 * 12288)
    try:
        L = torch.linalg.cholesky(Hs)
    except RuntimeError:
        Hs.diagonal().add_(damp * 10.0 + 1e-3)
        L = torch.linalg.cholesky(Hs)
    Hs_out = Hs.cpu() if big_cpu_stage else Hs
    if big_cpu_stage:
        del Hs
        torch.cuda.empty_cache()
    H_inv = torch.cholesky_inverse(L, out=L)
    H_sym = 0.5 * (H_inv + H_inv.T)
    del H_inv
    U = torch.linalg.cholesky(H_sym, upper=True).contiguous()
    del H_sym
    return Hs_out, U


def pack_odce8_e8p12_gguf(
    w_f32_2d: torch.Tensor | np.ndarray,
    H_rot: Optional[torch.Tensor] = None,
    cd_sweeps: int = 1,
) -> Tuple[np.ndarray, int]:
    """Pack rotated [M, N] float32 weights into GGML_TYPE_ODCE8_E8P12 (47, 70 B/256)."""
    from .e8p_hip import pack_e8p12_2bit_opt_hip
    w = torch.as_tensor(w_f32_2d, dtype=torch.float32)
    M, N = w.shape
    assert N % 256 == 0, f"E8P12 requires N % 256 == 0, got {N}"
    if H_rot is None:
        H = torch.eye(N, device=w.device, dtype=torch.float32)
        U = H
    else:
        H, U = _gptq_u_from_h_inv(H_rot.to(device=w.device, dtype=torch.float32))
    _, pk, inv_eff = pack_e8p12_2bit_opt_hip(w, U, H, group_size=64, cd_sweeps=cd_sweeps, scale_format="strata_u8")
    inv_np = inv_eff.detach().cpu().numpy().reshape(M, N // 256, 4)
    pk_np = pk.detach().cpu().numpy().reshape(M, N // 256, 64)
    return _pack_strata_tier2_hdr(inv_np, pk_np, 70), GGML_TYPE_ODCE8_E8P12


def pack_odce8_qtip_gguf(
    w_f32_2d: torch.Tensor | np.ndarray,
    k_bits: int = 5,
    H_rot: Optional[torch.Tensor] = None,
    cd_sweeps: int = 1,
) -> Tuple[np.ndarray, int]:
    """Pack rotated [M, N] float32 weights into GGML_TYPE_ODCE8_QTIP25 (48, K=5) or QTIP30 (49, K=6)."""
    from .qtip_hip import build_qtip_gauss_lut_i8, pack_qtip_opt_hip, quantize_qtip_strata_subscales_f32
    if k_bits not in (5, 6):
        raise ValueError(f"k_bits must be 5 (QTIP-2.5) or 6 (QTIP-3.0), got {k_bits}")
    bits = 2.5 if k_bits == 5 else 3.0
    gtype = GGML_TYPE_ODCE8_QTIP25 if k_bits == 5 else GGML_TYPE_ODCE8_QTIP30
    pb = 80 if k_bits == 5 else 96
    w = torch.as_tensor(w_f32_2d, dtype=torch.float32)
    M, N = w.shape
    assert N % 256 == 0, f"QTIP requires N % 256 == 0, got {N}"
    if H_rot is None:
        _, pk, inv_eff = pack_qtip_opt_hip(
            w, None, None, bits=bits, group_size=64, cd_sweeps=0, scale_format="strata_u8", use_gptq=False
        )
    else:
        H, U = _gptq_u_from_h_inv(H_rot.to(device=w.device, dtype=torch.float32))
        _, pk, inv_eff = pack_qtip_opt_hip(
            w, U, H, bits=bits, group_size=64, cd_sweeps=cd_sweeps, scale_format="strata_u8", use_gptq=True
        )
    _, sc_i8_d, sc_i8 = build_qtip_gauss_lut_i8()
    _, d_f16, u8 = quantize_qtip_strata_subscales_f32(inv_eff, sc_i8)
    pk_np = pk.detach().cpu().numpy().reshape(M, N // 256, pb)
    out = np.empty((M, N // 256, 6 + pb), dtype=np.uint8)
    out[..., :2] = d_f16.detach().cpu().numpy().view(np.uint8).reshape(M, N // 256, 2)
    out[..., 2:6] = u8.detach().cpu().numpy().reshape(M, N // 256, 4)
    out[..., 6:] = pk_np
    return out.reshape(-1), gtype

GGUF_TYPE_U8 = 0
GGUF_TYPE_I8 = 1
GGUF_TYPE_U16 = 2
GGUF_TYPE_I16 = 3
GGUF_TYPE_U32 = 4
GGUF_TYPE_I32 = 5
GGUF_TYPE_F32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STR = 8
GGUF_TYPE_ARR = 9
GGUF_TYPE_U64 = 10
GGUF_TYPE_I64 = 11
GGUF_TYPE_F64 = 12

def _env_path(*names: str) -> Optional[Path]:
    for nm in names:
        val = os.environ.get(nm, "").strip()
        if val:
            return Path(val)
    return None


SRC_GGUF_META: Optional[Path] = _env_path("OCTAQUANTA_SRC_GGUF", "ODCE8_SRC_GGUF")
FP8_SRC_DIR: Optional[Path] = _env_path("OCTAQUANTA_FP8_SRC_DIR", "ODCE8_FP8_SRC_DIR")
CKPT_ROOT = Path(os.environ.get("OCTAQUANTA_CKPT_ROOT", str(Path.cwd() / "checkpoints")))
OUT_ROOT = Path(os.environ.get("OCTAQUANTA_OUT_DIR", str(CKPT_ROOT / "gguf_odce8")))
ENGRAM_INT4_DIR = CKPT_ROOT / "odc_e8_qwen4_35b_v1_int4" / "engram_int4"
ENGRAM_E8_DIR = CKPT_ROOT / "odc_e8_qwen4_35b_v3b_e8_engram" / "engram_e8_3bit"
SHARED_Q4_ENGRAM = OUT_ROOT / "shared_engram_q4_0.gguf"


# ---------------------------------------------------------------------------
# Minimal fast GGUF v3 binary reader (metadata copy) & streaming writer
# ---------------------------------------------------------------------------

def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _read_val_raw(f, t: int):
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in sz:
        return (t, f.read(sz[t]))
    if t == GGUF_TYPE_STR:
        n = struct.unpack("<Q", f.read(8))[0]
        return (t, struct.pack("<Q", n) + f.read(n))
    if t == GGUF_TYPE_ARR:
        et, ln = struct.unpack("<IQ", f.read(12))
        if et in sz:
            return (t, (et, ln, f.read(sz[et] * ln)))
        if et == GGUF_TYPE_STR:
            chunks = []
            for _ in range(ln):
                sl = struct.unpack("<Q", f.read(8))[0]
                chunks.append(struct.pack("<Q", sl) + f.read(sl))
            return (t, (et, ln, b"".join(chunks)))
        raise ValueError(f"Unsupported nested array elem type {et}")
    raise ValueError(f"Unsupported GGUF KV type {t}")


def read_template_kvs(gguf_path: Path) -> List[Tuple[str, int, Any]]:
    kvs = []
    with open(gguf_path, "rb") as f:
        magic, ver, _nt, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3, f"Bad GGUF header in {gguf_path}"
        for _ in range(n_kv):
            k = _read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            _, raw = _read_val_raw(f, t)
            kvs.append((k, t, raw))
    return kvs


def _write_str(f, s: str) -> None:
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def _write_kv_entry(f, k: str, t: int, raw) -> None:
    _write_str(f, k)
    f.write(struct.pack("<I", t))
    if t == GGUF_TYPE_ARR:
        et, ln, payload = raw
        f.write(struct.pack("<IQ", et, ln))
        f.write(payload)
    else:
        f.write(raw)


def _align32(n: int) -> int:
    return (n + 31) & ~31


def _pad32(f) -> None:
    pos = f.tell()
    rem = pos & 31
    if rem:
        f.write(b"\x00" * (32 - rem))


class StreamingGGUFWriter:
    """Two-pass-free streaming GGUF v3 writer: writes header+data cleanly with <1 GB RAM."""

    def __init__(self, path: Path, kvs: List[Tuple[str, int, Any]]):
        self.path = path
        self.kvs = kvs
        self.tensors: List[Tuple[str, Tuple[int, ...], int, int]] = []  # (name, ggml_dims, gtype, nbytes)
        self._tmp_path = path.with_suffix(".data.tmp")
        self._tmp_f = open(self._tmp_path, "wb")
        self._finalized = False
        self._data_offset = 0

    def __enter__(self) -> "StreamingGGUFWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if not self._tmp_f.closed:
            self._tmp_f.close()
        if not self._finalized and self._tmp_path.exists():
            self._tmp_path.unlink(missing_ok=True)

    def add_tensor(self, name: str, ggml_dims: Tuple[int, ...], gtype: int, data: bytes | np.ndarray | memoryview) -> None:
        if isinstance(data, np.ndarray):
            mv = memoryview(np.ascontiguousarray(data)).cast("B")
        else:
            mv = memoryview(data).cast("B")
        nbytes = len(mv)
        offset = self._data_offset
        self._tmp_f.write(mv)
        pad = _align32(nbytes) - nbytes
        if pad:
            self._tmp_f.write(b"\x00" * pad)
        self._data_offset += nbytes + pad
        self.tensors.append((name, ggml_dims, gtype, offset))

    def finalize(self) -> None:
        self._tmp_f.close()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        out_tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            with open(out_tmp, "wb") as f:
                f.write(struct.pack("<4sIQQ", b"GGUF", 3, len(self.tensors), len(self.kvs)))
                for k, t, raw in self.kvs:
                    _write_kv_entry(f, k, t, raw)
                for name, dims, gtype, offset in self.tensors:
                    _write_str(f, name)
                    f.write(struct.pack("<I", len(dims)))
                    for d in dims:
                        f.write(struct.pack("<Q", int(d)))
                    f.write(struct.pack("<IQ", int(gtype), int(offset)))
                _pad32(f)
                with open(self._tmp_path, "rb") as tf:
                    shutil.copyfileobj(tf, f, length=64 * 1024 * 1024)
                f.flush()
                os.fsync(f.fileno())
            os.replace(out_tmp, self.path)
            self._finalized = True
        except Exception:
            out_tmp.unlink(missing_ok=True)
            raise
        finally:
            self._tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Fast Vectorized Quant / Repack Helpers
# ---------------------------------------------------------------------------

def pack_q8_0(w_f32: np.ndarray) -> np.ndarray:
    """Pack [..., K] float32 -> GGML Q8_0 (34 bytes per 32 floats: f16 d, i8 qs[32])."""
    orig = w_f32.shape
    K = orig[-1]
    assert K % 32 == 0
    x_all = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(-1, K // 32, 32)
    n_rows, n_blk, _ = x_all.shape
    out = np.empty((n_rows, n_blk, 34), dtype=np.uint8)
    row_chunk = 8192
    for r0 in range(0, n_rows, row_chunk):
        r1 = min(n_rows, r0 + row_chunk)
        x = x_all[r0:r1]
        amax = np.max(np.abs(x), axis=2)
        d = (amax / 127.0).astype(np.float16)
        d_f32 = d.astype(np.float32)
        id_ = np.zeros_like(d_f32)
        np.divide(1.0, d_f32, out=id_, where=d_f32 != 0)
        qs = np.clip(np.rint(x * id_[..., None]), -127, 127).astype(np.int8)
        out[r0:r1, :, :2] = d.view(np.uint8).reshape(r1 - r0, n_blk, 2)
        out[r0:r1, :, 2:] = qs.view(np.uint8)
    return out.reshape(-1)


def pack_q4_0(w_f32: np.ndarray) -> np.ndarray:
    """Pack [..., K] float32 -> GGML Q4_0 (18 bytes per 32 floats: f16 d, u8 qs[16])."""
    orig = w_f32.shape
    K = orig[-1]
    assert K % 32 == 0
    x = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(-1, K // 32, 32)
    # Match ggml quantize_row_q4_0_ref: d = max / -8, id = 1/d
    idx_max = np.argmax(np.abs(x), axis=2, keepdims=True)
    vmax = np.take_along_axis(x, idx_max, axis=2).squeeze(2)
    d_f32 = vmax / -8.0
    d = d_f32.astype(np.float16)
    d_f32_q = d.astype(np.float32)
    id_ = np.zeros_like(d_f32_q)
    np.divide(1.0, d_f32_q, out=id_, where=d_f32_q != 0)
    q = np.clip(np.trunc(x * id_[..., None] + 8.5), 0, 15).astype(np.uint8)
    lo = q[..., :16]
    hi = q[..., 16:]
    qs = (lo | (hi << 4)).astype(np.uint8)
    out = np.empty((x.shape[0], x.shape[1], 18), dtype=np.uint8)
    out[..., :2] = d.view(np.uint8).reshape(x.shape[0], x.shape[1], 2)
    out[..., 2:] = qs
    return out.reshape(-1)


def pack_int4_g64_to_q4_0(wu4: np.ndarray, scales_f32: np.ndarray) -> np.ndarray:
    """Convert our INT4-g64 [R, 64] uint8 + [R, 2] f32 -> GGML Q4_0 [R, 4, 18] uint8."""
    R = wu4.shape[0]
    lo = (wu4 & 0x0F).astype(np.int16) - 8
    hi = (wu4 >> 4).astype(np.int16) - 8
    x = np.empty((R, 128), dtype=np.float32)
    x[:, 0::2] = lo.astype(np.float32)
    x[:, 1::2] = hi.astype(np.float32)
    x = x.reshape(R, 2, 64) * scales_f32[:, :, None]
    return pack_q4_0(x.reshape(R, 128))


def repack_odce8_3b(packed_u8: np.ndarray, inv_scale_f32: np.ndarray) -> np.ndarray:
    """Repack [..., out, in/8, 3] + [..., out] (or [..., out, in/512]) -> [..., out, in/512, 194] uint8."""
    *lead, n_e8, c3 = packed_u8.shape
    assert c3 == 3 and n_e8 % 64 == 0
    nb = n_e8 // 64
    qs = np.ascontiguousarray(packed_u8).reshape(*lead, nb, 192)
    sc = np.asarray(inv_scale_f32, dtype=np.float32)
    if sc.ndim == len(lead) + 1 and sc.shape[-1] == nb:
        d = sc.astype(np.float16)
    else:
        d = np.broadcast_to(sc.astype(np.float16)[..., None], (*lead, nb))
    out = np.empty((*lead, nb, 194), dtype=np.uint8)
    out[..., :2] = np.ascontiguousarray(d).view(np.uint8).reshape(*lead, nb, 2)
    out[..., 2:] = qs
    return out.reshape(-1)


def repack_odce8_2b(packed_u8: np.ndarray, inv_scale_f32: np.ndarray) -> np.ndarray:
    """Repack [..., out, in/8, 2] + [..., out] (or [..., out, in/512]) -> [..., out, in/512, 130] uint8."""
    *lead, n_e8, c2 = packed_u8.shape
    assert c2 == 2 and n_e8 % 64 == 0
    nb = n_e8 // 64
    qs = np.ascontiguousarray(packed_u8).reshape(*lead, nb, 128)
    sc = np.asarray(inv_scale_f32, dtype=np.float32)
    if sc.ndim == len(lead) + 1 and sc.shape[-1] == nb:
        d = sc.astype(np.float16)
    else:
        d = np.broadcast_to(sc.astype(np.float16)[..., None], (*lead, nb))
    out = np.empty((*lead, nb, 130), dtype=np.uint8)
    out[..., :2] = np.ascontiguousarray(d).view(np.uint8).reshape(*lead, nb, 2)
    out[..., 2:] = qs
    return out.reshape(-1)


def repack_odce8_3b_128(packed_u8: np.ndarray, inv_scale_f32: np.ndarray) -> np.ndarray:
    """Repack [R, 16, 3] + [R] -> [R, 50] uint8."""
    R, n_e8, c3 = packed_u8.shape
    assert n_e8 == 16 and c3 == 3
    qs = np.ascontiguousarray(packed_u8).reshape(R, 48)
    d = inv_scale_f32.astype(np.float16)
    out = np.empty((R, 50), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(R, 2)
    out[:, 2:] = qs
    return out.reshape(-1)


def dequant_int8_row(sf, prefix: str) -> np.ndarray:
    w = sf.get_tensor(f"{prefix}.weight_i8").float().numpy()
    sc = sf.get_tensor(f"{prefix}.scale_bf16").float().numpy()
    return (w * sc[:, None]).astype(np.float32)


def reorder_v_heads_np(arr: np.ndarray, axis: int, num_k: int, num_v_per_k: int, head_d: int) -> np.ndarray:
    shape = list(arr.shape)
    if axis < 0:
        axis += len(shape)
    new_shape = shape[:axis] + [num_k, num_v_per_k, head_d] + shape[axis + 1 :]
    perm = list(range(len(new_shape)))
    perm[axis], perm[axis + 1] = perm[axis + 1], perm[axis]
    return np.ascontiguousarray(arr.reshape(new_shape).transpose(perm)).reshape(shape)


# ---------------------------------------------------------------------------
# Shard 2 Writers (Engram / PLE table — streaming, < 1 GB RAM)
# ---------------------------------------------------------------------------

def _ram_gb_str() -> str:
    r = get_ram_usage_gb()
    if isinstance(r, dict):
        return f"{float(r.get('process_rss_gb', r.get('rss_gb', r.get('process_gb', 0.0)))):.2f}"
    return f"{float(r):.2f}"


def _write_engram_gguf_header(f, n_rows: int, dim: int, gtype: int, n_total_tensors: int) -> int:
    kvs = [
        ("split.no", GGUF_TYPE_U16, struct.pack("<H", 1)),
        ("split.count", GGUF_TYPE_U16, struct.pack("<H", 2)),
        ("split.tensors.count", GGUF_TYPE_I32, struct.pack("<i", n_total_tensors)),
    ]
    f.write(struct.pack("<4sIQQ", b"GGUF", 3, 1, len(kvs)))
    for k, t, raw in kvs:
        _write_kv_entry(f, k, t, raw)
    _write_str(f, "per_layer_token_embd.weight")
    f.write(struct.pack("<IQQIQ", 2, dim, n_rows, gtype, 0))
    _pad32(f)
    return f.tell()


def build_engram_q4_0_if_missing(out_path: Path, n_total_tensors: int) -> None:
    if out_path.exists():
        # Update split.tensors.count in place if needed (same byte width!)
        print(f"  [engram] reusing existing {out_path.name} ({out_path.stat().st_size/1e9:.2f} GB)")
        return
    t0 = time.perf_counter()
    print(f"  [engram] streaming INT4-g64 -> Q4_0 GGUF: {out_path} ...")
    eidx = json.loads((ENGRAM_INT4_DIR / "engram_index.json").read_text(encoding="utf-8"))
    n_rows = 0
    for sid in range(128):
        with safe_open(str(ENGRAM_INT4_DIR / f"shard_{sid:03d}.safetensors"), framework="pt", device="cpu") as sf:
            n_rows += int(sf.get_slice("w_u4").get_shape()[0])
    print(f"  [engram] total rows = {n_rows}, dim = 128")
    tmp = out_path.with_suffix(".tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "wb") as f:
        _write_engram_gguf_header(f, n_rows, 128, GGML_TYPE_Q4_0, n_total_tensors)
        for sid in range(128):
            with safe_open(str(ENGRAM_INT4_DIR / f"shard_{sid:03d}.safetensors"), framework="pt", device="cpu") as sf:
                wu4 = sf.get_tensor("w_u4").numpy()
                sc = sf.get_tensor("scales").float().numpy()
            # Chunk to keep peak RAM < 1 GB
            for r0 in range(0, wu4.shape[0], 250_000):
                r1 = min(wu4.shape[0], r0 + 250_000)
                blk = pack_int4_g64_to_q4_0(wu4[r0:r1], sc[r0:r1])
                f.write(blk.tobytes())
            if (sid + 1) % 32 == 0:
                print(f"    shard {sid+1}/128 ({time.perf_counter()-t0:.1f}s, RAM={_ram_gb_str()} GB)")
        _pad32(f)
    tmp.replace(out_path)
    print(f"  [engram] DONE {out_path.name}: {out_path.stat().st_size/1e9:.2f} GB in {time.perf_counter()-t0:.1f}s")


def build_engram_odce8_3b_128(out_path: Path, n_total_tensors: int) -> None:
    if out_path.exists():
        print(f"  [engram] reusing existing {out_path.name} ({out_path.stat().st_size/1e9:.2f} GB)")
        return
    t0 = time.perf_counter()
    print(f"  [engram] streaming E8-3bit -> ODCE8_3B_128 GGUF: {out_path} ...")
    n_rows = 0
    for sid in range(128):
        with safe_open(str(ENGRAM_E8_DIR / f"shard_{sid:03d}.safetensors"), framework="pt", device="cpu") as sf:
            n_rows += int(sf.get_slice("packed").get_shape()[0])
    tmp = out_path.with_suffix(".tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "wb") as f:
        _write_engram_gguf_header(f, n_rows, 128, GGML_TYPE_ODCE8_3B_128, n_total_tensors)
        for sid in range(128):
            with safe_open(str(ENGRAM_E8_DIR / f"shard_{sid:03d}.safetensors"), framework="pt", device="cpu") as sf:
                pk = sf.get_tensor("packed").numpy()
                isc = sf.get_tensor("inv_scale").float().numpy()
            blk = repack_odce8_3b_128(pk, isc)
            f.write(blk.tobytes())
            if (sid + 1) % 32 == 0:
                print(f"    shard {sid+1}/128 ({time.perf_counter()-t0:.1f}s, RAM={_ram_gb_str()} GB)")
        _pad32(f)
    tmp.replace(out_path)
    print(f"  [engram] DONE {out_path.name}: {out_path.stat().st_size/1e9:.2f} GB in {time.perf_counter()-t0:.1f}s")


def build_engram_fp8(out_path: Path, n_total_tensors: int) -> None:
    if out_path.exists():
        print(f"  [engram] reusing existing {out_path.name} ({out_path.stat().st_size/1e9:.2f} GB)")
        return
    t0 = time.perf_counter()
    print(f"  [engram] streaming official FP8 -> F8_E4M3 GGUF: {out_path} ...")
    idx = json.loads((FP8_SRC_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    pref = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    n_rows = 0
    for sid in range(128):
        k = f"{pref}.shard_{sid}.weight"
        with safe_open(str(FP8_SRC_DIR / wm[k]), framework="pt", device="cpu") as sf:
            n_rows += int(sf.get_slice(k).get_shape()[0])
    tmp = out_path.with_suffix(".tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "wb") as f:
        _write_engram_gguf_header(f, n_rows, 128, GGML_TYPE_F8_E4M3, n_total_tensors)
        for sid in range(128):
            k = f"{pref}.shard_{sid}.weight"
            with safe_open(str(FP8_SRC_DIR / wm[k]), framework="pt", device="cpu") as sf:
                raw_u8 = sf.get_tensor(k).view(torch.uint8).contiguous().numpy()
            f.write(raw_u8.tobytes())
            if (sid + 1) % 32 == 0:
                print(f"    shard {sid+1}/128 ({time.perf_counter()-t0:.1f}s, RAM={_ram_gb_str()} GB)")
        _pad32(f)
    tmp.replace(out_path)
    print(f"  [engram] DONE {out_path.name}: {out_path.stat().st_size/1e9:.2f} GB in {time.perf_counter()-t0:.1f}s")


def patch_split_tensor_count(gguf_path: Path, n_total_tensors: int) -> None:
    """Update split.tensors.count (i32) in-place in shard 2's tiny KV header."""
    with open(gguf_path, "r+b") as f:
        magic, ver, nt, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3
        for _ in range(n_kv):
            k = _read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            if k == "split.tensors.count" and t == GGUF_TYPE_I32:
                f.write(struct.pack("<i", n_total_tensors))
                return
            _read_val_raw(f, t)


def hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(str(src), str(dst))
    except OSError:
        shutil.copy2(str(src), str(dst))


# ---------------------------------------------------------------------------
# Main Shard 1 Exporter
# ---------------------------------------------------------------------------

def build_kvs(
    cfg: dict,
    n_total_tensors: int,
    model_name: str,
    with_mtp: bool = True,
    src_gguf: Optional[Path] = None,
) -> List[Tuple[str, int, Any]]:
    template_path = src_gguf if src_gguf is not None else SRC_GGUF_META
    raw_kvs = read_template_kvs(template_path)
    drop_keys = {"split.no", "split.count", "split.tensors.count",
                 "quantize.imatrix.file", "quantize.imatrix.dataset", "quantize.imatrix.entries_count", "quantize.imatrix.chunks_count"}
    if not with_mtp:
        drop_keys.add("qwen4exp.nextn_predict_layers")
    out = []
    for k, t, raw in raw_kvs:
        if k in drop_keys or k == "general.repo_url" or k.startswith("odce8."):
            continue
        if k == "general.name":
            s = model_name.encode("utf-8")
            raw = struct.pack("<Q", len(s)) + s
        elif k == "general.quantized_by":
            s = b"OctaQuanta"
            raw = struct.pack("<Q", len(s)) + s
        elif k == "general.size_label":
            s = b"35B-A3B"
            raw = struct.pack("<Q", len(s)) + s
        elif k == "qwen4exp.block_count":
            raw = struct.pack("<I", 41 if with_mtp else 40)
        elif k == "qwen4exp.attention.recurrent_layers":
            et, ln, payload = raw
            n_blk = 41 if with_mtp else 40
            raw = (et, n_blk, payload[:n_blk])
        elif k == "qwen4exp.attention.compress_ratios":
            et, ln, payload = raw
            n_blk = 41 if with_mtp else 40
            raw = (et, n_blk, payload[: n_blk * 4])
        elif k == "general.file_type":
            raw = struct.pack("<I", 15)
        out.append((k, t, raw))

    # Add ODCE8 RHT sign vectors (exact match to odc_config.json seeds)
    seeds = {int(k): int(v) for k, v in cfg["rht_seeds"].items()}
    for dim in (256, 512, 1024, 2048, 4096):
        seed = seeds.get(dim, 20000 + dim)
        signs = make_rht_signs_i8(dim, seed, torch.device("cpu")).numpy().astype(np.int8)
        out.append((f"odce8.rht_signs.{dim}", GGUF_TYPE_ARR, (GGUF_TYPE_I8, dim, signs.tobytes())))

    engram_signs = make_rht_signs_i8(128, int(cfg.get("engram_rht_seed", 20128)), torch.device("cpu")).numpy().astype(np.int8)
    out.append(("odce8.engram_rht_signs", GGUF_TYPE_ARR, (GGUF_TYPE_I8, 128, engram_signs.tobytes())))

    # Split metadata
    out.append(("split.no", GGUF_TYPE_U16, struct.pack("<H", 0)))
    out.append(("split.count", GGUF_TYPE_U16, struct.pack("<H", 2)))
    out.append(("split.tensors.count", GGUF_TYPE_I32, struct.pack("<i", n_total_tensors)))
    return out


def add_dense_proj(
    writer: StreamingGGUFWriter,
    sf,
    src_prefix: str,
    gguf_name: str,
    out_dim: int,
    in_dim: int,
    *,
    is_odce8: bool,
    v_reorder_axis: Optional[int] = None,
) -> None:
    keys = set(sf.keys())
    if is_odce8 and f"{src_prefix}.packed" in keys:
        pk = sf.get_tensor(f"{src_prefix}.packed").numpy()
        isc = sf.get_tensor(f"{src_prefix}.inv_scale").float().numpy()
        writer.add_tensor(f"{gguf_name}.weight", (in_dim, out_dim), GGML_TYPE_ODCE8_3B, repack_odce8_3b(pk, isc))
        if f"{src_prefix}.core_a" in keys:
            ca = sf.get_tensor(f"{src_prefix}.core_a").float().numpy().astype(np.float16)
            cb = sf.get_tensor(f"{src_prefix}.core_b").float().numpy().astype(np.float16)
            r = ca.shape[1]
            writer.add_tensor(f"{gguf_name}.odc_a", (r, out_dim), GGML_TYPE_F16, ca)
            writer.add_tensor(f"{gguf_name}.odc_b", (in_dim, r), GGML_TYPE_F16, cb)
    else:
        w = dequant_int8_row(sf, src_prefix)
        if v_reorder_axis is not None:
            w = reorder_v_heads_np(w, v_reorder_axis, 16, 2, 128)
        writer.add_tensor(f"{gguf_name}.weight", (in_dim, out_dim), GGML_TYPE_Q8_0, pack_q8_0(w))


def _build_rht_matrix_from_signs(signs_i8: np.ndarray, device: torch.device) -> torch.Tensor:
    """Build exact orthogonal RHT matrix Q = H @ diag(signs) matching odc_e8_runtime.make_rht_matrix."""
    dim = int(signs_i8.shape[0])
    assert dim > 0 and (dim & (dim - 1)) == 0, f"Expected power-of-2 dim for RHT matrix, got {dim}"
    H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while H.shape[0] < dim:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / float(np.sqrt(dim))
    s = torch.as_tensor(signs_i8, dtype=torch.float32, device=device)
    return (H * s.unsqueeze(0)).contiguous()


def dequant_q5_k(raw_bytes: bytes, n_elems: int) -> np.ndarray:
    """Exact NumPy dequantizer for GGML block_q5_K (176 B / 256 weights)."""
    assert n_elems % 256 == 0
    nb = n_elems // 256
    assert len(raw_bytes) == nb * 176, f"Expected {nb * 176} bytes for Q5_K, got {len(raw_bytes)}"
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 176)
    d = np.ascontiguousarray(arr[:, 0:2]).view(np.float16).reshape(nb, 1).astype(np.float32)
    dmin = np.ascontiguousarray(arr[:, 2:4]).view(np.float16).reshape(nb, 1).astype(np.float32)
    sc = arr[:, 4:16]  # [nb, 12]
    qh = arr[:, 16:48]  # [nb, 32]
    qs = arr[:, 48:176].reshape(nb, 4, 32)  # [nb, 4 chunks of 64, 32 bytes]

    # Decode 8 (scale, min) pairs per block (exact ggml get_scale_min_k4)
    scales = np.empty((nb, 8), dtype=np.float32)
    mins = np.empty((nb, 8), dtype=np.float32)
    for j in range(4):
        scales[:, j] = (sc[:, j] & 63).astype(np.float32)
        mins[:, j] = (sc[:, j + 4] & 63).astype(np.float32)
    for j in range(4, 8):
        scales[:, j] = ((sc[:, j + 4] & 0x0F) | ((sc[:, j - 4] >> 6) << 4)).astype(np.float32)
        mins[:, j] = ((sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)).astype(np.float32)

    out = np.empty((nb, 256), dtype=np.float32)
    for g in range(4):
        d1 = d * scales[:, 2 * g : 2 * g + 1]
        m1 = dmin * mins[:, 2 * g : 2 * g + 1]
        d2 = d * scales[:, 2 * g + 1 : 2 * g + 2]
        m2 = dmin * mins[:, 2 * g + 1 : 2 * g + 2]
        lo4 = (qs[:, g, :] & 0x0F).astype(np.float32)
        hi4 = (qs[:, g, :] >> 4).astype(np.float32)
        b_lo = ((qh >> (2 * g)) & 1).astype(np.float32) * 16.0
        b_hi = ((qh >> (2 * g + 1)) & 1).astype(np.float32) * 16.0
        out[:, g * 64 : g * 64 + 32] = d1 * (lo4 + b_lo) - m1
        out[:, g * 64 + 32 : g * 64 + 64] = d2 * (hi4 + b_hi) - m2
    return out.reshape(-1)


def copy_blk40_mtp_tensors(
    writer: StreamingGGUFWriter,
    src_gguf: Path,
    mtp_codec: str = "copy",
    rht_signs: Optional[Dict[int, np.ndarray]] = None,
    mtp_calibrated_npz: Optional[Path] = None,
) -> int:
    """Stream-copy all blk.40.* (native Qwen4 MTP/NextN head) tensors from src_gguf.
    When mtp_calibrated_npz is given, injects calibrated QTIP-2.5 MoE expert tensors
    verbatim as GGML_TYPE_ODCE8_QTIP25 (48). Otherwise, when mtp_codec in ('qtip25', 'e8p12'),
    quantizes the 3 giant Q5_K MoE expert tensors into rotated ODCE8 Tier 2 format.
    """
    calib_moe: Optional[Dict[str, np.ndarray]] = None
    if mtp_calibrated_npz is not None:
        with np.load(str(mtp_calibrated_npz)) as npz:
            calib_moe = {
                "blk.40.ffn_gate_exps.weight": np.ascontiguousarray(npz["blk.40.ffn_gate_exps.weight"], dtype=np.uint8),
                "blk.40.ffn_up_exps.weight": np.ascontiguousarray(npz["blk.40.ffn_up_exps.weight"], dtype=np.uint8),
                "blk.40.ffn_down_exps.weight": np.ascontiguousarray(npz["blk.40.ffn_down_exps.weight"], dtype=np.uint8),
            }
        print(f"  [mtp] loaded calibrated QTIP-2.5 blk.40 experts from {mtp_calibrated_npz.name}", flush=True)
    def _skip_val(f, t: int) -> None:
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sz:
            f.read(sz[t])
        elif t == GGUF_TYPE_STR:
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)
        elif t == GGUF_TYPE_ARR:
            et, ln = struct.unpack("<IQ", f.read(12))
            if et in sz:
                f.seek(sz[et] * ln, 1)
            else:
                for _ in range(ln):
                    _skip_val(f, et)

    fsize = src_gguf.stat().st_size
    moe_names = {"blk.40.ffn_gate_exps.weight", "blk.40.ffn_up_exps.weight", "blk.40.ffn_down_exps.weight"}
    rht_mats: Dict[int, torch.Tensor] = {}
    pack_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if mtp_codec != "copy":
        assert rht_signs and 2048 in rht_signs and 512 in rht_signs, "rht_signs[2048, 512] required for MTP quantization"
        rht_mats[2048] = _build_rht_matrix_from_signs(rht_signs[2048], pack_dev)
        rht_mats[512] = _build_rht_matrix_from_signs(rht_signs[512], pack_dev)

    with open(src_gguf, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3
        for _ in range(nkv):
            _read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            _skip_val(f, t)
        infos = []
        for _ in range(nt):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gtype, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, gtype, off))
        data_start = _align32(f.tell())
        infos_sorted = sorted(infos, key=lambda x: x[3])
        added = 0
        total_bytes = 0
        orig_moe_bytes = 0
        new_moe_bytes = 0
        for i, (name, dims, gtype, off) in enumerate(infos_sorted):
            if not name.startswith("blk.40."):
                continue
            nxt_off = infos_sorted[i + 1][3] if i + 1 < len(infos_sorted) else (fsize - data_start)
            nbytes = nxt_off - off
            f.seek(data_start + off)
            raw = f.read(nbytes)
            assert len(raw) == nbytes
            if calib_moe is not None and name in calib_moe:
                packed_all = calib_moe[name]
                in_d, out_d, n_exp = int(dims[0]), int(dims[1]), int(dims[2])
                exp_bytes = n_exp * out_d * (in_d // 256) * 86
                assert packed_all.nbytes == exp_bytes, f"Calibrated {name} bytes {packed_all.nbytes} != {exp_bytes}"
                orig_moe_bytes += nbytes
                new_moe_bytes += int(packed_all.nbytes)
                writer.add_tensor(name, dims, GGML_TYPE_ODCE8_QTIP25, packed_all)
                added += 1
                total_bytes += int(packed_all.nbytes)
                print(f"  [mtp] injected calibrated {name} -> QTIP-2.5 ({packed_all.nbytes/1e6:.2f} MB)", flush=True)
            elif mtp_codec != "copy" and name in moe_names and gtype == 13 and len(dims) == 3:
                in_d, out_d, n_exp = int(dims[0]), int(dims[1]), int(dims[2])
                assert in_d % 256 == 0 and (in_d * out_d) % 256 == 0, f"Unexpected {name} dims {dims}"
                orig_moe_bytes += nbytes
                n_exp_bytes = (in_d * out_d // 256) * 176
                expected_bytes = n_exp * n_exp_bytes
                assert nbytes >= expected_bytes, f"Short {name} byte size {nbytes} < {expected_bytes}"
                raw_mv = memoryview(raw)[:expected_bytes]
                Q_m = rht_mats[out_d]
                Q_n_T = rht_mats[in_d].t().contiguous()
                from .qtip_hip import build_qtip_gauss_lut_i8, pack_qtip_opt_hip, quantize_qtip_strata_subscales_f32
                from .e8p_hip import pack_e8p12_2bit_opt_hip
                _, _, qtip_sc_i8 = build_qtip_gauss_lut_i8()
                chunks: List[np.ndarray] = []
                out_gt = GGML_TYPE_ODCE8_QTIP25 if mtp_codec == "qtip25" else GGML_TYPE_ODCE8_E8P12
                if mtp_codec == "qtip25":
                    chunk_exp = 16
                    for e0 in range(0, n_exp, chunk_exp):
                        e1 = min(n_exp, e0 + chunk_exp)
                        c = e1 - e0
                        wf = np.empty((c, out_d, in_d), dtype=np.float32)
                        for idx_e, e in enumerate(range(e0, e1)):
                            eraw = raw_mv[e * n_exp_bytes : (e + 1) * n_exp_bytes]
                            wf[idx_e] = dequant_q5_k(eraw, out_d * in_d).reshape(out_d, in_d)
                        wt = torch.from_numpy(wf).to(device=pack_dev, dtype=torch.float32)
                        w_rot = torch.matmul(torch.matmul(Q_m, wt), Q_n_T).reshape(c * out_d, in_d).contiguous()
                        _, pk_t, inv_eff = pack_qtip_opt_hip(
                            w_rot, None, None, bits=2.5, group_size=64, cd_sweeps=0,
                            scale_format="strata_u8", use_gptq=False,
                        )
                        _, d_f16, u8 = quantize_qtip_strata_subscales_f32(inv_eff, qtip_sc_i8)
                        pk_np = pk_t.detach().cpu().numpy().reshape(c * out_d, in_d // 256, 80)
                        out_c = np.empty((c * out_d, in_d // 256, 86), dtype=np.uint8)
                        out_c[..., :2] = d_f16.detach().cpu().numpy().view(np.uint8).reshape(c * out_d, in_d // 256, 2)
                        out_c[..., 2:6] = u8.detach().cpu().numpy().reshape(c * out_d, in_d // 256, 4)
                        out_c[..., 6:] = pk_np
                        chunks.append(out_c.reshape(-1))
                        del wt, w_rot, pk_t, inv_eff, d_f16, u8
                        if pack_dev.type == "cuda":
                            torch.cuda.synchronize()
                else:
                    H_eye = torch.eye(in_d, device=pack_dev, dtype=torch.float32)
                    for e in range(n_exp):
                        eraw = raw_mv[e * n_exp_bytes : (e + 1) * n_exp_bytes]
                        wf = dequant_q5_k(eraw, out_d * in_d).reshape(out_d, in_d)
                        wt = torch.from_numpy(wf).to(device=pack_dev, dtype=torch.float32)
                        w_rot = (Q_m @ wt @ Q_n_T).contiguous()
                        _, pk_t, inv_eff = pack_e8p12_2bit_opt_hip(w_rot, H_eye, H_eye, group_size=64, cd_sweeps=0, scale_format="strata_u8")
                        inv_np = inv_eff.detach().cpu().numpy().reshape(out_d, in_d // 256, 4)
                        pk_np = pk_t.detach().cpu().numpy().reshape(out_d, in_d // 256, 64)
                        pk = _pack_strata_tier2_hdr(inv_np, pk_np, 70)
                        chunks.append(pk)
                        if (e + 1) % 64 == 0 and pack_dev.type == "cuda":
                            torch.cuda.empty_cache()
                packed_all = np.concatenate(chunks, axis=0)
                new_moe_bytes += int(packed_all.nbytes)
                writer.add_tensor(name, dims, out_gt, packed_all)
                added += 1
                total_bytes += int(packed_all.nbytes)
                print(f"  [mtp] quantized {name} Q5_K ({expected_bytes/1e6:.2f} MB) -> {mtp_codec} ({packed_all.nbytes/1e6:.2f} MB)", flush=True)
            else:
                if mtp_codec != "copy" and name in moe_names:
                    print(f"  [mtp] WARNING: {name} has gtype={gtype} (expected Q5_K=13); copying verbatim", flush=True)
                writer.add_tensor(name, dims, gtype, raw)
                added += 1
                total_bytes += nbytes
    rht_mats.clear()
    if pack_dev.type == "cuda":
        torch.cuda.empty_cache()
    if orig_moe_bytes > 0:
        print(f"  [mtp] blk.40 total: {added} tensors, {total_bytes/1e6:.2f} MB (MoE {orig_moe_bytes/1e6:.2f} -> {new_moe_bytes/1e6:.2f} MB, saved {(orig_moe_bytes-new_moe_bytes)/1e6:.2f} MB)", flush=True)
    else:
        print(f"  [mtp] copied {added} blk.40.* tensors ({total_bytes / 1e6:.2f} MB) verbatim from {src_gguf.name}", flush=True)
    return added


def export_model(model_name: str, with_mtp: bool = True) -> None:
    t0 = time.perf_counter()
    ckpt_dir = CKPT_ROOT / f"odc_e8_qwen4_35b_{model_name}"
    out_dir = OUT_ROOT / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    shard1 = out_dir / f"{model_name}-00001-of-00002.gguf"
    shard2 = out_dir / f"{model_name}-00002-of-00002.gguf"

    cfg = json.loads((ckpt_dir / "odc_config.json").read_text(encoding="utf-8"))
    engram_mode = cfg["engram_mode"]
    embed_mode = cfg["embed_mode"]
    is_odce8_dense = cfg.get("dense_mode") == "odce8_hsvd"

    print(f"\n=== Exporting {model_name} (dense={'ODCE8+HSVD' if is_odce8_dense else 'Q8_0'}, dict={embed_mode}, engram={engram_mode}, mtp={with_mtp}) ===")

    # Temporary placeholder split.tensors.count=0, patched after writing shard 1
    with StreamingGGUFWriter(shard1, build_kvs(cfg, 0, f"Qwen4-35B-A3B-ODCE8-{model_name}", with_mtp=with_mtp)) as writer:
        # 1. meta.safetensors
        with safe_open(str(ckpt_dir / "meta.safetensors"), framework="pt", device="cpu") as sf:
            # embed_tokens & lm_head
            for src_p, dst_n in (("embed_tokens", "token_embd.weight"), ("lm_head", "output.weight")):
                wq = sf.get_tensor(f"{src_p}.w_q").numpy()
                sc = sf.get_tensor(f"{src_p}.scale").float().numpy()
                if embed_mode == "int8":
                    wf = (wq.astype(np.float32) * sc[:, None])
                    writer.add_tensor(dst_n, (2048, 248320), GGML_TYPE_Q8_0, pack_q8_0(wf))
                else:
                    # INT4-g64 -> Q4_0 directly!
                    wu4 = wq.view(np.uint8)
                    lo = (wu4 & 0x0F).astype(np.int16) - 8
                    hi = (wu4 >> 4).astype(np.int16) - 8
                    V = wu4.shape[0]
                    wf = np.empty((V, 2048), dtype=np.float32)
                    wf[:, 0::2] = lo.astype(np.float32)
                    wf[:, 1::2] = hi.astype(np.float32)
                    wf = wf.reshape(V, 32, 64) * sc[:, :, None]
                    writer.add_tensor(dst_n, (2048, 248320), GGML_TYPE_Q4_0, pack_q4_0(wf.reshape(V, 2048)))
            # output_hc mixer (norm + 1.0!)
            out_norm = sf.get_tensor("hyper_connection_mixer.hc_norm.weight").float().numpy() + 1.0
            writer.add_tensor("output_hc_norm.weight", (8192,), GGML_TYPE_F32, out_norm.astype(np.float32))
            hd = dequant_int8_row(sf, "hyper_connection_mixer.input_mix_weight_down")
            hu = dequant_int8_row(sf, "hyper_connection_mixer.input_mix_weight_up")
            writer.add_tensor("output_hc_down.weight", (8192, 256), GGML_TYPE_Q8_0, pack_q8_0(hd))
            writer.add_tensor("output_hc_up.weight", (256, 8192), GGML_TYPE_Q8_0, pack_q8_0(hu))

        if engram_mode == "fp8_ref":
            sc_val = float(cfg.get("engram_weight_scale", 0.005126953125))
            writer.add_tensor("per_layer_token_embd.scale", (1,), GGML_TYPE_F32, np.array([sc_val], dtype=np.float32))

        # 2. Layers 0..39
        for il in range(40):
            with safe_open(str(ckpt_dir / f"layer_{il:02d}.safetensors"), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                is_lin = (il + 1) % 4 != 0

                # Hyper-connections (attn & ffn)
                for src_hc, dst_hc in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
                    hn = sf.get_tensor(f"{src_hc}.hc_norm.weight").float().numpy() + 1.0
                    writer.add_tensor(f"blk.{il}.{dst_hc}_norm.weight", (8192,), GGML_TYPE_F32, hn.astype(np.float32))
                    hdown = dequant_int8_row(sf, f"{src_hc}.input_mix_weight_down")
                    hinj = sf.get_tensor(f"{src_hc}.block_inject_weight.weight").float().numpy()
                    hdi = np.concatenate([hdown, hinj], axis=0)
                    writer.add_tensor(f"blk.{il}.{dst_hc}_down_inject.weight", (8192, 260), GGML_TYPE_Q8_0, pack_q8_0(hdi))
                    hup = dequant_int8_row(sf, f"{src_hc}.input_mix_weight_up")
                    writer.add_tensor(f"blk.{il}.{dst_hc}_up.weight", (256, 8192), GGML_TYPE_Q8_0, pack_q8_0(hup))

                # Token mixer
                if is_lin:
                    # A_log -> reorder -> -exp
                    a_log = reorder_v_heads_np(sf.get_tensor("linear_attn.A_log").float().numpy(), 0, 16, 2, 1)
                    writer.add_tensor(f"blk.{il}.ssm_a", (32,), GGML_TYPE_F32, (-np.exp(a_log)).astype(np.float32))
                    dt_b = reorder_v_heads_np(sf.get_tensor("linear_attn.dt_bias").float().numpy(), 0, 16, 2, 1)
                    writer.add_tensor(f"blk.{il}.ssm_dt.bias", (32,), GGML_TYPE_F32, dt_b.astype(np.float32))
                    # ssm_norm: DO NOT add 1.0!
                    sn = sf.get_tensor("linear_attn.norm.weight").float().numpy()
                    writer.add_tensor(f"blk.{il}.ssm_norm.weight", (128,), GGML_TYPE_F32, sn.astype(np.float32))
                    # conv1d: squeeze [8192, 4], reorder V [4096:8192]
                    c1d = sf.get_tensor("linear_attn.conv1d.weight").float().numpy().squeeze(1)
                    c1d_v = reorder_v_heads_np(c1d[4096:], 0, 16, 2, 128)
                    c1d = np.concatenate([c1d[:4096], c1d_v], axis=0)
                    writer.add_tensor(f"blk.{il}.ssm_conv1d.weight", (4, 8192), GGML_TYPE_F32, c1d.astype(np.float32))
                    # beta + alpha -> merged [64, 2048]
                    wb = reorder_v_heads_np(sf.get_tensor("linear_attn.in_proj_b.weight").float().numpy(), 0, 16, 2, 1)
                    wa = reorder_v_heads_np(sf.get_tensor("linear_attn.in_proj_a.weight").float().numpy(), 0, 16, 2, 1)
                    writer.add_tensor(f"blk.{il}.ssm_beta_alpha.weight", (2048, 64), GGML_TYPE_Q8_0, pack_q8_0(np.concatenate([wb, wa], axis=0)))
                    # qkv (always INT8 -> reorder V rows [4096:8192])
                    wqkv = dequant_int8_row(sf, "linear_attn.in_proj_qkv")
                    wqkv = np.concatenate([wqkv[:4096], reorder_v_heads_np(wqkv[4096:], 0, 16, 2, 128)], axis=0)
                    if not is_odce8_dense and "linear_attn.in_proj_z.weight_i8" in keys:
                        wz = reorder_v_heads_np(dequant_int8_row(sf, "linear_attn.in_proj_z"), 0, 16, 2, 128)
                        writer.add_tensor(f"blk.{il}.attn_qkv_gate.weight", (2048, 12288), GGML_TYPE_Q8_0, pack_q8_0(np.concatenate([wqkv, wz], axis=0)))
                    else:
                        writer.add_tensor(f"blk.{il}.attn_qkv.weight", (2048, 8192), GGML_TYPE_Q8_0, pack_q8_0(wqkv))
                        add_dense_proj(writer, sf, "linear_attn.in_proj_z", f"blk.{il}.attn_gate", 4096, 2048, is_odce8=True)
                    # ssm_out
                    add_dense_proj(writer, sf, "linear_attn.out_proj", f"blk.{il}.ssm_out", 2048, 4096,
                                   is_odce8=is_odce8_dense, v_reorder_axis=None if is_odce8_dense else 1)
                else:
                    # Full attention + QSA indexer
                    qn = sf.get_tensor("self_attn.q_norm.weight").float().numpy() + 1.0
                    kn = sf.get_tensor("self_attn.k_norm.weight").float().numpy() + 1.0
                    writer.add_tensor(f"blk.{il}.attn_q_norm.weight", (256,), GGML_TYPE_F32, qn.astype(np.float32))
                    writer.add_tensor(f"blk.{il}.attn_k_norm.weight", (256,), GGML_TYPE_F32, kn.astype(np.float32))
                    add_dense_proj(writer, sf, "self_attn.q_proj", f"blk.{il}.attn_q", 8192, 2048, is_odce8=False)
                    add_dense_proj(writer, sf, "self_attn.k_proj", f"blk.{il}.attn_k", 512, 2048, is_odce8=is_odce8_dense)
                    add_dense_proj(writer, sf, "self_attn.v_proj", f"blk.{il}.attn_v", 512, 2048, is_odce8=is_odce8_dense)
                    add_dense_proj(writer, sf, "self_attn.o_proj", f"blk.{il}.attn_output", 2048, 4096, is_odce8=is_odce8_dense)
                    iqn = sf.get_tensor("self_attn.indexer.q_layernorm.weight").float().numpy() + 1.0
                    ikn = sf.get_tensor("self_attn.indexer.k_layernorm.weight").float().numpy() + 1.0
                    writer.add_tensor(f"blk.{il}.indexer.q_norm.weight", (128,), GGML_TYPE_F32, iqn.astype(np.float32))
                    writer.add_tensor(f"blk.{il}.indexer.k_norm.weight", (128,), GGML_TYPE_F32, ikn.astype(np.float32))
                    iqk = dequant_int8_row(sf, "self_attn.indexer.index_qk_proj")
                    writer.add_tensor(f"blk.{il}.indexer.q_proj.weight", (2048, 512), GGML_TYPE_F16, iqk[:512].astype(np.float16))
                    writer.add_tensor(f"blk.{il}.indexer.k_proj.weight", (2048, 128), GGML_TYPE_F16, iqk[512:].astype(np.float16))

                # PLE Layer 1
                if "ple.conv1d.weight" in keys:
                    pc = sf.get_tensor("ple.conv1d.weight").float().numpy().squeeze(1).astype(np.float16)
                    writer.add_tensor(f"blk.{il}.ple_conv1d.weight", (4, 8192), GGML_TYPE_F16, pc)
                    for pnm, gnm in (("ple.norm_key", "ple_norm_key"), ("ple.norm_query", "ple_norm_query"), ("ple.norm_conv", "ple_norm_conv")):
                        pn = sf.get_tensor(f"{pnm}.weight").float().numpy() + 1.0
                        writer.add_tensor(f"blk.{il}.{gnm}.weight", (8192,), GGML_TYPE_F32, pn.astype(np.float32))
                    add_dense_proj(writer, sf, "ple.key_proj", f"blk.{il}.ple_key", 8192, 2048, is_odce8=False)
                    add_dense_proj(writer, sf, "ple.value_proj", f"blk.{il}.ple_value", 2048, 2048, is_odce8=is_odce8_dense)

                # Shared expert
                sg = sf.get_tensor("mlp.shared_expert_gate.weight").float().numpy().reshape(2048)
                writer.add_tensor(f"blk.{il}.ffn_gate_inp_shexp.weight", (2048,), GGML_TYPE_F32, sg.astype(np.float32))
                add_dense_proj(writer, sf, "mlp.shared_expert.gate_proj", f"blk.{il}.ffn_gate_shexp", 512, 2048, is_odce8=is_odce8_dense)
                add_dense_proj(writer, sf, "mlp.shared_expert.up_proj", f"blk.{il}.ffn_up_shexp", 512, 2048, is_odce8=is_odce8_dense)
                add_dense_proj(writer, sf, "mlp.shared_expert.down_proj", f"blk.{il}.ffn_down_shexp", 2048, 512, is_odce8=is_odce8_dense)

                # MoE experts + router
                router = sf.get_tensor("mlp.gate.weight").float().numpy()  # [256, 2048]
                if "experts.is_2bit" in keys:
                    is_2b = sf.get_tensor("experts.is_2bit").numpy().astype(bool)
                    slot_map = sf.get_tensor("experts.slot_map").numpy()
                    hot_ids = np.where(~is_2b)[0]
                    cold_ids = np.where(is_2b)[0]
                    # Sort by slot_map so row order in router matches stacked hot3b / cold2b tensors!
                    hot_ids = hot_ids[np.argsort(slot_map[hot_ids])]
                    cold_ids = cold_ids[np.argsort(slot_map[cold_ids])]
                    perm = np.concatenate([hot_ids, cold_ids])
                    router_p = router[perm].astype(np.float32)
                    writer.add_tensor(f"blk.{il}.ffn_gate_inp.weight", (2048, 256), GGML_TYPE_F32, router_p)
                    n_hot, n_cold = len(hot_ids), len(cold_ids)
                    for pnm, gnm, in_d, out_d in (("gate", "ffn_gate_exps", 2048, 512), ("up", "ffn_up_exps", 2048, 512), ("down", "ffn_down_exps", 512, 2048)):
                        pk3 = sf.get_tensor(f"experts.hot3b.{pnm}.packed").numpy()
                        sc3 = sf.get_tensor(f"experts.hot3b.{pnm}.inv_scale").float().numpy()
                        writer.add_tensor(f"blk.{il}.{gnm}.weight", (in_d, out_d, n_hot), GGML_TYPE_ODCE8_3B, repack_odce8_3b(pk3, sc3))
                        pk2 = sf.get_tensor(f"experts.cold2b.{pnm}.packed").numpy()
                        sc2 = sf.get_tensor(f"experts.cold2b.{pnm}.inv_scale").float().numpy()
                        writer.add_tensor(f"blk.{il}.{gnm}.weight_2b", (in_d, out_d, n_cold), GGML_TYPE_ODCE8_2B, repack_odce8_2b(pk2, sc2))
                else:
                    writer.add_tensor(f"blk.{il}.ffn_gate_inp.weight", (2048, 256), GGML_TYPE_F32, router.astype(np.float32))
                    for pnm, gnm, in_d, out_d in (("gate", "ffn_gate_exps", 2048, 512), ("up", "ffn_up_exps", 2048, 512), ("down", "ffn_down_exps", 512, 2048)):
                        pk3 = sf.get_tensor(f"experts.{pnm}.packed").numpy()
                        sc3 = sf.get_tensor(f"experts.{pnm}.inv_scale").float().numpy()
                        writer.add_tensor(f"blk.{il}.{gnm}.weight", (in_d, out_d, 256), GGML_TYPE_ODCE8_3B, repack_odce8_3b(pk3, sc3))

            if (il + 1) % 10 == 0:
                print(f"  layer {il+1}/40 done ({time.perf_counter()-t0:.1f}s, RAM={_ram_gb_str()} GB)")

        if with_mtp:
            copy_blk40_mtp_tensors(writer, SRC_GGUF_META)

        n_total = len(writer.tensors) + 1  # +1 for per_layer_token_embd.weight in shard 2
        # Patch split.tensors.count KV inside writer.kvs before finalize
        writer.kvs[-1] = ("split.tensors.count", GGUF_TYPE_I32, struct.pack("<i", n_total))
        writer.finalize()
        n_shard1_tensors = len(writer.tensors)
    print(f"  [shard1] DONE {shard1.name}: {shard1.stat().st_size/1e9:.2f} GB ({n_shard1_tensors} tensors, total={n_total})")

    # Shard 2 (Engram)
    if engram_mode == "int4_g64":
        build_engram_q4_0_if_missing(SHARED_Q4_ENGRAM, n_total)
        hardlink_or_copy(SHARED_Q4_ENGRAM, shard2)
    elif engram_mode == "e8_3bit":
        build_engram_odce8_3b_128(shard2, n_total)
    elif engram_mode == "fp8_ref":
        build_engram_fp8(shard2, n_total)

    print(f"=== COMPLETE {model_name} in {time.perf_counter()-t0:.1f}s | s1={shard1.stat().st_size/1e9:.2f} GB, s2={shard2.stat().st_size/1e9:.2f} GB ===")


def _hadamard_128_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return (h / np.float32(np.sqrt(128.0))).astype(np.float32)


_H128_NP: Optional[np.ndarray] = None


def decode_s8k_unfwht(raw_bytes: bytes, rows: int, cols: int) -> np.ndarray:
    """Decode Strata S8_K (262 B / 256 weights) and apply inverse normalized FWHT-128 -> float32 [rows, cols]."""
    global _H128_NP
    if _H128_NP is None:
        _H128_NP = _hadamard_128_np()
    assert cols % 256 == 0, f"S8_K requires cols % 256 == 0, got {cols}"
    n_sb = cols // 256
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(rows, n_sb, 262)
    d = np.ascontiguousarray(arr[..., :2]).view(np.float16).reshape(rows, n_sb, 1).astype(np.float32)
    sub = arr[..., 2:6].astype(np.float32) * np.float32(1.0 / 255.0)
    eff = (d * sub).reshape(rows, cols // 64, 1)
    qs = arr[..., 6:].view(np.int8).astype(np.float32).reshape(rows, cols // 64, 64)
    w = (qs * eff).reshape(-1, 128) @ _H128_NP
    return w.reshape(rows, cols).astype(np.float32)


def _decode_e8p12_sb_to_f32(raw_bytes: bytes, rows: int, cols: int) -> np.ndarray:
    """Exact pure-NumPy decoder for Strata code 11 (E8P12, 70 B / 256 weights) -> float32 [rows, cols]."""
    from .e8p_hip import build_e8p12_codebook_u8
    cb_u8, par_u8 = build_e8p12_codebook_u8()  # [256, 8] uint8 odd mags, [256] uint8 parity
    cb = cb_u8.cpu().numpy().astype(np.int32)
    par = par_u8.cpu().numpy().astype(np.int32)
    n_sb = cols // 256
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(rows, n_sb, 70)
    d = np.ascontiguousarray(arr[..., :2]).view(np.float16).reshape(rows, n_sb, 1).astype(np.float32)
    sub = arr[..., 2:6].astype(np.float32) * np.float32(1.0 / 255.0)
    eff = (d * sub).reshape(rows, n_sb, 4, 1, 1)  # [rows, n_sb, 4 grp, 1, 1]
    pl = arr[..., 6:].reshape(rows, n_sb, 32, 2)
    idx = pl[..., 0].astype(np.int32)
    flags = pl[..., 1].astype(np.int32)
    sg7 = flags & 0x7F
    odd_shift = (flags >> 7) & 1  # 0 => +1, 1 => -1
    # Compute bit7 = parity(sg7) ^ par[idx]
    pop = np.zeros_like(sg7)
    for b in range(7):
        pop ^= (sg7 >> b) & 1
    bit7 = pop ^ par[idx]
    sg = sg7 | (bit7 << 7)
    signs = np.empty((*sg.shape, 8), dtype=np.int32)
    for b in range(8):
        signs[..., b] = np.where((sg >> b) & 1, -1, 1)
    mags = cb[idx]  # [rows, n_sb, 32, 8]
    q = (mags * 2) * signs + np.where(odd_shift[..., None] != 0, -1, 1)
    q = q.reshape(rows, n_sb, 4, 8, 8).astype(np.float32) * eff
    return q.reshape(rows, cols).astype(np.float32)


def export_from_strata(
    strata_path: Path,
    out_dir: Path,
    src_gguf: Path,
    ple_gguf: Path,
    with_mtp: bool = True,
    mtp_codec: str = "qtip25",
    mtp_calibrated_npz: Optional[Path] = None,
    model_name_override: Optional[str] = None,
) -> Path:
    """Stream-export a Tier 2 `.strata v1.1` Qwen4-35B-A3B file into 2-shard GGUF v3 (types 47/48/49)."""
    import zstandard as zstd
    from .odc_e8_runtime import DEFAULT_RHT_SEEDS

    STRATA_PAGE_16K = 16384
    STRATA_SEC_FMT = "<QQ32sIIQ"
    STRATA_EXP_FMT = "<HBBHHQIIII"

    t0 = time.perf_counter()
    model_name = model_name_override or strata_path.stem
    model_out = out_dir / model_name
    model_out.mkdir(parents=True, exist_ok=True)
    shard1 = model_out / f"{model_name}-00001-of-00002.gguf"
    shard2 = model_out / f"{model_name}-00002-of-00002.gguf"

    # Disk space check when copying shard 2 might be required
    free_gb = shutil.disk_usage(str(model_out)).free / (1024 ** 3)
    if free_gb < 16.0:
        raise RuntimeError(f"Insufficient free disk space on {model_out}: {free_gb:.1f} GB (need >= 16 GB)")

    with open(strata_path, "rb") as sf:
        frame = sf.read(STRATA_PAGE_16K)
        magic = frame[:8]
        assert magic == b"STRATA\x00\x01", f"Bad strata magic: {magic!r}"
        # Try 16K table at 0x20 first, then 4K at 0x10
        secs: Dict[int, Tuple[int, int]] = {}
        for off_tbl in (0x20, 0x10):
            cand = {}
            ok = True
            for i in range(6):
                fo, bl, _h, sid, _fl, _res = struct.unpack_from(STRATA_SEC_FMT, frame, off_tbl + i * 64)
                if sid != i:
                    ok = False
                    break
                cand[sid] = (fo, bl)
            if ok and cand.get(0, (0, 0))[1] > 0:
                secs = cand
                break
        assert secs, "Could not parse strata section table"

        sf.seek(secs[0][0])
        man = json.loads(zstd.ZstdDecompressor().decompress(sf.read(secs[0][1])))
        tmap = {t["name"]: t for t in man["trunk_tensors"]}
        s1_off = secs[1][0]
        s3_off, s3_len = secs[3]
        s4_off = secs[4][0]

        def read_raw(name: str) -> bytes:
            info = tmap[name]
            sf.seek(s1_off + int(info["offset"]))
            return sf.read(int(info["bytes"]))

        def read_f32(name: str) -> np.ndarray:
            info = tmap[name]
            return np.frombuffer(read_raw(name), dtype=np.float32).reshape(info["shape"]).copy()

        def read_s8k_f32(name: str) -> np.ndarray:
            info = tmap[name]
            rows, cols = int(info["shape"][0]), int(info["shape"][1])
            return decode_s8k_unfwht(read_raw(name), rows, cols)

        # Read Section 3 expert directory (40 * 256 entries x 32 B)
        n_layers = 40
        n_experts = int(man.get("num_experts", 256))
        sf.seek(s3_off)
        exp_raw = sf.read(s3_len)
        assert len(exp_raw) >= n_layers * n_experts * 32
        exp_entries = [
            struct.unpack_from(STRATA_EXP_FMT, exp_raw, idx * 32)
            for idx in range(n_layers * n_experts)
        ]

        # Build GGUF KVs from template + actual RHT signs from strata Section 1
        cfg = {"rht_seeds": dict(DEFAULT_RHT_SEEDS), "engram_rht_seed": 20128}
        kvs = build_kvs(cfg, 0, f"Qwen4-35B-A3B-{model_name}", with_mtp=with_mtp, src_gguf=src_gguf)
        # Replace odce8.rht_signs.{2048,512} with exact vectors stored in .strata
        for dim in (2048, 512):
            nm = f"odce8.rht_signs.{dim}"
            if nm in tmap:
                raw_s = read_raw(nm)
                for ki, (kk, kt, kr) in enumerate(kvs):
                    if kk == nm:
                        kvs[ki] = (nm, GGUF_TYPE_ARR, (GGUF_TYPE_I8, dim, raw_s))
                        break

        print(f"\n=== Exporting from Strata: {strata_path.name} -> {shard1} (mtp={with_mtp}) ===", flush=True)
        with StreamingGGUFWriter(shard1, kvs) as writer:
            # 1. Embeddings & lm_head (chunked S8_K -> unFWHT -> Q8_0 for < 3 GB RAM)
            for src_n, dst_n in (
                ("model.language_model.embed_tokens.weight", "token_embd.weight"),
                ("lm_head.weight", "output.weight"),
            ):
                info = tmap[src_n]
                V, D = int(info["shape"][0]), int(info["shape"][1])
                row_b = (D // 256) * 262
                base = s1_off + int(info["offset"])
                chunks = []
                for r0 in range(0, V, 16384):
                    r1 = min(V, r0 + 16384)
                    sf.seek(base + r0 * row_b)
                    wf = decode_s8k_unfwht(sf.read((r1 - r0) * row_b), r1 - r0, D)
                    chunks.append(pack_q8_0(wf))
                writer.add_tensor(dst_n, (D, V), GGML_TYPE_Q8_0, np.concatenate(chunks, axis=0))
                del chunks
                print(f"  [meta] {dst_n} ({D}x{V} Q8_0) done ({time.perf_counter()-t0:.1f}s, RAM={_ram_gb_str()} GB)", flush=True)

            # Final hyper_connection_mixer (add +1.0 to hc_norm!)
            pm = "model.language_model.hyper_connection_mixer"
            out_norm = read_f32(f"{pm}.hc_norm.weight") + 1.0
            writer.add_tensor("output_hc_norm.weight", (8192,), GGML_TYPE_F32, out_norm.astype(np.float32))
            hd = read_s8k_f32(f"{pm}.input_mix_weight_down.weight")
            hu = read_s8k_f32(f"{pm}.input_mix_weight_up.weight")
            writer.add_tensor("output_hc_down.weight", (8192, 256), GGML_TYPE_Q8_0, pack_q8_0(hd))
            writer.add_tensor("output_hc_up.weight", (256, 8192), GGML_TYPE_Q8_0, pack_q8_0(hu))

            # 2. Layers 0..39
            for il in range(n_layers):
                p = f"model.language_model.layers.{il}"
                is_lin = (il + 1) % 4 != 0

                # Hyper-connections
                for src_hc, dst_hc in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
                    hn = read_f32(f"{p}.{src_hc}.hc_norm.weight") + 1.0
                    writer.add_tensor(f"blk.{il}.{dst_hc}_norm.weight", (8192,), GGML_TYPE_F32, hn.astype(np.float32))
                    hdown = read_s8k_f32(f"{p}.{src_hc}.input_mix_weight_down.weight")
                    hinj = read_s8k_f32(f"{p}.{src_hc}.block_inject_weight.weight")
                    hdi = np.concatenate([hdown, hinj], axis=0)
                    writer.add_tensor(f"blk.{il}.{dst_hc}_down_inject.weight", (8192, 260), GGML_TYPE_Q8_0, pack_q8_0(hdi))
                    hup = read_s8k_f32(f"{p}.{src_hc}.input_mix_weight_up.weight")
                    writer.add_tensor(f"blk.{il}.{dst_hc}_up.weight", (256, 8192), GGML_TYPE_Q8_0, pack_q8_0(hup))

                if is_lin:
                    pa = f"{p}.linear_attn"
                    a_log = reorder_v_heads_np(read_f32(f"{pa}.A_log"), 0, 16, 2, 1)
                    writer.add_tensor(f"blk.{il}.ssm_a", (32,), GGML_TYPE_F32, (-np.exp(a_log)).astype(np.float32))
                    dt_b = reorder_v_heads_np(read_f32(f"{pa}.dt_bias"), 0, 16, 2, 1)
                    writer.add_tensor(f"blk.{il}.ssm_dt.bias", (32,), GGML_TYPE_F32, dt_b.astype(np.float32))
                    sn = read_f32(f"{pa}.norm.weight")  # DO NOT add 1.0!
                    writer.add_tensor(f"blk.{il}.ssm_norm.weight", (128,), GGML_TYPE_F32, sn.astype(np.float32))
                    c1d = read_f32(f"{pa}.conv1d.weight")  # [8192, 4]
                    c1d = np.concatenate([c1d[:4096], reorder_v_heads_np(c1d[4096:], 0, 16, 2, 128)], axis=0)
                    writer.add_tensor(f"blk.{il}.ssm_conv1d.weight", (4, 8192), GGML_TYPE_F32, c1d.astype(np.float32))
                    wb = reorder_v_heads_np(read_f32(f"{pa}.in_proj_b.weight"), 0, 16, 2, 1)
                    wa = reorder_v_heads_np(read_f32(f"{pa}.in_proj_a.weight"), 0, 16, 2, 1)
                    writer.add_tensor(f"blk.{il}.ssm_beta_alpha.weight", (2048, 64), GGML_TYPE_Q8_0, pack_q8_0(np.concatenate([wb, wa], axis=0)))
                    wqkv = read_s8k_f32(f"{pa}.in_proj_qkv.weight")
                    wqkv = np.concatenate([wqkv[:4096], reorder_v_heads_np(wqkv[4096:], 0, 16, 2, 128)], axis=0)
                    wz = reorder_v_heads_np(read_s8k_f32(f"{pa}.in_proj_z.weight"), 0, 16, 2, 128)
                    writer.add_tensor(f"blk.{il}.attn_qkv_gate.weight", (2048, 12288), GGML_TYPE_Q8_0, pack_q8_0(np.concatenate([wqkv, wz], axis=0)))
                    wo = reorder_v_heads_np(read_s8k_f32(f"{pa}.out_proj.weight"), 1, 16, 2, 128)
                    writer.add_tensor(f"blk.{il}.ssm_out.weight", (4096, 2048), GGML_TYPE_Q8_0, pack_q8_0(wo))
                else:
                    pa = f"{p}.self_attn"
                    qn = read_f32(f"{pa}.q_norm.weight") + 1.0
                    kn = read_f32(f"{pa}.k_norm.weight") + 1.0
                    writer.add_tensor(f"blk.{il}.attn_q_norm.weight", (256,), GGML_TYPE_F32, qn.astype(np.float32))
                    writer.add_tensor(f"blk.{il}.attn_k_norm.weight", (256,), GGML_TYPE_F32, kn.astype(np.float32))
                    writer.add_tensor(f"blk.{il}.attn_q.weight", (2048, 8192), GGML_TYPE_Q8_0, pack_q8_0(read_s8k_f32(f"{pa}.q_proj.weight")))
                    writer.add_tensor(f"blk.{il}.attn_k.weight", (2048, 512), GGML_TYPE_Q8_0, pack_q8_0(read_s8k_f32(f"{pa}.k_proj.weight")))
                    writer.add_tensor(f"blk.{il}.attn_v.weight", (2048, 512), GGML_TYPE_Q8_0, pack_q8_0(read_s8k_f32(f"{pa}.v_proj.weight")))
                    writer.add_tensor(f"blk.{il}.attn_output.weight", (4096, 2048), GGML_TYPE_Q8_0, pack_q8_0(read_s8k_f32(f"{pa}.o_proj.weight")))
                    iqn = read_f32(f"{pa}.indexer.q_layernorm.weight") + 1.0
                    ikn = read_f32(f"{pa}.indexer.k_layernorm.weight") + 1.0
                    writer.add_tensor(f"blk.{il}.indexer.q_norm.weight", (128,), GGML_TYPE_F32, iqn.astype(np.float32))
                    writer.add_tensor(f"blk.{il}.indexer.k_norm.weight", (128,), GGML_TYPE_F32, ikn.astype(np.float32))
                    iqk = read_s8k_f32(f"{pa}.indexer.index_qk_proj.weight")
                    writer.add_tensor(f"blk.{il}.indexer.q_proj.weight", (2048, 512), GGML_TYPE_F16, iqk[:512].astype(np.float16))
                    writer.add_tensor(f"blk.{il}.indexer.k_proj.weight", (2048, 128), GGML_TYPE_F16, iqk[512:].astype(np.float16))

                if f"{p}.ple.conv1d.weight" in tmap:
                    pp = f"{p}.ple"
                    pc = read_f32(f"{pp}.conv1d.weight").astype(np.float16)
                    writer.add_tensor(f"blk.{il}.ple_conv1d.weight", (4, 8192), GGML_TYPE_F16, pc)
                    for pnm, gnm in (("norm_key", "ple_norm_key"), ("norm_query", "ple_norm_query"), ("norm_conv", "ple_norm_conv")):
                        pn = read_f32(f"{pp}.{pnm}.weight") + 1.0
                        writer.add_tensor(f"blk.{il}.{gnm}.weight", (8192,), GGML_TYPE_F32, pn.astype(np.float32))
                    writer.add_tensor(f"blk.{il}.ple_key.weight", (2048, 8192), GGML_TYPE_Q8_0, pack_q8_0(read_s8k_f32(f"{pp}.key_proj.weight")))
                    writer.add_tensor(f"blk.{il}.ple_value.weight", (2048, 2048), GGML_TYPE_Q8_0, pack_q8_0(read_s8k_f32(f"{pp}.value_proj.weight")))

                # Shared expert
                pm_mlp = f"{p}.mlp"
                sg = read_f32(f"{pm_mlp}.shared_expert_gate.weight").reshape(2048)
                writer.add_tensor(f"blk.{il}.ffn_gate_inp_shexp.weight", (2048,), GGML_TYPE_F32, sg.astype(np.float32))
                writer.add_tensor(f"blk.{il}.ffn_gate_shexp.weight", (2048, 512), GGML_TYPE_Q8_0, pack_q8_0(read_s8k_f32(f"{pm_mlp}.shared_expert.gate_proj.weight")))
                writer.add_tensor(f"blk.{il}.ffn_up_shexp.weight", (2048, 512), GGML_TYPE_Q8_0, pack_q8_0(read_s8k_f32(f"{pm_mlp}.shared_expert.up_proj.weight")))
                writer.add_tensor(f"blk.{il}.ffn_down_shexp.weight", (512, 2048), GGML_TYPE_Q8_0, pack_q8_0(read_s8k_f32(f"{pm_mlp}.shared_expert.down_proj.weight")))

                # Routed MoE router + Section 4 Tier 2 superblocks (zero re-quantization!)
                router = read_f32(f"{pm_mlp}.gate.weight")  # [256, 2048]
                base_idx = il * n_experts
                layer_entries = exp_entries[base_idx : base_idx + n_experts]
                gu_codes = {e[1] for e in layer_entries}
                dn_codes = {e[2] for e in layer_entries}
                if len(gu_codes) == 1 and len(dn_codes) == 1:
                    gu_c = next(iter(gu_codes))
                    dn_c = next(iter(dn_codes))
                    if gu_c not in STRATA_SB_BYTES or dn_c not in STRATA_SB_BYTES:
                        raise RuntimeError(f"Unsupported codec pair ({gu_c}, {dn_c}) at layer {il}")
                    gu_sb = STRATA_SB_BYTES[gu_c]
                    dn_sb = STRATA_SB_BYTES[dn_c]
                    g_row_b = 512 * (2048 // 256) * gu_sb
                    d_row_b = 2048 * (512 // 256) * dn_sb
                    g_buf = bytearray(n_experts * g_row_b)
                    u_buf = bytearray(n_experts * g_row_b)
                    d_buf = bytearray(n_experts * d_row_b)
                    for e in layer_entries:
                        eid, _gc, _dc, _cl, _fl, boff, _bb, dnoff, _a0, _a1 = e
                        sf.seek(s4_off + boff + 1024)  # skip fp16(1.0) S_xd[512]
                        gu_raw = sf.read(2 * g_row_b)
                        g_buf[eid * g_row_b : (eid + 1) * g_row_b] = gu_raw[:g_row_b]
                        u_buf[eid * g_row_b : (eid + 1) * g_row_b] = gu_raw[g_row_b:]
                        sf.seek(s4_off + boff + dnoff)
                        d_buf[eid * d_row_b : (eid + 1) * d_row_b] = sf.read(d_row_b)
                    g_arr, g_gt = repack_strata_tier2_to_gguf(bytes(g_buf), gu_c)
                    u_arr, u_gt = repack_strata_tier2_to_gguf(bytes(u_buf), gu_c)
                    d_arr, d_gt = repack_strata_tier2_to_gguf(bytes(d_buf), dn_c)
                    writer.add_tensor(f"blk.{il}.ffn_gate_inp.weight", (2048, n_experts), GGML_TYPE_F32, router.astype(np.float32))
                    writer.add_tensor(f"blk.{il}.ffn_gate_exps.weight", (2048, 512, n_experts), g_gt, g_arr)
                    writer.add_tensor(f"blk.{il}.ffn_up_exps.weight", (2048, 512, n_experts), u_gt, u_arr)
                    writer.add_tensor(f"blk.{il}.ffn_down_exps.weight", (512, 2048, n_experts), d_gt, d_arr)
                else:
                    all_codes = gu_codes | dn_codes
                    if len(all_codes) != 2 or not all_codes.issubset(STRATA_SB_BYTES.keys()):
                        raise RuntimeError(
                            f"Layer {il} has unsupported mixed expert codes gu={sorted(gu_codes)} dn={sorted(dn_codes)}"
                        )
                    hot_code = max(all_codes, key=lambda c: STRATA_SB_BYTES[c])
                    cold_code = min(all_codes, key=lambda c: STRATA_SB_BYTES[c])
                    g_blobs: Dict[int, bytes] = {}
                    u_blobs: Dict[int, bytes] = {}
                    d_blobs: Dict[int, bytes] = {}
                    b_hh: List[int] = []
                    b_hc: List[int] = []
                    b_ch: List[int] = []
                    b_cc: List[int] = []
                    for e in layer_entries:
                        eid, gc, dc, _cl, _fl, boff, _bb, dnoff, _a0, _a1 = e
                        g_row_b = 512 * (2048 // 256) * STRATA_SB_BYTES[gc]
                        d_row_b = 2048 * (512 // 256) * STRATA_SB_BYTES[dc]
                        sf.seek(s4_off + boff + 1024)
                        gu_raw = sf.read(2 * g_row_b)
                        g_blobs[eid] = gu_raw[:g_row_b]
                        u_blobs[eid] = gu_raw[g_row_b:]
                        sf.seek(s4_off + boff + dnoff)
                        d_blobs[eid] = sf.read(d_row_b)
                        if gc == hot_code and dc == hot_code:
                            b_hh.append(eid)
                        elif gc == hot_code and dc == cold_code:
                            b_hc.append(eid)
                        elif gc == cold_code and dc == hot_code:
                            b_ch.append(eid)
                        else:
                            b_cc.append(eid)
                    keep_ch = len(b_ch) >= len(b_hc)
                    upgraded = 0
                    up_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    def _upgrade_e8p12_to_hot(raw_b: bytes, rows: int, cols: int) -> bytes:
                        from .s4k_hip import pack_s4k_opt_hip, quantize_s4k_strata_subscales_f32
                        t = torch.from_numpy(_decode_e8p12_sb_to_f32(raw_b, rows, cols)).to(up_dev)
                        if hot_code == 4:
                            _, pk_u8, eff_q = pack_s4k_opt_hip(t, None, None, alt_rounds=0, use_gptq=False)
                            _, d_f16, u8 = quantize_s4k_strata_subscales_f32(eff_q)
                            hdr_d = d_f16.contiguous().cpu().numpy().view(np.uint8).reshape(rows, cols // 256, 2)
                            hdr_u = u8.contiguous().cpu().numpy().reshape(rows, cols // 256, 4)
                            pl = pk_u8.contiguous().cpu().numpy().reshape(rows, cols // 256, 128)
                            return np.concatenate([hdr_d, hdr_u, pl], axis=-1).tobytes()
                        k_bits = 5 if hot_code == 12 else 6
                        pk, _ = pack_odce8_qtip_gguf(t, k_bits=k_bits, cd_sweeps=0)
                        return pk.tobytes()

                    if keep_ch and b_hc:
                        # Minority (hot, cold) experts: upgrade down_proj cold -> hot
                        if cold_code != 11 or hot_code not in (4, 12, 13):
                            raise RuntimeError(f"Unsupported rare upgrade ({cold_code} -> {hot_code}) at L{il}")
                        for eid in b_hc:
                            d_blobs[eid] = _upgrade_e8p12_to_hot(d_blobs[eid], 2048, 512)
                            b_hh.append(eid)
                            upgraded += 1
                        b_hc.clear()
                    elif (not keep_ch) and b_ch:
                        # Minority (cold, hot) experts: upgrade gate/up cold -> hot
                        if cold_code != 11 or hot_code not in (4, 12, 13):
                            raise RuntimeError(f"Unsupported rare upgrade ({cold_code} -> {hot_code}) at L{il}")
                        for eid in b_ch:
                            g_blobs[eid] = _upgrade_e8p12_to_hot(g_blobs[eid], 512, 2048)
                            u_blobs[eid] = _upgrade_e8p12_to_hot(u_blobs[eid], 512, 2048)
                            b_hh.append(eid)
                            upgraded += 1
                        b_ch.clear()

                    b_hh.sort(); b_hc.sort(); b_ch.sort(); b_cc.sort()
                    if upgraded:
                        kind = f"({hot_code},{cold_code}) down" if keep_ch else f"({cold_code},{hot_code}) gu"
                        print(f"  [mix] L{il}: upgraded {upgraded} rare {kind} experts -> ({hot_code},{hot_code})", flush=True)
                    perm = (b_hh + b_ch + b_cc) if keep_ch else (b_hh + b_hc + b_cc)
                    writer.add_tensor(f"blk.{il}.ffn_gate_inp.weight", (2048, n_experts), GGML_TYPE_F32, router[perm].astype(np.float32))

                    def _emit_split(gnm: str, in_d: int, out_d: int, blobs: Dict[int, bytes], hot_ids: List[int], cold_ids: List[int]) -> None:
                        if not cold_ids:
                            arr, gt = repack_strata_tier2_to_gguf(b"".join(blobs[i] for i in hot_ids), hot_code)
                            writer.add_tensor(f"blk.{il}.{gnm}.weight", (in_d, out_d, len(hot_ids)), gt, arr)
                        elif not hot_ids:
                            arr, gt = repack_strata_tier2_to_gguf(b"".join(blobs[i] for i in cold_ids), cold_code)
                            writer.add_tensor(f"blk.{il}.{gnm}.weight", (in_d, out_d, len(cold_ids)), gt, arr)
                        else:
                            ah, gth = repack_strata_tier2_to_gguf(b"".join(blobs[i] for i in hot_ids), hot_code)
                            ac, gtc = repack_strata_tier2_to_gguf(b"".join(blobs[i] for i in cold_ids), cold_code)
                            writer.add_tensor(f"blk.{il}.{gnm}.weight", (in_d, out_d, len(hot_ids)), gth, ah)
                            writer.add_tensor(f"blk.{il}.{gnm}.weight_2b", (in_d, out_d, len(cold_ids)), gtc, ac)

                    if keep_ch:
                        hot_gu, cold_gu = b_hh, b_ch + b_cc
                        hot_dn, cold_dn = b_hh + b_ch, b_cc
                    else:
                        hot_gu, cold_gu = b_hh + b_hc, b_cc
                        hot_dn, cold_dn = b_hh, b_hc + b_cc
                    _emit_split("ffn_gate_exps", 2048, 512, g_blobs, hot_gu, cold_gu)
                    _emit_split("ffn_up_exps", 2048, 512, u_blobs, hot_gu, cold_gu)
                    _emit_split("ffn_down_exps", 512, 2048, d_blobs, hot_dn, cold_dn)

                if (il + 1) % 10 == 0:
                    print(f"  layer {il+1}/{n_layers} done ({time.perf_counter()-t0:.1f}s, RAM={_ram_gb_str()} GB)", flush=True)

            if with_mtp:
                rht_signs_map = {}
                for dim in (2048, 512):
                    if f"odce8.rht_signs.{dim}" in tmap:
                        rht_signs_map[dim] = np.frombuffer(read_raw(f"odce8.rht_signs.{dim}"), dtype=np.int8).copy()
                    else:
                        rht_signs_map[dim] = make_rht_signs_i8(dim, DEFAULT_RHT_SEEDS[dim], torch.device("cpu")).numpy().astype(np.int8)
                copy_blk40_mtp_tensors(writer, src_gguf, mtp_codec=mtp_codec, rht_signs=rht_signs_map, mtp_calibrated_npz=mtp_calibrated_npz)

            n_total = len(writer.tensors) + 1
            writer.kvs[-1] = ("split.tensors.count", GGUF_TYPE_I32, struct.pack("<i", n_total))
            writer.finalize()
            n_s1 = len(writer.tensors)

    # Shard 2: hardlink if split.tensors.count matches, else copy & patch (never mutate original!)
    def _read_split_count(p: Path) -> Optional[int]:
        with open(p, "rb") as f:
            magic, ver, _nt, nkv = struct.unpack("<4sIQQ", f.read(24))
            if magic != b"GGUF" or ver != 3:
                return None
            for _ in range(nkv):
                k = _read_str(f)
                t = struct.unpack("<I", f.read(4))[0]
                if k == "split.tensors.count" and t == GGUF_TYPE_I32:
                    return struct.unpack("<i", f.read(4))[0]
                _read_val_raw(f, t)
        return None

    ple_cnt = _read_split_count(ple_gguf)
    if ple_cnt == n_total:
        hardlink_or_copy(ple_gguf, shard2)
        print(f"  [shard2] hardlinked {ple_gguf.name} (split.tensors.count={n_total})", flush=True)
    else:
        if shard2.exists():
            shard2.unlink()
        shutil.copy2(str(ple_gguf), str(shard2))
        patch_split_tensor_count(shard2, n_total)
        print(f"  [shard2] copied & patched {shard2.name} ({ple_cnt} -> {n_total})", flush=True)

    print(
        f"=== COMPLETE {model_name} in {time.perf_counter()-t0:.1f}s | "
        f"s1={shard1.stat().st_size/1e9:.2f} GB ({n_s1} tensors), s2={shard2.stat().st_size/1e9:.2f} GB ===",
        flush=True,
    )
    return shard1


def main() -> None:
    global SRC_GGUF_META, FP8_SRC_DIR, CKPT_ROOT, OUT_ROOT, ENGRAM_INT4_DIR, ENGRAM_E8_DIR, SHARED_Q4_ENGRAM
    ap = argparse.ArgumentParser(description="Export quantized Qwen4-35B-A3B ODCE8 checkpoints to 2-shard GGUF v3.")
    ap.add_argument("--models", nargs="+", default=["v3c_mixed_2b3b"],
                    choices=["v3c_mixed_2b3b", "v1_int4", "v3a_balanced", "v3b_e8_engram", "v2_int8", "all"])
    ap.add_argument("--from-strata", default=None, help="Export a real Tier 2 .strata v1.1 checkpoint directly to GGUF (types 47/48/49)")
    ap.add_argument("--ple-gguf", default=None, help="Path to shared_engram_q4_0.gguf shard 2 for --from-strata")
    ap.add_argument("--src-gguf", default=None, help="Reference Qwen4 GGUF shard 1 for metadata/tokenizer copy (or OCTAQUANTA_SRC_GGUF)")
    ap.add_argument("--fp8-src-dir", default=None, help="Source Qwen4-35B-A3B-FP8 directory for fp8_ref Engram (or OCTAQUANTA_FP8_SRC_DIR)")
    ap.add_argument("--ckpt-root", default=None, help="Input checkpoints root (default: ./checkpoints or OCTAQUANTA_CKPT_ROOT)")
    ap.add_argument("--out-dir", default=None, help="Output GGUF directory (default: <ckpt-root>/gguf_odce8 or OCTAQUANTA_OUT_DIR)")
    ap.add_argument("--no-mtp", action="store_true", help="Omit blk.40 native MTP head")
    ap.add_argument("--mtp-codec", default=None, choices=["copy", "qtip25", "e8p12"],
                    help="Quantize blk.40 MTP MoE experts (default: qtip25 for --from-strata, copy otherwise)")
    ap.add_argument("--mtp-calibrated", default=None,
                    help="Optional calibrated QTIP-2.5 blk.40 .npz produced by octaquanta.calibrate_mtp")
    ap.add_argument("--out-name", default=None, help="Optional output model folder/file stem override for --from-strata")
    ap.add_argument("--ram-cap", type=float, default=40.0, help="Host RAM cap in GB")
    args = ap.parse_args()

    if args.src_gguf:
        SRC_GGUF_META = Path(args.src_gguf)
    if args.fp8_src_dir:
        FP8_SRC_DIR = Path(args.fp8_src_dir)
    if args.ckpt_root:
        CKPT_ROOT = Path(args.ckpt_root)
        ENGRAM_INT4_DIR = CKPT_ROOT / "odc_e8_qwen4_35b_v1_int4" / "engram_int4"
        ENGRAM_E8_DIR = CKPT_ROOT / "odc_e8_qwen4_35b_v3b_e8_engram" / "engram_e8_3bit"
    if args.out_dir:
        OUT_ROOT = Path(args.out_dir)
    elif args.ckpt_root:
        OUT_ROOT = CKPT_ROOT / "gguf_odce8"
    SHARED_Q4_ENGRAM = OUT_ROOT / "shared_engram_q4_0.gguf"

    if SRC_GGUF_META is None or not SRC_GGUF_META.exists():
        raise SystemExit(
            "ERROR: --src-gguf <path/to/reference-qwen4.gguf> (or OCTAQUANTA_SRC_GGUF) is required and must exist."
        )
    if args.from_strata:
        strata_p = Path(args.from_strata)
        if not strata_p.exists():
            raise SystemExit(f"ERROR: --from-strata path does not exist: {strata_p}")
        ple_p = Path(args.ple_gguf) if args.ple_gguf else SHARED_Q4_ENGRAM
        if not ple_p.exists():
            raise SystemExit(f"ERROR: --ple-gguf path does not exist: {ple_p}")
        enforce_ram_cap(args.ram_cap)
        mtp_cal_p = Path(args.mtp_calibrated) if args.mtp_calibrated else None
        if mtp_cal_p is not None and not mtp_cal_p.exists():
            raise SystemExit(f"ERROR: --mtp-calibrated path does not exist: {mtp_cal_p}")
        export_from_strata(
            strata_p, OUT_ROOT, SRC_GGUF_META, ple_p,
            with_mtp=not args.no_mtp,
            mtp_codec=args.mtp_codec or "qtip25",
            mtp_calibrated_npz=mtp_cal_p,
            model_name_override=args.out_name,
        )
        return
    if args.mtp_codec is not None and args.mtp_codec != "copy":
        raise SystemExit("ERROR: --mtp-codec qtip25/e8p12 is currently only supported with --from-strata.")
    if args.mtp_calibrated is not None:
        raise SystemExit("ERROR: --mtp-calibrated is only supported with --from-strata.")
    targets = ["v3c_mixed_2b3b", "v1_int4", "v3a_balanced", "v3b_e8_engram", "v2_int8"] if "all" in args.models else args.models
    if "v2_int8" in targets and (FP8_SRC_DIR is None or not FP8_SRC_DIR.exists()):
        raise SystemExit(
            "ERROR: --fp8-src-dir <path/to/Qwen4-35B-A3B-FP8> (or OCTAQUANTA_FP8_SRC_DIR) is required when exporting v2_int8."
        )
    enforce_ram_cap(args.ram_cap)
    for m in targets:
        export_model(m, with_mtp=not args.no_mtp)


if __name__ == "__main__":
    main()
