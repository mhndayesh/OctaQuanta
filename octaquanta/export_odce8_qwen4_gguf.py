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

GGML_TYPE_FROM_STRATA_CODE: Dict[int, int] = {
    11: GGML_TYPE_ODCE8_E8P12,
    12: GGML_TYPE_ODCE8_QTIP25,
    13: GGML_TYPE_ODCE8_QTIP30,
}

STRATA_SB_BYTES: Dict[int, int] = {
    11: 70,
    12: 86,
    13: 102,
}


def repack_strata_tier2_to_gguf(strata_bytes: bytes | np.ndarray, codec_code: int) -> Tuple[np.ndarray, int]:
    """Validate and pass through exact Tier 2 .strata superblocks (codes 11/12/13) as GGML types 47/48/49."""
    if codec_code not in GGML_TYPE_FROM_STRATA_CODE:
        raise ValueError(f"Unsupported Tier 2 strata codec_code={codec_code} (expected 11, 12, or 13)")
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
    H = H_rot if H_rot is not None else torch.eye(N, device=w.device, dtype=torch.float32)
    U = torch.linalg.cholesky(H).t().contiguous()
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
    H = H_rot if H_rot is not None else torch.eye(N, device=w.device, dtype=torch.float32)
    U = torch.linalg.cholesky(H).t().contiguous()
    _, pk, inv_eff = pack_qtip_opt_hip(w, U, H, bits=bits, group_size=64, cd_sweeps=cd_sweeps, scale_format="strata_u8")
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
        with open(self.path, "wb") as f:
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
        self._tmp_path.unlink(missing_ok=True)
        self._finalized = True


# ---------------------------------------------------------------------------
# Fast Vectorized Quant / Repack Helpers
# ---------------------------------------------------------------------------

def pack_q8_0(w_f32: np.ndarray) -> np.ndarray:
    """Pack [..., K] float32 -> GGML Q8_0 (34 bytes per 32 floats: f16 d, i8 qs[32])."""
    orig = w_f32.shape
    K = orig[-1]
    assert K % 32 == 0
    x = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(-1, K // 32, 32)
    amax = np.max(np.abs(x), axis=2)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    id_ = np.zeros_like(d_f32)
    np.divide(1.0, d_f32, out=id_, where=d_f32 != 0)
    qs = np.clip(np.rint(x * id_[..., None]), -127, 127).astype(np.int8)
    out = np.empty((x.shape[0], x.shape[1], 34), dtype=np.uint8)
    out[..., :2] = d.view(np.uint8).reshape(x.shape[0], x.shape[1], 2)
    out[..., 2:] = qs.view(np.uint8)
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

def build_kvs(cfg: dict, n_total_tensors: int, model_name: str, with_mtp: bool = True) -> List[Tuple[str, int, Any]]:
    raw_kvs = read_template_kvs(SRC_GGUF_META)
    drop_keys = {"split.no", "split.count", "split.tensors.count",
                 "quantize.imatrix.file", "quantize.imatrix.dataset", "quantize.imatrix.entries_count", "quantize.imatrix.chunks_count"}
    if not with_mtp:
        drop_keys.add("qwen4exp.nextn_predict_layers")
    out = []
    for k, t, raw in raw_kvs:
        if k in drop_keys or k == "general.repo_url":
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


def copy_blk40_mtp_tensors(writer: StreamingGGUFWriter, src_gguf: Path) -> int:
    """Stream-copy all blk.40.* (native Qwen4 MTP/NextN head) tensors verbatim from src_gguf."""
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
        for i, (name, dims, gtype, off) in enumerate(infos_sorted):
            if not name.startswith("blk.40."):
                continue
            nxt_off = infos_sorted[i + 1][3] if i + 1 < len(infos_sorted) else (fsize - data_start)
            nbytes = nxt_off - off
            f.seek(data_start + off)
            raw = f.read(nbytes)
            assert len(raw) == nbytes
            writer.add_tensor(name, dims, gtype, raw)
            added += 1
            total_bytes += nbytes
    print(f"  [mtp] copied {added} blk.40.* tensors ({total_bytes / 1e6:.2f} MB) verbatim from {src_gguf.name}")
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


def main() -> None:
    global SRC_GGUF_META, FP8_SRC_DIR, CKPT_ROOT, OUT_ROOT, ENGRAM_INT4_DIR, ENGRAM_E8_DIR, SHARED_Q4_ENGRAM
    ap = argparse.ArgumentParser(description="Export quantized Qwen4-35B-A3B ODCE8 checkpoints to 2-shard GGUF v3.")
    ap.add_argument("--models", nargs="+", default=["v3c_mixed_2b3b"],
                    choices=["v3c_mixed_2b3b", "v1_int4", "v3a_balanced", "v3b_e8_engram", "v2_int8", "all"])
    ap.add_argument("--src-gguf", default=None, help="Reference Qwen4 GGUF shard 1 for metadata/tokenizer copy (or OCTAQUANTA_SRC_GGUF)")
    ap.add_argument("--fp8-src-dir", default=None, help="Source Qwen4-35B-A3B-FP8 directory for fp8_ref Engram (or OCTAQUANTA_FP8_SRC_DIR)")
    ap.add_argument("--ckpt-root", default=None, help="Input checkpoints root (default: ./checkpoints or OCTAQUANTA_CKPT_ROOT)")
    ap.add_argument("--out-dir", default=None, help="Output GGUF directory (default: <ckpt-root>/gguf_odce8 or OCTAQUANTA_OUT_DIR)")
    ap.add_argument("--no-mtp", action="store_true", help="Omit blk.40 native MTP head")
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
