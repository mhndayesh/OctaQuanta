"""Self-contained `.strata v2` binary container writer & verifier (16 KiB aligned).

Matches `Strata-odce8/engine/src/artifact/strata_reader.cpp` byte-for-byte with
zero dependency on `STRATA_DIR`.

Layout:
  - 4 KiB header frame (`MAGIC = b"STRATA\\x00\\x01"`, table at `0x20`, 6 x 64 B entries)
  - Section 0 (16 KiB aligned): ZSTD-compressed UTF-8 JSON manifest (`schema_version = 2`)
  - Section 1 (16 KiB aligned): Contiguous trunk tensor arena (64 B aligned tensors)
  - Section 3 (optional, MoE): 32 B `StrataExpertEntry` directory padded to 16 KiB
  - Section 4 (optional, MoE): 16 KiB aligned per-expert slabs
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import zstandard as zstd

STRATA_MAGIC = b"STRATA\x00\x01"
PAGE_4K = 4096
PAGE_16K = 16384
TABLE_OFF_16K = 0x20
NUM_SECTIONS = 6
SEC_ENTRY_FMT = "<QQ32sIIQ"
SEC_ENTRY_SIZE = struct.calcsize(SEC_ENTRY_FMT)
assert SEC_ENTRY_SIZE == 64

EXPERT_ENTRY_FMT = "<HBBHHQIIII"
EXPERT_ENTRY_SIZE = struct.calcsize(EXPERT_ENTRY_FMT)
assert EXPERT_ENTRY_SIZE == 32


def _align(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


def _pad_file(f, a: int) -> int:
    pos = f.tell()
    pad = _align(pos, a) - pos
    if pad > 0:
        f.write(b"\x00" * pad)
    return f.tell()


def pack_s8k_strata(w: torch.Tensor | np.ndarray) -> bytes:
    """Pack a 2D weight matrix `[rows, cols]` (`cols % 256 == 0`) into Strata `S8_K` (262 B/256 w).

    Header layout per 256-weight superblock:
      - `fp16 D` (2 B): max of the 4 per-64 scales
      - `u[0..3]` (4 B uint8): `round(255 * s[g] / D)`
      - `q[0..255]` (256 B int8): `round(w / eff[g])` clipped to `[-127, 127]`
    """
    if isinstance(w, torch.Tensor):
        wf = w.detach().float().cpu().numpy()
    else:
        wf = np.asarray(w, dtype=np.float32)
    assert wf.ndim == 2 and (wf.shape[1] % 256) == 0, f"S8_K expects 2D cols%256==0, got {wf.shape}"
    rows, cols = wf.shape
    n_sb = cols // 256
    out = np.empty((rows, n_sb, 262), dtype=np.uint8)
    row_chunk = 8192
    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        g64 = wf[r0:r1].reshape(r1 - r0, n_sb, 4, 64)
        amax = np.abs(g64).max(axis=-1)
        s64 = np.maximum(amax / 127.0, 1e-12)
        D_f32 = s64.max(axis=-1)
        D_f16 = D_f32.astype(np.float16)
        D_rt = np.maximum(D_f16.astype(np.float32), 1e-12)
        u8 = np.clip(np.rint(255.0 * s64 / D_rt[..., None]), 1.0, 255.0).astype(np.uint8)
        eff = D_rt[..., None] * (u8.astype(np.float32) / 255.0)
        q = np.clip(np.rint(g64 / eff[..., None]), -127.0, 127.0).astype(np.int8)
        out[r0:r1, :, 0:2] = D_f16.view(np.uint8).reshape(r1 - r0, n_sb, 2)
        out[r0:r1, :, 2:6] = u8
        out[r0:r1, :, 6:262] = q.view(np.uint8).reshape(r1 - r0, n_sb, 256)
    return out.tobytes()


def unpack_s8k_strata(raw: bytes | np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Exact CPU decode of Strata `S8_K` superblocks back to float32 `[rows, cols]`."""
    n_sb = cols // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, n_sb, 262)
    D_rt = arr[:, :, 0:2].copy().view(np.float16).astype(np.float32).reshape(rows, n_sb)
    u8 = arr[:, :, 2:6].astype(np.float32)
    eff = D_rt[..., None] * (u8 / 255.0)
    q = arr[:, :, 6:262].view(np.int8).reshape(rows, n_sb, 4, 64).astype(np.float32)
    return (q * eff[..., None]).reshape(rows, cols)


class StrataV2Writer:
    """Streaming atomic writer for `.strata v2` files."""

    def __init__(self, out_path: Path, arch_spec: dict[str, Any], model_name: str, tier: str) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_path = self.out_path.with_suffix(".strata.tmp")
        self.arch_spec = arch_spec
        self.model_name = model_name
        self.tier = tier
        self.trunk_entries: list[dict[str, Any]] = []
        self._s1_path = self.out_path.with_suffix(".s1.tmp")
        self._s1_file = open(self._s1_path, "wb")
        self._s1_hash = hashlib.sha256()
        self._s1_pos = 0
        self._expert_entries: list[bytes] = []
        self._s4_path = self.out_path.with_suffix(".s4.tmp")
        self._s4_file = None
        self._s4_hash = hashlib.sha256()
        self._s4_pos = 0
        self._n_moe_layers = 0
        self._n_experts_per_layer = 0

    def set_moe_geometry(self, n_moe_layers: int, n_experts_per_layer: int) -> None:
        self._n_moe_layers = int(n_moe_layers)
        self._n_experts_per_layer = int(n_experts_per_layer)

    def add_expert_slab(
        self,
        expert_id: int,
        gu_code_id: int,
        dn_code_id: int,
        gu_bytes: bytes,
        dn_bytes: bytes,
    ) -> None:
        if self._s4_file is None:
            self._s4_file = open(self._s4_path, "wb")
        pad_pre = _align(self._s4_pos, PAGE_16K) - self._s4_pos
        if pad_pre > 0:
            zp = b"\x00" * pad_pre
            self._s4_file.write(zp)
            self._s4_hash.update(zp)
            self._s4_pos += pad_pre
        body_offset = self._s4_pos
        dn_offset = len(gu_bytes)
        body_bytes = dn_offset + len(dn_bytes)
        self._s4_file.write(gu_bytes)
        self._s4_hash.update(gu_bytes)
        self._s4_file.write(dn_bytes)
        self._s4_hash.update(dn_bytes)
        self._s4_pos += body_bytes
        pad_post = _align(self._s4_pos, PAGE_16K) - self._s4_pos
        if pad_post > 0:
            zp = b"\x00" * pad_post
            self._s4_file.write(zp)
            self._s4_hash.update(zp)
            self._s4_pos += pad_post
        self._expert_entries.append(
            struct.pack(
                EXPERT_ENTRY_FMT,
                int(expert_id),
                int(gu_code_id),
                int(dn_code_id),
                0,
                0,
                int(body_offset),
                int(body_bytes),
                int(dn_offset),
                0,
                0,
            )
        )

    def add_trunk_tensor(
        self,
        name: str,
        fmt: str,
        shape: list[int],
        raw_bytes: bytes,
    ) -> None:
        pad = _align(self._s1_pos, 64) - self._s1_pos
        if pad > 0:
            zp = b"\x00" * pad
            self._s1_file.write(zp)
            self._s1_hash.update(zp)
            self._s1_pos += pad
        off = self._s1_pos
        self._s1_file.write(raw_bytes)
        self._s1_hash.update(raw_bytes)
        self._s1_pos += len(raw_bytes)
        self.trunk_entries.append(
            {
                "name": name,
                "format": fmt,
                "shape": [int(d) for d in shape],
                "offset": off,
                "bytes": len(raw_bytes),
            }
        )

    def finalize(
        self,
        tokenizer_json: str | None = None,
        chat_template: str | None = None,
        extra_manifest: dict[str, Any] | None = None,
    ) -> Path:
        self._s1_file.close()
        manifest: dict[str, Any] = {
            "schema_version": 2,
            "format": "strata-v2",
            "model_name": self.model_name,
            "tier": self.tier,
            "odce8_rht": True,
            "odce8_rht_block_size": 256,
            "arch": self.arch_spec,
            "trunk_tensors": self.trunk_entries,
        }
        if tokenizer_json:
            manifest["tokenizer_json"] = tokenizer_json
        if chat_template:
            manifest["chat_template"] = chat_template
        has_moe = bool(self._expert_entries)
        if has_moe:
            if self._n_moe_layers * self._n_experts_per_layer != len(self._expert_entries):
                raise ValueError(
                    f"MoE expert entry count mismatch: "
                    f"{self._n_moe_layers}*{self._n_experts_per_layer} != {len(self._expert_entries)}"
                )
            manifest["num_physical_layers"] = self._n_moe_layers
            manifest["num_experts_per_layer"] = self._n_experts_per_layer
        if extra_manifest:
            manifest.update(extra_manifest)

        man_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        cctx = zstd.ZstdCompressor(level=3)
        s0_comp = cctx.compress(man_bytes)
        s0_pad_len = _align(len(s0_comp), PAGE_16K) - len(s0_comp)
        if 0 < s0_pad_len < 8:
            # ZSTD skippable frame needs at least an 8-byte header; bump by one 16 KiB page
            s0_pad_len += PAGE_16K
        if s0_pad_len >= 8:
            # Valid ZSTD skippable frame so any ZSTD reader (C or Python) steps over alignment padding cleanly
            s0_pad = struct.pack("<II", 0x184D2A50, s0_pad_len - 8) + (b"\x00" * (s0_pad_len - 8))
        else:
            s0_pad = b""
        s0_full = s0_comp + s0_pad
        s0_sha = hashlib.sha256(s0_full).digest()

        s1_pad_len = _align(self._s1_pos, PAGE_16K) - self._s1_pos
        s1_full_len = self._s1_pos + s1_pad_len
        if s1_pad_len > 0:
            self._s1_hash.update(b"\x00" * s1_pad_len)
        s1_sha = self._s1_hash.digest()

        zero_sha = hashlib.sha256(b"").digest()
        s0_off = PAGE_16K
        s1_off = s0_off + len(s0_full)
        s3_full = b""
        s3_sha = zero_sha
        s3_off = 0
        s4_full_len = 0
        s4_sha = zero_sha
        s4_off = 0
        if has_moe:
            if self._s4_file is not None and not self._s4_file.closed:
                self._s4_file.close()
            s3_raw = b"".join(self._expert_entries)
            s3_pad_len = _align(len(s3_raw), PAGE_16K) - len(s3_raw)
            s3_full = s3_raw + (b"\x00" * s3_pad_len)
            s3_sha = hashlib.sha256(s3_full).digest()
            s3_off = s1_off + s1_full_len
            s4_full_len = self._s4_pos
            s4_sha = self._s4_hash.digest()
            s4_off = s3_off + len(s3_full)

        sections = [
            (s0_off, len(s0_full), s0_sha, 0, 0, 0),
            (s1_off, s1_full_len, s1_sha, 1, 0, 0),
            (0, 0, zero_sha, 2, 0, 0),
            (s3_off, len(s3_full), s3_sha, 3, 0, 0),
            (s4_off, s4_full_len, s4_sha, 4, 0, 0),
            (0, 0, zero_sha, 5, 0, 0),
        ]

        frame = bytearray(PAGE_4K)
        frame[0:8] = STRATA_MAGIC
        struct.pack_into("<IHH", frame, 8, 0, 0, NUM_SECTIONS)
        struct.pack_into("<H", frame, 0x10, 0)  # tile_layout_id
        pos = TABLE_OFF_16K
        for sec in sections:
            frame[pos : pos + SEC_ENTRY_SIZE] = struct.pack(SEC_ENTRY_FMT, *sec)
            pos += SEC_ENTRY_SIZE

        try:
            with open(self.tmp_path, "wb") as f:
                f.write(frame)
                _pad_file(f, PAGE_16K)
                f.write(s0_full)
                with open(self._s1_path, "rb") as s1r:
                    while True:
                        chunk = s1r.read(64 * 1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                if s1_pad_len > 0:
                    f.write(b"\x00" * s1_pad_len)
                if has_moe:
                    f.write(s3_full)
                    with open(self._s4_path, "rb") as s4r:
                        while True:
                            chunk = s4r.read(64 * 1024 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
            os.replace(self.tmp_path, self.out_path)
        finally:
            self._s1_path.unlink(missing_ok=True)
            if self._s4_file is not None and not self._s4_file.closed:
                self._s4_file.close()
            self._s4_path.unlink(missing_ok=True)
            if self.tmp_path.exists():
                self.tmp_path.unlink(missing_ok=True)
        return self.out_path

    def close_abort(self) -> None:
        if not self._s1_file.closed:
            self._s1_file.close()
        self._s1_path.unlink(missing_ok=True)
        if self._s4_file is not None and not self._s4_file.closed:
            self._s4_file.close()
        self._s4_path.unlink(missing_ok=True)
        self.tmp_path.unlink(missing_ok=True)


def read_strata_v2(path: Path, verify_sha256: bool = True) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify `.strata v2` header, section SHA-256 digests, and return `(manifest, sections)`."""
    with open(path, "rb") as f:
        frame = f.read(PAGE_4K)
        if frame[:8] != STRATA_MAGIC:
            raise ValueError(f"Bad magic in {path}: {frame[:8]!r}")
        _, _, n_sec = struct.unpack_from("<IHH", frame, 8)
        if n_sec != NUM_SECTIONS:
            raise ValueError(f"Unexpected section count {n_sec}")
        sections: list[dict[str, Any]] = []
        pos = TABLE_OFF_16K
        for _ in range(NUM_SECTIONS):
            fo, bl, sha, sid, fl, res = struct.unpack_from(SEC_ENTRY_FMT, frame, pos)
            pos += SEC_ENTRY_SIZE
            if bl > 0 and (fo % PAGE_16K) != 0:
                raise ValueError(f"Section {sid} offset {fo} is not 16 KiB aligned")
            if verify_sha256 and bl > 0:
                f.seek(fo)
                h = hashlib.sha256()
                rem = bl
                while rem > 0:
                    chunk = f.read(min(rem, 64 * 1024 * 1024))
                    if not chunk:
                        raise ValueError(f"Unexpected EOF reading section {sid}")
                    h.update(chunk)
                    rem -= len(chunk)
                if h.digest() != sha:
                    raise ValueError(f"SHA-256 mismatch on section {sid}")
            sections.append({"id": sid, "offset": fo, "bytes": bl, "flags": fl, "reserved": res})

        s0 = sections[0]
        f.seek(s0["offset"])
        s0_bytes = f.read(s0["bytes"])
        # Only decode first ZSTD frame (trailing bytes are 16 KiB zero padding)
        dctx = zstd.ZstdDecompressor()
        raw_json = dctx.decompress(s0_bytes, max_output_size=64 * 1024 * 1024)
        manifest = json.loads(raw_json.decode("utf-8"))

        if sections[3]["bytes"] > 0:
            n_ml = int(manifest.get("num_physical_layers", 0))
            n_el = int(manifest.get("num_experts_per_layer", 0))
            expected_n = n_ml * n_el
            if expected_n <= 0:
                raise ValueError("Section 3 present but manifest missing num_physical_layers/num_experts_per_layer")
            if expected_n * EXPERT_ENTRY_SIZE > sections[3]["bytes"]:
                raise ValueError("Section 3 too small for manifest expert count")
            if sections[3]["bytes"] - expected_n * EXPERT_ENTRY_SIZE >= PAGE_16K:
                raise ValueError("Section 3 has >= 16 KiB trailing padding")
            f.seek(sections[3]["offset"])
            s3_bytes = f.read(expected_n * EXPERT_ENTRY_SIZE)
            s4_len = sections[4]["bytes"]
            for idx in range(expected_n):
                _, _, _, _, _, body_off, body_bytes, dn_off, _, _ = struct.unpack_from(
                    EXPERT_ENTRY_FMT, s3_bytes, idx * EXPERT_ENTRY_SIZE
                )
                if (body_off % PAGE_16K) != 0:
                    raise ValueError(f"Expert {idx} body_offset {body_off} not 16 KiB aligned")
                if body_off + body_bytes > s4_len:
                    raise ValueError(f"Expert {idx} slab exceeds Section 4 ({body_off + body_bytes} > {s4_len})")
                if dn_off > body_bytes:
                    raise ValueError(f"Expert {idx} dn_offset {dn_off} > body_bytes {body_bytes}")
    return manifest, sections
