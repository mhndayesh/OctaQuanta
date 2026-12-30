#!/usr/bin/env python3
"""Fast GGUF repacker: stream-copies all tensors verbatim while re-quantizing
only token_embd.weight, output.weight (and optionally attn_k/attn_v) into Q4_K / Q6_K.
"""
from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from octaquanta.kquant_pack import (
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q6_K,
        pack_q4_k_np,
        pack_q6_k_np,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from octaquanta.kquant_pack import (
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q6_K,
        pack_q4_k_np,
        pack_q6_k_np,
    )

# GGML type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGML_TYPE_ODCE8_3B = 44
GGML_TYPE_ODCE8_2B = 45
GGML_TYPE_ODCE8_E8P12 = 47
GGML_TYPE_ODCE8_QTIP25 = 48
GGML_TYPE_ODCE8_QTIP30 = 49
GGML_TYPE_ODCE8_S4K = 50

TYPE_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    9: (32, 36),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    30: (1, 2),
    44: (512, 198),
    45: (512, 134),
    47: (256, 70),
    48: (256, 86),
    49: (256, 102),
    50: (256, 134),
}

NAME_TO_TYPE = {"q8_0": GGML_TYPE_Q8_0, "q6_k": GGML_TYPE_Q6_K, "q4_k": GGML_TYPE_Q4_K}
VAL_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _align32(n: int) -> int:
    return (n + 31) & ~31


def _read_str(f: Any) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _write_str(f: Any, s: str) -> None:
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def _read_val_raw(f: Any, t: int) -> Any:
    if t in VAL_SIZES:
        return f.read(VAL_SIZES[t])
    if t == 8:
        ln = struct.unpack("<Q", f.read(8))[0]
        return struct.pack("<Q", ln) + f.read(ln)
    if t == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        if et in VAL_SIZES:
            return (et, ln, f.read(ln * VAL_SIZES[et]))
        if et == 8:
            chunks = []
            for _ in range(ln):
                sl = struct.unpack("<Q", f.read(8))[0]
                chunks.append(struct.pack("<Q", sl) + f.read(sl))
            return (et, ln, b"".join(chunks))
        raise ValueError(f"Unsupported nested array elem type {et}")
    raise ValueError(f"Unsupported GGUF KV type {t}")


def _write_kv_entry(f: Any, k: str, t: int, raw: Any) -> None:
    _write_str(f, k)
    f.write(struct.pack("<I", t))
    if t == 9:
        et, ln, payload = raw
        f.write(struct.pack("<IQ", et, ln))
        f.write(payload)
    else:
        f.write(raw)


def _dequant_q8_0(raw: bytes, ne0: int, ne1: int) -> np.ndarray:
    nb = (ne0 * ne1) // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)  # (nb, 1)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)           # (nb, 32)
    return (qs * d).reshape(ne1, ne0)


def pack_tensor(w: np.ndarray, gtype: int) -> np.ndarray:
    if gtype == GGML_TYPE_Q4_K:
        return pack_q4_k_np(w)
    if gtype == GGML_TYPE_Q6_K:
        return pack_q6_k_np(w)
    raise ValueError(f"Unsupported repack type {gtype}")


def load_hf_bf16(hf_dir: Path, tensor_name: str) -> np.ndarray | None:
    try:
        import json

        import torch
        from safetensors import safe_open
    except ImportError:
        return None
    idx_path = hf_dir / "model.safetensors.index.json"
    if not idx_path.exists():
        return None
    wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
    shard = wm.get(tensor_name)
    if not shard:
        return None
    with safe_open(str(hf_dir / shard), framework="pt", device="cpu") as sf:
        t = sf.get_tensor(tensor_name).to(torch.float32)
        return t.numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source OctaQuanta GGUF")
    ap.add_argument("--dst", required=True, help="Output GGUF path")
    ap.add_argument("--embed-type", default="q4_k", choices=list(NAME_TO_TYPE.keys()))
    ap.add_argument("--lm-head-type", default="q4_k", choices=list(NAME_TO_TYPE.keys()))
    ap.add_argument("--kv-type", default="keep", choices=["keep", "q8_0", "q6_k", "q4_k"])
    ap.add_argument("--hf-dir", default="", help="Optional BF16 safetensors dir for exact embed/lm_head source")
    args = ap.parse_args()

    t0 = time.time()
    src = Path(args.src)
    dst = Path(args.dst)
    hf_dir = Path(args.hf_dir) if args.hf_dir else None

    target_types: dict[str, int] = {
        "token_embd.weight": NAME_TO_TYPE[args.embed_type],
        "output.weight": NAME_TO_TYPE[args.lm_head_type],
    }

    with open(src, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3, f"Bad GGUF: {src}"
        kvs: list[tuple[str, int, Any]] = []
        for _ in range(nkv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            raw = _read_val_raw(f, vt)
            kvs.append((k, vt, raw))
        infos = []
        for _ in range(nt):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, tt, off))
        data_start = _align32(f.tell())

        # Determine which tensors will be repacked and build new tensor directory
        out_infos = []
        new_off = 0
        repack_map: dict[str, tuple[int, int]] = {}  # name -> (src_tt, dst_tt)
        for name, dims, tt, off in infos:
            dst_tt = tt
            if name in target_types and target_types[name] != tt and tt == GGML_TYPE_Q8_0:
                dst_tt = target_types[name]
                repack_map[name] = (tt, dst_tt)
            elif args.kv_type != "keep" and name.endswith((".attn_k.weight", ".attn_v.weight")):
                want = NAME_TO_TYPE[args.kv_type]
                if want != tt and tt == GGML_TYPE_Q8_0 and (dims[0] % 256) == 0:
                    dst_tt = want
                    repack_map[name] = (tt, dst_tt)
            nel = 1
            for d in dims:
                nel *= d
            bs, nb = TYPE_INFO[dst_tt]
            nbytes = (nel // bs) * nb
            out_infos.append((name, dims, tt, off, dst_tt, new_off, nbytes))
            new_off = _align32(new_off + nbytes)

        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_suffix(".repack.tmp")
        with open(tmp_dst, "wb") as out:
            out.write(struct.pack("<4sIQQ", b"GGUF", 3, nt, nkv))
            for k, vt, raw in kvs:
                _write_kv_entry(out, k, vt, raw)
            for name, dims, _src_tt, _src_off, dst_tt, dst_off, _nb in out_infos:
                _write_str(out, name)
                out.write(struct.pack("<I", len(dims)))
                out.write(struct.pack(f"<{len(dims)}Q", *dims))
                out.write(struct.pack("<IQ", dst_tt, dst_off))
            rem = out.tell() & 31
            if rem:
                out.write(b"\x00" * (32 - rem))

            for name, dims, src_tt, src_off, dst_tt, _dst_off, nb in out_infos:
                f.seek(data_start + src_off)
                if name in repack_map:
                    ne0, ne1 = int(dims[0]), int(dims[1])
                    hf_name = None
                    if hf_dir is not None:
                        if name == "token_embd.weight":
                            hf_name = "model.embed_tokens.weight"
                        elif name == "output.weight":
                            hf_name = "lm_head.weight"
                    w_f32 = load_hf_bf16(hf_dir, hf_name) if hf_name else None
                    if w_f32 is not None:
                        print(f"  repack {name} from BF16 -> type {dst_tt} ({nb/1e6:.1f} MB)", flush=True)
                    else:
                        bs_s, nb_s = TYPE_INFO[src_tt]
                        raw_src = f.read(((ne0 * ne1) // bs_s) * nb_s)
                        w_f32 = _dequant_q8_0(raw_src, ne0, ne1)
                        print(f"  repack {name} from Q8_0 -> type {dst_tt} ({nb/1e6:.1f} MB)", flush=True)
                    packed = pack_tensor(w_f32, dst_tt)
                    assert packed.nbytes == nb, f"{name}: {packed.nbytes} != {nb}"
                    out.write(packed.tobytes())
                else:
                    left = nb
                    while left > 0:
                        chunk = f.read(min(64 * 1024 * 1024, left))
                        if not chunk:
                            raise EOFError(f"Unexpected EOF reading {name}")
                        out.write(chunk)
                        left -= len(chunk)
                pad = _align32(nb) - nb
                if pad:
                    out.write(b"\x00" * pad)

    if dst.exists():
        dst.unlink()
    tmp_dst.rename(dst)
    print(f"Done in {time.time() - t0:.1f}s -> {dst} ({dst.stat().st_size/(1024**3):.3f} GiB)")


if __name__ == "__main__":
    main()
