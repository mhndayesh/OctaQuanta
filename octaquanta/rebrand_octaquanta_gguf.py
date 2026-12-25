"""
rebrand_octaquanta_gguf.py
==========================
Streaming GGUF v3 metadata rewriter that COPIES (never deletes originals) all 5 verified
`Qwen4-35B-A3B` ODCE8 GGUFs into LM Studio under clean `OctaQuanta` filenames and
internal metadata:
  - Strips leftover `general.repo_url` (e.g. `https://huggingface.co/unsloth`)
  - Sets `general.name`, `general.basename`, `general.size_label`,
    `general.quantized_by = "OctaQuanta"`, `general.organization = "OctaQuanta"`, `general.tags`
  - Aligns `split.tensors.count` across shard 1 & shard 2
  - Copies tensor payload bytes verbatim in 64 MiB chunks (<1 GB RAM, zero re-quantization)
  - Re-parses every written shard to assert header integrity and exact payload byte length
"""

from __future__ import annotations

import argparse
import os
import struct
import time
from pathlib import Path
from typing import Any, List, Tuple

from .ram_guard import enforce_ram_cap

DEFAULT_SRC_ROOT = Path(os.environ.get("OCTAQUANTA_SRC_DIR", str(Path.cwd() / "checkpoints" / "gguf_odce8")))
DEFAULT_DST_DIR = Path(os.environ.get("OCTAQUANTA_DST_DIR", str(Path.cwd() / "dist" / "octaquanta_gguf")))

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_STR = 8
GGUF_TYPE_ARR = 9

CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB

MODELS = [
    (
        "v3c_mixed_2b3b",
        "Qwen4-35B-A3B-OQ2_3_Compact-22GB",
        "Qwen4-35B-A3B-OctaQuanta-OQ2_3-Compact",
        ["octaquanta", "odce8", "e8-lattice", "qwen4", "moe", "oq2_3-compact"],
    ),
    (
        "v3b_e8_engram",
        "Qwen4-35B-A3B-OQ3_UltraSmall-22GB",
        "Qwen4-35B-A3B-OctaQuanta-OQ3-UltraSmall",
        ["octaquanta", "odce8", "e8-lattice", "qwen4", "moe", "oq3-ultrasmall"],
    ),
    (
        "v1_int4",
        "Qwen4-35B-A3B-OQ3_Light-25GB",
        "Qwen4-35B-A3B-OctaQuanta-OQ3-Light",
        ["octaquanta", "odce8", "e8-lattice", "qwen4", "moe", "oq3-light"],
    ),
    (
        "v3a_balanced",
        "Qwen4-35B-A3B-OQ3_Balanced-25GB",
        "Qwen4-35B-A3B-OctaQuanta-OQ3-Balanced",
        ["octaquanta", "odce8", "e8-lattice", "qwen4", "moe", "oq3-balanced"],
    ),
    (
        "v2_int8",
        "Qwen4-35B-A3B-OQ3_HQ-34GB",
        "Qwen4-35B-A3B-OctaQuanta-OQ3-HQ",
        ["octaquanta", "odce8", "e8-lattice", "qwen4", "moe", "oq3-hq"],
    ),
]

SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_str_array(items: List[str]) -> Tuple[int, int, bytes]:
    return (GGUF_TYPE_STR, len(items), b"".join(_pack_str(x) for x in items))


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _read_val_raw(f, t: int):
    if t in SCALAR_SIZES:
        return f.read(SCALAR_SIZES[t])
    if t == GGUF_TYPE_STR:
        n = struct.unpack("<Q", f.read(8))[0]
        return struct.pack("<Q", n) + f.read(n)
    if t == GGUF_TYPE_ARR:
        et, ln = struct.unpack("<IQ", f.read(12))
        if et in SCALAR_SIZES:
            return (et, ln, f.read(SCALAR_SIZES[et] * ln))
        if et == GGUF_TYPE_STR:
            parts = []
            for _ in range(ln):
                sl = struct.unpack("<Q", f.read(8))[0]
                parts.append(struct.pack("<Q", sl) + f.read(sl))
            return (et, ln, b"".join(parts))
        raise ValueError(f"Unsupported nested array elem type {et}")
    raise ValueError(f"Unsupported GGUF KV type {t}")


def _write_kv(f, k: str, t: int, raw: Any) -> None:
    f.write(_pack_str(k))
    f.write(struct.pack("<I", t))
    if t == GGUF_TYPE_ARR:
        et, ln, payload = raw
        f.write(struct.pack("<IQ", et, ln))
        f.write(payload)
    else:
        f.write(raw)


def _align(n: int, a: int) -> int:
    return (n + a - 1) & ~(a - 1)


def _decode_kv_preview(t: int, raw: Any) -> str:
    if t == GGUF_TYPE_STR:
        n = struct.unpack("<Q", raw[:8])[0]
        return raw[8 : 8 + n].decode("utf-8", "replace")
    if t == GGUF_TYPE_UINT32:
        return str(struct.unpack("<I", raw)[0])
    if t == GGUF_TYPE_INT32:
        return str(struct.unpack("<i", raw)[0])
    if t == GGUF_TYPE_UINT64:
        return str(struct.unpack("<Q", raw)[0])
    if t == GGUF_TYPE_ARR:
        et, ln, payload = raw
        if et == GGUF_TYPE_STR:
            out = []
            pos = 0
            for _ in range(ln):
                sl = struct.unpack("<Q", payload[pos : pos + 8])[0]
                pos += 8
                out.append(payload[pos : pos + sl].decode("utf-8", "replace"))
                pos += sl
            return repr(out)
        return f"<array[{ln}]>"
    return f"<type={t}>"


def read_gguf_header(path: Path) -> Tuple[int, int, List[Tuple[str, int, Any]], bytes, int, int]:
    """Returns (version, n_tensors, kvs, tensor_info_raw, alignment, data_start)."""
    with open(path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3, f"Invalid GGUF v3 header: {path}"
        kvs: List[Tuple[str, int, Any]] = []
        alignment = 32
        for _ in range(n_kv):
            k = _read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            raw = _read_val_raw(f, t)
            kvs.append((k, t, raw))
            if k == "general.alignment":
                alignment = struct.unpack("<I", raw)[0]
        ti_start = f.tell()
        for _ in range(n_tensors):
            _ = _read_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            f.seek(n_dims * 8 + 4 + 8, os.SEEK_CUR)
        ti_end = f.tell()
        f.seek(ti_start)
        ti_raw = f.read(ti_end - ti_start)
        data_start = _align(ti_end, alignment)
    return ver, n_tensors, kvs, ti_raw, alignment, data_start


def rewrite_shard(
    src: Path,
    dst: Path,
    updates: dict[str, Tuple[int, Any]],
    remove_keys: set[str],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ver, n_tensors, kvs, ti_raw, alignment, src_data_start = read_gguf_header(src)
    src_size = src.stat().st_size
    src_payload_len = src_size - src_data_start

    new_kvs: List[Tuple[str, int, Any]] = []
    seen = set()
    for k, t, raw in kvs:
        if k in remove_keys:
            continue
        if k in updates:
            nt, nraw = updates[k]
            new_kvs.append((k, nt, nraw))
            seen.add(k)
        else:
            new_kvs.append((k, t, raw))
    for k, (nt, nraw) in updates.items():
        if k not in seen:
            new_kvs.append((k, nt, nraw))

    tmp = dst.with_suffix(".gguf.tmp")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fin, open(tmp, "wb") as fout:
        fout.write(struct.pack("<4sIQQ", b"GGUF", ver, n_tensors, len(new_kvs)))
        for k, t, raw in new_kvs:
            _write_kv(fout, k, t, raw)
        fout.write(ti_raw)
        cur = fout.tell()
        dst_data_start = _align(cur, alignment)
        if dst_data_start > cur:
            fout.write(b"\x00" * (dst_data_start - cur))

        fin.seek(src_data_start)
        copied = 0
        while True:
            buf = fin.read(CHUNK_BYTES)
            if not buf:
                break
            fout.write(buf)
            copied += len(buf)
        fout.flush()
        os.fsync(fout.fileno())
    tmp.replace(dst)

    # Verification pass on written shard
    v_ver, v_nt, v_kvs, _v_ti, v_al, v_ds = read_gguf_header(dst)
    dst_payload_len = dst.stat().st_size - v_ds
    assert v_ver == 3 and v_nt == n_tensors and v_al == alignment
    assert dst_payload_len == src_payload_len == copied, (
        f"Payload mismatch on {dst.name}: src={src_payload_len}, dst={dst_payload_len}, copied={copied}"
    )
    kv_map = {}
    for k, t, raw in v_kvs:
        if k.startswith("general.") or k.startswith("split."):
            val = _decode_kv_preview(t, raw)
            if k.startswith("general."):
                assert "unsloth" not in val.lower(), f"Leftover unsloth in {dst.name} {k}={val!r}"
            kv_map[k] = val

    dt = time.perf_counter() - t0
    print(f"  OK {dst.name}: {dst.stat().st_size / (1024**3):.2f} GiB ({dt:.1f}s, payload={copied} B)", flush=True)
    return {"n_tensors": v_nt, "kv_preview": kv_map, "size_bytes": dst.stat().st_size}


def verify_shard(dst: Path) -> dict:
    """Parse an existing GGUF shard and assert OctaQuanta metadata integrity."""
    v_ver, v_nt, v_kvs, _v_ti, _v_al, v_ds = read_gguf_header(dst)
    assert v_ver == 3, f"Expected GGUF v3, got v{v_ver} in {dst.name}"
    assert dst.stat().st_size >= v_ds, f"Truncated payload in {dst.name}"
    kv_map = {}
    for k, t, raw in v_kvs:
        if k.startswith("general.") or k.startswith("split."):
            val = _decode_kv_preview(t, raw)
            if k.startswith("general."):
                assert "unsloth" not in val.lower(), f"Leftover unsloth in {dst.name} {k}={val!r}"
            kv_map[k] = val
    return {"n_tensors": v_nt, "kv_preview": kv_map, "size_bytes": dst.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream-rebrand ODCE8 GGUF v3 shards with OctaQuanta metadata (never deletes originals).")
    ap.add_argument("--src-dir", default=str(DEFAULT_SRC_ROOT), help="Input GGUF root containing per-model subdirectories")
    ap.add_argument("--dst-dir", default=str(DEFAULT_DST_DIR), help="Output directory for rebranded OctaQuanta GGUF shards")
    ap.add_argument("--models", default="all", help="Comma-separated model keys or 'all'")
    ap.add_argument("--verify-only", action="store_true", help="Only verify already-rebranded shards in --dst-dir")
    ap.add_argument("--ram-cap", type=float, default=40.0, help="Host RAM cap in GB")
    args = ap.parse_args()

    enforce_ram_cap(args.ram_cap)
    src_root = Path(args.src_dir)
    dst_dir = Path(args.dst_dir)
    if args.models.strip().lower() == "all":
        selected = list(MODELS)
    else:
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        selected = [row for row in MODELS if row[0] in wanted]
        if not selected:
            valid = ", ".join(row[0] for row in MODELS)
            raise SystemExit(f"ERROR: no matching models for --models={args.models!r}. Valid: {valid}, all")

    t_all = time.perf_counter()
    if args.verify_only:
        print(f"=== Verifying {len(selected)} OctaQuanta GGUF(s) in {dst_dir} ===", flush=True)
        for _src_name, out_prefix, _gen_name, _tags in selected:
            d1 = dst_dir / f"{out_prefix}-00001-of-00002.gguf"
            d2 = dst_dir / f"{out_prefix}-00002-of-00002.gguf"
            r1 = verify_shard(d1)
            r2 = verify_shard(d2)
            assert r1["kv_preview"]["split.tensors.count"] == r2["kv_preview"]["split.tensors.count"]
            print(f"  OK {out_prefix}: tensors={r1['kv_preview']['split.tensors.count']} name={r1['kv_preview'].get('general.name')}", flush=True)
        print(f"=== VERIFY COMPLETE in {time.perf_counter() - t_all:.1f}s ===", flush=True)
        return

    print(f"=== Rebranding {len(selected)} ODCE8 GGUF(s) -> {dst_dir} ===", flush=True)
    for src_dir_name, out_prefix, gen_name, tags in selected:
        src1 = src_root / src_dir_name / f"{src_dir_name}-00001-of-00002.gguf"
        src2 = src_root / src_dir_name / f"{src_dir_name}-00002-of-00002.gguf"
        dst1 = dst_dir / f"{out_prefix}-00001-of-00002.gguf"
        dst2 = dst_dir / f"{out_prefix}-00002-of-00002.gguf"
        print(f"\n[{src_dir_name}] -> {out_prefix}", flush=True)

        _v1, nt1, _k1, _ti1, _a1, _ds1 = read_gguf_header(src1)
        _v2, nt2, _k2, _ti2, _a2, _ds2 = read_gguf_header(src2)
        total_tensors = nt1 + nt2

        updates1 = {
            "general.name": (GGUF_TYPE_STR, _pack_str(gen_name)),
            "general.basename": (GGUF_TYPE_STR, _pack_str("Qwen4-35B-A3B")),
            "general.size_label": (GGUF_TYPE_STR, _pack_str("35B-A3B")),
            "general.quantized_by": (GGUF_TYPE_STR, _pack_str("OctaQuanta")),
            "general.organization": (GGUF_TYPE_STR, _pack_str("OctaQuanta")),
            "general.tags": (GGUF_TYPE_ARR, _pack_str_array(tags)),
            "split.tensors.count": (GGUF_TYPE_INT32, struct.pack("<i", total_tensors)),
        }
        r1 = rewrite_shard(src1, dst1, updates1, remove_keys={"general.repo_url"})

        updates2 = {
            "split.tensors.count": (GGUF_TYPE_INT32, struct.pack("<i", total_tensors)),
        }
        r2 = rewrite_shard(src2, dst2, updates2, remove_keys=set())
        assert r1["kv_preview"]["split.tensors.count"] == r2["kv_preview"]["split.tensors.count"]
        print(
            f"  META: name={r1['kv_preview']['general.name']} | size_label={r1['kv_preview']['general.size_label']} "
            f"| quantized_by={r1['kv_preview']['general.quantized_by']} | split.tensors.count={total_tensors}",
            flush=True,
        )

    print(f"\n=== ALL {len(selected)} OCTAQUANTA GGUFS COMPLETE in {time.perf_counter() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
