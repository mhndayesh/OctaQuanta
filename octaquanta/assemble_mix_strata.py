"""
assemble_mix_strata.py
======================
Fast lossless `.strata v1.1` splicer for mixed-bitrate `Qwen4-35B-A3B` models
(e.g., `Fast-Mix` = `E8P12` + `S4_K` @ ~13.8 GB, `Ultra-Lite` = `S4_K` + `E8P12` @ ~17.3 GB).

Uses already-quantized `v5` superblocks verbatim from `cold_strata` (`E8P12`, code 11)
and `hot_strata` (`S4_K`, code 4) with cached 40-layer Jacobian sensitivities
(`scan_energies.npz`) and exact Dyer-Zemel `solve_projection_mckp`.
Zero re-quantization, zero quality drift from re-packing, ~10-15s build time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import zstandard as zstd

from .build_qwen4_strata_v2 import _read_strata_header_and_manifest
from .moe_knapsack import solve_projection_mckp
from tools.squant.strata_format import (
    NUM_SECTIONS,
    PAGE_SIZE_16K,
    PROFILE_TIERED,
    StrataExpertEntry,
    StrataSectionEntry,
    build_header_frame,
)

# Measured 40-layer mean relative weight errors (RMSE ratio -> squared MSE)
DEFAULT_WREL_E8 = 0.14277
DEFAULT_WREL_S4K = 0.04945


def _slab_dims(sb_bytes: int, H: int = 2048, I: int = 512) -> Tuple[int, int, int]:
    """Return (g_u_bytes_each, dn_offset, total_slab_bytes) for one expert."""
    g_bytes = I * (H // 256) * sb_bytes
    d_bytes = H * (I // 256) * sb_bytes
    dn_off = 1024 + 2 * g_bytes
    return g_bytes, dn_off, dn_off + d_bytes


def _load_expert_dir(path: Path, s3: StrataSectionEntry) -> List[Tuple[int, ...]]:
    entries: List[Tuple[int, ...]] = []
    with open(path, "rb") as f:
        f.seek(s3.file_offset)
        raw = f.read(s3.byte_length)
    fmt = "<IBBBBQIIQ"
    step = struct.calcsize(fmt)
    if step != 32:
        step = 32
        fmt = "<IBBBBQII"
    rec_sz = struct.calcsize(fmt)
    n = len(raw) // rec_sz
    for i in range(n):
        entries.append(struct.unpack_from(fmt, raw, i * rec_sz))
    return entries


def _recover_jacobian_energies(scan_npz: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover relative (e_gu, e_dn, layer_ids) from cached mix_work/scan_energies.npz."""
    z = np.load(scan_npz)
    errs = z["errs"].astype(np.float64)
    layer_ids = z["layer_ids"].astype(np.int32)
    # In build_qwen4_strata_v2.py:
    #   errs[:, 0] = mse_e8 * e_gu + mse_e8 * e_dn
    #   errs[:, 1] = mse_e8 * e_gu + mse_q3 * e_dn
    #   errs[:, 2] = mse_q3 * e_gu + mse_e8 * e_dn
    #   errs[:, 3] = mse_q3 * e_gu + mse_q3 * e_dn
    e_dn = np.maximum(1e-12, errs[:, 0] - errs[:, 1])
    e_gu = np.maximum(1e-12, errs[:, 0] - errs[:, 2])
    return e_gu, e_dn, layer_ids


def _read_expert_dir_strata_entries(path: Path, s3: StrataSectionEntry) -> List[StrataExpertEntry]:
    with open(path, "rb") as f:
        f.seek(s3.file_offset)
        raw = f.read(s3.byte_length)
    rec_sz = 32
    n = len(raw) // rec_sz
    return [StrataExpertEntry.unpack(raw[i * rec_sz : (i + 1) * rec_sz]) for i in range(n)]


def assemble_mix(
    cold_strata: Path,
    hot_strata: Path,
    scan_npz: Path,
    out_path: Path,
    expert_budget_gib: float,
    mode: str = "expert",
    tier_name: str = "odce8-v5-fast-mix",
    model_name: str = "Qwen4-35B-A3B-ODCE8-v5-FastMix",
    wrel_cold: float = DEFAULT_WREL_E8,
    wrel_hot: float = DEFAULT_WREL_S4K,
) -> dict:
    t0 = time.perf_counter()
    c_secs, c_man = _read_strata_header_and_manifest(cold_strata)
    h_secs, _ = _read_strata_header_and_manifest(hot_strata)
    c_dir = _read_expert_dir_strata_entries(cold_strata, c_secs[3])
    h_dir = _read_expert_dir_strata_entries(hot_strata, h_secs[3])
    if len(c_dir) != len(h_dir):
        raise RuntimeError(f"Expert count mismatch: {len(c_dir)} vs {len(h_dir)}")

    n_total = len(c_dir)
    n_layers = int(c_man.get("n_layers", 40))
    n_experts = n_total // n_layers
    cold_code = int(c_dir[0].gu_code_id)
    hot_code = int(h_dir[0].gu_code_id)

    # Derive slab sizes directly from source files
    c_gu_bytes = int(c_dir[0].dn_offset) - 1024
    c_dn_bytes = int(c_dir[0].body_bytes) - int(c_dir[0].dn_offset)
    h_gu_bytes = int(h_dir[0].dn_offset) - 1024
    h_dn_bytes = int(h_dir[0].body_bytes) - int(h_dir[0].dn_offset)

    c4 = [
        1024 + c_gu_bytes + c_dn_bytes,
        1024 + c_gu_bytes + h_dn_bytes,
        1024 + h_gu_bytes + c_dn_bytes,
        1024 + h_gu_bytes + h_dn_bytes,
    ]
    e_gu, e_dn, layer_ids = _recover_jacobian_energies(scan_npz)
    mse_c = float(wrel_cold) ** 2
    mse_h = float(wrel_hot) ** 2

    costs_all = np.zeros((n_total, 4), dtype=np.float64)
    errs_all = np.full((n_total, 4), 1e30, dtype=np.float64)
    for i in range(n_total):
        costs_all[i, 0] = c4[0]
        costs_all[i, 3] = c4[3]
        errs_all[i, 0] = mse_c * e_gu[i] + mse_c * e_dn[i]
        errs_all[i, 3] = mse_h * e_gu[i] + mse_h * e_dn[i]
        if mode == "proj":
            costs_all[i, 1] = c4[1]
            costs_all[i, 2] = c4[2]
            errs_all[i, 1] = mse_c * e_gu[i] + mse_h * e_dn[i]
            errs_all[i, 2] = mse_h * e_gu[i] + mse_c * e_dn[i]
        else:
            # Disallow split configs by giving huge cost & error
            costs_all[i, 1] = c4[3] * 10
            costs_all[i, 2] = c4[3] * 10

    budget_b = int(expert_budget_gib * (1024 ** 3))
    sol = solve_projection_mckp(costs_all, errs_all, budget_b, layer_ids=layer_ids)
    chosen = sol["chosen_cfg"]
    used_b = int(sol["used_bytes"])

    for i in range(n_total):
        if int(c_dir[i].expert_id) != int(h_dir[i].expert_id):
            raise ValueError(
                f"Expert ID mismatch at directory index {i}: cold={c_dir[i].expert_id} != hot={h_dir[i].expert_id}"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".strata.tmp")
    sections: Dict[int, StrataSectionEntry] = {}

    with open(tmp_path, "wb") as wf, open(cold_strata, "rb") as cf, open(hot_strata, "rb") as hf:
        wf.write(b"\x00" * PAGE_SIZE_16K)

        def pad_16k() -> int:
            pos = wf.tell()
            rem = (-pos) % PAGE_SIZE_16K
            if rem:
                wf.write(b"\x00" * rem)
                pos += rem
            return pos

        # Section 1: stream verbatim from hot_strata (exact same v5 INT8 trunk as e8p12/ultra)
        s1_off = pad_16k()
        s1_h = hashlib.sha256()
        s1_len = h_secs[1].byte_length
        hf.seek(h_secs[1].file_offset)
        rem = s1_len
        while rem > 0:
            chunk = hf.read(min(rem, 64 * 1024 * 1024))
            if not chunk:
                raise RuntimeError("Unexpected EOF reading Section 1")
            wf.write(chunk)
            s1_h.update(chunk)
            rem -= len(chunk)
        sections[1] = StrataSectionEntry(s1_off, s1_len, s1_h.digest(), 1, 0)

        # Section 4: splice expert slabs verbatim
        s4_off = pad_16k()
        s4_h = hashlib.sha256()
        s4_cursor = 0
        c_s4 = c_secs[4].file_offset
        h_s4 = h_secs[4].file_offset
        expert_entries: List[bytes] = []
        counts = {"cc": 0, "ch": 0, "hc": 0, "hh": 0}

        for i in range(n_total):
            cfg = int(chosen[i])
            ce = c_dir[i]
            he = h_dir[i]
            gu_hot = cfg in (2, 3)
            dn_hot = cfg in (1, 3)
            if not gu_hot and not dn_hot:
                # Full cold slab copy
                cf.seek(c_s4 + ce.body_offset)
                blob = cf.read(ce.body_bytes)
                gc_id, dc_id, dn_off = cold_code, cold_code, ce.dn_offset
                counts["cc"] += 1
            elif gu_hot and dn_hot:
                # Full hot slab copy
                hf.seek(h_s4 + he.body_offset)
                blob = hf.read(he.body_bytes)
                gc_id, dc_id, dn_off = hot_code, hot_code, he.dn_offset
                counts["hh"] += 1
            elif (not gu_hot) and dn_hot:
                # Cold gate/up + hot down
                cf.seek(c_s4 + ce.body_offset)
                head_gu = cf.read(ce.dn_offset)
                hf.seek(h_s4 + he.body_offset + he.dn_offset)
                dn_blob = hf.read(he.body_bytes - he.dn_offset)
                blob = head_gu + dn_blob
                gc_id, dc_id, dn_off = cold_code, hot_code, ce.dn_offset
                counts["ch"] += 1
            else:
                # Hot gate/up + cold down
                hf.seek(h_s4 + he.body_offset)
                head_gu = hf.read(he.dn_offset)
                cf.seek(c_s4 + ce.body_offset + ce.dn_offset)
                dn_blob = cf.read(ce.body_bytes - ce.dn_offset)
                blob = head_gu + dn_blob
                gc_id, dc_id, dn_off = hot_code, cold_code, he.dn_offset
                counts["hc"] += 1

            wf.write(blob)
            s4_h.update(blob)
            expert_entries.append(
                StrataExpertEntry(
                    expert_id=int(ce.expert_id),
                    gu_code_id=gc_id,
                    dn_code_id=dc_id,
                    cluster_id=0,
                    flags=0,
                    body_offset=s4_cursor,
                    body_bytes=len(blob),
                    dn_offset=dn_off,
                ).pack()
            )
            s4_cursor += len(blob)

        sections[4] = StrataSectionEntry(s4_off, s4_cursor, s4_h.digest(), 4, 0)

        # Section 3: Expert directory
        s3_blob = b"".join(expert_entries)
        s3_off = pad_16k()
        s3_h = hashlib.sha256(s3_blob)
        wf.write(s3_blob)
        sections[3] = StrataSectionEntry(s3_off, len(s3_blob), s3_h.digest(), 3, 0)

        # Section 0: Manifest
        man = dict(c_man)
        man["tier"] = tier_name
        man["model_name"] = model_name
        man["odce8_rht"] = True
        raw_man = json.dumps(man, separators=(",", ":")).encode("utf-8")
        comp_man = zstd.ZstdCompressor(level=6).compress(raw_man)
        s0_off = pad_16k()
        s0_h = hashlib.sha256(comp_man)
        wf.write(comp_man)
        sections[0] = StrataSectionEntry(s0_off, len(comp_man), s0_h.digest(), 0, 0)

        pad_16k()
        sec_list = [
            sections[sid] if sid in sections else StrataSectionEntry(0, 0, hashlib.sha256(b"").digest(), sid, 0)
            for sid in range(NUM_SECTIONS)
        ]
        frame = build_header_frame(PROFILE_TIERED, sec_list, layout_16k=True, tile_layout_id=0)
        wf.seek(0)
        wf.write(frame)
        wf.flush()
        os.fsync(wf.fileno())

    tmp_path.replace(out_path)
    sz = out_path.stat().st_size
    summary = {
        "out": out_path.name,
        "mode": mode,
        "cold_code": cold_code,
        "hot_code": hot_code,
        "budget_gib": expert_budget_gib,
        "used_gib": round(used_b / (1024 ** 3), 3),
        "total_gb": round(sz / 1e9, 3),
        "total_gib": round(sz / (1024 ** 3), 3),
        "counts": counts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cold-strata", type=Path, required=True)
    ap.add_argument("--hot-strata", type=Path, required=True)
    ap.add_argument("--scan-npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expert-budget-gib", type=float, required=True)
    ap.add_argument("--mode", choices=["expert", "proj"], default="expert")
    ap.add_argument("--tier-name", default="odce8-v5-fast-mix")
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-ODCE8-v5-FastMix")
    args = ap.parse_args()
    assemble_mix(
        args.cold_strata, args.hot_strata, args.scan_npz, args.out,
        expert_budget_gib=args.expert_budget_gib, mode=args.mode,
        tier_name=args.tier_name, model_name=args.model_name,
    )


if __name__ == "__main__":
    main()
