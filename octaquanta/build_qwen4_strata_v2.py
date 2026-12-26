"""
build_qwen4_strata_v2.py
========================
Resumable, single-layer-at-a-time RAM-capped (40 GB) producer for real 40-layer
`Qwen4-35B-A3B` `.strata v1.1` models using the winning Tier 2 codecs:
  - `qtip25` (`code 12`, `86 B/sb`, `2.5 bpw` TCQ — ~13.9 GB total, 100% 1x16 GB VRAM fit!)
  - `qtip30` (`code 13`, `102 B/sb`, `3.0 bpw` TCQ — ~16.3 GB total)
  - `e8p12`  (`code 11`, `70 B/sb`, `2.0 bpw` QuIP# E8P12 — ~11.4 GB total)

Copies the verified Section 1 INT8 `S8_K` trunk + FP32 norms/routers + INT8 embeddings +
`odce8.rht_signs.{2048,512}` verbatim from `--trunk-strata` (`v2_int8.strata`) for
100% apples-to-apples trunk parity against the old baseline.

Zero Qwen3-1.7B anywhere — strictly real `Qwen4-35B-A3B` (40 layers, 256 experts, top-8).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import zstandard as zstd
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

STRATA_ENH_ROOT = Path(os.environ.get("STRATA_DIR", str(Path(__file__).resolve().parent.parent.parent / "Strata-odce8")))
if str(STRATA_ENH_ROOT) not in sys.path:
    sys.path.insert(0, str(STRATA_ENH_ROOT))

from tools.squant.strata_format import (
    NUM_SECTIONS,
    PAGE_SIZE_16K,
    PROFILE_TIERED,
    StrataExpertEntry,
    StrataSectionEntry,
    build_header_frame,
    parse_header_frame,
)

from .calib_utils import build_diverse_calib_ids
from .convert_8bit_to_odc_e8 import SafetensorsShardReader, _detect_fp8_block_size
from .convert_qwen4_35b_to_odc_e8 import _prep_hessian_rot, build_calib_token_ids, load_source_layer_to_gpu
from .e8p_hip import (
    build_e8p12_codebook_u8,
    decode_e8p12_2bit_f32_hip,
    pack_e8p12_2bit_opt_hip,
    quantize_e8p_strata_subscales_f32,
)
from .moe_knapsack import solve_projection_mckp
from .odc_e8_runtime import DEFAULT_RHT_SEEDS, make_rht_matrix, make_rht_signs_i8
from .qtip_hip import (
    build_qtip_gauss_lut_i8,
    decode_qtip_f32_hip,
    pack_qtip_opt_hip,
    quantize_qtip_strata_subscales_f32,
)
from .ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap, get_ram_usage_gb

def _default_hf_snapshot(repo_folder: str) -> Path:
    env_p = os.environ.get("OCTAQUANTA_FP8_SRC_DIR")
    if env_p:
        return Path(env_p)
    snaps = sorted((Path.home() / ".cache" / "huggingface" / "hub" / repo_folder / "snapshots").glob("*"))
    return snaps[-1] if snaps else Path(".")


DEFAULT_SRC = _default_hf_snapshot("models--Qwen--Qwen4-35B-A3B-FP8")
DEFAULT_TRUNK_STRATA = Path(os.environ.get("OCTAQUANTA_TRUNK_STRATA", "v2_int8.strata"))
DEFAULT_OUT = Path(os.environ.get("OCTAQUANTA_OUT_STRATA", str(Path.cwd() / "checkpoints" / "strata_v2" / "qwen4_v4_qtip25.strata")))
DEFAULT_WORK = Path(os.environ.get("OCTAQUANTA_WORK_DIR", str(Path.cwd() / "checkpoints" / "strata_v2" / "qtip25_work")))

CODEC_SPECS = {
    "e8p12": {"code_id": 11, "bits": 2.0, "pb": 64, "sb_bytes": 70, "tier": "odce8-v4-e8p12", "name": "Qwen4-35B-A3B-ODCE8-v4-E8P12"},
    "qtip25": {"code_id": 12, "bits": 2.5, "pb": 80, "sb_bytes": 86, "tier": "odce8-v4-qtip25", "name": "Qwen4-35B-A3B-ODCE8-v4-QTIP25"},
    "qtip30": {"code_id": 13, "bits": 3.0, "pb": 96, "sb_bytes": 102, "tier": "odce8-v4-qtip30", "name": "Qwen4-35B-A3B-ODCE8-v4-QTIP30"},
    "mix_e8p12_qtip30": {"code_id": -1, "bits": 2.5, "pb": -1, "sb_bytes": -1, "tier": "odce8-v4-mix-e8p12-qtip30", "name": "Qwen4-35B-A3B-ODCE8-v4-Mix-E8P12-QTIP30"},
}


def _align_16k(n: int) -> int:
    return (n + PAGE_SIZE_16K - 1) & ~(PAGE_SIZE_16K - 1)


def _read_strata_header_and_manifest(path: Path) -> Tuple[Dict[int, StrataSectionEntry], dict]:
    with open(path, "rb") as f:
        res = parse_header_frame(f.read(PAGE_SIZE_16K))
        sec_list = [x for x in res if isinstance(x, list)][0]
        secs = {s.section_id: s for s in sec_list}
        f.seek(secs[0].file_offset)
        man = json.loads(zstd.ZstdDecompressor().decompress(f.read(secs[0].byte_length)))
    return secs, man


def _verify_trunk_rht_signs(trunk_path: Path, secs: Dict[int, StrataSectionEntry], man: dict) -> None:
    s1_off = secs[1].file_offset
    with open(trunk_path, "rb") as f:
        for dim in (2048, 512):
            nm = f"odce8.rht_signs.{dim}"
            t = next(x for x in man["trunk_tensors"] if x["name"] == nm)
            f.seek(s1_off + t["offset"])
            got = np.frombuffer(f.read(t["bytes"]), dtype=np.int8)
            exp = make_rht_signs_i8(dim, DEFAULT_RHT_SEEDS[dim], torch.device("cpu")).numpy().astype(np.int8)
            if not np.array_equal(got, exp):
                raise RuntimeError(f"RHT sign mismatch for {nm} against DEFAULT_RHT_SEEDS[{dim}]={DEFAULT_RHT_SEEDS[dim]}")


def _pack_strata_sb_bytes(pk_u8: torch.Tensor, inv_eff: torch.Tensor, codec: str) -> Tuple[bytes, torch.Tensor, torch.Tensor]:
    """Serialize packed payload + group-64 scales to exact `.strata v1.1` superblock bytes.
    Layout per 256-weight superblock: `fp16 D (2 B) | 4x u8 sub-scales (4 B) | payload (pb B)`.
    Returns `(raw_bytes, D_f16 [M, n_sb], u8 [M, n_sb, 4])`.
    """
    spec = CODEC_SPECS[codec]
    if codec == "e8p12" and pk_u8.ndim == 3 and pk_u8.shape[2] == 2 and pk_u8.shape[1] % 32 == 0:
        pk_u8 = pk_u8.contiguous().reshape(pk_u8.shape[0], pk_u8.shape[1] // 32, 64)
    M, n_sb, pb = pk_u8.shape
    assert pb == spec["pb"], f"Expected pb={spec['pb']} for {codec}, got {pb}"
    if codec == "e8p12":
        _, D_f16, u8 = quantize_e8p_strata_subscales_f32(inv_eff)
    else:
        _, _, sc_i8 = build_qtip_gauss_lut_i8()
        _, D_f16, u8 = quantize_qtip_strata_subscales_f32(inv_eff, sc_i8)

    d_np = D_f16.cpu().numpy().astype(np.float16)
    d_b = np.ascontiguousarray(d_np).view(np.uint8).reshape(M, n_sb, 2)
    u_b = u8.cpu().numpy().astype(np.uint8).reshape(M, n_sb, 4)
    p_b = pk_u8.cpu().numpy().astype(np.uint8).reshape(M, n_sb, pb)
    out = np.empty((M, n_sb, 6 + pb), dtype=np.uint8)
    out[..., :2] = d_b
    out[..., 2:6] = u_b
    out[..., 6:] = p_b
    return out.tobytes(), D_f16, u8


def _verify_sb_roundtrip(
    codec: str,
    raw_bytes: bytes,
    Q_ref: torch.Tensor,
    M: int,
    N: int,
    device: torch.device,
) -> float:
    """Decode serialized `.strata v1.1` bytes back using exact header D_f16 * (u8/255) and verify parity."""
    spec = CODEC_SPECS[codec]
    n_sb = N // 256
    sbb = spec["sb_bytes"]
    pb = spec["pb"]
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(M, n_sb, sbb)
    D_f16 = np.ascontiguousarray(arr[..., :2]).view(np.float16).reshape(M, n_sb)
    u8 = arr[..., 2:6]
    pk = torch.from_numpy(np.ascontiguousarray(arr[..., 6:])).to(device=device)

    D_t = torch.from_numpy(D_f16).to(device=device, dtype=torch.float32)
    u_t = torch.from_numpy(np.ascontiguousarray(u8)).to(device=device, dtype=torch.float32)
    eff_i8 = (D_t.unsqueeze(-1) * (u_t / 255.0)).reshape(M, n_sb * 4)

    if codec == "e8p12":
        pk_dec = pk.contiguous().reshape(M, n_sb * 32, 2)
        dec = decode_e8p12_2bit_f32_hip(pk_dec, eff_i8, M, N)
    else:
        _, _, sc_i8 = build_qtip_gauss_lut_i8()
        dec = decode_qtip_f32_hip(pk, eff_i8 * float(sc_i8), M, N, bits=spec["bits"])
    max_diff = float((dec - Q_ref.to(device=device, dtype=torch.float32)).abs().max().item())
    if max_diff >= 1e-4:
        raise RuntimeError(f"Superblock roundtrip parity FAILED for {codec} ({M}x{N}): max_abs_diff={max_diff:.3e}")
    return max_diff


def _assemble_strata(
    trunk_path: Path,
    trunk_secs: Dict[int, StrataSectionEntry],
    trunk_man: dict,
    work_dir: Path,
    out_path: Path,
    codec: str,
    n_layers: int,
    n_experts: int,
    slab_bytes: int,
    dn_off: int,
) -> None:
    spec = CODEC_SPECS[codec]
    code_id = spec["code_id"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".strata.tmp")

    sections: Dict[int, StrataSectionEntry] = {}
    with open(tmp_path, "wb") as wf:
        wf.write(b"\x00" * PAGE_SIZE_16K)

        def pad_16k() -> int:
            pos = wf.tell()
            rem = pos % PAGE_SIZE_16K
            if rem:
                wf.write(b"\x00" * (PAGE_SIZE_16K - rem))
                pos = wf.tell()
            return pos

        # Section 1: Stream verbatim from trunk_path (64 MiB chunks)
        s1_off = pad_16k()
        s1_h = hashlib.sha256()
        s1_len = trunk_secs[1].byte_length
        with open(trunk_path, "rb") as rf:
            rf.seek(trunk_secs[1].file_offset)
            rem = s1_len
            while rem > 0:
                chunk = rf.read(min(rem, 64 * 1024 * 1024))
                if not chunk:
                    raise RuntimeError("Unexpected EOF reading trunk Section 1")
                wf.write(chunk)
                s1_h.update(chunk)
                rem -= len(chunk)
        sections[1] = StrataSectionEntry(s1_off, s1_len, s1_h.digest(), 1, 0)

        # Section 4: Stream per-layer expert slabs
        s4_off = pad_16k()
        s4_h = hashlib.sha256()
        s4_cursor = 0
        expert_entries: List[bytes] = []
        for il in range(n_layers):
            sl_path = work_dir / f"slabs_L{il:02d}.bin"
            meta_path = work_dir / f"slabs_L{il:02d}_meta.json"
            data = sl_path.read_bytes()
            if meta_path.exists():
                metas = json.loads(meta_path.read_text(encoding="utf-8"))
                expected_len = sum(int(m["body_bytes"]) for m in metas)
                if len(data) != expected_len:
                    raise RuntimeError(f"{sl_path} size mismatch: {len(data)} != {expected_len}")
                wf.write(data)
                s4_h.update(data)
                for m in metas:
                    bb = int(m["body_bytes"])
                    expert_entries.append(
                        StrataExpertEntry(
                            expert_id=int(m["eid"]),
                            gu_code_id=int(m["gu_code_id"]),
                            dn_code_id=int(m["dn_code_id"]),
                            cluster_id=0,
                            flags=0,
                            body_offset=s4_cursor,
                            body_bytes=bb,
                            dn_offset=int(m["dn_offset"]),
                        ).pack()
                    )
                    s4_cursor += bb
            else:
                expected_len = n_experts * slab_bytes
                if len(data) != expected_len:
                    raise RuntimeError(f"{sl_path} size mismatch: {len(data)} != {expected_len}")
                wf.write(data)
                s4_h.update(data)
                for eid in range(n_experts):
                    expert_entries.append(
                        StrataExpertEntry(
                            expert_id=eid,
                            gu_code_id=code_id,
                            dn_code_id=code_id,
                            cluster_id=0,
                            flags=0,
                            body_offset=s4_cursor,
                            body_bytes=slab_bytes,
                            dn_offset=dn_off,
                        ).pack()
                    )
                    s4_cursor += slab_bytes
        sections[4] = StrataSectionEntry(s4_off, s4_cursor, s4_h.digest(), 4, 0)

        # Section 3: Expert directory
        s3_blob = b"".join(expert_entries)
        s3_off = pad_16k()
        s3_h = hashlib.sha256(s3_blob)
        wf.write(s3_blob)
        sections[3] = StrataSectionEntry(s3_off, len(s3_blob), s3_h.digest(), 3, 0)

        # Section 0: Manifest (copy verbatim fields from trunk_man, update tier/model_name)
        man = dict(trunk_man)
        man["tier"] = spec["tier"]
        man["model_name"] = spec["name"]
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


@torch.no_grad()
def build(args: argparse.Namespace) -> None:
    t0_all = time.perf_counter()
    cap = enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    print(f"RAM guard: {cap} | codec={args.codec} | src={args.src}", flush=True)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.84, 0)
    gc.collect()
    torch.cuda.empty_cache()

    spec = CODEC_SPECS[args.codec]
    is_mix = args.codec == "mix_e8p12_qtip30"
    sbb = spec["sb_bytes"]
    trunk_secs, trunk_man = _read_strata_header_and_manifest(args.trunk_strata)
    _verify_trunk_rht_signs(args.trunk_strata, trunk_secs, trunk_man)
    print(f"Verified trunk RHT signs in {args.trunk_strata.name}", flush=True)

    cfg_dict = json.loads((args.src / "config.json").read_text(encoding="utf-8"))
    tc_dict = cfg_dict.get("text_config", cfg_dict)
    text_config = Qwen4MoeTextConfig.from_dict(tc_dict)
    text_config._attn_implementation = "sdpa"
    fp8_block_size = _detect_fp8_block_size(cfg_dict)
    n_layers = int(text_config.num_hidden_layers)
    E = int(text_config.num_experts)
    D = int(text_config.hidden_size)
    I_dim = int(text_config.moe_intermediate_size)
    sxd_bytes = np.ones(I_dim, dtype=np.float16).tobytes()
    if is_mix:
        dn_off = 0
        slab_bytes = 0
        print(
            f"Qwen4-35B-A3B: L={n_layers}, E={E}, D={D}, I={I_dim} | MIX E8P12+QTIP-3.0 | "
            f"expert budget={args.expert_budget_gib:.2f} GiB",
            flush=True,
        )
    else:
        gu_bytes_len = (2 * I_dim) * (D // 256) * sbb
        dn_bytes_len = D * (I_dim // 256) * sbb
        dn_off = len(sxd_bytes) + gu_bytes_len
        slab_bytes = _align_16k(dn_off + dn_bytes_len)
        print(
            f"Qwen4-35B-A3B: L={n_layers}, E={E}, D={D}, I={I_dim} | slab={slab_bytes} B (dn_off={dn_off}) | "
            f"40L experts={(n_layers * E * slab_bytes) / 1e9:.2f} GB",
            flush=True,
        )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.work_dir / "build_meta.json"
    req_budget_b = int(args.expert_budget_gib * (1024 ** 3)) if is_mix else 0
    expected_meta = {
        "codec": args.codec,
        "code_id": spec["code_id"],
        "slab_bytes": int(slab_bytes),
        "dn_off": int(dn_off),
        "cd_sweeps": int(args.cd_sweeps),
        "calib_seqs": int(args.calib_seqs),
        "calib_len": int(args.calib_len),
    }
    if is_mix:
        expected_meta["expert_budget_bytes"] = req_budget_b

    def _validate_slab_file(il: int, sp: Path) -> None:
        sz = sp.stat().st_size
        if is_mix:
            mp = args.work_dir / f"slabs_L{il:02d}_meta.json"
            if not mp.exists():
                raise RuntimeError(f"Mixed-mode slab {sp} is missing companion metadata {mp.name}.")
            meta_l = json.loads(mp.read_text(encoding="utf-8"))
            if not isinstance(meta_l, list) or len(meta_l) != E:
                raise RuntimeError(f"Mixed-mode metadata {mp.name} has {len(meta_l) if isinstance(meta_l, list) else 'invalid'} entries (expected {E}).")
            exp_sz = sum(int(m["body_bytes"]) for m in meta_l)
            if exp_sz <= 0 or sz != exp_sz:
                raise RuntimeError(f"Corrupt or mismatched mixed-mode slab {sp}: {sz} B != expected {exp_sz} B from {mp.name}")
        elif sz != E * slab_bytes:
            raise RuntimeError(f"Corrupt or mismatched slab {sp}: {sz} B != expected {E * slab_bytes} B")

    existing_slabs = sorted(args.work_dir.glob("slabs_L*.bin"))
    if meta_path.exists():
        saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for k, v in expected_meta.items():
            if saved_meta.get(k) != v:
                raise RuntimeError(
                    f"Work directory {args.work_dir} metadata mismatch on '{k}': "
                    f"saved={saved_meta.get(k)!r} vs requested={v!r}. Use a separate --work-dir."
                )
    elif existing_slabs:
        for sp in existing_slabs:
            stem = sp.stem  # slabs_L00
            try:
                il_sp = int(stem.split("_L", 1)[1])
            except (IndexError, ValueError):
                raise RuntimeError(f"Unrecognized slab filename {sp.name} in {args.work_dir}")
            _validate_slab_file(il_sp, sp)
    else:
        meta_tmp = meta_path.with_suffix(".json.tmp")
        meta_tmp.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
        meta_tmp.replace(meta_path)

    # Precompute RHT & RoPE
    Q_2048 = make_rht_matrix(D, seed=DEFAULT_RHT_SEEDS[D], device=device, dtype=torch.float32)
    Q_512 = make_rht_matrix(I_dim, seed=DEFAULT_RHT_SEEDS[I_dim], device=device, dtype=torch.float32)
    rotary = Qwen4MoeTextRotaryEmbedding(config=text_config).to(device)
    pos_ids = torch.arange(args.calib_len, device=device).view(1, 1, -1).expand(3, 1, -1)
    cos_g, sin_g = rotary(torch.empty((1, args.calib_len, D), device=device, dtype=torch.bfloat16), pos_ids)
    del rotary

    # Check resume point (only the latest h_cur_after_L{il}.pt is kept on disk)
    start_layer = 0
    for il in range(n_layers):
        sl_p = args.work_dir / f"slabs_L{il:02d}.bin"
        if sl_p.exists():
            _validate_slab_file(il, sl_p)
            start_layer = il + 1
        else:
            break
    if start_layer > 0 and not (args.work_dir / f"h_cur_after_L{start_layer - 1:02d}.pt").exists():
        # Fall back to the highest layer that still has h_cur_after_L*.pt
        avail = [il for il in range(start_layer) if (args.work_dir / f"h_cur_after_L{il:02d}.pt").exists()]
        start_layer = (max(avail) + 1) if avail else 0

    if args.verify_layer0_only and start_layer >= 1:
        m0 = json.loads((args.work_dir / "L00_metrics.json").read_text(encoding="utf-8"))
        print(f"Layer 0 already built & verified: {json.dumps(m0)}", flush=True)
        return

    if start_layer == 0:
        tokenizer = AutoTokenizer.from_pretrained(str(args.src), trust_remote_code=False)
        try:
            calib_ids = build_diverse_calib_ids(tokenizer, n_seqs=args.calib_seqs, seq_len=args.calib_len)
            calib_src = "diverse_wt_train"
        except Exception as exc:
            print(f"WARN: build_diverse_calib_ids failed ({exc}), falling back to build_calib_token_ids", flush=True)
            calib_ids = build_calib_token_ids(tokenizer, n_seqs=args.calib_seqs, seq_len=args.calib_len)
            calib_src = "fallback_calib"
        with SafetensorsShardReader(args.src) as reader:
            emb_bf = reader.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
            h_in = F.embedding(calib_ids, emb_bf)
            H_cur = h_in.repeat(1, 1, text_config.hc_count).contiguous()
            reader.close()
        del emb_bf, h_in
        gc.collect()
        print(f"Calibration ready: {calib_src} shape={tuple(calib_ids.shape)}", flush=True)
        torch.save(calib_ids, args.work_dir / "calib_ids.pt")
    else:
        calib_ids = torch.load(args.work_dir / "calib_ids.pt", map_location="cpu")
        H_cur = torch.load(args.work_dir / f"h_cur_after_L{start_layer - 1:02d}.pt", map_location="cpu")
        print(f"Resuming from layer {start_layer}/{n_layers} (H_cur={tuple(H_cur.shape)})", flush=True)

    eye_I = torch.eye(I_dim, device=device, dtype=torch.float32)

    # Pass 0 (mix_e8p12_qtip30 only): 40-layer Hessian sensitivity scan -> exact MCKP knapsack plan
    knapsack_plan = None
    if is_mix:
        plan_path = args.work_dir / "knapsack_plan.json"
        if plan_path.exists():
            knapsack_data = json.loads(plan_path.read_text(encoding="utf-8"))
            saved_budget_b = int(knapsack_data.get("budget_bytes", -1))
            if saved_budget_b != req_budget_b:
                if existing_slabs or start_layer > 0:
                    raise RuntimeError(
                        f"Cached {plan_path.name} budget_bytes={saved_budget_b} != requested {req_budget_b} "
                        f"with existing slabs in {args.work_dir}. Use a separate --work-dir."
                    )
                print(
                    f"WARN: Cached {plan_path.name} budget_bytes={saved_budget_b} != requested {req_budget_b}; "
                    f"recomputing plan (no slabs exist yet).",
                    flush=True,
                )
                knapsack_plan = None
            else:
                knapsack_plan = knapsack_data["plan"]
                print(f"Loaded cached knapsack plan from {plan_path.name}: {knapsack_data['counts_global']} ({knapsack_data['used_gb']:.3f} GB)", flush=True)
        if knapsack_plan is None:
            print("\n=== Pass 0: 40-Layer Hessian Sensitivity Scan (E8P12 + QTIP-3.0 MCKP) ===", flush=True)
            t_p0 = time.perf_counter()
            H_scan = H_cur.clone()
            costs_all = np.zeros((n_layers * E, 4), dtype=np.float64)
            errs_all = np.zeros((n_layers * E, 4), dtype=np.float64)
            layer_ids_all = np.zeros(n_layers * E, dtype=np.int32)
            # Exact aligned `.strata v1.1` slab byte costs for (e8p12=70B/sb, qtip30=102B/sb)
            gu_e8 = (2 * I_dim) * (D // 256) * 70
            gu_q3 = (2 * I_dim) * (D // 256) * 102
            dn_e8 = D * (I_dim // 256) * 70
            dn_q3 = D * (I_dim // 256) * 102
            c4 = (
                _align_16k(len(sxd_bytes) + gu_e8 + dn_e8),
                _align_16k(len(sxd_bytes) + gu_e8 + dn_q3),
                _align_16k(len(sxd_bytes) + gu_q3 + dn_e8),
                _align_16k(len(sxd_bytes) + gu_q3 + dn_q3),
            )
            # Measured normalized MSE factors from T-008/T-009 (E8P12 w_rel=9.89%, QTIP-3.0 w_rel=5.08%)
            mse_e8 = 0.00978
            mse_q3 = 0.00258
            with SafetensorsShardReader(args.src) as scan_reader:
                for sl_idx in range(n_layers):
                    ts0 = time.perf_counter()
                    layer_s, _ = load_source_layer_to_gpu(scan_reader, text_config, sl_idx, device, fp8_block_size, args.src)
                    scan_reader.close()
                    H_mg = torch.zeros((D, D), device=device, dtype=torch.float32)
                    H_sgu: Dict[int, torch.Tensor] = {}
                    H_sdn: Dict[int, torch.Tensor] = {}
                    s_cnts = torch.zeros(E, dtype=torch.long)

                    def _scan_exp(hidden_states, top_k_index, top_k_weights):
                        x2 = hidden_states.detach().float()
                        H_mg.addmm_(x2.T, x2)
                        final_out = torch.zeros_like(hidden_states)
                        mask = F.one_hot(top_k_index, num_classes=E + 1).permute(2, 1, 0)
                        hits = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
                        for e_t in hits:
                            ei = int(e_t[0].item())
                            if ei == E:
                                continue
                            tk_pos, tok_idx = torch.where(mask[ei])
                            s_cnts[ei] += tok_idx.numel()
                            cf = x2[tok_idx]
                            H_sgu[ei] = (cf.T @ cf) if ei not in H_sgu else H_sgu[ei].addmm_(cf.T, cf)
                            gu = F.linear(hidden_states[tok_idx], layer_s.mlp.experts.gate_up_proj[ei])
                            g, u = gu.chunk(2, dim=-1)
                            act = F.silu(g) * u
                            af = act.detach().float()
                            H_sdn[ei] = (af.T @ af) if ei not in H_sdn else H_sdn[ei].addmm_(af.T, af)
                            dn = F.linear(act, layer_s.mlp.experts.down_proj[ei]) * top_k_weights[tok_idx, tk_pos, None].to(act.dtype)
                            final_out.index_add_(0, tok_idx, dn.to(final_out.dtype))
                        return final_out

                    layer_s.mlp.experts.forward = _scan_exp
                    next_s = []
                    for i in range(0, calib_ids.size(0), args.batch_size):
                        hb = H_scan[i : i + args.batch_size].to(device, dtype=torch.bfloat16)
                        idb = calib_ids[i : i + args.batch_size].to(device)
                        pe = (cos_g.expand(hb.size(0), -1, -1), sin_g.expand(hb.size(0), -1, -1))
                        out_h = layer_s(hb, position_embeddings=pe, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=idb)
                        next_s.append(out_h.cpu())
                        del hb, idb, pe, out_h
                    H_scan = torch.cat(next_s, dim=0)
                    del next_s

                    H_fb = H_mg * (1.0 / max(1.0, float(H_mg.diag().mean().item())))
                    e_gu_l = np.zeros(E, dtype=np.float64)
                    e_dn_l = np.zeros(E, dtype=np.float64)
                    for ei in range(E):
                        cnt = int(s_cnts[ei].item())
                        if cnt >= 32 and ei in H_sgu:
                            H_gu = H_sgu[ei] + 0.05 * H_mg
                        elif ei in H_sgu:
                            H_gu = H_sgu[ei] + H_fb * max(1.0, float(H_sgu[ei].diag().mean().item()) * 0.25)
                        else:
                            H_gu = H_fb
                        if cnt >= 32 and ei in H_sdn:
                            H_dn = H_sdn[ei]
                        elif ei in H_sdn:
                            dm = float(H_sdn[ei].diag().mean().item())
                            H_dn = H_sdn[ei] + eye_I * max(1e-3, dm * 0.25)
                        else:
                            H_dn = eye_I
                        w_gu = layer_s.mlp.experts.gate_up_proj[ei].float()
                        w_dn = layer_s.mlp.experts.down_proj[ei].float()
                        e_gu_l[ei] = max(0.0, float((w_gu @ H_gu * w_gu).sum().item()))
                        e_dn_l[ei] = max(0.0, float((w_dn @ H_dn * w_dn).sum().item()))

                    norm_den = max(1e-12, float(e_gu_l.sum() + e_dn_l.sum()))
                    e_gu_n = e_gu_l / norm_den
                    e_dn_n = e_dn_l / norm_den
                    for ei in range(E):
                        idx_g = sl_idx * E + ei
                        layer_ids_all[idx_g] = sl_idx
                        costs_all[idx_g] = c4
                        errs_all[idx_g] = (
                            mse_e8 * e_gu_n[ei] + mse_e8 * e_dn_n[ei],
                            mse_e8 * e_gu_n[ei] + mse_q3 * e_dn_n[ei],
                            mse_q3 * e_gu_n[ei] + mse_e8 * e_dn_n[ei],
                            mse_q3 * e_gu_n[ei] + mse_q3 * e_dn_n[ei],
                        )
                    if layer_s.ple is not None and hasattr(layer_s.ple.ple_embedding, "close"):
                        layer_s.ple.ple_embedding.close()
                    del layer_s, H_mg, H_sgu, H_sdn, H_fb
                    gc.collect()
                    torch.cuda.empty_cache()
                    if sl_idx % 8 == 0 or sl_idx == n_layers - 1:
                        print(f"  [Scan L{sl_idx:02d}/39] {time.perf_counter() - ts0:.1f}s | seen={int((s_cnts > 0).sum().item())}/256", flush=True)
            del H_scan
            gc.collect()

            np.savez(args.work_dir / "scan_energies.npz", costs=costs_all, errs=errs_all, layer_ids=layer_ids_all, c4=np.array(c4, dtype=np.int64))
            budget_b = req_budget_b
            sol = solve_projection_mckp(costs_all, errs_all, budget_b, layer_ids=layer_ids_all)
            chosen = sol["chosen_cfg"].reshape(n_layers, E)
            cfg_pair = [("e8p12", "e8p12"), ("e8p12", "qtip30"), ("qtip30", "e8p12"), ("qtip30", "qtip30")]
            knapsack_plan = [[list(cfg_pair[int(chosen[l, e])]) for e in range(E)] for l in range(n_layers)]
            used_b = int(sol["used_bytes"])
            knapsack_data = {
                "budget_bytes": budget_b,
                "used_bytes": used_b,
                "used_gb": round(used_b / 1e9, 3),
                "used_gib": round(used_b / (1024 ** 3), 3),
                "counts_global": sol["config_counts"],
                "per_layer_counts": sol["per_layer_counts"],
                "scan_min": round((time.perf_counter() - t_p0) / 60.0, 2),
                "slab_costs": list(c4),
                "plan": knapsack_plan,
            }
            plan_tmp = plan_path.with_suffix(".json.tmp")
            plan_tmp.write_text(json.dumps(knapsack_data), encoding="utf-8")
            plan_tmp.replace(plan_path)
            print(
                f"=== Pass 0 DONE in {knapsack_data['scan_min']:.1f}m | counts={sol['config_counts']} | "
                f"experts={knapsack_data['used_gb']:.3f} GB ({knapsack_data['used_gib']:.3f} GiB) ===",
                flush=True,
            )

    layer_limit = 1 if args.verify_layer0_only else n_layers
    layer_metrics: List[dict] = []
    for il in range(start_layer):
        mp = args.work_dir / f"L{il:02d}_metrics.json"
        if mp.exists():
            layer_metrics.append(json.loads(mp.read_text(encoding="utf-8")))

    # Optional isolated GPU 1 worker subprocess (zero P2P, strictly Windows WDDM-safe, AMD + NVIDIA)
    worker_proc = None
    if not args.verify_layer0_only and args.worker_gpu >= 0:
        from .odc_hw_backend import detect_hardware
        hw_w = detect_hardware()
        w_env = os.environ.copy()
        if hw_w.vendor == "amd_rocm":
            w_env["HIP_VISIBLE_DEVICES"] = str(args.worker_gpu)
            w_env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
            use_worker = True
        elif hw_w.vendor == "nvidia_cuda":
            w_env["CUDA_VISIBLE_DEVICES"] = str(args.worker_gpu)
            use_worker = True
        else:
            print(
                f"WARN: --worker-gpu {args.worker_gpu} requires AMD ROCm or NVIDIA CUDA "
                f"(detected {hw_w.vendor}); running single-device instead.",
                flush=True,
            )
            use_worker = False
        if use_worker:
            worker_proc = subprocess.Popen(
                [sys.executable, "-m", "octaquanta.qtip_gpu_worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=sys.stderr,
                text=True,
                env=w_env,
            )
            assert worker_proc.stdout is not None
            ready_ln = worker_proc.stdout.readline().strip()
            if ready_ln != "READY":
                worker_proc.kill()
                raise RuntimeError(f"GPU {args.worker_gpu} worker failed to start: got {ready_ln!r}")
            print(f"Dual-GPU active ({hw_w.vendor}): parent=GPU 0 (experts 0..{E//2 - 1}), worker=GPU {args.worker_gpu} (experts {E//2}..{E-1})", flush=True)

    try:
      with SafetensorsShardReader(args.src) as reader:
        for l_idx in range(start_layer, layer_limit):
            tl0 = time.perf_counter()
            layer, _ = load_source_layer_to_gpu(reader, text_config, l_idx, device, fp8_block_size, args.src)
            reader.close()

            orig_exp_fwd = layer.mlp.experts.forward
            H_mlp_global = torch.zeros((D, D), device=device, dtype=torch.float32)
            H_exp_gu: Dict[int, torch.Tensor] = {}
            H_exp_dn: Dict[int, torch.Tensor] = {}
            exp_counts = torch.zeros(E, dtype=torch.long)
            x_mlp_chunks: List[torch.Tensor] = []
            topk_chunks: List[torch.Tensor] = []

            def _capture_exp(hidden_states, top_k_index, top_k_weights):
                x2 = hidden_states.detach().float()
                H_mlp_global.addmm_(x2.T, x2)
                if worker_proc is not None:
                    x_mlp_chunks.append(hidden_states.detach().to(torch.bfloat16).cpu())
                    topk_chunks.append(top_k_index.detach().to(torch.int16).cpu())
                final_out = torch.zeros_like(hidden_states)
                mask = F.one_hot(top_k_index, num_classes=E + 1).permute(2, 1, 0)
                hits = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
                for e_t in hits:
                    ei = int(e_t[0].item())
                    if ei == E:
                        continue
                    tk_pos, tok_idx = torch.where(mask[ei])
                    exp_counts[ei] += tok_idx.numel()
                    cur_f = x2[tok_idx]
                    H_exp_gu[ei] = (cur_f.T @ cur_f) if ei not in H_exp_gu else H_exp_gu[ei].addmm_(cur_f.T, cur_f)
                    gu = F.linear(hidden_states[tok_idx], layer.mlp.experts.gate_up_proj[ei])
                    g, u = gu.chunk(2, dim=-1)
                    act = F.silu(g) * u
                    af = act.detach().float()
                    H_exp_dn[ei] = (af.T @ af) if ei not in H_exp_dn else H_exp_dn[ei].addmm_(af.T, af)
                    dn = F.linear(act, layer.mlp.experts.down_proj[ei]) * top_k_weights[tok_idx, tk_pos, None].to(act.dtype)
                    final_out.index_add_(0, tok_idx, dn.to(final_out.dtype))
                return final_out

            # Pass 1: Gather per-expert Hessians
            layer.mlp.experts.forward = _capture_exp
            for i in range(0, calib_ids.size(0), args.batch_size):
                hb = H_cur[i : i + args.batch_size].to(device, dtype=torch.bfloat16)
                idb = calib_ids[i : i + args.batch_size].to(device)
                pe = (cos_g.expand(hb.size(0), -1, -1), sin_g.expand(hb.size(0), -1, -1))
                out_h = layer(hb, position_embeddings=pe, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=idb)
                if not torch.isfinite(out_h).all():
                    raise RuntimeError(f"Non-finite activation in Pass 1 at layer {l_idx}")
                del hb, idb, pe, out_h

            # Dispatch second half (experts e_split..E-1) to GPU 1 worker in parallel!
            e_split = (E // 2) if worker_proc is not None else E
            job_pt = args.work_dir / f"_job_gpu1_L{l_idx:02d}.pt"
            sl_gpu1 = args.work_dir / f"_slabs_gpu1_L{l_idx:02d}.bin"
            hat_gpu1 = args.work_dir / f"_hat_gpu1_L{l_idx:02d}.pt"
            if worker_proc is not None:
                job_dict = {
                    "codec": args.codec,
                    "cd_sweeps": args.cd_sweeps,
                    "e_start": e_split,
                    "e_end": E,
                    "D": D,
                    "I_dim": I_dim,
                    "slab_bytes": slab_bytes,
                    "dn_off": dn_off,
                    "x_mlp": torch.cat(x_mlp_chunks, dim=0),
                    "top_k_idx": torch.cat(topk_chunks, dim=0),
                    "H_mlp_global": H_mlp_global.cpu(),
                    "gate_up_proj": layer.mlp.experts.gate_up_proj[e_split:E].detach().to(torch.bfloat16).cpu(),
                    "down_proj": layer.mlp.experts.down_proj[e_split:E].detach().to(torch.bfloat16).cpu(),
                }
                if is_mix and knapsack_plan is not None:
                    job_dict["gu_codecs"] = [knapsack_plan[l_idx][ei][0] for ei in range(e_split, E)]
                    job_dict["dn_codecs"] = [knapsack_plan[l_idx][ei][1] for ei in range(e_split, E)]
                torch.save(job_dict, job_pt)
                x_mlp_chunks.clear()
                topk_chunks.clear()
                assert worker_proc.stdin is not None
                worker_proc.stdin.write(f"PACK\t{job_pt}\t{sl_gpu1}\t{hat_gpu1}\n")
                worker_proc.stdin.flush()

            # Quantize experts 0..e_split-1 on GPU 0 and serialize exact `.strata v1.1` slabs
            H_gu_fb = H_mlp_global * (1.0 / max(1.0, float(H_mlp_global.diag().mean().item())))
            sl_tmp = args.work_dir / f"slabs_L{l_idx:02d}.bin.tmp"
            meta_layer: List[dict] = []
            rel_errs: List[float] = []
            w_err_num = 0.0
            w_err_den = 0.0
            rt_checked = None
            rt_checked_codecs: set = set()

            with open(sl_tmp, "wb") as sf:
                for ei in range(e_split):
                    cnt = int(exp_counts[ei].item())
                    if cnt >= 32 and ei in H_exp_gu:
                        H_gu = H_exp_gu[ei] + 0.05 * H_mlp_global
                    elif ei in H_exp_gu:
                        H_gu = H_exp_gu[ei] + H_gu_fb * max(1.0, float(H_exp_gu[ei].diag().mean().item()) * 0.25)
                    else:
                        H_gu = H_gu_fb

                    if cnt >= 32 and ei in H_exp_dn:
                        H_dn = H_exp_dn[ei]
                    elif ei in H_exp_dn:
                        dm = float(H_exp_dn[ei].diag().mean().item())
                        H_dn = H_exp_dn[ei] + eye_I * max(1e-3, dm * 0.25)
                    else:
                        H_dn = eye_I

                    H_gu_rot, U_gu = _prep_hessian_rot(Q_2048 @ H_gu @ Q_2048.T, damp_rel=0.01)
                    H_dn_rot, U_dn = _prep_hessian_rot(Q_512 @ H_dn @ Q_512.T, damp_rel=0.01)

                    w_g = layer.mlp.experts.gate_up_proj[ei, :I_dim].float()
                    w_u = layer.mlp.experts.gate_up_proj[ei, I_dim:].float()
                    w_d = layer.mlp.experts.down_proj[ei].float()

                    w_gu_orig = torch.cat([w_g, w_u], dim=0)
                    w_gu_rot = torch.cat([Q_512 @ w_g @ Q_2048.T, Q_512 @ w_u @ Q_2048.T], dim=0)
                    w_dn_rot = Q_2048 @ w_d @ Q_512.T

                    gu_c = knapsack_plan[l_idx][ei][0] if (is_mix and knapsack_plan is not None) else args.codec
                    dn_c = knapsack_plan[l_idx][ei][1] if (is_mix and knapsack_plan is not None) else args.codec
                    gu_spec = CODEC_SPECS[gu_c]
                    dn_spec = CODEC_SPECS[dn_c]

                    if gu_c == "e8p12":
                        Q_gu_rot, pk_gu, inv_gu = pack_e8p12_2bit_opt_hip(
                            w_gu_rot, U_gu, H_gu_rot, group_size=64, cd_sweeps=args.cd_sweeps, scale_format="strata_u8"
                        )
                    else:
                        Q_gu_rot, pk_gu, inv_gu = pack_qtip_opt_hip(
                            w_gu_rot, U_gu, H_gu_rot, bits=gu_spec["bits"], group_size=64, cd_sweeps=args.cd_sweeps, scale_format="strata_u8"
                        )
                    if dn_c == "e8p12":
                        Q_dn_rot, pk_dn, inv_dn = pack_e8p12_2bit_opt_hip(
                            w_dn_rot, U_dn, H_dn_rot, group_size=64, cd_sweeps=args.cd_sweeps, scale_format="strata_u8"
                        )
                    else:
                        Q_dn_rot, pk_dn, inv_dn = pack_qtip_opt_hip(
                            w_dn_rot, U_dn, H_dn_rot, bits=dn_spec["bits"], group_size=64, cd_sweeps=args.cd_sweeps, scale_format="strata_u8"
                        )

                    gu_bytes, _, _ = _pack_strata_sb_bytes(pk_gu, inv_gu, gu_c)
                    dn_bytes, _, _ = _pack_strata_sb_bytes(pk_dn, inv_dn, dn_c)

                    if l_idx == 0:
                        if gu_c not in rt_checked_codecs:
                            rt_gu = _verify_sb_roundtrip(gu_c, gu_bytes, Q_gu_rot, 2 * I_dim, D, device)
                            rt_checked = max(rt_checked or 0.0, rt_gu)
                            rt_checked_codecs.add(gu_c)
                            print(f"[ROUNDTRIP CHECK L0 E{ei} GU] {gu_c}: max_abs_diff={rt_gu:.3e} (PASS)", flush=True)
                        if dn_c not in rt_checked_codecs:
                            rt_dn = _verify_sb_roundtrip(dn_c, dn_bytes, Q_dn_rot, D, I_dim, device)
                            rt_checked = max(rt_checked or 0.0, rt_dn)
                            rt_checked_codecs.add(dn_c)
                            print(f"[ROUNDTRIP CHECK L0 E{ei} DN] {dn_c}: max_abs_diff={rt_dn:.3e} (PASS)", flush=True)

                    dn_off_e = len(sxd_bytes) + len(gu_bytes)
                    slab_bytes_e = _align_16k(dn_off_e + len(dn_bytes))
                    pad_len = slab_bytes_e - (dn_off_e + len(dn_bytes))
                    sf.write(sxd_bytes)
                    sf.write(gu_bytes)
                    sf.write(dn_bytes)
                    if pad_len > 0:
                        sf.write(b"\x00" * pad_len)
                    if is_mix:
                        meta_layer.append({
                            "eid": ei,
                            "gu_code_id": gu_spec["code_id"],
                            "dn_code_id": dn_spec["code_id"],
                            "body_bytes": slab_bytes_e,
                            "dn_offset": dn_off_e,
                        })

                    # Un-rotate for error measurement & closed-loop state propagation
                    w_g_hat = (Q_512.T @ Q_gu_rot[:I_dim]) @ Q_2048
                    w_u_hat = (Q_512.T @ Q_gu_rot[I_dim:]) @ Q_2048
                    w_d_hat = (Q_2048.T @ Q_dn_rot) @ Q_512

                    wt = float(max(1, cnt))
                    for orig_m, hat_m, H_m in ((w_g, w_g_hat, H_gu), (w_u, w_u_hat, H_gu), (w_d, w_d_hat, H_dn)):
                        dW = hat_m - orig_m
                        e_sq = float((dW @ H_m * dW).sum().item())
                        y_sq = float((orig_m @ H_m * orig_m).sum().item())
                        rel_errs.append(math.sqrt(max(0.0, e_sq) / max(1e-12, y_sq)))
                        w_err_num += wt * max(0.0, e_sq)
                        w_err_den += wt * max(1e-12, y_sq)

                    layer.mlp.experts.gate_up_proj[ei, :I_dim].copy_(w_g_hat.to(torch.bfloat16))
                    layer.mlp.experts.gate_up_proj[ei, I_dim:].copy_(w_u_hat.to(torch.bfloat16))
                    layer.mlp.experts.down_proj[ei].copy_(w_d_hat.to(torch.bfloat16))

                    del H_gu_rot, H_dn_rot, U_gu, U_dn, w_g, w_u, w_d, w_gu_orig, w_gu_rot, w_dn_rot
                    del Q_gu_rot, pk_gu, inv_gu, Q_dn_rot, pk_dn, inv_dn, w_g_hat, w_u_hat, w_d_hat

                # Merge GPU 1 worker's second half into slabs_L{l_idx:02d}.bin
                if worker_proc is not None:
                    assert worker_proc.stdout is not None
                    rep_ln = worker_proc.stdout.readline().strip()
                    if rep_ln != "DONE":
                        raise RuntimeError(f"GPU {args.worker_gpu} worker error at L{l_idx:02d}: {rep_ln!r}")
                    sf.write(sl_gpu1.read_bytes())
                    hat_d = torch.load(hat_gpu1, map_location="cpu")
                    layer.mlp.experts.gate_up_proj[e_split:E].copy_(hat_d["gate_up_hat"].to(device=device, dtype=torch.bfloat16))
                    layer.mlp.experts.down_proj[e_split:E].copy_(hat_d["down_hat"].to(device=device, dtype=torch.bfloat16))
                    rel_errs.extend(hat_d["rel_errs"])
                    w_err_num += float(hat_d["w_err_num"])
                    w_err_den += float(hat_d["w_err_den"])
                    if is_mix and "meta" in hat_d:
                        meta_layer.extend(hat_d["meta"])
                    del hat_d
                    for tp in (job_pt, sl_gpu1, hat_gpu1):
                        if tp.exists():
                            tp.unlink()

            if is_mix:
                meta_tmp = args.work_dir / f"slabs_L{l_idx:02d}_meta.json.tmp"
                meta_tmp.write_text(json.dumps(meta_layer), encoding="utf-8")
                meta_tmp.replace(args.work_dir / f"slabs_L{l_idx:02d}_meta.json")
            sl_tmp.replace(args.work_dir / f"slabs_L{l_idx:02d}.bin")

            # Pass 2: Closed-loop quantized state propagation to next layer
            layer.mlp.experts.forward = orig_exp_fwd
            next_chunks = []
            for i in range(0, calib_ids.size(0), args.batch_size):
                hb = H_cur[i : i + args.batch_size].to(device, dtype=torch.bfloat16)
                idb = calib_ids[i : i + args.batch_size].to(device)
                pe = (cos_g.expand(hb.size(0), -1, -1), sin_g.expand(hb.size(0), -1, -1))
                out_h = layer(hb, position_embeddings=pe, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=idb)
                if not torch.isfinite(out_h).all():
                    raise RuntimeError(f"Non-finite activation in Pass 2 (closed-loop) at layer {l_idx}")
                next_chunks.append(out_h.cpu())
                del hb, idb, pe, out_h
            H_cur = torch.cat(next_chunks, dim=0)
            del next_chunks

            h_path = args.work_dir / f"h_cur_after_L{l_idx:02d}.pt"
            h_tmp = h_path.with_suffix(".pt.tmp")
            torch.save(H_cur, h_tmp)
            h_tmp.replace(h_path)
            if l_idx > 0:
                prev_h = args.work_dir / f"h_cur_after_L{l_idx - 1:02d}.pt"
                if prev_h.exists():
                    prev_h.unlink()

            mean_rel = 100.0 * sum(rel_errs) / max(1, len(rel_errs))
            w_rel = 100.0 * math.sqrt(w_err_num / max(1e-12, w_err_den))
            seen = int((exp_counts > 0).sum().item())
            sec = time.perf_counter() - tl0
            ram = get_ram_usage_gb()
            rec = {
                "layer": l_idx,
                "codec": args.codec,
                "w_rel_pct": round(w_rel, 3),
                "mean_rel_pct": round(mean_rel, 3),
                "seen_experts": seen,
                "sec": round(sec, 1),
                "ram_priv_gb": ram["proc_private_gb"],
                "roundtrip_max_diff": rt_checked,
            }
            (args.work_dir / f"L{l_idx:02d}_metrics.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
            layer_metrics.append(rec)
            print(
                f"[L{l_idx:02d}/39 {args.codec}] w_rel={w_rel:.3f}% | mean_rel={mean_rel:.3f}% | "
                f"seen={seen}/256 | RAM={ram['proc_private_gb']:.1f}G | {sec:.1f}s",
                flush=True,
            )

            if layer.ple is not None and hasattr(layer.ple.ple_embedding, "close"):
                layer.ple.ple_embedding.close()
            del layer, H_mlp_global, H_exp_gu, H_exp_dn, H_gu_fb
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        if worker_proc is not None:
            try:
                if worker_proc.stdin and worker_proc.poll() is None:
                    worker_proc.stdin.write("QUIT\n")
                    worker_proc.stdin.flush()
                worker_proc.wait(timeout=10)
            except Exception:
                worker_proc.kill()

    if args.verify_layer0_only:
        eta_min = (layer_metrics[0]["sec"] * n_layers) / 60.0
        print(f"Layer 0 verify DONE. Estimated 40-layer time: {eta_min:.1f} min", flush=True)
        return

    print(f"\nAssembling {args.out} ...", flush=True)
    _assemble_strata(
        args.trunk_strata, trunk_secs, trunk_man, args.work_dir, args.out,
        args.codec, n_layers, E, slab_bytes, dn_off,
    )
    mean_w = sum(m["w_rel_pct"] for m in layer_metrics) / len(layer_metrics)
    mean_m = sum(m["mean_rel_pct"] for m in layer_metrics) / len(layer_metrics)
    summary = {
        "codec": args.codec,
        "code_id": spec["code_id"],
        "out": str(args.out),
        "size_gb": round(args.out.stat().st_size / 1e9, 3),
        "size_gib": round(args.out.stat().st_size / (1024 ** 3), 3),
        "n_layers": n_layers,
        "n_experts": E,
        "slab_bytes": slab_bytes,
        "dn_off": dn_off,
        "mean_w_rel_pct": round(mean_w, 3),
        "mean_rel_pct": round(mean_m, 3),
        "total_min": round((time.perf_counter() - t0_all) / 60.0, 2),
        "layers": layer_metrics,
    }
    (args.work_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"=== COMPLETE {args.out.name}: {summary['size_gb']:.3f} GB | "
        f"40L mean w_rel={mean_w:.3f}% | mean_rel={mean_m:.3f}% | {summary['total_min']:.1f} min ===",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--trunk-strata", type=Path, default=DEFAULT_TRUNK_STRATA)
    ap.add_argument("--codec", choices=["qtip25", "qtip30", "e8p12", "mix_e8p12_qtip30"], default="qtip25")
    ap.add_argument("--expert-budget-gib", type=float, default=10.00, help="Expert slab budget in GiB for mix_e8p12_qtip30")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--calib-seqs", type=int, default=64)
    ap.add_argument("--calib-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--cd-sweeps", type=int, default=2)
    ap.add_argument("--worker-gpu", type=int, default=-1, help="Physical GPU id for isolated parallel worker (e.g. 1)")
    ap.add_argument("--verify-layer0-only", action="store_true")
    args = ap.parse_args()
    build(args)


if __name__ == "__main__":
    main()
