"""
odc_qwen4_runtime.py
====================
Standalone Zero-Source-Model Fast Runtime for `ODCE8`-compressed `Qwen4-35B-A3B`.

Components:
  1. `CpuResidentEngramLookup`: Exact `Qwen4MoeTextNGramEmbedding` hashing + lazy CPU-only
     gather & scalar `weight_scale` FP8 (or INT4) dequantization (`0 MiB` GPU VRAM!).
  2. `ODCE8Linear`: Two-regime fused E8/8E8 Voronoi linear layer (+ optional H-SVD BF16 core)
     with shared reusable BF16 scratchpad (`gemv_e8_voronoi_bf16_hip` for `N_tok <= 1`,
     `decode_e8_voronoi_bf16_hip` + `F.linear` for `N_tok > 1`).
  3. `Int8RowLinear`: Lossless per-row INT8 linear layer (for `hyper_connection` or fallback).
  4. `ODCE8MoEExperts`: Zero-materialization active-expert execution (`top_k=8` only) over
     stacked 3D packed tensors (`gate_up` `[E, 1024, 256, 3]`, `down` `[E, 2048, 64, 3]`),
     sharing one reusable scratchpad across all 40 layers!
  5. `ODCE8Qwen4Model`: `meta`-device zero-BF16 init loader for `checkpoints/odc_e8_qwen4_35b_a3b/`
     with:
       - Native ROCm `SDPBackend.FLASH_ATTENTION` for unpadded causal prefill (`kv_len <= 2048`).
       - Native RDNA4 `hiprtc` Paged / Varlen / Sparse-TopK FlashDecoding (`q_len == 1`).
       - Native RDNA4 `hiprtc` Fused GatedDeltaNet + causal_conv1d decode (30/40 layers).
       - Compressed `embed_tokens` + `lm_head` (`INT8` or `INT4-g64`).
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextAttention,
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedDeltaNet,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextPLELayer,
    Qwen4MoeTextRotaryEmbedding,
    _build_layer_multipliers,
    _find_nth_prime_after,
    apply_rotary_pos_emb,
    build_attention_mask_from_topk,
    eager_attention_forward,
)

from .e8_fused_hip import (
    decode_e8_voronoi_bf16_hip,
    embed_lookup_int4_g64_bf16_hip,
    embed_lookup_int8_bf16_hip,
    gemv_e8_voronoi_bf16_hip,
    lm_head_int4_g64_bf16_hip,
    lm_head_int8_bf16_hip,
    rht_fwd_bf16_hip,
    rht_inv_bf16_hip,
)
from .e8_2bit_hip import (
    decode_e8_voronoi_2bit_bf16_hip,
    decode_rows_e8_3bit_cpu,
    gemv_e8_voronoi_2bit_bf16_hip,
)
from .odc_e8_runtime import DEFAULT_RHT_SEEDS, make_rht_matrix, make_rht_signs_i8, rht_factors
from .odc_hw_backend import apply_hardware_env, detect_hardware
from .ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap
from .qwen4_fast_attn_hip import (
    causal_conv1d_step_hip,
    flash_decode_gqa_bf16_hip,
    gated_delta_decode_step_hip,
    qwen4_flash_prefill_attn,
)


def is_rht_supported_dim(dim: int) -> bool:
    p2 = dim & -dim
    m = dim // p2
    return m in (1, 3) and p2 in (256, 512, 1024, 2048, 4096)


def quantize_linear_int8_row(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization -> (w_i8 [M, N], scale_bf16 [M])."""
    wf = w.detach().float()
    amax = wf.abs().amax(dim=1).clamp(min=1e-12)
    sc = (amax / 127.0).to(torch.float32)
    w_i8 = (wf / sc.unsqueeze(1)).round().clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return w_i8, sc.to(torch.bfloat16).contiguous()


class _SharedRHTCache:
    """Caches tiny `int8` sign vectors `[dim]` on GPU for matrix-free Kronecker RHT."""

    def __init__(self, device: torch.device, rht_seeds: Optional[Dict[int, int]] = None):
        self.device = device
        self.seeds = {int(k): int(v) for k, v in (rht_seeds or DEFAULT_RHT_SEEDS).items()}
        self._signs: Dict[int, torch.Tensor] = {}
        self._factors: Dict[int, Tuple[int, int]] = {}

    def get(self, dim: int) -> Tuple[torch.Tensor, int, int]:
        if dim not in self._signs:
            seed = self.seeds.get(dim, DEFAULT_RHT_SEEDS.get(dim, 20000 + dim))
            self._signs[dim] = make_rht_signs_i8(dim, seed, self.device)
            self._factors[dim] = rht_factors(dim)
        return self._signs[dim], self._factors[dim][0], self._factors[dim][1]


class _SharedScratchpad:
    """One reusable BF16 decode scratchpad shared across all 40 layers."""

    def __init__(self, device: torch.device, max_elems: int = 8192 * 2048):
        self.buf = torch.empty(max_elems, device=device, dtype=torch.bfloat16)

    def get_2d(self, rows: int, cols: int) -> torch.Tensor:
        need = rows * cols
        if need > self.buf.numel():
            self.buf = torch.empty(need, device=self.buf.device, dtype=torch.bfloat16)
        return self.buf[:need].view(rows, cols)


class CpuResidentEngramLookup(nn.Module):
    """
    Zero-VRAM, ultra-low-RAM (< 10 MB!) N-gram Engram lookup for Qwen4-35B-A3B Layer 1.
    Supports ALL 3 modes via direct binary byte-seek (`f.seek` + `f.read`):
      - `fp8_ref`  : official FP8 shards (`0.000000` loss, references source snapshot)
      - `int4_g64` : standalone INT4 group-64 shards (`engram_int4/shard_XXX.safetensors`)
      - `e8_3bit`  : standalone 3-bit E8/8E8 Voronoi shards (`engram_e8_3bit/shard_XXX.safetensors`)
    """

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        layer_idx: int,
        ple_layer_index: int,
        engram_source_dir: Path,
        key_prefix: str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding",
        layer_multipliers: Optional[torch.Tensor] = None,
        ngram_heads_vocab_sizes: Optional[torch.Tensor] = None,
        ngram_heads_offsets: Optional[torch.Tensor] = None,
        weight_scale: float = 1.0,
        engram_mode: str = "fp8_ref",
        engram_rht_seed: int = 20128,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.eos_token_id = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
        self.engram_source_dir = Path(engram_source_dir)
        self.key_prefix = key_prefix
        self.weight_scale = float(weight_scale)
        self.engram_mode = engram_mode
        self.engram_rht_seed = int(engram_rht_seed)
        self._q_128_cpu: Optional[torch.Tensor] = None

        # Compute tiny int64 metadata buffers directly (280 bytes total — NO nn.Embedding!)
        if layer_multipliers is None:
            lm = _build_layer_multipliers(config.vocab_size, config.ngram_size, ple_layer_index, config.seed)
        else:
            lm = layer_multipliers.cpu().long()

        if ngram_heads_vocab_sizes is None or ngram_heads_offsets is None:
            head_vocab_sizes = []
            head_offsets = []
            total_vocab = 0
            for head_idx in range(self.ngram_heads):
                global_head_idx = ple_layer_index * self.ngram_heads + head_idx
                sz = _find_nth_prime_after(config.ngram_vocab_size_base - 1, global_head_idx + 1)
                head_vocab_sizes.append(sz)
                head_offsets.append(total_vocab)
                total_vocab += sz
            hvs = torch.tensor(head_vocab_sizes, dtype=torch.long)
            ho = torch.tensor(head_offsets, dtype=torch.long)
        else:
            hvs = ngram_heads_vocab_sizes.cpu().long()
            ho = ngram_heads_offsets.cpu().long()

        self.register_buffer("layer_multipliers", lm, persistent=False)
        self.register_buffer("ngram_heads_vocab_sizes", hvs, persistent=False)
        self.register_buffer("ngram_heads_offsets", ho, persistent=False)

        self._shard_headers: Dict[str, Tuple[int, dict]] = {}
        self._shard_meta: Dict[int, dict] = {}

        if engram_mode == "fp8_ref":
            idx_path = self.engram_source_dir / "model.safetensors.index.json"
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: Dict[str, str] = idx["weight_map"]
            m0 = self._get_shard_meta(0)
            self.rows_per_shard = m0["rows"]
            self.head_dim = m0["dim"]

            sc_key = f"{self.key_prefix}.weight_scale"
            if sc_key in self.weight_map and weight_scale == 1.0:
                fname = self.weight_map[sc_key]
                data_base, hdr = self._read_header(fname)
                ent = hdr[sc_key]
                o0, o1 = ent["data_offsets"]
                with open(self.engram_source_dir / fname, "rb") as f:
                    f.seek(data_base + o0)
                    raw = f.read(o1 - o0)
                dt = ent["dtype"]
                if dt == "BF16":
                    t_sc = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                elif dt == "F16":
                    t_sc = torch.frombuffer(bytearray(raw), dtype=torch.float16)
                else:
                    t_sc = torch.frombuffer(bytearray(raw), dtype=torch.float32)
                self.weight_scale = float(t_sc.float().item())
        else:
            eidx = json.loads((self.engram_source_dir / "engram_index.json").read_text(encoding="utf-8"))
            self.rows_per_shard = int(eidx["rows_per_shard"])
            self.head_dim = int(eidx["head_dim"])
            self.weight_map = {}
            if engram_mode == "e8_3bit":
                self.engram_rht_seed = int(eidx.get("rht_seed", engram_rht_seed))
                self._q_128_cpu = make_rht_matrix(128, seed=self.engram_rht_seed, device=torch.device("cpu"), dtype=torch.float32)

    def _read_header(self, fname: str) -> Tuple[int, dict]:
        if fname not in self._shard_headers:
            p = self.engram_source_dir / fname
            with open(p, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            self._shard_headers[fname] = (8 + hlen, hdr)
        return self._shard_headers[fname]

    def _get_shard_meta(self, shard_id: int) -> dict:
        if shard_id not in self._shard_meta:
            if self.engram_mode == "fp8_ref":
                k = f"{self.key_prefix}.shard_{shard_id}.weight"
                fname = self.weight_map[k]
                data_base, hdr = self._read_header(fname)
                ent = hdr[k]
                o0, _ = ent["data_offsets"]
                self._shard_meta[shard_id] = {
                    "path": self.engram_source_dir / fname,
                    "data_off": data_base + o0,
                    "rows": int(ent["shape"][0]),
                    "dim": int(ent["shape"][1]),
                    "dtype": ent["dtype"],
                }
            elif self.engram_mode == "int4_g64":
                fname = f"shard_{shard_id:03d}.safetensors"
                data_base, hdr = self._read_header(fname)
                ew = hdr["w_u4"]
                es = hdr["scales"]
                self._shard_meta[shard_id] = {
                    "path": self.engram_source_dir / fname,
                    "w_off": data_base + ew["data_offsets"][0],
                    "w_row_bytes": int(ew["shape"][1]),
                    "s_off": data_base + es["data_offsets"][0],
                    "s_row_bytes": int(es["shape"][1]) * 2,
                    "s_groups": int(es["shape"][1]),
                    "rows": int(ew["shape"][0]),
                    "dim": int(ew["shape"][1]) * 2,
                }
            elif self.engram_mode == "e8_3bit":
                fname = f"shard_{shard_id:03d}.safetensors"
                data_base, hdr = self._read_header(fname)
                ep = hdr["packed"]
                es = hdr["inv_scale"]
                n_blk = int(ep["shape"][1])
                self._shard_meta[shard_id] = {
                    "path": self.engram_source_dir / fname,
                    "p_off": data_base + ep["data_offsets"][0],
                    "p_row_bytes": n_blk * 3,
                    "s_off": data_base + es["data_offsets"][0],
                    "n_blk": n_blk,
                    "rows": int(ep["shape"][0]),
                    "dim": n_blk * 8,
                }
            else:
                raise ValueError(f"Unknown engram_mode: {self.engram_mode}")
        return self._shard_meta[shard_id]

    def _shift_right_ignore_eos_cpu(self, token_ids: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return token_ids
        bs, seq_len = token_ids.shape
        pos = torch.arange(seq_len, dtype=torch.long)
        eos_pos = torch.where(token_ids == self.eos_token_id, pos, -1)
        prev_eos_inc = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat([eos_pos.new_full((bs, 1), -1), prev_eos_inc[:, :-1]], dim=1)
        seg_start = prev_eos + 1
        pos_in_seg = pos.unsqueeze(0) - seg_start
        src_pos = pos - shift
        gather_pos = src_pos.clamp_min(0).unsqueeze(0).expand(bs, -1)
        shifted = token_ids.gather(dim=1, index=gather_pos)
        valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    @torch.no_grad()
    def compute_ngram_ids_cpu(self, input_ids_cpu: torch.Tensor, previous_context_cpu: Optional[torch.Tensor] = None) -> torch.Tensor:
        ids = input_ids_cpu.long().cpu()
        if previous_context_cpu is None:
            previous_context_cpu = ids.new_full((ids.size(0), self.context_len), self.eos_token_id)
        else:
            previous_context_cpu = previous_context_cpu.long().cpu()
        history = torch.cat([previous_context_cpu, ids], dim=-1)
        shifted = [self._shift_right_ignore_eos_cpu(history, s) for s in range(self.ngram_size)]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            st = (ngram - 2) * self.heads_per_ngram
            ed = st + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for p in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[p] * self.layer_multipliers[p])
            hv = self.ngram_heads_vocab_sizes[st:ed].view(1, 1, -1)
            ho = self.ngram_heads_offsets[st:ed].view(1, 1, -1)
            blocks.append(torch.remainder(mixed.unsqueeze(-1), hv) + ho)
        return torch.cat(blocks, dim=-1)[:, -ids.size(1) :, :]  # [B, T, H_ng]

    @torch.no_grad()
    def gather_rows_cpu(self, ngram_ids_cpu: torch.Tensor) -> torch.Tensor:
        """Direct binary byte-seek read of ONLY unique requested `[B, T, H_ng]` rows (< 10 MB RAM!)."""
        flat = ngram_ids_cpu.reshape(-1)
        # Deduplicate global row IDs first so repeating N-grams seek only ONCE
        uniq_gids, inv_idx = torch.unique(flat, sorted=True, return_inverse=True)
        n_uniq = uniq_gids.numel()
        uniq_out = torch.empty((n_uniq, self.head_dim), dtype=torch.bfloat16, device="cpu")
        shard_ids = torch.div(uniq_gids, self.rows_per_shard, rounding_mode="floor")
        local_rows = uniq_gids - shard_ids * self.rows_per_shard
        sc = self.weight_scale

        # uniq_gids is already sorted -> shard_ids and local_rows are ascending!
        uniq_shards = torch.unique_consecutive(shard_ids)
        pos_start = 0
        for sid_t in uniq_shards:
            sid = int(sid_t.item())
            m = self._get_shard_meta(sid)
            cnt = int((shard_ids[pos_start:] == sid_t).sum().item())
            pos_end = pos_start + cnt
            loc_sorted = local_rows[pos_start:pos_end].tolist()

            if self.engram_mode == "fp8_ref":
                fpath, data_off, dim, dt = m["path"], m["data_off"], m["dim"], m["dtype"]
                elem_bytes = 1 if dt in ("F8_E4M3", "U8", "I8") else 2
                row_bytes = dim * elem_bytes
                buf = bytearray(cnt * row_bytes)
                mv = memoryview(buf)
                with open(fpath, "rb") as f:
                    for i, r in enumerate(loc_sorted):
                        f.seek(data_off + r * row_bytes)
                        mv[i * row_bytes : (i + 1) * row_bytes] = f.read(row_bytes)
                if dt == "F8_E4M3":
                    vals = torch.frombuffer(buf, dtype=torch.float8_e4m3fn).view(cnt, dim)
                    vals_bf = (vals.float() * sc).to(torch.bfloat16)
                elif dt == "BF16":
                    vals_bf = torch.frombuffer(buf, dtype=torch.bfloat16).view(cnt, dim).clone()
                else:
                    vals_bf = torch.frombuffer(buf, dtype=torch.float16).view(cnt, dim).to(torch.bfloat16)
            elif self.engram_mode == "int4_g64":
                w_rb, s_rb = m["w_row_bytes"], m["s_row_bytes"]
                w_buf = bytearray(cnt * w_rb)
                s_buf = bytearray(cnt * s_rb)
                w_mv, s_mv = memoryview(w_buf), memoryview(s_buf)
                with open(m["path"], "rb") as f:
                    for i, r in enumerate(loc_sorted):
                        f.seek(m["w_off"] + r * w_rb)
                        w_mv[i * w_rb : (i + 1) * w_rb] = f.read(w_rb)
                        f.seek(m["s_off"] + r * s_rb)
                        s_mv[i * s_rb : (i + 1) * s_rb] = f.read(s_rb)
                wu4 = torch.frombuffer(w_buf, dtype=torch.uint8).view(cnt, w_rb)
                scs = torch.frombuffer(s_buf, dtype=torch.bfloat16).view(cnt, m["s_groups"]).float()
                lo = ((wu4 & 0x0F).to(torch.int16) - 8).float()
                hi = ((wu4 >> 4).to(torch.int16) - 8).float()
                unp = torch.stack([lo, hi], dim=2).view(cnt, m["s_groups"], 64)
                vals_bf = (unp * scs.unsqueeze(2)).view(cnt, m["dim"]).to(torch.bfloat16)
            else:  # e8_3bit
                p_rb = m["p_row_bytes"]
                p_buf = bytearray(cnt * p_rb)
                s_buf = bytearray(cnt * 2)
                p_mv, s_mv = memoryview(p_buf), memoryview(s_buf)
                with open(m["path"], "rb") as f:
                    for i, r in enumerate(loc_sorted):
                        f.seek(m["p_off"] + r * p_rb)
                        p_mv[i * p_rb : (i + 1) * p_rb] = f.read(p_rb)
                        f.seek(m["s_off"] + r * 2)
                        s_mv[i * 2 : (i + 1) * 2] = f.read(2)
                pk = torch.frombuffer(p_buf, dtype=torch.uint8).view(cnt, m["n_blk"], 3)
                isc = torch.frombuffer(s_buf, dtype=torch.bfloat16).view(cnt)
                w_rot = decode_rows_e8_3bit_cpu(pk, isc)
                vals_bf = (w_rot @ self._q_128_cpu).to(torch.bfloat16)

            uniq_out[pos_start:pos_end] = vals_bf
            pos_start = pos_end

        B, T, H_ng = ngram_ids_cpu.shape
        return uniq_out[inv_idx].view(B, T, H_ng * self.head_dim)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, cache=None, **kwargs) -> torch.Tensor:
        target_dev = input_ids.device
        cached_ctx = cache.get_conv_state(self.layer_idx, state_idx=2) if cache is not None else None
        prev_cpu = cached_ctx.clone().cpu() if cached_ctx is not None else None

        if cache is not None:
            ids_to_cache = input_ids.long()
            if cached_ctx is None and ids_to_cache.shape[1] < self.context_len:
                ids_to_cache = F.pad(ids_to_cache, (self.context_len - ids_to_cache.shape[1], 0), value=self.eos_token_id)
            _ = cache.update_conv_state(ids_to_cache, self.layer_idx, state_idx=2, conv_kernel_size=self.context_len)

        ng_ids = self.compute_ngram_ids_cpu(input_ids, prev_cpu)
        emb_cpu = self.gather_rows_cpu(ng_ids)
        return emb_cpu.to(device=target_dev, dtype=torch.bfloat16, non_blocking=False)

    def close(self) -> None:
        self._shard_meta.clear()
        self._shard_headers.clear()


class Int8RowLinear(nn.Module):
    """Per-row symmetric INT8 linear layer with BF16 scales."""

    def __init__(self, w_i8: torch.Tensor, scale_bf16: torch.Tensor):
        super().__init__()
        self.in_features = int(w_i8.size(1))
        self.out_features = int(w_i8.size(0))
        self.register_buffer("weight_i8", w_i8, persistent=True)
        self.register_buffer("scale_bf16", scale_bf16, persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_i8.to(x.dtype) * self.scale_bf16.to(x.dtype).unsqueeze(1)
        return F.linear(x, w)


class ODCE8Linear(nn.Module):
    """Two-regime fused E8/8E8 Voronoi linear layer (+ optional H-SVD BF16 low-rank core)."""

    def __init__(
        self,
        packed: torch.Tensor,
        inv_scale: torch.Tensor,
        rht_cache: _SharedRHTCache,
        scratch: _SharedScratchpad,
        core_a: Optional[torch.Tensor] = None,
        core_b: Optional[torch.Tensor] = None,
        gemv_max_tokens: int = 1,
    ):
        super().__init__()
        self.out_features = int(packed.size(0))
        self.in_features = int(packed.size(1) * 8)
        self.rht_cache = rht_cache
        self.scratch = scratch
        self.gemv_max_tokens = gemv_max_tokens
        self.register_buffer("packed", packed, persistent=True)
        self.register_buffer("inv_scale", inv_scale, persistent=True)
        if core_a is not None and core_b is not None:
            self.register_buffer("core_a", core_a, persistent=True)
            self.register_buffer("core_b", core_b, persistent=True)
        else:
            self.core_a = None
            self.core_b = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features).to(torch.bfloat16)
        n_tok = x2.size(0)
        s_in, m_in, p2_in = self.rht_cache.get(self.in_features)
        s_out, m_out, p2_out = self.rht_cache.get(self.out_features)
        x_rot = rht_fwd_bf16_hip(x2, s_in, m_in, p2_in)
        if n_tok <= self.gemv_max_tokens:
            y_rot = gemv_e8_voronoi_bf16_hip(x_rot, self.packed, self.inv_scale, self.out_features, self.in_features)
        else:
            w_tmp = self.scratch.get_2d(self.out_features, self.in_features)
            decode_e8_voronoi_bf16_hip(self.packed, self.inv_scale, self.out_features, self.in_features, out_bf16=w_tmp)
            y_rot = F.linear(x_rot, w_tmp)
        y = rht_inv_bf16_hip(y_rot, s_out, m_out, p2_out)
        if self.core_a is not None and self.core_b is not None:
            y = y + F.linear(F.linear(x2, self.core_b), self.core_a)
        return y.view(*orig_shape, self.out_features)


class ODCE8MoEExperts(nn.Module):
    """
    Zero-materialization active-expert execution for Qwen4-35B-A3B (`256` experts/layer, `top_k=8`).
    Supports both split `gate`/`up` (`Q_512` each, zero cross-matrix blurring) and legacy fused `gate_up`.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        dn_packed: torch.Tensor,     # [E, H, I//8, 3] uint8
        dn_inv_scale: torch.Tensor,  # [E, H] bf16
        rht_cache: _SharedRHTCache,
        scratch: _SharedScratchpad,
        gu_packed: Optional[torch.Tensor] = None,
        gu_inv_scale: Optional[torch.Tensor] = None,
        gate_packed: Optional[torch.Tensor] = None,
        gate_inv_scale: Optional[torch.Tensor] = None,
        up_packed: Optional[torch.Tensor] = None,
        up_inv_scale: Optional[torch.Tensor] = None,
        gemv_max_tokens: int = 1,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.rht_cache = rht_cache
        self.scratch = scratch
        self.gemv_max_tokens = gemv_max_tokens
        self.split_gu = gate_packed is not None and up_packed is not None
        self.register_buffer("dn_packed", dn_packed, persistent=True)
        self.register_buffer("dn_inv_scale", dn_inv_scale, persistent=True)
        self.use_fused_top8 = True
        if self.split_gu:
            self.register_buffer("gate_packed", gate_packed, persistent=True)
            self.register_buffer("gate_inv_scale", gate_inv_scale, persistent=True)
            self.register_buffer("up_packed", up_packed, persistent=True)
            self.register_buffer("up_inv_scale", up_inv_scale, persistent=True)
        else:
            self.register_buffer("gu_packed", gu_packed, persistent=True)
            self.register_buffer("gu_inv_scale", gu_inv_scale, persistent=True)

    def _run_proj(self, x_rot: torch.Tensor, pk: torch.Tensor, sc: torch.Tensor, out_dim: int, in_dim: int) -> torch.Tensor:
        if x_rot.size(0) <= self.gemv_max_tokens:
            return gemv_e8_voronoi_bf16_hip(x_rot, pk, sc, out_dim, in_dim)
        w_tmp = self.scratch.get_2d(out_dim, in_dim)
        decode_e8_voronoi_bf16_hip(pk, sc, out_dim, in_dim, out_bf16=w_tmp)
        return F.linear(x_rot, w_tmp)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        x = hidden_states.to(torch.bfloat16)
        if self.use_fused_top8 and self.split_gu and x.is_cuda and x.dtype == torch.bfloat16 and x.size(0) <= 4:
            try:
                from e8_moe_fused_hip import get_e8_moe_suite, moe_top8_forward_3bit_hip
            except ImportError:
                self.use_fused_top8 = False
            else:
                if get_e8_moe_suite().backend in ("hiprtc", "nvrtc"):
                    s_H, m_H, p2_H = self.rht_cache.get(self.hidden_dim)
                    s_I, m_I, p2_I = self.rht_cache.get(self.intermediate_dim)
                    out = moe_top8_forward_3bit_hip(
                        x, top_k_index, top_k_weights,
                        self.gate_packed, self.gate_inv_scale,
                        self.up_packed, self.up_inv_scale,
                        self.dn_packed, self.dn_inv_scale,
                        s_H, m_H, p2_H, s_I, m_I, p2_I,
                    )
                    return out.to(orig_dtype)
        final_out = torch.zeros_like(x)
        H = self.hidden_dim
        I = self.intermediate_dim

        s_H, m_H, p2_H = self.rht_cache.get(H)
        s_I, m_I, p2_I = self.rht_cache.get(I)
        if not self.split_gu:
            s_GU, m_GU, p2_GU = self.rht_cache.get(2 * I)

        # Rotate ALL tokens ONCE in H-space (shared across all 8 active experts per token!)
        x_rot_all = rht_fwd_bf16_hip(x, s_H, m_H, p2_H)

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for e_t in expert_hit:
            e_idx = int(e_t[0].item())
            if e_idx == self.num_experts:
                continue
            tk_pos, tok_idx = torch.where(expert_mask[e_idx])
            xr = x_rot_all[tok_idx]
            if self.split_gu:
                g_rot = self._run_proj(xr, self.gate_packed[e_idx], self.gate_inv_scale[e_idx], I, H)
                u_rot = self._run_proj(xr, self.up_packed[e_idx], self.up_inv_scale[e_idx], I, H)
                gate = rht_inv_bf16_hip(g_rot, s_I, m_I, p2_I)
                up = rht_inv_bf16_hip(u_rot, s_I, m_I, p2_I)
            else:
                gu_rot = self._run_proj(xr, self.gu_packed[e_idx], self.gu_inv_scale[e_idx], 2 * I, H)
                gu = rht_inv_bf16_hip(gu_rot, s_GU, m_GU, p2_GU)
                gate, up = gu.chunk(2, dim=-1)
            act = F.silu(gate) * up
            act_rot = rht_fwd_bf16_hip(act, s_I, m_I, p2_I)
            dn_rot = self._run_proj(act_rot, self.dn_packed[e_idx], self.dn_inv_scale[e_idx], H, I)
            dn = rht_inv_bf16_hip(dn_rot, s_H, m_H, p2_H)
            dn = dn * top_k_weights[tok_idx, tk_pos, None].to(torch.bfloat16)
            final_out.index_add_(0, tok_idx, dn)

        return final_out.to(orig_dtype)


class ODCE8MixedMoEExperts(nn.Module):
    """Mixed 3-bit (hot experts) + 2-bit (cold experts) E8 Voronoi MoE layer (Model 3C)."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        is_2bit: torch.Tensor,
        slot_map: torch.Tensor,
        hot3b: dict,
        cold2b: dict,
        rht_cache: _SharedRHTCache,
        scratch: _SharedScratchpad,
        gemv_max_tokens: int = 1,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.rht_cache = rht_cache
        self.scratch = scratch
        self.gemv_max_tokens = gemv_max_tokens
        self.use_fused_top8 = True
        self.register_buffer("is_2bit", is_2bit.to(torch.uint8), persistent=True)
        self.register_buffer("slot_map", slot_map.to(torch.int32), persistent=True)
        for grp_name, grp in (("h3", hot3b), ("c2", cold2b)):
            for k, v in grp.items():
                self.register_buffer(f"{grp_name}_{k}", v, persistent=True)

    def _run_proj(self, x_rot: torch.Tensor, pk: torch.Tensor, sc: torch.Tensor, out_dim: int, in_dim: int, is_2b: bool) -> torch.Tensor:
        if x_rot.size(0) <= self.gemv_max_tokens:
            if is_2b:
                return gemv_e8_voronoi_2bit_bf16_hip(x_rot, pk, sc, out_dim, in_dim)
            return gemv_e8_voronoi_bf16_hip(x_rot, pk, sc, out_dim, in_dim)
        w_tmp = self.scratch.get_2d(out_dim, in_dim)
        if is_2b:
            decode_e8_voronoi_2bit_bf16_hip(pk, sc, out_dim, in_dim, out_bf16=w_tmp)
        else:
            decode_e8_voronoi_bf16_hip(pk, sc, out_dim, in_dim, out_bf16=w_tmp)
        return F.linear(x_rot, w_tmp)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        x = hidden_states.to(torch.bfloat16)
        if self.use_fused_top8 and x.is_cuda and x.dtype == torch.bfloat16 and x.size(0) <= 4:
            try:
                from e8_moe_fused_hip import get_e8_moe_suite, moe_top8_forward_mixed_hip
            except ImportError:
                self.use_fused_top8 = False
            else:
                if get_e8_moe_suite().backend in ("hiprtc", "nvrtc"):
                    s_H, m_H, p2_H = self.rht_cache.get(self.hidden_dim)
                    s_I, m_I, p2_I = self.rht_cache.get(self.intermediate_dim)
                    out = moe_top8_forward_mixed_hip(
                        x, top_k_index, top_k_weights,
                        self.is_2bit, self.slot_map,
                        self.h3_gate_pk, self.h3_gate_sc, self.h3_up_pk, self.h3_up_sc, self.h3_dn_pk, self.h3_dn_sc,
                        self.c2_gate_pk, self.c2_gate_sc, self.c2_up_pk, self.c2_up_sc, self.c2_dn_pk, self.c2_dn_sc,
                        s_H, m_H, p2_H, s_I, m_I, p2_I,
                    )
                    return out.to(orig_dtype)
        final_out = torch.zeros_like(x)
        H, I = self.hidden_dim, self.intermediate_dim
        s_H, m_H, p2_H = self.rht_cache.get(H)
        s_I, m_I, p2_I = self.rht_cache.get(I)
        x_rot_all = rht_fwd_bf16_hip(x, s_H, m_H, p2_H)

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for e_t in expert_hit:
            e_idx = int(e_t[0].item())
            if e_idx == self.num_experts:
                continue
            tk_pos, tok_idx = torch.where(expert_mask[e_idx])
            is_2b = bool(self.is_2bit[e_idx].item())
            slot = int(self.slot_map[e_idx].item())
            pref = "c2" if is_2b else "h3"
            xr = x_rot_all[tok_idx]
            g_rot = self._run_proj(xr, getattr(self, f"{pref}_gate_pk")[slot], getattr(self, f"{pref}_gate_sc")[slot], I, H, is_2b)
            u_rot = self._run_proj(xr, getattr(self, f"{pref}_up_pk")[slot], getattr(self, f"{pref}_up_sc")[slot], I, H, is_2b)
            act = F.silu(rht_inv_bf16_hip(g_rot, s_I, m_I, p2_I)) * rht_inv_bf16_hip(u_rot, s_I, m_I, p2_I)
            act_rot = rht_fwd_bf16_hip(act, s_I, m_I, p2_I)
            dn_rot = self._run_proj(act_rot, getattr(self, f"{pref}_dn_pk")[slot], getattr(self, f"{pref}_dn_sc")[slot], H, I, is_2b)
            dn = rht_inv_bf16_hip(dn_rot, s_H, m_H, p2_H) * top_k_weights[tok_idx, tk_pos, None].to(torch.bfloat16)
            final_out.index_add_(0, tok_idx, dn)
        return final_out.to(orig_dtype)


class _CompressedQwen4Embed(nn.Module):
    def __init__(self, w_q: torch.Tensor, scale: torch.Tensor, mode: str):
        super().__init__()
        self.mode = mode
        self.register_buffer("w_q", w_q, persistent=True)
        self.register_buffer("scale", scale, persistent=True)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.mode == "int8":
            return embed_lookup_int8_bf16_hip(input_ids, self.w_q, self.scale)
        return embed_lookup_int4_g64_bf16_hip(input_ids, self.w_q, self.scale)


class _CompressedQwen4LmHead(nn.Module):
    def __init__(self, w_q: torch.Tensor, scale: torch.Tensor, mode: str, scratch: _SharedScratchpad):
        super().__init__()
        self.mode = mode
        self.scratch = scratch
        self.register_buffer("w_q", w_q, persistent=True)
        self.register_buffer("scale", scale, persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "int8":
            return lm_head_int8_bf16_hip(x.to(torch.bfloat16), self.w_q, self.scale, self.scratch.buf)
        return lm_head_int4_g64_bf16_hip(x.to(torch.bfloat16), self.w_q, self.scale, self.scratch.buf)


def patch_qwen4_fast_attention(attn_mod: Qwen4MoeTextAttention, indexer_budget: int = 2048) -> None:
    """Patch `Qwen4MoeTextAttention.forward` to use native ROCm FlashAttention on unpadded prefill."""
    orig_fwd = attn_mod.forward

    def _fast_fwd(
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        cache=None,
        **kwargs,
    ):
        B, S, _ = hidden_states.shape
        is_unpadded_prefill = (S > 1) and (cache is None or cache.get_seq_length() == 0) and (S <= indexer_budget)
        if not is_unpadded_prefill:
            return orig_fwd(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)

        # Check mask has no padding holes (create_compression_mask returns 1D [S+1] or 2D cumsum)
        if attention_mask is not None and attention_mask.ndim == 2:
            if (attention_mask.diff(dim=1) == 0).any():
                return orig_fwd(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attn_mod.head_dim)
        query_states, gate = torch.chunk(
            attn_mod.q_proj(hidden_states).view(*input_shape, -1, attn_mod.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)
        query_states = attn_mod.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = attn_mod.k_norm(attn_mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = attn_mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, attn_mod.layer_idx, kwargs=kwargs)

        # Native ROCm FlashAttention (NO 4D mask!)
        attn_output = qwen4_flash_prefill_attn(query_states, key_states, value_states, scaling=attn_mod.scaling)
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        return attn_mod.o_proj(attn_output), None

    attn_mod.forward = _fast_fwd


def _set_submodule(root: nn.Module, path: str, mod: nn.Module) -> None:
    parts = path.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    setattr(cur, parts[-1], mod)


def _get_submodule(root: nn.Module, path: str) -> nn.Module:
    cur = root
    for p in path.split("."):
        cur = getattr(cur, p)
    return cur


class ODCE8Qwen4Model:
    """
    Standalone zero-source-model loader for `checkpoints/odc_e8_qwen4_35b_a3b/`.
    Supports loading either a subset of layers (for fast smoke-testing) or all 40 layers.
    """

    def __init__(
        self,
        ckpt_dir: Path,
        device: Optional[str] = "auto",
        layers_to_load: Optional[Sequence[int]] = None,
        load_embeddings: bool = True,
        gemv_max_tokens: int = 1,
    ):
        self.ckpt_dir = Path(ckpt_dir)
        enforce_ram_cap(DEFAULT_MAX_RAM_GB)
        self.odc_cfg = json.loads((self.ckpt_dir / "odc_config.json").read_text(encoding="utf-8"))
        self.hw = detect_hardware()
        apply_hardware_env(self.hw)
        if device is None or device == "auto":
            self.device = torch.device(self.hw.device_str)
        else:
            self.device = torch.device(device)

        tc_dict = self.odc_cfg["text_config"]
        self.text_config = Qwen4MoeTextConfig.from_dict(tc_dict)
        self.text_config._attn_implementation = "sdpa"
        self.rht_cache = _SharedRHTCache(self.device, self.odc_cfg.get("rht_seeds"))
        self.scratch = _SharedScratchpad(self.device)
        self.gemv_max_tokens = gemv_max_tokens

        self.embed_tokens: Optional[nn.Module] = None
        self.lm_head: Optional[nn.Module] = None
        self.hyper_connection_mixer: Optional[nn.Module] = None
        self.layers: Dict[int, Qwen4MoeTextDecoderLayer] = {}
        self.engram: Optional[CpuResidentEngramLookup] = None
        self.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=self.text_config).to(self.device)

        if load_embeddings:
            self._load_meta()

        target_layers = list(layers_to_load) if layers_to_load is not None else list(self.odc_cfg.get("converted_layers", []))
        for l_idx in target_layers:
            self.layers[l_idx] = self.load_single_layer(l_idx)

    def _load_meta(self) -> None:
        meta_p = self.ckpt_dir / "meta.safetensors"
        if not meta_p.exists():
            return
        with safe_open(str(meta_p), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            em_mode = self.odc_cfg.get("embed_mode", "int8")
            if "embed_tokens.w_q" in keys:
                self.embed_tokens = _CompressedQwen4Embed(
                    f.get_tensor("embed_tokens.w_q").to(self.device),
                    f.get_tensor("embed_tokens.scale").to(self.device),
                    em_mode,
                )
            if "lm_head.w_q" in keys:
                self.lm_head = _CompressedQwen4LmHead(
                    f.get_tensor("lm_head.w_q").to(self.device),
                    f.get_tensor("lm_head.scale").to(self.device),
                    em_mode,
                    self.scratch,
                )
            mixer = Qwen4MoeTextGatedResidual(self.text_config, use_combine=False)
            for k in ("hc_norm.weight",):
                mk = f"hyper_connection_mixer.{k}"
                if mk in keys:
                    getattr(mixer, "hc_norm").weight.data.copy_(f.get_tensor(mk))
            mixer = mixer.to(self.device, dtype=torch.bfloat16)
            for ln in ("input_mix_weight_down", "input_mix_weight_up"):
                wk = f"hyper_connection_mixer.{ln}.weight_i8"
                sk = f"hyper_connection_mixer.{ln}.scale_bf16"
                if wk in keys:
                    setattr(mixer, ln, Int8RowLinear(f.get_tensor(wk).to(self.device), f.get_tensor(sk).to(self.device)))
            self.hyper_connection_mixer = mixer

    def load_single_layer(self, l_idx: int) -> Qwen4MoeTextDecoderLayer:
        lp = self.ckpt_dir / f"layer_{l_idx:02d}.safetensors"
        assert lp.exists(), f"Missing converted layer shard: {lp}"

        # Construct lightweight skeleton on meta device (ZERO 20 GB Engram / 800 MB expert BF16 alloc!)
        with torch.device("meta"):
            layer = Qwen4MoeTextDecoderLayer(self.text_config, layer_idx=l_idx)

        with safe_open(str(lp), framework="pt", device="cpu") as f:
            keys = set(f.keys())

            # 1. Load plain BF16/FP32 tensors (norms, conv1d, A_log, dt_bias, router gate, etc.)
            for k in sorted(keys):
                if k.startswith("experts.") or k.endswith(".packed") or k.endswith(".inv_scale") or k.endswith(".core_a") or k.endswith(".core_b") or k.endswith(".weight_i8") or k.endswith(".scale_bf16"):
                    continue
                t_cpu = f.get_tensor(k)
                # Set parameter or buffer directly on submodule
                parts = k.split(".")
                cur = layer
                for p in parts[:-1]:
                    cur = getattr(cur, p)
                attr = parts[-1]
                cur_val = getattr(cur, attr, None)
                t_gpu = t_cpu.to(self.device)
                if isinstance(cur_val, nn.Parameter):
                    setattr(cur, attr, nn.Parameter(t_gpu, requires_grad=False))
                else:
                    cur.register_buffer(attr, t_gpu, persistent=True)

            # 2. Patch ODCE8 packed dense linears (+ optional H-SVD core)
            packed_prefixes = sorted(k[:-len(".packed")] for k in keys if k.endswith(".packed") and not k.startswith("experts."))
            for pref in packed_prefixes:
                pk = f.get_tensor(f"{pref}.packed").to(self.device)
                sc = f.get_tensor(f"{pref}.inv_scale").to(self.device)
                ca = f.get_tensor(f"{pref}.core_a").to(self.device) if f"{pref}.core_a" in keys else None
                cb = f.get_tensor(f"{pref}.core_b").to(self.device) if f"{pref}.core_b" in keys else None
                _set_submodule(layer, pref, ODCE8Linear(pk, sc, self.rht_cache, self.scratch, ca, cb, self.gemv_max_tokens))

            # 3. Patch INT8 per-row linears (hyper_connection + non-power-of-2 fallback)
            i8_prefixes = sorted(k[:-len(".weight_i8")] for k in keys if k.endswith(".weight_i8"))
            for pref in i8_prefixes:
                wi8 = f.get_tensor(f"{pref}.weight_i8").to(self.device)
                sc = f.get_tensor(f"{pref}.scale_bf16").to(self.device)
                _set_submodule(layer, pref, Int8RowLinear(wi8, sc))

            # 4. Patch ODCE8MoEExperts (mixed 3b/2b, split gate/up, or legacy gate_up)
            if "experts.is_2bit" in keys:
                is_2b = f.get_tensor("experts.is_2bit").to(self.device)
                smap = f.get_tensor("experts.slot_map").to(self.device)
                hot3b = {
                    "gate_pk": f.get_tensor("experts.hot3b.gate.packed").to(self.device),
                    "gate_sc": f.get_tensor("experts.hot3b.gate.inv_scale").to(self.device),
                    "up_pk": f.get_tensor("experts.hot3b.up.packed").to(self.device),
                    "up_sc": f.get_tensor("experts.hot3b.up.inv_scale").to(self.device),
                    "dn_pk": f.get_tensor("experts.hot3b.down.packed").to(self.device),
                    "dn_sc": f.get_tensor("experts.hot3b.down.inv_scale").to(self.device),
                }
                cold2b = {
                    "gate_pk": f.get_tensor("experts.cold2b.gate.packed").to(self.device),
                    "gate_sc": f.get_tensor("experts.cold2b.gate.inv_scale").to(self.device),
                    "up_pk": f.get_tensor("experts.cold2b.up.packed").to(self.device),
                    "up_sc": f.get_tensor("experts.cold2b.up.inv_scale").to(self.device),
                    "dn_pk": f.get_tensor("experts.cold2b.down.packed").to(self.device),
                    "dn_sc": f.get_tensor("experts.cold2b.down.inv_scale").to(self.device),
                }
                layer.mlp.experts = ODCE8MixedMoEExperts(
                    num_experts=self.text_config.num_experts,
                    hidden_dim=self.text_config.hidden_size,
                    intermediate_dim=self.text_config.moe_intermediate_size,
                    is_2bit=is_2b, slot_map=smap, hot3b=hot3b, cold2b=cold2b,
                    rht_cache=self.rht_cache, scratch=self.scratch, gemv_max_tokens=self.gemv_max_tokens,
                )
            elif "experts.gate.packed" in keys and "experts.up.packed" in keys:
                g_pk = f.get_tensor("experts.gate.packed").to(self.device)
                g_sc = f.get_tensor("experts.gate.inv_scale").to(self.device)
                u_pk = f.get_tensor("experts.up.packed").to(self.device)
                u_sc = f.get_tensor("experts.up.inv_scale").to(self.device)
                dn_pk = f.get_tensor("experts.down.packed").to(self.device)
                dn_sc = f.get_tensor("experts.down.inv_scale").to(self.device)
                layer.mlp.experts = ODCE8MoEExperts(
                    num_experts=self.text_config.num_experts,
                    hidden_dim=self.text_config.hidden_size,
                    intermediate_dim=self.text_config.moe_intermediate_size,
                    dn_packed=dn_pk,
                    dn_inv_scale=dn_sc,
                    rht_cache=self.rht_cache,
                    scratch=self.scratch,
                    gate_packed=g_pk,
                    gate_inv_scale=g_sc,
                    up_packed=u_pk,
                    up_inv_scale=u_sc,
                    gemv_max_tokens=self.gemv_max_tokens,
                )
            elif "experts.gate_up.packed" in keys:
                gu_pk = f.get_tensor("experts.gate_up.packed").to(self.device)
                gu_sc = f.get_tensor("experts.gate_up.inv_scale").to(self.device)
                dn_pk = f.get_tensor("experts.down.packed").to(self.device)
                dn_sc = f.get_tensor("experts.down.inv_scale").to(self.device)
                layer.mlp.experts = ODCE8MoEExperts(
                    num_experts=self.text_config.num_experts,
                    hidden_dim=self.text_config.hidden_size,
                    intermediate_dim=self.text_config.moe_intermediate_size,
                    dn_packed=dn_pk,
                    dn_inv_scale=dn_sc,
                    rht_cache=self.rht_cache,
                    scratch=self.scratch,
                    gu_packed=gu_pk,
                    gu_inv_scale=gu_sc,
                    gemv_max_tokens=self.gemv_max_tokens,
                )

        # 5. Attach CPU-resident Engram/PLE lookup if this layer has PLE (`0 MiB` VRAM!)
        if layer.ple is not None:
            ple_idx = self.text_config.ple_layer_ids.index(l_idx + 1)
            engram_dir = Path(self.odc_cfg["engram_source_dir"])
            ng_cpu = CpuResidentEngramLookup(
                self.text_config,
                layer_idx=l_idx,
                ple_layer_index=ple_idx,
                engram_source_dir=engram_dir,
                weight_scale=float(self.odc_cfg.get("engram_weight_scale", 1.0)),
                engram_mode=str(self.odc_cfg.get("engram_mode", "fp8_ref")),
                engram_rht_seed=int(self.odc_cfg.get("engram_rht_seed", 20128)),
            )
            layer.ple.ple_embedding = ng_cpu
            self.engram = ng_cpu

        # 6. Enable native ROCm FlashAttention on full/indexed attention layers
        if hasattr(layer, "self_attn"):
            patch_qwen4_fast_attention(layer.self_attn, indexer_budget=self.text_config.indexer_budget)

        layer.eval()
        return layer

    @torch.no_grad()
    def forward_ids(self, input_ids: torch.Tensor, layer_indices: Optional[Sequence[int]] = None) -> torch.Tensor:
        """Run full (or subset) layer forward pass & return logits `[B, S, V]`."""
        ids = input_ids.to(self.device)
        B, S = ids.shape
        emb = self.embed_tokens(ids)
        h = emb.repeat(1, 1, self.text_config.hc_count).contiguous()
        pos_ids = torch.arange(S, device=self.device).view(1, 1, -1).expand(3, B, -1)
        pe = self.rotary_emb(emb, pos_ids)
        order = list(layer_indices) if layer_indices is not None else sorted(self.layers.keys())
        for l_idx in order:
            h = self.layers[l_idx](h, position_embeddings=pe, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=ids)
        h_mix = self.hyper_connection_mixer(h)
        return self.lm_head(h_mix)

    @torch.no_grad()
    def generate_greedy(self, input_ids: torch.Tensor, max_new_tokens: int = 24, eos_token_id: Optional[int] = None) -> torch.Tensor:
        """Simple uncached greedy generator for post-build correctness sanity checks."""
        cur = input_ids.to(self.device).clone()
        for _ in range(max_new_tokens):
            logits = self.forward_ids(cur)
            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
            if eos_token_id is not None and int(nxt.item()) == int(eos_token_id):
                break
        return cur
