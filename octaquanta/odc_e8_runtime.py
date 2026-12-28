"""
odc_e8_runtime.py
=================
Standalone Two-Regime Fused RDNA4 E8/8E8 Voronoi On-Demand Runtime (`ODCE8Model`).

Architecture (ZERO dense decoder-layer weights stored on disk, in RAM, or in VRAM):
  - All 196 decoder-layer `nn.Linear` projections (`2,688.00 MiB` on Qwen3-1.7B) are permanently
    replaced by `nn.Identity()` and stored ONLY as real 24-bit packed E8/8E8 Voronoi codes
    (`uint8 [M, N//8, 3]`) + 1 BF16 `inv_scale` per row (`505.09 MiB` total — `5.32x` smaller!).
  - 3 integer RHT seeds regenerate shared BF16 `Q_1024`, `Q_2048`, `Q_6144` on load (`0` disk bytes).
  - Shared input rotations: `x_attn_rot` computed ONCE for `q, k, v`; `x_mlp_rot` computed ONCE for `gate, up`.
  - Two-Regime Fused Execution:
      * Regime 1 (`N_tok <= 8` decode): `gemv_e8_voronoi_bf16_hip` (register-only, 0 MiB scratch write!)
      * Regime 2 (`N_tok > 8` prefill/batch): `decode_e8_voronoi_bf16_hip` into ONE reusable
        24.00 MiB BF16 scratchpad + fat `hipBLASLt` WMMA GEMM.
  - Fused C++ `F.rms_norm` patch across all `Qwen3RMSNorm` modules.
"""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, Qwen3RotaryEmbedding, apply_rotary_pos_emb

from .e8_fused_hip import (
    decode_e8_voronoi_bf16_hip,
    embed_lookup_int4_g64_bf16_hip,
    embed_lookup_int8_bf16_hip,
    gemv_e8_voronoi_bf16_hip,
    get_e8_suite,
    gptq_e8_voronoi_pack_hip,
    lm_head_int4_g64_bf16_hip,
    lm_head_int8_bf16_hip,
    rht_fwd_bf16_hip,
    rht_inv_bf16_hip,
)
from .odc_hw_backend import HardwareProfile, apply_hardware_env, detect_hardware

PROJ_KEYS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]
HKEY_MAP = {
    "self_attn.q_proj": "x_attn",
    "self_attn.k_proj": "x_attn",
    "self_attn.v_proj": "x_attn",
    "self_attn.o_proj": "x_o",
    "mlp.gate_proj": "x_mlp",
    "mlp.up_proj": "x_mlp",
    "mlp.down_proj": "x_dn",
}
DEFAULT_RHT_SEEDS = {256: 20256, 512: 20512, 1024: 21024, 2048: 22048, 4096: 24096, 6144: 26144, 12288: 212288}


def _sylvester_hadamard(n: int, device: torch.device) -> torch.Tensor:
    assert (n & (n - 1)) == 0 and n >= 1
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.size(0) < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)


def _dct2_ortho(m: int, device: torch.device) -> torch.Tensor:
    if m == 1:
        return torch.ones((1, 1), device=device, dtype=torch.float32)
    k = torch.arange(m, device=device, dtype=torch.float32).unsqueeze(1)
    n = torch.arange(m, device=device, dtype=torch.float32).unsqueeze(0)
    C = torch.cos(math.pi * (n + 0.5) * k / m)
    C[0] *= math.sqrt(1.0 / m)
    C[1:] *= math.sqrt(2.0 / m)
    return C


def make_rht_signs_i8(dim: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int8) * 2 - 1)
    return signs.to(device=device).contiguous()


def rht_factors(dim: int) -> Tuple[int, int]:
    p2 = dim & -dim
    m = dim // p2
    assert m in (1, 3) and p2 in (256, 512, 1024, 2048, 4096), f"Unsupported RHT dim={dim} (m={m}, p2={p2})"
    return m, p2


_HADAMARD_BLK_CACHE: Dict[Tuple[int, str, Optional[int], torch.dtype], torch.Tensor] = {}


def get_hadamard_block(
    block_size: int, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    key = (block_size, device.type, device.index, dtype)
    cached = _HADAMARD_BLK_CACHE.get(key)
    if cached is None:
        cached = _sylvester_hadamard(block_size, device).to(dtype).contiguous()
        _HADAMARD_BLK_CACHE[key] = cached
    return cached


def make_rht_signs_for_dim(
    dim: int, device: torch.device, seed: Optional[int] = None
) -> torch.Tensor:
    use_seed = DEFAULT_RHT_SEEDS.get(dim, 20000 + dim) if seed is None else seed
    return make_rht_signs_i8(dim, use_seed, device)


def rht_block_forward(
    x: torch.Tensor, signs: torch.Tensor, block_size: int = 256
) -> torch.Tensor:
    dim = x.shape[-1]
    assert dim > 0 and (dim % block_size) == 0, f"dim={dim} not divisible by block_size={block_size}"
    assert (block_size & (block_size - 1)) == 0, f"block_size={block_size} must be power of 2"
    H = get_hadamard_block(block_size, x.device, torch.float32)
    s = signs.to(device=x.device, dtype=torch.float32)
    y = (x.float() * s).reshape(*x.shape[:-1], -1, block_size) @ H
    return y.reshape_as(x).to(x.dtype)


def rht_block_inverse(
    x: torch.Tensor, signs: torch.Tensor, block_size: int = 256
) -> torch.Tensor:
    dim = x.shape[-1]
    assert dim > 0 and (dim % block_size) == 0, f"dim={dim} not divisible by block_size={block_size}"
    assert (block_size & (block_size - 1)) == 0, f"block_size={block_size} must be power of 2"
    H = get_hadamard_block(block_size, x.device, torch.float32)
    s = signs.to(device=x.device, dtype=torch.float32)
    y = (x.float().reshape(*x.shape[:-1], -1, block_size) @ H).reshape_as(x) * s
    return y.to(x.dtype)


def rotate_weight_block_rht(
    W: torch.Tensor,
    signs_in: torch.Tensor,
    signs_out: torch.Tensor,
    block_size: int = 256,
) -> torch.Tensor:
    """Compute Q_out @ W @ Q_in^T matrix-free using Block-RHT (default block_size=256)."""
    Wf = W.float()
    W_in = rht_block_forward(Wf, signs_in, block_size)
    return rht_block_forward(W_in.T.contiguous(), signs_out, block_size).T.contiguous()


def make_rht_matrix(dim: int, seed: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    p2 = dim & -dim
    m = dim // p2
    K = torch.kron(_dct2_ortho(m, device), _sylvester_hadamard(p2, device))
    signs = make_rht_signs_i8(dim, seed, device).to(torch.float32)
    return (K * signs.unsqueeze(0)).to(dtype).contiguous()


def patch_qwen3_fused_rmsnorm(model: nn.Module) -> int:
    count = 0
    for mod in model.modules():
        if isinstance(mod, Qwen3RMSNorm):
            eps = mod.variance_epsilon

            def _make_fwd(m, e):
                def _fwd(hidden_states):
                    return F.rms_norm(hidden_states, (m.weight.size(0),), m.weight.to(hidden_states.dtype), e)
                return _fwd

            mod.forward = _make_fwd(mod, eps)
            count += 1
    return count


def _get_proj(layer: nn.Module, key: str) -> nn.Linear:
    grp, nm = key.split(".")
    return getattr(getattr(layer, grp), nm)


def _safe_key(l_idx: int, proj: str) -> str:
    return f"l{l_idx}__{proj.replace('.', '__')}"


@torch.no_grad()
def quantize_embed_int8(w_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization -> (w_i8 [V, d], scale_bf16 [V])."""
    wf = w_bf16.detach().float()
    amax = wf.abs().amax(dim=1).clamp(min=1e-12)
    sc = (amax / 127.0).to(torch.float32)
    w_i8 = (wf / sc.unsqueeze(1)).round().clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return w_i8, sc.to(torch.bfloat16).contiguous()


@torch.no_grad()
def quantize_embed_int4_g64(w_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-64 INT4 packing -> (w_u4 [V, d//2], scales_bf16 [V, d//64])."""
    wf = w_bf16.detach().float()
    V, d = wf.shape
    assert d % 64 == 0, f"Hidden size d={d} must be divisible by 64"
    g_w = wf.view(V, d // 64, 64)
    amax = g_w.abs().amax(dim=2).clamp(min=1e-12)
    sc = (amax / 7.0).to(torch.float32)
    q = (g_w / sc.unsqueeze(2)).round().clamp(-7.0, 7.0).to(torch.int16) + 8  # [1..15]
    q_u8 = q.view(V, d // 2, 2).to(torch.uint8)
    packed = (q_u8[:, :, 0] | (q_u8[:, :, 1] << 4)).contiguous()
    return packed, sc.to(torch.bfloat16).contiguous()


class _CompressedEmbed(nn.Module):
    def __init__(self, odc_ref: "ODCE8Model"):
        super().__init__()
        self._odc = [odc_ref]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        odc = self._odc[0]
        if odc._embed_mode == "int8":
            return embed_lookup_int8_bf16_hip(input_ids, odc.emb_q_weight, odc.emb_q_scale)
        return embed_lookup_int4_g64_bf16_hip(input_ids, odc.emb_q_weight, odc.emb_q_scale)


class _CompressedLMHead(nn.Module):
    def __init__(self, odc_ref: "ODCE8Model"):
        super().__init__()
        self._odc = [odc_ref]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        odc = self._odc[0]
        w = odc.lm_q_weight if odc._embed_untied else odc.emb_q_weight
        sc = odc.lm_q_scale if odc._embed_untied else odc.emb_q_scale
        if odc._embed_mode == "int8":
            return lm_head_int8_bf16_hip(hidden_states, w, sc, odc._scratch_buf)
        return lm_head_int4_g64_bf16_hip(hidden_states, w, sc, odc._scratch_buf)


class ODCE8Model(nn.Module):
    """Standalone Two-Regime Fused E8/8E8 Voronoi On-Demand Qwen3 Model (0 dense layer weights!)."""

    def __init__(
        self,
        skeleton: Qwen3ForCausalLM,
        packed_shards: Dict[str, torch.Tensor],
        inv_scales: Dict[str, torch.Tensor],
        proj_shapes: Dict[str, Tuple[int, int]],
        rht_seeds: Dict[int, int],
        device: torch.device,
        gemv_max_tokens: int = 1,
        embed_quant: Optional[dict] = None,
        core_a: Optional[Dict[str, torch.Tensor]] = None,
        core_b: Optional[Dict[str, torch.Tensor]] = None,
    ):
        super().__init__()
        self.model = skeleton
        self.num_layers = len(skeleton.model.layers)
        self.proj_shapes = {k: tuple(v) for k, v in proj_shapes.items()}
        self.rht_seeds = {int(k): int(v) for k, v in rht_seeds.items()}
        self.device_ref = device
        self.gemv_max_tokens = int(gemv_max_tokens)
        self._embed_mode: Optional[str] = None
        self._embed_meta: Optional[dict] = None
        self._embed_untied: bool = False
        self._has_core: bool = bool(core_a and core_b)

        # Register ONLY compact 24-bit packed uint8 shards + BF16 row scales!
        self._shard_keys = sorted(packed_shards.keys())
        for k in self._shard_keys:
            self.register_buffer(f"pk__{k}", packed_shards[k].contiguous(), persistent=True)
            self.register_buffer(f"sc__{k}", inv_scales[k].to(torch.bfloat16).contiguous(), persistent=True)
            if self._has_core and k in core_a and k in core_b:
                self.register_buffer(f"ca__{k}", core_a[k].to(device=device, dtype=torch.bfloat16).contiguous(), persistent=True)
                self.register_buffer(f"cb__{k}", core_b[k].to(device=device, dtype=torch.bfloat16).contiguous(), persistent=True)

        # Matrix-free Kronecker RHT signs (9 KB total instead of 82 MiB dense Q matrices!)
        dims = sorted({d for shp in self.proj_shapes.values() for d in shp})
        self._rht_signs_i8: Dict[int, torch.Tensor] = {}
        self._rht_factors: Dict[int, Tuple[int, int]] = {}
        for d in dims:
            self._rht_signs_i8[d] = make_rht_signs_i8(d, seed=self.rht_seeds[d], device=device)
            self._rht_factors[d] = rht_factors(d)

        # Single reusable pre-allocated BF16 scratchpad (max M*N = 6144*2048 -> 24.00 MiB!)
        max_numel = max(m * n for m, n in self.proj_shapes.values())
        self._scratch_buf = torch.empty((max_numel,), device=device, dtype=torch.bfloat16)

        # Delete ALL dense linear weights permanently and patch layer forwards
        for l, lyr in enumerate(self.model.model.layers):
            lyr.self_attn.q_proj = nn.Identity()
            lyr.self_attn.k_proj = nn.Identity()
            lyr.self_attn.v_proj = nn.Identity()
            lyr.self_attn.o_proj = nn.Identity()
            lyr.mlp.gate_proj = nn.Identity()
            lyr.mlp.up_proj = nn.Identity()
            lyr.mlp.down_proj = nn.Identity()
            self._patch_layer(lyr, l)

        patch_qwen3_fused_rmsnorm(self.model)

        if embed_quant is not None:
            self._install_embed_quant(embed_quant)

    def _install_embed_quant(self, embed_quant: dict) -> None:
        mode = str(embed_quant["mode"])
        assert mode in ("int8", "int4_g64"), f"Unsupported embed_quant mode: {mode}"
        self._embed_mode = mode
        self._embed_untied = ("lm_weight" in embed_quant and embed_quant["lm_weight"] is not None)
        self._embed_meta = {
            "mode": mode,
            "vocab_size": int(embed_quant["vocab_size"]),
            "hidden_size": int(embed_quant["hidden_size"]),
            "untied": self._embed_untied,
        }
        self.register_buffer("emb_q_weight", embed_quant["weight"].to(self.device_ref).contiguous(), persistent=True)
        self.register_buffer("emb_q_scale", embed_quant["scale"].to(self.device_ref, dtype=torch.bfloat16).contiguous(), persistent=True)
        if self._embed_untied:
            self.register_buffer("lm_q_weight", embed_quant["lm_weight"].to(self.device_ref).contiguous(), persistent=True)
            self.register_buffer("lm_q_scale", embed_quant["lm_scale"].to(self.device_ref, dtype=torch.bfloat16).contiguous(), persistent=True)
        self.model.model.embed_tokens = _CompressedEmbed(self)
        self.model.lm_head = _CompressedLMHead(self)

    @torch.no_grad()
    def compress_embeddings(self, mode: str) -> dict:
        """Compress embed_tokens (and untied lm_head if present) in place and free BF16 tables."""
        assert mode in ("int8", "int4_g64"), f"Unsupported mode: {mode}"
        assert self._embed_mode is None, "Embeddings already compressed"
        w_bf = self.model.model.embed_tokens.weight.detach()
        V, d = w_bf.shape
        q_fn = quantize_embed_int8 if mode == "int8" else quantize_embed_int4_g64
        wq, sc = q_fn(w_bf)
        eq = {
            "mode": mode,
            "weight": wq,
            "scale": sc,
            "vocab_size": V,
            "hidden_size": d,
        }
        tie_emb = bool(getattr(self.model.config, "tie_word_embeddings", False))
        if not tie_emb and hasattr(self.model.lm_head, "weight") and self.model.lm_head.weight is not None:
            lwq, lsc = q_fn(self.model.lm_head.weight.detach())
            eq["lm_weight"] = lwq
            eq["lm_scale"] = lsc
        self._install_embed_quant(eq)
        del w_bf
        gc.collect()
        torch.cuda.empty_cache()
        emb_mib = round(self.embed_bytes() / (1024 ** 2), 2)
        return {"mode": mode, "embed_quant_mib": emb_mib, "untied": self._embed_untied}

    def _proj_from_xrot(self, x_rot_2d: torch.Tensor, l_idx: int, proj: str) -> torch.Tensor:
        M, N = self.proj_shapes[proj]
        sk = _safe_key(l_idx, proj)
        pk = getattr(self, f"pk__{sk}")
        sc = getattr(self, f"sc__{sk}")
        n_tok = x_rot_2d.size(0)
        if n_tok <= self.gemv_max_tokens:
            # Regime 1: Zero-materialization register-only fused GEMV (0 MiB scratch write!)
            y_rot = gemv_e8_voronoi_bf16_hip(x_rot_2d, pk, sc, M, N)
        else:
            # Regime 2: Fused 24-bit unpack -> reusable 24 MiB scratchpad + WMMA GEMM
            w_view = self._scratch_buf[: M * N].view(M, N)
            decode_e8_voronoi_bf16_hip(pk, sc, M, N, out_bf16=w_view)
            y_rot = F.linear(x_rot_2d, w_view)
        m_f, p2_f = self._rht_factors[M]
        return rht_inv_bf16_hip(y_rot, self._rht_signs_i8[M], m_f, p2_f)

    def _add_core(self, out_2d: torch.Tensor, x_unrot_2d: torch.Tensor, l_idx: int, proj: str) -> torch.Tensor:
        if not self._has_core:
            return out_2d
        sk = _safe_key(l_idx, proj)
        ca = getattr(self, f"ca__{sk}", None)
        if ca is None:
            return out_2d
        cb = getattr(self, f"cb__{sk}")
        return out_2d + F.linear(F.linear(x_unrot_2d, cb), ca)

    def _patch_layer(self, lyr: nn.Module, l_idx: int) -> None:
        parent = self
        cfg = self.model.config
        n_q = cfg.num_attention_heads
        n_kv = cfg.num_key_value_heads
        hd = cfg.head_dim
        d = cfg.hidden_size
        d_ff = cfg.intermediate_size
        s_d = self._rht_signs_i8[d]
        m_d, p2_d = self._rht_factors[d]
        s_dff = self._rht_signs_i8[d_ff]
        m_dff, p2_dff = self._rht_factors[d_ff]

        def _attn_fwd(
            hidden_states,
            position_embeddings,
            attention_mask=None,
            past_key_values=None,
            cache_position=None,
            **kwargs,
        ):
            B, S, _ = hidden_states.shape
            x2 = hidden_states.to(torch.bfloat16).reshape(-1, d)
            # Shared matrix-free input RHT computed ONCE for q, k, v!
            x_rot = rht_fwd_bf16_hip(x2, s_d, m_d, p2_d)
            q = parent._add_core(parent._proj_from_xrot(x_rot, l_idx, "self_attn.q_proj"), x2, l_idx, "self_attn.q_proj").view(B, S, n_q, hd)
            k = parent._add_core(parent._proj_from_xrot(x_rot, l_idx, "self_attn.k_proj"), x2, l_idx, "self_attn.k_proj").view(B, S, n_kv, hd)
            v = parent._add_core(parent._proj_from_xrot(x_rot, l_idx, "self_attn.v_proj"), x2, l_idx, "self_attn.v_proj").view(B, S, n_kv, hd)
            # Contiguous QK-Norm (Qwen3 architecture)
            q = lyr.self_attn.q_norm(q).transpose(1, 2)
            k = lyr.self_attn.k_norm(k).transpose(1, 2)
            v = v.transpose(1, 2)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if past_key_values is not None:
                k, v = past_key_values.update(k, v, l_idx, {"sin": sin, "cos": cos, "cache_position": cache_position})
            is_c = (S > 1) and (attention_mask is None)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, is_causal=is_c, enable_gqa=True)
            a2 = a.transpose(1, 2).contiguous().view(-1, d)
            o_rot = rht_fwd_bf16_hip(a2, s_d, m_d, p2_d)
            out = parent._add_core(parent._proj_from_xrot(o_rot, l_idx, "self_attn.o_proj"), a2, l_idx, "self_attn.o_proj").view(B, S, d)
            return out, None

        def _mlp_fwd(x):
            orig_shape = x.shape[:-1]
            x2 = x.to(torch.bfloat16).reshape(-1, d)
            # Shared matrix-free input RHT computed ONCE for gate, up!
            x_rot = rht_fwd_bf16_hip(x2, s_d, m_d, p2_d)
            g = parent._add_core(parent._proj_from_xrot(x_rot, l_idx, "mlp.gate_proj"), x2, l_idx, "mlp.gate_proj")
            u = parent._add_core(parent._proj_from_xrot(x_rot, l_idx, "mlp.up_proj"), x2, l_idx, "mlp.up_proj")
            act = F.silu(g) * u
            act_rot = rht_fwd_bf16_hip(act, s_dff, m_dff, p2_dff)
            out = parent._add_core(parent._proj_from_xrot(act_rot, l_idx, "mlp.down_proj"), act, l_idx, "mlp.down_proj")
            return out.view(*orig_shape, d)

        lyr.self_attn.forward = _attn_fwd
        lyr.mlp.forward = _mlp_fwd

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    @torch.no_grad()
    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)

    @torch.no_grad()
    def benchmark_decode_all_layers(self, iters: int = 5) -> dict:
        """Benchmark fused 24-bit Voronoi unpack across all 196 projections (all 28 layers)."""
        # Warmup
        for l in range(self.num_layers):
            for pk in PROJ_KEYS:
                M, N = self.proj_shapes[pk]
                sk = _safe_key(l, pk)
                decode_e8_voronoi_bf16_hip(getattr(self, f"pk__{sk}"), getattr(self, f"sc__{sk}"), M, N, out_bf16=self._scratch_buf[: M * N].view(M, N))
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            for l in range(self.num_layers):
                for pk in PROJ_KEYS:
                    M, N = self.proj_shapes[pk]
                    sk = _safe_key(l, pk)
                    decode_e8_voronoi_bf16_hip(getattr(self, f"pk__{sk}"), getattr(self, f"sc__{sk}"), M, N, out_bf16=self._scratch_buf[: M * N].view(M, N))
        torch.cuda.synchronize()
        total_ms = ((time.perf_counter() - t0) * 1000.0) / iters
        return {
            "total_28L_decode_ms": round(total_ms, 2),
            "per_layer_decode_us": round(total_ms * 1000.0 / self.num_layers, 1),
        }

    def packed_body_bytes(self) -> int:
        tot = 0
        for k in self._shard_keys:
            tot += getattr(self, f"pk__{k}").numel()
            tot += getattr(self, f"sc__{k}").numel() * 2
            if self._has_core and hasattr(self, f"ca__{k}"):
                tot += getattr(self, f"ca__{k}").numel() * 2
                tot += getattr(self, f"cb__{k}").numel() * 2
        return tot

    def embed_bytes(self) -> int:
        if self._embed_mode is not None:
            tot = self.emb_q_weight.numel() + self.emb_q_scale.numel() * 2
            if self._embed_untied:
                tot += self.lm_q_weight.numel() + self.lm_q_scale.numel() * 2
            return tot
        tot = self.model.model.embed_tokens.weight.numel() * 2
        if not bool(getattr(self.model.config, "tie_word_embeddings", False)) and hasattr(self.model.lm_head, "weight"):
            tot += self.model.lm_head.weight.numel() * 2
        return tot

    def save_checkpoint(self, path: Path) -> dict:
        non_layer_sd = {}
        dense_found = []
        tie_emb = bool(getattr(self.model.config, "tie_word_embeddings", False))
        for k, v in self.model.state_dict().items():
            if "model.layers." in k and any(p in k for p in (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.", ".gate_proj.", ".up_proj.", ".down_proj.")):
                dense_found.append(k)
            elif (tie_emb or self._embed_mode is not None) and k == "lm_head.weight":
                continue
            elif self._embed_mode is not None and k == "model.embed_tokens.weight":
                continue
            else:
                non_layer_sd[k] = v.detach().cpu()
        assert len(dense_found) == 0, f"Refusing to save dense layer keys: {dense_found[:5]}"

        packed_sd = {k: getattr(self, f"pk__{k}").detach().cpu() for k in self._shard_keys}
        scales_sd = {k: getattr(self, f"sc__{k}").detach().cpu() for k in self._shard_keys}
        payload = {
            "format": "odc_e8_voronoi_3bit_v1",
            "config_dict": self.model.config.to_dict(),
            "proj_shapes": self.proj_shapes,
            "rht_seeds": self.rht_seeds,
            "non_layer_state_dict": non_layer_sd,
            "packed_shards": packed_sd,
            "inv_scales": scales_sd,
        }
        if self._embed_mode is not None:
            eq_save = {
                "mode": self._embed_meta["mode"],
                "vocab_size": self._embed_meta["vocab_size"],
                "hidden_size": self._embed_meta["hidden_size"],
                "weight": self.emb_q_weight.detach().cpu(),
                "scale": self.emb_q_scale.detach().cpu(),
            }
            if self._embed_untied:
                eq_save["lm_weight"] = self.lm_q_weight.detach().cpu()
                eq_save["lm_scale"] = self.lm_q_scale.detach().cpu()
            payload["embed_quant"] = eq_save
        if self._has_core:
            payload["core_a"] = {k: getattr(self, f"ca__{k}").detach().cpu() for k in self._shard_keys if hasattr(self, f"ca__{k}")}
            payload["core_b"] = {k: getattr(self, f"cb__{k}").detach().cpu() for k in self._shard_keys if hasattr(self, f"cb__{k}")}
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, str(path))
        file_mib = round(path.stat().st_size / (1024 ** 2), 2)
        body_mib = round(self.packed_body_bytes() / (1024 ** 2), 2)
        emb_mib = round(self.embed_bytes() / (1024 ** 2), 2)
        return {
            "path": str(path),
            "file_mib": file_mib,
            "packed_body_mib": body_mib,
            "embed_mib": emb_mib,
            "embed_mode": self._embed_mode or "bf16",
            "dense_layer_keys": 0,
        }

    @classmethod
    def load_checkpoint(
        cls,
        path: Path,
        device: "torch.device | str | None" = "auto",
        gemv_max_tokens: int = 1,
    ) -> "ODCE8Model":
        """Load ONLY packed 24-bit E8 shards + embeddings/norms using meta skeleton (0 dense alloc!)."""
        if device is None or (isinstance(device, str) and device.lower() == "auto"):
            hw_profile = detect_hardware("auto")
            apply_hardware_env(hw_profile)
            dev = torch.device(hw_profile.device_str)
        elif isinstance(device, str):
            hw_profile = detect_hardware(device)
            apply_hardware_env(hw_profile)
            dev = torch.device(device)
        else:
            dev = device
            hw_profile = detect_hardware(str(dev))
            apply_hardware_env(hw_profile)
        suite = get_e8_suite()

        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        assert payload["format"] == "odc_e8_voronoi_3bit_v1"
        cfg = Qwen3Config.from_dict(payload["config_dict"])
        cfg._attn_implementation = "sdpa"
        embed_quant = payload.get("embed_quant")

        with torch.device("meta"):
            skeleton = Qwen3ForCausalLM(cfg)
            # Delete ALL 196 dense linear modules while still on meta (0 bytes ever allocated!)
            for lyr in skeleton.model.layers:
                lyr.self_attn.q_proj = nn.Identity()
                lyr.self_attn.k_proj = nn.Identity()
                lyr.self_attn.v_proj = nn.Identity()
                lyr.self_attn.o_proj = nn.Identity()
                lyr.mlp.gate_proj = nn.Identity()
                lyr.mlp.up_proj = nn.Identity()
                lyr.mlp.down_proj = nn.Identity()
            if embed_quant is not None:
                # Delete the 594 MiB BF16 embedding & lm_head while still on meta!
                skeleton.model.embed_tokens = nn.Identity()
                skeleton.lm_head = nn.Identity()

        skeleton.to_empty(device=dev)
        # Re-materialize rotary buffers cleanly on real device (meta left inv_freq uninitialized)
        skeleton.model.rotary_emb = Qwen3RotaryEmbedding(config=cfg, device=dev)
        missing, unexpected = skeleton.load_state_dict(payload["non_layer_state_dict"], strict=False)
        tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
        if embed_quant is not None:
            missing = [k for k in missing if k not in ("model.embed_tokens.weight", "lm_head.weight")]
        elif tie_emb:
            missing = [k for k in missing if k != "lm_head.weight"]
        assert len(missing) == 0, f"Missing non-layer keys: {missing}"
        assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"
        if embed_quant is None:
            skeleton.tie_weights()
        target_dtype = hw_profile.compute_dtype if dev.type == "cuda" else torch.float32
        skeleton = skeleton.to(device=dev, dtype=target_dtype).eval()

        packed_g = {k: v.to(dev) for k, v in payload["packed_shards"].items()}
        scales_g = {k: v.to(dev) for k, v in payload["inv_scales"].items()}
        core_a = payload.get("core_a")
        core_b = payload.get("core_b")
        inst = cls(
            skeleton=skeleton,
            packed_shards=packed_g,
            inv_scales=scales_g,
            proj_shapes=payload["proj_shapes"],
            rht_seeds=payload["rht_seeds"],
            device=dev,
            gemv_max_tokens=gemv_max_tokens,
            embed_quant=embed_quant,
            core_a=core_a,
            core_b=core_b,
        ).eval()
        inst.hw_profile = hw_profile
        inst.kernel_status = suite.status
        return inst


@torch.no_grad()
def convert_qwen3_to_odc_e8(
    source_model: Qwen3ForCausalLM,
    calib_chunks: torch.Tensor,
    c_opt: float = 1.80,
    damp_rel: float = 0.01,
    batch_size: int = 4,
) -> Tuple[ODCE8Model, dict]:
    """Convert pre-trained Qwen3ForCausalLM -> standalone 24-bit E8/8E8 Voronoi ODCE8Model."""
    t0 = time.perf_counter()
    device = next(source_model.parameters()).device
    n_layers = len(source_model.model.layers)

    # 1. Collect exact calibration Grams and offload to CPU RAM
    grams_gpu: List[Dict[str, torch.Tensor]] = [{} for _ in range(n_layers)]
    hooks = []

    def mk(l_idx: int, name: str):
        def _fn(mod, inp, out):
            x2 = inp[0].detach().float().reshape(-1, inp[0].size(-1))
            if name not in grams_gpu[l_idx]:
                grams_gpu[l_idx][name] = x2.T @ x2
            else:
                grams_gpu[l_idx][name].addmm_(x2.T, x2)
        return _fn

    for l, lyr in enumerate(source_model.model.layers):
        hooks.append(lyr.self_attn.q_proj.register_forward_hook(mk(l, "x_attn")))
        hooks.append(lyr.self_attn.o_proj.register_forward_hook(mk(l, "x_o")))
        hooks.append(lyr.mlp.gate_proj.register_forward_hook(mk(l, "x_mlp")))
        hooks.append(lyr.mlp.down_proj.register_forward_hook(mk(l, "x_dn")))
    try:
        for i in range(0, calib_chunks.size(0), batch_size):
            source_model(calib_chunks[i : i + batch_size].to(device))
    finally:
        for h in hooks:
            h.remove()
    grams_cpu = [{k: v.cpu() for k, v in d.items()} for d in grams_gpu]
    del grams_gpu
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Precompute RHT matrices per dim
    proj_shapes = {pk: tuple(_get_proj(source_model.model.layers[0], pk).weight.shape) for pk in PROJ_KEYS}
    dims = sorted({d for shp in proj_shapes.values() for d in shp})
    rht_seeds = {d: DEFAULT_RHT_SEEDS.get(d, 20000 + d) for d in dims}
    rht_f32 = {d: make_rht_matrix(d, seed=rht_seeds[d], device=device, dtype=torch.float32) for d in dims}

    # 3. Quantize & 24-bit pack all 196 projections via fused HIP kernel
    packed_shards: Dict[str, torch.Tensor] = {}
    inv_scales: Dict[str, torch.Tensor] = {}
    rel_errs = []
    t_q = time.perf_counter()

    for l, lyr in enumerate(source_model.model.layers):
        for pk in PROJ_KEYS:
            W_orig = _get_proj(lyr, pk).weight.detach().float()
            M, N = W_orig.shape
            H = grams_cpu[l][HKEY_MAP[pk]].to(device, dtype=torch.float32)
            Q_M, Q_N = rht_f32[M], rht_f32[N]

            W_rot = Q_M @ W_orig @ Q_N.T
            row_std = W_rot.std(dim=1, keepdim=True).clamp(min=1e-8)
            c_scale = c_opt / row_std
            inv_sc = (1.0 / c_scale).squeeze(1).to(torch.bfloat16).contiguous()

            H_rot = Q_N @ H @ Q_N.T
            H_rot = 0.5 * (H_rot + H_rot.T)
            damp = damp_rel * (H_rot.diag().mean().item() + 1e-8)
            H_rot.diagonal().add_(damp)
            L_h = torch.linalg.cholesky(H_rot)
            H_inv = torch.cholesky_inverse(L_h)
            U = torch.linalg.cholesky(0.5 * (H_inv + H_inv.T), upper=True)
            del L_h, H_inv

            Q_rot, pk_u8 = gptq_e8_voronoi_pack_hip(W_rot, U, c_scale, H_rot=H_rot)
            del H_rot
            W_hat = Q_M.T @ Q_rot @ Q_N
            dW = W_hat - W_orig
            y_sq = (W_orig @ H * W_orig).sum().item()
            e_sq = (dW @ H * dW).sum().item()
            rel_errs.append(math.sqrt(max(0.0, e_sq) / max(1e-12, y_sq)))

            sk = _safe_key(l, pk)
            packed_shards[sk] = pk_u8
            inv_scales[sk] = inv_sc
            del H, U, W_rot, Q_rot

    pack_sec = round(time.perf_counter() - t_q, 2)
    del rht_f32, grams_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # Build skeleton from non-layer state_dict ONLY (0 dense weights carried over!)
    cfg = source_model.config
    non_layer_sd = {
        k: v.detach().cpu()
        for k, v in source_model.state_dict().items()
        if not ("model.layers." in k and any(p in k for p in (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.", ".gate_proj.", ".up_proj.", ".down_proj.")))
    }
    with torch.device("meta"):
        skeleton = Qwen3ForCausalLM(cfg)
        for lyr in skeleton.model.layers:
            lyr.self_attn.q_proj = nn.Identity()
            lyr.self_attn.k_proj = nn.Identity()
            lyr.self_attn.v_proj = nn.Identity()
            lyr.self_attn.o_proj = nn.Identity()
            lyr.mlp.gate_proj = nn.Identity()
            lyr.mlp.up_proj = nn.Identity()
            lyr.mlp.down_proj = nn.Identity()
    skeleton.to_empty(device=device)
    skeleton.model.rotary_emb = Qwen3RotaryEmbedding(config=cfg, device=device)
    skeleton.load_state_dict(non_layer_sd, strict=False)
    skeleton.tie_weights()
    skeleton = skeleton.to(device=device, dtype=torch.bfloat16).eval()

    odc_model = ODCE8Model(
        skeleton=skeleton,
        packed_shards=packed_shards,
        inv_scales=inv_scales,
        proj_shapes=proj_shapes,
        rht_seeds=rht_seeds,
        device=device,
    ).eval()

    stats = {
        "c_opt": c_opt,
        "pack_sec": pack_sec,
        "total_convert_sec": round(time.perf_counter() - t0, 2),
        "packed_body_mib": round(odc_model.packed_body_bytes() / (1024 ** 2), 2),
        "mean_rel_out_err_pct": round(100.0 * sum(rel_errs) / len(rel_errs), 3),
        "max_rel_out_err_pct": round(100.0 * max(rel_errs), 3),
    }
    return odc_model, stats


# =============================================================================
# Static-KV HIP Graph Generators (ODC-E8 & Dense Qwen3 side-by-side)
# =============================================================================

def _build_rope_cache(cfg: Qwen3Config, max_seq: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    rotary = Qwen3RotaryEmbedding(config=cfg, device=device)
    pos = torch.arange(max_seq, device=device, dtype=torch.long).unsqueeze(0)
    dummy = torch.empty((1, max_seq, cfg.hidden_size), device=device, dtype=torch.bfloat16)
    cos, sin = rotary(dummy, pos)
    return cos[0].to(torch.bfloat16).contiguous(), sin[0].to(torch.bfloat16).contiguous()


def _qwen3_rms(x: torch.Tensor, norm_mod: Qwen3RMSNorm) -> torch.Tensor:
    return F.rms_norm(x, (norm_mod.weight.size(0),), norm_mod.weight.to(x.dtype), norm_mod.variance_epsilon)


class _BaseQwen3HipGraphGenerator:
    """Shared static-KV + HIP-Graph decode engine for both ODCE8Model and Dense Qwen3."""

    def __init__(self, model: Qwen3ForCausalLM, batch_size: int, max_seq: int, device: torch.device):
        self.qwen = model
        self.cfg = model.config
        self.B = int(batch_size)
        self.max_seq = int(max_seq)
        self.device = device
        self.n_layers = self.cfg.num_hidden_layers
        self.d = self.cfg.hidden_size
        self.d_ff = self.cfg.intermediate_size
        self.n_q = self.cfg.num_attention_heads
        self.n_kv = self.cfg.num_key_value_heads
        self.hd = self.cfg.head_dim

        self.cos_all, self.sin_all = _build_rope_cache(self.cfg, self.max_seq, device)
        self.k_cache = torch.zeros((self.n_layers, self.B, self.n_kv, self.max_seq, self.hd), device=device, dtype=torch.bfloat16)
        self.v_cache = torch.zeros((self.n_layers, self.B, self.n_kv, self.max_seq, self.hd), device=device, dtype=torch.bfloat16)
        self.tok_buf = torch.zeros((self.B, 1), device=device, dtype=torch.long)
        self.pos_buf = torch.zeros((1,), device=device, dtype=torch.long)
        self.valid_start_buf = torch.zeros((self.B,), device=device, dtype=torch.long)
        self.seq_arange = torch.arange(self.max_seq, device=device, dtype=torch.long)
        self.logits_out = torch.empty((self.B, self.cfg.vocab_size), device=device, dtype=torch.bfloat16)
        self.next_tok_buf = torch.empty((self.B,), device=device, dtype=torch.long)
        self.graph: Optional[torch.cuda.CUDAGraph] = None

    def _run_layer_proj(self, x_rot_2d: torch.Tensor, l_idx: int, proj: str) -> torch.Tensor:
        raise NotImplementedError

    def _layer_forward(
        self,
        h: torch.Tensor,
        l_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        is_causal: bool,
        is_decode: bool,
        prefill_len: int = 0,
        b_slice: Optional[slice] = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def _decode_step_eager(self) -> None:
        h = self.qwen.model.embed_tokens(self.tok_buf).to(torch.bfloat16)  # [B, 1, d]
        real_pos = (self.pos_buf - self.valid_start_buf).clamp(min=0)  # [B]
        cos = self.cos_all.index_select(0, real_pos).unsqueeze(1)  # [B, 1, hd]
        sin = self.sin_all.index_select(0, real_pos).unsqueeze(1)
        seq_row = self.seq_arange.unsqueeze(0)  # [1, max_seq]
        attn_mask = (seq_row >= self.valid_start_buf.unsqueeze(1)) & (seq_row <= self.pos_buf)
        attn_mask = attn_mask.view(self.B, 1, 1, self.max_seq)
        for l_idx in range(self.n_layers):
            h = self._layer_forward(h, l_idx, cos, sin, attn_mask=attn_mask, is_causal=False, is_decode=True)
        h = _qwen3_rms(h, self.qwen.model.norm)
        self.logits_out.copy_(self.qwen.lm_head(h[:, 0, :]))
        torch.argmax(self.logits_out, dim=-1, out=self.next_tok_buf)

    @torch.no_grad()
    def capture(self, warmup: int = 3) -> None:
        self.pos_buf.zero_()
        self.tok_buf.zero_()
        self.valid_start_buf.zero_()
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(warmup):
                self._decode_step_eager()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._decode_step_eager()
        torch.cuda.synchronize(self.device)
        self.graph = g

    @torch.no_grad()
    def prefill(
        self,
        prompt_ids: torch.Tensor,
        valid_starts: Optional[torch.Tensor] = None,
        prefill_micro_batch: int = 8,
    ) -> torch.Tensor:
        """Prefill prompt_ids [B, S] into static KV cache (micro-batched); returns first generated token [B]."""
        B, S = prompt_ids.shape
        assert B == self.B and S < self.max_seq
        if valid_starts is None:
            self.valid_start_buf.zero_()
        else:
            self.valid_start_buf.copy_(valid_starts.to(self.device, dtype=torch.long))

        first_toks = torch.empty((B,), device=self.device, dtype=torch.long)
        s_pos = torch.arange(S, device=self.device, dtype=torch.long)
        q_pos = s_pos.view(1, 1, S, 1)
        k_pos = s_pos.view(1, 1, 1, S)
        causal_base = (k_pos <= q_pos)

        mb = max(1, int(prefill_micro_batch))
        for b0 in range(0, B, mb):
            b1 = min(B, b0 + mb)
            bs = slice(b0, b1)
            h = self.qwen.model.embed_tokens(prompt_ids[bs]).to(torch.bfloat16)
            if valid_starts is None:
                cos = self.cos_all[:S].unsqueeze(0)
                sin = self.sin_all[:S].unsqueeze(0)
                mask = None
                is_c = True
            else:
                vs_mb = self.valid_start_buf[bs]
                pos_mb = (s_pos.unsqueeze(0) - vs_mb.unsqueeze(1)).clamp(min=0)
                cos = self.cos_all[pos_mb]  # [mb, S, hd]
                sin = self.sin_all[pos_mb]
                # NaN-free causal + left-pad mask: pad queries attend to themselves safely
                mask = (causal_base & (k_pos >= vs_mb.view(-1, 1, 1, 1))) | (k_pos == q_pos)
                is_c = False
            for l_idx in range(self.n_layers):
                h = self._layer_forward(
                    h, l_idx, cos, sin, attn_mask=mask, is_causal=is_c, is_decode=False, prefill_len=S, b_slice=bs
                )
            h_last = _qwen3_rms(h[:, -1:, :], self.qwen.model.norm)
            logits = self.qwen.lm_head(h_last[:, 0, :])
            first_toks[bs] = torch.argmax(logits, dim=-1)
        return first_toks

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int, prefill_micro_batch: int = 8) -> Tuple[torch.Tensor, dict]:
        """Greedy decode via captured HIP Graph. Returns (full_ids [B, S+max_new], timing_dict)."""
        if self.graph is None:
            self.capture()
        prompt_g = prompt_ids.to(self.device, dtype=torch.long)
        B, S = prompt_g.shape
        assert B == self.B and S + max_new_tokens <= self.max_seq
        out_tokens = torch.empty((B, max_new_tokens), device=self.device, dtype=torch.long)

        torch.cuda.synchronize(self.device)
        t_prefill_0 = time.perf_counter()
        first_tok = self.prefill(prompt_g, valid_starts=None, prefill_micro_batch=prefill_micro_batch)
        out_tokens[:, 0] = first_tok
        self.tok_buf[:, 0].copy_(first_tok)
        torch.cuda.synchronize(self.device)
        prefill_ms = (time.perf_counter() - t_prefill_0) * 1000.0

        t_dec_0 = time.perf_counter()
        for step in range(1, max_new_tokens):
            self.pos_buf.fill_(S + step - 1)
            self.graph.replay()
            out_tokens[:, step].copy_(self.next_tok_buf)
            self.tok_buf[:, 0].copy_(self.next_tok_buf)
        torch.cuda.synchronize(self.device)
        decode_ms = (time.perf_counter() - t_dec_0) * 1000.0

        total_ms = prefill_ms + decode_ms
        decode_steps = max(1, max_new_tokens - 1)
        stats = {
            "batch_size": B,
            "prompt_len": S,
            "new_tokens": max_new_tokens,
            "prefill_ms": round(prefill_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "decode_tok_s": round((B * decode_steps) / max(1e-6, decode_ms / 1000.0), 2),
            "e2e_tok_s": round((B * max_new_tokens) / max(1e-6, total_ms / 1000.0), 2),
        }
        return torch.cat([prompt_g, out_tokens], dim=1), stats

    @torch.no_grad()
    def generate_batch_padded(
        self,
        prompt_id_lists: List[List[int]],
        max_new_tokens: int,
        pad_id: int,
        stop_ids: set,
        prefill_micro_batch: int = 8,
    ) -> Tuple[List[List[int]], dict]:
        """Left-padded variable-length greedy batch decode with early EOS stopping."""
        if self.graph is None:
            self.capture()
        B = len(prompt_id_lists)
        assert B == self.B, f"Expected batch {self.B}, got {B}"
        S = max(len(p) for p in prompt_id_lists)
        assert S + max_new_tokens <= self.max_seq, f"S={S} + max_new={max_new_tokens} > max_seq={self.max_seq}"

        prompt_cpu = torch.full((B, S), pad_id, dtype=torch.long)
        valid_starts_cpu = torch.zeros((B,), dtype=torch.long)
        for i, seq in enumerate(prompt_id_lists):
            vs = S - len(seq)
            valid_starts_cpu[i] = vs
            prompt_cpu[i, vs:] = torch.tensor(seq, dtype=torch.long)

        prompt_g = prompt_cpu.to(self.device)
        vs_g = valid_starts_cpu.to(self.device)
        out_tokens = torch.full((B, max_new_tokens), pad_id, device=self.device, dtype=torch.long)
        stop_t = torch.tensor(sorted(stop_ids), device=self.device, dtype=torch.long) if stop_ids else None
        finished = torch.zeros((B,), device=self.device, dtype=torch.bool)

        torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()
        first_tok = self.prefill(prompt_g, valid_starts=vs_g, prefill_micro_batch=prefill_micro_batch)
        out_tokens[:, 0] = first_tok
        self.tok_buf[:, 0].copy_(first_tok)
        if stop_t is not None:
            finished |= torch.isin(first_tok, stop_t)
        torch.cuda.synchronize(self.device)
        prefill_ms = (time.perf_counter() - t_start) * 1000.0

        t_dec_0 = time.perf_counter()
        steps_run = 1
        for step in range(1, max_new_tokens):
            self.pos_buf.fill_(S + step - 1)
            self.graph.replay()
            out_tokens[:, step].copy_(self.next_tok_buf)
            self.tok_buf[:, 0].copy_(self.next_tok_buf)
            steps_run += 1
            if stop_t is not None:
                finished |= torch.isin(self.next_tok_buf, stop_t)
                if (step + 1) % 16 == 0 and bool(finished.all().item()):
                    break
        torch.cuda.synchronize(self.device)
        decode_ms = (time.perf_counter() - t_dec_0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        raw_lists = out_tokens[:, :steps_run].cpu().tolist()
        trimmed: List[List[int]] = []
        eos_stopped = 0
        total_real_toks = 0
        for row in raw_lists:
            cut = len(row)
            for idx, tid in enumerate(row):
                if tid in stop_ids:
                    cut = idx
                    eos_stopped += 1
                    break
            seq_out = row[:cut]
            trimmed.append(seq_out)
            total_real_toks += len(seq_out)

        stats = {
            "batch_size": B,
            "max_prompt_len": S,
            "steps_run": steps_run,
            "eos_stopped": eos_stopped,
            "total_generated_tokens": total_real_toks,
            "prefill_ms": round(prefill_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "total_ms": round(total_ms, 2),
            "effective_e2e_tok_s": round(total_real_toks / max(1e-6, total_ms / 1000.0), 2),
            "padded_decode_tok_s": round((B * max(1, steps_run - 1)) / max(1e-6, decode_ms / 1000.0), 2),
        }
        return trimmed, stats


class ODCE8HipGraphGenerator(_BaseQwen3HipGraphGenerator):
    """Static-KV + HIP-Graph generator for standalone ODCE8Model (matrix-free RHT + two-regime E8)."""

    def __init__(self, odc_model: ODCE8Model, batch_size: int, max_seq: int = 256):
        self.odc = odc_model
        super().__init__(odc_model.model, batch_size, max_seq, odc_model.device_ref)

    def _layer_forward(
        self,
        h: torch.Tensor,
        l_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        is_causal: bool,
        is_decode: bool,
        prefill_len: int = 0,
        b_slice: Optional[slice] = None,
    ) -> torch.Tensor:
        lyr = self.qwen.model.layers[l_idx]
        s_d = self.odc._rht_signs_i8[self.d]
        m_d, p2_d = self.odc._rht_factors[self.d]
        s_dff = self.odc._rht_signs_i8[self.d_ff]
        m_dff, p2_dff = self.odc._rht_factors[self.d_ff]

        B, S, _ = h.shape
        residual = h
        hn = _qwen3_rms(h, lyr.input_layernorm)
        x2 = hn.reshape(-1, self.d)

        # Shared matrix-free RHT computed ONCE for q, k, v
        x_rot = rht_fwd_bf16_hip(x2, s_d, m_d, p2_d)
        q = self.odc._add_core(self.odc._proj_from_xrot(x_rot, l_idx, "self_attn.q_proj"), x2, l_idx, "self_attn.q_proj").view(B, S, self.n_q, self.hd)
        k = self.odc._add_core(self.odc._proj_from_xrot(x_rot, l_idx, "self_attn.k_proj"), x2, l_idx, "self_attn.k_proj").view(B, S, self.n_kv, self.hd)
        v = self.odc._add_core(self.odc._proj_from_xrot(x_rot, l_idx, "self_attn.v_proj"), x2, l_idx, "self_attn.v_proj").view(B, S, self.n_kv, self.hd)

        # Contiguous QK-Norm BEFORE transpose (avoids HIP Graph launch failure!)
        q = _qwen3_rms(q, lyr.self_attn.q_norm).transpose(1, 2)
        k = _qwen3_rms(k, lyr.self_attn.k_norm).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if is_decode:
            self.k_cache[l_idx].index_copy_(2, self.pos_buf, k)
            self.v_cache[l_idx].index_copy_(2, self.pos_buf, v)
            a = F.scaled_dot_product_attention(
                q, self.k_cache[l_idx], self.v_cache[l_idx],
                attn_mask=attn_mask, is_causal=False, enable_gqa=True,
            )
        else:
            bs = slice(None) if b_slice is None else b_slice
            self.k_cache[l_idx][bs, :, :prefill_len, :].copy_(k)
            self.v_cache[l_idx][bs, :, :prefill_len, :].copy_(v)
            a = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=True,
            )

        a2 = a.transpose(1, 2).contiguous().view(-1, self.d)
        o_rot = rht_fwd_bf16_hip(a2, s_d, m_d, p2_d)
        attn_out = self.odc._add_core(self.odc._proj_from_xrot(o_rot, l_idx, "self_attn.o_proj"), a2, l_idx, "self_attn.o_proj").view(B, S, self.d)
        h = residual + attn_out

        residual = h
        hn = _qwen3_rms(h, lyr.post_attention_layernorm)
        x2 = hn.reshape(-1, self.d)
        # Shared matrix-free RHT computed ONCE for gate, up
        x_rot = rht_fwd_bf16_hip(x2, s_d, m_d, p2_d)
        g = self.odc._add_core(self.odc._proj_from_xrot(x_rot, l_idx, "mlp.gate_proj"), x2, l_idx, "mlp.gate_proj")
        u = self.odc._add_core(self.odc._proj_from_xrot(x_rot, l_idx, "mlp.up_proj"), x2, l_idx, "mlp.up_proj")
        act = F.silu(g) * u
        act_rot = rht_fwd_bf16_hip(act, s_dff, m_dff, p2_dff)
        mlp_out = self.odc._add_core(self.odc._proj_from_xrot(act_rot, l_idx, "mlp.down_proj"), act, l_idx, "mlp.down_proj").view(B, S, self.d)
        return residual + mlp_out


class DenseQwen3HipGraphGenerator(_BaseQwen3HipGraphGenerator):
    """Static-KV + HIP-Graph generator for untouched BF16 Qwen3ForCausalLM (apples-to-apples baseline)."""

    def __init__(self, dense_model: Qwen3ForCausalLM, batch_size: int, max_seq: int = 256):
        device = next(dense_model.parameters()).device
        super().__init__(dense_model, batch_size, max_seq, device)

    def _layer_forward(
        self,
        h: torch.Tensor,
        l_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        is_causal: bool,
        is_decode: bool,
        prefill_len: int = 0,
        b_slice: Optional[slice] = None,
    ) -> torch.Tensor:
        lyr = self.qwen.model.layers[l_idx]
        B, S, _ = h.shape
        residual = h
        hn = _qwen3_rms(h, lyr.input_layernorm)
        q = lyr.self_attn.q_proj(hn).view(B, S, self.n_q, self.hd)
        k = lyr.self_attn.k_proj(hn).view(B, S, self.n_kv, self.hd)
        v = lyr.self_attn.v_proj(hn).view(B, S, self.n_kv, self.hd)

        # Contiguous QK-Norm BEFORE transpose (avoids HIP Graph launch failure!)
        q = _qwen3_rms(q, lyr.self_attn.q_norm).transpose(1, 2)
        k = _qwen3_rms(k, lyr.self_attn.k_norm).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if is_decode:
            self.k_cache[l_idx].index_copy_(2, self.pos_buf, k)
            self.v_cache[l_idx].index_copy_(2, self.pos_buf, v)
            a = F.scaled_dot_product_attention(
                q, self.k_cache[l_idx], self.v_cache[l_idx],
                attn_mask=attn_mask, is_causal=False, enable_gqa=True,
            )
        else:
            bs = slice(None) if b_slice is None else b_slice
            self.k_cache[l_idx][bs, :, :prefill_len, :].copy_(k)
            self.v_cache[l_idx][bs, :, :prefill_len, :].copy_(v)
            a = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=True,
            )

        a = a.transpose(1, 2).contiguous().view(B, S, self.d)
        h = residual + lyr.self_attn.o_proj(a)

        residual = h
        hn = _qwen3_rms(h, lyr.post_attention_layernorm)
        g = lyr.mlp.gate_proj(hn)
        u = lyr.mlp.up_proj(hn)
        return residual + lyr.mlp.down_proj(F.silu(g) * u)
