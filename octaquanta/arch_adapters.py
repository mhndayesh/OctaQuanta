"""Architecture adapter layer for multi-architecture OctaQuanta (ODCE8) quantization.

Provides a unified, streaming 1-layer-at-a-time interface across Dense and MoE
Hugging Face transformer families without coupling the quantizer or exporters
to a single model's tensor names.

Supported families:
  - LlamaAdapter     : llama, mistral, qwen2, smollm3
  - Qwen3Adapter     : qwen3 (explicit head_dim + QK-norm)
  - GemmaAdapter     : gemma2, gemma3, gemma3_text (1+w RMSNorm, GeGLU, softcap, SWA)
  - Qwen3MoEAdapter  : qwen3_moe (QK-norm + softmax MoE)
  - MixtralAdapter   : mixtral (GQA + softmax MoE)
  - DeepSeekAdapter  : deepseek_v2, deepseek_v3 (MLA + sigmoid/grouped-bias MoE)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

ODCE8_ALIGN = 256


@dataclass
class ProjSpec:
    """Metadata describing one linear projection inside a transformer layer."""

    hf_name: str
    gguf_name: str
    strata_name: str
    role: str  # attn_qkv | attn_o | ffn_gate_up | ffn_down | moe_expert | shared_exp | router | mla_proj
    h_key: str  # x_attn | x_o | x_mlp | x_dn | x_q_b | x_kv_b | x_router | x_shared_dn
    in_dim: int
    out_dim: int
    quantizable: bool
    bias_hf_name: str | None = None
    bias_gguf_name: str | None = None


@dataclass
class ArchSpec:
    """Serializable architecture description written into `.strata v2` manifests."""

    schema_version: int = 2
    family: str = "llama"
    model_type: str = "llama"
    is_moe: bool = False
    attn_type: str = "gqa"  # gqa | mla
    ffn_type: str = "dense_swiglu"  # dense_swiglu | dense_geglu | moe_swiglu | moe_geglu
    norm_type: str = "rmsnorm"  # rmsnorm | rmsnorm_plus1
    post_norm: bool = False
    qk_norm: bool = False
    embed_norm: bool = False
    post_norm_eps: float = 0.0
    final_norm_plus1: bool = True
    qk_norm_plus1: bool = True
    attn_gate: bool = False
    logit_scale: float = 1.0
    embed_scale: float = 1.0
    attn_scale: float = 0.0  # 0 -> 1/sqrt(head_dim)
    attn_logit_softcap: float = 0.0
    final_logit_softcap: float = 0.0
    sliding_window: int = 0
    sliding_window_pattern: str = "none"  # none | alternating | every_n
    sliding_window_period: int = 0
    rope_theta: float = 10000.0
    rope_local_base_freq: float = 0.0
    rope_scaling_type: str = "none"  # none | linear | llama3 | yarn
    rope_scaling_factor: float = 1.0
    rope_orig_max_pos: int = 0
    rope_low_freq_factor: float = 1.0
    rope_high_freq_factor: float = 4.0
    rope_yarn_beta_fast: float = 32.0
    rope_yarn_beta_slow: float = 1.0
    rope_yarn_mscale: float = 1.0
    rope_yarn_mscale_all_dim: float = 0.0
    rope_dim: int = 0  # 0 -> full head_dim
    n_layers: int = 0
    hidden_size: int = 0
    n_heads: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    intermediate_size: int = 0
    n_experts: int = 0
    top_k: int = 0
    moe_intermediate_size: int = 0
    n_shared_experts: int = 0
    shared_intermediate_size: int = 0
    router_type: str = "none"  # none | softmax | sigmoid_bias
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0
    n_group: int = 0
    topk_group: int = 0
    first_k_dense_replace: int = 0
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    vocab_size: int = 0
    bos_token_id: int = 0
    eos_token_id: int = 0
    no_rope_layers: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_odce8_quantizable(role: str, in_dim: int, out_dim: int) -> bool:
    return (
        role != "router"
        and in_dim > 0
        and out_dim > 0
        and (in_dim % ODCE8_ALIGN) == 0
        and (out_dim % ODCE8_ALIGN) == 0
    )


def _first_int(val: Any, default: int = 0) -> int:
    if isinstance(val, list) and val:
        return int(val[0])
    if isinstance(val, (int, float)):
        return int(val)
    return default


def _text_cfg(config: dict[str, Any]) -> dict[str, Any]:
    tc = config.get("text_config")
    return tc if isinstance(tc, dict) else config


def _rope_theta(tc: dict[str, Any], default: float = 10000.0) -> float:
    if "rope_theta" in tc and tc["rope_theta"] is not None:
        return float(tc["rope_theta"])
    rp = tc.get("rope_parameters")
    if isinstance(rp, dict):
        if rp.get("rope_theta") is not None:
            return float(rp["rope_theta"])
        fa = rp.get("full_attention")
        if isinstance(fa, dict) and fa.get("rope_theta") is not None:
            return float(fa["rope_theta"])
    return default


def _parse_rope_scaling(tc: dict[str, Any]) -> dict[str, Any]:
    """Parse HF `rope_scaling` / `rope_parameters` into flat `ArchSpec` fields."""
    rs: dict[str, Any] | None = None
    if isinstance(tc.get("rope_scaling"), dict):
        rs = tc["rope_scaling"]
        if isinstance(rs.get("full_attention"), dict):
            rs = rs["full_attention"]
    elif isinstance(tc.get("rope_parameters"), dict):
        rp = tc["rope_parameters"]
        if isinstance(rp.get("full_attention"), dict):
            rs = rp["full_attention"]
        else:
            rs = rp

    if not rs:
        return {}
    rt = str(rs.get("rope_type") or rs.get("type") or "none").lower()
    if rt in ("", "none", "default"):
        return {}
    if rt not in ("linear", "llama3", "yarn"):
        raise ValueError(f"Unsupported rope_scaling type for OctaQuanta: {rt!r}")
    factor = float(rs.get("factor", 1.0))
    orig_max = int(rs.get("original_max_position_embeddings", tc.get("original_max_position_embeddings", 0)) or 0)
    return {
        "rope_scaling_type": rt,
        "rope_scaling_factor": factor,
        "rope_orig_max_pos": orig_max,
        "rope_low_freq_factor": float(rs.get("low_freq_factor", 1.0)),
        "rope_high_freq_factor": float(rs.get("high_freq_factor", 4.0)),
        "rope_yarn_beta_fast": float(rs.get("beta_fast", 32.0)),
        "rope_yarn_beta_slow": float(rs.get("beta_slow", 1.0)),
        "rope_yarn_mscale": float(rs.get("mscale", 1.0)),
        "rope_yarn_mscale_all_dim": float(rs.get("mscale_all_dim", 0.0)),
    }


def compute_rope_inv_freq(
    rope_dim: int,
    theta: float,
    device: torch.device,
    *,
    scaling_type: str = "none",
    factor: float = 1.0,
    orig_max_pos: int = 0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> torch.Tensor:
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    st = scaling_type.lower() if scaling_type else "none"
    if st == "linear" and factor > 0.0:
        return inv_freq / factor
    if st == "llama3" and orig_max_pos > 0 and factor > 0.0:
        wavelen = (2.0 * math.pi) / inv_freq
        low_wl = float(orig_max_pos) / float(low_freq_factor)
        high_wl = float(orig_max_pos) / float(high_freq_factor)
        scaled = torch.where(wavelen > low_wl, inv_freq / factor, inv_freq)
        smooth = (float(orig_max_pos) / wavelen - low_freq_factor) / max(1e-6, high_freq_factor - low_freq_factor)
        mid = (1.0 - smooth) * (inv_freq / factor) + smooth * inv_freq
        return torch.where((wavelen >= high_wl) & (wavelen <= low_wl), mid, scaled)
    if st == "yarn" and orig_max_pos > 0 and factor > 1.0:
        log_b = math.log(theta)
        low = (rope_dim * math.log(orig_max_pos / (beta_fast * 2.0 * math.pi))) / (2.0 * log_b)
        high = (rope_dim * math.log(orig_max_pos / (beta_slow * 2.0 * math.pi))) / (2.0 * log_b)
        denom = max(1e-6, high - low) if abs(high - low) >= 1e-6 else 1e-6
        idx = torch.arange(0, rope_dim // 2, device=device, dtype=torch.float32)
        ramp = ((idx - low) / denom).clamp(0.0, 1.0)
        ext_mask = 1.0 - ramp
        return (inv_freq / factor) * (1.0 - ext_mask) + inv_freq * ext_mask
    return inv_freq


def compute_llama3_rope_freq_factors(
    rope_dim: int,
    theta: float,
    factor: float,
    orig_max_pos: int,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
) -> torch.Tensor:
    """Return `[rope_dim // 2]` FP32 divisor factors for GGUF `rope_freqs.weight` (Llama-3 scaling)."""
    base_inv = compute_rope_inv_freq(rope_dim, theta, torch.device("cpu"))
    scaled_inv = compute_rope_inv_freq(
        rope_dim,
        theta,
        torch.device("cpu"),
        scaling_type="llama3",
        factor=factor,
        orig_max_pos=orig_max_pos,
        low_freq_factor=low_freq_factor,
        high_freq_factor=high_freq_factor,
    )
    return (base_inv / scaled_inv.clamp(min=1e-30)).to(torch.float32)


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float, plus1: bool = False) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    wf = (w.float() + 1.0) if plus1 else w.float()
    return (y * wf).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rope_dim: int,
) -> torch.Tensor:
    # x: [B, n_heads, T, head_dim]; cos/sin: [T, rope_dim]
    if rope_dim <= 0 or rope_dim >= x.shape[-1]:
        c = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
        s = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
        return x * c + _rotate_half(x) * s
    x_rot = x[..., :rope_dim]
    x_pass = x[..., rope_dim:]
    c = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    return torch.cat((x_rot * c + _rotate_half(x_rot) * s, x_pass), dim=-1)


def _apply_rope_interleaved(
    x: torch.Tensor,
    theta: float,
    rope_dim: int,
    pos_ids: torch.Tensor | None = None,
    *,
    scaling_type: str = "none",
    factor: float = 1.0,
    orig_max_pos: int = 0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> torch.Tensor:
    """Interleaved adjacent-pair RoPE (`LLAMA_ROPE_TYPE_NORM`) used by DeepSeek MLA."""
    # x: [B, n_heads, T, rope_dim]
    T = x.shape[2]
    inv_freq = compute_rope_inv_freq(
        rope_dim,
        theta,
        x.device,
        scaling_type=scaling_type,
        factor=factor,
        orig_max_pos=orig_max_pos,
        low_freq_factor=low_freq_factor,
        high_freq_factor=high_freq_factor,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
    )
    if pos_ids is None:
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
    else:
        pos = pos_ids.to(device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, rope_dim/2]
    c = freqs.cos().unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = freqs.sin().unsqueeze(0).unsqueeze(0).to(x.dtype)
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y0 = x0 * c - x1 * s
    y1 = x1 * c + x0 * s
    return torch.stack((y0, y1), dim=-1).flatten(-2)


def _route_moe_tokens(
    logits: torch.Tensor,
    router_type: str,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    n_group: int = 0,
    topk_group: int = 0,
    exp_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generic MoE routing matching `llama-graph.cpp` (softmax max-group or sigmoid top-2 group)."""
    lf = logits.float()
    if router_type == "sigmoid_bias":
        probs = torch.sigmoid(lf)
    else:
        probs = torch.softmax(lf, dim=-1)
    sel = probs + exp_bias.float().to(lf.device) if exp_bias is not None else probs
    E = sel.shape[-1]
    if n_group > 1 and 0 < topk_group < n_group and (E % n_group) == 0:
        epg = E // n_group
        sel_g = sel.view(*sel.shape[:-1], n_group, epg)
        if router_type == "sigmoid_bias" and epg > 1:
            g_scores = sel_g.topk(2, dim=-1).values.sum(dim=-1)
        else:
            g_scores = sel_g.max(dim=-1).values
        g_idx = g_scores.topk(topk_group, dim=-1).indices
        g_mask = torch.zeros_like(g_scores, dtype=torch.bool)
        g_mask.scatter_(-1, g_idx, True)
        sel = sel_g.masked_fill(~g_mask.unsqueeze(-1), float("-inf")).view(*sel.shape)
    topk_idx = sel.topk(top_k, dim=-1).indices
    topk_w = probs.gather(-1, topk_idx)
    if norm_topk_prob:
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=6.103515625e-5)
    scale = routed_scaling_factor if routed_scaling_factor > 0.0 else 1.0
    return topk_idx, topk_w * scale


def build_rope_cos_sin(
    seq_len: int,
    rope_dim: int,
    theta: float,
    device: torch.device,
    pos_ids: torch.Tensor | None = None,
    *,
    scaling_type: str = "none",
    factor: float = 1.0,
    orig_max_pos: int = 0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = compute_rope_inv_freq(
        rope_dim,
        theta,
        device,
        scaling_type=scaling_type,
        factor=factor,
        orig_max_pos=orig_max_pos,
        low_freq_factor=low_freq_factor,
        high_freq_factor=high_freq_factor,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
    )
    if pos_ids is None:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    else:
        pos = pos_ids.to(device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, rope_dim/2]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _gqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    softcap: float = 0.0,
    sliding_window: int = 0,
) -> torch.Tensor:
    # q: [B, nh, T, hd], k/v: [B, nkv, T, hd]
    _B, nh, T, _hd = q.shape
    nkv = k.shape[1]
    if nkv != nh:
        rep = nh // nkv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    if softcap > 0.0 or (sliding_window > 0 and T > sliding_window):
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        if softcap > 0.0:
            scores = torch.tanh(scores / softcap) * softcap
        row = torch.arange(T, device=q.device).unsqueeze(1)
        col = torch.arange(T, device=q.device).unsqueeze(0)
        mask = col > row
        if sliding_window > 0:
            mask = mask | ((row - col) >= sliding_window)
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = torch.softmax(scores, dim=-1).to(v.dtype)
        return torch.matmul(attn, v)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)


def _linear_fn(
    name: str,
    x: torch.Tensor,
    weights: dict[str, torch.Tensor],
    bias_name: str | None = None,
    quant_linears: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
) -> torch.Tensor:
    if quant_linears is not None and name in quant_linears:
        y = quant_linears[name](x)
    else:
        w = weights[name].to(device=x.device, dtype=x.dtype)
        y = F.linear(x, w)
    if bias_name is not None and bias_name in weights:
        y = y + weights[bias_name].to(device=x.device, dtype=y.dtype)
    return y


class ArchAdapter(ABC):
    """Base adapter mapping a Hugging Face model family to GGUF, `.strata v2`, and calib forward."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.raw_config = config
        self.spec = self._build_spec(config)

    @abstractmethod
    def _build_spec(self, config: dict[str, Any]) -> ArchSpec: ...

    @abstractmethod
    def layer_projections(self, layer_idx: int) -> list[ProjSpec]: ...

    @abstractmethod
    def layer_norms(self, layer_idx: int) -> dict[str, str]:
        """Return mapping `{hf_norm_name: gguf_norm_name}` for layer `layer_idx`."""

    def global_tensors(self) -> dict[str, str]:
        """Return `{role: hf_name}` for embed/norm/lm_head."""
        return {
            "embed_tokens": "model.embed_tokens.weight",
            "output_norm": "model.norm.weight",
            "lm_head": "lm_head.weight",
        }

    def gguf_norm_transform(self, w_f32: torch.Tensor, name: str = "") -> torch.Tensor:
        """Transform a 1D norm weight when exporting to GGUF (Gemma adds +1.0)."""
        return w_f32

    def synthesized_layer_norms(self, layer_idx: int) -> dict[str, tuple[str, torch.Tensor]]:
        """Return optional synthesized per-layer norm tensors `{hf_strata_name: (gguf_name, fp32_tensor)}`."""
        return {}

    def gguf_rope_permute(self, proj: ProjSpec, w: torch.Tensor) -> torch.Tensor:
        """Permute HF split-half RoPE q/k rows to llama.cpp interleaved layout when needed."""
        return w

    def gguf_rope_unpermute(self, proj: ProjSpec, w: torch.Tensor) -> torch.Tensor:
        """Inverse of `gguf_rope_permute` (llama.cpp interleaved -> HF split-half)."""
        return w

    def layer_has_sliding_window(self, layer_idx: int) -> bool:
        sw = self.spec.sliding_window
        if sw <= 0:
            return False
        pat = self.spec.sliding_window_pattern
        if pat == "alternating":
            return (layer_idx % 2) == 0
        if pat == "every_n" and self.spec.sliding_window_period > 0:
            return ((layer_idx + 1) % self.spec.sliding_window_period) != 0
        return True

    def layer_rope_params(self, layer_idx: int) -> tuple[float, str]:
        s = self.spec
        if self.layer_has_sliding_window(layer_idx) and s.rope_local_base_freq > 0.0:
            return s.rope_local_base_freq, "none"
        return s.rope_theta, s.rope_scaling_type

    def is_layer_moe(self, layer_idx: int) -> bool:
        return self.spec.is_moe and layer_idx >= self.spec.first_k_dense_replace

    def moe_expert_hf_names(self, layer_idx: int, expert_idx: int) -> tuple[str, str, str]:
        p = f"model.layers.{layer_idx}.mlp.experts.{expert_idx}"
        return (f"{p}.gate_proj.weight", f"{p}.up_proj.weight", f"{p}.down_proj.weight")

    def moe_router_hf_names(self, layer_idx: int) -> tuple[str, str | None]:
        return (f"model.layers.{layer_idx}.mlp.gate.weight", None)

    def _forward_gqa_attn_calib(
        self,
        layer_idx: int,
        h: torch.Tensor,
        weights: dict[str, torch.Tensor],
        quant_linears: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None,
        h_inputs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        s = self.spec
        plus1 = s.norm_type == "rmsnorm_plus1"
        p = f"model.layers.{layer_idx}"

        x_attn = _rmsnorm(h, weights[f"{p}.input_layernorm.weight"].to(h.device), s.rms_norm_eps, plus1=plus1)
        h_inputs["x_attn"] = x_attn.detach().reshape(-1, x_attn.shape[-1])

        B, T, _ = h.shape
        q_name = f"{p}.self_attn.q_proj.weight"
        k_name = f"{p}.self_attn.k_proj.weight"
        v_name = f"{p}.self_attn.v_proj.weight"
        o_name = f"{p}.self_attn.o_proj.weight"
        qb = f"{p}.self_attn.q_proj.bias"
        kb = f"{p}.self_attn.k_proj.bias"
        vb = f"{p}.self_attn.v_proj.bias"
        ob = f"{p}.self_attn.o_proj.bias"

        q = _linear_fn(q_name, x_attn, weights, qb, quant_linears).view(B, T, s.n_heads, s.head_dim)
        k = _linear_fn(k_name, x_attn, weights, kb, quant_linears).view(B, T, s.n_kv_heads, s.head_dim)
        v = _linear_fn(v_name, x_attn, weights, vb, quant_linears).view(B, T, s.n_kv_heads, s.head_dim)

        if s.qk_norm:
            q = _rmsnorm(q, weights[f"{p}.self_attn.q_norm.weight"].to(h.device), s.rms_norm_eps, plus1=plus1)
            k = _rmsnorm(k, weights[f"{p}.self_attn.k_norm.weight"].to(h.device), s.rms_norm_eps, plus1=plus1)

        q = q.transpose(1, 2)  # [B, nh, T, hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        use_rope = layer_idx not in s.no_rope_layers
        if use_rope:
            rdim = s.rope_dim if s.rope_dim > 0 else s.head_dim
            l_theta, l_stype = self.layer_rope_params(layer_idx)
            cos, sin = build_rope_cos_sin(
                T,
                rdim,
                l_theta,
                h.device,
                scaling_type=l_stype,
                factor=s.rope_scaling_factor,
                orig_max_pos=s.rope_orig_max_pos,
                low_freq_factor=s.rope_low_freq_factor,
                high_freq_factor=s.rope_high_freq_factor,
                beta_fast=s.rope_yarn_beta_fast,
                beta_slow=s.rope_yarn_beta_slow,
            )
            q = _apply_rope(q, cos, sin, rdim)
            k = _apply_rope(k, cos, sin, rdim)

        scale = s.attn_scale if s.attn_scale > 0.0 else (1.0 / math.sqrt(s.head_dim))
        sw = s.sliding_window if self.layer_has_sliding_window(layer_idx) else 0
        attn_out = _gqa_attention(q, k, v, scale=scale, softcap=s.attn_logit_softcap, sliding_window=sw)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, s.n_heads * s.head_dim)
        h_inputs["x_o"] = attn_out.detach().reshape(-1, attn_out.shape[-1])

        o = _linear_fn(o_name, attn_out, weights, ob, quant_linears)
        if s.post_norm and f"{p}.post_attention_layernorm.weight" in weights:
            o = _rmsnorm(o, weights[f"{p}.post_attention_layernorm.weight"].to(h.device), s.rms_norm_eps, plus1=plus1)
        return h + o

    def _forward_dense_ffn_calib(
        self,
        layer_idx: int,
        h_mid: torch.Tensor,
        weights: dict[str, torch.Tensor],
        quant_linears: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None,
        h_inputs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        s = self.spec
        plus1 = s.norm_type == "rmsnorm_plus1"
        p = f"model.layers.{layer_idx}"
        ffn_norm_name = (
            f"{p}.pre_feedforward_layernorm.weight"
            if f"{p}.pre_feedforward_layernorm.weight" in weights
            else f"{p}.post_attention_layernorm.weight"
        )
        x_mlp = _rmsnorm(h_mid, weights[ffn_norm_name].to(h_mid.device), s.rms_norm_eps, plus1=plus1)
        h_inputs["x_mlp"] = x_mlp.detach().reshape(-1, x_mlp.shape[-1])

        g_name = f"{p}.mlp.gate_proj.weight"
        u_name = f"{p}.mlp.up_proj.weight"
        d_name = f"{p}.mlp.down_proj.weight"
        gate = _linear_fn(g_name, x_mlp, weights, None, quant_linears)
        up = _linear_fn(u_name, x_mlp, weights, None, quant_linears)
        if "geglu" in s.ffn_type:
            act = F.gelu(gate, approximate="tanh") * up
        else:
            act = F.silu(gate) * up
        h_inputs["x_dn"] = act.detach().reshape(-1, act.shape[-1])

        ffn_out = _linear_fn(d_name, act, weights, None, quant_linears)
        if s.post_norm and f"{p}.post_feedforward_layernorm.weight" in weights:
            ffn_out = _rmsnorm(
                ffn_out,
                weights[f"{p}.post_feedforward_layernorm.weight"].to(h_mid.device),
                s.rms_norm_eps,
                plus1=plus1,
            )
        return h_mid + ffn_out

    def _forward_moe_ffn_calib(
        self,
        layer_idx: int,
        h_mid: torch.Tensor,
        weights: dict[str, torch.Tensor],
        quant_linears: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None,
        h_inputs: dict[str, torch.Tensor],
        expert_h_acc: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        s = self.spec
        plus1 = s.norm_type == "rmsnorm_plus1"
        p = f"model.layers.{layer_idx}"
        ffn_norm_name = f"{p}.post_attention_layernorm.weight"
        x_mlp = _rmsnorm(h_mid, weights[ffn_norm_name].to(h_mid.device), s.rms_norm_eps, plus1=plus1)
        x_flat = x_mlp.reshape(-1, x_mlp.shape[-1])
        h_inputs["x_mlp"] = x_flat.detach()

        router_w_hf, exp_bias_hf = self.moe_router_hf_names(layer_idx)
        logits = _linear_fn(router_w_hf, x_flat, weights, None, None)
        exp_bias = weights.get(exp_bias_hf) if exp_bias_hf else None
        topk_idx, topk_w = _route_moe_tokens(
            logits,
            router_type=s.router_type,
            top_k=s.top_k,
            norm_topk_prob=s.norm_topk_prob,
            routed_scaling_factor=s.routed_scaling_factor,
            n_group=s.n_group,
            topk_group=s.topk_group,
            exp_bias=exp_bias,
        )

        moe_out = torch.zeros_like(x_flat)
        for e in range(s.n_experts):
            mask = topk_idx == e
            if not bool(mask.any().item()):
                continue
            tok_idx, k_pos = torch.where(mask)
            x_e = x_flat[tok_idx]
            w_e = topk_w[tok_idx, k_pos].to(x_flat.dtype)
            g_hf, u_hf, d_hf = self.moe_expert_hf_names(layer_idx, e)
            g_e = _linear_fn(g_hf, x_e, weights, None, quant_linears)
            u_e = _linear_fn(u_hf, x_e, weights, None, quant_linears)
            a_e = F.silu(g_e) * u_e
            d_e = _linear_fn(d_hf, a_e, weights, None, quant_linears)
            moe_out.index_add_(0, tok_idx, d_e * w_e.unsqueeze(-1))
            if expert_h_acc is not None:
                xc_dict = expert_h_acc["x_chunks"]
                ac_dict = expert_h_acc["a_chunks"]
                n_dict = expert_h_acc["n"]
                xc_dict.setdefault(e, []).append(x_e.detach().to(dtype=torch.bfloat16).cpu())
                ac_dict.setdefault(e, []).append(a_e.detach().to(dtype=torch.bfloat16).cpu())
                n_dict[e] = n_dict.get(e, 0) + int(x_e.shape[0])

        sh_g = f"{p}.mlp.shared_experts.gate_proj.weight"
        sh_u = f"{p}.mlp.shared_experts.up_proj.weight"
        sh_d = f"{p}.mlp.shared_experts.down_proj.weight"
        if s.n_shared_experts > 0 and sh_g in weights:
            sg = _linear_fn(sh_g, x_flat, weights, None, quant_linears)
            su = _linear_fn(sh_u, x_flat, weights, None, quant_linears)
            sa = F.silu(sg) * su
            h_inputs["x_shared_dn"] = sa.detach()
            moe_out = moe_out + _linear_fn(sh_d, sa, weights, None, quant_linears)

        return h_mid + moe_out.view_as(h_mid)

    def forward_layer_calib(
        self,
        layer_idx: int,
        h: torch.Tensor,
        weights: dict[str, torch.Tensor],
        quant_linears: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
        expert_h_acc: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run one decoder layer in float32/native dtype for streaming Hessian calibration.

        Returns `(h_next, h_inputs)` where `h_inputs` maps `h_key -> 2D [n_tokens, dim]` tensors.
        """
        h_inputs: dict[str, torch.Tensor] = {}
        h_mid = self._forward_gqa_attn_calib(layer_idx, h, weights, quant_linears, h_inputs)
        h_next = self._forward_dense_ffn_calib(layer_idx, h_mid, weights, quant_linears, h_inputs)
        return h_next, h_inputs


class LlamaAdapter(ArchAdapter):
    """Covers llama, mistral, qwen2, and smollm3 dense models."""

    def _build_spec(self, config: dict[str, Any]) -> ArchSpec:
        tc = _text_cfg(config)
        mt = str(tc.get("model_type", "llama")).lower()
        H = int(tc["hidden_size"])
        nh = int(tc["num_attention_heads"])
        nkv = int(tc.get("num_key_value_heads", nh))
        hd = int(tc.get("head_dim", H // nh))
        no_rope_raw = tc.get("no_rope_layers")
        no_rope: list[int] = []
        if isinstance(no_rope_raw, list):
            # HF SmolLM3 stores 0 for NoPE and 1 for RoPE
            no_rope = [i for i, flag in enumerate(no_rope_raw) if not flag]
        if bool(tc.get("mlp_bias", False)):
            raise NotImplementedError(f"Model {mt!r} with mlp_bias=True is not yet supported by OctaQuanta")
        self._has_qkv_bias = bool(tc.get("attention_bias", mt == "qwen2"))
        self._has_o_bias = bool(tc.get("attention_bias", False))
        rs = _parse_rope_scaling(tc)
        return ArchSpec(
            family="llama",
            model_type=mt,
            is_moe=False,
            attn_type="gqa",
            ffn_type="dense_swiglu",
            norm_type="rmsnorm",
            post_norm=False,
            qk_norm=False,
            rope_theta=_rope_theta(tc, 10000.0),
            rope_dim=hd,
            n_layers=int(tc["num_hidden_layers"]),
            hidden_size=H,
            n_heads=nh,
            n_kv_heads=nkv,
            head_dim=hd,
            intermediate_size=int(tc["intermediate_size"]),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", False)),
            vocab_size=int(tc.get("vocab_size", 0)),
            bos_token_id=_first_int(tc.get("bos_token_id", 0)),
            eos_token_id=_first_int(tc.get("eos_token_id", 0)),
            no_rope_layers=no_rope,
            **rs,
        )

    def layer_projections(self, layer_idx: int) -> list[ProjSpec]:
        s = self.spec
        p = f"model.layers.{layer_idx}"
        q_dim = s.n_heads * s.head_dim
        kv_dim = s.n_kv_heads * s.head_dim
        has_qkv_bias = getattr(self, "_has_qkv_bias", s.model_type == "qwen2")
        has_o_bias = getattr(self, "_has_o_bias", False)
        items = [
            ("self_attn.q_proj", f"blk.{layer_idx}.attn_q", "attn_qkv", "x_attn", s.hidden_size, q_dim, has_qkv_bias),
            ("self_attn.k_proj", f"blk.{layer_idx}.attn_k", "attn_qkv", "x_attn", s.hidden_size, kv_dim, has_qkv_bias),
            ("self_attn.v_proj", f"blk.{layer_idx}.attn_v", "attn_qkv", "x_attn", s.hidden_size, kv_dim, has_qkv_bias),
            ("self_attn.o_proj", f"blk.{layer_idx}.attn_output", "attn_o", "x_o", q_dim, s.hidden_size, has_o_bias),
            ("mlp.gate_proj", f"blk.{layer_idx}.ffn_gate", "ffn_gate_up", "x_mlp", s.hidden_size, s.intermediate_size, False),
            ("mlp.up_proj", f"blk.{layer_idx}.ffn_up", "ffn_gate_up", "x_mlp", s.hidden_size, s.intermediate_size, False),
            ("mlp.down_proj", f"blk.{layer_idx}.ffn_down", "ffn_down", "x_dn", s.intermediate_size, s.hidden_size, False),
        ]
        return [
            ProjSpec(
                hf_name=f"{p}.{hf}.weight",
                gguf_name=f"{gg}.weight",
                strata_name=f"{p}.{hf}.weight",
                role=role,
                h_key=h_key,
                in_dim=in_d,
                out_dim=out_d,
                quantizable=_is_odce8_quantizable(role, in_d, out_d),
                bias_hf_name=f"{p}.{hf}.bias" if has_b else None,
                bias_gguf_name=f"{gg}.bias" if has_b else None,
            )
            for hf, gg, role, h_key, in_d, out_d, has_b in items
        ]

    def gguf_rope_permute(self, proj: ProjSpec, w: torch.Tensor) -> torch.Tensor:
        """llama.cpp LLM_ARCH_LLAMA / MISTRAL / SMOLLM3 uses interleaved RoPE on q_proj & k_proj."""
        if self.spec.model_type not in ("llama", "mistral", "smollm3"):
            return w
        if proj.gguf_name.endswith(".attn_q.weight"):
            nh = self.spec.n_heads
        elif proj.gguf_name.endswith(".attn_k.weight"):
            nh = self.spec.n_kv_heads
        else:
            return w
        hd = self.spec.head_dim
        if w.ndim == 2 and w.shape[0] == nh * hd:
            return w.view(nh, 2, hd // 2, w.shape[1]).transpose(1, 2).contiguous().view(nh * hd, w.shape[1])
        if w.ndim == 1 and w.shape[0] == nh * hd:
            return w.view(nh, 2, hd // 2).transpose(1, 2).contiguous().view(nh * hd)
        return w

    def gguf_rope_unpermute(self, proj: ProjSpec, w: torch.Tensor) -> torch.Tensor:
        """Inverse of `LlamaAdapter.gguf_rope_permute` (interleaved -> HF split-half)."""
        if self.spec.model_type not in ("llama", "mistral", "smollm3"):
            return w
        if proj.gguf_name.endswith(".attn_q.weight"):
            nh = self.spec.n_heads
        elif proj.gguf_name.endswith(".attn_k.weight"):
            nh = self.spec.n_kv_heads
        else:
            return w
        hd = self.spec.head_dim
        if w.ndim == 2 and w.shape[0] == nh * hd:
            return w.view(nh, hd // 2, 2, w.shape[1]).transpose(1, 2).contiguous().view(nh * hd, w.shape[1])
        if w.ndim == 1 and w.shape[0] == nh * hd:
            return w.view(nh, hd // 2, 2).transpose(1, 2).contiguous().view(nh * hd)
        return w

    def layer_norms(self, layer_idx: int) -> dict[str, str]:
        p = f"model.layers.{layer_idx}"
        return {
            f"{p}.input_layernorm.weight": f"blk.{layer_idx}.attn_norm.weight",
            f"{p}.post_attention_layernorm.weight": f"blk.{layer_idx}.ffn_norm.weight",
        }


class Qwen3Adapter(LlamaAdapter):
    """Qwen3 dense adapter (explicit head_dim + QK-norm)."""

    def _build_spec(self, config: dict[str, Any]) -> ArchSpec:
        s = super()._build_spec(config)
        s.family = "qwen3"
        s.model_type = "qwen3"
        s.qk_norm = True
        return s

    def gguf_rope_permute(self, proj: ProjSpec, w: torch.Tensor) -> torch.Tensor:
        return w  # Qwen3 uses NEOX split-half RoPE in llama.cpp

    def gguf_rope_unpermute(self, proj: ProjSpec, w: torch.Tensor) -> torch.Tensor:
        return w

    def layer_norms(self, layer_idx: int) -> dict[str, str]:
        p = f"model.layers.{layer_idx}"
        norms = super().layer_norms(layer_idx)
        norms[f"{p}.self_attn.q_norm.weight"] = f"blk.{layer_idx}.attn_q_norm.weight"
        norms[f"{p}.self_attn.k_norm.weight"] = f"blk.{layer_idx}.attn_k_norm.weight"
        return norms


class GemmaAdapter(ArchAdapter):
    """Gemma 2 / Gemma 3 adapter (1+w RMSNorm, GeGLU, pre/post norms, softcap, SWA)."""

    def _build_spec(self, config: dict[str, Any]) -> ArchSpec:
        tc = _text_cfg(config)
        mt = str(tc.get("model_type", config.get("model_type", "gemma2"))).lower()
        is_gemma3 = "gemma3" in mt
        H = int(tc["hidden_size"])
        nh = int(tc.get("num_attention_heads", 8))
        nkv = int(tc.get("num_key_value_heads", 4))
        hd = int(tc.get("head_dim", 256 if is_gemma3 else H // nh))
        q_scalar = float(tc.get("query_pre_attn_scalar", hd))
        sw = int(tc.get("sliding_window") or (4096 if is_gemma3 else 0))
        rp = tc.get("rope_parameters") if isinstance(tc.get("rope_parameters"), dict) else {}
        local_base = 0.0
        if is_gemma3:
            if tc.get("rope_local_base_freq") is not None:
                local_base = float(tc["rope_local_base_freq"])
            elif isinstance(rp.get("sliding_attention"), dict) and rp["sliding_attention"].get("rope_theta") is not None:
                local_base = float(rp["sliding_attention"]["rope_theta"])
            else:
                local_base = 10000.0
        rs = _parse_rope_scaling(tc)
        return ArchSpec(
            family="gemma3" if is_gemma3 else "gemma2",
            model_type=mt,
            is_moe=False,
            attn_type="gqa",
            ffn_type="dense_geglu",
            norm_type="rmsnorm_plus1",
            post_norm=True,
            qk_norm=is_gemma3,
            embed_scale=math.sqrt(H),
            attn_scale=1.0 / math.sqrt(q_scalar),
            attn_logit_softcap=float(tc.get("attn_logit_softcapping") or 0.0),
            final_logit_softcap=float(tc.get("final_logit_softcapping") or 0.0),
            sliding_window=sw,
            sliding_window_pattern="every_n" if is_gemma3 else ("alternating" if sw > 0 else "none"),
            sliding_window_period=int(tc.get("sliding_window_pattern") or 6) if is_gemma3 else 0,
            rope_theta=_rope_theta(tc, 1000000.0 if is_gemma3 else 10000.0),
            rope_local_base_freq=local_base,
            rope_dim=hd,
            n_layers=int(tc["num_hidden_layers"]),
            hidden_size=H,
            n_heads=nh,
            n_kv_heads=nkv,
            head_dim=hd,
            intermediate_size=int(tc["intermediate_size"]),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", True)),
            vocab_size=int(tc.get("vocab_size", 0)),
            bos_token_id=_first_int(tc.get("bos_token_id", 2)),
            eos_token_id=_first_int(tc.get("eos_token_id", 1)),
            **rs,
        )

    def gguf_norm_transform(self, w_f32: torch.Tensor, name: str = "") -> torch.Tensor:
        return w_f32 + 1.0

    def layer_projections(self, layer_idx: int) -> list[ProjSpec]:
        s = self.spec
        p = f"model.layers.{layer_idx}"
        q_dim = s.n_heads * s.head_dim
        kv_dim = s.n_kv_heads * s.head_dim
        items = [
            ("self_attn.q_proj", f"blk.{layer_idx}.attn_q", "attn_qkv", "x_attn", s.hidden_size, q_dim),
            ("self_attn.k_proj", f"blk.{layer_idx}.attn_k", "attn_qkv", "x_attn", s.hidden_size, kv_dim),
            ("self_attn.v_proj", f"blk.{layer_idx}.attn_v", "attn_qkv", "x_attn", s.hidden_size, kv_dim),
            ("self_attn.o_proj", f"blk.{layer_idx}.attn_output", "attn_o", "x_o", q_dim, s.hidden_size),
            ("mlp.gate_proj", f"blk.{layer_idx}.ffn_gate", "ffn_gate_up", "x_mlp", s.hidden_size, s.intermediate_size),
            ("mlp.up_proj", f"blk.{layer_idx}.ffn_up", "ffn_gate_up", "x_mlp", s.hidden_size, s.intermediate_size),
            ("mlp.down_proj", f"blk.{layer_idx}.ffn_down", "ffn_down", "x_dn", s.intermediate_size, s.hidden_size),
        ]
        return [
            ProjSpec(
                hf_name=f"{p}.{hf}.weight",
                gguf_name=f"{gg}.weight",
                strata_name=f"{p}.{hf}.weight",
                role=role,
                h_key=h_key,
                in_dim=in_d,
                out_dim=out_d,
                quantizable=_is_odce8_quantizable(role, in_d, out_d),
            )
            for hf, gg, role, h_key, in_d, out_d in items
        ]

    def layer_norms(self, layer_idx: int) -> dict[str, str]:
        p = f"model.layers.{layer_idx}"
        norms = {
            f"{p}.input_layernorm.weight": f"blk.{layer_idx}.attn_norm.weight",
            f"{p}.post_attention_layernorm.weight": f"blk.{layer_idx}.post_attention_norm.weight",
            f"{p}.pre_feedforward_layernorm.weight": f"blk.{layer_idx}.ffn_norm.weight",
            f"{p}.post_feedforward_layernorm.weight": f"blk.{layer_idx}.post_ffw_norm.weight",
        }
        if self.spec.qk_norm:
            norms[f"{p}.self_attn.q_norm.weight"] = f"blk.{layer_idx}.attn_q_norm.weight"
            norms[f"{p}.self_attn.k_norm.weight"] = f"blk.{layer_idx}.attn_k_norm.weight"
        return norms


class Qwen3MoEAdapter(ArchAdapter):
    """Qwen3-MoE adapter (QK-norm + softmax top-k routed experts)."""

    def _build_spec(self, config: dict[str, Any]) -> ArchSpec:
        tc = _text_cfg(config)
        H = int(tc["hidden_size"])
        nh = int(tc["num_attention_heads"])
        nkv = int(tc.get("num_key_value_heads", nh))
        hd = int(tc.get("head_dim", H // nh))
        n_exp = int(tc["num_experts"])
        moe_i = int(tc["moe_intermediate_size"])
        rs = _parse_rope_scaling(tc)
        return ArchSpec(
            family="qwen3_moe",
            model_type="qwen3_moe",
            is_moe=True,
            attn_type="gqa",
            ffn_type="moe_swiglu",
            norm_type="rmsnorm",
            qk_norm=True,
            rope_theta=_rope_theta(tc, 1000000.0),
            rope_dim=hd,
            n_layers=int(tc["num_hidden_layers"]),
            hidden_size=H,
            n_heads=nh,
            n_kv_heads=nkv,
            head_dim=hd,
            intermediate_size=int(tc.get("intermediate_size", moe_i)),
            n_experts=n_exp,
            top_k=int(tc["num_experts_per_tok"]),
            moe_intermediate_size=moe_i,
            router_type="softmax",
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", False)),
            vocab_size=int(tc.get("vocab_size", 0)),
            bos_token_id=_first_int(tc.get("bos_token_id", 0)),
            eos_token_id=_first_int(tc.get("eos_token_id", 0)),
            **rs,
        )

    def layer_projections(self, layer_idx: int) -> list[ProjSpec]:
        s = self.spec
        p = f"model.layers.{layer_idx}"
        q_dim = s.n_heads * s.head_dim
        kv_dim = s.n_kv_heads * s.head_dim
        projs = [
            ProjSpec(f"{p}.self_attn.q_proj.weight", f"blk.{layer_idx}.attn_q.weight", f"{p}.self_attn.q_proj.weight", "attn_qkv", "x_attn", s.hidden_size, q_dim, _is_odce8_quantizable("attn_qkv", s.hidden_size, q_dim)),
            ProjSpec(f"{p}.self_attn.k_proj.weight", f"blk.{layer_idx}.attn_k.weight", f"{p}.self_attn.k_proj.weight", "attn_qkv", "x_attn", s.hidden_size, kv_dim, _is_odce8_quantizable("attn_qkv", s.hidden_size, kv_dim)),
            ProjSpec(f"{p}.self_attn.v_proj.weight", f"blk.{layer_idx}.attn_v.weight", f"{p}.self_attn.v_proj.weight", "attn_qkv", "x_attn", s.hidden_size, kv_dim, _is_odce8_quantizable("attn_qkv", s.hidden_size, kv_dim)),
            ProjSpec(f"{p}.self_attn.o_proj.weight", f"blk.{layer_idx}.attn_output.weight", f"{p}.self_attn.o_proj.weight", "attn_o", "x_o", q_dim, s.hidden_size, _is_odce8_quantizable("attn_o", q_dim, s.hidden_size)),
            ProjSpec(f"{p}.mlp.gate.weight", f"blk.{layer_idx}.ffn_gate_inp.weight", f"{p}.mlp.gate.weight", "router", "x_mlp", s.hidden_size, s.n_experts, False),
        ]
        # Routed experts (stacked in GGUF as blk.{i}.ffn_{gate,up,down}_exps.weight)
        for role_n, gg_n, in_d, out_d in (
            ("gate_proj", "ffn_gate_exps", s.hidden_size, s.moe_intermediate_size),
            ("up_proj", "ffn_up_exps", s.hidden_size, s.moe_intermediate_size),
            ("down_proj", "ffn_down_exps", s.moe_intermediate_size, s.hidden_size),
        ):
            projs.append(
                ProjSpec(
                    hf_name=f"{p}.mlp.experts.*.{role_n}.weight",
                    gguf_name=f"blk.{layer_idx}.{gg_n}.weight",
                    strata_name=f"{p}.mlp.experts.{role_n}.weight",
                    role="moe_expert",
                    h_key="x_mlp" if role_n != "down_proj" else "x_dn",
                    in_dim=in_d,
                    out_dim=out_d,
                    quantizable=_is_odce8_quantizable("moe_expert", in_d, out_d),
                )
            )
        return projs

    def layer_norms(self, layer_idx: int) -> dict[str, str]:
        p = f"model.layers.{layer_idx}"
        return {
            f"{p}.input_layernorm.weight": f"blk.{layer_idx}.attn_norm.weight",
            f"{p}.post_attention_layernorm.weight": f"blk.{layer_idx}.ffn_norm.weight",
            f"{p}.self_attn.q_norm.weight": f"blk.{layer_idx}.attn_q_norm.weight",
            f"{p}.self_attn.k_norm.weight": f"blk.{layer_idx}.attn_k_norm.weight",
        }

    def forward_layer_calib(
        self,
        layer_idx: int,
        h: torch.Tensor,
        weights: dict[str, torch.Tensor],
        quant_linears: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
        expert_h_acc: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h_inputs: dict[str, torch.Tensor] = {}
        h_mid = self._forward_gqa_attn_calib(layer_idx, h, weights, quant_linears, h_inputs)
        h_next = self._forward_moe_ffn_calib(layer_idx, h_mid, weights, quant_linears, h_inputs, expert_h_acc)
        return h_next, h_inputs


class MixtralAdapter(ArchAdapter):
    """Mixtral GQA + softmax MoE adapter."""

    def _build_spec(self, config: dict[str, Any]) -> ArchSpec:
        tc = _text_cfg(config)
        H = int(tc["hidden_size"])
        nh = int(tc["num_attention_heads"])
        nkv = int(tc.get("num_key_value_heads", nh))
        hd = int(tc.get("head_dim", H // nh))
        n_exp = int(tc["num_local_experts"])
        moe_i = int(tc["intermediate_size"])
        rs = _parse_rope_scaling(tc)
        return ArchSpec(
            family="mixtral",
            model_type="mixtral",
            is_moe=True,
            attn_type="gqa",
            ffn_type="moe_swiglu",
            norm_type="rmsnorm",
            sliding_window=int(tc.get("sliding_window") or 0),
            rope_theta=_rope_theta(tc, 1000000.0),
            rope_dim=hd,
            n_layers=int(tc["num_hidden_layers"]),
            hidden_size=H,
            n_heads=nh,
            n_kv_heads=nkv,
            head_dim=hd,
            intermediate_size=moe_i,
            n_experts=n_exp,
            top_k=int(tc["num_experts_per_tok"]),
            moe_intermediate_size=moe_i,
            router_type="softmax",
            norm_topk_prob=True,
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", False)),
            vocab_size=int(tc.get("vocab_size", 0)),
            bos_token_id=_first_int(tc.get("bos_token_id", 0)),
            eos_token_id=_first_int(tc.get("eos_token_id", 0)),
            **rs,
        )

    def layer_projections(self, layer_idx: int) -> list[ProjSpec]:
        s = self.spec
        p = f"model.layers.{layer_idx}"
        q_dim = s.n_heads * s.head_dim
        kv_dim = s.n_kv_heads * s.head_dim
        projs = [
            ProjSpec(f"{p}.self_attn.q_proj.weight", f"blk.{layer_idx}.attn_q.weight", f"{p}.self_attn.q_proj.weight", "attn_qkv", "x_attn", s.hidden_size, q_dim, _is_odce8_quantizable("attn_qkv", s.hidden_size, q_dim)),
            ProjSpec(f"{p}.self_attn.k_proj.weight", f"blk.{layer_idx}.attn_k.weight", f"{p}.self_attn.k_proj.weight", "attn_qkv", "x_attn", s.hidden_size, kv_dim, _is_odce8_quantizable("attn_qkv", s.hidden_size, kv_dim)),
            ProjSpec(f"{p}.self_attn.v_proj.weight", f"blk.{layer_idx}.attn_v.weight", f"{p}.self_attn.v_proj.weight", "attn_qkv", "x_attn", s.hidden_size, kv_dim, _is_odce8_quantizable("attn_qkv", s.hidden_size, kv_dim)),
            ProjSpec(f"{p}.self_attn.o_proj.weight", f"blk.{layer_idx}.attn_output.weight", f"{p}.self_attn.o_proj.weight", "attn_o", "x_o", q_dim, s.hidden_size, _is_odce8_quantizable("attn_o", q_dim, s.hidden_size)),
            ProjSpec(f"{p}.block_sparse_moe.gate.weight", f"blk.{layer_idx}.ffn_gate_inp.weight", f"{p}.block_sparse_moe.gate.weight", "router", "x_mlp", s.hidden_size, s.n_experts, False),
        ]
        for hf_n, gg_n, in_d, out_d in (
            ("w1", "ffn_gate_exps", s.hidden_size, s.moe_intermediate_size),
            ("w3", "ffn_up_exps", s.hidden_size, s.moe_intermediate_size),
            ("w2", "ffn_down_exps", s.moe_intermediate_size, s.hidden_size),
        ):
            projs.append(
                ProjSpec(
                    hf_name=f"{p}.block_sparse_moe.experts.*.{hf_n}.weight",
                    gguf_name=f"blk.{layer_idx}.{gg_n}.weight",
                    strata_name=f"{p}.block_sparse_moe.experts.{hf_n}.weight",
                    role="moe_expert",
                    h_key="x_mlp" if hf_n != "w2" else "x_dn",
                    in_dim=in_d,
                    out_dim=out_d,
                    quantizable=_is_odce8_quantizable("moe_expert", in_d, out_d),
                )
            )
        return projs

    def gguf_rope_permute(self, proj: ProjSpec, w: torch.Tensor) -> torch.Tensor:
        """Mixtral uses LLM_ARCH_LLAMA / LLAMA_ROPE_TYPE_NORM interleaved RoPE on q_proj & k_proj."""
        if proj.gguf_name.endswith(".attn_q.weight"):
            nh = self.spec.n_heads
        elif proj.gguf_name.endswith(".attn_k.weight"):
            nh = self.spec.n_kv_heads
        else:
            return w
        hd = self.spec.head_dim
        if w.ndim == 2 and w.shape[0] == nh * hd:
            return w.view(nh, 2, hd // 2, w.shape[1]).transpose(1, 2).contiguous().view(nh * hd, w.shape[1])
        if w.ndim == 1 and w.shape[0] == nh * hd:
            return w.view(nh, 2, hd // 2).transpose(1, 2).contiguous().view(nh * hd)
        return w

    def gguf_rope_unpermute(self, proj: ProjSpec, w: torch.Tensor) -> torch.Tensor:
        """Inverse of `MixtralAdapter.gguf_rope_permute` (interleaved -> HF split-half)."""
        if proj.gguf_name.endswith(".attn_q.weight"):
            nh = self.spec.n_heads
        elif proj.gguf_name.endswith(".attn_k.weight"):
            nh = self.spec.n_kv_heads
        else:
            return w
        hd = self.spec.head_dim
        if w.ndim == 2 and w.shape[0] == nh * hd:
            return w.view(nh, hd // 2, 2, w.shape[1]).transpose(1, 2).contiguous().view(nh * hd, w.shape[1])
        if w.ndim == 1 and w.shape[0] == nh * hd:
            return w.view(nh, hd // 2, 2).transpose(1, 2).contiguous().view(nh * hd)
        return w

    def moe_expert_hf_names(self, layer_idx: int, expert_idx: int) -> tuple[str, str, str]:
        p = f"model.layers.{layer_idx}.block_sparse_moe.experts.{expert_idx}"
        return (f"{p}.w1.weight", f"{p}.w3.weight", f"{p}.w2.weight")

    def moe_router_hf_names(self, layer_idx: int) -> tuple[str, str | None]:
        return (f"model.layers.{layer_idx}.block_sparse_moe.gate.weight", None)

    def forward_layer_calib(
        self,
        layer_idx: int,
        h: torch.Tensor,
        weights: dict[str, torch.Tensor],
        quant_linears: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
        expert_h_acc: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h_inputs: dict[str, torch.Tensor] = {}
        h_mid = self._forward_gqa_attn_calib(layer_idx, h, weights, quant_linears, h_inputs)
        h_next = self._forward_moe_ffn_calib(layer_idx, h_mid, weights, quant_linears, h_inputs, expert_h_acc)
        return h_next, h_inputs

    def layer_norms(self, layer_idx: int) -> dict[str, str]:
        p = f"model.layers.{layer_idx}"
        return {
            f"{p}.input_layernorm.weight": f"blk.{layer_idx}.attn_norm.weight",
            f"{p}.post_attention_layernorm.weight": f"blk.{layer_idx}.ffn_norm.weight",
        }


class DeepSeekAdapter(ArchAdapter):
    """DeepSeek-V2 / V3 adapter (MLA + dense early layers + sigmoid/grouped-bias MoE)."""

    def _build_spec(self, config: dict[str, Any]) -> ArchSpec:
        tc = _text_cfg(config)
        mt = str(tc.get("model_type", "deepseek_v3")).lower()
        H = int(tc["hidden_size"])
        nh = int(tc["num_attention_heads"])
        n_exp = int(tc.get("n_routed_experts", 0))
        n_shared = int(tc.get("n_shared_experts", 0))
        moe_i = int(tc.get("moe_intermediate_size", 0))
        scoring = str(tc.get("scoring_func", "softmax")).lower()
        rs = _parse_rope_scaling(tc)
        return ArchSpec(
            family="deepseek",
            model_type=mt,
            is_moe=n_exp > 0,
            attn_type="mla",
            ffn_type="moe_swiglu" if n_exp > 0 else "dense_swiglu",
            norm_type="rmsnorm",
            rope_theta=_rope_theta(tc, 10000.0),
            rope_dim=int(tc.get("qk_rope_head_dim", 64)),
            n_layers=int(tc["num_hidden_layers"]),
            hidden_size=H,
            n_heads=nh,
            n_kv_heads=1,
            head_dim=int(tc.get("qk_nope_head_dim", 128)) + int(tc.get("qk_rope_head_dim", 64)),
            intermediate_size=int(tc["intermediate_size"]),
            n_experts=n_exp,
            top_k=int(tc.get("num_experts_per_tok", 0)),
            moe_intermediate_size=moe_i,
            n_shared_experts=n_shared,
            shared_intermediate_size=moe_i * n_shared,
            router_type="sigmoid_bias" if scoring == "sigmoid" else "softmax",
            norm_topk_prob=bool(tc.get("norm_topk_prob", scoring == "sigmoid")),
            routed_scaling_factor=float(tc.get("routed_scaling_factor", 1.0)),
            n_group=int(tc.get("n_group", 0)),
            topk_group=int(tc.get("topk_group", 0)),
            first_k_dense_replace=int(tc.get("first_k_dense_replace", 0)),
            q_lora_rank=int(tc.get("q_lora_rank") or 0),
            kv_lora_rank=int(tc.get("kv_lora_rank", 512)),
            qk_nope_head_dim=int(tc.get("qk_nope_head_dim", 128)),
            qk_rope_head_dim=int(tc.get("qk_rope_head_dim", 64)),
            v_head_dim=int(tc.get("v_head_dim", 128)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", False)),
            vocab_size=int(tc.get("vocab_size", 0)),
            bos_token_id=_first_int(tc.get("bos_token_id", 0)),
            eos_token_id=_first_int(tc.get("eos_token_id", 0)),
            **rs,
        )

    def layer_projections(self, layer_idx: int) -> list[ProjSpec]:
        s = self.spec
        p = f"model.layers.{layer_idx}"
        projs: list[ProjSpec] = []
        # MLA attention projections
        q_out = s.n_heads * (s.qk_nope_head_dim + s.qk_rope_head_dim)
        kv_a_out = s.kv_lora_rank + s.qk_rope_head_dim
        kv_b_out = s.n_heads * (s.qk_nope_head_dim + s.v_head_dim)
        if s.q_lora_rank > 0:
            projs.append(ProjSpec(f"{p}.self_attn.q_a_proj.weight", f"blk.{layer_idx}.attn_q_a.weight", f"{p}.self_attn.q_a_proj.weight", "mla_proj", "x_attn", s.hidden_size, s.q_lora_rank, _is_odce8_quantizable("mla_proj", s.hidden_size, s.q_lora_rank)))
            projs.append(ProjSpec(f"{p}.self_attn.q_b_proj.weight", f"blk.{layer_idx}.attn_q_b.weight", f"{p}.self_attn.q_b_proj.weight", "mla_proj", "x_q_b", s.q_lora_rank, q_out, _is_odce8_quantizable("mla_proj", s.q_lora_rank, q_out)))
        else:
            projs.append(ProjSpec(f"{p}.self_attn.q_proj.weight", f"blk.{layer_idx}.attn_q.weight", f"{p}.self_attn.q_proj.weight", "mla_proj", "x_attn", s.hidden_size, q_out, _is_odce8_quantizable("mla_proj", s.hidden_size, q_out)))
        projs.append(ProjSpec(f"{p}.self_attn.kv_a_proj_with_mqa.weight", f"blk.{layer_idx}.attn_kv_a_mqa.weight", f"{p}.self_attn.kv_a_proj_with_mqa.weight", "mla_proj", "x_attn", s.hidden_size, kv_a_out, _is_odce8_quantizable("mla_proj", s.hidden_size, kv_a_out)))
        projs.append(ProjSpec(f"{p}.self_attn.kv_b_proj.weight", f"blk.{layer_idx}.attn_kv_b.weight", f"{p}.self_attn.kv_b_proj.weight", "mla_proj", "x_kv_b", s.kv_lora_rank, kv_b_out, False))
        o_in = s.n_heads * s.v_head_dim
        projs.append(ProjSpec(f"{p}.self_attn.o_proj.weight", f"blk.{layer_idx}.attn_output.weight", f"{p}.self_attn.o_proj.weight", "attn_o", "x_o", o_in, s.hidden_size, _is_odce8_quantizable("attn_o", o_in, s.hidden_size)))

        # Dense early layers vs routed MoE layers
        if not s.is_moe or layer_idx < s.first_k_dense_replace:
            for hf_n, gg_n, role, h_key, in_d, out_d in (
                ("gate_proj", "ffn_gate", "ffn_gate_up", "x_mlp", s.hidden_size, s.intermediate_size),
                ("up_proj", "ffn_up", "ffn_gate_up", "x_mlp", s.hidden_size, s.intermediate_size),
                ("down_proj", "ffn_down", "ffn_down", "x_dn", s.intermediate_size, s.hidden_size),
            ):
                projs.append(ProjSpec(f"{p}.mlp.{hf_n}.weight", f"blk.{layer_idx}.{gg_n}.weight", f"{p}.mlp.{hf_n}.weight", role, h_key, in_d, out_d, _is_odce8_quantizable(role, in_d, out_d)))
        else:
            projs.append(ProjSpec(f"{p}.mlp.gate.weight", f"blk.{layer_idx}.ffn_gate_inp.weight", f"{p}.mlp.gate.weight", "router", "x_mlp", s.hidden_size, s.n_experts, False))
            for hf_n, gg_n, in_d, out_d in (
                ("gate_proj", "ffn_gate_exps", s.hidden_size, s.moe_intermediate_size),
                ("up_proj", "ffn_up_exps", s.hidden_size, s.moe_intermediate_size),
                ("down_proj", "ffn_down_exps", s.moe_intermediate_size, s.hidden_size),
            ):
                projs.append(ProjSpec(f"{p}.mlp.experts.*.{hf_n}.weight", f"blk.{layer_idx}.{gg_n}.weight", f"{p}.mlp.experts.{hf_n}.weight", "moe_expert", "x_mlp" if hf_n != "down_proj" else "x_dn", in_d, out_d, _is_odce8_quantizable("moe_expert", in_d, out_d)))
            if s.n_shared_experts > 0:
                si = s.shared_intermediate_size
                for hf_n, gg_n, h_key, in_d, out_d in (
                    ("gate_proj", "ffn_gate_shexp", "x_mlp", s.hidden_size, si),
                    ("up_proj", "ffn_up_shexp", "x_mlp", s.hidden_size, si),
                    ("down_proj", "ffn_down_shexp", "x_shared_dn", si, s.hidden_size),
                ):
                    projs.append(ProjSpec(f"{p}.mlp.shared_experts.{hf_n}.weight", f"blk.{layer_idx}.{gg_n}.weight", f"{p}.mlp.shared_experts.{hf_n}.weight", "shared_exp", h_key, in_d, out_d, _is_odce8_quantizable("shared_exp", in_d, out_d)))
        return projs

    def layer_norms(self, layer_idx: int) -> dict[str, str]:
        p = f"model.layers.{layer_idx}"
        norms = {
            f"{p}.input_layernorm.weight": f"blk.{layer_idx}.attn_norm.weight",
            f"{p}.post_attention_layernorm.weight": f"blk.{layer_idx}.ffn_norm.weight",
            f"{p}.self_attn.kv_a_layernorm.weight": f"blk.{layer_idx}.attn_kv_a_norm.weight",
        }
        if self.spec.q_lora_rank > 0:
            norms[f"{p}.self_attn.q_a_layernorm.weight"] = f"blk.{layer_idx}.attn_q_a_norm.weight"
        return norms

    def moe_router_hf_names(self, layer_idx: int) -> tuple[str, str | None]:
        return (
            f"model.layers.{layer_idx}.mlp.gate.weight",
            f"model.layers.{layer_idx}.mlp.gate.e_score_correction_bias",
        )

    def forward_layer_calib(
        self,
        layer_idx: int,
        h: torch.Tensor,
        weights: dict[str, torch.Tensor],
        quant_linears: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
        expert_h_acc: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        s = self.spec
        p = f"model.layers.{layer_idx}"
        h_inputs: dict[str, torch.Tensor] = {}
        B, T, _ = h.shape

        x_attn = _rmsnorm(h, weights[f"{p}.input_layernorm.weight"].to(h.device), s.rms_norm_eps)
        h_inputs["x_attn"] = x_attn.detach().reshape(-1, x_attn.shape[-1])

        if s.q_lora_rank > 0:
            qa = _linear_fn(f"{p}.self_attn.q_a_proj.weight", x_attn, weights, None, quant_linears)
            qa = _rmsnorm(qa, weights[f"{p}.self_attn.q_a_layernorm.weight"].to(h.device), s.rms_norm_eps)
            h_inputs["x_q_b"] = qa.detach().reshape(-1, qa.shape[-1])
            q = _linear_fn(f"{p}.self_attn.q_b_proj.weight", qa, weights, None, quant_linears)
        else:
            q = _linear_fn(f"{p}.self_attn.q_proj.weight", x_attn, weights, None, quant_linears)

        nope = s.qk_nope_head_dim
        rdim = s.qk_rope_head_dim
        vdim = s.v_head_dim
        R = s.kv_lora_rank
        q = q.view(B, T, s.n_heads, nope + rdim).transpose(1, 2)  # [B, nh, T, nope+rdim]
        q_nope, q_pe = torch.split(q, [nope, rdim], dim=-1)

        kv_a = _linear_fn(f"{p}.self_attn.kv_a_proj_with_mqa.weight", x_attn, weights, None, quant_linears)
        c_kv, k_pe = torch.split(kv_a, [R, rdim], dim=-1)
        c_kv = _rmsnorm(c_kv, weights[f"{p}.self_attn.kv_a_layernorm.weight"].to(h.device), s.rms_norm_eps)
        h_inputs["x_kv_b"] = c_kv.detach().reshape(-1, c_kv.shape[-1])

        q_pe = _apply_rope_interleaved(
            q_pe,
            s.rope_theta,
            rdim,
            scaling_type=s.rope_scaling_type,
            factor=s.rope_scaling_factor,
            orig_max_pos=s.rope_orig_max_pos,
            low_freq_factor=s.rope_low_freq_factor,
            high_freq_factor=s.rope_high_freq_factor,
            beta_fast=s.rope_yarn_beta_fast,
            beta_slow=s.rope_yarn_beta_slow,
        )
        k_pe = _apply_rope_interleaved(
            k_pe.unsqueeze(1),
            s.rope_theta,
            rdim,
            scaling_type=s.rope_scaling_type,
            factor=s.rope_scaling_factor,
            orig_max_pos=s.rope_orig_max_pos,
            low_freq_factor=s.rope_low_freq_factor,
            high_freq_factor=s.rope_high_freq_factor,
            beta_fast=s.rope_yarn_beta_fast,
            beta_slow=s.rope_yarn_beta_slow,
        )  # [B, 1, T, rdim]

        kv_b = _linear_fn(f"{p}.self_attn.kv_b_proj.weight", c_kv, weights, None, quant_linears)
        kv_b = kv_b.view(B, T, s.n_heads, nope + vdim).transpose(1, 2)  # [B, nh, T, nope+vdim]
        k_nope, v = torch.split(kv_b, [nope, vdim], dim=-1)

        q_full = torch.cat((q_nope, q_pe), dim=-1)
        k_full = torch.cat((k_nope, k_pe.expand(-1, s.n_heads, -1, -1)), dim=-1)
        scale = s.attn_scale if s.attn_scale > 0.0 else (1.0 / math.sqrt(nope + rdim))
        if s.attn_scale <= 0.0 and s.rope_scaling_type == "yarn" and s.rope_scaling_factor > 1.0 and s.rope_yarn_mscale_all_dim > 0.0:
            mscale = 0.1 * s.rope_yarn_mscale_all_dim * math.log(s.rope_scaling_factor) + 1.0
            scale *= mscale * mscale
        attn_out = F.scaled_dot_product_attention(q_full, k_full, v, is_causal=True, scale=scale)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, s.n_heads * vdim)
        h_inputs["x_o"] = attn_out.detach().reshape(-1, attn_out.shape[-1])

        o = _linear_fn(f"{p}.self_attn.o_proj.weight", attn_out, weights, None, quant_linears)
        h_mid = h + o

        if self.is_layer_moe(layer_idx):
            h_next = self._forward_moe_ffn_calib(layer_idx, h_mid, weights, quant_linears, h_inputs, expert_h_acc)
        else:
            h_next = self._forward_dense_ffn_calib(layer_idx, h_mid, weights, quant_linears, h_inputs)
        return h_next, h_inputs


class MuseGlimmerAdapter(ArchAdapter):
    """Meta Muse Glimmer 1.5 (30B Dense + Vision) adapter.

    Features:
      - Scaleless embed_norm (eps=1e-5)
      - Pre/post attn & FFN RMSNorm with (1 + w); post-norms use post_norm_eps (1e-8)
      - Final output_norm without +1 shift (eps=1e-5)
      - Scaleless QK-norm with qk_scale_factor folded into synthesized q_norm (k_norm = 1.0)
      - 3:1 sliding window (2048) + RoPE (500k) / full global NoPE attention pattern
      - Attention output gate: attn_out * sigmoid(self_attn.gate_proj @ attn_inp) before o_proj
      - Interleaved RoPE permutation for GGUF q_proj / k_proj (matches muse-glimmer.cpp)
      - Final logit multiplier + tanh softcap
      - High-precision protection: tiny k_proj/v_proj (kv_dim <= 512) stay Q8_0/S8_K
    """

    def _build_spec(self, config: dict[str, Any]) -> ArchSpec:
        tc = _text_cfg(config)
        mt = str(tc.get("model_type", config.get("model_type", "muse_glimmer_text"))).lower()
        H = int(tc["hidden_size"])
        nh = int(tc["num_attention_heads"])
        nkv = int(tc["num_key_value_heads"])
        hd = int(tc.get("head_dim", H // nh))
        sw = int(tc.get("sliding_window") or 2048)
        n_layers = int(tc["num_hidden_layers"])
        layer_types = tc.get("layer_types") if isinstance(tc.get("layer_types"), list) else []
        layer_rope_theta = tc.get("layer_rope_theta") if isinstance(tc.get("layer_rope_theta"), list) else []
        sw_period = 4
        if layer_types and len(layer_types) >= 4:
            full_indices = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
            if full_indices:
                sw_period = full_indices[0] + 1
        if layer_rope_theta:
            no_rope = [i for i, th in enumerate(layer_rope_theta) if not th]
        elif layer_types:
            no_rope = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
        else:
            no_rope = [i for i in range(n_layers) if (i + 1) % sw_period == 0]
        self._qk_scale_factor = float(tc.get("qk_scale_factor", 1.0))
        rs = _parse_rope_scaling(tc)
        return ArchSpec(
            family="muse_glimmer",
            model_type=mt,
            is_moe=False,
            attn_type="gqa",
            ffn_type="dense_swiglu",
            norm_type="rmsnorm_plus1",
            post_norm=True,
            qk_norm=True,
            embed_norm=True,
            post_norm_eps=float(tc.get("post_norm_eps", 1e-8)),
            final_norm_plus1=False,
            qk_norm_plus1=False,
            attn_gate=True,
            logit_scale=float(tc.get("output_multiplier", 1.0)),
            final_logit_softcap=float(tc.get("final_logit_softcapping") or 0.0),
            sliding_window=sw,
            sliding_window_pattern="every_n",
            sliding_window_period=sw_period,
            rope_theta=_rope_theta(tc, 500000.0),
            rope_dim=hd,
            n_layers=int(tc["num_hidden_layers"]),
            hidden_size=H,
            n_heads=nh,
            n_kv_heads=nkv,
            head_dim=hd,
            intermediate_size=int(tc["intermediate_size"]),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", False)),
            vocab_size=int(tc.get("vocab_size", 0)),
            bos_token_id=_first_int(tc.get("bos_token_id", 200000)),
            eos_token_id=_first_int(tc.get("eos_token_id", 200001)),
            no_rope_layers=no_rope,
            **rs,
        )

    def layer_projections(self, layer_idx: int) -> list[ProjSpec]:
        s = self.spec
        p = f"model.layers.{layer_idx}"
        q_dim = s.n_heads * s.head_dim
        kv_dim = s.n_kv_heads * s.head_dim
        kv_quant = _is_odce8_quantizable("attn_kv", s.hidden_size, kv_dim) and kv_dim > 512
        items = [
            ("self_attn.q_proj", f"blk.{layer_idx}.attn_q", "attn_qkv", "x_attn", s.hidden_size, q_dim, _is_odce8_quantizable("attn_qkv", s.hidden_size, q_dim)),
            ("self_attn.k_proj", f"blk.{layer_idx}.attn_k", "attn_kv", "x_attn", s.hidden_size, kv_dim, kv_quant),
            ("self_attn.v_proj", f"blk.{layer_idx}.attn_v", "attn_kv", "x_attn", s.hidden_size, kv_dim, kv_quant),
            ("self_attn.gate_proj", f"blk.{layer_idx}.attn_gate", "attn_qkv", "x_attn", s.hidden_size, q_dim, _is_odce8_quantizable("attn_qkv", s.hidden_size, q_dim)),
            ("self_attn.o_proj", f"blk.{layer_idx}.attn_output", "attn_o", "x_o", q_dim, s.hidden_size, _is_odce8_quantizable("attn_o", q_dim, s.hidden_size)),
            ("mlp.gate_proj", f"blk.{layer_idx}.ffn_gate", "ffn_gate_up", "x_mlp", s.hidden_size, s.intermediate_size, _is_odce8_quantizable("ffn_gate_up", s.hidden_size, s.intermediate_size)),
            ("mlp.up_proj", f"blk.{layer_idx}.ffn_up", "ffn_gate_up", "x_mlp", s.hidden_size, s.intermediate_size, _is_odce8_quantizable("ffn_gate_up", s.hidden_size, s.intermediate_size)),
            ("mlp.down_proj", f"blk.{layer_idx}.ffn_down", "ffn_down", "x_dn", s.intermediate_size, s.hidden_size, _is_odce8_quantizable("ffn_down", s.intermediate_size, s.hidden_size)),
        ]
        return [
            ProjSpec(
                hf_name=f"{p}.{hf}.weight",
                gguf_name=f"{gg}.weight",
                strata_name=f"{p}.{hf}.weight",
                role=role,
                h_key=h_key,
                in_dim=in_d,
                out_dim=out_d,
                quantizable=q_ok,
            )
            for hf, gg, role, h_key, in_d, out_d, q_ok in items
        ]

    def layer_norms(self, layer_idx: int) -> dict[str, str]:
        p = f"model.layers.{layer_idx}"
        return {
            f"{p}.input_layernorm.weight": f"blk.{layer_idx}.attn_norm.weight",
            f"{p}.post_attention_layernorm.weight": f"blk.{layer_idx}.post_attention_norm.weight",
            f"{p}.pre_feedforward_layernorm.weight": f"blk.{layer_idx}.ffn_norm.weight",
            f"{p}.post_feedforward_layernorm.weight": f"blk.{layer_idx}.post_ffw_norm.weight",
        }

    def synthesized_layer_norms(self, layer_idx: int) -> dict[str, tuple[str, torch.Tensor]]:
        p = f"model.layers.{layer_idx}"
        hd = self.spec.head_dim
        return {
            f"{p}.self_attn.q_norm.weight": (
                f"blk.{layer_idx}.attn_q_norm.weight",
                torch.full((hd,), self._qk_scale_factor, dtype=torch.float32),
            ),
            f"{p}.self_attn.k_norm.weight": (
                f"blk.{layer_idx}.attn_k_norm.weight",
                torch.ones((hd,), dtype=torch.float32),
            ),
        }

    def gguf_norm_transform(self, w_f32: torch.Tensor, name: str = "") -> torch.Tensor:
        return (w_f32 + 1.0) if name.endswith("layernorm.weight") else w_f32

    def gguf_rope_permute(self, proj: ProjSpec, w: torch.Tensor) -> torch.Tensor:
        """Invert HF rotate_half layout to llama.cpp interleaved (NORM) RoPE on q_proj / k_proj."""
        if proj.gguf_name.endswith(".attn_q.weight"):
            nh = self.spec.n_heads
        elif proj.gguf_name.endswith(".attn_k.weight"):
            nh = self.spec.n_kv_heads
        else:
            return w
        hd = self.spec.head_dim
        if w.ndim == 2 and w.shape[0] == nh * hd:
            return w.view(nh, 2, hd // 2, w.shape[1]).transpose(1, 2).contiguous().view(nh * hd, w.shape[1])
        if w.ndim == 1 and w.shape[0] == nh * hd:
            return w.view(nh, 2, hd // 2).transpose(1, 2).contiguous().view(nh * hd)
        return w

    def gguf_rope_unpermute(self, proj: ProjSpec, w: torch.Tensor) -> torch.Tensor:
        """Inverse of `gguf_rope_permute` (interleaved -> HF split-half)."""
        if proj.gguf_name.endswith(".attn_q.weight"):
            nh = self.spec.n_heads
        elif proj.gguf_name.endswith(".attn_k.weight"):
            nh = self.spec.n_kv_heads
        else:
            return w
        hd = self.spec.head_dim
        if w.ndim == 2 and w.shape[0] == nh * hd:
            return w.view(nh, hd // 2, 2, w.shape[1]).transpose(1, 2).contiguous().view(nh * hd, w.shape[1])
        if w.ndim == 1 and w.shape[0] == nh * hd:
            return w.view(nh, hd // 2, 2).transpose(1, 2).contiguous().view(nh * hd)
        return w

    def forward_layer_calib(
        self,
        layer_idx: int,
        h: torch.Tensor,
        weights: dict[str, torch.Tensor],
        quant_linears: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
        expert_h_acc: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        s = self.spec
        p = f"model.layers.{layer_idx}"
        post_eps = s.post_norm_eps if s.post_norm_eps > 0.0 else s.rms_norm_eps
        h_inputs: dict[str, torch.Tensor] = {}

        # Pre-attention norm (1 + w, eps = rms_norm_eps)
        x_attn = _rmsnorm(h, weights[f"{p}.input_layernorm.weight"].to(h.device), s.rms_norm_eps, plus1=True)
        h_inputs["x_attn"] = x_attn.detach().reshape(-1, x_attn.shape[-1])

        B, T, _ = h.shape
        q = _linear_fn(f"{p}.self_attn.q_proj.weight", x_attn, weights, None, quant_linears)
        k = _linear_fn(f"{p}.self_attn.k_proj.weight", x_attn, weights, None, quant_linears)
        v = _linear_fn(f"{p}.self_attn.v_proj.weight", x_attn, weights, None, quant_linears)
        attn_gate = _linear_fn(f"{p}.self_attn.gate_proj.weight", x_attn, weights, None, quant_linears)

        q = q.view(B, T, s.n_heads, s.head_dim)
        k = k.view(B, T, s.n_kv_heads, s.head_dim)
        v = v.view(B, T, s.n_kv_heads, s.head_dim)

        # Scaleless QK-norm with qk_scale_factor folded into Q
        qf = q.float()
        q = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + s.rms_norm_eps) * self._qk_scale_factor).to(h.dtype)
        kf = k.float()
        k = (kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + s.rms_norm_eps)).to(h.dtype)

        q = q.transpose(1, 2)  # [B, nh, T, hd]
        k = k.transpose(1, 2)  # [B, nkv, T, hd]
        v = v.transpose(1, 2)  # [B, nkv, T, hd]

        if layer_idx not in s.no_rope_layers:
            rdim = s.rope_dim if s.rope_dim > 0 else s.head_dim
            l_theta, l_stype = self.layer_rope_params(layer_idx)
            cos, sin = build_rope_cos_sin(
                T,
                rdim,
                l_theta,
                h.device,
                scaling_type=l_stype,
                factor=s.rope_scaling_factor,
                orig_max_pos=s.rope_orig_max_pos,
                low_freq_factor=s.rope_low_freq_factor,
                high_freq_factor=s.rope_high_freq_factor,
                beta_fast=s.rope_yarn_beta_fast,
                beta_slow=s.rope_yarn_beta_slow,
            )
            q = _apply_rope(q, cos, sin, rdim)
            k = _apply_rope(k, cos, sin, rdim)

        sw = s.sliding_window if self.layer_has_sliding_window(layer_idx) else 0
        attn_out = _gqa_attention(q, k, v, scale=1.0 / math.sqrt(s.head_dim), sliding_window=sw)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, s.n_heads * s.head_dim)
        attn_out = attn_out * torch.sigmoid(attn_gate)
        h_inputs["x_o"] = attn_out.detach().reshape(-1, attn_out.shape[-1])

        o = _linear_fn(f"{p}.self_attn.o_proj.weight", attn_out, weights, None, quant_linears)
        o = _rmsnorm(o, weights[f"{p}.post_attention_layernorm.weight"].to(h.device), post_eps, plus1=True)
        h_mid = h + o

        # Pre-FFN norm (1 + w, eps = rms_norm_eps)
        x_mlp = _rmsnorm(h_mid, weights[f"{p}.pre_feedforward_layernorm.weight"].to(h.device), s.rms_norm_eps, plus1=True)
        h_inputs["x_mlp"] = x_mlp.detach().reshape(-1, x_mlp.shape[-1])

        fg = _linear_fn(f"{p}.mlp.gate_proj.weight", x_mlp, weights, None, quant_linears)
        fu = _linear_fn(f"{p}.mlp.up_proj.weight", x_mlp, weights, None, quant_linears)
        act = F.silu(fg) * fu
        h_inputs["x_dn"] = act.detach().reshape(-1, act.shape[-1])

        dn = _linear_fn(f"{p}.mlp.down_proj.weight", act, weights, None, quant_linears)
        dn = _rmsnorm(dn, weights[f"{p}.post_feedforward_layernorm.weight"].to(h.device), post_eps, plus1=True)
        return h_mid + dn, h_inputs


def detect_adapter(config: dict[str, Any]) -> ArchAdapter:
    """Instantiate the matching `ArchAdapter` for a Hugging Face `config.json` dict."""
    mt = str(config.get("model_type", _text_cfg(config).get("model_type", ""))).lower()
    if mt in ("llama", "mistral", "qwen2", "smollm3"):
        return LlamaAdapter(config)
    if mt == "qwen3":
        return Qwen3Adapter(config)
    if mt in ("gemma2", "gemma3", "gemma3_text"):
        return GemmaAdapter(config)
    if mt in ("muse_glimmer", "muse_glimmer_text"):
        return MuseGlimmerAdapter(config)
    if mt == "qwen3_moe":
        return Qwen3MoEAdapter(config)
    if mt == "mixtral":
        return MixtralAdapter(config)
    if mt in ("deepseek_v2", "deepseek_v3"):
        return DeepSeekAdapter(config)
    raise ValueError(f"Unsupported model_type for OctaQuanta ArchAdapter: {mt!r}")
