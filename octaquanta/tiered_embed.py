"""
tiered_embed.py
===============
Frequency-tiered embedding & LM-head quantization (`T-010`):
  - **Hot tokens (top-K)**: symmetric per-row `INT8` (`fp16` row scale, `D + 2` B/row)
  - **Cold tail (remaining V - K)**: symmetric per-group `INT4` (`fp16` group scale,
    `D/2 + 2*(D/g)` B/row, nibble-packed `q + 8` in `1..15`)

Supports:
  - `strategy="bpe_id"`: contiguous prefix `id < K` (zero indirection table overhead!)
  - `strategy="train_freq"`: ranked by strictly train-split token frequency (ties broken by BPE ID)
  - Exact chunked `dequant_rows`, `dequant_full`, and `lm_head_linear` with zero OOM on
    large vocabularies (`Qwen3`: 151,936 x 2,048; `Qwen4-35B`: 248,320 x 2,048).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


@torch.no_grad()
def quantize_int8_rowwise(W: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization (`scale_f16` [R], `q_i8` [R, D])."""
    Wf = W.float()
    amax = Wf.abs().amax(dim=1).clamp(min=1e-7)
    scale_f16 = (amax / 127.0).clamp(min=1e-7).to(torch.float16)
    inv = 1.0 / scale_f16.float().unsqueeze(1).clamp(min=1e-12)
    q_i8 = torch.round(Wf * inv).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return q_i8, scale_f16.contiguous()


@torch.no_grad()
def dequant_int8_rowwise(q_i8: torch.Tensor, scale_f16: torch.Tensor) -> torch.Tensor:
    return q_i8.float() * scale_f16.float().unsqueeze(1)


@torch.no_grad()
def quantize_int4_g64(W: torch.Tensor, group_size: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group INT4 quantization (`[-7..+7]` stored as nibble `q+8` in `1..15`).
    Returns `(packed_u8 [R, D//2], scale_f16 [R, D//group_size])`.
    """
    R, D = W.shape
    assert D % group_size == 0 and group_size % 2 == 0, f"D={D} must be divisible by even group_size={group_size}"
    n_grp = D // group_size
    Wg = W.float().view(R, n_grp, group_size)
    amax = Wg.abs().amax(dim=-1).clamp(min=1e-7)
    scale_f16 = (amax / 7.0).clamp(min=1e-7).to(torch.float16)
    inv = 1.0 / scale_f16.float().unsqueeze(-1).clamp(min=1e-12)
    q = torch.round(Wg * inv).clamp(-7.0, 7.0).to(torch.int16) + 8  # [1..15]
    q_flat = q.view(R, D)
    lo = q_flat[:, 0::2].to(torch.uint8)
    hi = q_flat[:, 1::2].to(torch.uint8)
    packed = (lo | (hi << 4)).contiguous()
    return packed, scale_f16.contiguous()


@torch.no_grad()
def dequant_int4_g64(packed_u8: torch.Tensor, scale_f16: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    R, half_D = packed_u8.shape
    D = half_D * 2
    n_grp = D // group_size
    lo = (packed_u8 & 0x0F).to(torch.float32) - 8.0
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.float32) - 8.0
    q = torch.empty((R, D), device=packed_u8.device, dtype=torch.float32)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    sc = scale_f16.float().view(R, n_grp, 1)
    return (q.view(R, n_grp, group_size) * sc).view(R, D)


@torch.no_grad()
def rank_vocab_tokens(
    vocab_size: int,
    top_k: int,
    strategy: str = "bpe_id",
    train_token_ids: Optional[torch.Tensor] = None,
    row_norms: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build boolean `hot_mask [vocab_size]` with exactly `min(top_k, vocab_size)` True entries."""
    K = max(0, min(int(top_k), int(vocab_size)))
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    if K == 0:
        return mask
    if K == vocab_size:
        mask.fill_(True)
        return mask

    if strategy == "bpe_id":
        mask[:K] = True
        return mask
    if strategy == "train_freq":
        assert train_token_ids is not None, "train_freq requires train_token_ids"
        ids = train_token_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        ids = ids[(ids >= 0) & (ids < vocab_size)]
        counts = torch.bincount(ids, minlength=vocab_size).to(torch.float64)
        # Tie-break unseen tokens deterministically by smaller BPE token ID
        score = counts + (vocab_size - torch.arange(vocab_size, dtype=torch.float64)) * (1.0 / (vocab_size + 1.0))
        top_idx = torch.topk(score, k=K, largest=True, sorted=False).indices
        mask[top_idx] = True
        return mask
    if strategy == "row_norm":
        assert row_norms is not None, "row_norm requires row_norms"
        top_idx = torch.topk(row_norms.detach().cpu().float(), k=K, largest=True, sorted=False).indices
        mask[top_idx] = True
        return mask
    raise ValueError(f"Unsupported strategy={strategy!r}")


@dataclass
class TieredEmbeddingTable:
    vocab_size: int
    dim: int
    group_size: int
    hot_count: int
    is_contiguous_prefix: bool
    hot_q8: torch.Tensor        # [K, D] int8
    hot_scale: torch.Tensor     # [K] float16
    cold_q4: torch.Tensor       # [V-K, D//2] uint8
    cold_scale: torch.Tensor    # [V-K, D//g] float16
    row_to_slot: Optional[torch.Tensor] = None  # [V] int32 (>=0 hot, <0 => ~slot cold) if non-contiguous

    @classmethod
    @torch.no_grad()
    def pack(
        cls,
        W: torch.Tensor,
        hot_mask: torch.Tensor,
        group_size: int = 64,
        chunk_rows: int = 32768,
    ) -> "TieredEmbeddingTable":
        V, D = W.shape
        hm = hot_mask.detach().to(device="cpu", dtype=torch.bool).reshape(V)
        K = int(hm.sum().item())
        is_prefix = (K == 0) or (K == V) or (bool(hm[:K].all().item()) and not bool(hm[K:].any().item()))

        if is_prefix:
            row_to_slot = None
            hot_ids = torch.arange(K, dtype=torch.long)
            cold_ids = torch.arange(K, V, dtype=torch.long)
        else:
            hot_ids = hm.nonzero(as_tuple=False).squeeze(-1)
            cold_ids = (~hm).nonzero(as_tuple=False).squeeze(-1)
            row_to_slot = torch.empty(V, dtype=torch.int32)
            row_to_slot[hot_ids] = torch.arange(K, dtype=torch.int32)
            row_to_slot[cold_ids] = ~torch.arange(V - K, dtype=torch.int32)

        dev = W.device
        hot_q8 = torch.empty((K, D), dtype=torch.int8, device=dev)
        hot_scale = torch.empty((K,), dtype=torch.float16, device=dev)
        for s in range(0, K, chunk_rows):
            e = min(K, s + chunk_rows)
            idx = hot_ids[s:e].to(dev)
            q8, sc = quantize_int8_rowwise(W[idx])
            hot_q8[s:e] = q8
            hot_scale[s:e] = sc

        C = V - K
        cold_q4 = torch.empty((C, D // 2), dtype=torch.uint8, device=dev)
        cold_scale = torch.empty((C, D // group_size), dtype=torch.float16, device=dev)
        for s in range(0, C, chunk_rows):
            e = min(C, s + chunk_rows)
            idx = cold_ids[s:e].to(dev)
            q4, sc = quantize_int4_g64(W[idx], group_size=group_size)
            cold_q4[s:e] = q4
            cold_scale[s:e] = sc

        return cls(
            vocab_size=V,
            dim=D,
            group_size=group_size,
            hot_count=K,
            is_contiguous_prefix=is_prefix,
            hot_q8=hot_q8,
            hot_scale=hot_scale,
            cold_q4=cold_q4,
            cold_scale=cold_scale,
            row_to_slot=None if row_to_slot is None else row_to_slot.to(dev),
        )

    def byte_size(self) -> int:
        n = (
            self.hot_q8.numel() * self.hot_q8.element_size()
            + self.hot_scale.numel() * self.hot_scale.element_size()
            + self.cold_q4.numel() * self.cold_q4.element_size()
            + self.cold_scale.numel() * self.cold_scale.element_size()
        )
        if self.row_to_slot is not None:
            n += self.row_to_slot.numel() * self.row_to_slot.element_size()
        return int(n)

    @torch.no_grad()
    def dequant_rows(self, ids: torch.Tensor) -> torch.Tensor:
        dev = self.hot_q8.device
        orig_shape = ids.shape
        flat = ids.to(device=dev, dtype=torch.long).reshape(-1)
        out = torch.empty((flat.numel(), self.dim), device=dev, dtype=torch.float32)
        if self.is_contiguous_prefix:
            is_hot = flat < self.hot_count
            if bool(is_hot.any().item()):
                hs = flat[is_hot]
                out[is_hot] = dequant_int8_rowwise(self.hot_q8[hs], self.hot_scale[hs])
            is_cold = ~is_hot
            if bool(is_cold.any().item()):
                cs = flat[is_cold] - self.hot_count
                out[is_cold] = dequant_int4_g64(self.cold_q4[cs], self.cold_scale[cs], self.group_size)
        else:
            assert self.row_to_slot is not None
            slots = self.row_to_slot[flat]
            is_hot = slots >= 0
            if bool(is_hot.any().item()):
                hs = slots[is_hot].long()
                out[is_hot] = dequant_int8_rowwise(self.hot_q8[hs], self.hot_scale[hs])
            is_cold = ~is_hot
            if bool(is_cold.any().item()):
                cs = (~slots[is_cold]).long()
                out[is_cold] = dequant_int4_g64(self.cold_q4[cs], self.cold_scale[cs], self.group_size)
        return out.view(*orig_shape, self.dim)

    @torch.no_grad()
    def dequant_full(
        self,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        chunk_rows: int = 16384,
    ) -> torch.Tensor:
        target_dev = self.hot_q8.device if device is None else device
        out = torch.empty((self.vocab_size, self.dim), device=target_dev, dtype=dtype)
        for s in range(0, self.vocab_size, chunk_rows):
            e = min(self.vocab_size, s + chunk_rows)
            ids = torch.arange(s, e, device=self.hot_q8.device, dtype=torch.long)
            out[s:e] = self.dequant_rows(ids).to(device=target_dev, dtype=dtype)
        return out

    @torch.no_grad()
    def lm_head_linear(self, x: torch.Tensor, chunk_rows: int = 16384) -> torch.Tensor:
        dev = self.hot_q8.device
        orig_shape = x.shape[:-1]
        x2 = x.to(device=dev, dtype=torch.float32).reshape(-1, self.dim)
        out = torch.empty((x2.size(0), self.vocab_size), device=dev, dtype=torch.float32)
        for s in range(0, self.vocab_size, chunk_rows):
            e = min(self.vocab_size, s + chunk_rows)
            ids = torch.arange(s, e, device=dev, dtype=torch.long)
            w_ch = self.dequant_rows(ids)
            out[:, s:e] = F.linear(x2, w_ch)
        return out.view(*orig_shape, self.vocab_size)


def _self_test() -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    V, D = 2048, 512
    W = torch.randn((V, D), device=dev, dtype=torch.float32) * 0.05

    # 1) INT4 nibble pack/unpack exactness
    q4, sc4 = quantize_int4_g64(W, group_size=64)
    w4 = dequant_int4_g64(q4, sc4, group_size=64)
    cos4 = float(F.cosine_similarity(W.flatten(), w4.flatten(), dim=0).item())
    assert q4.shape == (V, D // 2) and sc4.shape == (V, D // 64) and cos4 > 0.99

    # 2) Contiguous prefix (bpe_id)
    hm_bpe = rank_vocab_tokens(V, 512, strategy="bpe_id")
    t_bpe = TieredEmbeddingTable.pack(W, hm_bpe, group_size=64)
    assert t_bpe.is_contiguous_prefix and t_bpe.row_to_slot is None
    w_bpe = t_bpe.dequant_full(dtype=torch.float32)
    ids = torch.randint(0, V, (3, 17), device=dev)
    row_diff = float((t_bpe.dequant_rows(ids) - w_bpe[ids]).abs().max().item())
    x = torch.randn((2, 5, D), device=dev)
    lm_diff = float((t_bpe.lm_head_linear(x) - F.linear(x, w_bpe)).abs().max().item())
    assert row_diff <= 1e-6 and lm_diff <= 1e-4

    # 3) Permuted train_freq
    fake_train = torch.randint(500, 1500, (10000,))
    hm_freq = rank_vocab_tokens(V, 512, strategy="train_freq", train_token_ids=fake_train)
    t_freq = TieredEmbeddingTable.pack(W, hm_freq, group_size=64)
    assert not t_freq.is_contiguous_prefix and t_freq.row_to_slot is not None
    w_freq = t_freq.dequant_full(dtype=torch.float32)
    row_diff2 = float((t_freq.dequant_rows(ids) - w_freq[ids]).abs().max().item())
    lm_diff2 = float((t_freq.lm_head_linear(x) - F.linear(x, w_freq)).abs().max().item())
    assert row_diff2 <= 1e-6 and lm_diff2 <= 1e-4

    b_i8 = V * (D + 2)
    print(
        f"[1] INT4-g64 cos={cos4:.5f} | bpe_id row_diff={row_diff:.2e} lm_diff={lm_diff:.2e} "
        f"| train_freq row_diff={row_diff2:.2e} lm_diff={lm_diff2:.2e} "
        f"| tiered={t_bpe.byte_size()/1e6:.2f}MB vs INT8={b_i8/1e6:.2f}MB ({100*t_bpe.byte_size()/b_i8:.1f}%)"
    )
    print("ALL TIERED EMBEDDING TESTS PASSED!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.test:
        _self_test()
