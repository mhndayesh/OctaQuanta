"""
calib_utils.py
==============
Reusable calibration, Quantization Error Propagation (QEP), zero-cost
SmoothQuant/AWQ channel scaling, and RHT sign optimization utilities for
OctaQuanta (ODCE8).

Strictly read-only with respect to runtime formats: every lever here improves
the quantized weights/scales without adding a single byte at inference time.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .odc_e8_runtime import DEFAULT_RHT_SEEDS, make_rht_matrix, make_rht_signs_i8

DEFAULT_PROMPTS_FALLBACK = [
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "SELECT u.department, COUNT(*) AS n, AVG(s.salary) AS avg_sal FROM users u JOIN salaries s ON u.id = s.user_id WHERE s.year = 2026 GROUP BY u.department ORDER BY avg_sal DESC LIMIT 10;",
    "To solve 3x + 7 = 22, subtract 7 from both sides to get 3x = 15, then divide by 3 to obtain x = 5.",
    "In linear algebra, an orthogonal matrix Q satisfies Q^T Q = I, preserving norms and inner products under rotation.",
    '{"model": "Qwen4-35B-A3B", "layers": 40, "experts": 256, "active_per_token": 8}',
]


def _discover_train_parquets(extra_parquets: Optional[Sequence[Path]] = None) -> List[Path]:
    """Discover local train-split parquet files ONLY (never test/validation!)."""
    out: List[Path] = []
    if extra_parquets:
        for p in extra_parquets:
            pp = Path(p)
            parts_low = [part.lower() for part in pp.parts]
            bad = any(tok in part for part in parts_low for tok in ("test", "val", "validation", "dev"))
            if pp.exists() and not bad:
                out.append(pp)
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_hub.exists():
        # Prefer WikiText-103 train (huge diverse real corpus) + WikiText-2 train
        for pat in (
            "datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-*.parquet",
            "datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/train-*.parquet",
        ):
            for hit in sorted(hf_hub.glob(pat)):
                if hit not in out:
                    out.append(hit)
    return out


def build_diverse_calib_ids(
    tokenizer,
    n_seqs: int = 256,
    seq_len: int = 256,
    extra_parquets: Optional[Sequence[Path]] = None,
    seed: int = 2026,
) -> torch.Tensor:
    """Build deterministic, diverse calibration token chunks `[n_seqs, seq_len]` from train splits only."""
    import pyarrow.parquet as pq

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    chunks: List[List[int]] = []
    parquets = _discover_train_parquets(extra_parquets)

    # Sample evenly spaced windows across train parquet text so we cover varied topics
    for p_path in parquets:
        if len(chunks) >= n_seqs:
            break
        try:
            tbl = pq.read_table(str(p_path), columns=["text"])
            rows = [t for t in tbl.column("text").to_pylist() if isinstance(t, str) and len(t.strip()) > 40]
            if not rows:
                continue
            need_seqs = n_seqs - len(chunks)
            # Sample deterministically across the entire shard
            stride = max(1, len(rows) // max(1, need_seqs * 2))
            buf: List[int] = []
            idx = int(torch.randint(0, stride, (1,), generator=gen).item())
            while idx < len(rows) and len(chunks) < n_seqs:
                buf.extend(tokenizer.encode(rows[idx] + "\n\n", add_special_tokens=False))
                while len(buf) >= seq_len and len(chunks) < n_seqs:
                    chunks.append(buf[:seq_len])
                    buf = buf[seq_len:]
                idx += stride
        except Exception:
            continue

    # Fallback pad with code/SQL/JSON/math prompts if parquet pool is smaller than n_seqs
    p_idx = 0
    while len(chunks) < n_seqs:
        txt = DEFAULT_PROMPTS_FALLBACK[p_idx % len(DEFAULT_PROMPTS_FALLBACK)]
        ids = tokenizer.encode(txt, add_special_tokens=True)
        while len(ids) < seq_len:
            p_idx += 1
            ids.extend(tokenizer.encode("\n" + DEFAULT_PROMPTS_FALLBACK[p_idx % len(DEFAULT_PROMPTS_FALLBACK)], add_special_tokens=False))
        chunks.append(ids[:seq_len])
        p_idx += 1

    return torch.tensor(chunks[:n_seqs], dtype=torch.long)


@torch.no_grad()
def compute_qep_target(
    W_orig: torch.Tensor,
    H_q: torch.Tensor,
    C_diff: torch.Tensor,
    alpha_qep: float = 0.5,
    damp_rel: float = 0.05,
    max_rel_shift: float = 0.25,
) -> torch.Tensor:
    """Damped Quantization Error Propagation (QEP) target weight correction.

    Solves W_target = W_orig + alpha_qep * W_orig @ (C_diff @ H_d^{-1})
    where H_q = X_q^T @ X_q and C_diff = (X_fp - X_q)^T @ X_q.
    """
    if alpha_qep <= 0.0:
        return W_orig
    W_f = W_orig.float()
    H_d = 0.5 * (H_q.float() + H_q.float().T)
    diag_mean = float(H_d.diag().mean().item())
    damp = max(1e-6, damp_rel * max(diag_mean, 1e-6))
    H_d.diagonal().add_(damp)
    try:
        L = torch.linalg.cholesky(H_d)
        delta_P = torch.cholesky_solve(C_diff.float().T, L).T
    except RuntimeError:
        H_d.diagonal().add_(damp * 10.0 + 1e-3)
        delta_P = torch.linalg.solve(H_d, C_diff.float().T).T
    shift = W_f @ delta_P * float(alpha_qep)
    # Clamp shift norm for numerical safety on ill-conditioned layers
    w_norm = float(W_f.norm().item())
    s_norm = float(shift.norm().item())
    if s_norm > max_rel_shift * max(w_norm, 1e-8):
        shift = shift * ((max_rel_shift * w_norm) / s_norm)
    return (W_f + shift).contiguous()


@torch.no_grad()
def compute_smooth_scales(
    H_diag: torch.Tensor,
    W_list: Sequence[torch.Tensor],
    alpha: float = 0.35,
    clip_range: Tuple[float, float] = (0.25, 4.0),
) -> torch.Tensor:
    """Compute geometric-mean-normalized, clipped AWQ/SmoothQuant diagonal scales.

    Returns 1D float32 tensor `s` of length N such that consumer projections
    scale columns by `s` (`W * s[None, :]`) and producer norm/row scales by `1 / s`.
    """
    act_rms = H_diag.float().clamp(min=1e-12).sqrt()
    w_sq_sum = torch.zeros_like(act_rms)
    for W in W_list:
        w_sq_sum = w_sq_sum + (W.float().pow(2).mean(dim=0))
    w_rms = (w_sq_sum / max(1, len(W_list))).clamp(min=1e-12).sqrt()

    s = act_rms.pow(float(alpha)) / w_rms.pow(1.0 - float(alpha))
    # Normalize by geometric mean so global weight magnitude stays unchanged
    log_mean = s.clamp(min=1e-8).log().mean()
    s = (s / log_mean.exp()).clamp(min=float(clip_range[0]), max=float(clip_range[1]))
    return s.contiguous()


@torch.no_grad()
def optimize_rht_signs(
    dim: int,
    sample_matrices: Sequence[torch.Tensor],
    device: torch.device,
    n_candidates: int = 16,
    base_seed: int = 20000,
) -> Tuple[torch.Tensor, int, float]:
    """Search deterministic ±1 RHT sign vectors to minimize normalized 4th-moment kurtosis.

    Always evaluates `DEFAULT_RHT_SEEDS.get(dim, base_seed + dim)` as candidate 0 so
    it can never return a higher-kurtosis sign vector than the default seed.
    """
    default_seed = DEFAULT_RHT_SEEDS.get(dim, base_seed + dim)
    seeds = [default_seed] + [base_seed + dim * 31 + k * 997 for k in range(1, max(1, int(n_candidates)))]

    mats = [m.to(device=device, dtype=torch.float32) for m in sample_matrices]
    best_seed = default_seed
    best_kurt = float("inf")
    base_kurt = float("inf")
    best_signs = None

    for idx, sd in enumerate(seeds):
        Q = make_rht_matrix(dim, seed=sd, device=device, dtype=torch.float32)
        k_vals: List[float] = []
        for W in mats:
            if W.size(1) == dim:
                Wr = W @ Q.T
                std = Wr.std(dim=1, keepdim=True).clamp(min=1e-8)
                k_vals.append(float((Wr / std).pow(4).mean().item()))
            elif W.size(0) == dim:
                Wr = Q @ W
                std = Wr.std(dim=1, keepdim=True).clamp(min=1e-8)
                k_vals.append(float((Wr / std).pow(4).mean().item()))
        kurt = sum(k_vals) / max(1, len(k_vals))
        if idx == 0:
            base_kurt = kurt
        if kurt < best_kurt:
            best_kurt = kurt
            best_seed = sd
            best_signs = make_rht_signs_i8(dim, seed=sd, device=device)

    ratio = best_kurt / max(base_kurt, 1e-12)
    return best_signs, best_seed, ratio
