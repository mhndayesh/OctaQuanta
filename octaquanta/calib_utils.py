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
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .odc_e8_runtime import DEFAULT_RHT_SEEDS, make_rht_matrix, make_rht_signs_i8

DEFAULT_PROMPTS_FALLBACK = [
    # Python / Algorithms
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "class LRUCache:\n    def __init__(self, cap: int):\n        self.cap = cap\n        self.data = {}\n    def get(self, key):\n        if key not in self.data:\n            return -1\n        val = self.data.pop(key)\n        self.data[key] = val\n        return val\n    def put(self, key, val):\n        if key in self.data:\n            self.data.pop(key)\n        elif len(self.data) >= self.cap:\n            self.data.pop(next(iter(self.data)))\n        self.data[key] = val\n",
    "import asyncio\nasync def fetch_with_retry(fn, retries=3, delay=0.2):\n    for attempt in range(retries):\n        try:\n            return await fn()\n        except TimeoutError:\n            if attempt + 1 == retries:\n                raise\n            await asyncio.sleep(delay * (2 ** attempt))\n",
    # C++ / Rust / Systems
    "template <typename T>\nstd::vector<T> merge_sorted(const std::vector<T>& a, const std::vector<T>& b) {\n    std::vector<T> out; out.reserve(a.size() + b.size());\n    size_t i = 0, j = 0;\n    while (i < a.size() && j < b.size())\n        out.push_back(a[i] <= b[j] ? a[i++] : b[j++]);\n    while (i < a.size()) out.push_back(a[i++]);\n    while (j < b.size()) out.push_back(b[j++]);\n    return out;\n}\n",
    "pub fn prefix_sums(xs: &[i64]) -> Vec<i64> {\n    let mut acc = 0i64;\n    xs.iter().map(|x| { acc += x; acc }).collect()\n}\n",
    # SQL
    "SELECT u.department, COUNT(*) AS n, AVG(s.salary) AS avg_sal FROM users u JOIN salaries s ON u.id = s.user_id WHERE s.year = 2026 GROUP BY u.department HAVING COUNT(*) >= 5 ORDER BY avg_sal DESC LIMIT 10;",
    "WITH ranked AS (SELECT region, product, revenue, ROW_NUMBER() OVER (PARTITION BY region ORDER BY revenue DESC) AS rn FROM sales_quarterly) SELECT region, product, revenue FROM ranked WHERE rn <= 3;",
    # JSON / Structured data
    '{"model": "Qwen4-35B-A3B", "layers": 40, "experts": 256, "active_per_token": 8, "hidden_size": 2048, "quantization": {"codec": "odce8", "group_size": 64}}',
    '{"task": "invoice_extract", "vendor": "Northwind Supply", "currency": "USD", "items": [{"sku": "A-104", "qty": 4, "unit_price": 12.50}], "total": 50.00}',
    # Math / Linear Algebra / Reasoning
    "To solve 3x + 7 = 22, subtract 7 from both sides to get 3x = 15, then divide by 3 to obtain x = 5. Check: 3(5) + 7 = 22.",
    "In linear algebra, an orthogonal matrix Q satisfies Q^T Q = I, preserving norms and inner products under rotation. Therefore ||Q x||_2 = ||x||_2 for all vectors x.",
    "Bayes theorem states P(A|B) = P(B|A) P(A) / P(B). If a test has 95% sensitivity, 5% false positive rate, and prevalence is 1%, then P(disease|pos) = 0.0095 / (0.0095 + 0.0495) ≈ 16.1%.",
    # Multi-turn Chat / Instruction Following
    "User: How do I reduce Python memory usage when reading a 10 GB CSV?\nAssistant: Stream it in chunks with pandas.read_csv(..., chunksize=100_000) or use Polars scan_csv for lazy predicate pushdown, specifying narrow dtypes (float32, category) upfront.",
    "User: Explain the difference between latency and throughput using a highway analogy.\nAssistant: Latency is how long one car takes to drive from A to B; throughput is how many cars pass a toll booth per hour. Adding lanes boosts throughput without reducing individual trip time.",
    "User: Summarize three key steps to debug a flaky unit test.\nAssistant: 1) Isolate non-determinism (clock, RNG seed, network, filesystem order). 2) Run it in parallel loops under load to reproduce reliably. 3) Eliminate shared mutable state and replace arbitrary sleeps with explicit synchronization.",
]


def _is_forbidden_split(path: Path, base: Optional[Path] = None) -> bool:
    forbidden = {"test", "val", "validation", "dev"}
    if base is not None:
        try:
            parts = path.resolve().relative_to(base.resolve()).parts
            for part in parts:
                tokens = re.split(r"[^a-z0-9]+", part.lower())
                if any(tok in forbidden for tok in tokens):
                    return True
            return False
        except ValueError:
            pass
    for part in path.parts[:-2]:
        if part.lower() in forbidden:
            return True
    for part in (path.parent.name, path.name):
        tokens = re.split(r"[^a-z0-9]+", part.lower())
        if any(tok in forbidden for tok in tokens):
            return True
    return False


def _discover_train_parquets(extra_parquets: Optional[Sequence[Path]] = None) -> List[Path]:
    """Discover local train-split parquet files ONLY (never test/validation!)."""
    out: List[Path] = []
    if extra_parquets:
        for p in extra_parquets:
            pp = Path(p)
            if pp.exists() and not _is_forbidden_split(pp):
                out.append(pp)
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_hub.exists():
        # Prefer WikiText-103 train (huge diverse real corpus) + WikiText-2 train
        for pat in (
            "datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-*.parquet",
            "datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/train-*.parquet",
        ):
            for hit in sorted(hf_hub.glob(pat)):
                if hit not in out and not _is_forbidden_split(hit, base=hf_hub):
                    out.append(hit)
    return out


def _discover_gsm8k_train_parquets() -> List[Path]:
    out: List[Path] = []
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_hub.exists():
        for hit in sorted(hf_hub.glob("datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")):
            if not _is_forbidden_split(hit, base=hf_hub):
                out.append(hit)
    return out


def _sample_text_rows_to_chunks(
    tokenizer,
    rows: List[str],
    need_seqs: int,
    seq_len: int,
    gen: torch.Generator,
) -> List[List[int]]:
    chunks: List[List[int]] = []
    if not rows or need_seqs <= 0:
        return chunks
    stride = max(1, len(rows) // max(1, need_seqs * 2))
    buf: List[int] = []
    start = int(torch.randint(0, stride, (1,), generator=gen).item())
    for off in range(stride):
        idx = (start + off) % stride
        while idx < len(rows) and len(chunks) < need_seqs:
            buf.extend(tokenizer.encode(rows[idx] + "\n\n", add_special_tokens=False))
            while len(buf) >= seq_len and len(chunks) < need_seqs:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
            idx += stride
        if len(chunks) >= need_seqs:
            break
    return chunks


def build_diverse_calib_ids(
    tokenizer,
    n_seqs: int = 256,
    seq_len: int = 512,
    extra_parquets: Optional[Sequence[Path]] = None,
    seed: int = 2026,
) -> torch.Tensor:
    """Build deterministic, diverse multi-domain calibration chunks `[n_seqs, seq_len]`
    from strictly train-only local sources:
      - ~70% WikiText-103-raw train (evenly sampled across all shards)
      - ~15% GSM8K train math reasoning (question + answer)
      - ~15% code / SQL / JSON / math / multi-turn chat snippets
    """
    try:
        import pyarrow.parquet as pq
    except ImportError:
        pq = None

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    n_total = int(n_seqs)
    n_wiki = max(1, int(round(0.70 * n_total)))
    n_math = max(0, int(round(0.15 * n_total)))

    wiki_chunks: List[List[int]] = []
    parquets = _discover_train_parquets(extra_parquets) if pq is not None else []
    if pq is not None and parquets:
        per_shard = max(1, math.ceil(n_wiki / len(parquets)))
        for p_path in parquets:
            if len(wiki_chunks) >= n_wiki:
                break
            try:
                tbl = pq.read_table(str(p_path), columns=["text"])
                rows = [t for t in tbl.column("text").to_pylist() if isinstance(t, str) and len(t.strip()) > 40]
                want = min(per_shard, n_wiki - len(wiki_chunks))
                wiki_chunks.extend(_sample_text_rows_to_chunks(tokenizer, rows, want, seq_len, gen))
            except Exception:
                continue

    math_chunks: List[List[int]] = []
    if pq is not None and n_math > 0:
        for p_path in _discover_gsm8k_train_parquets():
            if len(math_chunks) >= n_math:
                break
            try:
                tbl = pq.read_table(str(p_path), columns=["question", "answer"])
                qs = tbl.column("question").to_pylist()
                ans = tbl.column("answer").to_pylist()
                rows = [
                    f"Question: {q.strip()}\nAnswer: {a.strip()}"
                    for q, a in zip(qs, ans)
                    if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip()
                ]
                math_chunks.extend(_sample_text_rows_to_chunks(tokenizer, rows, n_math - len(math_chunks), seq_len, gen))
            except Exception:
                continue

    misc_chunks: List[List[int]] = []
    p_idx = 0
    while len(wiki_chunks) + len(math_chunks) + len(misc_chunks) < n_total:
        txt = DEFAULT_PROMPTS_FALLBACK[p_idx % len(DEFAULT_PROMPTS_FALLBACK)]
        ids = tokenizer.encode(txt, add_special_tokens=True)
        while len(ids) < seq_len:
            p_idx += 1
            ids.extend(tokenizer.encode("\n\n" + DEFAULT_PROMPTS_FALLBACK[p_idx % len(DEFAULT_PROMPTS_FALLBACK)], add_special_tokens=False))
        misc_chunks.append(ids[:seq_len])
        p_idx += 1

    # Interleave domains deterministically so early batches also see full domain diversity
    chunks = wiki_chunks + math_chunks + misc_chunks
    perm = torch.randperm(len(chunks), generator=gen).tolist()
    chunks = [chunks[i] for i in perm[:n_total]]
    return torch.tensor(chunks, dtype=torch.long)


@torch.no_grad()
def compute_qep_target(
    W_orig: torch.Tensor,
    H_q: torch.Tensor,
    C_diff: torch.Tensor,
    alpha_qep: float = 0.5,
    damp_rel: float = 0.05,
    max_rel_shift: float = 0.25,
    release_inputs: bool = False,
) -> torch.Tensor:
    """Damped Quantization Error Propagation (QEP) target weight correction.

    Solves W_target = W_orig + alpha_qep * W_orig @ (C_diff @ H_d^{-1})
    where H_q = X_q^T @ X_q and C_diff = (X_fp - X_q)^T @ X_q.
    """
    if alpha_qep <= 0.0:
        return W_orig
    W_f = W_orig.float()
    if release_inputs and H_q.is_cuda:
        H_d = torch.empty_like(H_q, dtype=torch.float32)
        H_d.copy_(H_q)
        H_d.add_(H_q.T).mul_(0.5)
        H_q.untyped_storage().resize_(0)
    else:
        H_d = 0.5 * (H_q.float() + H_q.float().T)
    diag_mean = float(H_d.diag().mean().item())
    damp = max(1e-6, damp_rel * max(diag_mean, 1e-6))
    H_d.diagonal().add_(damp)
    L, info = torch.linalg.cholesky_ex(H_d)
    use_solve = False
    if int(info.item()) != 0:
        H_d.diagonal().add_(damp * 10.0 + 1e-3)
        L, info2 = torch.linalg.cholesky_ex(H_d)
        if int(info2.item()) != 0:
            use_solve = True
    if use_solve:
        del L
        if release_inputs and C_diff.is_cuda:
            B_rhs = C_diff.T.contiguous()
            C_diff.untyped_storage().resize_(0)
            delta_P = torch.linalg.solve(H_d, B_rhs).T.contiguous()
            del B_rhs
        else:
            delta_P = torch.linalg.solve(H_d, C_diff.float().T).T
        if release_inputs and H_d.is_cuda:
            H_d.untyped_storage().resize_(0)
        del H_d
    else:
        if release_inputs and H_d.is_cuda:
            H_d.untyped_storage().resize_(0)
        del H_d
        if release_inputs and C_diff.is_cuda:
            B_rhs = C_diff.T.contiguous()
            C_diff.untyped_storage().resize_(0)
            delta_P = torch.cholesky_solve(B_rhs, L).T.contiguous()
            del B_rhs
        else:
            delta_P = torch.cholesky_solve(C_diff.float().T, L).T
        del L
    if release_inputs and C_diff.is_cuda:
        C_diff.untyped_storage().resize_(0)
    shift = W_f @ delta_P * float(alpha_qep)
    del delta_P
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
