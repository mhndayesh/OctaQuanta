"""
audit_tiered_embed.py
=====================
Controlled zero-leakage A/B audit for `T-010` Frequency-Tiered Embeddings:
  1. `qwen3`:       `Qwen3-1.7B` WikiText-2 test PPL (`60 x 512 = 30,720` tokens)
                    comparing BF16, INT8-full, INT4-g64-full, and Tiered (top 8k/16k/32k)
                    using `bpe_id` (zero-overhead prefix) and `train_freq` (WT2-train only!).
  2. `qwen4_embed`: Real untied `Qwen4-35B-A3B-FP8` `embed_tokens` & `lm_head` (`248,320 x 2,048`)
                    measuring held-out WT2-val token-weighted relative reconstruction error
                    and exact combined byte footprints.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3ForCausalLM

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from octaquanta.convert_8bit_to_odc_e8 import SafetensorsShardReader
from octaquanta.ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap, get_ram_usage_gb
from octaquanta.tiered_embed import TieredEmbeddingTable, rank_vocab_tokens

_HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
DEFAULT_QWEN3_DIR = _HF_HUB / "models--Qwen--Qwen3-1.7B" / "snapshots" / "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
DEFAULT_QWEN4_DIR = _HF_HUB / "models--Qwen--Qwen4-35B-A3B-FP8" / "snapshots" / "96ea0a8503cae69ab63ba4710bce595e50d2998e"
DEFAULT_WT2_TRAIN = _HF_HUB / "datasets--Salesforce--wikitext" / "snapshots" / "b08601e04326c79dfdd32d625aee71d232d685c3" / "wikitext-2-raw-v1" / "train-00000-of-00001.parquet"
DEFAULT_WT2_VAL = _HF_HUB / "datasets--Salesforce--wikitext" / "snapshots" / "b08601e04326c79dfdd32d625aee71d232d685c3" / "wikitext-2-raw-v1" / "validation-00000-of-00001.parquet"
DEFAULT_WT2_TEST = _HF_HUB / "datasets--Salesforce--wikitext" / "snapshots" / "b08601e04326c79dfdd32d625aee71d232d685c3" / "wikitext-2-raw-v1" / "test-00000-of-00001.parquet"


def _tokenize_parquet(path: Path, tokenizer) -> torch.Tensor:
    tbl = pq.read_table(str(path))
    text = "\n\n".join(tbl.column("text").to_pylist())
    ids = tokenizer.encode(text, add_special_tokens=False)
    return torch.tensor(ids, dtype=torch.long)


@torch.no_grad()
def _eval_ppl(model: Qwen3ForCausalLM, eval_chunks: torch.Tensor, device: torch.device, batch_size: int = 4) -> float:
    total_nll = 0.0
    total_toks = 0
    for i in range(0, eval_chunks.size(0), batch_size):
        ids = eval_chunks[i : i + batch_size].to(device)
        logits = model(input_ids=ids, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = ids[:, 1:]
        total_nll += F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="sum",
        ).item()
        total_toks += shift_labels.numel()
        del logits, shift_logits, shift_labels
    return float(math.exp(total_nll / max(1, total_toks)))


@torch.no_grad()
def run_qwen3_embed_audit(model_dir: Path, wt2_train: Path, wt2_test: Path, device: torch.device) -> dict:
    print("[qwen3_embed] Loading Qwen3-1.7B ...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    train_ids = _tokenize_parquet(wt2_train, tok)
    test_ids_all = _tokenize_parquet(wt2_test, tok)
    eval_chunks = test_ids_all[: 60 * 512].view(60, 512).contiguous()

    model = Qwen3ForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    W_emb_orig = model.model.embed_tokens.weight.detach().clone()
    W_lm_orig = None if tied else model.lm_head.weight.detach().clone()
    V, D = W_emb_orig.shape
    bf16_bytes = V * D * 2 * (1 if tied else 2)
    int8_bytes = V * (D + 2) * (1 if tied else 2)

    bf16_ppl = _eval_ppl(model, eval_chunks, device)
    print(f"  -> tied={tied} shape=({V}, {D}) | bf16_ref PPL={bf16_ppl:.4f} ({bf16_bytes/1e6:.1f} MB)", flush=True)

    configs = [
        ("int8_full", V, "bpe_id"),
        ("int4_g64_full", 0, "bpe_id"),
        ("bpe_id_8k", 8192, "bpe_id"),
        ("bpe_id_16k", 16384, "bpe_id"),
        ("bpe_id_32k", 32768, "bpe_id"),
        ("train_freq_8k", 8192, "train_freq"),
        ("train_freq_16k", 16384, "train_freq"),
        ("train_freq_32k", 32768, "train_freq"),
    ]
    rows = {}
    int8_ppl = None
    int4_ppl = None
    eval_flat = eval_chunks.reshape(-1)

    for name, top_k, strat in configs:
        hm = rank_vocab_tokens(V, top_k, strategy=strat, train_token_ids=train_ids if strat == "train_freq" else None)
        tbl = TieredEmbeddingTable.pack(W_emb_orig, hm, group_size=64)
        sample_ids = eval_flat[:256].to(device)
        W_dq = tbl.dequant_full(device=device, dtype=torch.bfloat16)
        rt_diff = float((tbl.dequant_rows(sample_ids).to(torch.bfloat16) - W_dq[sample_ids]).abs().max().item())
        assert rt_diff == 0.0, f"{name} rt_diff={rt_diff}"
        model.model.embed_tokens.weight.data.copy_(W_dq)
        nb = tbl.byte_size()
        if not tied and W_lm_orig is not None:
            tbl_lm = TieredEmbeddingTable.pack(W_lm_orig, hm, group_size=64)
            model.lm_head.weight.data.copy_(tbl_lm.dequant_full(device=device, dtype=torch.bfloat16))
            nb += tbl_lm.byte_size()
            del tbl_lm
        ppl = _eval_ppl(model, eval_chunks, device)
        hit_pct = 100.0 * float(hm[eval_flat].float().mean().item())
        if name == "int8_full":
            int8_ppl = ppl
        elif name == "int4_g64_full":
            int4_ppl = ppl
        rows[name] = {
            "top_k": int(top_k),
            "strategy": strat,
            "wt2_ppl": round(ppl, 4),
            "delta_ppl_vs_bf16": round(ppl - bf16_ppl, 4),
            "total_bytes": int(nb),
            "size_mb": round(nb / 1e6, 2),
            "pct_of_int8": round(100.0 * nb / int8_bytes, 1),
            "test_hot_hit_rate_pct": round(hit_pct, 2),
        }
        print(
            f"  -> {name:15s}: PPL={ppl:.4f} (dPPL={ppl-bf16_ppl:+.4f}) | "
            f"{nb/1e6:.1f} MB ({100*nb/int8_bytes:.1f}% of INT8) | hit={hit_pct:.1f}%",
            flush=True,
        )
        del tbl, W_dq
        torch.cuda.empty_cache()

    gap = (int4_ppl - int8_ppl) if (int4_ppl is not None and int8_ppl is not None) else 0.0
    for name, rec in rows.items():
        rec["delta_ppl_vs_int8"] = round(rec["wt2_ppl"] - int8_ppl, 4)
        rec["int4_gap_recovered_pct"] = (
            round(100.0 * (int4_ppl - rec["wt2_ppl"]) / gap, 1) if abs(gap) > 1e-6 else 0.0
        )

    model.model.embed_tokens.weight.data.copy_(W_emb_orig)
    del model, W_emb_orig
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model_dir": str(model_dir),
        "tied": tied,
        "shape": [int(V), int(D)],
        "bf16_ref": {"wt2_ppl": round(bf16_ppl, 4), "size_mb": round(bf16_bytes / 1e6, 2)},
        "int4_minus_int8_ppl": round(gap, 4),
        "results": rows,
    }


@torch.no_grad()
def run_qwen4_embed_audit(qwen4_dir: Path, wt2_train: Path, wt2_val: Path, device: torch.device) -> dict:
    print("[qwen4_embed] Loading Qwen4-35B-A3B-FP8 embed_tokens & lm_head ...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(qwen4_dir), trust_remote_code=False)
    train_ids = _tokenize_parquet(wt2_train, tok)
    val_ids = _tokenize_parquet(wt2_val, tok)

    with SafetensorsShardReader(qwen4_dir) as r:
        W_emb_cpu = r.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
        W_lm_cpu = r.get_tensor("lm_head.weight").to(torch.bfloat16).contiguous()
        r.close()

    V, D = W_emb_cpu.shape
    val_ids = val_ids[(val_ids >= 0) & (val_ids < V)]
    val_counts = torch.bincount(val_ids, minlength=V).float()
    val_w_sq_emb = float((W_emb_cpu.float().pow(2).sum(dim=1) * val_counts).sum().item())
    val_w_sq_lm = float((W_lm_cpu.float().pow(2).sum(dim=1) * val_counts).sum().item())
    frob_sq_emb = float(W_emb_cpu.float().pow(2).sum().item())
    frob_sq_lm = float(W_lm_cpu.float().pow(2).sum().item())
    int8_pair_bytes = 2 * V * (D + 2)

    configs = [
        ("int8_full", V, "bpe_id"),
        ("int4_g64_full", 0, "bpe_id"),
        ("bpe_id_16k", 16384, "bpe_id"),
        ("bpe_id_32k", 32768, "bpe_id"),
        ("train_freq_16k", 16384, "train_freq"),
        ("train_freq_32k", 32768, "train_freq"),
    ]
    out_rows = {}
    for name, top_k, strat in configs:
        hm = rank_vocab_tokens(V, top_k, strategy=strat, train_token_ids=train_ids if strat == "train_freq" else None)
        hit_pct = 100.0 * float(hm[val_ids].float().mean().item())
        tot_b = 0
        metrics = {}
        for tag, W_cpu, val_sq, frob_sq in (
            ("embed", W_emb_cpu, val_w_sq_emb, frob_sq_emb),
            ("lm_head", W_lm_cpu, val_w_sq_lm, frob_sq_lm),
        ):
            W_g = W_cpu.to(device)
            tbl = TieredEmbeddingTable.pack(W_g, hm, group_size=64, chunk_rows=32768)
            tot_b += tbl.byte_size()
            err_val_sq = 0.0
            err_frob_sq = 0.0
            for s in range(0, V, 32768):
                e = min(V, s + 32768)
                ids = torch.arange(s, e, device=device, dtype=torch.long)
                diff2 = (tbl.dequant_rows(ids) - W_g[s:e].float()).pow(2).sum(dim=1)
                err_frob_sq += float(diff2.sum().item())
                err_val_sq += float((diff2 * val_counts[s:e].to(device)).sum().item())
            metrics[f"{tag}_val_weighted_rel_pct"] = round(100.0 * math.sqrt(err_val_sq / max(1e-12, val_sq)), 3)
            metrics[f"{tag}_frob_rel_pct"] = round(100.0 * math.sqrt(err_frob_sq / max(1e-12, frob_sq)), 3)
            del tbl, W_g
            torch.cuda.empty_cache()

        out_rows[name] = {
            "top_k": int(top_k),
            "strategy": strat,
            "pair_bytes": int(tot_b),
            "pair_mb": round(tot_b / 1e6, 2),
            "pct_of_int8": round(100.0 * tot_b / int8_pair_bytes, 1),
            "val_hot_hit_rate_pct": round(hit_pct, 2),
            **metrics,
        }
        print(
            f"  -> {name:15s}: {tot_b/1e6:.1f} MB ({100*tot_b/int8_pair_bytes:.1f}% INT8) | hit={hit_pct:.1f}% | "
            f"embed val_rel={metrics['embed_val_weighted_rel_pct']:.3f}% frob={metrics['embed_frob_rel_pct']:.3f}% | "
            f"lm val_rel={metrics['lm_head_val_weighted_rel_pct']:.3f}%",
            flush=True,
        )

    del W_emb_cpu, W_lm_cpu
    gc.collect()
    return {
        "qwen4_dir": str(qwen4_dir),
        "shape": [int(V), int(D)],
        "bf16_pair_mb": round(2 * V * D * 2 / 1e6, 2),
        "int8_pair_mb": round(int8_pair_bytes / 1e6, 2),
        "results": out_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="audits/t010_tiered_embed.json")
    ap.add_argument("--qwen3-dir", default=str(DEFAULT_QWEN3_DIR))
    ap.add_argument("--qwen4-dir", default=str(DEFAULT_QWEN4_DIR))
    args = ap.parse_args()

    enforce_ram_cap(DEFAULT_MAX_RAM_GB)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.84, 0)
    t0 = time.perf_counter()

    rep = {
        "ram_start": get_ram_usage_gb(),
        "qwen3": run_qwen3_embed_audit(Path(args.qwen3_dir), DEFAULT_WT2_TRAIN, DEFAULT_WT2_TEST, device),
        "qwen4_embed": run_qwen4_embed_audit(Path(args.qwen4_dir), DEFAULT_WT2_TRAIN, DEFAULT_WT2_VAL, device),
        "ram_end": get_ram_usage_gb(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[audit_tiered_embed] Saved {out_p} ({rep['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
