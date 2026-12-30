"""Multi-architecture adapter, HF parity, and `.strata v2` container tests."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from octaquanta.arch_adapters import (
    DeepSeekAdapter,
    GemmaAdapter,
    LlamaAdapter,
    MixtralAdapter,
    MuseGlimmerAdapter,
    Qwen3Adapter,
    Qwen3MoEAdapter,
    _apply_rope_interleaved,
    _route_moe_tokens,
    compute_llama3_rope_freq_factors,
    compute_rope_inv_freq,
    detect_adapter,
)
from octaquanta.odc_e8_runtime import (
    make_rht_signs_for_dim,
    rht_block_inverse,
    rotate_weight_block_rht,
)
from octaquanta.quantize_model import StreamingSafetensorsReader, _dequant_fp8_block
from octaquanta.strata_v2_writer import (
    StrataV2Writer,
    pack_s8k_strata,
    read_strata_v2,
    unpack_s8k_strata,
)

HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"


def _load_cached_cfg(repo_dir: str) -> dict | None:
    snaps = sorted((HF_HUB / repo_dir / "snapshots").glob("*"))
    if not snaps:
        return None
    cfg_p = snaps[-1] / "config.json"
    return json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else None


def test_adapter_detection_and_fallbacks() -> None:
    print("[1/5] Adapter detection, tensor maps & non-256 fallbacks ...")
    # 1. SmolLM2-360M (llama family, H=960, kv_dim=320 -> non-256 fallback; synthetic fallback if uncached)
    cfg_smol = _load_cached_cfg("models--HuggingFaceTB--SmolLM2-360M-Instruct") or {
        "model_type": "llama",
        "hidden_size": 960,
        "intermediate_size": 2560,
        "num_hidden_layers": 32,
        "num_attention_heads": 15,
        "num_key_value_heads": 5,
    }
    ad = detect_adapter(cfg_smol)
    assert isinstance(ad, LlamaAdapter)
    projs = {p.gguf_name: p for p in ad.layer_projections(0)}
    assert not projs["blk.0.attn_q.weight"].quantizable, "H=960 must fall back"
    assert not projs["blk.0.attn_k.weight"].quantizable, "kv_dim=320 must fall back"
    assert not projs["blk.0.ffn_gate.weight"].quantizable, "in=960 must fall back"

    # 2. Qwen3-0.6B (explicit head_dim=128 != 1024/16; synthetic fallback if uncached)
    cfg_q3 = _load_cached_cfg("models--Qwen--Qwen3-0.6B") or {
        "model_type": "qwen3",
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
    }
    ad = detect_adapter(cfg_q3)
    assert isinstance(ad, Qwen3Adapter)
    assert ad.spec.qk_norm is True
    projs = {p.gguf_name: p for p in ad.layer_projections(0)}
    assert projs["blk.0.attn_q.weight"].out_dim == 2048
    assert projs["blk.0.attn_q.weight"].quantizable is True
    assert "blk.0.attn_q_norm.weight" in ad.layer_norms(0).values()

    # 3. Real or synthetic Gemma-2-2B (1+w RMSNorm, GeGLU, softcap, SWA)
    cfg_g2 = _load_cached_cfg("models--google--gemma-2-2b-it") or {
        "model_type": "gemma2",
        "hidden_size": 2304,
        "intermediate_size": 9216,
        "num_hidden_layers": 26,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "query_pre_attn_scalar": 256,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0,
        "sliding_window": 4096,
    }
    ad_g2 = detect_adapter(cfg_g2)
    assert isinstance(ad_g2, GemmaAdapter)
    assert ad_g2.spec.norm_type == "rmsnorm_plus1"
    assert ad_g2.spec.ffn_type == "dense_geglu"
    assert abs(ad_g2.spec.embed_scale - math.sqrt(2304)) < 1e-6
    assert ad_g2.layer_has_sliding_window(0) is True
    assert ad_g2.layer_has_sliding_window(1) is False
    w_t = torch.tensor([0.25, -0.5])
    assert torch.allclose(ad_g2.gguf_norm_transform(w_t), w_t + 1.0)
    projs_g2 = {p.gguf_name: p for p in ad_g2.layer_projections(0)}
    assert projs_g2["blk.0.ffn_gate.weight"].quantizable is True  # 2304 x 9216 both % 256 == 0

    # 4. Synthetic Qwen3-MoE, Mixtral, DeepSeek-V3
    ad_q3m = detect_adapter({
        "model_type": "qwen3_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 768,
    })
    assert isinstance(ad_q3m, Qwen3MoEAdapter) and ad_q3m.spec.is_moe

    ad_mix = detect_adapter({
        "model_type": "mixtral",
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
    })
    assert isinstance(ad_mix, MixtralAdapter) and ad_mix.spec.router_type == "softmax"

    ad_ds = detect_adapter({
        "model_type": "deepseek_v3",
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "num_hidden_layers": 4,
        "num_attention_heads": 128,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048,
        "first_k_dense_replace": 1,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "scoring_func": "sigmoid",
    })
    assert isinstance(ad_ds, DeepSeekAdapter) and ad_ds.spec.attn_type == "mla"
    assert ad_ds.spec.router_type == "sigmoid_bias"
    ds_l0 = {p.gguf_name: p for p in ad_ds.layer_projections(0)}
    assert not ds_l0["blk.0.attn_kv_a_mqa.weight"].quantizable, "576 out_dim must fall back"
    assert ds_l0["blk.0.ffn_gate.weight"].quantizable is True  # dense early layer 0
    ds_l1 = {p.gguf_name: p for p in ad_ds.layer_projections(1)}
    assert ds_l1["blk.1.ffn_gate_exps.weight"].quantizable is True  # MoE layer 1
    assert not ds_l1["blk.1.ffn_gate_inp.weight"].quantizable, "router never quantized"
    print("  PASS: all 6 adapter families + non-256 fallbacks verified")


def test_block_rht_weight_roundtrip() -> None:
    print("[2/5] Block-256 weight rotation roundtrip ...")
    torch.manual_seed(99)
    W = torch.randn((2560, 2304), dtype=torch.float32) * 0.02
    s_in = make_rht_signs_for_dim(2304, W.device)
    s_out = make_rht_signs_for_dim(2560, W.device)
    W_rot = rotate_weight_block_rht(W, s_in, s_out, 256)
    W_rec = rht_block_inverse(
        rht_block_inverse(W_rot, s_in, 256).T.contiguous(), s_out, 256
    ).T.contiguous()
    err = float((W - W_rec).abs().max().item())
    assert err < 1e-5, f"Block-256 weight roundtrip mismatch: {err}"
    print(f"  PASS: (2560, 2304) max_abs_diff={err:.2e}")


def test_strata_v2_roundtrip() -> None:
    print("[3/5] `.strata v2` container writer + S8_K roundtrip ...")
    rng = np.random.default_rng(42)
    W = rng.standard_normal((128, 512)).astype(np.float32) * 0.05
    raw_s8k = pack_s8k_strata(W)
    assert len(raw_s8k) == 128 * 2 * 262
    W_rt = unpack_s8k_strata(raw_s8k, 128, 512)
    cos = float(np.dot(W.ravel(), W_rt.ravel()) / (np.linalg.norm(W.ravel()) * np.linalg.norm(W_rt.ravel())))
    assert cos > 0.9999, f"S8_K cosine too low: {cos}"

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tiny.strata"
        wr = StrataV2Writer(p, {"schema_version": 2, "family": "qwen3", "hidden_size": 512}, "tiny", "test")
        wr.add_trunk_tensor("model.layers.0.self_attn.q_proj.weight", "S8_K", [128, 512], raw_s8k)
        wr.finalize(tokenizer_json="{}")
        man, secs = read_strata_v2(p, verify_sha256=True)
        assert man["schema_version"] == 2
        assert man["odce8_rht_block_size"] == 256
        assert len(man["trunk_tensors"]) == 1
        assert secs[0]["offset"] == 16384
    print(f"  PASS: S8_K cos={cos:.6f}, `.strata v2` SHA-256 + manifest verified")


def test_real_hf_layer0_parity() -> None:
    print("[4/5] Real HF Layer-0 numerical parity (Qwen3-0.6B, SmolLM2-360M) ...")
    from transformers import AutoModelForCausalLM

    for repo_dir in ("models--Qwen--Qwen3-0.6B", "models--HuggingFaceTB--SmolLM2-360M-Instruct"):
        snaps = sorted((HF_HUB / repo_dir / "snapshots").glob("*"))
        if not snaps:
            print(f"  SKIP: {repo_dir} not cached")
            continue
        sd = snaps[-1]
        cfg = json.loads((sd / "config.json").read_text(encoding="utf-8"))
        ad = detect_adapter(cfg)
        model = AutoModelForCausalLM.from_pretrained(str(sd), dtype=torch.float32, device_map="cpu", local_files_only=True)  # nosec B615
        model.eval()
        torch.manual_seed(7)
        x = torch.randn((2, 16, ad.spec.hidden_size), dtype=torch.float32) * 0.1
        with torch.no_grad():
            pos = torch.arange(16).unsqueeze(0).expand(2, -1)
            cos, sin = model.model.rotary_emb(x, pos)
            hf_out = model.model.layers[0](x, position_embeddings=(cos, sin))
            if isinstance(hf_out, tuple):
                hf_out = hf_out[0]
            w_dict = {f"model.layers.0.{k}": v.detach() for k, v in model.model.layers[0].state_dict().items()}
            ad_out, h_in = ad.forward_layer_calib(0, x, w_dict)
        diff = float((hf_out - ad_out).abs().max().item())
        assert diff < 1e-3, f"{repo_dir} layer-0 mismatch: max_abs_diff={diff}"
        assert {"x_attn", "x_o", "x_mlp", "x_dn"} <= set(h_in.keys())
        print(f"  PASS: {repo_dir} layer-0 max_abs_diff={diff:.2e}")
        del model


def test_quantize_cli_help() -> None:
    print("[5/5] CLI `python -m octaquanta.quantize_model --help` ...")
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "octaquanta.quantize_model", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"CLI --help failed:\n{proc.stderr}"
    print("  PASS: CLI --help rc=0")


def test_fp8_dequant_and_rope_permute() -> None:
    print("[6/6] FP8 block dequant, RoPE permute/unpermute & ZSTD pad edge case ...")
    # 1. FP8 block dequant: Qwen3-8B gate/down shapes, non-128-multiple, and 0D scalar
    torch.manual_seed(123)
    for (M, K) in ((12288, 4096), (4096, 12288), (300, 500)):
        sm = math.ceil(M / 128)
        sk = math.ceil(K / 128)
        w = torch.randn((M, K), dtype=torch.float32)
        sc = torch.rand((sm, sk), dtype=torch.float32) + 0.1
        got = _dequant_fp8_block(w, sc, (128, 128))
        ref = torch.empty_like(got)
        for i in range(sm):
            r0, r1 = i * 128, min((i + 1) * 128, M)
            for j in range(sk):
                c0, c1 = j * 128, min((j + 1) * 128, K)
                ref[r0:r1, c0:c1] = w[r0:r1, c0:c1] * sc[i, j]
        max_d = float((got - ref).abs().max().item())
        assert max_d == 0.0, f"FP8 dequant mismatch for ({M},{K}): {max_d}"

    w_s = torch.randn((64, 128), dtype=torch.float32)
    sc0 = torch.tensor(0.25, dtype=torch.float32)
    assert float((_dequant_fp8_block(w_s, sc0) - w_s * 0.25).abs().max().item()) == 0.0

    # 2. RoPE permute / unpermute across families
    for mt in ("llama", "mistral", "smollm3", "qwen2"):
        ad = detect_adapter({
            "model_type": mt,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 64,
        })
        projs = {p.gguf_name: p for p in ad.layer_projections(0)}
        wq = torch.arange(512 * 512, dtype=torch.float32).view(512, 512)
        wk = torch.arange(256 * 512, dtype=torch.float32).view(256, 512)
        wv = torch.arange(256 * 512, dtype=torch.float32).view(256, 512)
        wo = torch.arange(512 * 512, dtype=torch.float32).view(512, 512)
        pq = ad.gguf_rope_permute(projs["blk.0.attn_q.weight"], wq)
        pk = ad.gguf_rope_permute(projs["blk.0.attn_k.weight"], wk)
        pv = ad.gguf_rope_permute(projs["blk.0.attn_v.weight"], wv)
        po = ad.gguf_rope_permute(projs["blk.0.attn_output.weight"], wo)
        assert torch.equal(pv, wv) and torch.equal(po, wo)
        if mt in ("llama", "mistral", "smollm3"):
            assert not torch.equal(pq, wq), f"{mt} attn_q must be permuted"
            assert not torch.equal(pk, wk), f"{mt} attn_k must be permuted"
            assert torch.equal(ad.gguf_rope_unpermute(projs["blk.0.attn_q.weight"], pq), wq)
            assert torch.equal(ad.gguf_rope_unpermute(projs["blk.0.attn_k.weight"], pk), wk)
        else:
            assert torch.equal(pq, wq) and torch.equal(pk, wk)

    ad_q3 = detect_adapter({
        "model_type": "qwen3",
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 64,
    })
    p_q3 = {p.gguf_name: p for p in ad_q3.layer_projections(0)}
    wq3 = torch.arange(512 * 512, dtype=torch.float32).view(512, 512)
    assert torch.equal(ad_q3.gguf_rope_permute(p_q3["blk.0.attn_q.weight"], wq3), wq3)

    ad_mix = detect_adapter({
        "model_type": "mixtral",
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
    })
    p_mix = {p.gguf_name: p for p in ad_mix.layer_projections(0)}
    wqm = torch.arange(512 * 512, dtype=torch.float32).view(512, 512)
    wkm = torch.arange(256 * 512, dtype=torch.float32).view(256, 512)
    pqm = ad_mix.gguf_rope_permute(p_mix["blk.0.attn_q.weight"], wqm)
    pkm = ad_mix.gguf_rope_permute(p_mix["blk.0.attn_k.weight"], wkm)
    assert not torch.equal(pqm, wqm) and not torch.equal(pkm, wkm)
    assert torch.equal(ad_mix.gguf_rope_unpermute(p_mix["blk.0.attn_q.weight"], pqm), wqm)
    assert torch.equal(ad_mix.gguf_rope_unpermute(p_mix["blk.0.attn_k.weight"], pkm), wkm)

    # 3. ZSTD skippable-frame 1..7 byte padding edge case
    import random
    import string

    import zstandard as zstd

    cctx = zstd.ZstdCompressor(level=3)
    rng = random.Random(7)
    chosen_tok = None
    # Random ASCII compresses poorly enough to step compressed length by ~1 byte per char
    base_buf = "".join(rng.choices(string.ascii_letters + string.digits, k=24000))
    for k in range(20000, 24000, 1):
        cand = base_buf[:k]
        man = {
            "schema_version": 2,
            "format": "strata-v2",
            "model_name": "edge",
            "tier": "test",
            "odce8_rht": True,
            "odce8_rht_block_size": 256,
            "arch": {"schema_version": 2, "family": "qwen3"},
            "trunk_tensors": [],
            "tokenizer_json": cand,
        }
        clen = len(cctx.compress(json.dumps(man, separators=(",", ":")).encode("utf-8")))
        pad = ((clen + 16383) // 16384) * 16384 - clen
        if 1 <= pad <= 7:
            chosen_tok = cand
            break
    assert chosen_tok is not None, "Failed to construct ZSTD 1..7 byte pad case"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "edge.strata"
        wr = StrataV2Writer(p, {"schema_version": 2, "family": "qwen3"}, "edge", "test")
        wr.finalize(tokenizer_json=chosen_tok)
        man_rt, secs = read_strata_v2(p, verify_sha256=True)
        assert man_rt["tokenizer_json"] == chosen_tok
        assert (secs[0]["bytes"] % 16384) == 0
    print("  PASS: FP8 dequant, RoPE permute/unpermute & ZSTD 1..7 B pad verified")


def test_strata_v2_moe_roundtrip() -> None:
    print("[7/8] `.strata v2` MoE Section 3/4 write + SHA-256 read roundtrip ...")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tiny_moe.strata"
        wr = StrataV2Writer(
            p,
            {"schema_version": 2, "family": "qwen3_moe", "is_moe": True, "n_experts": 4, "hidden_size": 256},
            "tiny_moe",
            "test",
        )
        wr.set_moe_geometry(n_moe_layers=2, n_experts_per_layer=4)
        for _il in range(2):
            for e in range(4):
                gu_b = bytes([e + 1]) * 1024
                dn_b = bytes([e + 9]) * 512
                wr.add_expert_slab(e, 11, 4, gu_b, dn_b)
        wr.finalize(tokenizer_json="{}")
        man, secs = read_strata_v2(p, verify_sha256=True)
        assert man["num_physical_layers"] == 2
        assert man["num_experts_per_layer"] == 4
        assert secs[3]["bytes"] == 16384
        assert secs[4]["bytes"] == 8 * 16384
    print("  PASS: Section 3/4 16 KiB aligned slabs + SHA-256 verified")


def test_moe_and_deepseek_calib_forward() -> None:
    print("[8/8] MoE & DeepSeek MLA calib forward + interleaved RoPE ...")
    torch.manual_seed(17)
    # 1. Interleaved RoPE preserves norm and matches explicit 2x2 rotation
    x_r = torch.randn((1, 2, 4, 8), dtype=torch.float32)
    y_r = _apply_rope_interleaved(x_r, 10000.0, 8)
    norm_diff = float((x_r.norm(dim=-1) - y_r.norm(dim=-1)).abs().max().item())
    assert norm_diff < 1e-5, f"interleaved RoPE norm drift: {norm_diff}"
    pos1 = 2.0
    for j in range(4):
        ang = pos1 / (10000.0 ** (2 * j / 8.0))
        c, s = math.cos(ang), math.sin(ang)
        ex0 = x_r[0, 0, 2, 2 * j].item() * c - x_r[0, 0, 2, 2 * j + 1].item() * s
        ex1 = x_r[0, 0, 2, 2 * j].item() * s + x_r[0, 0, 2, 2 * j + 1].item() * c
        assert abs(y_r[0, 0, 2, 2 * j].item() - ex0) < 1e-5
        assert abs(y_r[0, 0, 2, 2 * j + 1].item() - ex1) < 1e-5

    # 2. Grouped sigmoid+bias router
    logits = torch.randn((3, 8), dtype=torch.float32)
    bias = torch.linspace(-0.2, 0.2, 8)
    ids, wts = _route_moe_tokens(logits, "sigmoid_bias", top_k=2, norm_topk_prob=True, routed_scaling_factor=2.5, n_group=2, topk_group=1, exp_bias=bias)
    assert ids.shape == (3, 2) and wts.shape == (3, 2)
    assert torch.allclose(wts.sum(dim=-1), torch.full((3,), 2.5), atol=1e-5)

    # 3. Qwen3-MoE calib forward
    cfg_q3m = {
        "model_type": "qwen3_moe", "hidden_size": 256, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
        "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 256,
    }
    ad_q3m = detect_adapter(cfg_q3m)
    wq3m = {
        "model.layers.0.input_layernorm.weight": torch.ones(256),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(256),
        "model.layers.0.self_attn.q_norm.weight": torch.ones(64),
        "model.layers.0.self_attn.k_norm.weight": torch.ones(64),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(256, 256) * 0.02,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(128, 256) * 0.02,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(128, 256) * 0.02,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(256, 256) * 0.02,
        "model.layers.0.mlp.gate.weight": torch.randn(4, 256) * 0.02,
    }
    for e in range(4):
        wq3m[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = torch.randn(256, 256) * 0.02
        wq3m[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = torch.randn(256, 256) * 0.02
        wq3m[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = torch.randn(256, 256) * 0.02
    h0 = torch.randn(2, 6, 256)
    acc_q: dict = {"x_chunks": {}, "a_chunks": {}, "n": {}}
    ho, hin = ad_q3m.forward_layer_calib(0, h0, wq3m, expert_h_acc=acc_q)
    assert torch.isfinite(ho).all() and ho.shape == h0.shape
    assert {"x_attn", "x_o", "x_mlp"} <= set(hin.keys())
    assert sum(acc_q["n"].values()) == 2 * 6 * 2
    assert all(t.device.type == "cpu" and t.dtype == torch.bfloat16 for lst in acc_q["x_chunks"].values() for t in lst)

    # 4. DeepSeek-V3 calib forward (layer 0 dense, layer 1 MLA + grouped sigmoid+bias MoE + shared expert)
    cfg_ds = {
        "model_type": "deepseek_v3", "hidden_size": 256, "intermediate_size": 256, "num_hidden_layers": 2,
        "num_attention_heads": 4, "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 2,
        "moe_intermediate_size": 256, "first_k_dense_replace": 1, "q_lora_rank": 64, "kv_lora_rank": 64,
        "qk_nope_head_dim": 32, "qk_rope_head_dim": 32, "v_head_dim": 32,
        "scoring_func": "sigmoid", "n_group": 2, "topk_group": 1, "routed_scaling_factor": 2.5,
    }
    ad_ds = detect_adapter(cfg_ds)
    wds = {
        "model.layers.1.input_layernorm.weight": torch.ones(256),
        "model.layers.1.post_attention_layernorm.weight": torch.ones(256),
        "model.layers.1.self_attn.q_a_proj.weight": torch.randn(64, 256) * 0.02,
        "model.layers.1.self_attn.q_a_layernorm.weight": torch.ones(64),
        "model.layers.1.self_attn.q_b_proj.weight": torch.randn(256, 64) * 0.02,
        "model.layers.1.self_attn.kv_a_proj_with_mqa.weight": torch.randn(96, 256) * 0.02,
        "model.layers.1.self_attn.kv_a_layernorm.weight": torch.ones(64),
        "model.layers.1.self_attn.kv_b_proj.weight": torch.randn(256, 64) * 0.02,
        "model.layers.1.self_attn.o_proj.weight": torch.randn(256, 128) * 0.02,
        "model.layers.1.mlp.gate.weight": torch.randn(8, 256) * 0.02,
        "model.layers.1.mlp.gate.e_score_correction_bias": torch.randn(8) * 0.05,
        "model.layers.1.mlp.shared_experts.gate_proj.weight": torch.randn(256, 256) * 0.02,
        "model.layers.1.mlp.shared_experts.up_proj.weight": torch.randn(256, 256) * 0.02,
        "model.layers.1.mlp.shared_experts.down_proj.weight": torch.randn(256, 256) * 0.02,
    }
    for e in range(8):
        wds[f"model.layers.1.mlp.experts.{e}.gate_proj.weight"] = torch.randn(256, 256) * 0.02
        wds[f"model.layers.1.mlp.experts.{e}.up_proj.weight"] = torch.randn(256, 256) * 0.02
        wds[f"model.layers.1.mlp.experts.{e}.down_proj.weight"] = torch.randn(256, 256) * 0.02
    acc_d: dict = {"x_chunks": {}, "a_chunks": {}, "n": {}}
    ho_d, hin_d = ad_ds.forward_layer_calib(1, h0, wds, expert_h_acc=acc_d)
    assert torch.isfinite(ho_d).all() and ho_d.shape == h0.shape
    assert {"x_attn", "x_q_b", "x_kv_b", "x_o", "x_mlp", "x_shared_dn"} <= set(hin_d.keys())
    assert sum(acc_d["n"].values()) == 2 * 6 * 2
    print("  PASS: Qwen3-MoE, DeepSeek MLA + grouped sigmoid+bias + shared expert verified")


def test_review_fix_validations() -> None:
    print("[9/9] CodeRabbit fix validations (FP8 scale, RoPE scaling, Gemma3, DSv2, bias, bos/eos) ...")
    # 1. Missing FP8 scale raises KeyError
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory() as td:
        st_p = Path(td) / "model.safetensors"
        save_file({"language_model.model.norm.weight": torch.ones(16, dtype=torch.float8_e4m3fn)}, str(st_p))
        rdr = StreamingSafetensorsReader(Path(td))
        assert rdr.has("model.norm.weight"), "multimodal language_model.* alias missing"
        try:
            rdr.get_tensor("model.norm.weight", dequant_fp8=True)
            raise AssertionError("Expected KeyError for missing FP8 scale")
        except KeyError:
            pass

    # 2. RoPE scaling (linear, llama3, yarn) + unsupported rejection + Gemma 3 local/global
    f_lin = compute_rope_inv_freq(64, 10000.0, torch.device("cpu"), scaling_type="linear", factor=4.0)
    f_base = compute_rope_inv_freq(64, 10000.0, torch.device("cpu"))
    assert torch.allclose(f_lin, f_base / 4.0)
    rf_l3 = compute_llama3_rope_freq_factors(64, 500000.0, 8.0, 8192, 1.0, 4.0)
    assert rf_l3.shape == (32,) and torch.isfinite(rf_l3).all()
    f_yarn = compute_rope_inv_freq(64, 10000.0, torch.device("cpu"), scaling_type="yarn", factor=4.0, orig_max_pos=4096)
    assert f_yarn.shape == (32,) and torch.isfinite(f_yarn).all()
    try:
        detect_adapter({
            "model_type": "llama", "hidden_size": 512, "intermediate_size": 1024,
            "num_hidden_layers": 2, "num_attention_heads": 8,
            "rope_scaling": {"rope_type": "unknown_exotic_rope", "factor": 4.0},
        })
        raise AssertionError("Expected ValueError for unsupported rope_type")
    except ValueError:
        pass

    ad_g3 = detect_adapter({
        "model_type": "gemma3",
        "text_config": {"hidden_size": 2304, "intermediate_size": 9216, "num_hidden_layers": 6},
    })
    assert ad_g3.spec.rope_local_base_freq == 10000.0
    assert ad_g3.spec.rope_theta == 1000000.0
    assert ad_g3.layer_rope_params(0) == (10000.0, "none")
    assert ad_g3.layer_rope_params(5) == (1000000.0, "none")

    # 3. DeepSeek-V2 softmax-grouped uses MAX score per group (not top-2 sum)
    lg = torch.tensor([[10.0, -5.0, 6.0, 5.5]])  # grp0 max=10 sum2=5, grp1 max=6 sum2=11.5
    ids_sm, _ = _route_moe_tokens(lg, "softmax", top_k=1, norm_topk_prob=True, routed_scaling_factor=1.0, n_group=2, topk_group=1)
    assert ids_sm.item() == 0, f"softmax group max must pick grp0 expert 0, got {ids_sm.item()}"

    # 4. MoE bos/eos + attention_bias + mlp_bias rejection
    ad_mix = detect_adapter({
        "model_type": "mixtral", "hidden_size": 512, "intermediate_size": 1024,
        "num_hidden_layers": 2, "num_attention_heads": 8, "num_key_value_heads": 4,
        "num_local_experts": 4, "num_experts_per_tok": 2, "bos_token_id": 1, "eos_token_id": 2,
    })
    assert ad_mix.spec.bos_token_id == 1 and ad_mix.spec.eos_token_id == 2
    ad_lb = detect_adapter({
        "model_type": "llama", "hidden_size": 512, "intermediate_size": 1024,
        "num_hidden_layers": 2, "num_attention_heads": 8, "attention_bias": True,
    })
    p_lb = {p.gguf_name: p for p in ad_lb.layer_projections(0)}
    assert p_lb["blk.0.attn_q.weight"].bias_hf_name is not None
    assert p_lb["blk.0.attn_output.weight"].bias_hf_name is not None
    try:
        detect_adapter({
            "model_type": "llama", "hidden_size": 512, "intermediate_size": 1024,
            "num_hidden_layers": 2, "num_attention_heads": 8, "mlp_bias": True,
        })
        raise AssertionError("Expected NotImplementedError for mlp_bias=True")
    except NotImplementedError:
        pass
    print("  PASS: all CodeRabbit fix validations passed")


def test_muse_glimmer_adapter() -> None:
    print("[10/10] Muse Glimmer 1.5 adapter, norm shifts, RoPE permute & calib parity ...")
    env_cfg = os.environ.get("MUSE15_CONFIG_PATH", "").strip()
    real_cfg_p = Path(env_cfg) if env_cfg else None
    if real_cfg_p is not None and real_cfg_p.exists():
        cfg = json.loads(real_cfg_p.read_text(encoding="utf-8"))
    else:
        cfg = {
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "sliding_window": 2048,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 13,
                "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "vocab_size": 202048,
                "tie_word_embeddings": False,
                "bos_token_id": 200000,
                "eos_token_id": 200001,
            },
        }
    ad = detect_adapter(cfg)
    assert isinstance(ad, MuseGlimmerAdapter)
    s = ad.spec
    assert s.family == "muse_glimmer" and s.n_layers == 52 and s.hidden_size == 6656
    assert s.embed_norm is True and s.attn_gate is True
    assert s.final_norm_plus1 is False and s.qk_norm_plus1 is False
    assert abs(s.post_norm_eps - 1e-8) < 1e-12 and abs(s.rms_norm_eps - 1e-5) < 1e-12
    assert abs(s.final_logit_softcap - 20.0) < 1e-6 and abs(s.logit_scale - 0.19611613513818404) < 1e-6
    assert ad.layer_has_sliding_window(0) is True and ad.layer_has_sliding_window(3) is False
    assert 0 not in s.no_rope_layers and 3 in s.no_rope_layers and len(s.no_rope_layers) == 13

    projs = {p.gguf_name: p for p in ad.layer_projections(0)}
    assert len(projs) == 8
    assert projs["blk.0.attn_q.weight"].quantizable is True
    assert projs["blk.0.attn_gate.weight"].quantizable is True
    assert projs["blk.0.attn_output.weight"].quantizable is True
    assert projs["blk.0.ffn_gate.weight"].quantizable is True
    assert projs["blk.0.ffn_up.weight"].quantizable is True
    assert projs["blk.0.ffn_down.weight"].quantizable is True
    assert projs["blk.0.attn_k.weight"].quantizable is False, "tiny kv_dim=256 k_proj must stay Q8/S8_K"
    assert projs["blk.0.attn_v.weight"].quantizable is False, "tiny kv_dim=256 v_proj must stay Q8/S8_K"

    # Norm transforms (+1 on layer norms only, NOT on output_norm)
    t = torch.tensor([0.25, -0.5])
    assert torch.allclose(ad.gguf_norm_transform(t, "model.layers.0.input_layernorm.weight"), t + 1.0)
    assert torch.allclose(ad.gguf_norm_transform(t, "model.layers.0.post_feedforward_layernorm.weight"), t + 1.0)
    assert torch.allclose(ad.gguf_norm_transform(t, "output_norm.weight"), t)
    sn = ad.synthesized_layer_norms(0)
    assert torch.allclose(sn["model.layers.0.self_attn.q_norm.weight"][1], torch.full((128,), 3.87))
    assert torch.allclose(sn["model.layers.0.self_attn.k_norm.weight"][1], torch.ones(128))

    # RoPE permute / unpermute: explicit layout check (cannot pass with identity) + round-trip
    wq_small = torch.arange(s.n_heads * s.head_dim * 2, dtype=torch.float32).view(s.n_heads * s.head_dim, 2)
    wq_perm = ad.gguf_rope_permute(projs["blk.0.attn_q.weight"], wq_small)
    hd = s.head_dim
    # First head: row 0 -> 0, row 1 -> hd//2, row 2 -> 1, row 3 -> hd//2 + 1
    assert torch.equal(wq_perm[0], wq_small[0])
    assert torch.equal(wq_perm[1], wq_small[hd // 2])
    assert torch.equal(wq_perm[2], wq_small[1])
    assert torch.equal(wq_perm[3], wq_small[hd // 2 + 1])
    assert not torch.equal(wq_perm, wq_small)
    assert torch.equal(ad.gguf_rope_unpermute(projs["blk.0.attn_q.weight"], wq_perm), wq_small)

    wk_small = torch.arange(s.n_kv_heads * s.head_dim * 2, dtype=torch.float32).view(s.n_kv_heads * s.head_dim, 2)
    wk_perm = ad.gguf_rope_permute(projs["blk.0.attn_k.weight"], wk_small)
    assert torch.equal(wk_perm[1], wk_small[hd // 2])
    assert not torch.equal(wk_perm, wk_small)
    assert torch.equal(ad.gguf_rope_unpermute(projs["blk.0.attn_k.weight"], wk_perm), wk_small)

    # Tiny synthetic Muse Glimmer layer 0 (sliding+RoPE) and layer 3 (global+NoPE) vs independent reference
    def _ref_rmsnorm_p1(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + w.float())).to(x.dtype)

    def _ref_muse_layer(
        h_in: torch.Tensor,
        ws: dict[str, torch.Tensor],
        prefix: str,
        *,
        use_rope: bool,
        sliding_window: int,
        nh: int = 4,
        nkv: int = 2,
        hdim: int = 64,
        rms_eps: float = 1e-5,
        post_eps: float = 1e-8,
        qk_scale: float = 3.87,
        rope_theta: float = 500000.0,
        rope_factor: float = 1.0,
    ) -> torch.Tensor:
        bsz, seq, _ = h_in.shape
        x = _ref_rmsnorm_p1(h_in, ws[f"{prefix}.input_layernorm.weight"], rms_eps)
        q = (x @ ws[f"{prefix}.self_attn.q_proj.weight"].T).view(bsz, seq, nh, hdim)
        k = (x @ ws[f"{prefix}.self_attn.k_proj.weight"].T).view(bsz, seq, nkv, hdim)
        v = (x @ ws[f"{prefix}.self_attn.v_proj.weight"].T).view(bsz, seq, nkv, hdim)
        gate = x @ ws[f"{prefix}.self_attn.gate_proj.weight"].T
        qf = q.float()
        q = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + rms_eps) * qk_scale).to(h_in.dtype)
        kf = k.float()
        k = (kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + rms_eps)).to(h_in.dtype)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if use_rope:
            inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hdim, 2, dtype=torch.float32) / hdim))
            pos = torch.arange(seq, dtype=torch.float32) / rope_factor
            freqs = torch.outer(pos, inv_freq)
            c, sn_ = torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]
            q1, q2 = q[..., : hdim // 2], q[..., hdim // 2 :]
            k1, k2 = k[..., : hdim // 2], k[..., hdim // 2 :]
            q = torch.cat([q1 * c - q2 * sn_, q1 * sn_ + q2 * c], dim=-1)
            k = torch.cat([k1 * c - k2 * sn_, k1 * sn_ + k2 * c], dim=-1)
        rep = nh // nkv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / (hdim ** 0.5)
        qi = torch.arange(seq)[:, None]
        ki = torch.arange(seq)[None, :]
        mask = ki > qi
        if sliding_window > 0:
            mask = mask | ((qi - ki) >= sliding_window)
        scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
        attn = torch.matmul(torch.softmax(scores, dim=-1), v.float()).to(h_in.dtype)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq, nh * hdim) * torch.sigmoid(gate)
        o = _ref_rmsnorm_p1(attn @ ws[f"{prefix}.self_attn.o_proj.weight"].T, ws[f"{prefix}.post_attention_layernorm.weight"], post_eps)
        h_mid = h_in + o
        xm = _ref_rmsnorm_p1(h_mid, ws[f"{prefix}.pre_feedforward_layernorm.weight"], rms_eps)
        ffn = (torch.nn.functional.silu(xm @ ws[f"{prefix}.mlp.gate_proj.weight"].T) * (xm @ ws[f"{prefix}.mlp.up_proj.weight"].T)) @ ws[f"{prefix}.mlp.down_proj.weight"].T
        return h_mid + _ref_rmsnorm_p1(ffn, ws[f"{prefix}.post_feedforward_layernorm.weight"], post_eps)

    small_cfg = {
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "sliding_window": 4,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
        },
    }
    ad_s = detect_adapter(small_cfg)
    torch.manual_seed(0)
    h = torch.randn(1, 6, 256)
    base_ws = {
        "input_layernorm.weight": torch.randn(256) * 0.1,
        "post_attention_layernorm.weight": torch.randn(256) * 0.1,
        "pre_feedforward_layernorm.weight": torch.randn(256) * 0.1,
        "post_feedforward_layernorm.weight": torch.randn(256) * 0.1,
        "self_attn.q_proj.weight": torch.randn(256, 256) * 0.05,
        "self_attn.k_proj.weight": torch.randn(128, 256) * 0.05,
        "self_attn.v_proj.weight": torch.randn(128, 256) * 0.05,
        "self_attn.gate_proj.weight": torch.randn(256, 256) * 0.05,
        "self_attn.o_proj.weight": torch.randn(256, 256) * 0.05,
        "mlp.gate_proj.weight": torch.randn(512, 256) * 0.05,
        "mlp.up_proj.weight": torch.randn(512, 256) * 0.05,
        "mlp.down_proj.weight": torch.randn(256, 512) * 0.05,
    }
    outs: dict[int, torch.Tensor] = {}
    for il, use_r, sw_l in ((0, True, 4), (3, False, 0)):
        p = f"model.layers.{il}"
        ws = {f"{p}.{k}": v for k, v in base_ws.items()}
        out, h_in = ad_s.forward_layer_calib(il, h, ws)
        ref = _ref_muse_layer(h, ws, p, use_rope=use_r, sliding_window=sw_l)
        assert out.shape == h.shape and torch.isfinite(out).all()
        assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4), f"L{il} max_diff={(out - ref).abs().max().item()}"
        assert set(h_in.keys()) == {"x_attn", "x_o", "x_mlp", "x_dn"}
        outs[il] = out
    assert not torch.allclose(outs[0], outs[3], atol=1e-3), "L0 (sliding+RoPE) must differ from L3 (global+NoPE)"

    # Verify default global-NoPE fallback when layer_types and layer_rope_theta are omitted,
    # AND linear RoPE scaling propagation into Muse calibration.
    omitted_cfg = {
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 8,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "sliding_window": 4,
            "rope_scaling": {"type": "linear", "factor": 2.0},
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
        },
    }
    ad_o = detect_adapter(omitted_cfg)
    assert ad_o.spec.no_rope_layers == [3, 7], f"Expected [3, 7], got {ad_o.spec.no_rope_layers}"
    ws0 = {f"model.layers.0.{k}": v for k, v in base_ws.items()}
    out_scaled, _ = ad_o.forward_layer_calib(0, h, ws0)
    ref_scaled = _ref_muse_layer(h, ws0, "model.layers.0", use_rope=True, sliding_window=4, rope_factor=2.0)
    assert torch.allclose(out_scaled, ref_scaled, atol=1e-4, rtol=1e-4), f"scaled max_diff={(out_scaled - ref_scaled).abs().max().item()}"
    assert not torch.allclose(out_scaled, outs[0], atol=1e-4), "RoPE linear scaling must change L0 output"

    # Check packaged Q4_K / Q6_K packers directly from octaquanta.kquant_pack
    from octaquanta.kquant_pack import (
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q6_K,
        pack_q4_k_np,
        pack_q6_k_np,
    )
    w_test = np.random.RandomState(0).randn(4, 256).astype(np.float32) * 0.1
    assert GGML_TYPE_Q4_K == 12 and pack_q4_k_np(w_test).shape == (4, 144)
    assert GGML_TYPE_Q6_K == 14 and pack_q6_k_np(w_test).shape == (4, 210)

    # Check StreamingSafetensorsReader prefix alias on real downloaded Muse-Glimmer-1.5-30B dir if present
    if real_cfg_p is not None and real_cfg_p.exists() and (real_cfg_p.parent / "model.safetensors.index.json").exists():
        rdr = StreamingSafetensorsReader(real_cfg_p.parent)
        assert rdr.has("model.embed_tokens.weight")
        assert rdr.has("model.norm.weight")
        assert rdr.has("model.layers.0.self_attn.gate_proj.weight")
        assert rdr.has("model.layers.51.mlp.down_proj.weight")
    print("  PASS: Muse Glimmer 1.5 adapter, alias, norms, RoPE & calib forward verified")


def test_embed_fallback_and_qep_non_spd() -> None:
    from octaquanta.calib_utils import compute_qep_target
    from octaquanta.quantize_model import _pack_raw_tensor_gguf

    # q4_k/q6_k fallback: cols % 256 != 0 and cols % 32 == 0 -> Q8_0 (8), not F16 (1)
    _, gt_960_q4k = _pack_raw_tensor_gguf(np.zeros((4, 960), dtype=np.float32), "q4_k")
    assert gt_960_q4k == 8, f"Expected GGML_TYPE_Q8_0 (8), got {gt_960_q4k}"
    _, gt_960_f16 = _pack_raw_tensor_gguf(np.zeros((4, 960), dtype=np.float32), "f16")
    assert gt_960_f16 == 1, f"Expected GGML_TYPE_F16 (1), got {gt_960_f16}"
    _, gt_256_q4k = _pack_raw_tensor_gguf(np.zeros((4, 256), dtype=np.float32), "q4_k")
    assert gt_256_q4k == 12, f"Expected GGML_TYPE_Q4_K (12), got {gt_256_q4k}"

    # Non-SPD Hessian that stays indefinite even after 10x damp + 1e-3 falls back to linalg.solve
    torch.manual_seed(0)
    W = torch.randn(4, 8, dtype=torch.float32) * 0.1
    H_non_spd = torch.diag(torch.tensor([-5.0, -3.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float32))
    C_diff = torch.randn(8, 8, dtype=torch.float32) * 0.01
    out = compute_qep_target(W, H_non_spd, C_diff, alpha_qep=0.5)
    assert out.shape == W.shape and torch.isfinite(out).all()
    print("  PASS: embed q4_k->q8_0 odd-dim fallback & QEP non-SPD linalg.solve fallback verified")


def main() -> None:
    test_adapter_detection_and_fallbacks()
    test_block_rht_weight_roundtrip()
    test_strata_v2_roundtrip()
    test_real_hf_layer0_parity()
    test_quantize_cli_help()
    test_fp8_dequant_and_rope_permute()
    test_strata_v2_moe_roundtrip()
    test_moe_and_deepseek_calib_forward()
    test_review_fix_validations()
    test_muse_glimmer_adapter()
    test_embed_fallback_and_qep_non_spd()
    print("\nALL ARCH ADAPTER TESTS PASSED.")


if __name__ == "__main__":
    main()
