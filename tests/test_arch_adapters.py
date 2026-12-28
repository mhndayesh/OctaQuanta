"""Multi-architecture adapter, HF parity, and `.strata v2` container tests."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from octaquanta.arch_adapters import (
    DeepSeekAdapter,
    GemmaAdapter,
    LlamaAdapter,
    MixtralAdapter,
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
        model = AutoModelForCausalLM.from_pretrained(str(sd), dtype=torch.float32, device_map="cpu")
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
    print("\nALL ARCH ADAPTER TESTS PASSED.")


if __name__ == "__main__":
    main()
