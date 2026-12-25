"""End-to-end verification suite for the standalone OctaQuanta package."""

from __future__ import annotations

import importlib
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch


MODULES = [
    "octaquanta",
    "octaquanta.odc_hw_backend",
    "octaquanta.ram_guard",
    "octaquanta.e8_fused_hip",
    "octaquanta.e8_2bit_hip",
    "octaquanta.odc_e8_runtime",
    "octaquanta.qwen4_fast_attn_hip",
    "octaquanta.odc_qwen4_runtime",
    "octaquanta.convert_8bit_to_odc_e8",
    "octaquanta.convert_qwen4_35b_to_odc_e8",
    "octaquanta.build_qwen4_35b_all5",
    "octaquanta.export_odce8_qwen4_gguf",
    "octaquanta.rebrand_octaquanta_gguf",
]

CLI_MODULES = [
    "octaquanta.convert_qwen4_35b_to_odc_e8",
    "octaquanta.build_qwen4_35b_all5",
    "octaquanta.export_odce8_qwen4_gguf",
    "octaquanta.rebrand_octaquanta_gguf",
]


def test_imports_and_cli_help() -> None:
    print("[1/4] Imports & CLI --help ...")
    for name in MODULES:
        importlib.import_module(name)
    for mod in CLI_MODULES:
        proc = subprocess.run(
            [sys.executable, "-m", mod, "--help"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"{mod} --help failed (rc={proc.returncode}):\n{proc.stderr}"
    print(f"  PASS: {len(MODULES)} imports, {len(CLI_MODULES)} CLI --help checks")


def test_ram_guard() -> None:
    print("[2/4] OS RAM guard self-test ...")
    from octaquanta.ram_guard import _self_test
    _self_test()
    print("  PASS: OS RAM guard enforced")


def test_rht_and_e8_roundtrip() -> None:
    print("[3/4] RHT orthogonality & E8 3-bit / 2-bit Voronoi roundtrip ...")
    from octaquanta.odc_e8_runtime import make_rht_matrix, make_rht_signs_i8

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Q = make_rht_matrix(512, seed=42, device=device, dtype=torch.float32)
    eye = torch.eye(512, device=device, dtype=torch.float32)
    orth_err = float((Q.T @ Q - eye).abs().max().item())
    assert orth_err < 1e-4, f"RHT orthogonality error too high: {orth_err}"

    s1 = make_rht_signs_i8(512, seed=42, device=device)
    s2 = make_rht_signs_i8(512, seed=42, device=device)
    assert torch.equal(s1, s2), "make_rht_signs_i8 is not deterministic!"
    print(f"  RHT(512) max|Q^T Q - I| = {orth_err:.2e}, signs deterministic=True (device={device})")

    if device.type == "cuda":
        from octaquanta.e8_fused_hip import decode_e8_voronoi_f32_hip, gptq_e8_voronoi_pack_hip
        from octaquanta.e8_2bit_hip import decode_e8_voronoi_2bit_f32_hip, gptq_e8_voronoi_pack_2bit_hip

        torch.manual_seed(123)
        M, N = 128, 512
        W = torch.randn(M, N, device=device, dtype=torch.float32)
        H = torch.eye(N, device=device, dtype=torch.float32)
        U = torch.linalg.cholesky(H).T.contiguous()

        c_scale_3b = (1.60 / W.std(dim=1).clamp(min=1e-6)).contiguous()
        Q3, pk3 = gptq_e8_voronoi_pack_hip(W, U, c_scale_3b)
        inv_sc3 = (1.0 / c_scale_3b).contiguous()
        W3 = decode_e8_voronoi_f32_hip(pk3, inv_sc3, M, N)
        assert torch.isfinite(W3).all(), "Non-finite values in E8 3-bit dequant!"
        err3 = float((Q3 - W3).abs().max().item())
        assert err3 < 1e-5, f"E8 3-bit pack/decode mismatch: {err3}"
        cos3 = float(torch.nn.functional.cosine_similarity(W.flatten(), W3.flatten(), dim=0).item())
        assert cos3 > 0.96, f"E8 3-bit cosine similarity too low: {cos3}"

        c_scale_2b = (0.85 / W.std(dim=1).clamp(min=1e-6)).contiguous()
        Q2, pk2 = gptq_e8_voronoi_pack_2bit_hip(W, U, c_scale_2b)
        inv_sc2 = (1.0 / c_scale_2b).contiguous()
        W2 = decode_e8_voronoi_2bit_f32_hip(pk2, inv_sc2, M, N)
        assert torch.isfinite(W2).all(), "Non-finite values in E8 2-bit dequant!"
        err2 = float((Q2 - W2).abs().max().item())
        assert err2 < 1e-5, f"E8 2-bit pack/decode mismatch: {err2}"
        cos2 = float(torch.nn.functional.cosine_similarity(W.flatten(), W2.flatten(), dim=0).item())
        assert cos2 > 0.88, f"E8 2-bit cosine similarity too low: {cos2}"
        print(f"  PASS: E8 3-bit err={err3:.2e} cos={cos3:.5f}, E8 2-bit err={err2:.2e} cos={cos2:.5f}")
    else:
        print("  PASS: RHT verified (GPU unavailable; skipped HIP pack/dequant roundtrip)")


def test_gguf_export_and_rebrand_roundtrip() -> None:
    print("[4/4] Streaming GGUF v3 export + rebrand byte-parity roundtrip ...")
    from octaquanta.export_odce8_qwen4_gguf import (
        GGML_TYPE_F32,
        GGML_TYPE_ODCE8_3B,
        GGUF_TYPE_STR,
        GGUF_TYPE_U32,
        StreamingGGUFWriter,
    )
    from octaquanta.rebrand_octaquanta_gguf import (
        GGUF_TYPE_ARR,
        GGUF_TYPE_INT32,
        _pack_str as rb_pack_str,
        _pack_str_array,
        read_gguf_header,
        rewrite_shard,
        verify_shard,
    )
    _pack_str = rb_pack_str

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src1 = tmp / "model-00001-of-00002.gguf"
        src2 = tmp / "model-00002-of-00002.gguf"
        dst1 = tmp / "OctaQuanta-00001-of-00002.gguf"
        dst2 = tmp / "OctaQuanta-00002-of-00002.gguf"

        rng = np.random.default_rng(7)
        t_odce8 = rng.integers(0, 255, size=(194,), dtype=np.uint8)
        t_f32 = rng.standard_normal(size=(64,), dtype=np.float32)

        kvs_base = [
            ("general.architecture", GGUF_TYPE_STR, _pack_str("qwen4exp")),
            ("general.repo_url", GGUF_TYPE_STR, _pack_str("https://huggingface.co/unsloth")),
            ("split.no", GGUF_TYPE_U32, struct.pack("<I", 0)),
            ("split.count", GGUF_TYPE_U32, struct.pack("<I", 2)),
            ("split.tensors.count", GGUF_TYPE_U32, struct.pack("<I", 3)),
        ]
        with StreamingGGUFWriter(src1, kvs_base) as w1:
            w1.add_tensor("blk.0.test_odce8.weight", (512,), GGML_TYPE_ODCE8_3B, t_odce8)
            w1.add_tensor("blk.0.test_norm.weight", (64,), GGML_TYPE_F32, t_f32)
            w1.finalize()

        kvs_s2 = [
            ("general.architecture", GGUF_TYPE_STR, _pack_str("qwen4exp")),
            ("split.no", GGUF_TYPE_U32, struct.pack("<I", 1)),
            ("split.count", GGUF_TYPE_U32, struct.pack("<I", 2)),
            ("split.tensors.count", GGUF_TYPE_U32, struct.pack("<I", 3)),
        ]
        with StreamingGGUFWriter(src2, kvs_s2) as w2:
            w2.add_tensor("per_layer_token_embd.weight", (64,), GGML_TYPE_F32, t_f32)
            w2.finalize()

        updates1 = {
            "general.name": (GGUF_TYPE_STR, rb_pack_str("Qwen4-35B-A3B-OctaQuanta-Test")),
            "general.basename": (GGUF_TYPE_STR, rb_pack_str("Qwen4-35B-A3B")),
            "general.size_label": (GGUF_TYPE_STR, rb_pack_str("35B-A3B")),
            "general.quantized_by": (GGUF_TYPE_STR, rb_pack_str("OctaQuanta")),
            "general.organization": (GGUF_TYPE_STR, rb_pack_str("OctaQuanta")),
            "general.tags": (GGUF_TYPE_ARR, _pack_str_array(["octaquanta", "odce8"])),
            "split.tensors.count": (GGUF_TYPE_INT32, struct.pack("<i", 3)),
        }
        rewrite_shard(src1, dst1, updates1, remove_keys={"general.repo_url"})
        rewrite_shard(src2, dst2, {"split.tensors.count": (GGUF_TYPE_INT32, struct.pack("<i", 3))}, remove_keys=set())

        r1 = verify_shard(dst1)
        r2 = verify_shard(dst2)
        assert r1["kv_preview"]["general.quantized_by"] == "OctaQuanta"
        assert r1["kv_preview"]["general.organization"] == "OctaQuanta"
        assert "general.repo_url" not in r1["kv_preview"]
        assert r1["kv_preview"]["split.tensors.count"] == r2["kv_preview"]["split.tensors.count"] == "3"

        # Verify split.tensors.count is strictly GGUF_TYPE_INT32 (5)
        _, _, dst1_kvs, _, _, dst1_data = read_gguf_header(dst1)
        _, _, _, _, _, src1_data = read_gguf_header(src1)
        st_types = [t for k, t, _ in dst1_kvs if k == "split.tensors.count"]
        assert st_types == [GGUF_TYPE_INT32], f"Expected INT32 (5), got {st_types}"

        # Bit-for-bit tensor payload equality
        assert src1.read_bytes()[src1_data:] == dst1.read_bytes()[dst1_data:], "Shard 1 payload mismatch!"
        _, _, _, _, _, src2_data = read_gguf_header(src2)
        _, _, _, _, _, dst2_data = read_gguf_header(dst2)
        assert src2.read_bytes()[src2_data:] == dst2.read_bytes()[dst2_data:], "Shard 2 payload mismatch!"

    print("  PASS: GGUF v3 export + rebrand + INT32 tag + exact payload byte parity")


def main() -> None:
    test_imports_and_cli_help()
    test_ram_guard()
    test_rht_and_e8_roundtrip()
    test_gguf_export_and_rebrand_roundtrip()
    print("\nALL OCTAQUANTA VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
