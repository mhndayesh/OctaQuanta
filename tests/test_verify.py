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
    "octaquanta.arch_adapters",
    "octaquanta.strata_v2_writer",
    "octaquanta.quantize_model",
    "octaquanta.kquant_pack",
    "octaquanta.odc_hw_backend",
    "octaquanta.ram_guard",
    "octaquanta.e8_fused_hip",
    "octaquanta.e8_2bit_hip",
    "octaquanta.e8p_hip",
    "octaquanta.qtip_hip",
    "octaquanta.s4k_hip",
    "octaquanta.assemble_mix_strata",
    "octaquanta.calib_utils",
    "octaquanta.calibrate_mtp",
    "octaquanta.moe_knapsack",
    "octaquanta.block_heal",
    "octaquanta.build_qwen4_strata_v2",
    "octaquanta.qtip_gpu_worker",
    "octaquanta.tiered_embed",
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
    "octaquanta.build_qwen4_strata_v2",
    "octaquanta.calibrate_mtp",
    "octaquanta.assemble_mix_strata",
    "octaquanta.quantize_model",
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
            check=False,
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

    # Phase 0: Block-256 RHT checks on non-power-of-2 dims
    from octaquanta.odc_e8_runtime import (
        make_rht_signs_for_dim,
        rht_block_forward,
        rht_block_inverse,
        rotate_weight_block_rht,
    )

    for b_dev in ([torch.device("cpu"), device] if device.type == "cuda" else [torch.device("cpu")]):
        torch.manual_seed(77)
        for dim in (256, 2304, 2560, 7168, 14336):
            xb = torch.randn((4, dim), device=b_dev, dtype=torch.float32)
            sb = make_rht_signs_for_dim(dim, b_dev)
            yb = rht_block_inverse(rht_block_forward(xb, sb, 256), sb, 256)
            rt_b = float((xb - yb).abs().max().item())
            assert rt_b < 1e-5, f"Block-256 RHT roundtrip err={rt_b} (dim={dim}, dev={b_dev})"
        # Reference check vs explicit kron(I_3, H_256) @ diag(signs) on dim=768
        from octaquanta.odc_e8_runtime import _sylvester_hadamard

        H256_nosign = _sylvester_hadamard(256, b_dev)
        Q768_ref = torch.kron(torch.eye(3, device=b_dev), H256_nosign)
        s768 = make_rht_signs_for_dim(768, b_dev)
        x768 = torch.randn((3, 768), device=b_dev, dtype=torch.float32)
        y768_ref = (x768 * s768.float()) @ Q768_ref.T
        y768_got = rht_block_forward(x768, s768, 256)
        ref_err = float((y768_ref - y768_got).abs().max().item())
        assert ref_err < 1e-5, f"Block-256 ref mismatch err={ref_err} (dev={b_dev})"
        # Matrix-free weight rotation parity on (2304, 2560) and (2560, 9728)
        for m_dim, k_dim in ((2304, 2560), (2560, 9728)):
            W_b = torch.randn((m_dim, k_dim), device=b_dev, dtype=torch.float32) * 0.02
            x_b = torch.randn((3, k_dim), device=b_dev, dtype=torch.float32)
            s_in = make_rht_signs_for_dim(k_dim, b_dev)
            s_out = make_rht_signs_for_dim(m_dim, b_dev)
            W_rot = rotate_weight_block_rht(W_b, s_in, s_out, 256)
            y_ref = x_b @ W_b.T
            y_rot = rht_block_inverse(rht_block_forward(x_b, s_in, 256) @ W_rot.T, s_out, 256)
            w_err = float((y_ref - y_rot).abs().max().item())
            assert w_err < 1e-4, f"Block-256 W_rot mismatch err={w_err} ({m_dim}x{k_dim}, dev={b_dev})"
    print("  PASS: Block-256 RHT (256, 2304, 2560, 7168, 14336 + kron ref + W_rot parity)")
    print(f"  RHT(512) max|Q^T Q - I| = {orth_err:.2e}, signs deterministic=True (device={device})")

    if device.type == "cuda":
        from octaquanta.e8_2bit_hip import (
            decode_e8_voronoi_2bit_f32_hip,
            gptq_e8_voronoi_pack_2bit_hip,
        )
        from octaquanta.e8_fused_hip import (
            decode_e8_voronoi_f32_hip,
            gptq_e8_voronoi_pack_hip,
        )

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

        # Verify T-004 per-group optimal scales: GGUF group=512 (fp16) & Strata group=64 (fp16 D + 4x u8)
        from octaquanta.e8_fused_hip import (
            pack_e8_voronoi_opt_hip,
            quantize_strata_subscales_f32,
        )
        from octaquanta.export_odce8_qwen4_gguf import repack_odce8_2b, repack_odce8_3b

        Q3_g, pk3_g, inv3_g = pack_e8_voronoi_opt_hip(W, H, H, bits=3, group_size=512, cd_sweeps=2, scale_format="fp16")
        W3_g = decode_e8_voronoi_f32_hip(pk3_g, inv3_g, M, N)
        err3_g = float((Q3_g - W3_g).abs().max().item())
        assert err3_g < 1e-5, f"E8 3-bit g512 mismatch: {err3_g}"
        cos3_g = float(torch.nn.functional.cosine_similarity(W.flatten(), W3_g.flatten(), dim=0).item())
        rep3 = repack_odce8_3b(pk3_g.cpu().numpy(), inv3_g.cpu().numpy())
        assert rep3.size == M * (N // 512) * 194, f"Unexpected repack_odce8_3b size {rep3.size}"

        Q2_g, pk2_g, inv2_g = pack_e8_voronoi_opt_hip(W, H, H, bits=2, group_size=64, cd_sweeps=2, scale_format="strata_u8")
        W2_g = decode_e8_voronoi_2bit_f32_hip(pk2_g, inv2_g, M, N)
        err2_g = float((Q2_g - W2_g).abs().max().item())
        assert err2_g < 1e-5, f"E8 2-bit g64 strata_u8 mismatch: {err2_g}"
        cos2_g = float(torch.nn.functional.cosine_similarity(W.flatten(), W2_g.flatten(), dim=0).item())
        eff_check, D_f16, u8_sub = quantize_strata_subscales_f32(inv2_g)
        assert float((eff_check - inv2_g).abs().max().item()) < 1e-6
        assert D_f16.shape == (M, N // 256) and u8_sub.shape == (M, N // 256, 4)
        Q2_g512, pk2_g512, inv2_g512 = pack_e8_voronoi_opt_hip(W, H, H, bits=2, group_size=512, cd_sweeps=2, scale_format="fp16")
        W2_g512 = decode_e8_voronoi_2bit_f32_hip(pk2_g512, inv2_g512, M, N)
        assert float((Q2_g512 - W2_g512).abs().max().item()) < 1e-5
        rep2 = repack_odce8_2b(pk2_g512.cpu().numpy(), inv2_g512.cpu().numpy())
        assert rep2.size == M * (N // 512) * 130, f"Unexpected repack_odce8_2b size {rep2.size}"
        print(f"  PASS: opt-scale 3b-g512 err={err3_g:.2e} cos={cos3_g:.5f}, 2b-g64-strata err={err2_g:.2e} cos={cos2_g:.5f}")

        # Verify T-005 calib_utils helpers (QEP, SmoothQuant, RHT sign opt)
        from octaquanta.calib_utils import (
            compute_qep_target,
            compute_smooth_scales,
            optimize_rht_signs,
        )

        C_zero = torch.zeros((N, N), device=device, dtype=torch.float32)
        assert torch.equal(compute_qep_target(W, H, C_zero, alpha_qep=0.5), W)
        s_sq = compute_smooth_scales(torch.ones(N, device=device), [W], alpha=0.35)
        assert torch.isfinite(s_sq).all() and float(s_sq.min()) >= 0.25 and float(s_sq.max()) <= 4.0
        sg_opt, sd_opt, k_rat = optimize_rht_signs(N, [W], device, n_candidates=4)
        assert sg_opt.numel() == N and k_rat <= 1.0 + 1e-6
        print(f"  PASS: calib_utils (QEP identity, SmoothQuant bounds, RHT opt seed={sd_opt} kurt={k_rat:.5f})")

        # Verify T-006 moe_knapsack solvers (exact budget + convex hull dominance)
        from octaquanta.moe_knapsack import solve_expert_knapsack, solve_projection_mckp

        ek = solve_expert_knapsack(
            np.array([1.0, 5.0, 3.0, 0.5]),
            np.array([10, 10, 10, 10]),
            byte_budget=20,
            layer_ids=np.array([0, 0, 1, 1]),
        )
        assert ek["used_extra_bytes"] == 20 and ek["n_3b"] == 2
        assert ek["use_3b"].tolist() == [False, True, True, False]

        # Item 0 has strong down_proj sensitivity (2b_3b much better per byte than 3b_2b)
        costs_t = np.array([[100, 110, 120, 130], [100, 110, 120, 130]])
        errs_t = np.array([[10.0, 4.0, 8.0, 3.0], [10.0, 9.5, 9.0, 8.5]])
        mk = solve_projection_mckp(costs_t, errs_t, total_byte_budget=220, layer_ids=np.array([0, 1]))
        assert mk["used_bytes"] <= 220 and mk["chosen_cfg"][0] in (1, 3)
        print(f"  PASS: moe_knapsack (expert={ek['n_3b']}x3b, mckp_cfgs={mk['config_counts']})")

        # Verify T-007 block_heal STE & RHT transpose identity
        from octaquanta.block_heal import _ste_round_scales

        Q_M_t = make_rht_matrix(M, seed=11, device=device, dtype=torch.float32)
        Q_N_t = make_rht_matrix(N, seed=42, device=device, dtype=torch.float32)
        X_t = torch.randn(4, N, device=device, dtype=torch.float32)
        W_rot_t = Q_M_t @ W @ Q_N_t.T
        y_ref = torch.nn.functional.linear(X_t, W)
        y_rht = torch.nn.functional.linear(X_t @ Q_N_t.T, W_rot_t) @ Q_M_t
        t_err = float((y_ref - y_rht).abs().max().item())
        assert t_err < 1e-3, f"RHT transpose identity err={t_err}"
        s_param = torch.rand(M, N // 64, device=device, requires_grad=True)
        s_q = _ste_round_scales(s_param, "strata_u8")
        s_q.sum().backward()
        assert s_param.grad is not None and torch.all(s_param.grad > 0)
        print(f"  PASS: block_heal (RHT identity err={t_err:.2e}, STE grad exact)")

        # Verify T-008 S2_E8P (Strata code 7) & Exact QuIP# E8P12 (65,536 unique points, 2 KiB LUT)
        from octaquanta.e8p_hip import (
            _fb_decode_e8p12_2bit_f32,
            _fb_decode_e8p_2bit_f32,
            build_e8p_codebook_u8,
            decode_e8p12_2bit_f32_hip,
            decode_e8p_2bit_f32_hip,
            pack_e8p12_2bit_opt_hip,
            pack_e8p_2bit_opt_hip,
            quantize_e8p_strata_subscales_f32,
        )

        cb_e8p = build_e8p_codebook_u8()
        assert cb_e8p.shape == (256, 8) and cb_e8p.dtype == torch.uint8
        n2_list = (cb_e8p.long() ** 2).sum(dim=1).tolist()
        assert {k: n2_list.count(k) for k in sorted(set(n2_list))} == {0: 1, 8: 29, 16: 86, 24: 140}
        assert cb_e8p[0].tolist() == [0, 0, 0, 0, 0, 0, 0, 0]
        assert cb_e8p[255].tolist() == [0, 0, 0, 0, 0, 2, 2, 4]
        uniq_s2 = int((2 ** (cb_e8p > 0).sum(dim=1).long()).sum().item())
        assert uniq_s2 == 13185, f"Expected 13185 unique S2_E8P points, got {uniq_s2}"

        # Exact SWAR sign-flip parity with Strata-odce8 q4_moe.cu: (m ^ n) - n in uint8 two's complement
        rng_np = np.random.default_rng(7)
        rand_pk = torch.from_numpy(rng_np.integers(0, 256, size=(1, 16, 2), dtype=np.uint8))
        dec_swar = _fb_decode_e8p_2bit_f32(rand_pk, torch.ones((1, 1), dtype=torch.float32), 1, 128).numpy().reshape(16, 8)
        cb_np = cb_e8p.numpy()
        for blk_i in range(16):
            idx_i = int(rand_pk[0, blk_i, 0].item())
            sg_i = int(rand_pk[0, blk_i, 1].item())
            m0 = int(cb_np[idx_i, 0]) | (int(cb_np[idx_i, 1]) << 8) | (int(cb_np[idx_i, 2]) << 16) | (int(cb_np[idx_i, 3]) << 24)
            m1 = int(cb_np[idx_i, 4]) | (int(cb_np[idx_i, 5]) << 8) | (int(cb_np[idx_i, 6]) << 16) | (int(cb_np[idx_i, 7]) << 24)
            n0 = (((sg_i & 15) * 0x00204081) & 0x01010101) * 255
            n1 = ((((sg_i >> 4) & 15) * 0x00204081) & 0x01010101) * 255
            def _swar_sub4(a: int, b: int) -> int:
                return sum(((((a >> (8 * k)) & 0xFF) - ((b >> (8 * k)) & 0xFF)) & 0xFF) << (8 * k) for k in range(4))
            w0_u = _swar_sub4(m0 ^ n0, n0)
            w1_u = _swar_sub4(m1 ^ n1, n1)
            w_bytes = struct.unpack("<8b", struct.pack("<II", w0_u, w1_u))
            assert np.allclose(dec_swar[blk_i], np.array(w_bytes, dtype=np.float32)), f"SWAR mismatch at blk {blk_i}"

        # Strata v1.1 code 7 header parity (NO 0.5x/2.0x factor)
        inv_test = torch.rand(16, 8, device=device, dtype=torch.float32) * 0.2 + 0.01
        eff_e8p, D_e8p, u8_e8p = quantize_e8p_strata_subscales_f32(inv_test)
        recon_e8p = (D_e8p.float().unsqueeze(-1) * (u8_e8p.float() / 255.0)).reshape(16, 8)
        assert float((eff_e8p - recon_e8p).abs().max().item()) == 0.0

        # Exhaustive 65,536/65,536 uniqueness & 4*(D8+1/2) lattice check for QuIP# E8P12
        all_idx = torch.arange(256, dtype=torch.uint8).repeat_interleave(256)
        all_fl = torch.arange(256, dtype=torch.uint8).repeat(256)
        all_pk = torch.stack([all_idx, all_fl], dim=-1).view(1, 65536, 2)
        all_q = _fb_decode_e8p12_2bit_f32(all_pk, torch.ones((1, 1), dtype=torch.float32), 1, 65536 * 8).view(65536, 8).to(torch.int64)
        assert int(all_q.min().item()) >= -15 and int(all_q.max().item()) <= 15
        assert bool(((all_q.abs() % 2) == 1).all().item()), "E8P12 entries must all be odd integers"
        shift_vec = torch.where(((all_fl.long() >> 7) & 1) != 0, -1, 1).unsqueeze(1)
        assert bool((((all_q - shift_vec).sum(dim=1)) % 8 == 0).all().item()), "E8P12 shifted vectors must satisfy sum == 0 mod 8"
        uniq_e12 = int(torch.unique(all_q, dim=0).size(0))
        assert uniq_e12 == 65536, f"Expected 65536 unique E8P12 vectors, got {uniq_e12}"

        # Gaussian cosine comparison: E8P12 > ODCE8_2B > S2_E8P at identical 70 B / 256 weights
        Wg = torch.randn(512, 2048, device=device, dtype=torch.float32) * 0.05
        Hg = torch.eye(2048, device=device, dtype=torch.float32)
        Qe8p, pke8p, inve8p = pack_e8p_2bit_opt_hip(Wg, Hg, Hg, group_size=64, cd_sweeps=2, scale_format="strata_u8")
        We8p = decode_e8p_2bit_f32_hip(pke8p, inve8p, 512, 2048)
        We8p_cpu = _fb_decode_e8p_2bit_f32(pke8p.cpu(), inve8p.cpu(), 512, 2048)
        err_e8p = float((Qe8p - We8p).abs().max().item())
        err_e8p_cpu = float((We8p.cpu() - We8p_cpu).abs().max().item())
        assert err_e8p <= 1e-6 and err_e8p_cpu <= 1e-6, f"S2_E8P rt err gpu={err_e8p} cpu={err_e8p_cpu}"
        cos_e8p = float(torch.nn.functional.cosine_similarity(Wg.flatten(), We8p.flatten(), dim=0).item())
        assert cos_e8p > 0.92, f"S2_E8P cos unexpectedly low: {cos_e8p}"

        _, pk_vg, inv_vg = pack_e8_voronoi_opt_hip(Wg, Hg, Hg, bits=2, group_size=64, cd_sweeps=2, scale_format="strata_u8")
        Wvg = decode_e8_voronoi_2bit_f32_hip(pk_vg, inv_vg, 512, 2048)
        cos_vg = float(torch.nn.functional.cosine_similarity(Wg.flatten(), Wvg.flatten(), dim=0).item())

        Qe12, pke12, inve12 = pack_e8p12_2bit_opt_hip(Wg, Hg, Hg, group_size=64, cd_sweeps=2, scale_format="strata_u8")
        We12 = decode_e8p12_2bit_f32_hip(pke12, inve12, 512, 2048)
        We12_cpu = _fb_decode_e8p12_2bit_f32(pke12.cpu(), inve12.cpu(), 512, 2048)
        err_e12 = float((Qe12 - We12).abs().max().item())
        err_e12_cpu = float((We12.cpu() - We12_cpu).abs().max().item())
        assert err_e12 <= 1e-6 and err_e12_cpu <= 1e-6, f"E8P12 rt err gpu={err_e12} cpu={err_e12_cpu}"
        cos_e12 = float(torch.nn.functional.cosine_similarity(Wg.flatten(), We12.flatten(), dim=0).item())
        assert cos_e12 > cos_vg, f"Expected E8P12 cos ({cos_e12:.5f}) > ODCE8_2B cos ({cos_vg:.5f})"
        print(
            f"  PASS: T-008 S2_E8P (13185 uniq, cos={cos_e8p:.5f}) | ODCE8_2B (cos={cos_vg:.5f}) | "
            f"E8P12 (65536/65536 uniq, rt={err_e12:.2e}, cos={cos_e12:.5f})"
        )

        # Verify T-009 QTIP TCQ (2.0 / 2.5 / 3.0 bpw) exact roundtrip & Gaussian Pareto superiority
        from octaquanta.qtip_hip import (
            _fb_decode_qtip_f32,
            decode_qtip_f32_hip,
            pack_qtip_opt_hip,
        )

        _, pk_o3_t, inv_o3_t = pack_e8_voronoi_opt_hip(Wg, Hg, Hg, bits=3, group_size=64, cd_sweeps=2, scale_format="strata_u8")
        W_o3_t = decode_e8_voronoi_f32_hip(pk_o3_t, inv_o3_t, 512, 2048)
        cos_o3_t = float(torch.nn.functional.cosine_similarity(Wg.flatten(), W_o3_t.flatten(), dim=0).item())

        qtip_cos = {}
        for q_bits, exp_pb in ((2.0, 64), (2.5, 80), (3.0, 96)):
            Qq, pkq, invq = pack_qtip_opt_hip(Wg, Hg, Hg, bits=q_bits, group_size=64, cd_sweeps=2, scale_format="strata_u8")
            assert pkq.shape == (512, 8, exp_pb), f"Unexpected QTIP {q_bits} shape {tuple(pkq.shape)}"
            Wqg = decode_qtip_f32_hip(pkq, invq, 512, 2048, bits=q_bits)
            Wqc = _fb_decode_qtip_f32(pkq.cpu(), invq.cpu(), 512, 2048, bits=q_bits)
            eq_g = float((Qq - Wqg).abs().max().item())
            eq_c = float((Wqg.cpu() - Wqc).abs().max().item())
            assert eq_g <= 1e-6 and eq_c <= 1e-6, f"QTIP {q_bits} rt err gpu={eq_g} cpu={eq_c}"
            qtip_cos[q_bits] = float(torch.nn.functional.cosine_similarity(Wg.flatten(), Wqg.flatten(), dim=0).item())
        assert qtip_cos[2.0] > cos_e12, f"QTIP-2.0 ({qtip_cos[2.0]:.5f}) <= E8P12 ({cos_e12:.5f})"
        assert qtip_cos[2.5] > 0.978, f"QTIP-2.5 ({qtip_cos[2.5]:.5f}) too low"
        assert qtip_cos[3.0] > cos_o3_t, f"QTIP-3.0 ({qtip_cos[3.0]:.5f}) <= ODCE8_3B ({cos_o3_t:.5f})"
        # T-020: alt_rounds=2 exact parity and MSE <= alt_rounds=1
        Qq1, _pkq1, _invq1 = pack_qtip_opt_hip(Wg[:128, :512], Hg[:512, :512], Hg[:512, :512], bits=2.5, group_size=64, cd_sweeps=2, alt_rounds=1)
        Qq2, pkq2, invq2 = pack_qtip_opt_hip(Wg[:128, :512], Hg[:512, :512], Hg[:512, :512], bits=2.5, group_size=64, cd_sweeps=2, alt_rounds=2)
        assert float((Qq2 - decode_qtip_f32_hip(pkq2, invq2, 128, 512, bits=2.5)).abs().max().item()) <= 1e-6
        assert float((Qq2 - Wg[:128, :512]).pow(2).mean().item()) <= float((Qq1 - Wg[:128, :512]).pow(2).mean().item()) + 1e-9
        Qe1, _pke1, _inve1 = pack_e8p12_2bit_opt_hip(Wg[:128, :512], Hg[:512, :512], Hg[:512, :512], group_size=64, cd_sweeps=2, alt_rounds=1)
        Qe2, pke2, inve2 = pack_e8p12_2bit_opt_hip(Wg[:128, :512], Hg[:512, :512], Hg[:512, :512], group_size=64, cd_sweeps=2, alt_rounds=2)
        assert float((Qe2 - decode_e8p12_2bit_f32_hip(pke2, inve2, 128, 512)).abs().max().item()) <= 1e-6
        assert float((Qe2 - Wg[:128, :512]).pow(2).mean().item()) <= float((Qe1 - Wg[:128, :512]).pow(2).mean().item()) + 1e-9
        # Regression: CPU packing before CUDA packing must never poison GPU device LUT/codebook caches
        from octaquanta import e8p_hip as _e8p_mod
        from octaquanta import qtip_hip as _qtip_mod
        _e8p_mod._CB12_DEV_CACHE.clear()
        _qtip_mod._LUT_DEV_CACHE.clear()
        pack_qtip_opt_hip(Wg[:64, :256].cpu(), None, None, bits=2.5, group_size=64, cd_sweeps=0, use_gptq=False)
        _, pk_iso, _ = pack_qtip_opt_hip(Wg[:64, :256], None, None, bits=2.5, group_size=64, cd_sweeps=0, use_gptq=False)
        _ = pk_iso.cpu()
        pack_e8p12_2bit_opt_hip(Wg[:64, :256].cpu(), torch.eye(256), torch.eye(256), group_size=64, cd_sweeps=0)
        _, pke_iso, _ = pack_e8p12_2bit_opt_hip(Wg[:64, :256], Hg[:256, :256], Hg[:256, :256], group_size=64, cd_sweeps=0)
        _ = pke_iso.cpu()
        print(
            f"  PASS: T-009 QTIP (2.0={qtip_cos[2.0]:.5f} > E8P12 {cos_e12:.5f} | "
            f"2.5={qtip_cos[2.5]:.5f} | 3.0={qtip_cos[3.0]:.5f} > ODCE8_3B {cos_o3_t:.5f} | cpu->cuda cache iso)"
        )

        # Verify T-010 TieredEmbeddingTable (INT8 hot + INT4-g64 cold, prefix & permuted)
        from octaquanta.tiered_embed import TieredEmbeddingTable, rank_vocab_tokens

        W_te = torch.randn((1024, 256), device=device, dtype=torch.float32) * 0.05
        ids_te = torch.randint(0, 1024, (3, 19), device=device)
        x_te = torch.randn((2, 4, 256), device=device, dtype=torch.float32)
        for strat, fake_tr in (("bpe_id", None), ("train_freq", torch.randint(200, 800, (5000,)))):
            hm_te = rank_vocab_tokens(1024, 256, strategy=strat, train_token_ids=fake_tr)
            tb_te = TieredEmbeddingTable.pack(W_te, hm_te, group_size=64)
            w_te_dq = tb_te.dequant_full(dtype=torch.float32)
            assert float((tb_te.dequant_rows(ids_te) - w_te_dq[ids_te]).abs().max().item()) <= 1e-6
            assert float((tb_te.lm_head_linear(x_te) - torch.nn.functional.linear(x_te, w_te_dq)).abs().max().item()) <= 1e-4
            assert tb_te.byte_size() < 1024 * (256 + 2)
        print("  PASS: T-010 tiered_embed (bpe_id & train_freq exact parity, < INT8 bytes)")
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
        _pack_str_array,
        read_gguf_header,
        rewrite_shard,
        verify_shard,
    )
    from octaquanta.rebrand_octaquanta_gguf import _pack_str as rb_pack_str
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


def test_cpu_unit_regressions() -> None:
    print("[5/5] CPU-only regression checks (knapsack DP, calib split filter, E8P12 shape, GGUF g512) ...")
    from octaquanta.build_qwen4_strata_v2 import _pack_strata_sb_bytes
    from octaquanta.calib_utils import _discover_train_parquets
    from octaquanta.export_odce8_qwen4_gguf import repack_odce8_2b, repack_odce8_3b
    from octaquanta.moe_knapsack import solve_expert_knapsack, solve_projection_mckp

    # 1. Exact discrete knapsack optimality (non-uniform costs)
    ek = solve_expert_knapsack(np.array([12.0, 9.0, 9.0]), np.array([6, 5, 5]), byte_budget=10)
    assert ek["use_3b"].tolist() == [False, True, True] and ek["used_extra_bytes"] == 10 and abs(ek["total_error_reduction"] - 18.0) < 1e-9

    # 2. Exact discrete MCKP optimality (non-convex / unequal discrete steps)
    mc = solve_projection_mckp(
        np.array([[0, 6, 100], [0, 5, 100], [0, 5, 100]]),
        np.array([[20.0, 8.0, 8.0], [20.0, 11.0, 11.0], [20.0, 11.0, 11.0]]),
        total_byte_budget=10,
    )
    assert mc["chosen_cfg"].tolist() == [0, 1, 1] and mc["used_bytes"] == 10 and abs(mc["total_error"] - 42.0) < 1e-9

    # 3. Split provenance rejects validation/test parent directories
    with tempfile.TemporaryDirectory() as td:
        val_dir = Path(td) / "validation"
        val_dir.mkdir()
        val_pq = val_dir / "00000.parquet"
        val_pq.write_bytes(b"")
        found = _discover_train_parquets([val_pq])
        assert val_pq not in found, f"Validation parquet leaked: {found}"

    # 4. E8P12 superblock serializer accepts [M, N//8, 2] shape on CPU
    M_t, N_t = 4, 512
    pk_e8p12 = torch.zeros((M_t, N_t // 8, 2), dtype=torch.uint8)
    inv_eff = torch.full((M_t, N_t // 64), 0.1, dtype=torch.float32)
    raw_e8p12, d_f16, u8 = _pack_strata_sb_bytes(pk_e8p12, inv_eff, "e8p12")
    assert len(raw_e8p12) == M_t * (N_t // 256) * 70
    assert d_f16.shape == (M_t, N_t // 256) and u8.shape == (M_t, N_t // 256, 4)

    # 5. GGUF repack accepts per-512 scale arrays [M, N//512]
    pk3 = np.zeros((M_t, N_t // 8, 3), dtype=np.uint8)
    sc512 = np.full((M_t, N_t // 512), 0.25, dtype=np.float32)
    r3 = repack_odce8_3b(pk3, sc512)
    assert r3.size == M_t * (N_t // 512) * 194
    assert float(r3[:2].view(np.float16)[0]) == 0.25
    pk2 = np.zeros((M_t, N_t // 8, 2), dtype=np.uint8)
    r2 = repack_odce8_2b(pk2, sc512)
    assert r2.size == M_t * (N_t // 512) * 130
    assert float(r2[:2].view(np.float16)[0]) == 0.25

    # 6. CPU fallback E8P12 exact match (cb_n2 not 4x over-penalized) + parity-aware argmin
    from octaquanta.e8p_hip import (
        _fb_gptq_e8p_pack,
        _fb_nearest_e8p12,
        _get_e8p12_cb_gpu,
    )
    cb_u8, cb_par, cb_n2 = _get_e8p12_cb_gpu(torch.device("cpu"))
    y_exact = torch.tensor([[-5.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]], dtype=torch.float32)
    p_exact, _ = _fb_nearest_e8p12(y_exact, cb_u8.float(), cb_par, cb_n2)
    assert float((p_exact - y_exact).abs().max().item()) <= 1e-6, f"E8P12 exact match failed: {p_exact}"

    # 7. CPU fallback E8P12 GPTQ uses U_bb.T lower solve (finite + correlated Hessian)
    torch.manual_seed(123)
    W_g = torch.randn((4, 256), dtype=torch.float32) * 0.1
    A_h = torch.randn((256, 256), dtype=torch.float32) * 0.1
    H_g = (A_h @ A_h.T) + torch.eye(256, dtype=torch.float32) * 0.5
    from octaquanta.export_odce8_qwen4_gguf import _gptq_u_from_h_inv
    Hs_g, U_g = _gptq_u_from_h_inv(H_g)
    Q_g, _ = _fb_gptq_e8p_pack(W_g, U_g, torch.full((4, 4), 2.5, dtype=torch.float32), 4, Hs_g, cd_sweeps=0, is_e8p12=True)
    assert torch.isfinite(Q_g).all(), "E8P12 CPU GPTQ returned non-finite values"

    # 8. _gptq_u_from_h_inv builds U from H^-1 (diag(4,1,...) -> U[0,0] ~= 0.5)
    H_diag = torch.eye(16, dtype=torch.float32)
    H_diag[0, 0] = 4.0
    _, U_diag = _gptq_u_from_h_inv(H_diag, damp_rel=0.0)
    assert abs(float(U_diag[0, 0].item()) - 0.5) < 1e-4, f"Expected U[0,0]~=0.5, got {U_diag[0,0].item()}"

    # 9. CPU fallback QTIP Viterbi handles unequal group scales in original weight space
    from octaquanta.qtip_hip import _fb_viterbi_sb256
    W_q = torch.randn((2, 256), dtype=torch.float32) * 0.05
    sc_uneq = torch.tensor([[100.0, 1.0, 1.0, 1.0], [100.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
    Q_v, pk_v = _fb_viterbi_sb256(W_q, torch.ones(256, dtype=torch.float32), sc_uneq, K=5, N_total=256, j0=0)
    assert torch.isfinite(Q_v).all() and pk_v.shape == (2, 80)

    # 10. calib_utils split filter tokenizes dataset-relative components only
    from octaquanta.calib_utils import (
        _is_forbidden_split,
        _sample_text_rows_to_chunks,
        build_diverse_calib_ids,
    )
    assert not _is_forbidden_split(Path("/home/developer/test_workspace/wikitext/train-00000.parquet"))
    assert _is_forbidden_split(Path("/data/wikitext/validation/shard-0/00000.parquet"))
    assert _is_forbidden_split(Path("/data/wikitext/validation-shards/00000.parquet"))
    assert _is_forbidden_split(Path("/home/user/validation/00000.parquet"))
    assert _is_forbidden_split(Path("/home/user/dev/00000.parquet"))
    assert _is_forbidden_split(Path("/home/user/wikitext/test-00000-of-00001.parquet"))
    assert _is_forbidden_split(Path("/home/dev/hub/ds/val/00000.parquet"), base=Path("/home/dev/hub"))
    assert not _is_forbidden_split(Path("/home/dev/hub/ds/train/00000.parquet"), base=Path("/home/dev/hub"))

    # 11. _sample_text_rows_to_chunks revisits skipped offsets on short rows
    class _MockTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return [1, 2, 3, 4, 5] if len(text) < 20 else [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 2

    gen_c = torch.Generator(device="cpu").manual_seed(0)
    chunks_c = _sample_text_rows_to_chunks(_MockTok(), ["short"] * 100, need_seqs=4, seq_len=64, gen=gen_c)
    assert len(chunks_c) == 4 and all(len(c) == 64 for c in chunks_c), f"Expected 4x64 chunks, got {[len(c) for c in chunks_c]}"

    # 12. build_diverse_calib_ids falls back cleanly when pyarrow.parquet is unavailable
    prev_pq = sys.modules.get("pyarrow.parquet", ...)
    sys.modules["pyarrow.parquet"] = None  # type: ignore[assignment]
    try:
        ids_fb = build_diverse_calib_ids(_MockTok(), n_seqs=4, seq_len=32, extra_parquets=[], seed=7)
        assert ids_fb.shape == (4, 32), f"Expected (4, 32) fallback tensor, got {tuple(ids_fb.shape)}"
    finally:
        if prev_pq is ...:
            sys.modules.pop("pyarrow.parquet", None)
        else:
            sys.modules["pyarrow.parquet"] = prev_pq

    print("  PASS: knapsack DP, MCKP DP, calib split filter, E8P12 shape, GGUF per-512 repack, CPU fallback math")


def test_tier2_cpu_fallback_and_gguf() -> None:
    print("[6/6] Cross-vendor CPU fallback (E8P12, QTIP-2.5/3.0) & Tier 2 GGUF (47/48/49)...")
    from octaquanta.e8p_hip import (
        _fb_decode_e8p12_2bit_f32,
        gptq_e8p12_pack_2bit_hip,
        opt_scale_e8p12_2bit_hip,
    )
    from octaquanta.export_odce8_qwen4_gguf import (
        GGML_TYPE_ODCE8_E8P12,
        GGML_TYPE_ODCE8_QTIP25,
        GGML_TYPE_ODCE8_QTIP30,
        StreamingGGUFWriter,
        pack_odce8_e8p12_gguf,
        pack_odce8_qtip_gguf,
        repack_strata_tier2_to_gguf,
    )
    from octaquanta.qtip_hip import _fb_decode_qtip_f32, pack_qtip_opt_hip

    torch.manual_seed(42)
    M, N = 8, 256
    W = torch.randn((M, N), device="cpu", dtype=torch.float32) * 0.05
    H = torch.eye(N, device="cpu", dtype=torch.float32)
    U = torch.eye(N, device="cpu", dtype=torch.float32)

    # Pure-PyTorch CPU fallback E8P12
    sc12 = opt_scale_e8p12_2bit_hip(W, H.diagonal(), group_size=64)
    Q12, pk12 = gptq_e8p12_pack_2bit_hip(W, U, sc12, H_rot=H, cd_sweeps=1)
    W12 = _fb_decode_e8p12_2bit_f32(pk12, 1.0 / sc12, M, N)
    assert float((Q12 - W12).abs().max().item()) <= 1e-6

    # Pure-PyTorch CPU fallback QTIP-2.5 & 3.0
    for bits, pb in ((2.5, 80), (3.0, 96)):
        Qq, pkq, invq = pack_qtip_opt_hip(W, U, H, bits=bits, group_size=64, cd_sweeps=0, scale_format="strata_u8")
        assert pkq.shape == (M, 1, pb)
        Wq = _fb_decode_qtip_f32(pkq, invq, M, N, bits=bits)
        assert float((Qq - Wq).abs().max().item()) <= 1e-6

    # GGUF v3 Tier 2 (47/48/49) pack + StreamingGGUFWriter roundtrip
    b12, t12 = pack_odce8_e8p12_gguf(W, cd_sweeps=0)
    b25, t25 = pack_odce8_qtip_gguf(W, k_bits=5, cd_sweeps=0)
    b30, t30 = pack_odce8_qtip_gguf(W, k_bits=6, cd_sweeps=0)
    assert (t12, b12.size) == (GGML_TYPE_ODCE8_E8P12, M * 70)
    assert (t25, b25.size) == (GGML_TYPE_ODCE8_QTIP25, M * 86)
    assert (t30, b30.size) == (GGML_TYPE_ODCE8_QTIP30, M * 102)
    r12, rt12 = repack_strata_tier2_to_gguf(b12.tobytes(), 11)
    assert rt12 == GGML_TYPE_ODCE8_E8P12 and np.array_equal(r12, b12)

    # S4_K (code 4 -> GGML_TYPE_ODCE8_S4K = 50) exact roundtrip + cosine check
    from octaquanta.export_odce8_qwen4_gguf import GGML_TYPE_ODCE8_S4K
    from octaquanta.qtip_gpu_worker import pack_strata_sb_bytes
    from octaquanta.s4k_hip import (
        _gptq_pass_s4k,
        decode_s4k_f32_hip,
        opt_scale_s4k_hip,
        pack_s4k_opt_hip,
    )
    Q4k, pk4k, eff4k = pack_s4k_opt_hip(W, U, H, group_size=64, alt_rounds=2)
    W4k = decode_s4k_f32_hip(pk4k, eff4k, M, N)
    assert float((Q4k - W4k).abs().max().item()) <= 1e-6
    cos4k = float(torch.nn.functional.cosine_similarity(W.reshape(1, -1), Q4k.reshape(1, -1)).item())
    assert cos4k > 0.994, f"Expected S4_K cos > 0.994, got {cos4k:.5f}"
    if torch.cuda.is_available():
        W_c = W.cuda()
        H_c = (torch.randn((N, N), device="cuda") * 0.05)
        H_c = H_c @ H_c.T + torch.eye(N, device="cuda") * 0.5
        from octaquanta.export_odce8_qwen4_gguf import _gptq_u_from_h_inv
        Hs_c, U_c = _gptq_u_from_h_inv(H_c)
        eff_c = opt_scale_s4k_hip(W_c, Hs_c.diagonal())
        Qg_c, _Qig_c = _gptq_pass_s4k(W_c, U_c, eff_c)
        Qc_c, _Qic_c = _gptq_pass_s4k(W_c.cpu(), U_c.cpu(), eff_c.cpu())
        s4k_diff = float((Qg_c.cpu() - Qc_c).abs().max().item())
        assert s4k_diff < 1e-5, f"S4_K GPU vs CPU GPTQ mismatch: max_abs_diff={s4k_diff:.3e}"
    sb4k = pack_strata_sb_bytes(pk4k, eff4k, "s4k")
    r4k, rt4k = repack_strata_tier2_to_gguf(sb4k, 4)
    assert rt4k == GGML_TYPE_ODCE8_S4K and r4k.size == M * 134

    with tempfile.TemporaryDirectory() as td:
        gp = Path(td) / "tier2_test.gguf"
        with StreamingGGUFWriter(gp, []) as w:
            w.add_tensor("t_e8p12", (N, M), t12, b12)
            w.add_tensor("t_qtip25", (N, M), t25, b25)
            w.add_tensor("t_qtip30", (N, M), t30, b30)
            w.add_tensor("t_s4k", (N, M), rt4k, r4k)
            w.finalize()
        assert gp.exists() and gp.stat().st_size > b12.size + b25.size + b30.size + r4k.size
    print(f"  PASS: CPU fallback (E8P12, QTIP-2.5, QTIP-3.0, S4_K cos={cos4k:.5f}) + GGUF Tier 2 (47/48/49/50)")


def test_rdna234_hiprtc_cross_compile() -> None:
    print("[7/7] Offline hiprtc cross-compile (RDNA1/2/3/3.5/4 + CDNA: gfx906..gfx1201) ...")
    from octaquanta.odc_hw_backend import find_hip_libraries
    libs = find_hip_libraries()
    if libs is None:
        print("  SKIP: hiprtc not available on this host")
        return
    import ctypes

    from octaquanta.e8_2bit_hip import _E8_2BIT_SRC
    from octaquanta.e8_fused_hip import _E8_KERNEL_SRC
    from octaquanta.e8p_hip import _E8P_SRC
    from octaquanta.qtip_hip import _QTIP_SRC
    from octaquanta.s4k_hip import _S4K_SRC

    hiprtc_path, _ = libs
    rtc = ctypes.CDLL(str(hiprtc_path))
    rtc.hiprtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
    ]
    rtc.hiprtcCreateProgram.restype = ctypes.c_int
    rtc.hiprtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    rtc.hiprtcCompileProgram.restype = ctypes.c_int
    rtc.hiprtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    rtc.hiprtcGetProgramLogSize.restype = ctypes.c_int
    rtc.hiprtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    rtc.hiprtcGetProgramLog.restype = ctypes.c_int
    rtc.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    rtc.hiprtcDestroyProgram.restype = ctypes.c_int

    archs = (
        "gfx906", "gfx90a", "gfx942",
        "gfx1010",
        "gfx1030", "gfx1031", "gfx1032",
        "gfx1100", "gfx1101", "gfx1102", "gfx1151",
        "gfx1200", "gfx1201",
    )
    mods = (
        ("e8_fused", _E8_KERNEL_SRC),
        ("e8_2bit", _E8_2BIT_SRC),
        ("e8p", _E8P_SRC),
        ("qtip", _QTIP_SRC),
        ("s4k", _S4K_SRC),
    )
    ok_count = 0
    for arch in archs:
        opts = (ctypes.c_char_p * 2)(f"--offload-arch={arch}".encode(), b"-O3")
        for mname, src in mods:
            prog = ctypes.c_void_p()
            rc = rtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), f"{mname}_{arch}.hip".encode(), 0, None, None)
            assert rc == 0, f"hiprtcCreateProgram failed ({rc}) for {mname} on {arch}"
            try:
                crc = rtc.hiprtcCompileProgram(prog, 2, opts)
                if crc != 0:
                    lsz = ctypes.c_size_t(0)
                    rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(lsz))
                    buf = ctypes.create_string_buffer(lsz.value + 1)
                    rtc.hiprtcGetProgramLog(prog, buf)
                    raise AssertionError(f"hiprtc compile failed ({crc}) for {mname} on {arch}:\n{buf.value.decode('utf-8', 'replace')[:1200]}")
                ok_count += 1
            finally:
                rtc.hiprtcDestroyProgram(ctypes.byref(prog))
    print(f"  PASS: {ok_count}/{len(archs) * len(mods)} hiprtc cross-compiles succeeded across {', '.join(archs)}")


def test_wmma_emulation_and_hw_autodetect() -> None:
    print("[8/8] Host-emulated RDNA3 (gfx11) / RDNA4 (gfx12) WMMA fragment math + auto-hardware detection ...")
    from octaquanta.odc_hw_backend import apply_hardware_env, detect_hardware
    from octaquanta.ram_guard import get_ram_usage_gb

    torch.manual_seed(2026)
    A_i8 = torch.randint(-127, 128, (16, 16), dtype=torch.int32)
    B_i8 = torch.randint(-127, 128, (16, 16), dtype=torch.int32)  # [N=16, K=16]
    C_ref_i32 = A_i8 @ B_i8.T

    A_f16 = torch.randn((16, 16), dtype=torch.float16)
    B_f16 = torch.randn((16, 16), dtype=torch.float16)
    C_ref_f32 = A_f16.float() @ B_f16.float().T

    # Simulate wave32 WMMA lane/fragment layout from odce8.cu
    def _emulate_wmma(A: torch.Tensor, B: torch.Tensor, is_rdna3: bool, is_int: bool) -> torch.Tensor:
        out_dtype = torch.int32 if is_int else torch.float32
        C = torch.zeros((16, 16), dtype=out_dtype)
        # Step 1: lane loads 8 elements: half_id=lane>>4, l16=lane&15 -> k = half_id*8 + [0..7]
        a_raw = torch.zeros((32, 8), dtype=A.dtype)
        b_raw = torch.zeros((32, 8), dtype=B.dtype)
        for lane in range(32):
            l16 = lane & 15
            hid = lane >> 4
            a_raw[lane] = A[l16, hid * 8 : hid * 8 + 8]
            b_raw[lane] = B[l16, hid * 8 : hid * 8 + 8]
        # Step 2: RDNA3 shfl_xor(..., 16) builds 16-elem fragment; RDNA4 keeps 8-elem fragment
        if is_rdna3:
            a_frag = torch.cat([a_raw, a_raw[torch.arange(32) ^ 16]], dim=1)
            b_frag = torch.cat([b_raw, b_raw[torch.arange(32) ^ 16]], dim=1)
            # For hid=0, frag is [0..15]; for hid=1, frag is [8..15, 0..7] -> reorder by hid
            for lane in range(32):
                hid = lane >> 4
                if hid == 1:
                    a_frag[lane] = torch.cat([a_raw[lane ^ 16], a_raw[lane]], dim=0)
                    b_frag[lane] = torch.cat([b_raw[lane ^ 16], b_raw[lane]], dim=0)
        else:
            a_frag = a_raw
            b_frag = b_raw
        # Step 3: WMMA dot + row mapping
        for lane in range(32):
            col = lane & 15
            hid = lane >> 4
            for lane_idx in range(8):
                row = (2 * lane_idx + hid) if is_rdna3 else (8 * hid + lane_idx)
                if is_rdna3:
                    acc = (a_frag[row].to(out_dtype) * b_frag[col].to(out_dtype)).sum()
                else:
                    # RDNA4 combines hid=0 (k=0..7) and hid=1 (k=8..15)
                    acc = (a_frag[row].to(out_dtype) * b_frag[col].to(out_dtype)).sum() + (
                        a_frag[row + 16].to(out_dtype) * b_frag[col + 16].to(out_dtype)
                    ).sum()
                C[row, col] = acc
        return C

    for arch_name, is_r3 in (("RDNA3/gfx11", True), ("RDNA4/gfx12", False)):
        ci = _emulate_wmma(A_i8, B_i8, is_r3, is_int=True)
        err_i = int((ci - C_ref_i32).abs().max().item())
        assert err_i == 0, f"{arch_name} INT8 WMMA emulation mismatch: max_err={err_i}"
        cf = _emulate_wmma(A_f16, B_f16, is_r3, is_int=False)
        err_f = float((cf - C_ref_f32).abs().max().item())
        assert err_f < 1e-3, f"{arch_name} FP16 WMMA emulation mismatch: max_err={err_f}"

    hw = detect_hardware("auto")
    apply_hardware_env(hw)
    ram = get_ram_usage_gb()
    assert hw.vendor in ("amd_rocm", "nvidia_cuda", "intel_xpu", "apple_mps", "cpu")
    assert ram["sys_total_gb"] > 0.0, f"Expected sys_total_gb > 0, got {ram}"
    print(f"  PASS: RDNA3/RDNA4 WMMA INT8 (err=0) & FP16 (err<1e-3) + hw={hw.vendor}/{hw.arch} ram={ram['sys_total_gb']} GiB")


def main() -> None:
    test_imports_and_cli_help()
    test_ram_guard()
    test_rht_and_e8_roundtrip()
    test_gguf_export_and_rebrand_roundtrip()
    test_cpu_unit_regressions()
    test_tier2_cpu_fallback_and_gguf()
    test_rdna234_hiprtc_cross_compile()
    test_wmma_emulation_and_hw_autodetect()
    print("\nALL OCTAQUANTA VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
