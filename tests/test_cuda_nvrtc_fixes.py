"""Regression tests for NVIDIA CUDA / NVRTC fixes in OctaQuanta."""

from __future__ import annotations

import inspect
from pathlib import Path

from octaquanta import e8_2bit_hip, odc_hw_backend, odc_qwen4_runtime


def test_first_match_excludes_builtins(tmp_path: Path) -> None:
    (tmp_path / "nvrtc-builtins64_128.dll").write_bytes(b"")
    (tmp_path / "nvrtc64_120_0.dll").write_bytes(b"")
    matched = odc_hw_backend._first_match(
        [tmp_path], ("nvrtc64_*.dll", "nvrtc*.dll"), exclude_substrings=("builtins",)
    )
    assert matched is not None
    assert matched.name == "nvrtc64_120_0.dll"

    only_builtins = tmp_path / "only_b"
    only_builtins.mkdir()
    (only_builtins / "nvrtc-builtins64_128.dll").write_bytes(b"")
    assert (
        odc_hw_backend._first_match(
            [only_builtins], ("nvrtc64_*.dll", "nvrtc*.dll"), exclude_substrings=("builtins",)
        )
        is None
    )


def test_select_nvrtc_target_cubin_and_clamped_ptx() -> None:
    # Exact match with CUBIN support -> sm_120 CUBIN (no PTX version skew)
    assert odc_hw_backend._select_nvrtc_target(120, [75, 80, 86, 89, 90, 120], True) == (
        "--gpu-architecture=sm_120",
        "cubin",
    )
    # RTX 50-series on older NVRTC (<= CUDA 12.6) -> clamped compute_90 PTX
    assert odc_hw_backend._select_nvrtc_target(120, [75, 80, 86, 89, 90], True) == (
        "--gpu-architecture=compute_90",
        "ptx",
    )
    # Older GPU below CUDA 13 minimum supported arch -> clamped minimum
    assert odc_hw_backend._select_nvrtc_target(61, [75, 80, 86, 89, 90, 120], True) == (
        "--gpu-architecture=compute_75",
        "ptx",
    )
    # No CUBIN API -> PTX
    assert odc_hw_backend._select_nvrtc_target(89, [75, 80, 86, 89, 90], False) == (
        "--gpu-architecture=compute_89",
        "ptx",
    )
    # Empty supported arch list -> direct PTX fallback
    assert odc_hw_backend._select_nvrtc_target(86, [], True) == (
        "--gpu-architecture=compute_86",
        "ptx",
    )


def test_compile_nvrtc_does_not_use_fast_math() -> None:
    src = inspect.getsource(odc_hw_backend.CompiledKernelModule._compile_nvrtc)
    assert "--use_fast_math" not in src


def test_find_cuda_libraries_covers_linux_venv_and_cuda13_paths() -> None:
    src = inspect.getsource(odc_hw_backend.find_cuda_libraries)
    assert "site.getsitepackages" in src
    assert "cu13" in src
    assert "aarch64-linux-gnu" in src
    assert "/usr/lib64" in src
    assert 'Path("bin")' in src or '"x64"' in src
    assert 'exclude_substrings=("builtins",)' in src


def test_e8_2bit_gemv_has_no_early_return_before_syncthreads() -> None:
    src = Path(e8_2bit_hip.__file__).read_text(encoding="utf-8")
    idx = src.index("__global__ void e8_voronoi_gemv_2bit_bf16(")
    end = src.index("Kernel 4:", idx)
    body = src[idx:end]
    assert "if (row >= M) return;" not in body
    assert "const bool valid_row = (row < M);" in body
    assert "__syncthreads();" in body


def test_odc_qwen4_runtime_guards_optional_e8_moe_fused_hip() -> None:
    src = Path(odc_qwen4_runtime.__file__).read_text(encoding="utf-8")
    assert src.count("except ImportError:") >= 2
    assert src.count("self.use_fused_top8 = False") >= 2
