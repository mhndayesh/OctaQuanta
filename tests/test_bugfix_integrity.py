"""CPU-only integrity regression tests for bug fixes."""

from __future__ import annotations

import warnings
from pathlib import Path
from unittest import mock

import numpy as np

from octaquanta.export_odce8_qwen4_gguf import GGML_TYPE_F32, StreamingGGUFWriter
from octaquanta.kquant_pack import pack_q4_k_np, pack_q6_k_np


def test_kquant_pack_all_zero_rows_no_warnings() -> None:
    zeros = np.zeros((4, 256), dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        q4 = pack_q4_k_np(zeros)
        q6 = pack_q6_k_np(zeros)
    assert q4.dtype == np.uint8 and q4.size > 0
    assert q6.dtype == np.uint8 and q6.size > 0
    div_warns = [w for w in caught if "divide" in str(w.message).lower() or "invalid" in str(w.message).lower()]
    assert div_warns == [], f"Unexpected numeric warnings: {[str(w.message) for w in div_warns]}"


def test_streaming_gguf_writer_atomic_finalize(tmp_path: Path) -> None:
    out_path = tmp_path / "atomic_test.gguf"
    tmp_file = tmp_path / "atomic_test.gguf.tmp"
    w = StreamingGGUFWriter(out_path, kvs=[])
    w.add_tensor("test.weight", (8,), GGML_TYPE_F32, np.arange(8, dtype=np.float32))
    w.finalize()
    assert out_path.exists()
    assert not tmp_file.exists()
    assert out_path.read_bytes()[:4] == b"GGUF"


def test_streaming_gguf_writer_finalize_cleans_tmp_on_error(tmp_path: Path) -> None:
    out_path = tmp_path / "fail_test.gguf"
    tmp_file = tmp_path / "fail_test.gguf.tmp"
    w = StreamingGGUFWriter(out_path, kvs=[])
    w.add_tensor("test.weight", (8,), GGML_TYPE_F32, np.arange(8, dtype=np.float32))
    with mock.patch("octaquanta.export_odce8_qwen4_gguf.os.replace", side_effect=OSError("simulated failure")):
        try:
            w.finalize()
            raised = False
        except OSError:
            raised = True
    assert raised
    assert not out_path.exists()
    assert not tmp_file.exists()
