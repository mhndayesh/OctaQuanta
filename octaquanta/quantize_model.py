"""Unified streaming 1-layer-at-a-time multi-architecture OctaQuanta (ODCE8) quantizer.

Produces BOTH:
  - GGUF v3 (`odce8.rht_block_size = 256`, GGML types `47/48/49/50`) runnable directly
    in `octaquanta-llama.cpp` on GPU & CPU from day 1.
  - `.strata v2` (`schema_version = 2`, 16 KiB aligned, SHA-256 verified) ready for
    `Strata-odce8` v2 runner.

Supports BF16/FP16/F32 and block-FP8 (`[128, 128]` with `*.weight_scale_inv`) sources.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")
import torch
import torch.nn.functional as F
from safetensors import safe_open

from .arch_adapters import (
    ArchAdapter,
    ProjSpec,
    _is_odce8_quantizable,
    compute_llama3_rope_freq_factors,
    detect_adapter,
)
from .calib_utils import build_diverse_calib_ids, compute_qep_target
from .e8p_hip import pack_e8p12_2bit_opt_hip
from .export_odce8_qwen4_gguf import (
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_ODCE8_E8P12,
    GGML_TYPE_ODCE8_QTIP25,
    GGML_TYPE_ODCE8_QTIP30,
    GGML_TYPE_ODCE8_S4K,
    GGML_TYPE_Q8_0,
    GGUF_TYPE_ARR,
    GGUF_TYPE_I8,
    GGUF_TYPE_U32,
    StreamingGGUFWriter,
    _gptq_u_from_h_inv,
    pack_q8_0,
    read_template_kvs,
)
from .odc_e8_runtime import (
    make_rht_signs_for_dim,
    rht_block_forward,
    rht_block_inverse,
    rotate_weight_block_rht,
)
from .odc_hw_backend import apply_hardware_env, detect_hardware
from .qtip_gpu_worker import pack_strata_sb_bytes
from .qtip_hip import pack_qtip_opt_hip
from .ram_guard import enforce_ram_cap
from .s4k_hip import pack_s4k_opt_hip
from .strata_v2_writer import StrataV2Writer, pack_s8k_strata

CODEC_META: dict[str, tuple[int, str, int]] = {
    "e8p12": (GGML_TYPE_ODCE8_E8P12, "E8P12", 70),
    "qtip25": (GGML_TYPE_ODCE8_QTIP25, "QTIP25", 86),
    "qtip30": (GGML_TYPE_ODCE8_QTIP30, "QTIP30", 102),
    "s4k": (GGML_TYPE_ODCE8_S4K, "S4_K", 134),
}

CODEC_STRATA_CODE: dict[str, int] = {
    "e8p12": 11,
    "qtip25": 12,
    "qtip30": 13,
    "s4k": 4,
}


def _make_linear_fn(w_ref: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    def _fn(x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, w_ref.to(device=x.device, dtype=x.dtype))

    return _fn


def _dequant_fp8_block(
    w: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
) -> torch.Tensor:
    sc = scale_inv.float()
    if sc.ndim == 0 or sc.numel() == 1:
        return w.float() * sc.reshape(())
    if sc.ndim == 1:
        if sc.shape[0] == w.shape[0]:
            return w.float() * sc[:, None]
        if sc.shape[0] == w.shape[1]:
            return w.float() * sc[None, :]
        raise ValueError(f"1D FP8 scale shape {tuple(sc.shape)} incompatible with weight shape {tuple(w.shape)}")
    if sc.ndim == 2:
        M, K = w.shape
        bs0, bs1 = int(block_size[0]), int(block_size[1])
        sc_full = sc.repeat_interleave(bs0, dim=0).repeat_interleave(bs1, dim=1)[:M, :K]
        if tuple(sc_full.shape) != (M, K):
            raise ValueError(
                f"FP8 scale shape {tuple(sc.shape)} with block_size={block_size} "
                f"expanded to {tuple(sc_full.shape)} != weight shape {(M, K)}"
            )
        return w.float() * sc_full
    raise ValueError(f"Unsupported FP8 scale ndim={sc.ndim} for weight shape {tuple(w.shape)}")


class StreamingSafetensorsReader:
    """Lazy shard-cached safetensors reader supporting single-file & sharded HF dirs."""

    def __init__(self, src_dir: Path, fp8_block_size: tuple[int, int] = (128, 128)) -> None:
        self.src_dir = Path(src_dir)
        self.fp8_block_size = fp8_block_size
        idx_path = self.src_dir / "model.safetensors.index.json"
        self.weight_map: dict[str, Path] = {}
        raw_map: dict[str, Path] = {}
        if idx_path.exists():
            wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            for k, fname in wm.items():
                raw_map[k] = self.src_dir / fname
        else:
            st_files = sorted(self.src_dir.glob("*.safetensors"))
            if not st_files:
                raise FileNotFoundError(f"No .safetensors files found in {self.src_dir}")
            for sf in st_files:
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        raw_map[k] = sf
        self.weight_map = dict(raw_map)
        self._alias_map: dict[str, str] = {}
        # Alias multimodal prefixes (e.g. Muse Glimmer `model.language_model.*`, Gemma 3 `language_model.model.*`)
        for k, sf in raw_map.items():
            alias = None
            if k.startswith("model.language_model."):
                alias = "model." + k[len("model.language_model."):]
            elif k.startswith("language_model."):
                alias = k[len("language_model."):]
            if alias is not None and alias not in self.weight_map:
                self.weight_map[alias] = sf
                self._alias_map[alias] = k
        self._handles: dict[Path, Any] = {}

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def _handle(self, path: Path):
        h = self._handles.get(path)
        if h is None:
            # Keep at most one live full-file shard mapping at a time (RLIMIT_AS safe).
            self._handles.clear()
            h = safe_open(str(path), framework="pt", device="cpu")
            self._handles[path] = h
        return h

    def close(self) -> None:
        self._handles.clear()

    def get_tensor(self, key: str, dequant_fp8: bool = True) -> torch.Tensor:
        if key not in self.weight_map:
            raise KeyError(f"Tensor not found in {self.src_dir}: {key}")
        raw_key = self._alias_map.get(key, key)
        w = self._handle(self.weight_map[key]).get_tensor(raw_key).clone()
        if dequant_fp8 and w.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            sc_key = f"{key}_scale_inv"
            raw_sc_key = f"{raw_key}_scale_inv"
            if sc_key in self.weight_map:
                sc = self._handle(self.weight_map[sc_key]).get_tensor(self._alias_map.get(sc_key, sc_key)).clone()
            elif raw_sc_key in self.weight_map:
                sc = self._handle(self.weight_map[raw_sc_key]).get_tensor(raw_sc_key).clone()
            else:
                raise KeyError(
                    f"FP8 weight {key!r} is missing required scale tensor {sc_key!r} "
                    f"(refusing to return unscaled raw FP8 values)"
                )
            return _dequant_fp8_block(w, sc, self.fp8_block_size)
        return w

    def load_layer_weights(self, layer_idx: int) -> dict[str, torch.Tensor]:
        prefix = f"model.layers.{layer_idx}."
        keys = [k for k in self.weight_map if k.startswith(prefix) and not k.endswith("_scale_inv")]
        by_shard: dict[Path, list[str]] = {}
        for k in keys:
            by_shard.setdefault(self.weight_map[k], []).append(k)
        out: dict[str, torch.Tensor] = {}
        for shard_path, shard_keys in by_shard.items():
            f = self._handle(shard_path)
            for k in shard_keys:
                raw_key = self._alias_map.get(k, k)
                w = f.get_tensor(raw_key).clone()
                if w.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
                    sc_key = f"{k}_scale_inv"
                    raw_sc_key = f"{raw_key}_scale_inv"
                    if sc_key in self.weight_map and self.weight_map[sc_key] == shard_path:
                        sc = f.get_tensor(self._alias_map.get(sc_key, sc_key)).clone()
                    elif sc_key in self.weight_map:
                        sc = self._handle(self.weight_map[sc_key]).get_tensor(self._alias_map.get(sc_key, sc_key)).clone()
                        f = self._handle(shard_path)
                    elif raw_sc_key in self.weight_map and self.weight_map[raw_sc_key] == shard_path:
                        sc = f.get_tensor(raw_sc_key).clone()
                    elif raw_sc_key in self.weight_map:
                        sc = self._handle(self.weight_map[raw_sc_key]).get_tensor(raw_sc_key).clone()
                        f = self._handle(shard_path)
                    else:
                        raise KeyError(
                            f"FP8 weight {k!r} is missing required scale tensor {sc_key!r} "
                            f"(refusing to return unscaled raw FP8 values)"
                        )
                    out[k] = _dequant_fp8_block(w, sc, self.fp8_block_size)
                else:
                    out[k] = w
        return out


def _find_llama_cpp_dir(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit if (explicit / "convert_hf_to_gguf.py").exists() else None
    env_dir = os.environ.get("OCTAQUANTA_LLAMA_DIR", "").strip()
    if env_dir:
        cand = Path(env_dir)
        if (cand / "convert_hf_to_gguf.py").exists():
            return cand
    here = Path(__file__).resolve().parent.parent.parent
    for cand in (here / "octaquanta-llama.cpp", here / "third_party" / "llama.cpp"):
        if (cand / "convert_hf_to_gguf.py").exists():
            return cand
    return None


def _get_template_kvs(
    src_dir: Path,
    src_gguf: Path | None,
    llama_dir: Path | None,
) -> list[tuple[str, int, Any]]:
    if src_gguf is not None:
        return read_template_kvs(src_gguf)
    ll = _find_llama_cpp_dir(llama_dir)
    if ll is None:
        raise FileNotFoundError(
            "Cannot locate convert_hf_to_gguf.py; pass --src-gguf or --llama-dir."
        )
    with tempfile.TemporaryDirectory() as td:
        tmp_vocab = Path(td) / "vocab.gguf"
        proc = subprocess.run(
            [sys.executable, str(ll / "convert_hf_to_gguf.py"), "--vocab-only", str(src_dir), "--outfile", str(tmp_vocab)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if proc.returncode != 0 or not tmp_vocab.exists():
            raise RuntimeError(
                f"convert_hf_to_gguf.py --vocab-only failed (rc={proc.returncode}):\n"
                f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
            )
        return read_template_kvs(tmp_vocab)


def _pack_raw_tensor_gguf(w_f32: np.ndarray, embed_type: str) -> tuple[np.ndarray, int]:
    if w_f32.ndim == 2 and (w_f32.shape[1] % 256) == 0 and embed_type in ("q4_k", "q6_k"):
        from .kquant_pack import (
            GGML_TYPE_Q4_K,
            GGML_TYPE_Q6_K,
            pack_q4_k_np,
            pack_q6_k_np,
        )
        if embed_type == "q4_k":
            return pack_q4_k_np(w_f32), GGML_TYPE_Q4_K
        return pack_q6_k_np(w_f32), GGML_TYPE_Q6_K
    if w_f32.ndim == 2 and embed_type in ("q8_0", "q6_k", "q4_k") and (w_f32.shape[1] % 32) == 0:
        return pack_q8_0(w_f32), GGML_TYPE_Q8_0
    return np.ascontiguousarray(w_f32, dtype=np.float16), GGML_TYPE_F16


def _pack_raw_tensor_strata(w: torch.Tensor, fmt_pref: str = "S8_K") -> tuple[bytes, str]:
    wf = w.detach().float()
    if wf.ndim == 2 and fmt_pref == "S8_K" and (wf.shape[1] % 256) == 0:
        return pack_s8k_strata(wf), "S8_K"
    return np.ascontiguousarray(wf.cpu().numpy(), dtype=np.float16).tobytes(), "F16"


def _compute_hessian(x_2d: torch.Tensor, device: torch.device) -> torch.Tensor:
    xf = x_2d.to(device=device, dtype=torch.float32)
    n = max(1, xf.shape[0])
    H = (xf.T @ xf) / float(n)
    H = 0.5 * (H + H.T)
    return H


@torch.no_grad()
def _quantize_linear_tier2(
    W_f32: torch.Tensor,
    H_f32: torch.Tensor,
    codec: str,
    s_in: torch.Tensor,
    s_out: torch.Tensor,
    *,
    cd_sweeps: int,
    alt_rounds: int,
    damp_rel: float,
    device: torch.device,
    low_vram: bool = False,
) -> tuple[bytes, torch.Tensor, float]:
    """Quantize a single 2D matrix with Block-256 RHT + Tier 2 codec.

    Returns `(raw_sb_bytes, W_q_unrotated_f32, w_rel)`.
    """
    s_in_d = s_in.to(device=device)
    s_out_d = s_out.to(device=device)

    big_h = W_f32.shape[1] >= 12288 and device.type == "cuda"
    low_vram_h = big_h and low_vram
    if low_vram_h:
        H_in = rht_block_forward(H_f32.float(), s_in.cpu(), 256)
        H_rot = rht_block_forward(H_in.T.contiguous(), s_in.cpu(), 256).T.contiguous()
        del H_in
        Hs, U_cpu = _gptq_u_from_h_inv(H_rot, damp_rel=damp_rel, release_input=False)
        del H_rot
        U = U_cpu.to(device=device, dtype=torch.float32)
        del U_cpu
    else:
        Hd = H_f32.to(device=device, dtype=torch.float32)
        H_in = rht_block_forward(Hd, s_in_d, 256)
        del Hd
        H_rot = rht_block_forward(H_in.T.contiguous(), s_in_d, 256).T.contiguous()
        del H_in
        Hs, U = _gptq_u_from_h_inv(H_rot, damp_rel=damp_rel, release_input=big_h)
        del H_rot
        if big_h:
            Hs = Hs.cpu()
            torch.cuda.empty_cache()

    Wd = W_f32.to(device=device, dtype=torch.float32)
    W_rot = rotate_weight_block_rht(Wd, s_in_d, s_out_d, 256)
    del Wd

    if codec == "e8p12":
        Q_rot, pk, eff = pack_e8p12_2bit_opt_hip(
            W_rot, U, Hs, group_size=64, cd_sweeps=cd_sweeps, scale_format="strata_u8", alt_rounds=alt_rounds, release_u=big_h
        )
    elif codec == "qtip25":
        Q_rot, pk, eff = pack_qtip_opt_hip(
            W_rot, U, Hs, bits=2.5, group_size=64, cd_sweeps=cd_sweeps, scale_format="strata_u8", alt_rounds=alt_rounds, release_u=big_h
        )
    elif codec == "qtip30":
        Q_rot, pk, eff = pack_qtip_opt_hip(
            W_rot, U, Hs, bits=3.0, group_size=64, cd_sweeps=cd_sweeps, scale_format="strata_u8", alt_rounds=alt_rounds, release_u=big_h
        )
    elif codec == "s4k":
        Q_rot, pk, eff = pack_s4k_opt_hip(
            W_rot, U, Hs, group_size=64, alt_rounds=alt_rounds
        )
    else:
        raise ValueError(f"Unsupported uniform codec: {codec!r}")

    del Hs, U, W_rot
    raw_bytes = pack_strata_sb_bytes(pk, eff, codec)
    W_q = rht_block_inverse(
        rht_block_inverse(Q_rot.float(), s_in_d, 256).T.contiguous(),
        s_out_d,
        256,
    ).T.contiguous()
    del Q_rot, pk, eff
    Wd_chk = W_f32.to(device=device, dtype=torch.float32)
    w_rel = float((Wd_chk - W_q).norm().item() / max(1e-12, Wd_chk.norm().item()))
    del Wd_chk
    if big_h:
        torch.cuda.empty_cache()
    return raw_bytes, W_q, w_rel


def _pick_codec_for_proj(codec_mode: str, proj: ProjSpec, layer_idx: int = 0, n_layers: int = 0) -> str:
    if codec_mode in CODEC_META:
        return codec_mode
    is_dn = proj.role in ("attn_o", "ffn_down") or (
        proj.role == "shared_exp" and proj.hf_name.endswith("down_proj.weight")
    )
    if codec_mode == "fast_mix":
        return "s4k" if is_dn else "e8p12"
    if codec_mode == "mix_e8p12_qtip30":
        return "qtip30" if is_dn else "e8p12"
    if codec_mode == "qtip_mix":
        is_edge = n_layers > 0 and (layer_idx < 4 or layer_idx >= n_layers - 4)
        if is_edge or is_dn or proj.role in ("attn_qkv", "attn_o"):
            return "qtip30"
        return "qtip25"
    raise ValueError(f"Unsupported codec mode: {codec_mode!r}")


def _pick_moe_codecs(codec_mode: str) -> tuple[str, str]:
    if codec_mode in CODEC_META:
        return codec_mode, codec_mode
    if codec_mode == "fast_mix":
        return "e8p12", "s4k"
    if codec_mode == "mix_e8p12_qtip30":
        return "e8p12", "qtip30"
    if codec_mode == "qtip_mix":
        return "qtip25", "qtip30"
    raise ValueError(f"Unsupported codec mode: {codec_mode!r}")


def _build_gguf_kvs(
    template_kvs: list[tuple[str, int, Any]],
    signs_by_dim: dict[int, torch.Tensor],
    codec: str,
) -> list[tuple[str, int, Any]]:
    skip = ("odce8.", "general.file_type", "general.quantization_version")
    kvs = [(k, t, v) for (k, t, v) in template_kvs if not any(k.startswith(s) for s in skip)]
    kvs.append(("general.quantization_version", GGUF_TYPE_U32, struct.pack("<I", 2)))
    kvs.append(("odce8.rht_block_size", GGUF_TYPE_U32, struct.pack("<I", 256)))
    codec_b = codec.encode("utf-8")
    kvs.append(("odce8.codec", 8, struct.pack("<Q", len(codec_b)) + codec_b))
    for dim in sorted(signs_by_dim.keys()):
        arr_bytes = signs_by_dim[dim].detach().cpu().numpy().astype(np.int8).tobytes()
        kvs.append((f"odce8.rht_signs.{dim}", GGUF_TYPE_ARR, (GGUF_TYPE_I8, dim, arr_bytes)))
    return kvs


def _load_calib_ids(src_dir: Path, n_seqs: int, seq_len: int) -> torch.Tensor:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(src_dir), trust_remote_code=False, local_files_only=True)  # nosec B615
    ids = build_diverse_calib_ids(tok, n_seqs=n_seqs, seq_len=seq_len)
    if isinstance(ids, torch.Tensor):
        return ids.long()
    return torch.tensor(ids, dtype=torch.long)


def quantize_model(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    src_dir = Path(args.src).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or f"{src_dir.name}_odce8_{args.codec}"

    enforce_ram_cap(args.ram_cap_gb)
    cpu_threads = int(getattr(args, "cpu_threads", 9))
    if cpu_threads > 0:
        torch.set_num_threads(cpu_threads)
        try:
            torch.set_num_interop_threads(min(4, cpu_threads))
        except RuntimeError:
            pass
    hw = detect_hardware(args.device)
    apply_hardware_env(hw)
    device = torch.device(hw.device_str if hw.vendor in ("amd_rocm", "nvidia_cuda") and torch.cuda.is_available() else "cpu")
    vram_cap_frac = float(getattr(args, "vram_cap_frac", 0.78))
    low_vram = device.type == "cuda" and 0.0 < vram_cap_frac <= 0.50
    if device.type == "cuda" and 0.0 < vram_cap_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(vram_cap_frac, device=device.index or 0)
    print(f"[OctaQuanta] src={src_dir.name} codec={args.codec} fmt={args.format} device={device} ({hw.vendor}/{hw.arch}) vram_cap={vram_cap_frac:.2f} ram_cap={args.ram_cap_gb:.1f}GB")

    config = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    adapter: ArchAdapter = detect_adapter(config)
    spec = adapter.spec
    moe_tag = f" E={spec.n_experts} top_k={spec.top_k} router={spec.router_type}" if spec.is_moe else ""
    print(
        f"[OctaQuanta] adapter={adapter.__class__.__name__} family={spec.family} layers={spec.n_layers} "
        f"H={spec.hidden_size} I={spec.intermediate_size} attn={spec.attn_type} norm={spec.norm_type} "
        f"ffn={spec.ffn_type}{moe_tag}"
    )

    qcfg = config.get("quantization_config") or {}
    wbs = qcfg.get("weight_block_size", [128, 128])
    fp8_bs = (int(wbs[0]), int(wbs[1])) if isinstance(wbs, (list, tuple)) and len(wbs) == 2 else (128, 128)
    reader = StreamingSafetensorsReader(src_dir, fp8_block_size=fp8_bs)
    try:
        # Collect unique RHT dimensions used by quantizable projections
        rht_dims = set()
        for il in range(spec.n_layers):
            for pr in adapter.layer_projections(il):
                if pr.quantizable:
                    rht_dims.add(pr.in_dim)
                    rht_dims.add(pr.out_dim)
        signs_cpu: dict[int, torch.Tensor] = {
            d: make_rht_signs_for_dim(d, torch.device("cpu")) for d in sorted(rht_dims)
        }
        print(f"[OctaQuanta] Block-256 RHT dims: {sorted(signs_cpu.keys()) or '(none - fallback only)'}")

        # Load calibration token IDs and compute initial hidden states from embed_tokens on CPU
        calib_ids = _load_calib_ids(src_dir, args.calib_seqs, args.calib_len)
        g_map = adapter.global_tensors()
        emb_w = reader.get_tensor(g_map["embed_tokens"], dequant_fp8=True).float()
        h_cur = torch.nn.functional.embedding(calib_ids, emb_w).to(torch.float32)
        if spec.embed_norm:
            h_cur = h_cur * torch.rsqrt(h_cur.pow(2).mean(dim=-1, keepdim=True) + spec.rms_norm_eps)
        if spec.embed_scale != 1.0:
            h_cur = h_cur * spec.embed_scale
        print(f"[OctaQuanta] calib={tuple(calib_ids.shape)} embed={tuple(emb_w.shape)} embed_scale={spec.embed_scale:.4f} embed_norm={spec.embed_norm}")

        # Initialize writers
        do_gguf = args.format in ("gguf", "both")
        do_strata = args.format in ("strata", "both")
        if spec.is_moe and do_strata and not _is_odce8_quantizable("moe_expert", spec.hidden_size, spec.moe_intermediate_size):
            raise ValueError(
                f"MoE model {spec.model_type!r} has non-256 expert dims "
                f"(H={spec.hidden_size}, moe_I={spec.moe_intermediate_size}); "
                f"`.strata v2` MoE requires dims divisible by 256. Use --format gguf for F16 fallback."
            )
        gguf_path = out_dir / f"{name}.gguf"
        strata_path = out_dir / f"{name}.strata"
        gguf_writer: StreamingGGUFWriter | None = None
        strata_writer: StrataV2Writer | None = None

        if do_gguf:
            tmpl_kvs = _get_template_kvs(src_dir, Path(args.src_gguf) if args.src_gguf else None, Path(args.llama_dir) if args.llama_dir else None)
            kvs = _build_gguf_kvs(tmpl_kvs, signs_cpu, args.codec)
            gguf_writer = StreamingGGUFWriter(gguf_path, kvs)

        if do_strata:
            strata_writer = StrataV2Writer(strata_path, spec.to_dict(), name, f"odce8-v2-{args.codec}")
            if spec.is_moe:
                n_moe_layers = max(0, spec.n_layers - spec.first_k_dense_replace)
                strata_writer.set_moe_geometry(n_moe_layers, spec.n_experts)
            for d, s_t in signs_cpu.items():
                strata_writer.add_trunk_tensor(
                    f"odce8.rht_signs.{d}", "I8", [d], s_t.cpu().numpy().astype(np.int8).tobytes()
                )
    except Exception:
        reader.close()
        raise

    try:
        # Global token embeddings
        if gguf_writer is not None:
            emb_arr, emb_t = _pack_raw_tensor_gguf(emb_w.numpy(), args.embed_type)
            gguf_writer.add_tensor("token_embd.weight", tuple(reversed(emb_w.shape)), emb_t, emb_arr)
        if strata_writer is not None:
            emb_raw, emb_fmt = _pack_raw_tensor_strata(emb_w, "S8_K")
            strata_writer.add_trunk_tensor(g_map["embed_tokens"], emb_fmt, list(emb_w.shape), emb_raw)
        del emb_w
        gc.collect()

        # Layer-by-layer closed-loop streaming quantization
        layer_reports: list[dict[str, Any]] = []
        for il in range(spec.n_layers):
            lt0 = time.time()
            layer_w = reader.load_layer_weights(il)
            # Stream Hessian accumulation directly on device to bound host/GPU memory on 8B+ models
            h_acc: dict[str, torch.Tensor] = {}
            n_acc: dict[str, int] = {}
            x_mlp_chunks: list[torch.Tensor] = []
            is_moe_layer = adapter.is_layer_moe(il)
            expert_h_acc: dict[str, Any] | None = {"x_chunks": {}, "a_chunks": {}, "n": {}} if is_moe_layer else None
            use_bf16_calib = device.type == "cuda" and max(spec.intermediate_size, spec.hidden_size) >= 12288 and not is_moe_layer
            chunk_bs = 4 if use_bf16_calib else (2 if max(spec.intermediate_size, spec.moe_intermediate_size) >= 12288 else max(1, min(8, h_cur.shape[0])))
            if use_bf16_calib:
                layer_w_gpu = {
                    k: (v.to(device=device, dtype=torch.bfloat16) if v.ndim >= 2 else v.to(device=device, dtype=torch.float32))
                    for k, v in layer_w.items()
                }
            else:
                layer_w_gpu = layer_w
            with torch.no_grad():
                for bi in range(0, h_cur.shape[0], chunk_bs):
                    hb = h_cur[bi : bi + chunk_bs].to(device=device, dtype=(torch.bfloat16 if use_bf16_calib else torch.float32))
                    _, h_in = adapter.forward_layer_calib(
                        il, hb, layer_w_gpu, quant_linears=None, expert_h_acc=expert_h_acc
                    )
                    for hk, xv in h_in.items():
                        xf = xv.to(device=device, dtype=torch.float32)
                        if hk not in h_acc:
                            h_acc[hk] = xf.T @ xf
                            n_acc[hk] = xf.shape[0]
                        else:
                            h_acc[hk].add_(xf.T @ xf)
                            n_acc[hk] += xf.shape[0]
                        if (not is_moe_layer) and args.qep_alpha > 0.0 and hk == "x_mlp":
                            x_mlp_chunks.append(xf.to(dtype=torch.bfloat16).cpu())
            del layer_w_gpu
            if use_bf16_calib:
                torch.cuda.empty_cache()
            H_map: dict[str, torch.Tensor] = {
                hk: (0.5 * (hm + hm.T) / float(max(1, n_acc[hk]))).cpu() for hk, hm in h_acc.items()
            }
            del h_acc, n_acc
            if device.type == "cuda":
                torch.cuda.empty_cache()

            quant_linears: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}
            quant_w_cpu: dict[str, torch.Tensor] = {}
            proj_stats: dict[str, float] = {}
            gate_hf = f"model.layers.{il}.mlp.gate_proj.weight"
            up_hf = f"model.layers.{il}.mlp.up_proj.weight"
            moe_done = False
            for pr in adapter.layer_projections(il):
                if pr.role == "router":
                    r_hf, exp_b_hf = adapter.moe_router_hf_names(il)
                    if r_hf in layer_w:
                        rw = layer_w[r_hf].float()
                        if gguf_writer is not None:
                            gguf_writer.add_tensor(pr.gguf_name, tuple(reversed(rw.shape)), GGML_TYPE_F32, rw.numpy().astype(np.float32))
                        if strata_writer is not None:
                            strata_writer.add_trunk_tensor(pr.strata_name, "F32", list(rw.shape), rw.numpy().astype(np.float32).tobytes())
                    if exp_b_hf and exp_b_hf in layer_w:
                        eb = layer_w[exp_b_hf].float()
                        if gguf_writer is not None:
                            gguf_writer.add_tensor(f"blk.{il}.exp_probs_b.bias", list(eb.shape), GGML_TYPE_F32, eb.numpy().astype(np.float32))
                        if strata_writer is not None:
                            strata_writer.add_trunk_tensor(exp_b_hf, "F32", list(eb.shape), eb.numpy().astype(np.float32).tobytes())
                    continue

                if pr.role == "moe_expert":
                    if moe_done:
                        continue
                    moe_done = True
                    c_gu, c_dn = _pick_moe_codecs(args.codec)
                    code_gu = CODEC_STRATA_CODE[c_gu]
                    code_dn = CODEC_STRATA_CODE[c_dn]
                    moe_q = _is_odce8_quantizable("moe_expert", spec.hidden_size, spec.moe_intermediate_size)
                    gg_g_chunks: list[bytes] = []
                    gg_u_chunks: list[bytes] = []
                    gg_d_chunks: list[bytes] = []
                    exp_rels: list[float] = []
                    h_eye_dn = torch.eye(spec.moe_intermediate_size, dtype=torch.float32)
                    xc_dict = expert_h_acc["x_chunks"] if expert_h_acc else {}
                    ac_dict = expert_h_acc["a_chunks"] if expert_h_acc else {}
                    n_dict = expert_h_acc["n"] if expert_h_acc else {}
                    keep_on_cpu = spec.n_experts > 16
                    for e in range(spec.n_experts):
                        eg_hf, eu_hf, ed_hf = adapter.moe_expert_hf_names(il, e)
                        Wg = layer_w[eg_hf].float()
                        Wu = layer_w[eu_hf].float()
                        Wd = layer_w[ed_hf].float()
                        if moe_q:
                            if e in xc_dict and n_dict.get(e, 0) > 0:
                                inv_ne = 1.0 / float(n_dict[e])
                                H_gu_acc = torch.zeros((spec.hidden_size, spec.hidden_size), device=device, dtype=torch.float32)
                                for xc_cpu in xc_dict.pop(e):
                                    xf = xc_cpu.to(device=device, dtype=torch.float32)
                                    H_gu_acc.add_(xf.T @ xf)
                                H_gu_e = (0.5 * (H_gu_acc + H_gu_acc.T) * inv_ne).cpu()
                                del H_gu_acc
                                H_dn_acc = torch.zeros((spec.moe_intermediate_size, spec.moe_intermediate_size), device=device, dtype=torch.float32)
                                for ac_cpu in ac_dict.pop(e):
                                    af = ac_cpu.to(device=device, dtype=torch.float32)
                                    H_dn_acc.add_(af.T @ af)
                                H_dn_e = (0.5 * (H_dn_acc + H_dn_acc.T) * inv_ne).cpu()
                                del H_dn_acc
                            else:
                                H_gu_e = H_map["x_mlp"]
                                H_dn_e = h_eye_dn
                            raw_g, Wg_q, rel_g = _quantize_linear_tier2(
                                Wg, H_gu_e, c_gu, signs_cpu[spec.hidden_size], signs_cpu[spec.moe_intermediate_size],
                                cd_sweeps=args.cd_sweeps, alt_rounds=args.alt_rounds, damp_rel=args.damp, device=device,
                            )
                            raw_u, Wu_q, rel_u = _quantize_linear_tier2(
                                Wu, H_gu_e, c_gu, signs_cpu[spec.hidden_size], signs_cpu[spec.moe_intermediate_size],
                                cd_sweeps=args.cd_sweeps, alt_rounds=args.alt_rounds, damp_rel=args.damp, device=device,
                            )
                            raw_d, Wd_q, rel_d = _quantize_linear_tier2(
                                Wd, H_dn_e, c_dn, signs_cpu[spec.moe_intermediate_size], signs_cpu[spec.hidden_size],
                                cd_sweeps=args.cd_sweeps, alt_rounds=args.alt_rounds, damp_rel=args.damp, device=device,
                            )
                            del H_gu_e, H_dn_e
                            if strata_writer is not None:
                                strata_writer.add_expert_slab(e, code_gu, code_dn, raw_g + raw_u, raw_d)
                            if gguf_writer is not None:
                                gg_g_chunks.append(raw_g)
                                gg_u_chunks.append(raw_u)
                                gg_d_chunks.append(raw_d)
                            exp_rels.extend([rel_g, rel_u, rel_d])
                            for ehf, wq in ((eg_hf, Wg_q), (eu_hf, Wu_q), (ed_hf, Wd_q)):
                                w_store = wq.to(torch.bfloat16).cpu() if keep_on_cpu else wq.to(device=device, dtype=torch.float32)
                                quant_linears[ehf] = _make_linear_fn(w_store)
                        else:
                            if gguf_writer is not None:
                                gg_g_chunks.append(np.ascontiguousarray(Wg.numpy(), dtype=np.float16).tobytes())
                                gg_u_chunks.append(np.ascontiguousarray(Wu.numpy(), dtype=np.float16).tobytes())
                                gg_d_chunks.append(np.ascontiguousarray(Wd.numpy(), dtype=np.float16).tobytes())
                    if gguf_writer is not None:
                        gg_t_gu = CODEC_META[c_gu][0] if moe_q else GGML_TYPE_F16
                        gg_t_dn = CODEC_META[c_dn][0] if moe_q else GGML_TYPE_F16
                        gguf_writer.add_tensor(f"blk.{il}.ffn_gate_exps.weight", (spec.hidden_size, spec.moe_intermediate_size, spec.n_experts), gg_t_gu, b"".join(gg_g_chunks))
                        gguf_writer.add_tensor(f"blk.{il}.ffn_up_exps.weight", (spec.hidden_size, spec.moe_intermediate_size, spec.n_experts), gg_t_gu, b"".join(gg_u_chunks))
                        gguf_writer.add_tensor(f"blk.{il}.ffn_down_exps.weight", (spec.moe_intermediate_size, spec.hidden_size, spec.n_experts), gg_t_dn, b"".join(gg_d_chunks))
                    if exp_rels:
                        proj_stats[f"blk.{il}.ffn_exps"] = round(float(np.mean(exp_rels)) * 100.0, 3)
                    del expert_h_acc, xc_dict, ac_dict, n_dict
                    expert_h_acc = None
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    continue

                if pr.hf_name not in layer_w:
                    continue
                W = layer_w[pr.hf_name].float()

                # DeepSeek MLA kv_b_proj: split into 3D (k_b, v_b) F16 for GGUF; keep high-precision S8_K/F16 in .strata v2
                if spec.attn_type == "mla" and pr.hf_name.endswith("kv_b_proj.weight"):
                    if strata_writer is not None:
                        raw_t, st_fmt = _pack_raw_tensor_strata(W, "S8_K")
                        strata_writer.add_trunk_tensor(pr.strata_name, st_fmt, list(W.shape), raw_t)
                    if gguf_writer is not None:
                        kv_b_3d = W.view(spec.n_heads, spec.qk_nope_head_dim + spec.v_head_dim, spec.kv_lora_rank)
                        k_b = kv_b_3d[:, : spec.qk_nope_head_dim, :].transpose(1, 2).contiguous()  # [nh, R, nope]
                        v_b = kv_b_3d[:, spec.qk_nope_head_dim :, :].contiguous()  # [nh, v_dim, R]
                        gguf_writer.add_tensor(
                            f"blk.{il}.attn_k_b.weight",
                            (spec.qk_nope_head_dim, spec.kv_lora_rank, spec.n_heads),
                            GGML_TYPE_F16,
                            np.ascontiguousarray(k_b.numpy(), dtype=np.float16),
                        )
                        gguf_writer.add_tensor(
                            f"blk.{il}.attn_v_b.weight",
                            (spec.kv_lora_rank, spec.v_head_dim, spec.n_heads),
                            GGML_TYPE_F16,
                            np.ascontiguousarray(v_b.numpy(), dtype=np.float16),
                        )
                    continue

                if pr.quantizable:
                    c_use = _pick_codec_for_proj(args.codec, pr, il, spec.n_layers)
                    gg_t, st_fmt, _ = CODEC_META[c_use]
                    W_for_quant = W
                    H_for_quant = H_map[pr.h_key]
                    used_qep = False

                    # Sequential gate/up -> down ridge-compensated QEP when enabled
                    if (
                        pr.role == "ffn_down"
                        and args.qep_alpha > 0.0
                        and x_mlp_chunks
                        and gate_hf in quant_linears
                        and up_hf in quant_linears
                        and gate_hf in layer_w
                        and up_hf in layer_w
                    ):
                        H_map.pop("x_dn", None)
                        qep_dtype = torch.bfloat16 if use_bf16_calib else torch.float32
                        W_gate_fp = layer_w[gate_hf].to(device=device, dtype=qep_dtype)
                        W_up_fp = layer_w[up_hf].to(device=device, dtype=qep_dtype)
                        W_gate_q_dev = quant_w_cpu[gate_hf].to(device=device, dtype=qep_dtype) if (use_bf16_calib and gate_hf in quant_w_cpu) else None
                        W_up_q_dev = quant_w_cpu[up_hf].to(device=device, dtype=qep_dtype) if (use_bf16_calib and up_hf in quant_w_cpu) else None
                        use_geglu = "geglu" in spec.ffn_type
                        H_q_dn: torch.Tensor | None = None
                        C_diff: torch.Tensor | None = None
                        n_qep = 0
                        with torch.no_grad():
                            for xc_cpu in x_mlp_chunks:
                                xc = xc_cpu.to(device=device, dtype=qep_dtype)
                                g_fp = F.linear(xc, W_gate_fp)
                                u_fp = F.linear(xc, W_up_fp)
                                g_q = F.linear(xc, W_gate_q_dev) if W_gate_q_dev is not None else quant_linears[gate_hf](xc)
                                u_q = F.linear(xc, W_up_q_dev) if W_up_q_dev is not None else quant_linears[up_hf](xc)
                                if use_geglu:
                                    a_fp = (F.gelu(g_fp, approximate="tanh") * u_fp).float()
                                    a_q = (F.gelu(g_q, approximate="tanh") * u_q).float()
                                else:
                                    a_fp = (F.silu(g_fp) * u_fp).float()
                                    a_q = (F.silu(g_q) * u_q).float()
                                diff = a_fp - a_q
                                if H_q_dn is None:
                                    H_q_dn = a_q.T @ a_q
                                    C_diff = diff.T @ a_q
                                else:
                                    H_q_dn.add_(a_q.T @ a_q)
                                    C_diff.add_(diff.T @ a_q)
                                n_qep += xc.shape[0]
                        del W_gate_fp, W_up_fp, W_gate_q_dev, W_up_q_dev
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        if H_q_dn is not None and C_diff is not None and n_qep > 0:
                            inv_n = 1.0 / float(n_qep)
                            H_q_dn.mul_(inv_n)
                            C_diff.mul_(inv_n)
                            H_for_quant = (0.5 * (H_q_dn + H_q_dn.T)).cpu()
                            qep_dev = torch.device("cpu") if (low_vram and W.shape[1] >= 12288) else device
                            W_for_quant = compute_qep_target(
                                W.to(device=qep_dev, dtype=torch.float32),
                                H_q_dn.to(device=qep_dev),
                                C_diff.to(device=qep_dev),
                                alpha_qep=args.qep_alpha,
                                damp_rel=0.05,
                                max_rel_shift=0.25,
                                release_inputs=(not low_vram and W.shape[1] >= 12288 and device.type == "cuda"),
                            ).cpu()
                            used_qep = True
                        del H_q_dn, C_diff
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                    # For interleaved-RoPE families (Llama/Mistral/SmolLM3/Mixtral), permute q/k rows before GGUF packing
                    W_gg = adapter.gguf_rope_permute(pr, W_for_quant)
                    if W_gg is not W_for_quant and gguf_writer is not None:
                        raw_sb_gg, W_q_gg, w_rel = _quantize_linear_tier2(
                            W_gg,
                            H_for_quant,
                            c_use,
                            signs_cpu[pr.in_dim],
                            signs_cpu[pr.out_dim],
                            cd_sweeps=args.cd_sweeps,
                            alt_rounds=args.alt_rounds,
                            damp_rel=args.damp,
                            device=device,
                        )
                        gguf_writer.add_tensor(pr.gguf_name, tuple(reversed(W_gg.shape)), gg_t, np.frombuffer(raw_sb_gg, dtype=np.uint8))
                        if strata_writer is not None:
                            raw_sb, W_q, _ = _quantize_linear_tier2(
                                W_for_quant,
                                H_for_quant,
                                c_use,
                                signs_cpu[pr.in_dim],
                                signs_cpu[pr.out_dim],
                                cd_sweeps=args.cd_sweeps,
                                alt_rounds=args.alt_rounds,
                                damp_rel=args.damp,
                                device=device,
                            )
                            strata_writer.add_trunk_tensor(pr.strata_name, st_fmt, list(W.shape), raw_sb)
                        else:
                            W_q = adapter.gguf_rope_unpermute(pr, W_q_gg)
                    else:
                        raw_sb, W_q, w_rel = _quantize_linear_tier2(
                            W_for_quant,
                            H_for_quant,
                            c_use,
                            signs_cpu[pr.in_dim],
                            signs_cpu[pr.out_dim],
                            cd_sweeps=args.cd_sweeps,
                            alt_rounds=args.alt_rounds,
                            damp_rel=args.damp,
                            device=device,
                            low_vram=low_vram,
                        )
                        if gguf_writer is not None:
                            gguf_writer.add_tensor(pr.gguf_name, tuple(reversed(W.shape)), gg_t, np.frombuffer(raw_sb, dtype=np.uint8))
                        if strata_writer is not None:
                            strata_writer.add_trunk_tensor(pr.strata_name, st_fmt, list(W.shape), raw_sb)
                    if used_qep:
                        w_rel = float((W - W_q.cpu()).norm().item() / max(1e-12, W.norm().item()))
                        del H_for_quant
                        gc.collect()
                    proj_stats[pr.gguf_name] = round(w_rel * 100.0, 3)
                    if max(spec.intermediate_size, spec.hidden_size) >= 12288:
                        W_q_store = W_q.to(dtype=torch.bfloat16).cpu()
                        quant_w_cpu[pr.hf_name] = W_q_store
                    else:
                        W_q_store = W_q.to(device=device, dtype=torch.float32)
                    del W_q
                    quant_linears[pr.hf_name] = _make_linear_fn(W_q_store)
                else:
                    if gguf_writer is not None:
                        W_gg = adapter.gguf_rope_permute(pr, W)
                        arr, gt = _pack_raw_tensor_gguf(W_gg.numpy(), args.embed_type)
                        gguf_writer.add_tensor(pr.gguf_name, tuple(reversed(W_gg.shape)), gt, arr)
                    if strata_writer is not None:
                        raw_t, st_fmt = _pack_raw_tensor_strata(W, "S8_K")
                        strata_writer.add_trunk_tensor(pr.strata_name, st_fmt, list(W.shape), raw_t)

                if pr.bias_hf_name and pr.bias_hf_name in layer_w:
                    b_f32 = layer_w[pr.bias_hf_name].float()
                    if gguf_writer is not None and pr.bias_gguf_name:
                        b_gg = adapter.gguf_rope_permute(pr, b_f32)
                        gguf_writer.add_tensor(pr.bias_gguf_name, list(b_gg.shape), GGML_TYPE_F32, b_gg.numpy().astype(np.float32))
                    if strata_writer is not None:
                        strata_writer.add_trunk_tensor(pr.bias_hf_name, "F32", list(b_f32.shape), b_f32.numpy().astype(np.float32).tobytes())

            del x_mlp_chunks

            # Norms (apply Gemma/Muse +1 transform only to GGUF; .strata v2 stores raw HF weights)
            for hf_n, gg_n in adapter.layer_norms(il).items():
                if hf_n not in layer_w:
                    continue
                nw = layer_w[hf_n].float()
                if gguf_writer is not None:
                    nw_g = adapter.gguf_norm_transform(nw, name=hf_n)
                    gguf_writer.add_tensor(gg_n, list(nw_g.shape), GGML_TYPE_F32, nw_g.numpy().astype(np.float32))
                if strata_writer is not None:
                    strata_writer.add_trunk_tensor(hf_n, "F32", list(nw.shape), nw.numpy().astype(np.float32).tobytes())

            # Synthesized norms (e.g. Muse Glimmer QK-norm with folded qk_scale_factor)
            for hf_n, (gg_n, synth_w) in adapter.synthesized_layer_norms(il).items():
                sw_f32 = synth_w.float().cpu()
                if gguf_writer is not None:
                    gguf_writer.add_tensor(gg_n, list(sw_f32.shape), GGML_TYPE_F32, sw_f32.numpy().astype(np.float32))
                if strata_writer is not None:
                    strata_writer.add_trunk_tensor(hf_n, "F32", list(sw_f32.shape), sw_f32.numpy().astype(np.float32).tobytes())

            # Closed-loop propagation to next layer using quantized weights
            if use_bf16_calib:
                layer_w_prop = {
                    k: (v.to(device=device, dtype=torch.bfloat16) if v.ndim >= 2 and k not in quant_w_cpu else v.to(device=device, dtype=torch.float32))
                    for k, v in layer_w.items()
                    if k not in quant_w_cpu
                }
                q_gpu_stage = {k: v.to(device=device, dtype=torch.bfloat16) for k, v in quant_w_cpu.items()}
                quant_linears_prop = {k: _make_linear_fn(w) for k, w in q_gpu_stage.items()}
            else:
                layer_w_prop = layer_w
                q_gpu_stage = {}
                quant_linears_prop = quant_linears
            h_next_chunks: list[torch.Tensor] = []
            with torch.no_grad():
                for bi in range(0, h_cur.shape[0], chunk_bs):
                    hb = h_cur[bi : bi + chunk_bs].to(device=device, dtype=(torch.bfloat16 if use_bf16_calib else torch.float32))
                    hn, _ = adapter.forward_layer_calib(il, hb, layer_w_prop, quant_linears=quant_linears_prop)
                    h_next_chunks.append(hn.to(dtype=torch.bfloat16).cpu() if use_bf16_calib else hn.cpu())
            h_cur = torch.cat(h_next_chunks, dim=0)
            del layer_w, H_map, quant_linears, quant_w_cpu, quant_linears_prop, q_gpu_stage, layer_w_prop
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            mean_rel = float(np.mean(list(proj_stats.values()))) if proj_stats else 0.0
            layer_reports.append({"layer": il, "mean_w_rel_pct": round(mean_rel, 3), "projs": proj_stats, "sec": round(time.time() - lt0, 2)})
            print(f"  L{il:02d}/{spec.n_layers - 1:02d}: mean_w_rel={mean_rel:.3f}% ({time.time() - lt0:.1f}s)")

        # Output norm
        out_norm = reader.get_tensor(g_map["output_norm"], dequant_fp8=True).float()
        if gguf_writer is not None:
            if spec.rope_scaling_type == "llama3":
                rdim = spec.rope_dim if spec.rope_dim > 0 else spec.head_dim
                rf = compute_llama3_rope_freq_factors(
                    rdim,
                    spec.rope_theta,
                    spec.rope_scaling_factor,
                    spec.rope_orig_max_pos,
                    spec.rope_low_freq_factor,
                    spec.rope_high_freq_factor,
                )
                gguf_writer.add_tensor("rope_freqs.weight", [rf.shape[0]], GGML_TYPE_F32, rf.numpy().astype(np.float32))
            on_g = adapter.gguf_norm_transform(out_norm, name="output_norm.weight")
            gguf_writer.add_tensor("output_norm.weight", list(on_g.shape), GGML_TYPE_F32, on_g.numpy().astype(np.float32))
        if strata_writer is not None:
            strata_writer.add_trunk_tensor(g_map["output_norm"], "F32", list(out_norm.shape), out_norm.numpy().astype(np.float32).tobytes())

        # Untied lm_head
        if not spec.tie_word_embeddings and reader.has(g_map["lm_head"]):
            lm_w = reader.get_tensor(g_map["lm_head"], dequant_fp8=True).float()
            if gguf_writer is not None:
                lm_type = getattr(args, "lm_head_type", "same")
                if lm_type == "same":
                    lm_type = args.embed_type
                arr, gt = _pack_raw_tensor_gguf(lm_w.numpy(), lm_type)
                gguf_writer.add_tensor("output.weight", tuple(reversed(lm_w.shape)), gt, arr)
            if strata_writer is not None:
                raw_t, st_fmt = _pack_raw_tensor_strata(lm_w, "S8_K")
                strata_writer.add_trunk_tensor(g_map["lm_head"], st_fmt, list(lm_w.shape), raw_t)
            del lm_w

        tok_json_p = src_dir / "tokenizer.json"
        tok_json = tok_json_p.read_text(encoding="utf-8") if tok_json_p.exists() else None
        tok_cfg_p = src_dir / "tokenizer_config.json"
        chat_tmpl = None
        if tok_cfg_p.exists():
            tcfg = json.loads(tok_cfg_p.read_text(encoding="utf-8"))
            chat_tmpl = tcfg.get("chat_template") if isinstance(tcfg.get("chat_template"), str) else None
        if not chat_tmpl and (src_dir / "chat_template.jinja").exists():
            chat_tmpl = (src_dir / "chat_template.jinja").read_text(encoding="utf-8")

        if gguf_writer is not None:
            gguf_writer.finalize()
            print(f"[OctaQuanta] WROTE GGUF:   {gguf_path} ({gguf_path.stat().st_size / 1e9:.3f} GB)")
        if strata_writer is not None:
            strata_writer.finalize(tokenizer_json=tok_json, chat_template=chat_tmpl)
            print(f"[OctaQuanta] WROTE STRATA: {strata_path} ({strata_path.stat().st_size / 1e9:.3f} GB)")
    except Exception:
        if gguf_writer is not None:
            gguf_writer.close()
        if strata_writer is not None:
            strata_writer.close_abort()
        raise
    finally:
        reader.close()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "name": name,
        "family": spec.family,
        "model_type": spec.model_type,
        "codec": args.codec,
        "qep_alpha": float(args.qep_alpha),
        "rht_block_size": 256,
        "rht_dims": sorted(signs_cpu.keys()),
        "elapsed_sec": round(time.time() - t0, 2),
        "mean_w_rel_pct": round(float(np.mean([r["mean_w_rel_pct"] for r in layer_reports])), 3) if layer_reports else 0.0,
        "gguf_bytes": gguf_path.stat().st_size if do_gguf and gguf_path.exists() else 0,
        "strata_bytes": strata_path.stat().st_size if do_strata and strata_path.exists() else 0,
        "layers": layer_reports,
    }
    rep_path = out_dir / f"{name}_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OctaQuanta] DONE in {report['elapsed_sec']:.1f}s | mean_w_rel={report['mean_w_rel_pct']:.3f}% | report={rep_path}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="OctaQuanta (ODCE8) universal multi-architecture quantizer")
    ap.add_argument("--src", required=True, help="Path to local Hugging Face model directory")
    ap.add_argument("--out-dir", required=True, help="Output directory for .gguf / .strata")
    ap.add_argument("--name", default=None, help="Output stem name")
    ap.add_argument("--codec", default="qtip25", choices=["e8p12", "qtip25", "qtip30", "s4k", "fast_mix", "mix_e8p12_qtip30", "qtip_mix"])
    ap.add_argument("--format", default="both", choices=["gguf", "strata", "both"])
    ap.add_argument("--embed-type", default="q4_k", choices=["q8_0", "q6_k", "q4_k", "f16"])
    ap.add_argument("--lm-head-type", default="same", choices=["same", "q8_0", "q6_k", "q4_k", "f16"])
    ap.add_argument("--calib-seqs", type=int, default=64)
    ap.add_argument("--calib-len", type=int, default=512)
    ap.add_argument("--cd-sweeps", type=int, default=2)
    ap.add_argument("--alt-rounds", type=int, default=2)
    ap.add_argument("--qep-alpha", type=float, default=0.75)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--src-gguf", default=None, help="Optional reference GGUF for metadata/tokenizer")
    ap.add_argument("--llama-dir", default=None, help="Path to octaquanta-llama.cpp for vocab-only metadata")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ram-cap-gb", type=float, default=20.0)
    ap.add_argument("--cpu-threads", type=int, default=9, help="Max PyTorch CPU threads per worker (0 leaves default)")
    ap.add_argument("--vram-cap-frac", type=float, default=0.78, help="PyTorch per-process VRAM fraction cap (0 disables)")
    args = ap.parse_args()
    quantize_model(args)


if __name__ == "__main__":
    main()
