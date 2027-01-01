"""
odc_hw_backend.py
=================
Universal Auto-Hardware Detection, Multi-Backend Runtime Kernel Compiler
(`hiprtc` for AMD ROCm, `nvrtc` for NVIDIA CUDA, `pytorch_fallback` for
Intel XPU / Apple MPS / CPU / legacy GPUs), and Atomic Self-Healing
Persistent Kernel Cache.

Designed for zero-config public deployment across any GPU generation:
  - Auto-detects vendor, device, exact arch (`gfx1201`, `sm_89`, `sm_61`, `xpu`, `mps`, `cpu`).
  - Auto-discovers `hiprtc`/`amdhip64` or `nvrtc`/`cuda` libraries without hardcoded version numbers.
  - Persistent disk cache (`~/.cache/odc_e8_kernels`, or `$ODC_KERNEL_CACHE_DIR`).
  - Atomic writes + `cache_index.json` + automatic invalidation & rebuild on corrupt/stale cache.
  - Clean `pytorch_fallback` signal so very old GPUs / Intel / MPS / CPU run without crashing.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import hashlib
import json
import os
import platform
import site
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch


@dataclass
class HardwareProfile:
    vendor: str            # "amd_rocm" | "nvidia_cuda" | "intel_xpu" | "apple_mps" | "cpu"
    device_str: str        # "cuda:0" | "xpu:0" | "mps" | "cpu"
    device_name: str
    arch: str              # e.g. "gfx1201", "sm_89", "sm_61", "xpu", "mps", "x86_64"
    runtime_version: str   # e.g. "rocm7.1", "cuda12.4", "xpu", "mps", "cpu"
    compute_dtype_str: str # "bfloat16" | "float16" | "float32"
    vram_total_mib: float
    supports_graphs: bool
    cc_major: int = 0
    cc_minor: int = 0

    @property
    def compute_dtype(self) -> torch.dtype:
        if self.compute_dtype_str == "bfloat16":
            return torch.bfloat16
        if self.compute_dtype_str == "float16":
            return torch.float16
        return torch.float32

    def to_dict(self) -> dict:
        return asdict(self)


def _safe_bf16_supported() -> bool:
    try:
        return bool(torch.cuda.is_bf16_supported())
    except Exception:
        return False


def detect_hardware(device_preference: str = "auto") -> HardwareProfile:
    """Auto-detect GPU vendor, exact architecture, runtime version, and safe compute dtype."""
    pref = (device_preference or "auto").strip().lower()

    if pref == "cpu":
        return HardwareProfile(
            vendor="cpu",
            device_str="cpu",
            device_name=platform.processor() or "CPU",
            arch=(platform.machine() or "cpu").lower(),
            runtime_version="cpu",
            compute_dtype_str="float32",
            vram_total_mib=0.0,
            supports_graphs=False,
        )

    # CUDA / ROCm device (explicit or auto)
    if (pref == "auto" or pref.startswith("cuda")) and torch.cuda.is_available():
        idx = 0
        if ":" in pref:
            try:
                idx = int(pref.split(":", 1)[1])
            except ValueError:
                idx = 0
        else:
            # Auto-pick highest-VRAM GPU (strict '>' keeps cuda:0 when identical dual GPUs are present)
            try:
                n_devs = int(torch.cuda.device_count())
            except Exception:
                n_devs = 1
            if n_devs > 1:
                best_mem = -1
                for i in range(n_devs):
                    try:
                        m = int(getattr(torch.cuda.get_device_properties(i), "total_memory", 0))
                    except Exception:
                        m = 0
                    if m > best_mem:
                        best_mem = m
                        idx = i
        props = torch.cuda.get_device_properties(idx)
        vram_mib = round(getattr(props, "total_memory", 0) / (1024 ** 2), 1)
        dev_name = getattr(props, "name", f"GPU-{idx}")
        hip_ver = getattr(torch.version, "hip", None)
        cuda_ver = getattr(torch.version, "cuda", None)

        if hip_ver:
            gcn = getattr(props, "gcnArchName", "gfx") or "gfx"
            arch = gcn.split(":")[0]
            if arch.startswith("gfx10") or arch == "gfx906":
                dtype_str = "float16"
            else:
                dtype_str = "bfloat16" if _safe_bf16_supported() else "float16"
            return HardwareProfile(
                vendor="amd_rocm",
                device_str=f"cuda:{idx}",
                device_name=dev_name,
                arch=arch,
                runtime_version=f"rocm{hip_ver}",
                compute_dtype_str=dtype_str,
                vram_total_mib=vram_mib,
                supports_graphs=True,
                cc_major=int(getattr(props, "major", 0)),
                cc_minor=int(getattr(props, "minor", 0)),
            )

        major = int(getattr(props, "major", 0))
        minor = int(getattr(props, "minor", 0))
        arch = f"sm_{major}{minor}"
        if major >= 8 and _safe_bf16_supported():
            dtype_str = "bfloat16"
        elif major >= 6:
            dtype_str = "float16"
        else:
            dtype_str = "float32"
        return HardwareProfile(
            vendor="nvidia_cuda",
            device_str=f"cuda:{idx}",
            device_name=dev_name,
            arch=arch,
            runtime_version=f"cuda{cuda_ver or 'unknown'}",
            compute_dtype_str=dtype_str,
            vram_total_mib=vram_mib,
            supports_graphs=(major >= 6),
            cc_major=major,
            cc_minor=minor,
        )

    # Intel XPU
    if (pref == "auto" or pref.startswith("xpu")) and hasattr(torch, "xpu") and torch.xpu.is_available():
        try:
            props = torch.xpu.get_device_properties(0)
            name = getattr(props, "name", "Intel XPU")
            vram = round(getattr(props, "total_memory", 0) / (1024 ** 2), 1)
        except Exception:
            name, vram = "Intel XPU", 0.0
        bf16_ok = False
        try:
            bf16_ok = bool(torch.xpu.is_bf16_supported())
        except Exception:
            bf16_ok = False
        return HardwareProfile(
            vendor="intel_xpu",
            device_str="xpu:0",
            device_name=name,
            arch="xpu",
            runtime_version="xpu",
            compute_dtype_str="bfloat16" if bf16_ok else "float16",
            vram_total_mib=vram,
            supports_graphs=False,
        )

    # Apple MPS
    if (pref == "auto" or pref == "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return HardwareProfile(
            vendor="apple_mps",
            device_str="mps",
            device_name="Apple Silicon GPU",
            arch="mps",
            runtime_version="mps",
            compute_dtype_str="float16",
            vram_total_mib=0.0,
            supports_graphs=False,
        )

    return HardwareProfile(
        vendor="cpu",
        device_str="cpu",
        device_name=platform.processor() or "CPU",
        arch=(platform.machine() or "cpu").lower(),
        runtime_version="cpu",
        compute_dtype_str="float32",
        vram_total_mib=0.0,
        supports_graphs=False,
    )


def apply_hardware_env(profile: HardwareProfile) -> None:
    """Apply safe vendor-specific performance defaults and dynamic host-RAM cap."""
    try:
        from .ram_guard import DEFAULT_MAX_RAM_GB, enforce_ram_cap, get_ram_usage_gb
        cap_gb = DEFAULT_MAX_RAM_GB
        sys_total_gb = float(get_ram_usage_gb().get("sys_total_gb", 0.0) or 0.0)
        if sys_total_gb > 0.0:
            cap_gb = min(DEFAULT_MAX_RAM_GB, max(8.0, round(sys_total_gb * 0.75, 1)))
        enforce_ram_cap(cap_gb)
    except Exception:
        pass
    if profile.vendor == "amd_rocm":
        if profile.arch.startswith("gfx11") or profile.arch.startswith("gfx12"):
            os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")
        if os.name == "nt":
            os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "garbage_collection_threshold:0.8,max_split_size_mb:128")
    elif profile.vendor == "nvidia_cuda":
        if profile.cc_major >= 8:
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
            except Exception:
                pass


def _first_match(
    dirs: Sequence[Path],
    patterns: Sequence[str],
    exclude_substrings: Sequence[str] = (),
) -> Optional[Path]:
    for d in dirs:
        if not d or not d.exists():
            continue
        for pat in patterns:
            matches = sorted(glob.glob(str(d / pat)), reverse=True)
            for m in matches:
                if exclude_substrings and any(ex in Path(m).name.lower() for ex in exclude_substrings):
                    continue
                return Path(m)
    return None


def find_hip_libraries() -> Optional[Tuple[Path, Path]]:
    """Dynamically locate `hiprtc` and `amdhip64` shared libraries (no hardcoded versions)."""
    py_root = Path(sys.executable).resolve().parent.parent
    search_dirs: List[Path] = [
        py_root / "Lib" / "site-packages" / "_rocm_sdk_core" / "bin",
        py_root / "lib" / "site-packages" / "_rocm_sdk_core" / "lib",
        Path(torch.__file__).resolve().parent / "lib",
    ]
    for env_k in ("ROCM_PATH", "HIP_PATH"):
        v = os.environ.get(env_k)
        if v:
            search_dirs.extend([Path(v) / "bin", Path(v) / "lib"])
    if os.name != "nt":
        search_dirs.extend([Path("/opt/rocm/lib"), Path("/opt/rocm/hip/lib"), Path("/usr/lib")])

    if os.name == "nt":
        hiprtc = _first_match(search_dirs, ("hiprtc*.dll",), exclude_substrings=("builtins",))
        hip = _first_match(search_dirs, ("amdhip64*.dll",))
    else:
        hiprtc = _first_match(search_dirs, ("libhiprtc.so*",), exclude_substrings=("builtins",))
        hip = _first_match(search_dirs, ("libamdhip64.so*",))
    if hiprtc and hip:
        return hiprtc, hip
    return None


def _select_nvrtc_target(dev_cc: int, supported_archs: Sequence[int], has_cubin: bool) -> Tuple[str, str]:
    """Choose CUBIN (exact match) or clamped forward-compatible PTX for NVRTC."""
    if supported_archs:
        uniq = sorted(set(int(a) for a in supported_archs))
        if has_cubin and dev_cc in uniq:
            return (f"--gpu-architecture=sm_{dev_cc}", "cubin")
        lower_or_eq = [a for a in uniq if a <= dev_cc]
        arch = max(lower_or_eq) if lower_or_eq else min(uniq)
        return (f"--gpu-architecture=compute_{arch}", "ptx")
    return (f"--gpu-architecture=compute_{dev_cc}", "ptx")


def find_cuda_libraries() -> Optional[Tuple[Path, Path]]:
    """Dynamically locate `nvrtc` (excluding `builtins`) and CUDA driver (`nvcuda`/`libcuda`)."""
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    search_dirs: List[Path] = [torch_lib]
    site_roots: List[Path] = [
        Path(torch.__file__).resolve().parent.parent,
        Path(sys.prefix) / "Lib" / "site-packages",
        Path(sys.prefix) / "lib" / "site-packages",
        Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages",
    ]
    for getter in (site.getsitepackages, site.getusersitepackages):
        try:
            res = getter()
        except (AttributeError, OSError):
            continue
        if isinstance(res, str):
            site_roots.append(Path(res))
        else:
            site_roots.extend(Path(p) for p in res)
    seen_roots = set()
    for sp in site_roots:
        sp_s = str(sp)
        if sp_s in seen_roots or not sp.exists():
            continue
        seen_roots.add(sp_s)
        for pkg in ("cuda_nvrtc", "cu13", "cu12"):
            search_dirs.extend([
                sp / "nvidia" / pkg / "bin",
                sp / "nvidia" / pkg / "lib",
            ])
    cuda_env = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if cuda_env:
        cpath = Path(cuda_env)
        search_dirs.extend([cpath / "bin" / "x64", cpath / "bin", cpath / "lib64", cpath / "lib"])
    if os.name == "nt":
        sys32 = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32"
        nvrtc = _first_match(search_dirs, ("nvrtc64_*.dll", "nvrtc*.dll"), exclude_substrings=("builtins",))
        drv = _first_match([sys32] + search_dirs, ("nvcuda.dll",))
    else:
        search_dirs.extend([
            Path("/usr/local/cuda/lib64"),
            Path("/usr/lib/x86_64-linux-gnu"),
            Path("/usr/lib/aarch64-linux-gnu"),
            Path("/usr/lib64"),
            Path("/usr/lib"),
        ])
        nvrtc = _first_match(search_dirs, ("libnvrtc.so*",), exclude_substrings=("builtins",))
        drv = _first_match(search_dirs, ("libcuda.so.1", "libcuda.so*"))
        if drv is None:
            found = ctypes.util.find_library("cuda")
            if found:
                drv = Path(found)
    if nvrtc and drv:
        return nvrtc, drv
    return None


def _sanitize_token(s: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in ("_", "-", ".")) else "_" for ch in str(s))


class KernelCacheManager:
    """Atomic, self-healing persistent disk cache for compiled GPU kernel binaries."""

    def __init__(self, cache_dir: Optional[Path] = None):
        env_dir = os.environ.get("ODC_KERNEL_CACHE_DIR")
        if cache_dir is not None:
            target = Path(cache_dir)
        elif env_dir:
            target = Path(env_dir)
        else:
            target = Path.home() / ".cache" / "odc_e8_kernels"
        try:
            target.mkdir(parents=True, exist_ok=True)
            probe = target / f".write_probe_{os.getpid()}"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            self.cache_dir = target
        except Exception:
            fallback = Path(__file__).resolve().parent / ".kernel_cache"
            fallback.mkdir(parents=True, exist_ok=True)
            self.cache_dir = fallback
        self.index_path = self.cache_dir / "cache_index.json"

    def cache_path(
        self,
        module_name: str,
        profile: HardwareProfile,
        backend: str,
        src_hash12: str,
        ext: str,
    ) -> Path:
        rt_clean = _sanitize_token(profile.runtime_version)
        arch_clean = _sanitize_token(profile.arch)
        fname = f"{module_name}_{profile.vendor}_{arch_clean}_{backend}_{rt_clean}_{src_hash12}.{ext}"
        return self.cache_dir / fname

    def read_cached(self, path: Path) -> Optional[bytes]:
        if not path.exists():
            return None
        try:
            data = path.read_bytes()
            return data if len(data) > 0 else None
        except Exception:
            return None

    def _load_index(self) -> dict:
        if not self.index_path.exists():
            return {}
        try:
            obj = json.loads(self.index_path.read_text(encoding="utf-8"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    def _save_index_atomic(self, idx: dict) -> None:
        tmp = self.index_path.with_suffix(f".json.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(idx, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(self.index_path))

    def write_cached_atomic(self, path: Path, data: bytes, meta: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
        tmp.write_bytes(data)
        os.replace(str(tmp), str(path))
        idx = self._load_index()
        idx[path.name] = {
            **meta,
            "size_bytes": len(data),
            "updated_unix": round(time.time(), 2),
        }
        self._save_index_atomic(idx)

    def invalidate(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass
        idx = self._load_index()
        if path.name in idx:
            idx.pop(path.name, None)
            try:
                self._save_index_atomic(idx)
            except Exception:
                pass

    def summary(self) -> dict:
        files = []
        for p in sorted(self.cache_dir.glob("*")):
            if p.is_file() and p.suffix in (".hsaco", ".ptx"):
                files.append({"name": p.name, "size_bytes": p.stat().st_size})
        return {"cache_dir": str(self.cache_dir), "num_binaries": len(files), "binaries": files}


class CompiledKernelModule:
    """
    Loads or compiles a C++ kernel source for the current hardware using:
      - `hiprtc`           (AMD ROCm -> `.hsaco`)
      - `nvrtc`            (NVIDIA CUDA -> `.ptx`)
      - `pytorch_fallback` (Intel XPU / Apple MPS / CPU / legacy GPUs / compiler unavailable)
    """

    def __init__(
        self,
        module_name: str,
        source: str,
        function_names: Sequence[str],
        profile: HardwareProfile,
        cache_dir: Optional[Path] = None,
        force_backend: Optional[str] = None,
    ):
        self.module_name = module_name
        self.profile = profile
        self.cache = KernelCacheManager(cache_dir)
        self.src_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
        self.backend = "pytorch_fallback"
        self.module = ctypes.c_void_p()
        self.funcs: Dict[str, ctypes.c_void_p] = {}
        self._function_names: Tuple[str, ...] = tuple(function_names)
        self._code_bytes: Optional[bytes] = None
        self._dev_modules: Dict[int, ctypes.c_void_p] = {}
        self._dev_funcs: Dict[int, Dict[str, ctypes.c_void_p]] = {}
        self._rtc = None
        self._drv = None
        self.cache_hit = False
        self.recovered_from_corrupt_cache = False
        self.compile_ms = 0.0
        self.load_ms = 0.0
        self.cached_file: Optional[Path] = None
        self.fallback_reason: Optional[str] = None

        req = (force_backend or "auto").strip().lower()
        if req == "pytorch_fallback":
            self.fallback_reason = "forced_pytorch_fallback"
            return

        if req in ("auto", "hiprtc") and profile.vendor == "amd_rocm":
            if self._init_hiprtc(source, function_names):
                return

        if req in ("auto", "nvrtc") and profile.vendor == "nvidia_cuda":
            if self._init_nvrtc(source, function_names):
                return

        if self.fallback_reason is None:
            self.fallback_reason = f"no_native_compiler_for_{profile.vendor}"

    def _compile_hiprtc(self, source: str) -> bytes:
        prog = ctypes.c_void_p()
        rc = self._rtc.hiprtcCreateProgram(
            ctypes.byref(prog), source.encode("utf-8"), f"{self.module_name}.hip".encode("utf-8"), 0, None, None
        )
        if rc != 0:
            raise RuntimeError(f"hiprtcCreateProgram failed: {rc}")
        opts = (ctypes.c_char_p * 2)(f"--offload-arch={self.profile.arch}".encode("utf-8"), b"-O3")
        rc = self._rtc.hiprtcCompileProgram(prog, 2, opts)
        if rc != 0:
            log_sz = ctypes.c_size_t()
            self._rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            buf = ctypes.create_string_buffer(max(1, log_sz.value))
            self._rtc.hiprtcGetProgramLog(prog, buf)
            self._rtc.hiprtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"hiprtcCompileProgram failed ({rc}):\n{buf.value.decode('utf-8', errors='replace')}")
        code_sz = ctypes.c_size_t()
        self._rtc.hiprtcGetCodeSize(prog, ctypes.byref(code_sz))
        code = ctypes.create_string_buffer(code_sz.value)
        self._rtc.hiprtcGetCode(prog, code)
        self._rtc.hiprtcDestroyProgram(ctypes.byref(prog))
        return code.raw

    def _load_hip_module(self, code_bytes: bytes, function_names: Sequence[str], dev_idx: Optional[int] = None) -> bool:
        if dev_idx is None:
            dev_idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
        with torch.cuda.device(dev_idx):
            _ = torch.empty(1, device=f"cuda:{dev_idx}")
            buf = ctypes.create_string_buffer(code_bytes, len(code_bytes))
            mod = ctypes.c_void_p()
            rc = self._drv.hipModuleLoadData(ctypes.byref(mod), buf)
            if rc != 0:
                return False
            funcs = {}
            for fn in function_names:
                f_ptr = ctypes.c_void_p()
                rc = self._drv.hipModuleGetFunction(ctypes.byref(f_ptr), mod, fn.encode("utf-8"))
                if rc != 0:
                    return False
                funcs[fn] = f_ptr
        self._dev_modules[dev_idx] = mod
        self._dev_funcs[dev_idx] = funcs
        if not self.funcs:
            self.module = mod
            self.funcs = funcs
        self._code_bytes = code_bytes
        self._code_fmt = "hsaco"
        return True

    def _init_hiprtc(self, source: str, function_names: Sequence[str]) -> bool:
        libs = find_hip_libraries()
        if libs is None:
            self.fallback_reason = "hiprtc_libraries_not_found"
            return False
        try:
            hiprtc_path, hip_path = libs
            self._rtc = ctypes.CDLL(str(hiprtc_path))
            self._drv = ctypes.CDLL(str(hip_path))
            # Ensure HIP context is initialized
            _ = torch.empty(1, device=self.profile.device_str)

            c_path = self.cache.cache_path(self.module_name, self.profile, "hiprtc", self.src_hash, "hsaco")
            self.cached_file = c_path
            cached = self.cache.read_cached(c_path)
            if cached is not None:
                t0 = time.perf_counter()
                if self._load_hip_module(cached, function_names):
                    self.load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.cache_hit = True
                    self.backend = "hiprtc"
                else:
                    self.cache.invalidate(c_path)
                    self.recovered_from_corrupt_cache = True
                    cached = None

            if cached is None:
                t0 = time.perf_counter()
                code_bytes = self._compile_hiprtc(source)
                self.compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                t1 = time.perf_counter()
                if not self._load_hip_module(code_bytes, function_names):
                    raise RuntimeError("hipModuleLoadData failed on freshly compiled binary")
                self.load_ms = round((time.perf_counter() - t1) * 1000.0, 2)
                self.cache.write_cached_atomic(
                    c_path,
                    code_bytes,
                    {
                        "module": self.module_name,
                        "backend": "hiprtc",
                        "vendor": self.profile.vendor,
                        "arch": self.profile.arch,
                        "runtime": self.profile.runtime_version,
                        "src_hash": self.src_hash,
                    },
                )
                self.backend = "hiprtc"

            self._drv.hipModuleLaunchKernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
            ]
            self._drv.hipModuleLaunchKernel.restype = ctypes.c_int
            return True
        except Exception as exc:
            self.fallback_reason = f"hiprtc_error: {exc}"
            return False

    def _configure_nvrtc_ctypes(self) -> None:
        self._rtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._rtc.nvrtcCreateProgram.restype = ctypes.c_int
        self._rtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        self._rtc.nvrtcCompileProgram.restype = ctypes.c_int
        self._rtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self._rtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
        self._rtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._rtc.nvrtcGetProgramLog.restype = ctypes.c_int
        self._rtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self._rtc.nvrtcGetPTXSize.restype = ctypes.c_int
        self._rtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._rtc.nvrtcGetPTX.restype = ctypes.c_int
        self._rtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._rtc.nvrtcDestroyProgram.restype = ctypes.c_int
        if hasattr(self._rtc, "nvrtcGetCUBINSize") and hasattr(self._rtc, "nvrtcGetCUBIN"):
            self._rtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            self._rtc.nvrtcGetCUBINSize.restype = ctypes.c_int
            self._rtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self._rtc.nvrtcGetCUBIN.restype = ctypes.c_int
        self._drv.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self._drv.cuModuleLoadData.restype = ctypes.c_int
        self._drv.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self._drv.cuModuleGetFunction.restype = ctypes.c_int

    def _query_nvrtc_supported_archs(self) -> List[int]:
        if not (hasattr(self._rtc, "nvrtcGetNumSupportedArchs") and hasattr(self._rtc, "nvrtcGetSupportedArchs")):
            return []
        self._rtc.nvrtcGetNumSupportedArchs.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self._rtc.nvrtcGetNumSupportedArchs.restype = ctypes.c_int
        self._rtc.nvrtcGetSupportedArchs.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self._rtc.nvrtcGetSupportedArchs.restype = ctypes.c_int
        n = ctypes.c_int(0)
        if self._rtc.nvrtcGetNumSupportedArchs(ctypes.byref(n)) != 0 or n.value <= 0:
            return []
        arr = (ctypes.c_int * n.value)()
        if self._rtc.nvrtcGetSupportedArchs(arr) != 0:
            return []
        return [int(arr[i]) for i in range(n.value)]

    def _compile_nvrtc(self, source: str, dev_cc: Optional[int] = None) -> Tuple[bytes, str]:
        if dev_cc is None:
            dev_cc = int(f"{self.profile.cc_major}{self.profile.cc_minor}")
        has_cubin = hasattr(self._rtc, "nvrtcGetCUBINSize") and hasattr(self._rtc, "nvrtcGetCUBIN")
        supported = self._query_nvrtc_supported_archs()
        arch_opt, fmt = _select_nvrtc_target(dev_cc, supported, has_cubin)

        prog = ctypes.c_void_p()
        rc = self._rtc.nvrtcCreateProgram(
            ctypes.byref(prog), source.encode("utf-8"), f"{self.module_name}.cu".encode("utf-8"), 0, None, None
        )
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
        opts = (ctypes.c_char_p * 1)(arch_opt.encode("utf-8"))
        rc = self._rtc.nvrtcCompileProgram(prog, 1, opts)
        if rc != 0:
            log_sz = ctypes.c_size_t()
            self._rtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            buf = ctypes.create_string_buffer(max(1, log_sz.value))
            self._rtc.nvrtcGetProgramLog(prog, buf)
            self._rtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"nvrtcCompileProgram failed ({rc}):\n{buf.value.decode('utf-8', errors='replace')}")
        if fmt == "cubin":
            sz = ctypes.c_size_t()
            rc_sz = self._rtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
            if rc_sz != 0 or sz.value == 0:
                self._rtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"nvrtcGetCUBINSize failed: {rc_sz}")
            out_buf = ctypes.create_string_buffer(sz.value)
            rc_get = self._rtc.nvrtcGetCUBIN(prog, out_buf)
            if rc_get != 0:
                self._rtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"nvrtcGetCUBIN failed: {rc_get}")
        else:
            sz = ctypes.c_size_t()
            rc_sz = self._rtc.nvrtcGetPTXSize(prog, ctypes.byref(sz))
            if rc_sz != 0 or sz.value == 0:
                self._rtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"nvrtcGetPTXSize failed: {rc_sz}")
            out_buf = ctypes.create_string_buffer(sz.value)
            rc_get = self._rtc.nvrtcGetPTX(prog, out_buf)
            if rc_get != 0:
                self._rtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"nvrtcGetPTX failed: {rc_get}")
        self._rtc.nvrtcDestroyProgram(ctypes.byref(prog))
        return out_buf.raw, fmt

    def _default_profile_dev_idx(self) -> int:
        if self.profile.device_str.startswith("cuda:"):
            try:
                return int(self.profile.device_str.split(":", 1)[1])
            except ValueError:
                pass
        return int(torch.cuda.current_device()) if torch.cuda.is_available() else 0

    def _load_cuda_module(
        self, code_bytes: bytes, function_names: Sequence[str], dev_idx: Optional[int] = None, fmt: str = "ptx"
    ) -> bool:
        if dev_idx is None:
            dev_idx = self._default_profile_dev_idx()
        with torch.cuda.device(dev_idx):
            _ = torch.empty(1, device=f"cuda:{dev_idx}")
            payload = code_bytes
            if fmt == "ptx" and not payload.endswith(b"\x00"):
                payload = payload + b"\x00"
            buf = ctypes.create_string_buffer(payload, len(payload))
            mod = ctypes.c_void_p()
            rc = self._drv.cuModuleLoadData(ctypes.byref(mod), buf)
            if rc != 0:
                return False
            funcs = {}
            for fn in function_names:
                f_ptr = ctypes.c_void_p()
                rc = self._drv.cuModuleGetFunction(ctypes.byref(f_ptr), mod, fn.encode("utf-8"))
                if rc != 0:
                    return False
                funcs[fn] = f_ptr
        self._dev_modules[dev_idx] = mod
        self._dev_funcs[dev_idx] = funcs
        if not self.funcs:
            self.module = mod
            self.funcs = funcs
        self._code_bytes = code_bytes
        self._code_fmt = fmt
        return True

    def _init_nvrtc(self, source: str, function_names: Sequence[str]) -> bool:
        libs = find_cuda_libraries()
        if libs is None:
            self.fallback_reason = "nvrtc_libraries_not_found"
            warnings.warn(
                f"[OctaQuanta] {self.module_name}: falling back to PyTorch ({self.fallback_reason})",
                RuntimeWarning,
                stacklevel=2,
            )
            return False
        try:
            nvrtc_path, drv_path = libs
            self._dll_dir_handles = getattr(self, "_dll_dir_handles", [])
            if os.name == "nt" and hasattr(os, "add_dll_directory"):
                self._dll_dir_handles.append(os.add_dll_directory(str(nvrtc_path.parent)))
            elif os.name != "nt":
                for bpath in sorted(nvrtc_path.parent.glob("libnvrtc-builtins.so*")):
                    try:
                        ctypes.CDLL(str(bpath), mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass
            self._rtc = ctypes.CDLL(str(nvrtc_path))
            self._drv = ctypes.CDLL(str(drv_path))
            self._configure_nvrtc_ctypes()
            _ = torch.empty(1, device=self.profile.device_str)

            self._source = source
            self._code_cc = int(f"{self.profile.cc_major}{self.profile.cc_minor}")
            dev_cc = self._code_cc
            has_cubin = hasattr(self._rtc, "nvrtcGetCUBINSize") and hasattr(self._rtc, "nvrtcGetCUBIN")
            _, pref_fmt = _select_nvrtc_target(dev_cc, self._query_nvrtc_supported_archs(), has_cubin)
            c_path = self.cache.cache_path(self.module_name, self.profile, "nvrtc", self.src_hash, pref_fmt)
            self.cached_file = c_path
            cached = self.cache.read_cached(c_path)
            if cached is not None:
                t0 = time.perf_counter()
                if self._load_cuda_module(cached, function_names, fmt=pref_fmt):
                    self.load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.cache_hit = True
                    self.backend = "nvrtc"
                else:
                    self.cache.invalidate(c_path)
                    self.recovered_from_corrupt_cache = True
                    cached = None

            if cached is None:
                t0 = time.perf_counter()
                code_bytes, actual_fmt = self._compile_nvrtc(source)
                self.compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                c_path = self.cache.cache_path(self.module_name, self.profile, "nvrtc", self.src_hash, actual_fmt)
                self.cached_file = c_path
                t1 = time.perf_counter()
                if not self._load_cuda_module(code_bytes, function_names, fmt=actual_fmt):
                    raise RuntimeError(f"cuModuleLoadData failed on freshly compiled {actual_fmt.upper()}")
                self.load_ms = round((time.perf_counter() - t1) * 1000.0, 2)
                self.cache.write_cached_atomic(
                    c_path,
                    code_bytes,
                    {
                        "module": self.module_name,
                        "backend": "nvrtc",
                        "format": actual_fmt,
                        "vendor": self.profile.vendor,
                        "arch": self.profile.arch,
                        "runtime": self.profile.runtime_version,
                        "src_hash": self.src_hash,
                    },
                )
                self.backend = "nvrtc"

            self._drv.cuLaunchKernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
            ]
            self._drv.cuLaunchKernel.restype = ctypes.c_int
            return True
        except Exception as exc:
            self.fallback_reason = f"nvrtc_error: {exc}"
            warnings.warn(
                f"[OctaQuanta] {self.module_name}: falling back to PyTorch ({self.fallback_reason})",
                RuntimeWarning,
                stacklevel=2,
            )
            return False

    def _ensure_device_loaded(self, dev_idx: int) -> Dict[str, ctypes.c_void_p]:
        funcs = self._dev_funcs.get(dev_idx)
        if funcs is not None:
            return funcs
        assert self._code_bytes is not None, f"{self.module_name}: missing compiled code bytes for cuda:{dev_idx}"
        if self.backend == "hiprtc":
            ok = self._load_hip_module(self._code_bytes, self._function_names, dev_idx=dev_idx)
        elif self.backend == "nvrtc":
            fmt = getattr(self, "_code_fmt", "ptx")
            code_bytes = self._code_bytes
            src = getattr(self, "_source", None)
            base_cc = getattr(self, "_code_cc", None)
            if fmt == "cubin" and src is not None and base_cc is not None and torch.cuda.is_available():
                cap = torch.cuda.get_device_capability(dev_idx)
                dev_cc = int(f"{cap[0]}{cap[1]}")
                if dev_cc != base_cc:
                    code_bytes, fmt = self._compile_nvrtc(src, dev_cc=dev_cc)
            ok = self._load_cuda_module(
                code_bytes,
                self._function_names,
                dev_idx=dev_idx,
                fmt=fmt,
            )
        else:
            ok = False
        assert ok, f"{self.module_name}: failed to load module on cuda:{dev_idx}"
        return self._dev_funcs[dev_idx]

    def launch(
        self,
        fn_name: str,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        params,
        device_index: Optional[int] = None,
    ) -> None:
        dev_idx = int(torch.cuda.current_device()) if device_index is None else int(device_index)
        funcs = self._ensure_device_loaded(dev_idx)
        with torch.cuda.device(dev_idx):
            stream = ctypes.c_void_p(torch.cuda.current_stream(dev_idx).cuda_stream)
            if self.backend == "hiprtc":
                rc = self._drv.hipModuleLaunchKernel(
                    funcs[fn_name],
                    grid[0], grid[1], grid[2],
                    block[0], block[1], block[2],
                    0, stream, params, None,
                )
                assert rc == 0, f"{fn_name} (hiprtc, cuda:{dev_idx}) launch failed: {rc}"
            elif self.backend == "nvrtc":
                rc = self._drv.cuLaunchKernel(
                    funcs[fn_name],
                    grid[0], grid[1], grid[2],
                    block[0], block[1], block[2],
                    0, stream, params, None,
                )
                assert rc == 0, f"{fn_name} (nvrtc, cuda:{dev_idx}) launch failed: {rc}"
            else:
                raise RuntimeError(
                    f"Cannot launch native kernel {fn_name} on backend={self.backend} ({self.fallback_reason})"
                )

    @property
    def status(self) -> dict:
        return {
            "module_name": self.module_name,
            "backend": self.backend,
            "cache_hit": self.cache_hit,
            "recovered_from_corrupt_cache": self.recovered_from_corrupt_cache,
            "cache_path": str(self.cached_file) if self.cached_file else None,
            "cache_dir": str(self.cache.cache_dir),
            "compile_ms": self.compile_ms,
            "load_ms": self.load_ms,
            "fallback_reason": self.fallback_reason,
            "profile": self.profile.to_dict(),
        }
