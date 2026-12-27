from __future__ import annotations

import argparse
import ast
import json
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

SPEC_PROMPT = (
    "Explain in detail how a modern CPU branch predictor works, including "
    "branch history tables, two-level adaptive predictors, branch target buffers, "
    "and return address stacks. Be thorough and clear."
)

SHORT_1 = "What is 2+3? Answer with just the number."

SHORT_2 = (
    "A train travels 90 km in 1.5 hours. What is its average speed in km/h? "
    "Show the 1-line calculation and final number."
)

MEDIUM_LDS_CODE = (
    "You are writing a concise engineering note for GPU kernel developers. "
    "First, in 3-4 clear sentences, explain what GPU shared-memory (LDS) bank conflicts are and one practical way to avoid them. "
    "Second, write a clean Python function `binary_search(nums: list[int], target: int) -> int` in a ```python code block "
    "that returns the index of `target` or -1 if missing, handling empty lists and single-element lists properly."
)

MATH_MULTI = (
    "A warehouse starts with 480 GPUs. It ships 35% of them on Monday, receives a new batch of 112 GPUs on Tuesday, "
    "and then splits the total equally across 4 regional hubs. How many GPUs does each hub receive? "
    "Show each step briefly and end with FINAL: <number>."
)

LOGIC_CONSTRAINT = (
    "Four engineers (Amina, Bilal, Chen, Dana) sit in a row of 4 seats numbered 1 to 4 from left to right. "
    "Rules: (1) Amina is immediately to the left of Bilal. (2) Dana is in seat 4. (3) Chen is not in seat 1. "
    "Who is in seat 1, 2, 3, and 4? Answer clearly and end with ORDER: Seat1, Seat2, Seat3, Seat4."
)

BUG_FIX_EXEC = (
    "The Python function below is supposed to return the length of the longest substring without repeating characters, "
    "but it has two bugs. Fix it and return the corrected `longest_unique_substring(s: str) -> int` inside a single ```python code block.\n\n"
    "```python\n"
    "def longest_unique_substring(s: str) -> int:\n"
    "    seen = {}\n"
    "    left = 0\n"
    "    best = 0\n"
    "    for right, ch in enumerate(s):\n"
    "        if ch in seen:\n"
    "            left = seen[ch] + 1\n"
    "        seen[ch] = right\n"
    "        best = max(best, right - left)\n"
    "    return best\n"
    "```"
)

JSON_STRICT = (
    "Extract the following fields from the release note below and output ONLY a raw valid JSON object "
    "(no markdown fences, no extra text) with exact keys `model` (string), `vram_gb` (integer), "
    "`quant_bits` (float), `supports_mtp` (boolean), and `gpus` (array of strings).\n\n"
    "Release note: Qwen4-35B-A3B v5 runs comfortably on 16 GB VRAM at 2.5 bits per weight with "
    "multi-token prediction enabled. Tested on RX 9070 XT and RX 7900 XTX."
)

_MEMO_FILLER = (
    "Section {i}: Routine subsystem telemetry indicates nominal operating margins across the primary dispatch queue. "
    "Memory controller utilization remained steady during sustained synthetic sweeps with balanced channel interleaving "
    "and predictable latency distributions across all active compute partitions. Firmware watchdogs logged zero unexpected "
    "resets, and host-device DMA completion rings maintained healthy watermark levels throughout the validation window. "
    "Configuration audits confirmed identical compiler flags, deterministic random seeds, and verified checksum manifests "
    "across staging nodes prior to archive promotion.\n"
)

PROMPT_ANCHOR = "Write a concise 3-sentence executive summary of the memo."

LONG_3K_MEMO = (
    "Read the following internal architecture memo carefully and answer the questions at the end.\n\n"
    + "".join(_MEMO_FILLER.format(i=i) for i in range(1, 5))
    + "Important Program Note: The internal project codename assigned to this next-generation thermal-control revision is HELIOS-742.\n"
    + "".join(_MEMO_FILLER.format(i=i) for i in range(5, 11))
    + "Hardware Safety Constraint: The continuous sustained junction thermal cap must never exceed 83.5 C under full multi-card load.\n"
    + "".join(_MEMO_FILLER.format(i=i) for i in range(11, 18))
    + "Streaming Design Parameter: Each telemetry producer allocates a lock-free ring buffer size of 4096 KB in pinned host memory.\n"
    + "".join(_MEMO_FILLER.format(i=i) for i in range(18, 25))
    + "Fault Recovery Requirement: The hardware watchdog enforces a fail-safe timeout of 17.5 ms before triggering graceful queue drain.\n"
    + "".join(_MEMO_FILLER.format(i=i) for i in range(25, 32))
    + "Archive Integrity Token: Every signed release bundle embeds the mandatory checksum salt NOVA-9183 inside its header manifest.\n"
    + "".join(_MEMO_FILLER.format(i=i) for i in range(32, 35))
    + "\nQuestions:\n"
    "1. List the exact 5 values from the memo for: project codename, thermal cap, ring buffer size, fail-safe timeout, and checksum salt.\n"
    f"2. {PROMPT_ANCHOR}"
)

NEEDLES = ["HELIOS-742", "83.5", "4096 KB", "17.5 ms", "NOVA-9183"]

PROMPT_SPECS: list[tuple[str, str, int, bool]] = [
    ("short_1", SHORT_1, 32, False),
    ("short_2", SHORT_2, 96, False),
    ("medium_lds_code", MEDIUM_LDS_CODE, 384, False),
    ("math_multi", MATH_MULTI, 256, False),
    ("logic_constraint", LOGIC_CONSTRAINT, 256, False),
    ("bug_fix_exec", BUG_FIX_EXEC, 384, False),
    ("json_strict", JSON_STRICT, 256, False),
    ("long_3k_needles", LONG_3K_MEMO, 384, True),
]

BINARY_SEARCH_TESTS = [
    ([], 5, -1),
    ([7], 7, 0),
    ([7], 3, -1),
    ([1, 3, 5, 7, 9], 1, 0),
    ([1, 3, 5, 7, 9], 9, 4),
    ([1, 3, 5, 7, 9], 4, -1),
]

LONGEST_UNIQUE_TESTS = [
    ("", 0),
    ("a", 1),
    ("abba", 2),
    ("abcabcbb", 3),
    ("bbbbb", 1),
    ("pwwkew", 3),
    ("dvdf", 3),
]

JSON_EXPECTED = {
    "model": "Qwen4-35B-A3B v5",
    "vram_gb": 16,
    "quant_bits": 2.5,
    "supports_mtp": True,
    "gpus": ["RX 9070 XT", "RX 7900 XTX"],
}

MODEL_SPECS: list[dict[str, Any]] = [
    {
        "key": "unsloth_ud_q4_k_m",
        "label": "Unsloth UD-Q4_K_M",
        "codec": "UD-Q4_K_M",
        "is_unsloth": True,
        "gguf_dir_name": None,
        "gguf_mtp_dir_name": None,
        "strata_name": None,
        "llama_gpu2": True,
        "strata_gpu2": False,
        "strata_spec": 0,
    },
    {
        "key": "octaquanta_ultra",
        "label": "OctaQuanta v5 Ultra",
        "codec": "S4_K (4.0 bpw)",
        "is_unsloth": False,
        "gguf_dir_name": "qwen4_v5_ultra",
        "gguf_mtp_dir_name": None,
        "strata_name": "qwen4_v5_ultra.strata",
        "llama_gpu2": True,
        "strata_gpu2": True,
        "strata_spec": 3,
    },
    {
        "key": "octaquanta_ultra_lite",
        "label": "OctaQuanta v5 Ultra-Lite",
        "codec": "S4_K + E8P12",
        "is_unsloth": False,
        "gguf_dir_name": "qwen4_v5_ultra_lite",
        "gguf_mtp_dir_name": None,
        "strata_name": "qwen4_v5_ultra_lite.strata",
        "llama_gpu2": True,
        "strata_gpu2": True,
        "strata_spec": 3,
    },
    {
        "key": "octaquanta_qtip30",
        "label": "OctaQuanta v5 QTIP-3.0",
        "codec": "QTIP-3.0 (3.0 bpw)",
        "is_unsloth": False,
        "gguf_dir_name": "qwen4_v5_qtip30",
        "gguf_mtp_dir_name": "qwen4_v5_qtip30_mtp25",
        "strata_name": "qwen4_v5_qtip30.strata",
        "llama_gpu2": True,
        "strata_gpu2": False,
        "strata_spec": 2,
    },
    {
        "key": "octaquanta_qtip25",
        "label": "OctaQuanta v5 QTIP-2.5",
        "codec": "QTIP-2.5 (2.5 bpw)",
        "is_unsloth": False,
        "gguf_dir_name": "qwen4_v5_qtip25",
        "gguf_mtp_dir_name": "qwen4_v5_qtip25_mtp25",
        "strata_name": "qwen4_v5_qtip25.strata",
        "llama_gpu2": False,
        "strata_gpu2": False,
        "strata_spec": 2,
    },
    {
        "key": "octaquanta_mix",
        "label": "OctaQuanta v5 Mix",
        "codec": "E8P12 + QTIP-3.0",
        "is_unsloth": False,
        "gguf_dir_name": "qwen4_v5_mix_e8p12_qtip30",
        "gguf_mtp_dir_name": None,
        "strata_name": "qwen4_v5_mix_e8p12_qtip30.strata",
        "llama_gpu2": False,
        "strata_gpu2": False,
        "strata_spec": 2,
    },
    {
        "key": "octaquanta_fast_mix",
        "label": "OctaQuanta v5 Fast-Mix",
        "codec": "E8P12 + S4_K",
        "is_unsloth": False,
        "gguf_dir_name": "qwen4_v5_fast_mix",
        "gguf_mtp_dir_name": None,
        "strata_name": "qwen4_v5_fast_mix.strata",
        "llama_gpu2": False,
        "strata_gpu2": False,
        "strata_spec": 2,
    },
    {
        "key": "octaquanta_e8p12",
        "label": "OctaQuanta v5 E8P12",
        "codec": "E8P12 (2.0 bpw)",
        "is_unsloth": False,
        "gguf_dir_name": "qwen4_v5_e8p12",
        "gguf_mtp_dir_name": None,
        "strata_name": "qwen4_v5_e8p12.strata",
        "llama_gpu2": False,
        "strata_gpu2": False,
        "strata_spec": 2,
    },
]


class Sanitizer:
    def __init__(self, mapping: list[tuple[str, str]]) -> None:
        self.rules: list[tuple[str, str]] = []
        seen: set[str] = set()
        for raw, token in mapping:
            if not raw:
                continue
            for variant in (raw, raw.replace("\\", "/"), raw.replace("/", "\\")):
                key = variant.lower()
                if key not in seen:
                    seen.add(key)
                    self.rules.append((variant, token))
        # Replace longest prefixes first so specific dirs become clean labels.
        self.rules.sort(key=lambda pair: len(pair[0]), reverse=True)

    def clean(self, text: str) -> str:
        out = text
        for raw, token in self.rules:
            if not raw:
                continue
            out = re.sub(re.escape(raw), token, out, flags=re.IGNORECASE)
        return out


def build_sanitizer(args: argparse.Namespace) -> Sanitizer:
    home = str(Path.home())
    user = Path.home().name
    mapping = [
        (str(Path(args.unsloth_gguf).resolve().parent), "<UNSLOTH_DIR>"),
        (str(Path(args.gguf_dir).resolve()), "<GGUF_DIR>"),
        (str(Path(args.strata_dir).resolve()), "<STRATA_DIR>"),
        (str(Path(args.sidecar_dir).resolve()), "<SIDECAR_DIR>"),
        (str(Path(args.llama_bin).resolve()), "<LLAMA_BIN>"),
        (str(Path(args.strata_exe).resolve().parent), "<STRATA_BIN>"),
        (str(Path(args.wt2_raw).resolve().parent), "<DATA_DIR>"),
        (str(Path(args.rocm_site_packages).resolve()), "<ROCM_SITE_PACKAGES>"),
        (str(Path(args.out_dir).resolve()), "<OUT_DIR>"),
        (home, "<HOME>"),
        (str(Path(args.gguf_dir).resolve().parents[1]) if len(Path(args.gguf_dir).resolve().parents) > 1 else "", "<WORKSPACE_ROOT>"),
        (str(Path(args.llama_bin).resolve().parents[2]) if len(Path(args.llama_bin).resolve().parents) > 2 else "", "<ENHANCEMENT_ROOT>"),
    ]
    if os.name == "nt":
        mapping.append((os.path.join("C:" + os.sep, "projects"), "<PROJECTS_DIR>"))
    if user and len(user) >= 3:
        mapping.append((user, "<USER>"))
    return Sanitizer(mapping)


def find_tokenizer(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Tokenizer not found: {p}")
        return p
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    for repo in ("models--nvidia--Qwen4-35B-A3B-NVFP4", "models--Qwen--Qwen4-35B-A3B-FP8"):
        repo_dir = hub / repo
        if repo_dir.exists():
            hits = sorted(repo_dir.rglob("tokenizer.json"))
            if hits:
                return hits[-1]
    raise FileNotFoundError("Could not locate Qwen4 tokenizer.json; pass --tokenizer <path>")


def make_env(rocm_site_packages: Path, llama_bin: Path, devices: str) -> dict[str, str]:
    env = os.environ.copy()
    bins = [str(p) for p in sorted(rocm_site_packages.glob("_rocm_sdk*/bin"))]
    bins.append(str(llama_bin))
    env["PATH"] = ";".join(bins) + ";" + env.get("PATH", "")
    env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    env["HIP_VISIBLE_DEVICES"] = devices
    for k in list(env.keys()):
        if k.startswith("STRATA_") or k.startswith("ODCE8_"):
            env.pop(k, None)
    return env


def write_text_sanitized(path: Path, text: str, sanitizer: Sanitizer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sanitizer.clean(text), encoding="utf-8")


def has_repetition_loop(text: str) -> bool:
    words = text.split()
    if len(words) >= 36:
        for n in (4, 6, 8):
            counts: dict[tuple[str, ...], int] = {}
            for i in range(len(words) - n + 1):
                g = tuple(words[i : i + n])
                counts[g] = counts.get(g, 0) + 1
                if counts[g] >= 5:
                    return True
    return False


def extract_python_block(text: str) -> str | None:
    m = re.search(r"```python\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(def\s+.*?)```", text, re.S)
    if m2:
        return m2.group(1).strip()
    return None


def run_unit_tests(code: str, func_name: str, cases_expr: str, is_pair_args: bool) -> tuple[int, int, str]:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return 0, 0, f"SyntaxError: {exc}"
    harness = (
        f"{code}\n\n"
        "import json\n"
        f"_fn = {func_name}\n"
        f"_cases = {cases_expr}\n"
        "_passed = 0\n"
        "_errs = []\n"
        "for _idx, _case in enumerate(_cases):\n"
    )
    if is_pair_args:
        harness += (
            "    _nums, _tgt, _exp = _case\n"
            "    try:\n"
            "        _got = _fn(list(_nums), _tgt)\n"
            "        if _got == _exp:\n"
            "            _passed += 1\n"
            "        else:\n"
            "            _errs.append(f'case{_idx}:got={_got!r},exp={_exp!r}')\n"
            "    except Exception as _e:\n"
            "        _errs.append(f'case{_idx}:{type(_e).__name__}:{_e}')\n"
        )
    else:
        harness += (
            "    _inp, _exp = _case\n"
            "    try:\n"
            "        _got = _fn(_inp)\n"
            "        if _got == _exp:\n"
            "            _passed += 1\n"
            "        else:\n"
            "            _errs.append(f'case{_idx}:got={_got!r},exp={_exp!r}')\n"
            "    except Exception as _e:\n"
            "        _errs.append(f'case{_idx}:{type(_e).__name__}:{_e}')\n"
        )
    harness += "print(json.dumps({'passed': _passed, 'total': len(_cases), 'errs': _errs}))\n"
    try:
        p = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        if p.returncode != 0:
            return 0, 0, f"RuntimeError(rc={p.returncode}): {(p.stderr or p.stdout).strip()[:200]}"
        data = json.loads(p.stdout.strip().splitlines()[-1])
        return int(data["passed"]), int(data["total"]), "; ".join(data.get("errs", []))[:240]
    except subprocess.TimeoutExpired:
        return 0, 0, "Timeout(5s)"
    except Exception as exc:
        return 0, 0, f"HarnessError: {exc}"


def score_prompt(name: str, text: str) -> dict[str, Any]:
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    loop = has_repetition_loop(clean)
    info: dict[str, Any] = {"loop": loop, "chars": len(clean)}
    if name == "short_1":
        info["pass"] = (not loop) and bool(re.search(r"(?<![0-9.])5(?![0-9]|\.[0-9])", clean))
    elif name == "short_2":
        info["pass"] = (not loop) and ("60" in clean)
    elif name == "medium_lds_code":
        mentions_bank = bool(re.search(r"bank", clean, re.I))
        code = extract_python_block(clean)
        if code:
            passed, total, detail = run_unit_tests(code, "binary_search", repr(BINARY_SEARCH_TESTS), is_pair_args=True)
        else:
            passed, total, detail = 0, len(BINARY_SEARCH_TESTS), "no_python_block"
        if total == 0:
            total = len(BINARY_SEARCH_TESTS)
        info["mentions_bank"] = mentions_bank
        info["tests_passed"] = f"{passed}/{total}"
        info["test_detail"] = detail
        info["pass"] = (not loop) and mentions_bank and passed == len(BINARY_SEARCH_TESTS)
    elif name == "math_multi":
        m_final = re.search(r"FINAL\s*:\s*([0-9]+(?:\.[0-9]+)?)", clean, re.I)
        if m_final:
            exact_106 = float(m_final.group(1)) == 106.0
        else:
            nums = re.findall(r"(?<![0-9.])([0-9]+(?:\.[0-9]+)?)(?![0-9]|\.[0-9])", clean)
            exact_106 = bool(nums) and float(nums[-1]) == 106.0
        info["extracted"] = m_final.group(1) if m_final else None
        info["pass"] = (not loop) and exact_106
    elif name == "logic_constraint":
        m_ord = re.search(r"ORDER\s*:\s*([^\n]+)", clean, re.I)
        target = "amina, bilal, chen, dana"
        if m_ord:
            norm = re.sub(r"\s+", " ", m_ord.group(1).strip(" .`*_")).lower()
            ok = target in norm
            extracted = m_ord.group(1).strip()[:120]
        else:
            tail = clean.lower()
            # Check explicit seat-numbered table/lines first, else fall back to last occurrence order
            seat_names = []
            for s_num in (1, 2, 3, 4):
                m_seat = re.search(rf"(?:seat\s*{s_num}|\|\s*{s_num}\s*\|)\s*[:\-|*]?\s*(amina|bilal|chen|dana)\b", tail)
                if m_seat:
                    seat_names.append(m_seat.group(1))
            if len(seat_names) == 4:
                ok = seat_names == ["amina", "bilal", "chen", "dana"]
                extracted = ", ".join(x.title() for x in seat_names)
            else:
                positions = [tail.rfind(x) for x in ("amina", "bilal", "chen", "dana")]
                ok = all(p >= 0 for p in positions) and positions == sorted(positions)
                extracted = None
        info["extracted"] = extracted
        info["pass"] = (not loop) and ok
    elif name == "bug_fix_exec":
        code = extract_python_block(clean)
        if code:
            passed, total, detail = run_unit_tests(
                code, "longest_unique_substring", repr(LONGEST_UNIQUE_TESTS), is_pair_args=False
            )
        else:
            passed, total, detail = 0, len(LONGEST_UNIQUE_TESTS), "no_python_block"
        if total == 0:
            total = len(LONGEST_UNIQUE_TESTS)
        info["tests_passed"] = f"{passed}/{total}"
        info["test_detail"] = detail
        info["pass"] = (not loop) and passed == len(LONGEST_UNIQUE_TESTS)
    elif name == "json_strict":
        strict_raw = False
        parsed_ok = False
        obj: Any = None
        try:
            obj = json.loads(clean)
            strict_raw = isinstance(obj, dict)
        except Exception:
            m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", clean, re.S | re.I)
            if m_fence:
                try:
                    obj = json.loads(m_fence.group(1))
                except Exception:
                    obj = None
            else:
                m_obj = re.search(r"\{.*\}", clean, re.S)
                if m_obj:
                    try:
                        obj = json.loads(m_obj.group(0))
                    except Exception:
                        obj = None
        if isinstance(obj, dict):
            parsed_ok = (
                set(obj.keys()) == set(JSON_EXPECTED.keys())
                and obj.get("model") == JSON_EXPECTED["model"]
                and obj.get("vram_gb") == JSON_EXPECTED["vram_gb"]
                and type(obj.get("vram_gb")) is int
                and abs(float(obj.get("quant_bits", -1)) - JSON_EXPECTED["quant_bits"]) < 1e-6
                and obj.get("supports_mtp") is True
                and obj.get("gpus") == JSON_EXPECTED["gpus"]
            )
        info["strict_raw_json"] = strict_raw
        info["parsed_values_exact"] = parsed_ok
        info["pass"] = (not loop) and parsed_ok
    elif name == "long_3k_needles":
        echo_free = "Section 1: Routine subsystem telemetry" not in clean
        hits = [n for n in NEEDLES if n.lower() in clean.lower()]
        info["echo_free"] = echo_free
        info["needle_hits"] = f"{len(hits)}/{len(NEEDLES)}"
        info["missing"] = [n for n in NEEDLES if n not in hits]
        info["pass"] = echo_free and (not loop) and len(hits) == len(NEEDLES)
    info["preview"] = clean[:280].replace("\n", " \\n ")
    return info


def run_perplexity(
    llama_bin: Path,
    shard1: Path,
    wt2_raw: Path,
    devs: str,
    sm_layer: bool,
    env: dict[str, str],
    log_path: Path,
    sanitizer: Sanitizer,
) -> dict[str, Any]:
    cmd = [
        str(llama_bin / "llama-perplexity.exe"),
        "-m", str(shard1),
        "-f", str(wt2_raw),
        "-c", "512",
        "--chunks", "60",
        "-fa", "1",
        "-ngl", "99",
    ]
    if sm_layer:
        cmd += ["-sm", "layer"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=480)
    elapsed = round(time.perf_counter() - t0, 1)
    log_txt = (
        f"CMD: {' '.join(cmd)}\n"
        f"HIP_VISIBLE_DEVICES={devs}\n"
        f"TORCH_BLAS_PREFER_HIPBLASLT=1\n"
        f"RC: {p.returncode}\n"
        f"ELAPSED_S: {elapsed}\n"
        f"--- STDOUT ---\n{p.stdout}\n"
        f"--- STDERR ---\n{p.stderr}\n"
    )
    write_text_sanitized(log_path, log_txt, sanitizer)
    txt = p.stdout + "\n" + p.stderr
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    return {
        "rc": p.returncode,
        "ppl": float(m.group(1)) if m else None,
        "stderr": float(m.group(2)) if m else None,
        "elapsed_s": elapsed,
    }


def run_llama_bench(
    llama_bin: Path,
    shard1: Path,
    devs: str,
    sm_layer: bool,
    env: dict[str, str],
    log_path: Path,
    sanitizer: Sanitizer,
) -> dict[str, Any]:
    cmd = [
        str(llama_bin / "llama-bench.exe"),
        "-m", str(shard1),
        "-p", "128,512,4096",
        "-n", "128",
        "-fa", "1",
        "-r", "3",
    ]
    if sm_layer:
        cmd += ["-sm", "layer"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=420)
    elapsed = round(time.perf_counter() - t0, 1)
    log_txt = (
        f"CMD: {' '.join(cmd)}\n"
        f"HIP_VISIBLE_DEVICES={devs}\n"
        f"TORCH_BLAS_PREFER_HIPBLASLT=1\n"
        f"RC: {p.returncode}\n"
        f"ELAPSED_S: {elapsed}\n"
        f"--- STDOUT ---\n{p.stdout}\n"
        f"--- STDERR ---\n{p.stderr}\n"
    )
    write_text_sanitized(log_path, log_txt, sanitizer)
    out: dict[str, Any] = {"rc": p.returncode, "elapsed_s": elapsed}
    txt = p.stdout + "\n" + p.stderr
    for ln in txt.splitlines():
        if not ln.strip().startswith("|"):
            continue
        m = re.search(r"\|\s*(pp128|pp512|pp4096|tg128)\s*\|\s*([0-9.]+)\s*[±+\-]+\s*([0-9.]+)", ln)
        if m:
            out[m.group(1)] = float(m.group(2))
            out[f"{m.group(1)}_std"] = float(m.group(3))
    return out


def run_llama_mtp2(
    llama_bin: Path,
    shard1: Path,
    devs: str,
    sm_layer: bool,
    env: dict[str, str],
    log_path: Path,
    sanitizer: Sanitizer,
) -> dict[str, Any]:
    cmd = [
        str(llama_bin / "llama-speculative-simple.exe"),
        "-m", str(shard1),
        "-ngl", "99",
        "-fa", "1",
        "-c", "1024",
        "-n", "128",
        "--temp", "0",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2",
        "-p", SPEC_PROMPT,
    ]
    if sm_layer:
        cmd += ["-sm", "layer"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=300)
    elapsed = round(time.perf_counter() - t0, 1)
    log_txt = (
        f"CMD: {' '.join(cmd)}\n"
        f"HIP_VISIBLE_DEVICES={devs}\n"
        f"TORCH_BLAS_PREFER_HIPBLASLT=1\n"
        f"RC: {p.returncode}\n"
        f"ELAPSED_S: {elapsed}\n"
        f"--- STDOUT ---\n{p.stdout}\n"
        f"--- STDERR ---\n{p.stderr}\n"
    )
    write_text_sanitized(log_path, log_txt, sanitizer)
    txt = p.stdout + "\n" + p.stderr
    m_dec = re.search(r"decoded\s+(\d+)\s+tokens\s+in\s+([0-9.]+)\s+seconds,\s+speed:\s+([0-9.]+)\s+t/s", txt)
    m_dr = re.search(r"n_drafted\s*=\s*(\d+)", txt)
    m_acc = re.search(r"n_accept\s*=\s*(\d+)", txt)
    return {
        "rc": p.returncode,
        "mtp2_tps": float(m_dec.group(3)) if m_dec else 0.0,
        "decoded": int(m_dec.group(1)) if m_dec else 0,
        "n_drafted": int(m_dr.group(1)) if m_dr else 0,
        "n_accept": int(m_acc.group(1)) if m_acc else 0,
        "elapsed_s": elapsed,
    }


def extract_llama_cli_answer(raw: str, prompt_text: str, is_file: bool) -> str:
    after = raw
    if "... (truncated)" in after:
        after = after.split("... (truncated)", 1)[-1].lstrip("\r\n ")
    elif is_file and PROMPT_ANCHOR in after:
        after = after.split(PROMPT_ANCHOR, 1)[-1]
    elif not is_file:
        tail = prompt_text[-32:]
        if tail in after:
            after = after.split(tail, 1)[-1]
    # Also handle rare cases where llama-cli echoes only the start of a prompt without truncating
    if "Loading model..." in after and "\n> " in after:
        after = after.split("\n> ", 1)[-1]
    after = after.split("[ Prompt:")[0].split("Exiting...")[0].strip()
    return after


def run_llama_prompts(
    llama_bin: Path,
    shard1: Path,
    prompt_3k_file: Path,
    devs: str,
    sm_layer: bool,
    env: dict[str, str],
    log_path: Path,
    sanitizer: Sanitizer,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    sections: list[str] = []
    for pname, ptext, n_gen, is_file in PROMPT_SPECS:
        cmd = [
            str(llama_bin / "llama-cli.exe"),
            "-m", str(shard1),
            "-ngl", "99",
            "-fa", "1",
            "-c", "4096",
            "-n", str(n_gen),
            "--reasoning-budget", "0",
            "--temp", "0",
            "--no-display-prompt",
            "-st",
        ]
        if sm_layer:
            cmd += ["-sm", "layer"]
        if is_file:
            cmd += ["-f", str(prompt_3k_file)]
        else:
            cmd += ["-p", ptext]
        t0 = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=300)
        elapsed = round(time.perf_counter() - t0, 1)
        raw = p.stdout
        answer = extract_llama_cli_answer(raw, ptext, is_file)
        m_spd = re.search(r"\[\s*Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s\s*\]", raw)
        sc = score_prompt(pname, answer)
        sc["rc"] = p.returncode
        sc["pp_tps"] = float(m_spd.group(1)) if m_spd else 0.0
        sc["gen_tps"] = float(m_spd.group(2)) if m_spd else 0.0
        sc["elapsed_s"] = elapsed
        results[pname] = sc
        print(
            f"    [llama {pname}] pass={sc['pass']} loop={sc['loop']} pp={sc['pp_tps']} gen={sc['gen_tps']} "
            f"extra={ {k:v for k,v in sc.items() if k in ('tests_passed','needle_hits','strict_raw_json','parsed_values_exact','extracted','missing')} }",
            flush=True,
        )
        sections.append(
            f"==================== {pname} ====================\n"
            f"CMD: {' '.join(cmd)}\n"
            f"HIP_VISIBLE_DEVICES={devs}\n"
            f"RC: {p.returncode}  ELAPSED_S: {elapsed}\n"
            f"SCORE: {json.dumps(sc)}\n"
            f"--- EXTRACTED ANSWER ---\n{answer}\n"
            f"--- STDOUT ---\n{p.stdout}\n"
            f"--- STDERR ---\n{p.stderr}\n"
        )
    write_text_sanitized(log_path, "\n".join(sections), sanitizer)
    return results


def send_strata_gen(proc: subprocess.Popen[str], q: queue.Queue[str | None], ids: list[int], max_new: int, timeout_s: float = 240.0) -> dict[str, Any]:
    assert proc.stdin is not None
    proc.stdin.write(f"GEN {max_new} temperature=0.0000 " + ",".join(str(x) for x in ids) + "\n")
    proc.stdin.flush()
    dl = time.monotonic() + timeout_s
    out_ids: list[int] = []
    stat_line = ""
    while True:
        rem = dl - time.monotonic()
        if rem <= 0:
            raise TimeoutError("Strata GEN timeout")
        raw = q.get(timeout=rem)
        if raw is None:
            raise RuntimeError("EOF during Strata GEN")
        s = raw.strip()
        if s.startswith("T "):
            out_ids.append(int(s[2:].strip()))
        elif s.startswith("STAT "):
            stat_line = s
        elif s.startswith("DONE "):
            break
        elif s.startswith("ERR "):
            raise RuntimeError(s)
    m_dec = re.search(r"decode_tps=([0-9.]+)", stat_line)
    m_pp = re.search(r"prefill_tps=([0-9.]+)", stat_line)
    return {
        "out_ids": out_ids,
        "dec_tps": float(m_dec.group(1)) if m_dec else 0.0,
        "pp_tps": float(m_pp.group(1)) if m_pp else 0.0,
        "stat_line": stat_line,
    }


def run_strata(
    strata_exe: Path,
    model_path: Path,
    ple_path: Path,
    mtp_path: Path,
    gpu2: bool,
    spec_k: int,
    tok: Tokenizer,
    env: dict[str, str],
    do_prompts: bool,
    log_path: Path,
    sanitizer: Sanitizer,
) -> dict[str, Any]:
    cmd = [
        str(strata_exe),
        "--serve",
        "--model", str(model_path),
        "--ple-gguf", str(ple_path),
        "--ple-io", "mmap",
        "--device", "0",
        "--elastic", "off",
        "--vram-reserve", "1024",
        "--embed-host", "on",
        "--max-tokens", "512",
        "--max-ctx", "4096",
    ]
    if gpu2:
        cmd += ["--gpu2", "1"]
    if spec_k > 0:
        cmd += ["--mtp", str(mtp_path), "--spec", str(spec_k)]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    q: queue.Queue[str | None] = queue.Queue()
    err_lines: list[str] = []
    assert proc.stdout is not None and proc.stderr is not None
    threading.Thread(target=lambda: [err_lines.append(l.rstrip()) for l in proc.stderr], daemon=True).start()
    threading.Thread(target=lambda: ([q.put(l) for l in proc.stdout], q.put(None)), daemon=True).start()
    log_sections: list[str] = [
        f"CMD: {' '.join(cmd)}\n"
        f"HIP_VISIBLE_DEVICES={env.get('HIP_VISIBLE_DEVICES')}\n"
        f"TORCH_BLAS_PREFER_HIPBLASLT=1\n"
    ]
    try:
        dl = time.monotonic() + 180.0
        ready_line = ""
        while True:
            raw = q.get(timeout=max(0.1, dl - time.monotonic()))
            if raw is None:
                raise RuntimeError("Exited before READY:\n" + "\n".join(err_lines[-30:]))
            if raw.strip().startswith("READY"):
                ready_line = raw.strip()
                break
        log_sections.append(f"READY: {ready_line}\n")

        warm_ids = [151644, 872, 198, 13048, 151645, 198, 151644, 77091, 198]
        send_strata_gen(proc, q, warm_ids, 8)
        base = [760, 1185, 311, 2088, 13, 358, 1265, 624, 576, 1210, 374, 264, 1660, 315, 279, 1084]
        pp128_ids = ([151644, 872, 198] + (base * 8))[:124] + [151645, 198, 151644, 77091, 198]
        pp512_ids = ([151644, 872, 198, 1000] + (base * 32))[:508] + [151645, 198, 151644, 77091, 198]
        tg_ids = [151644, 872, 198, 3923, 374, 264, 6502, 24098, 30, 151645, 198, 151644, 77091, 198]
        r128 = send_strata_gen(proc, q, pp128_ids, 4)
        r512 = send_strata_gen(proc, q, pp512_ids, 4)
        rtg = send_strata_gen(proc, q, tg_ids, 128)
        out: dict[str, Any] = {
            "speed": {
                "pp128": round(r128["pp_tps"], 1),
                "pp512": round(r512["pp_tps"], 1),
                "tg128": round(rtg["dec_tps"], 2),
            }
        }
        log_sections.append(
            f"SPEED_BENCH:\n"
            f"  pp128: {r128['stat_line']}\n"
            f"  pp512: {r512['stat_line']}\n"
            f"  tg128: {rtg['stat_line']}\n"
        )
        if do_prompts:
            pres: dict[str, Any] = {}
            for pname, ptext, n_gen, _ in PROMPT_SPECS:
                chat = f"<|im_start|>user\n{ptext}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ids = tok.encode(chat).ids
                r = send_strata_gen(proc, q, ids, n_gen)
                text = tok.decode(r["out_ids"], skip_special_tokens=True)
                sc = score_prompt(pname, text)
                sc["ptoks"] = len(ids)
                sc["pp_tps"] = round(r["pp_tps"], 1)
                sc["gen_tps"] = round(r["dec_tps"], 2)
                pres[pname] = sc
                print(
                    f"    [strata spec={spec_k} {pname} ({len(ids)}pt)] pass={sc['pass']} loop={sc['loop']} "
                    f"pp={sc['pp_tps']} gen={sc['gen_tps']} "
                    f"extra={ {k:v for k,v in sc.items() if k in ('tests_passed','needle_hits','strict_raw_json','parsed_values_exact','extracted','missing')} }",
                    flush=True,
                )
                log_sections.append(
                    f"==================== {pname} ({len(ids)}pt) ====================\n"
                    f"STAT: {r['stat_line']}\n"
                    f"SCORE: {json.dumps(sc)}\n"
                    f"--- OUTPUT ---\n{text}\n"
                )
            out["prompts"] = pres
        return out
    finally:
        try:
            assert proc.stdin is not None
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
        except Exception:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_sections.append("--- STDERR ---\n" + "\n".join(err_lines) + "\n")
        write_text_sanitized(log_path, "\n".join(log_sections), sanitizer)


def count_passes(pmap: dict[str, Any] | None) -> tuple[int, int]:
    if not pmap:
        return 0, 0
    total = len(pmap)
    passed = sum(1 for v in pmap.values() if isinstance(v, dict) and v.get("pass"))
    return passed, total


def fmt_num(val: Any, dec: int = 1) -> str:
    if val is None or val == 0:
        return "-"
    return f"{float(val):.{dec}f}"


def generate_summary_md(results: dict[str, Any], out_dir: Path, sanitizer: Sanitizer) -> None:
    meta = results["meta"]
    lines: list[str] = [
        "# Unsloth `UD-Q4_K_M` vs. OctaQuanta `v5` — Identical-Methodology Benchmark & Real-Prompt Suite",
        "",
        f"- **Date (UTC):** `{meta['timestamp_utc']}`",
        f"- **Platform:** `{meta['platform']}`",
        f"- **Hardware:** `{meta['hardware']}`",
        "- **Env Rules:** `TORCH_BLAS_PREFER_HIPBLASLT=1`, zero manual `STRATA_*` / `ODCE8_*` overrides (all auto-defaults).",
        "- **Methodology (identical across every model):**",
        "  1. **WikiText-2 PPL:** `llama-perplexity -c 512 --chunks 60 -fa 1 -ngl 99` (+ `-sm layer` for 2x GPU).",
        "  2. **llama.cpp Speed:** `llama-bench -p 128,512,4096 -n 128 -fa 1 -r 3` (+ `-sm layer` for 2x GPU).",
        "  3. **llama.cpp MTP2:** `llama-speculative-simple --spec-type draft-mtp --spec-draft-n-max 2 -c 1024 -n 128 --temp 0`.",
        "  4. **Real-World 8-Prompt Suite:** `llama-cli -ngl 99 -fa 1 -c 4096 --reasoning-budget 0 --temp 0 -st` on all 8 models, plus `strata-q4-lite --serve` on all 7 `.strata` models. Code prompts (`binary_search`, `longest_unique_substring`) are executed against real Python unit tests.",
        "",
        "## Main Comparison Table",
        "",
        "| Model | Format / Codec | Shard1 / Strata GB | GPUs (`llama` / `Strata`) | WT2 PPL (60×512) | `llama` `pp512` | `llama` `pp4096` | `llama` `tg128` | `llama` MTP2 | `Strata` `pp512` | `Strata` plain | `Strata` MTP | Prompts (`llama` / `Strata`) |",
        "| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for spec in MODEL_SPECS:
        k = spec["key"]
        if k not in results["models"]:
            continue
        m = results["models"][k]
        size_s = f"{m.get('gguf_s1_gb', 0):.2f}"
        if m.get("strata_gb"):
            size_s += f" / {m['strata_gb']:.2f}"
        gpu_s = f"{'2x' if m['llama_gpu2'] else '1x'} / {'-' if m['is_unsloth'] else ('2x' if m['strata_gpu2'] else '1x')}"
        ppl = m.get("ppl_60x512", {})
        ppl_s = f"`{ppl['ppl']:.4f}` ± {ppl['stderr']:.4f}" if ppl.get("ppl") is not None else "FAIL"
        lb = m.get("llama_bench", {})
        lm = m.get("llama_mtp2", {})
        sp = m.get("strata_plain", {})
        sm = m.get("strata_mtp", {})
        lp_ok, lp_tot = count_passes(m.get("llama_prompts"))
        sp_ok, sp_tot = count_passes(m.get("strata_prompts"))
        ps_s = f"**{lp_ok}/{lp_tot}** / " + ("-" if m["is_unsloth"] else f"**{sp_ok}/{sp_tot}**")
        sm_label = f"{fmt_num(sm.get('tg128'), 1)} (k={m.get('strata_spec')})" if sm.get("tg128") else "-"
        lines.append(
            f"| **{m['label']}** | {m['codec']} | {size_s} | {gpu_s} | {ppl_s} | "
            f"{fmt_num(lb.get('pp512'))} | {fmt_num(lb.get('pp4096'))} | {fmt_num(lb.get('tg128'))} | "
            f"{fmt_num(lm.get('mtp2_tps'))} | {fmt_num(sp.get('pp512'))} | {fmt_num(sp.get('tg128'))} | "
            f"{sm_label} | {ps_s} |"
        )

    lines += [
        "",
        "## Real-World 8-Prompt Breakdown (`llama.cpp`)",
        "",
        "| Model | `short_1` | `short_2` | `medium_lds_code` | `math_multi` | `logic_constraint` | `bug_fix_exec` | `json_strict` | `long_3k_needles` | 3k `pp` / `tg` t/s |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |",
    ]
    for spec in MODEL_SPECS:
        k = spec["key"]
        if k not in results["models"]:
            continue
        m = results["models"][k]
        pm = m.get("llama_prompts", {})
        cells = []
        for pname, _, _, _ in PROMPT_SPECS:
            r = pm.get(pname, {})
            ok = "PASS" if r.get("pass") else "FAIL"
            extra = ""
            if r.get("tests_passed"):
                extra = f" ({r['tests_passed']})"
            elif r.get("needle_hits"):
                extra = f" ({r['needle_hits']})"
            elif pname == "json_strict" and r.get("pass"):
                extra = " (raw)" if r.get("strict_raw_json") else " (fenced)"
            cells.append(f"{ok}{extra}")
        l3 = pm.get("long_3k_needles", {})
        spd = f"{fmt_num(l3.get('pp_tps'))} / {fmt_num(l3.get('gen_tps'))}"
        lines.append(f"| **{m['label']}** | " + " | ".join(cells) + f" | {spd} |")

    lines += [
        "",
        "## Real-World 8-Prompt Breakdown (`Strata-odce8`)",
        "",
        "| Model | `short_1` | `short_2` | `medium_lds_code` | `math_multi` | `logic_constraint` | `bug_fix_exec` | `json_strict` | `long_3k_needles` | 3k `pp` / `tg` t/s |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |",
    ]
    for spec in MODEL_SPECS:
        k = spec["key"]
        if k not in results["models"]:
            continue
        m = results["models"][k]
        if m["is_unsloth"]:
            continue
        pm = m.get("strata_prompts", {})
        cells = []
        for pname, _, _, _ in PROMPT_SPECS:
            r = pm.get(pname, {})
            ok = "PASS" if r.get("pass") else "FAIL"
            extra = ""
            if r.get("tests_passed"):
                extra = f" ({r['tests_passed']})"
            elif r.get("needle_hits"):
                extra = f" ({r['needle_hits']})"
            elif pname == "json_strict" and r.get("pass"):
                extra = " (raw)" if r.get("strict_raw_json") else " (fenced)"
            cells.append(f"{ok}{extra}")
        l3 = pm.get("long_3k_needles", {})
        spd = f"{fmt_num(l3.get('pp_tps'))} / {fmt_num(l3.get('gen_tps'))}"
        lines.append(f"| **{m['label']}** | " + " | ".join(cells) + f" | {spd} |")

    lines += [
        "",
        "## Runtime Logs Index",
        "",
        "Every raw stdout/stderr runtime log (with local paths sanitized to placeholders) is stored under `logs/<model>/`:",
        "",
    ]
    logs_root = out_dir / "logs"
    if logs_root.exists():
        for model_dir in sorted(p for p in logs_root.iterdir() if p.is_dir()):
            files = sorted(f.name for f in model_dir.glob("*.log"))
            if files:
                joined = ", ".join(f"`logs/{model_dir.name}/{fn}`" for fn in files)
                lines.append(f"- **`{model_dir.name}`:** {joined}")

    write_text_sanitized(out_dir / "SUMMARY.md", "\n".join(lines) + "\n", sanitizer)


def build_zip(out_dir: Path, zip_path: Path, script_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ("SUMMARY.md", "results.json"):
            p = out_dir / rel
            if p.exists():
                zf.write(p, arcname=rel)
        logs_root = out_dir / "logs"
        if logs_root.exists():
            for fp in sorted(logs_root.rglob("*.log")):
                zf.write(fp, arcname=str(fp.relative_to(out_dir)).replace("\\", "/"))
        if script_path.exists():
            zf.write(script_path, arcname=script_path.name)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Unsloth UD-Q4_K_M vs OctaQuanta v5 benchmark & real-prompt suite.")
    ap.add_argument("--unsloth-gguf", required=True)
    ap.add_argument("--gguf-dir", required=True)
    ap.add_argument("--strata-dir", required=True)
    ap.add_argument("--sidecar-dir", required=True)
    ap.add_argument("--llama-bin", required=True)
    ap.add_argument("--strata-exe", required=True)
    ap.add_argument("--wt2-raw", required=True)
    ap.add_argument("--rocm-site-packages", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--zip-out", default=None)
    ap.add_argument("--only", default=None, help="Comma-separated model keys to run")
    ap.add_argument("--resume", action="store_true", help="Skip models already complete in results.json")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    sanitizer = build_sanitizer(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    llama_bin = Path(args.llama_bin)
    strata_exe = Path(args.strata_exe)
    gguf_dir = Path(args.gguf_dir)
    strata_dir = Path(args.strata_dir)
    sidecar_dir = Path(args.sidecar_dir)
    wt2_raw = Path(args.wt2_raw)
    rocm_sp = Path(args.rocm_site_packages)
    ple_path = sidecar_dir / "Qwen4-35B-A3B-PLE-Q4_0.gguf"
    mtp_path = sidecar_dir / "Qwen4-35B-A3B-MTP.strata"
    tok = Tokenizer.from_file(str(find_tokenizer(args.tokenizer)))

    prompt_3k_file = out_dir / "_prompt_3k_memo.txt"
    prompt_3k_file.write_text(LONG_3K_MEMO, encoding="utf-8")
    memo_tok_count = len(tok.encode(LONG_3K_MEMO).ids)
    print(f"LONG_3K_MEMO token count: {memo_tok_count}", flush=True)

    results_path = out_dir / "results.json"
    if args.resume and results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        results = {
            "meta": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "platform": platform.platform(),
                "hardware": "2x AMD Radeon RX 9070 XT (gfx1201, 16 GB each), 64 GB RAM",
                "long_3k_memo_tokens": memo_tok_count,
                "wt2_chunks": 60,
                "wt2_ctx": 512,
                "prompt_count": len(PROMPT_SPECS),
            },
            "models": {},
        }

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    for spec in MODEL_SPECS:
        key = spec["key"]
        if only_set is not None and key not in only_set:
            continue
        if args.resume and key in results["models"]:
            print(f"[SKIP] {key} already present in results.json", flush=True)
            continue

        model_log_dir = logs_dir / key
        model_log_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n================ {spec['label']} ({key}) ================", flush=True)

        if spec["is_unsloth"]:
            shard1 = Path(args.unsloth_gguf)
            mtp_shard1 = shard1
            strata_path = None
        else:
            gd = gguf_dir / spec["gguf_dir_name"]
            shard1 = gd / f"{spec['gguf_dir_name']}-00001-of-00002.gguf"
            if spec["gguf_mtp_dir_name"]:
                mgd = gguf_dir / spec["gguf_mtp_dir_name"]
                mtp_shard1 = mgd / f"{spec['gguf_mtp_dir_name']}-00001-of-00002.gguf"
            else:
                mtp_shard1 = shard1
            strata_path = strata_dir / spec["strata_name"]

        l_devs = "0,1" if spec["llama_gpu2"] else "0"
        l_env = make_env(rocm_sp, llama_bin, l_devs)

        entry: dict[str, Any] = {
            "key": key,
            "label": spec["label"],
            "codec": spec["codec"],
            "is_unsloth": spec["is_unsloth"],
            "gguf_s1_gb": round(shard1.stat().st_size / 1e9, 3),
            "strata_gb": round(strata_path.stat().st_size / 1e9, 3) if strata_path else None,
            "llama_gpu2": spec["llama_gpu2"],
            "strata_gpu2": spec["strata_gpu2"],
            "strata_spec": spec["strata_spec"],
        }

        print(f"  [1/4] llama-perplexity (devs={l_devs}, sm={spec['llama_gpu2']})...", flush=True)
        ppl = run_perplexity(
            llama_bin, shard1, wt2_raw, l_devs, spec["llama_gpu2"], l_env,
            model_log_dir / "perplexity.log", sanitizer,
        )
        entry["ppl_60x512"] = ppl
        print(f"        PPL={ppl['ppl']} +/- {ppl['stderr']} ({ppl['elapsed_s']}s, rc={ppl['rc']})", flush=True)

        print("  [2/4] llama-bench (pp128,pp512,pp4096,tg128)...", flush=True)
        lb = run_llama_bench(
            llama_bin, shard1, l_devs, spec["llama_gpu2"], l_env,
            model_log_dir / "llama_bench.log", sanitizer,
        )
        entry["llama_bench"] = lb
        print(
            f"        pp128={lb.get('pp128')} pp512={lb.get('pp512')} pp4096={lb.get('pp4096')} tg128={lb.get('tg128')} (rc={lb['rc']})",
            flush=True,
        )

        print(f"  [3/4] llama-speculative-simple MTP2 ({mtp_shard1.parent.name})...", flush=True)
        lm = run_llama_mtp2(
            llama_bin, mtp_shard1, l_devs, spec["llama_gpu2"], l_env,
            model_log_dir / "mtp2.log", sanitizer,
        )
        entry["llama_mtp2"] = lm
        entry["llama_mtp2_flavor"] = mtp_shard1.parent.name
        print(f"        MTP2={lm['mtp2_tps']} t/s (drafted={lm['n_drafted']}, accept={lm['n_accept']}, rc={lm['rc']})", flush=True)

        print("  [4/4] llama-cli 8-prompt real suite...", flush=True)
        lp = run_llama_prompts(
            llama_bin, shard1, prompt_3k_file, l_devs, spec["llama_gpu2"], l_env,
            model_log_dir / "prompts_llamacpp.log", sanitizer,
        )
        entry["llama_prompts"] = lp

        if strata_path is not None:
            s_devs = "0,1" if spec["strata_gpu2"] else "0"
            s_env = make_env(rocm_sp, llama_bin, s_devs)
            print(f"  [Strata plain] devs={s_devs}...", flush=True)
            sp_res = run_strata(
                strata_exe, strata_path, ple_path, mtp_path, spec["strata_gpu2"], 0, tok, s_env,
                do_prompts=False, log_path=model_log_dir / "strata_plain.log", sanitizer=sanitizer,
            )
            entry["strata_plain"] = sp_res["speed"]
            print(
                f"        pp128={sp_res['speed']['pp128']} pp512={sp_res['speed']['pp512']} tg128={sp_res['speed']['tg128']}",
                flush=True,
            )
            print(f"  [Strata spec={spec['strata_spec']}] devs={s_devs} + 8-prompt suite...", flush=True)
            sm_res = run_strata(
                strata_exe, strata_path, ple_path, mtp_path, spec["strata_gpu2"], spec["strata_spec"], tok, s_env,
                do_prompts=True, log_path=model_log_dir / "strata_mtp.log", sanitizer=sanitizer,
            )
            entry["strata_mtp"] = sm_res["speed"]
            entry["strata_prompts"] = sm_res["prompts"]
            print(
                f"        pp128={sm_res['speed']['pp128']} pp512={sm_res['speed']['pp512']} tg128={sm_res['speed']['tg128']}",
                flush=True,
            )

        results["models"][key] = entry
        write_text_sanitized(results_path, json.dumps(results, indent=2) + "\n", sanitizer)
        generate_summary_md(results, out_dir, sanitizer)
        print(f"  [SAVED] results.json & SUMMARY.md updated for {key}", flush=True)

    try:
        prompt_3k_file.unlink(missing_ok=True)
    except Exception:
        pass

    if args.zip_out:
        build_zip(out_dir, Path(args.zip_out), Path(__file__).resolve())
        print(f"ZIP CREATED: {args.zip_out}", flush=True)
    print(f"DONE. Summary: {out_dir / 'SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
