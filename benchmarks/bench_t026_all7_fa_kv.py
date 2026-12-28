#!/usr/bin/env python3
"""Reproducible T-026 all-7 Qwen4-35B-A3B v5 benchmark & context verification suite.

Tests ALL 7 OctaQuanta v5 variants (e8p12, mix, fast_mix, qtip25, qtip30, ultra_lite, ultra)
across both Strata-odce8 (.strata v1.1) and octaquanta-llama.cpp (GGUF v3, Flash Attention):
  - Regular 8K context KV sweep (Strata: fp16, int8, fp8, k8v4, q4_0 + plain k8v4)
  - Flash Attention KV sweep (llama.cpp -fa 1: f16, q8_0, q8_0/q4_0, q4_0; plus bf16/q5_0/q5_1/q4_1/f16-q8/q8-f16 smoke)
  - WikiText-2 exact 60x512 perplexity (q8_0, q8_0/q4_0, q4_0)
  - Usable real-context 5-needle retrieval (3,218 / 7,135 / 14,855 tokens, greedy temp=0, loop & echo checks)
  - End-to-end auto-KV (k8v4 at 16K on <= 18 GiB GPUs) and Windows WDDM VRAM headroom defaults

Zero personal paths are hardcoded; pass paths via CLI flags or environment variables.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

_MEMO_FILLER = (
    "Section {i}: Routine subsystem telemetry indicates nominal operating margins across the primary dispatch queue. "
    "Memory controller utilization remained steady during sustained synthetic sweeps with balanced channel interleaving "
    "and predictable latency distributions across all active compute partitions. Firmware watchdogs logged zero unexpected "
    "resets, and host-device DMA completion rings maintained healthy watermark levels throughout the validation window. "
    "Configuration audits confirmed identical compiler flags, deterministic random seeds, and verified checksum manifests "
    "across staging nodes prior to archive promotion.\n"
)
PROMPT_ANCHOR = "Write a concise 3-sentence executive summary of the memo."


def build_memo(n_sections: int, codename: str, thermal: str, ring_kb: str, timeout_ms: str, salt: str) -> str:
    p1 = max(1, int(n_sections * 0.10))
    p2 = max(p1 + 1, int(n_sections * 0.30))
    p3 = max(p2 + 1, int(n_sections * 0.50))
    p4 = max(p3 + 1, int(n_sections * 0.75))
    p5 = max(p4 + 1, int(n_sections * 0.93))
    parts = ["Read the following internal architecture memo carefully and answer the questions at the end.\n\n"]
    for i in range(1, n_sections + 1):
        parts.append(_MEMO_FILLER.format(i=i))
        if i == p1:
            parts.append(f"Important Program Note: The internal project codename assigned to this next-generation thermal-control revision is {codename}.\n")
        elif i == p2:
            parts.append(f"Hardware Safety Constraint: The continuous sustained junction thermal cap must never exceed {thermal} C under full multi-card load.\n")
        elif i == p3:
            parts.append(f"Streaming Design Parameter: Each telemetry producer allocates a lock-free ring buffer size of {ring_kb} KB in pinned host memory.\n")
        elif i == p4:
            parts.append(f"Fault Recovery Requirement: The hardware watchdog enforces a fail-safe timeout of {timeout_ms} ms before triggering graceful queue drain.\n")
        elif i == p5:
            parts.append(f"Archive Integrity Token: Every signed release bundle embeds the mandatory checksum salt {salt} inside its header manifest.\n")
    parts.append(
        "\nQuestions:\n"
        "1. List the exact 5 values from the memo for: project codename, thermal cap, ring buffer size, fail-safe timeout, and checksum salt.\n"
        f"2. {PROMPT_ANCHOR}"
    )
    return "".join(parts)


LONG_3K_MEMO = build_memo(34, "HELIOS-742", "83.5", "4096", "17.5", "NOVA-9183")
NEEDLES_3K = ["HELIOS-742", "83.5", "4096 KB", "17.5 ms", "NOVA-9183"]

LONG_7K_MEMO = build_memo(78, "ORION-881", "79.2", "8192", "14.2", "VORTEX-4041")
NEEDLES_7K = ["ORION-881", "79.2", "8192 KB", "14.2 ms", "VORTEX-4041"]

LONG_14K_MEMO = build_memo(164, "ATLAS-519", "86.4", "16384", "22.8", "QUASAR-7729")
NEEDLES_14K = ["ATLAS-519", "86.4", "16384 KB", "22.8 ms", "QUASAR-7729"]

MODELS = [
    ("e8p12",      "qwen4_v5_e8p12.strata",              "qwen4_v5_e8p12",            False, False, 2),
    ("mix",        "qwen4_v5_mix_e8p12_qtip30.strata",   "qwen4_v5_mix_e8p12_qtip30", False, False, 2),
    ("fast_mix",   "qwen4_v5_fast_mix.strata",           "qwen4_v5_fast_mix",         False, False, 2),
    ("qtip25",     "qwen4_v5_qtip25.strata",             "qwen4_v5_qtip25",           False, False, 2),
    ("qtip30",     "qwen4_v5_qtip30.strata",             "qwen4_v5_qtip30",           False, True,  2),
    ("ultra_lite", "qwen4_v5_ultra_lite.strata",         "qwen4_v5_ultra_lite",       True,  True,  3),
    ("ultra",      "qwen4_v5_ultra.strata",              "qwen4_v5_ultra",            True,  True,  3),
]


def find_tok(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    for repo in ("models--nvidia--Qwen4-35B-A3B-NVFP4", "models--Qwen--Qwen4-35B-A3B-FP8"):
        hits = sorted((hub / repo).rglob("tokenizer.json")) if (hub / repo).exists() else []
        if hits:
            return hits[-1]
    raise FileNotFoundError("tokenizer.json not found; pass --tokenizer PATH")


def make_env(devices: str, llama_bin: Path, extra_path: list[str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    bins = list(extra_path or []) + [str(llama_bin)]
    env["PATH"] = os.pathsep.join(bins) + os.pathsep + env.get("PATH", "")
    env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    env["HIP_VISIBLE_DEVICES"] = devices
    for k in list(env.keys()):
        if k.startswith(("STRATA_", "ODCE8_")):
            env.pop(k, None)
    return env


def has_repetition_loop(text: str) -> bool:
    words = text.split()
    for n in (4, 6, 8):
        if len(words) < n + 4:
            continue
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - n + 1):
            g = tuple(words[i : i + n])
            counts[g] = counts.get(g, 0) + 1
            if counts[g] >= 5:
                return True
    return False


def score_memo(text: str, needles: list[str]) -> dict[str, Any]:
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    echo_free = "Section 1: Routine subsystem telemetry" not in clean
    loop = has_repetition_loop(clean)
    hits = [
        n for n in needles
        if re.search(rf"(?<![A-Za-z0-9.]){re.escape(n)}(?![A-Za-z0-9]|\.[0-9])", clean, flags=re.IGNORECASE)
    ]
    return {
        "pass": echo_free and (not loop) and len(hits) == len(needles),
        "needles": f"{len(hits)}/{len(needles)}",
        "echo_free": echo_free,
        "loop": loop,
    }


def send_gen(proc: subprocess.Popen, q: queue.Queue, ids: list[int], max_new: int, timeout_s: float = 300.0) -> dict[str, Any]:
    assert proc.stdin is not None
    proc.stdin.write(f"GEN {max_new} temperature=0.0000 " + ",".join(str(x) for x in ids) + "\n")
    proc.stdin.flush()
    dl = time.monotonic() + timeout_s
    out_ids, stat_line = [], ""
    while True:
        rem = dl - time.monotonic()
        if rem <= 0:
            raise TimeoutError("GEN timeout")
        raw = q.get(timeout=rem)
        if raw is None:
            raise RuntimeError("EOF during GEN")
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
    }


def run_strata_case(
    strata_exe: Path,
    model: Path,
    ple_path: Path,
    mtp_path: Path,
    llama_bin: Path,
    gpu2: bool,
    kv: str | None,
    max_ctx: int,
    spec_k: int,
    tok: Tokenizer,
    do_3k: bool = False,
    do_7k: bool = False,
    do_14k: bool = False,
) -> dict[str, Any]:
    devs = "0,1" if gpu2 else "0"
    cmd = [
        str(strata_exe), "--serve",
        "--model", str(model),
        "--ple-gguf", str(ple_path),
        "--ple-io", "mmap",
        "--device", "0",
        "--elastic", "off",
        "--embed-host", "on",
        "--max-ctx", str(max_ctx),
    ]
    if kv is not None:
        cmd += ["--kv", kv]
    if gpu2:
        cmd += ["--gpu2", "1"]
    if spec_k > 0:
        cmd += ["--mtp", str(mtp_path), "--spec", str(spec_k)]
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", env=make_env(devs, llama_bin),
    )
    q: queue.Queue[str | None] = queue.Queue()
    out_boot: list[str] = []
    err_lines: list[str] = []
    assert proc.stdout is not None and proc.stderr is not None
    threading.Thread(target=lambda: [err_lines.append(l.rstrip()) for l in proc.stderr], daemon=True).start()

    def reader() -> None:
        for l in proc.stdout:  # type: ignore[union-attr]
            if len(out_boot) < 80:
                out_boot.append(l.rstrip())
            q.put(l)
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    try:
        dl = time.monotonic() + 240.0
        while True:
            rem = dl - time.monotonic()
            if rem <= 0:
                raise TimeoutError("READY timeout")
            raw = q.get(timeout=rem)
            if raw is None:
                raise RuntimeError("Exited before READY:\n" + "\n".join(err_lines[-25:] + out_boot[-20:]))
            if raw.strip().startswith("READY"):
                break
        load_s = round(time.perf_counter() - t0, 1)
        boot_txt = "\n".join(out_boot + err_lines)
        m_exp = re.search(r"experts:\s*(\d+)\s*in VRAM.*?,\s*(\d+)\s*in pinned host", boot_txt)
        m_kv = re.search(r"\bkv=([a-z0-9_]+)", boot_txt)
        m_chunk = re.search(r"\bchunk=(\d+)", boot_txt)
        m_res = re.search(r"WDDM VRAM headroom \+(\d+) MiB \(reserve now (\d+) MiB", boot_txt)
        auto_kv_msg = "auto-selected --kv k8v4" in boot_txt

        warm_ids = [151644, 872, 198, 13048, 151645, 198, 151644, 77091, 198]
        send_gen(proc, q, warm_ids, 8)
        base = [760, 1185, 311, 2088, 13, 358, 1265, 624, 576, 1210, 374, 264, 1660, 315, 279, 1084]
        pp512_ids = ([151644, 872, 198, 1000] + (base * 32))[:507] + [151645, 198, 151644, 77091, 198]
        tg_ids = [151644, 872, 198, 3923, 374, 264, 6502, 24098, 30, 151645, 198, 151644, 77091, 198]
        r512 = send_gen(proc, q, pp512_ids, 4)
        rtg = send_gen(proc, q, tg_ids, 128)
        res: dict[str, Any] = {
            "load_s": load_s,
            "vram_exp": int(m_exp.group(1)) if m_exp else -1,
            "host_exp": int(m_exp.group(2)) if m_exp else -1,
            "chunk": int(m_chunk.group(1)) if m_chunk else -1,
            "wddm_reserve_mib": int(m_res.group(2)) if m_res else None,
            "kv_effective": m_kv.group(1) if m_kv else (kv or "fp16"),
            "auto_kv": auto_kv_msg,
            "pp512": round(r512["pp_tps"], 1),
            "tg128": round(rtg["dec_tps"], 2),
        }
        for flag, memo, needles, key, max_new, tmo in (
            (do_3k, LONG_3K_MEMO, NEEDLES_3K, "long_3k", 300, 300.0),
            (do_7k, LONG_7K_MEMO, NEEDLES_7K, "ctx_8k", 256, 300.0),
            (do_14k, LONG_14K_MEMO, NEEDLES_14K, "ctx_16k", 256, 360.0),
        ):
            if flag:
                chat = f"<|im_start|>user\n{memo}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ids = tok.encode(chat).ids
                rr = send_gen(proc, q, ids, max_new, timeout_s=tmo)
                txt = tok.decode(rr["out_ids"], skip_special_tokens=True)
                sc = score_memo(txt, needles)
                sc["prompt_toks"] = len(ids)
                sc["pp_tps"] = round(rr["pp_tps"], 1)
                sc["gen_tps"] = round(rr["dec_tps"], 2)
                res[key] = sc
        return res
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


def run_llama_bench(llama_bin: Path, shard1: Path, gpu2: bool, ctk: str, ctv: str, pp_list: str = "512,4096", reps: int = 3) -> dict[str, Any]:
    devs = "0,1" if gpu2 else "0"
    cmd = [
        str(llama_bin / "llama-bench.exe"), "-m", str(shard1),
        "-p", pp_list, "-n", "128", "-fa", "1", "-ctk", ctk, "-ctv", ctv, "-r", str(reps),
    ]
    if gpu2:
        cmd += ["-sm", "layer"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=make_env(devs, llama_bin), timeout=360)
    out: dict[str, Any] = {"rc": p.returncode}
    for ln in (p.stdout + "\n" + p.stderr).splitlines():
        if not ln.strip().startswith("|"):
            continue
        m = re.search(r"\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)\s*[±+\-]+\s*([0-9.]+)", ln)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def run_llama_ppl(llama_bin: Path, shard1: Path, wt2_raw: Path, gpu2: bool, ctk: str, ctv: str) -> dict[str, Any]:
    devs = "0,1" if gpu2 else "0"
    cmd = [
        str(llama_bin / "llama-perplexity.exe"), "-m", str(shard1), "-f", str(wt2_raw),
        "-c", "512", "--chunks", "60", "-fa", "1", "-ctk", ctk, "-ctv", ctv, "-ngl", "99",
    ]
    if gpu2:
        cmd += ["-sm", "layer"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=make_env(devs, llama_bin), timeout=300)
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", p.stdout + "\n" + p.stderr)
    return {
        "rc": p.returncode,
        "ppl": float(m.group(1)) if m else None,
        "stderr": float(m.group(2)) if m else None,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def run_llama_memo(llama_bin: Path, shard1: Path, gpu2: bool, ctk: str, ctv: str, ctx: int, n_gen: int, prompt_file: Path, needles: list[str]) -> dict[str, Any]:
    devs = "0,1" if gpu2 else "0"
    cmd = [
        str(llama_bin / "llama-cli.exe"), "-m", str(shard1), "-ngl", "99", "-fa", "1",
        "-ctk", ctk, "-ctv", ctv, "-c", str(ctx), "-n", str(n_gen),
        "--reasoning-budget", "0", "--temp", "0", "--no-display-prompt", "-st",
        "-f", str(prompt_file),
    ]
    if gpu2:
        cmd += ["-sm", "layer"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=make_env(devs, llama_bin), timeout=360)
    raw = p.stdout
    after = raw.split("... (truncated)", 1)[-1] if "... (truncated)" in raw else raw
    after = after.split("[ Prompt:")[0].split("Exiting...")[0].strip()
    sc = score_memo(after, needles)
    m_spd = re.search(r"\[\s*Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s\s*\]", raw)
    sc["rc"] = p.returncode
    sc["pass"] = bool(sc["pass"] and p.returncode == 0)
    sc["pp_tps"] = float(m_spd.group(1)) if m_spd else 0.0
    sc["gen_tps"] = float(m_spd.group(2)) if m_spd else 0.0
    return sc


def main() -> None:
    ap = argparse.ArgumentParser(description="Run T-026 all-7 regular + 8K/16K context verification suite.")
    ap.add_argument("--strata-exe", required=True, help="Path to strata-q4-lite executable")
    ap.add_argument("--llama-bin", required=True, help="Directory containing llama-bench/cli/perplexity")
    ap.add_argument("--strata-dir", required=True, help="Directory containing v5 .strata files")
    ap.add_argument("--gguf-dir", required=True, help="Directory containing v5 GGUF variant folders")
    ap.add_argument("--ple", required=True, help="Path to Qwen4-35B-A3B-PLE-Q4_0.gguf")
    ap.add_argument("--mtp", required=True, help="Path to Qwen4-35B-A3B-MTP.strata")
    ap.add_argument("--wt2", required=True, help="Path to wikitext2_test.raw")
    ap.add_argument("--tokenizer", default=None, help="Optional path to tokenizer.json")
    ap.add_argument("--work-dir", default="./t026_prompts", help="Temp directory for generated memo prompt files")
    ap.add_argument("--out", default="./audits/t026_tuning_fa_kv4_all7.json", help="Output JSON path")
    ap.add_argument("--hardware", default="unspecified GPU", help="Hardware label written to JSON")
    ap.add_argument("--models", default="all", help="Comma-separated model keys or 'all'")
    args = ap.parse_args()

    strata_exe = Path(args.strata_exe)
    llama_bin = Path(args.llama_bin)
    strata_dir = Path(args.strata_dir)
    gguf_dir = Path(args.gguf_dir)
    ple_path = Path(args.ple)
    mtp_path = Path(args.mtp)
    wt2_raw = Path(args.wt2)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    p3 = work_dir / "prompt_3000.txt"
    p7 = work_dir / "prompt_7000.txt"
    p14 = work_dir / "prompt_14500.txt"
    p3.write_text(LONG_3K_MEMO, encoding="utf-8")
    p7.write_text(LONG_7K_MEMO, encoding="utf-8")
    p14.write_text(LONG_14K_MEMO, encoding="utf-8")

    tok = Tokenizer.from_file(str(find_tok(args.tokenizer)))
    t3 = len(tok.encode(LONG_3K_MEMO).ids)
    t7 = len(tok.encode(LONG_7K_MEMO).ids)
    t14 = len(tok.encode(LONG_14K_MEMO).ids)
    print(f"Prompt lengths: 3k={t3}, 7k={t7}, 14k={t14} tokens", flush=True)

    wanted = None if args.models == "all" else {s.strip() for s in args.models.split(",") if s.strip()}
    out: dict[str, Any] = {
        "ticket": "T-026",
        "hardware": args.hardware,
        "prompt_tokens": {"3k": t3, "7k": t7, "14k": t14},
        "models": {},
    }

    for key, s_name, g_dir, s_gpu2, l_gpu2, spec_k in MODELS:
        if wanted is not None and key not in wanted:
            continue
        s_path = strata_dir / s_name
        g_path = gguf_dir / g_dir / f"{g_dir}-00001-of-00002.gguf"
        print(f"\n================ T-026 {key} (s_gpu2={s_gpu2}, l_gpu2={l_gpu2}, spec={spec_k}) ================", flush=True)
        entry: dict[str, Any] = {"strata": {}, "llamacpp": {}}

        rp = run_strata_case(strata_exe, s_path, ple_path, mtp_path, llama_bin, s_gpu2, "k8v4", 8192, 0, tok)
        entry["strata"]["plain_k8v4_8k"] = rp

        for kv in ("fp16", "int8", "fp8", "k8v4", "q4_0"):
            do_long = kv in ("int8", "k8v4", "q4_0")
            entry["strata"][f"kv_{kv}_8k"] = run_strata_case(
                strata_exe, s_path, ple_path, mtp_path, llama_bin, s_gpu2, kv, 8192, spec_k, tok,
                do_3k=do_long, do_7k=do_long,
            )

        for kv_16, tag16 in [(None, "auto_16k"), ("q4_0", "kv_q4_0_16k"), ("int8", "kv_int8_16k")]:
            entry["strata"][tag16] = run_strata_case(
                strata_exe, s_path, ple_path, mtp_path, llama_bin, s_gpu2, kv_16, 16384, spec_k, tok, do_14k=True,
            )

        for ctk, ctv, tag in [("f16", "f16", "f16"), ("q8_0", "q8_0", "q8_0"), ("q8_0", "q4_0", "q8v4"), ("q4_0", "q4_0", "q4_0")]:
            entry["llamacpp"][f"bench_{tag}"] = run_llama_bench(llama_bin, g_path, l_gpu2, ctk, ctv, "512,4096", 3)

        for ctk, ctv, tag in [("q8_0", "q8_0", "q8_0"), ("q4_0", "q4_0", "q4_0")]:
            entry["llamacpp"][f"bench_ctx_{tag}"] = run_llama_bench(llama_bin, g_path, l_gpu2, ctk, ctv, "8192,16384", 2)

        entry["llamacpp"]["ppl_q8_0"] = run_llama_ppl(llama_bin, g_path, wt2_raw, l_gpu2, "q8_0", "q8_0")
        entry["llamacpp"]["ppl_q8v4"] = run_llama_ppl(llama_bin, g_path, wt2_raw, l_gpu2, "q8_0", "q4_0")
        entry["llamacpp"]["ppl_q4_0"] = run_llama_ppl(llama_bin, g_path, wt2_raw, l_gpu2, "q4_0", "q4_0")

        entry["llamacpp"]["long_3k_q8_0"] = run_llama_memo(llama_bin, g_path, l_gpu2, "q8_0", "q8_0", 4096, 300, p3, NEEDLES_3K)
        entry["llamacpp"]["long_3k_q4_0"] = run_llama_memo(llama_bin, g_path, l_gpu2, "q4_0", "q4_0", 4096, 300, p3, NEEDLES_3K)
        entry["llamacpp"]["ctx_8k_q8_0"] = run_llama_memo(llama_bin, g_path, l_gpu2, "q8_0", "q8_0", 8192, 256, p7, NEEDLES_7K)
        entry["llamacpp"]["ctx_8k_q4_0"] = run_llama_memo(llama_bin, g_path, l_gpu2, "q4_0", "q4_0", 8192, 256, p7, NEEDLES_7K)
        entry["llamacpp"]["ctx_16k_q8_0"] = run_llama_memo(llama_bin, g_path, l_gpu2, "q8_0", "q8_0", 16384, 256, p14, NEEDLES_14K)
        entry["llamacpp"]["ctx_16k_q4_0"] = run_llama_memo(llama_bin, g_path, l_gpu2, "q4_0", "q4_0", 16384, 256, p14, NEEDLES_14K)

        if key == "fast_mix":
            smokes: dict[str, Any] = {}
            for ctk, ctv, tag in [
                ("bf16", "bf16", "bf16"), ("q5_0", "q5_0", "q5_0"), ("q5_1", "q5_1", "q5_1"),
                ("q4_1", "q4_1", "q4_1"), ("f16", "q8_0", "f16_q8"), ("q8_0", "f16", "q8_f16"),
            ]:
                smokes[tag] = run_llama_bench(llama_bin, g_path, False, ctk, ctv, "512", 2)
            entry["llamacpp"]["fa_extra_smokes"] = smokes

        out["models"][key] = entry
        out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"  saved {key}", flush=True)

    failures: list[str] = []
    for mk, entry in out["models"].items():
        for sk, sv in entry["strata"].items():
            for memo_k in ("long_3k", "ctx_8k", "ctx_16k"):
                if memo_k in sv and not sv[memo_k].get("pass", False):
                    failures.append(f"{mk}.strata.{sk}.{memo_k}: pass=False needles={sv[memo_k].get('needles')}")
        for lk, lv in entry["llamacpp"].items():
            if lk.startswith(("bench_", "long_3k_", "ctx_8k_", "ctx_16k_")):
                if lv.get("rc", 1) != 0:
                    failures.append(f"{mk}.llamacpp.{lk}: rc={lv.get('rc')}")
                if lk.startswith(("long_3k_", "ctx_8k_", "ctx_16k_")) and not lv.get("pass", False):
                    failures.append(f"{mk}.llamacpp.{lk}: pass=False needles={lv.get('needles')}")
            elif lk.startswith("ppl_"):
                if lv.get("rc", 1) != 0 or lv.get("ppl") is None:
                    failures.append(f"{mk}.llamacpp.{lk}: rc={lv.get('rc')} ppl={lv.get('ppl')}")
            elif lk == "fa_extra_smokes":
                for smk, smv in lv.items():
                    if smv.get("rc", 1) != 0:
                        failures.append(f"{mk}.llamacpp.fa_extra_smokes.{smk}: rc={smv.get('rc')}")

    print(f"\nSAVED {out_json}", flush=True)
    if failures:
        print(f"FAILED CHECKS ({len(failures)}):", file=sys.stderr, flush=True)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
