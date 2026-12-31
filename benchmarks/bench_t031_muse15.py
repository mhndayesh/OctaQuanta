#!/usr/bin/env python3
"""Reproducible T-031 Muse-Glimmer-1.5-30B benchmark & quality suite.

Runs sequentially across all 5 OctaQuanta Muse 1.5 variants
(e8p12, qtip25, qtip_mix, qtip30, s4k) in BOTH engines:
  - octaquanta-llama.cpp (GGUF v3, Flash Attention, 1-GPU & 2-GPU layer split)
  - Strata-odce8 v2 (.strata v2, 1-GPU with --embed-host on)

Explicitly polls Windows GPU Adapter Memory (Dedicated VRAM + WDDM Shared spill)
during every benchmark run, and verifies WikiText-2 60x512 PPL, coding prompt,
3K/8K 5-needle retrieval, graph=on/off parity, and Qwen4 v1.1 MoE zero-regression.

Zero personal paths are hardcoded; pass paths via CLI flags.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

ALL_VARIANTS = ["e8p12", "qtip25", "qtip_mix", "qtip30", "s4k"]

_MEMO_FILLER = (
    "Section {i}: Routine subsystem telemetry indicates nominal operating margins across the primary dispatch queue. "
    "Memory controller utilization remained steady during sustained synthetic sweeps with balanced channel interleaving "
    "and predictable latency distributions across all active compute partitions. Firmware watchdogs logged zero unexpected "
    "resets, and host-device DMA completion rings maintained healthy watermark levels throughout the validation window. "
    "Configuration audits confirmed identical compiler flags, deterministic random seeds, and verified checksum manifests "
    "across staging nodes prior to archive promotion.\n"
)
PROMPT_ANCHOR = "Write a concise 3-sentence executive summary of the memo."
CODING_PROMPT = (
    "Write a concise Python function `merge_intervals(intervals)` that merges overlapping "
    "[start, end] integer intervals and handles empty lists and unsorted inputs."
)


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
            parts.append(f"Important Program Note: The internal project codename is {codename}.\n")
        elif i == p2:
            parts.append(f"Hardware Safety Constraint: The continuous thermal cap must never exceed {thermal} C.\n")
        elif i == p3:
            parts.append(f"Streaming Design Parameter: Each ring buffer size is {ring_kb} KB in pinned host memory.\n")
        elif i == p4:
            parts.append(f"Fault Recovery Requirement: The fail-safe timeout is {timeout_ms} ms before queue drain.\n")
        elif i == p5:
            parts.append(f"Archive Integrity Token: Every release bundle embeds checksum salt {salt}.\n")
    parts.append(
        "\nQuestions:\n"
        "1. List the exact 5 values from the memo for: project codename, thermal cap, ring buffer size, fail-safe timeout, and checksum salt.\n"
        f"2. {PROMPT_ANCHOR}"
    )
    return "".join(parts)


LONG_3K_MEMO = build_memo(34, "HELIOS-742", "83.5", "4096", "17.5", "NOVA-9183")
NEEDLES_3K = ["HELIOS-742", "83.5", "4096 KB", "17.5 ms", "NOVA-9183"]

LONG_8K_MEMO = build_memo(88, "ORION-881", "79.2", "8192", "14.2", "VORTEX-4041")
NEEDLES_8K = ["ORION-881", "79.2", "8192 KB", "14.2 ms", "VORTEX-4041"]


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


def extract_llama_cli_response(raw: str) -> str:
    text = raw
    if "[End thinking]" in text:
        text = text.split("[End thinking]", 1)[1]
    elif "[Start thinking]" in text:
        text = text.split("[Start thinking]", 1)[1]
    elif "\n> " in text:
        text = text.rsplit("\n> ", 1)[1]
    for marker in ("[ Prompt:", "\nExiting..."):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip()


def score_memo(text: str, needles: list[str], rc: int, is_llama_cli: bool = False) -> dict[str, Any]:
    body = extract_llama_cli_response(text) if is_llama_cli else text
    hits = []
    for nd in needles:
        if nd and nd[0].isdigit():
            pat = rf"(?<![0-9.]){re.escape(nd)}(?![0-9])"
        else:
            pat = rf"(?<![A-Za-z0-9_-]){re.escape(nd)}(?![A-Za-z0-9_-])"
        if re.search(pat, body):
            hits.append(nd)
    loop = has_repetition_loop(body)
    echo = (PROMPT_ANCHOR in body) and ("[End thinking]" in text if is_llama_cli else False)
    ok = (rc == 0) and (len(hits) == len(needles)) and (not loop) and (not echo)
    return {
        "rc": rc,
        "hits": hits,
        "hit_count": len(hits),
        "total_needles": len(needles),
        "loop": loop,
        "echo": echo,
        "pass": ok,
        "sample": body[:320],
    }


def sanitize_text(s: str) -> str:
    home = str(Path.home())
    if home:
        s = s.replace(home, "<HOME>")
        s = s.replace(home.replace("\\", "/"), "<HOME>")
    return s


class GpuMemMonitor:
    """Polls Windows GPUAdapterMemory counters for Peak Dedicated & Shared VRAM (GB)."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peaks: dict[str, dict[str, float]] = {}

    def _poll_once(self) -> None:
        if os.name != "nt":
            return
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            (
                "Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory "
                "-ErrorAction SilentlyContinue | "
                "Select-Object Name,DedicatedUsage,SharedUsage | ConvertTo-Json -Compress"
            ),
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
            if r.returncode != 0 or not r.stdout.strip():
                return
            data = json.loads(r.stdout.strip())
            rows = data if isinstance(data, list) else [data]
            for row in rows:
                name = str(row.get("Name", ""))
                ded = float(row.get("DedicatedUsage", 0) or 0) / (1024.0 ** 3)
                shr = float(row.get("SharedUsage", 0) or 0) / (1024.0 ** 3)
                cur = self.peaks.setdefault(name, {"ded_gb": 0.0, "shared_gb": 0.0})
                if ded > cur["ded_gb"]:
                    cur["ded_gb"] = round(ded, 3)
                if shr > cur["shared_gb"]:
                    cur["shared_gb"] = round(shr, 3)
        except (OSError, subprocess.SubprocessError, ValueError, TypeError):
            return

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._stop.clear()
        self.peaks = {}
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=6)
        max_ded = max((v["ded_gb"] for v in self.peaks.values()), default=0.0)
        max_shr = max((v["shared_gb"] for v in self.peaks.values()), default=0.0)
        return {
            "adapters": self.peaks,
            "max_adapter_ded_gb": round(max_ded, 3),
            "max_adapter_shared_gb": round(max_shr, 3),
        }


def make_env(devices: str, rocm_bins: list[str], llama_bin: Path) -> dict[str, str]:
    env = os.environ.copy()
    bins = list(rocm_bins) + [str(llama_bin)]
    env["PATH"] = os.pathsep.join(bins) + os.pathsep + env.get("PATH", "")
    env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    env["HIP_VISIBLE_DEVICES"] = devices
    for k in list(env.keys()):
        if k.startswith(("STRATA_", "ODCE8_")):
            env.pop(k, None)
    return env


def run_monitored(
    cmd: list[str],
    env: dict[str, str],
    log_path: Path | None = None,
    timeout_s: int = 900,
    stdin_text: str | None = "",
) -> tuple[int, str, dict[str, Any]]:
    mon = GpuMemMonitor(interval_s=0.5)
    mon.start()
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            input=stdin_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        rc = proc.returncode
        out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    except subprocess.TimeoutExpired as exc:
        rc = 124
        out = f"TIMEOUT after {timeout_s}s\n{exc.stdout or ''}\n{exc.stderr or ''}"
    finally:
        vram = mon.stop()
    dt = round(time.monotonic() - t0, 2)
    vram["wall_s"] = dt
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(sanitize_text(out), encoding="utf-8")
    return rc, out, vram


def parse_llama_bench_md(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if "|" not in line:
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 2:
            continue
        test_name = cols[-2]
        val_str = cols[-1]
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*±", val_str)
        if m and (test_name.startswith(("pp", "tg"))):
            out[test_name] = float(m.group(1))
    return out


def parse_strata_line(text: str) -> dict[str, Any]:
    res: dict[str, Any] = {}
    m_pf = re.search(r"prefill\s+([0-9.]+)\s+s\s*\(([0-9.]+)\s+tok/s\)", text)
    if m_pf:
        res["prefill_s"] = float(m_pf.group(1))
        res["prefill_tps"] = float(m_pf.group(2))
    m_dec = re.search(r"(?:plain\s+)?decode\s+(\d+)\s+tokens\s+([0-9.]+)\s+s\s*\(([0-9.]+)\s+tok/s\)", text)
    if m_dec:
        res["decode_n"] = int(m_dec.group(1))
        res["decode_s"] = float(m_dec.group(2))
        res["decode_tps"] = float(m_dec.group(3))
    m_ids = re.search(r"^ids:\s*(.+)$", text, flags=re.MULTILINE)
    if m_ids:
        res["ids"] = [int(x) for x in m_ids.group(1).strip().split()]
    m_vram = re.search(r"vram=([0-9.]+)\s*GB", text)
    if m_vram:
        res["reported_vram_gb"] = float(m_vram.group(1))
    m_kv = re.search(r"kv=([0-9.]+)\s*MiB", text)
    if m_kv:
        res["kv_mib"] = float(m_kv.group(1))
    return res


def make_ids_csv(n: int) -> str:
    return ",".join(str(1000 + (i * 37) % 50000) for i in range(1, n + 1))


def main() -> int:
    ap = argparse.ArgumentParser(description="T-031 Muse 1.5 reproducible benchmark suite")
    ap.add_argument("--checkpoints-dir", type=Path, required=True)
    ap.add_argument("--strata-bin", type=Path, required=True)
    ap.add_argument("--llama-bin", type=Path, required=True)
    ap.add_argument("--rocm-bin", action="append", default=[])
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--wikitext", type=Path, default=None)
    ap.add_argument("--qwen4-model", type=Path, default=None)
    ap.add_argument("--qwen4-ple", type=Path, default=None)
    ap.add_argument("--qwen4-mtp", type=Path, default=None)
    ap.add_argument("--variants", default=",".join(ALL_VARIANTS))
    ap.add_argument("--only", choices=["ppl", "1gpu", "2gpu", "quality", "qwen4_reg", "all"], default="all")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--logs-dir", type=Path, required=True)
    args = ap.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    args.logs_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(args.tokenizer))
    env1 = make_env("0", args.rocm_bin, args.llama_bin)
    env2 = make_env("0,1", args.rocm_bin, args.llama_bin)

    llama_bench = args.llama_bin / "llama-bench.exe"
    llama_cli = args.llama_bin / "llama-cli.exe"
    llama_ppl = args.llama_bin / "llama-perplexity.exe"

    results: dict[str, Any] = {
        "variants": variants,
        "ppl": {},
        "bench_1gpu": {},
        "bench_2gpu": {},
        "quality": {},
        "qwen4_reg": {},
        "failures": [],
    }

    def fail(tag: str, detail: str) -> None:
        results["failures"].append({"tag": tag, "detail": detail})
        print(f"[FAIL] {tag}: {detail}", flush=True)

    want_ppl = args.only in ("ppl", "all")
    want_1gpu = args.only in ("1gpu", "all")
    want_2gpu = args.only in ("2gpu", "all")
    want_qual = args.only in ("quality", "all")
    want_q4 = args.only in ("qwen4_reg", "all")

    ids512 = make_ids_csv(512)
    ids1024 = make_ids_csv(1024)
    ids2048 = make_ids_csv(2048)

    if want_ppl and args.wikitext is not None:
        for v in variants:
            gguf = args.checkpoints_dir / f"muse15_{v}.gguf"
            if not gguf.exists():
                fail(f"ppl/{v}", f"missing {gguf.name}")
                continue
            print(f"=== PPL 60x512: {v} ===", flush=True)
            cmd = [
                str(llama_ppl), "-m", str(gguf), "-f", str(args.wikitext),
                "-ngl", "99", "-fa", "1", "-ot", "token_embd.weight=CPU",
                "-c", "512", "--chunks", "60",
            ]
            rc, out, vram = run_monitored(cmd, env1, args.logs_dir / f"ppl_{v}.log", timeout_s=1200)
            m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", out)
            if rc != 0 or not m:
                fail(f"ppl/{v}", f"rc={rc} no PPL parsed")
            else:
                results["ppl"][v] = {"ppl": float(m.group(1)), "stderr": float(m.group(2)), "vram": vram}
                print(f"  PPL={m.group(1)} +/- {m.group(2)} (ded={vram['max_adapter_ded_gb']}GB, shr={vram['max_adapter_shared_gb']}GB)", flush=True)

    if want_1gpu:
        for v in variants:
            gguf = args.checkpoints_dir / f"muse15_{v}.gguf"
            strata = args.checkpoints_dir / f"muse15_{v}.strata"
            entry: dict[str, Any] = {"llama_cpp": {}, "strata_v2": {}}
            results["bench_1gpu"][v] = entry

            if gguf.exists():
                print(f"=== 1-GPU llama.cpp: {v} ===", flush=True)
                for tag, extra in [
                    ("fp16_std", ["-ot", "token_embd.weight=CPU", "-p", "512,1024,2048", "-n", "128", "-r", "2"]),
                    ("q8kv_8k", ["-ot", "token_embd.weight=CPU", "-ctk", "q8_0", "-ctv", "q8_0", "-p", "512", "-n", "64", "-d", "8192", "-r", "1"]),
                ]:
                    cmd = [str(llama_bench), "-m", str(gguf), "-ngl", "99", "-fa", "1", "-o", "md", *extra]
                    rc, out, vram = run_monitored(cmd, env1, args.logs_dir / f"1gpu_llama_{v}_{tag}.log", timeout_s=600)
                    parsed = parse_llama_bench_md(out)
                    entry["llama_cpp"][tag] = {"rc": rc, "metrics": parsed, "vram": vram}
                    if rc != 0 or not parsed:
                        fail(f"1gpu_llama/{v}/{tag}", f"rc={rc}")
                    else:
                        print(f"  {tag}: {parsed} (ded={vram['max_adapter_ded_gb']}GB, shr={vram['max_adapter_shared_gb']}GB)", flush=True)
                if v == "s4k":
                    cmd = [str(llama_bench), "-m", str(gguf), "-ngl", "99", "-fa", "1", "-p", "512", "-n", "64", "-r", "1", "-o", "md"]
                    rc, out, vram = run_monitored(cmd, env1, args.logs_dir / f"1gpu_llama_{v}_all_gpu_spill.log", timeout_s=600)
                    entry["llama_cpp"]["all_gpu_spill"] = {"rc": rc, "metrics": parse_llama_bench_md(out), "vram": vram}
            else:
                fail(f"1gpu_llama/{v}", f"missing {gguf.name}")

            if strata.exists():
                print(f"=== 1-GPU Strata-odce8 v2: {v} ===", flush=True)
                for tag, ids_csv, gen, kv_flag, wmma in [
                    ("ctx512_fp16_wmma1", ids512, "128", "fp16", "1"),
                    ("ctx1024_fp16_wmma1", ids1024, "16", "fp16", "1"),
                    ("ctx2048_fp16_wmma1", ids2048, "64", "fp16", "1"),
                    ("ctx512_int8_wmma1", ids512, "64", "int8", "1"),
                ]:
                    e = dict(env1)
                    e["STRATA_V2_DENSE_WMMA"] = wmma
                    cmd = [str(args.strata_bin), "--model", str(strata), "--embed-host", "on", "--kv", kv_flag, "--ids", ids_csv, "--gen", gen, "--temp", "0"]
                    rc, out, vram = run_monitored(cmd, e, args.logs_dir / f"1gpu_strata_{v}_{tag}.log", timeout_s=600)
                    parsed = parse_strata_line(out)
                    entry["strata_v2"][tag] = {"rc": rc, "metrics": parsed, "vram": vram}
                    if rc != 0 or "decode_tps" not in parsed:
                        fail(f"1gpu_strata/{v}/{tag}", f"rc={rc}")
                    else:
                        print(f"  {tag}: pp={parsed.get('prefill_tps')} tg={parsed.get('decode_tps')} (ded={vram['max_adapter_ded_gb']}GB, shr={vram['max_adapter_shared_gb']}GB)", flush=True)

                # Graph=on vs off parity check (64 tokens)
                e_on = dict(env1)
                e_off = dict(env1)
                e_off["STRATA_V2_NO_GRAPH"] = "1"
                rc1, o1, _ = run_monitored([str(args.strata_bin), "--model", str(strata), "--embed-host", "on", "--ids", ids512, "--gen", "64", "--temp", "0"], e_on, timeout_s=300)
                rc2, o2, _ = run_monitored([str(args.strata_bin), "--model", str(strata), "--embed-host", "on", "--ids", ids512, "--gen", "64", "--temp", "0"], e_off, timeout_s=300)
                p1, p2 = parse_strata_line(o1), parse_strata_line(o2)
                match = (rc1 == 0 and rc2 == 0 and p1.get("ids") and p1.get("ids") == p2.get("ids"))
                entry["strata_v2"]["graph_parity_64"] = {"match": bool(match), "rc_on": rc1, "rc_off": rc2}
                if not match:
                    fail(f"1gpu_strata/{v}/graph_parity", f"rc1={rc1} rc2={rc2}")

                if v in ("qtip30", "s4k"):
                    e0 = dict(env1)
                    e0["STRATA_V2_DENSE_WMMA"] = "0"
                    cmd = [str(args.strata_bin), "--model", str(strata), "--embed-host", "on", "--kv", "fp16", "--ids", ids512, "--gen", "64", "--temp", "0"]
                    rc, out, vram = run_monitored(cmd, e0, args.logs_dir / f"1gpu_strata_{v}_ctx512_fp16_wmma0.log", timeout_s=600)
                    entry["strata_v2"]["ctx512_fp16_wmma0"] = {"rc": rc, "metrics": parse_strata_line(out), "vram": vram}
            else:
                fail(f"1gpu_strata/{v}", f"missing {strata.name}")

    if want_2gpu:
        for v in variants:
            gguf = args.checkpoints_dir / f"muse15_{v}.gguf"
            if not gguf.exists():
                fail(f"2gpu_llama/{v}", f"missing {gguf.name}")
                continue
            print(f"=== 2-GPU llama.cpp (-sm layer -ts 1,1): {v} ===", flush=True)
            entry2: dict[str, Any] = {}
            for tag, extra in [
                ("std", ["-p", "512,2048", "-n", "128", "-r", "2"]),
                ("ctx8k_q8kv", ["-ctk", "q8_0", "-ctv", "q8_0", "-p", "512", "-n", "64", "-d", "8192", "-r", "1"]),
                ("ctx16k_q8kv", ["-ctk", "q8_0", "-ctv", "q8_0", "-p", "512", "-n", "64", "-d", "16384", "-r", "1"]),
            ]:
                cmd = [str(llama_bench), "-m", str(gguf), "-ngl", "99", "-fa", "1", "-sm", "layer", "-ts", "1/1", "-o", "md", *extra]
                rc, out, vram = run_monitored(cmd, env2, args.logs_dir / f"2gpu_llama_{v}_{tag}.log", timeout_s=600)
                parsed = parse_llama_bench_md(out)
                entry2[tag] = {"rc": rc, "metrics": parsed, "vram": vram}
                if rc != 0 or not parsed:
                    fail(f"2gpu_llama/{v}/{tag}", f"rc={rc}")
                else:
                    print(f"  {tag}: {parsed} (max_ded={vram['max_adapter_ded_gb']}GB, max_shr={vram['max_adapter_shared_gb']}GB)", flush=True)
            results["bench_2gpu"][v] = entry2

    if want_qual:
        for v in variants:
            gguf = args.checkpoints_dir / f"muse15_{v}.gguf"
            strata = args.checkpoints_dir / f"muse15_{v}.strata"
            qentry: dict[str, Any] = {"llama_cpp": {}, "strata_v2": {}}
            results["quality"][v] = qentry
            if gguf.exists():
                print(f"=== Quality llama.cpp: {v} ===", flush=True)
                for mtag, prompt, needles, ctx in [
                    ("memo_3k", LONG_3K_MEMO, NEEDLES_3K, "4096"),
                    ("memo_8k", LONG_8K_MEMO, NEEDLES_8K, "10240"),
                ]:
                    pfile = args.logs_dir / f"_prompt_{mtag}.txt"
                    pfile.write_text(prompt, encoding="utf-8")
                    cmd = [
                        str(llama_cli), "-m", str(gguf), "-ngl", "99", "-fa", "1",
                        "-ot", "token_embd.weight=CPU", "-ctk", "q8_0", "-ctv", "q8_0",
                        "-c", ctx, "-n", "512", "--temp", "0", "--reasoning-effort", "low",
                        "-st", "--no-display-prompt", "-f", str(pfile),
                    ]
                    rc, out, vram = run_monitored(cmd, env1, args.logs_dir / f"qual_llama_{v}_{mtag}.log", timeout_s=600)
                    sc = score_memo(out, needles, rc, is_llama_cli=True)
                    sc["vram"] = vram
                    qentry["llama_cpp"][mtag] = sc
                    if not sc["pass"]:
                        fail(f"qual_llama/{v}/{mtag}", f"hits={sc['hit_count']}/{sc['total_needles']} loop={sc['loop']} rc={rc}")
                    else:
                        print(f"  llama {mtag}: {sc['hit_count']}/{sc['total_needles']} PASS", flush=True)
                pfile_code = args.logs_dir / "_prompt_coding.txt"
                pfile_code.write_text(CODING_PROMPT, encoding="utf-8")
                cmd_code = [
                    str(llama_cli), "-m", str(gguf), "-ngl", "99", "-fa", "1",
                    "-ot", "token_embd.weight=CPU", "-c", "2048", "-n", "512", "--temp", "0",
                    "--reasoning-effort", "low", "-st", "--no-display-prompt", "-f", str(pfile_code),
                ]
                rc, out, _ = run_monitored(cmd_code, env1, args.logs_dir / f"qual_llama_{v}_coding.log", timeout_s=300)
                code_body = extract_llama_cli_response(out)
                ok_code = (rc == 0) and ("def merge_intervals" in code_body) and (not has_repetition_loop(code_body))
                qentry["llama_cpp"]["coding"] = {"rc": rc, "pass": ok_code}
                if not ok_code:
                    fail(f"qual_llama/{v}/coding", f"rc={rc}")
                else:
                    print("  llama coding: PASS", flush=True)

            if strata.exists():
                print(f"=== Quality Strata-odce8 v2: {v} ===", flush=True)
                for mtag, prompt, needles in [
                    ("memo_3k", LONG_3K_MEMO, NEEDLES_3K),
                ]:
                    pids = ",".join(str(i) for i in tok.encode(prompt).ids)
                    cmd = [str(args.strata_bin), "--model", str(strata), "--embed-host", "on", "--kv", "int8", "--max-ctx", "8192", "--ids", pids, "--gen", "320", "--temp", "0"]
                    rc, out, vram = run_monitored(cmd, env1, args.logs_dir / f"qual_strata_{v}_{mtag}.log", timeout_s=600)
                    parsed = parse_strata_line(out)
                    gen_text = tok.decode(parsed.get("ids", [])) if parsed.get("ids") else ""
                    sc = score_memo(gen_text, needles, rc, is_llama_cli=False)
                    sc["vram"] = vram
                    qentry["strata_v2"][mtag] = sc
                    if not sc["pass"]:
                        fail(f"qual_strata/{v}/{mtag}", f"hits={sc['hit_count']}/{sc['total_needles']} loop={sc['loop']} rc={rc}")

    if want_q4 and args.qwen4_model and args.qwen4_ple and args.qwen4_mtp:
        print("=== Qwen4 v1.1 MoE Zero-Regression Check ===", flush=True)
        cmd = [
            str(args.strata_bin), "--model", str(args.qwen4_model),
            "--ple-gguf", str(args.qwen4_ple), "--mtp", str(args.qwen4_mtp),
            "--spec", "2", "--ids", ids2048, "--gen", "128", "--temp", "0",
        ]
        rc, out, vram = run_monitored(cmd, env1, args.logs_dir / "qwen4_moe_regression.log", timeout_s=300)
        ok_q4 = (rc == 0) and ("IDENTICAL" in out)
        results["qwen4_reg"] = {"rc": rc, "pass": ok_q4, "vram": vram, "tail": out.splitlines()[-4:]}
        if not ok_q4:
            fail("qwen4_reg", f"rc={rc}")

    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {args.out_json} | failures={len(results['failures'])}", flush=True)
    return 1 if results["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
