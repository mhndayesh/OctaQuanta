"""
bench_qwen4_v5_all4.py
======================
Apples-to-apples end-to-end benchmark runner for T-020 Tier 2 (`v5`)
`Qwen4-35B-A3B` models across BOTH `Strata-odce8` (1x RX 9070 XT, auto-enabled
defaults) and `octaquanta-llama.cpp` (`build-hip-win-t2`, auto-enabled defaults):
  - Strata: `--info` check, plain & MTP(k=2) 16Q accuracy + pp128/pp512/tg128/avg16
  - llama.cpp:
      * WikiText-2 raw test PPL (60 x 512, second-half tokens)
      * llama-cli quick smoke test ("What is 2 + 3? Answer with just the number.")
      * llama-bench (`pp128`, `pp512`, `tg128`) for BOTH `Q5_K blk.40` and calibrated `_mtp25`
      * llama-speculative-simple (`MTP n=2`) speed & acceptance % for BOTH `Q5_K blk.40` and `_mtp25`

Zero personal paths written into the output JSON.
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
from typing import Any, Dict, List, Optional

from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
ENH_ROOT = REPO_ROOT.parent
MAIN_ROOT = Path(os.environ.get("OCTAQUANTA_MAIN_ROOT", str(ENH_ROOT.parent / "ODC - OCTAQUANTA")))
ALIGN_ROOT = Path(os.environ.get("OCTAQUANTA_ALIGN_ROOT", str(ENH_ROOT.parent / "odc allginment")))

if (ALIGN_ROOT / "alignment").exists():
    sys.path.insert(0, str(ALIGN_ROOT / "alignment"))

from bench_dual_gpu_concurrency_and_prompts import PROMPT_SUITE
from bench_qwen4_all5_vs_gguf import SPEED_PROMPT, TARGET_IDS, _eval_records, _strip_think

STRATA_BIN = Path(os.environ.get("STRATA_BIN", str(MAIN_ROOT / "Strata-odce8" / "build-q4lite-hip-win" / "strata-q4-lite.exe")))
LLAMA_BIN_DIR = Path(os.environ.get("LLAMA_BIN_DIR", str(ALIGN_ROOT / "third_party" / "llama.cpp" / "build-hip-win-t2" / "bin")))
PLE_PATH = Path(os.environ.get("OCTAQUANTA_PLE_GGUF", str(MAIN_ROOT / "checkpoints" / "strata_v2" / "Qwen4-35B-A3B-PLE-Q4_0.gguf")))
MTP_PATH = Path(os.environ.get("OCTAQUANTA_MTP_STRATA", str(MAIN_ROOT / "checkpoints" / "strata_v2" / "Qwen4-35B-A3B-MTP.strata")))
WT2_RAW = Path(os.environ.get("OCTAQUANTA_WT2_RAW", str(REPO_ROOT / "wikitext2_test.raw")))
CKPT_STRATA = ENH_ROOT / "checkpoints" / "strata_v5"
CKPT_GGUF = ENH_ROOT / "checkpoints" / "gguf_v5"
OUT_JSON = REPO_ROOT / "audits" / "t020_qwen4_v5_all4_bench.json"

VARIANTS = {
    "mix": ("qwen4_v5_mix_e8p12_qtip30", "0", False),
    "e8p12": ("qwen4_v5_e8p12", "0", False),
    "qtip25": ("qwen4_v5_qtip25", "0", False),
    "qtip30": ("qwen4_v5_qtip30", "0,1", True),
}

SPEC_PROMPT = (
    "Explain in detail how a modern CPU branch predictor works, including "
    "branch history tables, two-level adaptive predictors, branch target buffers, "
    "and return address stacks. Be thorough and clear."
)


def _find_qwen4_tokenizer() -> Path:
    hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    for repo in ("models--nvidia--Qwen4-35B-A3B-NVFP4", "models--Qwen--Qwen4-35B-A3B-FP8"):
        matches = sorted((hub_root / repo).rglob("tokenizer.json")) if (hub_root / repo).exists() else []
        if matches:
            return matches[-1]
    raise FileNotFoundError("Could not locate Qwen4 tokenizer.json under ~/.cache/huggingface/hub")


def _rocm_env(devices: str) -> Dict[str, str]:
    env = os.environ.copy()
    sp = Path(sys.prefix) / "Lib" / "site-packages"
    rocm_bins = [str(bp) for bp in sorted(sp.glob("_rocm_sdk*/bin"))]
    if LLAMA_BIN_DIR.exists():
        rocm_bins.append(str(LLAMA_BIN_DIR))
    if rocm_bins:
        env["PATH"] = ";".join(rocm_bins) + ";" + env.get("PATH", "")
    env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    env["HIP_VISIBLE_DEVICES"] = devices
    # Ensure zero manual STRATA_*/ODCE8_* overrides so we measure real auto-enabled defaults
    for k in list(env.keys()):
        if k.startswith("STRATA_") or k.startswith("ODCE8_"):
            env.pop(k, None)
    return env


def _format_chat(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def _readline_deadline(
    stdout_q: "queue.Queue[Optional[str]]",
    deadline: float,
    label: str,
) -> Optional[str]:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"Timed out waiting for {label}")
    try:
        return stdout_q.get(timeout=remaining)
    except queue.Empty:
        raise TimeoutError(f"Timed out waiting for {label}")


def _send_gen(
    proc: subprocess.Popen,
    stdout_q: "queue.Queue[Optional[str]]",
    ids: List[int],
    max_new: int,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
) -> Dict[str, Any]:
    assert proc.stdin is not None and proc.stdout is not None
    id_csv = ",".join(str(x) for x in ids)
    proc.stdin.write(f"GEN {max_new} temperature={temperature:.4f} {id_csv}\n")
    proc.stdin.flush()

    deadline = time.monotonic() + float(timeout_s)
    out_ids: List[int] = []
    stat_line = ""
    done_line = ""
    while True:
        raw = _readline_deadline(stdout_q, deadline, "strata-q4-lite DONE")
        if raw is None or not raw:
            raise RuntimeError("strata-q4-lite exited unexpectedly during GEN")
        s = raw.strip()
        if s.startswith("T "):
            out_ids.append(int(s[2:].strip()))
        elif s.startswith("STAT "):
            stat_line = s
        elif s.startswith("DONE "):
            done_line = s
            break
        elif s.startswith("ERR "):
            raise RuntimeError(f"strata-q4-lite error: {s}")

    parts = done_line.split()
    made = int(parts[1])
    ptoks = int(parts[2])
    prompt_ms = float(parts[3])
    decode_ms = float(parts[4])
    reason = parts[5]
    reused = int(parts[8]) if len(parts) > 8 else 0
    m_dec = re.search(r"decode_tps=([0-9.]+)", stat_line)
    m_pp = re.search(r"prefill_tps=([0-9.]+)", stat_line)
    return {
        "out_ids": out_ids,
        "made": made,
        "prompt_tokens": ptoks,
        "prompt_ms": prompt_ms,
        "decode_ms": decode_ms,
        "reason": reason,
        "reused": reused,
        "decode_tps": float(m_dec.group(1)) if m_dec else (made / max(decode_ms / 1000.0, 1e-6)),
        "prefill_tps": float(m_pp.group(1)) if m_pp else (ptoks / max(prompt_ms / 1000.0, 1e-6)),
    }


def _bench_strata(
    tok: Tokenizer,
    model_path: Path,
    spec_k: int,
    vram_reserve: int = 1024,
    ready_timeout_s: float = 180.0,
    gen_timeout_s: float = 180.0,
) -> Dict[str, Any]:
    info_proc = subprocess.run(
        [str(STRATA_BIN), "--info", "--model", str(model_path)],
        capture_output=True, text=True, env=_rocm_env("0"), timeout=120,
    )
    info_ok = info_proc.returncode == 0 and "expert directory: ok" in (info_proc.stdout + info_proc.stderr).lower()
    if not info_ok:
        raise RuntimeError(f"Strata --info failed for {model_path.name}:\n{info_proc.stdout}\n{info_proc.stderr}")

    cmd = [
        str(STRATA_BIN), "--serve",
        "--model", str(model_path),
        "--ple-gguf", str(PLE_PATH),
        "--ple-io", "mmap",
        "--device", "0",
        "--elastic", "off",
        "--vram-reserve", str(vram_reserve),
        "--embed-host", "on",
        "--max-tokens", "512",
        "--max-ctx", "2048",
    ]
    if spec_k > 0:
        cmd += ["--mtp", str(MTP_PATH), "--spec", str(spec_k)]

    t_load0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", env=_rocm_env("0"),
    )
    stderr_lines: List[str] = []
    stdout_q: "queue.Queue[Optional[str]]" = queue.Queue()

    def _drain() -> None:
        assert proc.stderr is not None
        for ln in proc.stderr:
            stderr_lines.append(ln.rstrip())

    def _read_stdout() -> None:
        try:
            assert proc.stdout is not None
            for ln in proc.stdout:
                stdout_q.put(ln)
        finally:
            stdout_q.put(None)

    t_err = threading.Thread(target=_drain, daemon=True)
    t_out = threading.Thread(target=_read_stdout, daemon=True)
    t_err.start()
    t_out.start()
    info_lines: List[str] = []
    timed_out = False
    try:
        assert proc.stdout is not None and proc.stdin is not None
        ready_deadline = time.monotonic() + float(ready_timeout_s)
        while True:
            ln = _readline_deadline(stdout_q, ready_deadline, "strata-q4-lite READY")
            if ln is None or not ln:
                t_err.join(timeout=2.0)
                raise RuntimeError("strata-q4-lite exited before READY:\n" + "\n".join(stderr_lines[-40:]))
            s = ln.strip()
            info_lines.append(s)
            if s.startswith("READY "):
                break
        load_s = round(time.perf_counter() - t_load0, 2)
        joined = "\n".join(stderr_lines + info_lines)
        m_exp = re.search(r"experts:\s+(\d+)\s+in VRAM.*?(\d+)\s+in pinned host memory", joined)
        evram = int(m_exp.group(1)) if m_exp else -1
        ehost = int(m_exp.group(2)) if m_exp else -1

        _ = _send_gen(proc, stdout_q, tok.encode("The capital of France is").ids, max_new=8, timeout_s=gen_timeout_s)

        def bench_pp(n_toks: int, reps: int = 2) -> float:
            vals = []
            for r in range(reps):
                base = tok.encode(f"[RUN-{r}-{n_toks}] " + ("The quick brown fox jumps over the lazy dog. " * 70)).ids[:n_toks]
                res = _send_gen(proc, stdout_q, base, max_new=1, timeout_s=gen_timeout_s)
                if res["reused"] == 0 and res["prompt_ms"] > 0:
                    vals.append(res["prompt_tokens"] / (res["prompt_ms"] / 1000.0))
            return round(sum(vals) / max(1, len(vals)), 2)

        pp128 = bench_pp(128, reps=2)
        pp512 = bench_pp(512, reps=2)
        sp_res = _send_gen(proc, stdout_q, tok.encode(_format_chat(SPEED_PROMPT)).ids, max_new=128, timeout_s=gen_timeout_s)
        tg128 = round(sp_res["decode_tps"], 2)

        items = [p for p in PROMPT_SUITE if p["id"] in TARGET_IDS]
        clean_txts = []
        tot_toks, tot_ms = 0, 0.0
        for item in items:
            res = _send_gen(proc, stdout_q, tok.encode(_format_chat(item["prompt"])).ids, max_new=512, timeout_s=gen_timeout_s)
            clean_txts.append(_strip_think(tok.decode(res["out_ids"], skip_special_tokens=True)))
            tot_toks += res["made"]
            tot_ms += res["decode_ms"]
        ev = _eval_records(items, clean_txts)
        avg16 = round(tot_toks / max(tot_ms / 1000.0, 1e-6), 2)
        print(
            f"  [Strata spec_k={spec_k}] {ev['passed']}/{ev['total']} (loops={ev['loops']}) | "
            f"vram={evram}/{ehost} | pp128={pp128:.1f} | pp512={pp512:.1f} | tg128={tg128:.2f} | avg16={avg16:.2f}",
            flush=True,
        )
        return {
            "model": model_path.name,
            "size_gb": round(model_path.stat().st_size / 1e9, 3),
            "spec_k": spec_k,
            "load_s": load_s,
            "experts_vram": evram,
            "experts_host": ehost,
            "pp128": pp128,
            "pp512": pp512,
            "tg128": tg128,
            "avg16": avg16,
            "passed": ev["passed"],
            "total": ev["total"],
            "loops": ev["loops"],
        }
    except TimeoutError:
        timed_out = True
        raise
    finally:
        if timed_out:
            try:
                proc.kill()
                proc.wait(timeout=10)
            except Exception:
                pass
        else:
            try:
                if proc.stdin and proc.poll() is None:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    pass
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)


def _bench_llamacpp_ppl(shard1: Path, devices: str, multi_gpu: bool) -> Dict[str, Any]:
    cmd = [
        str(LLAMA_BIN_DIR / "llama-perplexity.exe"),
        "-m", str(shard1),
        "-f", str(WT2_RAW),
        "-c", "512", "--chunks", "60",
        "-ngl", "99", "-fa", "1",
    ]
    if multi_gpu:
        cmd += ["-sm", "layer"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, env=_rocm_env(devices), timeout=900)
    out = p.stdout + "\n" + p.stderr
    if p.returncode != 0:
        raise RuntimeError(f"llama-perplexity failed (rc={p.returncode}) for {shard1.name}:\n{out[-1500:]}")
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", out)
    if not m:
        raise RuntimeError(f"Could not parse PPL from output:\n{out[-1500:]}")
    res = {
        "ppl": float(m.group(1)),
        "ppl_std": float(m.group(2)),
        "chunks": 60,
        "ctx": 512,
        "devices": devices,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"  [PPL {shard1.name}] {res['ppl']:.4f} +/- {res['ppl_std']:.4f} ({res['elapsed_s']}s)", flush=True)
    return res


def _extract_llamacpp_smoke_answer(stdout: str, prompt: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", stdout)
    if prompt in text:
        text = text.rsplit(prompt, 1)[-1]
    else:
        kept: List[str] = []
        meta_re = re.compile(
            r"^\s*(?:Loading model|build\s*:|model\s*:|modalities\s*:|available commands:|/(?:exit|regen|clear|read)\b)",
            re.IGNORECASE,
        )
        for ln in text.splitlines():
            if re.search(r"[▄▀█]", ln) or meta_re.match(ln):
                continue
            kept.append(ln)
        text = "\n".join(kept)
    text = re.split(r"(?m)^\s*(?:\[\s*Prompt:|Exiting\.\.\.)", text, maxsplit=1)[0]
    text = _strip_think(text)
    return re.sub(r"\s+", " ", text).strip()


_SMOKE_FIVE_RE = re.compile(r"(?<![0-9.])5(?![0-9]|\.[0-9])")


def _bench_llamacpp_smoke(shard1: Path, devices: str, multi_gpu: bool) -> str:
    prompt = "What is 2 + 3? Answer with just the number."
    cmd = [
        str(LLAMA_BIN_DIR / "llama-cli.exe"),
        "-m", str(shard1), "-ngl", "99", "-fa", "1",
        "-n", "32", "--temp", "0", "-st",
        "-p", prompt,
    ]
    if multi_gpu:
        cmd += ["-sm", "layer"]
    p = subprocess.run(cmd, capture_output=True, text=True, env=_rocm_env(devices), timeout=180)
    if p.returncode != 0:
        raise RuntimeError(f"llama-cli smoke failed (rc={p.returncode}):\n{(p.stdout + p.stderr)[-1200:]}")
    answer = _extract_llamacpp_smoke_answer(p.stdout, prompt)
    if not _SMOKE_FIVE_RE.search(answer):
        raise RuntimeError(f"llama-cli smoke test did not produce expected answer '5' for {shard1.name}; got: {answer!r}")
    txt = answer[:160]
    print(f"  [Smoke {shard1.name}] {txt}", flush=True)
    return txt


def _bench_llamacpp_speed(shard1: Path, devices: str, multi_gpu: bool) -> Dict[str, Any]:
    cmd = [
        str(LLAMA_BIN_DIR / "llama-bench.exe"),
        "-m", str(shard1), "-ngl", "99", "-fa", "1",
        "-p", "128,512", "-n", "128", "-r", "3", "-o", "json",
    ]
    if multi_gpu:
        cmd += ["-sm", "layer"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, env=_rocm_env(devices), timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f"llama-bench failed (rc={p.returncode}):\n{(p.stdout + p.stderr)[-1500:]}")
    rows = json.loads(p.stdout)
    bench: Dict[str, Any] = {"elapsed_s": round(time.perf_counter() - t0, 1)}
    for r in rows:
        if r.get("n_prompt") == 128 and r.get("n_gen") == 0:
            bench["pp128"] = round(float(r["avg_ts"]), 2)
            bench["pp128_std"] = round(float(r["stddev_ts"]), 2)
        elif r.get("n_prompt") == 512 and r.get("n_gen") == 0:
            bench["pp512"] = round(float(r["avg_ts"]), 2)
            bench["pp512_std"] = round(float(r["stddev_ts"]), 2)
        elif r.get("n_prompt") == 0 and r.get("n_gen") == 128:
            bench["tg128"] = round(float(r["avg_ts"]), 2)
            bench["tg128_std"] = round(float(r["stddev_ts"]), 2)

    # MTP n=2 speculative decode
    spec_cmd = [
        str(LLAMA_BIN_DIR / "llama-speculative-simple.exe"),
        "-m", str(shard1), "-ngl", "99", "-fa", "1",
        "-c", "1024", "-n", "128", "--temp", "0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
        "-p", SPEC_PROMPT,
    ]
    if multi_gpu:
        spec_cmd += ["-sm", "layer"]
    sp = subprocess.run(spec_cmd, capture_output=True, text=True, env=_rocm_env(devices), timeout=300)
    sout = sp.stdout + "\n" + sp.stderr
    m_tps = (
        re.search(r"decoded\s+\d+\s+tokens\s+in\s+[0-9.]+\s+seconds,\s*speed:\s*([0-9.]+)\s*(?:t/s|tokens/s)", sout)
        or re.search(r"(?<!prompt )eval time\s*=\s*[0-9.]+\s*ms\s*/\s*\d+\s*(?:tokens|runs)\s*\([^)]*,\s*([0-9.]+)\s*tokens per second\)", sout)
    )
    m_acc = re.search(r"accept\s*=\s*([0-9.]+)%", sout)
    mtp2 = {
        "mtp2_tps": round(float(m_tps.group(1)), 2) if m_tps else None,
        "mtp2_accept_pct": round(float(m_acc.group(1)), 2) if m_acc else None,
        "rc": sp.returncode,
    }
    print(
        f"  [llama.cpp {shard1.name}] pp128={bench.get('pp128')} | pp512={bench.get('pp512')} | "
        f"tg128={bench.get('tg128')} | MTP2={mtp2['mtp2_tps']} t/s (acc={mtp2['mtp2_accept_pct']}%)",
        flush=True,
    )
    return {
        "model": shard1.name,
        "s1_gb": round(shard1.stat().st_size / 1e9, 3),
        "s1_gib": round(shard1.stat().st_size / (1024 ** 3), 2),
        "devices": devices,
        "bench": bench,
        "mtp2": mtp2,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS.keys()))
    ap.add_argument("--skip-strata", action="store_true")
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--vram-reserve", type=int, default=1024, help="Strata --vram-reserve MiB")
    args = ap.parse_args()

    stem, devices, multi_gpu = VARIANTS[args.variant]
    strata_p = CKPT_STRATA / f"{stem}.strata"
    gguf_q5k = CKPT_GGUF / stem / f"{stem}-00001-of-00002.gguf"
    gguf_m25 = CKPT_GGUF / f"{stem}_mtp25" / f"{stem}_mtp25-00001-of-00002.gguf"

    print(f"\n================ BENCH v5 VARIANT: {args.variant} ({stem}) ================", flush=True)
    existing = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {"variants": {}}
    rec: Dict[str, Any] = existing.get("variants", {}).get(args.variant, {})
    rec.update({"variant": args.variant, "stem": stem, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})

    if not args.skip_strata:
        tok = Tokenizer.from_file(str(_find_qwen4_tokenizer()))
        rec["strata_plain"] = _bench_strata(tok, strata_p, spec_k=0, vram_reserve=args.vram_reserve)
        rec["strata_mtp2"] = _bench_strata(tok, strata_p, spec_k=2, vram_reserve=args.vram_reserve)

    if gguf_q5k.exists():
        rec["llamacpp_q5k_smoke"] = _bench_llamacpp_smoke(gguf_q5k, devices, multi_gpu)
        if not args.skip_ppl:
            rec["llamacpp_q5k_ppl"] = _bench_llamacpp_ppl(gguf_q5k, devices, multi_gpu)
        rec["llamacpp_q5k_speed"] = _bench_llamacpp_speed(gguf_q5k, devices, multi_gpu)

    if gguf_m25.exists():
        rec["llamacpp_mtp25_smoke"] = _bench_llamacpp_smoke(gguf_m25, devices, multi_gpu)
        if not args.skip_ppl and not gguf_q5k.exists():
            rec["llamacpp_mtp25_ppl"] = _bench_llamacpp_ppl(gguf_m25, devices, multi_gpu)
        rec["llamacpp_mtp25_speed"] = _bench_llamacpp_speed(gguf_m25, devices, multi_gpu)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    existing["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    existing["variants"][args.variant] = rec
    OUT_JSON.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
