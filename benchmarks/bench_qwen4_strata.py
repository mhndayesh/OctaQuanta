"""
bench_qwen4_strata.py
=====================
Apples-to-apples 1x RX 9070 XT end-to-end benchmark for real `Qwen4-35B-A3B`
`.strata v1.1` models (OLD `v3c_mixed_2b3b` & `v2_int8` vs NEW `qwen4_v4_qtip25`).

Measures exact:
  - Prefill speed: `pp128`, `pp512` (tok/s)
  - Decode speed:  `tg128`, `avg16` (tok/s)
  - VRAM fit:      `experts_vram / experts_host`
  - Quality:       16-prompt accuracy (`X/16`, `loops`)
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

ALIGN_ROOT = Path(os.environ.get("OCTAQUANTA_ALIGN_ROOT", str(Path.cwd())))
if (ALIGN_ROOT / "alignment").exists():
    sys.path.insert(0, str(ALIGN_ROOT / "alignment"))

from bench_dual_gpu_concurrency_and_prompts import PROMPT_SUITE
from bench_qwen4_all5_vs_gguf import SPEED_PROMPT, TARGET_IDS, _eval_records, _strip_think

ROCM_CORE_BIN = os.environ.get("ROCM_CORE_BIN", "")
ROCM_DEVEL_BIN = os.environ.get("ROCM_DEVEL_BIN", "")
STRATA_BIN = Path(os.environ.get("STRATA_BIN", "strata-q4-lite.exe"))
PLE_PATH = Path(os.environ.get("OCTAQUANTA_PLE_GGUF", str(ALIGN_ROOT / "checkpoints" / "strata_odce8" / "shared_engram_q4_0.gguf")))
MTP_PATH = Path(os.environ.get("OCTAQUANTA_MTP_STRATA", str(ALIGN_ROOT / "checkpoints" / "strata_odce8" / "Qwen4-35B-A3B-MTP.strata")))
OLD_DIR = Path(os.environ.get("OCTAQUANTA_OLD_STRATA_DIR", str(ALIGN_ROOT / "checkpoints" / "strata_odce8")))
NEW_PATH = Path(os.environ.get("OCTAQUANTA_NEW_STRATA", str(Path.cwd() / "checkpoints" / "strata_v2" / "qwen4_v4_qtip25.strata")))
OUT_JSON = Path(os.environ.get("OCTAQUANTA_BENCH_OUT", str(Path.cwd() / "audits" / "qwen4_v4_qtip25_vs_old.json")))


def _find_qwen4_tokenizer() -> Path:
    hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    for repo in ("models--nvidia--Qwen4-35B-A3B-NVFP4", "models--Qwen--Qwen4-35B-A3B-FP8"):
        matches = sorted((hub_root / repo).rglob("tokenizer.json")) if (hub_root / repo).exists() else []
        if matches:
            return matches[-1]
    raise FileNotFoundError("Could not locate Qwen4 tokenizer.json under ~/.cache/huggingface/hub")


def _format_chat(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def _make_env(extra_env: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{ROCM_CORE_BIN};{ROCM_DEVEL_BIN};{env.get('PATH', '')}"
    env["STRATA_HIP_VMM"] = "0"
    env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    env.update(extra_env)
    return env


def _send_gen(proc: subprocess.Popen, ids: list[int], max_new: int, temperature: float = 0.0) -> dict[str, Any]:
    assert proc.stdin is not None and proc.stdout is not None
    id_csv = ",".join(str(x) for x in ids)
    proc.stdin.write(f"GEN {max_new} temperature={temperature:.4f} {id_csv}\n")
    proc.stdin.flush()

    out_ids: list[int] = []
    stat_line = ""
    done_line = ""
    while True:
        raw = proc.stdout.readline()
        if not raw:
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
        "stat_line": stat_line,
    }


def _parse_load_meta(stderr_lines: list[str], info_lines: list[str]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    joined = "\n".join(stderr_lines + info_lines)
    m_exp = re.search(
        r"experts:\s+(\d+)\s+in VRAM\s+\(([0-9.]+)\s+GiB\),\s+(\d+)\s+in pinned host memory\s+\(([0-9.]+)\s+GiB\)",
        joined,
    )
    if m_exp:
        meta["experts_vram"] = int(m_exp.group(1))
        meta["experts_vram_gib"] = float(m_exp.group(2))
        meta["experts_host"] = int(m_exp.group(3))
        meta["experts_host_gib"] = float(m_exp.group(4))
    return meta


def run_config(
    tok: Tokenizer,
    label: str,
    model_path: Path,
    act_q8: int = 0,
    use_mtp: bool = False,
    vram_reserve: int = 2048,
) -> dict[str, Any]:
    cmd = [
        str(STRATA_BIN),
        "--serve",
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
    extra_env = {
        "STRATA_Q4_PACK_S8": "1",
        "STRATA_Q4_ONE_STREAM": "1",
        "STRATA_ODCE8_ACT_Q8": str(act_q8),
    }
    if use_mtp:
        cmd += ["--mtp", str(MTP_PATH), "--spec", "2"]
        extra_env["STRATA_Q4_MTP_BITS"] = "4"
        extra_env["STRATA_Q4_MTP_HEAD_Q4"] = "1"

    print(f"\n=== [{label}] {model_path.name} ({model_path.stat().st_size/1e9:.2f} GB) act_q8={act_q8} mtp={use_mtp} ===", flush=True)
    t_load0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_make_env(extra_env),
    )
    stderr_lines: list[str] = []

    def _drain() -> None:
        assert proc.stderr is not None
        for ln in proc.stderr:
            stderr_lines.append(ln.rstrip())

    t_err = threading.Thread(target=_drain, daemon=True)
    t_err.start()
    info_lines: list[str] = []
    try:
        assert proc.stdout is not None and proc.stdin is not None
        while True:
            ln = proc.stdout.readline()
            if not ln:
                t_err.join(timeout=2.0)
                raise RuntimeError("strata-q4-lite exited before READY:\n" + "\n".join(stderr_lines[-40:]))
            s = ln.strip()
            info_lines.append(s)
            if s.startswith("READY "):
                break
        load_s = round(time.perf_counter() - t_load0, 2)
        meta = _parse_load_meta(stderr_lines, info_lines)
        print(f"  READY in {load_s}s | meta={meta}", flush=True)

        # Warmup
        _ = _send_gen(proc, tok.encode("The capital of France is").ids, max_new=8)

        def bench_pp(n_toks: int, reps: int = 2) -> float:
            vals = []
            for r in range(reps):
                base = tok.encode(f"[RUN-{r}-{n_toks}] " + ("The quick brown fox jumps over the lazy dog. " * 70)).ids[:n_toks]
                res = _send_gen(proc, base, max_new=1)
                if res["reused"] == 0 and res["prompt_ms"] > 0:
                    vals.append(res["prompt_tokens"] / (res["prompt_ms"] / 1000.0))
            return round(sum(vals) / max(1, len(vals)), 2)

        pp128 = bench_pp(128, reps=2)
        pp512 = bench_pp(512, reps=2)
        sp_res = _send_gen(proc, tok.encode(_format_chat(SPEED_PROMPT)).ids, max_new=128)
        tg128 = round(sp_res["decode_tps"], 2)

        items = [p for p in PROMPT_SUITE if p["id"] in TARGET_IDS]
        records, clean_txts = [], []
        tot_toks, tot_ms = 0, 0.0
        for item in items:
            res = _send_gen(proc, tok.encode(_format_chat(item["prompt"])).ids, max_new=512)
            raw_text = tok.decode(res["out_ids"], skip_special_tokens=True)
            clean_text = _strip_think(raw_text)
            clean_txts.append(clean_text)
            tot_toks += res["made"]
            tot_ms += res["decode_ms"]
            records.append({
                "id": item["id"],
                "tokens": res["made"],
                "decode_tps": round(res["decode_tps"], 2),
                "prefill_tps": round(res["prefill_tps"], 2),
                "reason": res["reason"],
                "clean_response": clean_text,
            })
        ev = _eval_records(items, clean_txts)
        avg16 = round(tot_toks / max(tot_ms / 1000.0, 1e-6), 2)
        print(
            f"  >>> [{label}] {ev['passed']}/{ev['total']} (loops={ev['loops']}) | "
            f"pp128={pp128:.1f} t/s | pp512={pp512:.1f} t/s | tg128={tg128:.1f} t/s | avg16={avg16:.1f} t/s",
            flush=True,
        )
        return {
            "label": label,
            "model": str(model_path),
            "size_gb": round(model_path.stat().st_size / 1e9, 3),
            "load_s": load_s,
            "meta": meta,
            "act_q8": act_q8,
            "mtp": use_mtp,
            "pp128_tps": pp128,
            "pp512_tps": pp512,
            "tg128_tps": tg128,
            "avg16_tps": avg16,
            "accuracy": ev,
            "records": records,
        }
    finally:
        try:
            if proc.stdin and proc.poll() is None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        t_err.join(timeout=2.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-model", type=Path, default=NEW_PATH)
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    ap.add_argument("--vram-reserve", type=int, default=2048)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(_find_qwen4_tokenizer()))
    runs = [
        ("old_v3c_plain", OLD_DIR / "v3c_mixed_2b3b.strata", 0, False),
        ("old_v3c_mtp2_q4", OLD_DIR / "v3c_mixed_2b3b.strata", 0, True),
        ("old_v2_plain", OLD_DIR / "v2_int8.strata", 0, False),
        ("new_qtip25_fp32", args.new_model, 0, False),
        ("new_qtip25_q8", args.new_model, 1, False),
        ("new_qtip25_mtp2_q4", args.new_model, 0, True),
    ]
    results = {}
    for lbl, mp, aq8, mtp in runs:
        if not mp.exists():
            print(f"SKIP {lbl}: {mp} missing", flush=True)
            continue
        results[lbl] = run_config(tok, lbl, mp, act_q8=aq8, use_mtp=mtp, vram_reserve=args.vram_reserve)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {args.out}", flush=True)


if __name__ == "__main__":
    main()
