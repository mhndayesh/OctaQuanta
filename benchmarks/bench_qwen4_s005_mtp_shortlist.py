"""
bench_qwen4_s005_mtp_shortlist.py
=================================
End-to-end 1x RX 9070 XT benchmark for S-005 MTP Q4_G64 draft head fix
+ L3-cached 32k shortlist on real Qwen4-35B-A3B (qwen4_v4_qtip25.strata).
"""

from __future__ import annotations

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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench_qwen4_strata as bq

OUT_JSON = Path(
    os.environ.get(
        "OCTAQUANTA_S005_OUT",
        str(SCRIPT_DIR.parent / "audits" / "qwen4_v4_qtip25_s005_mtp_shortlist.json"),
    )
)


def run_mtp_cfg(
    tok: Tokenizer,
    label: str,
    model_path: Path,
    trunk_compact: str | None,
    spec_k: int,
    mtp_vocab: int,
    tiered_k: str = "32768",
) -> dict[str, Any]:
    cmd = [
        str(bq.STRATA_BIN),
        "--serve",
        "--model", str(model_path),
        "--ple-gguf", str(bq.PLE_PATH),
        "--ple-io", "mmap",
        "--device", "0",
        "--elastic", "off",
        "--vram-reserve", "2048",
        "--embed-host", "on",
        "--max-tokens", "512",
        "--max-ctx", "2048",
        "--mtp", str(bq.MTP_PATH),
        "--spec", str(spec_k),
        "--mtp-vocab", str(mtp_vocab),
    ]
    extra_env = {
        "STRATA_Q4_PACK_S8": "1",
        "STRATA_Q4_ONE_STREAM": "1",
        "STRATA_ODCE8_ACT_Q8": "1",
        "STRATA_Q4_TIERED_HEAD": tiered_k,
        "STRATA_Q4_MTP_BITS": "4",
        "STRATA_Q4_MTP_HEAD_Q4": "1",
    }
    if trunk_compact:
        extra_env["STRATA_Q4_TRUNK_COMPACT"] = trunk_compact

    print(f"\n=== [{label}] trunk={trunk_compact or 's8'} spec={spec_k} mtp_vocab={mtp_vocab} tiered={tiered_k} ===", flush=True)
    t_load0 = time.perf_counter()
    env = bq._make_env(extra_env)
    if not trunk_compact:
        env.pop("STRATA_Q4_TRUNK_COMPACT", None)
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
        meta = bq._parse_load_meta(stderr_lines, info_lines)
        q4_head_lines = [ln for ln in stderr_lines if "Q4_G64 draft head active" in ln or "tiered lm_head active" in ln]
        for ln in q4_head_lines:
            print(f"  {ln}", flush=True)
        print(f"  READY in {load_s}s | meta={meta}", flush=True)

        _ = bq._send_gen(proc, tok.encode("The capital of France is").ids, max_new=8)

        def bench_pp(n_toks: int, reps: int = 2) -> float:
            vals = []
            for r in range(reps):
                base = tok.encode(f"[RUN-{r}-{n_toks}] " + ("The quick brown fox jumps over the lazy dog. " * 70)).ids[:n_toks]
                res = bq._send_gen(proc, base, max_new=1)
                if res["reused"] == 0 and res["prompt_ms"] > 0:
                    vals.append(res["prompt_tokens"] / (res["prompt_ms"] / 1000.0))
            return round(sum(vals) / max(1, len(vals)), 2)

        pp128 = bench_pp(128, reps=2)
        pp512 = bench_pp(512, reps=2)
        sp_res = bq._send_gen(proc, tok.encode(bq._format_chat(bq.SPEED_PROMPT)).ids, max_new=128)
        tg128 = round(sp_res["decode_tps"], 2)

        items = [p for p in bq.PROMPT_SUITE if p["id"] in bq.TARGET_IDS]
        records, clean_txts = [], []
        tot_toks, tot_ms = 0, 0.0
        for item in items:
            res = bq._send_gen(proc, tok.encode(bq._format_chat(item["prompt"])).ids, max_new=512)
            raw_text = tok.decode(res["out_ids"], skip_special_tokens=True)
            clean_text = bq._strip_think(raw_text)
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
        ev = bq._eval_records(items, clean_txts)
        avg16 = round(tot_toks / max(tot_ms / 1000.0, 1e-6), 2)
        print(
            f"  >>> [{label}] {ev['passed']}/{ev['total']} (loops={ev['loops']}) | "
            f"pp128={pp128:.1f} t/s | pp512={pp512:.1f} t/s | tg128={tg128:.1f} t/s | avg16={avg16:.1f} t/s",
            flush=True,
        )
        return {
            "label": label,
            "trunk_compact": trunk_compact or "s8",
            "spec_k": spec_k,
            "mtp_vocab": mtp_vocab,
            "tiered_k": int(tiered_k),
            "q4_head_lines": q4_head_lines,
            "load_s": load_s,
            "meta": meta,
            "pp128_tps": pp128,
            "pp512_tps": pp512,
            "tg128_tps": tg128,
            "avg16_tps": avg16,
            "accuracy": ev,
            "records": records,
        }
    finally:
        try:
            if proc.stdin:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        t_err.join(timeout=2.0)


def main() -> None:
    tok = Tokenizer.from_file(str(bq._find_qwen4_tokenizer()))
    model_path = bq.NEW_PATH
    configs = [
        ("s8_mtp2_q4head_full", None, 2, 0),
        ("s8_mtp2_q4head_32k", None, 2, 32768),
        ("s8_mtp3_q4head_32k", None, 3, 32768),
        ("s6_mtp2_q4head_32k", "s6", 2, 32768),
        ("s6_mtp3_q4head_32k", "s6", 3, 32768),
    ]
    results: dict[str, dict[str, Any]] = {}
    for label, trunk, spec_k, mtp_vocab in configs:
        res = run_mtp_cfg(tok, label, model_path, trunk, spec_k, mtp_vocab)
        results[label] = res
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    print("\n=== S-005 MTP Q4 Draft Head Summary ===", flush=True)
    for label, r in results.items():
        acc = r["accuracy"]
        print(
            f"{label:22s} | {acc['passed']}/{acc['total']} (loops={acc['loops']}) | "
            f"pp128={r['pp128_tps']:7.1f} | pp512={r['pp512_tps']:7.1f} | "
            f"tg128={r['tg128_tps']:6.1f} | avg16={r['avg16_tps']:6.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
