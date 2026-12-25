"""
bench_qwen4_s004_tiered_head.py
===============================
End-to-end 1x RX 9070 XT benchmark for S-004 Tiered lm_head
(INT8 hot prefix + aligned Q4_G64 cold middle + INT8 special tail)
on real Qwen4-35B-A3B (qwen4_v4_qtip25.strata).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench_qwen4_strata as bq

OUT_JSON = Path(
    os.environ.get(
        "OCTAQUANTA_S004_OUT",
        str(SCRIPT_DIR.parent / "audits" / "qwen4_v4_qtip25_s004_tiered_head.json"),
    )
)


def main() -> None:
    tok_path = bq._find_qwen4_tokenizer()
    tok = Tokenizer.from_file(str(tok_path))
    model_path = bq.NEW_PATH
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    configs = [
        ("s8_plain_tiered32k", None, "32768", 1, False),
        ("s8_mtp2_tiered32k", None, "32768", 1, True),
        ("s6_plain_tiered32k", "s6", "32768", 1, False),
        ("s6_mtp2_tiered32k", "s6", "32768", 1, True),
        ("s8_mtp2_tiered16k", None, "16384", 1, True),
    ]

    results: dict[str, dict] = {}
    for label, trunk_compact, tiered_k, act_q8, use_mtp in configs:
        if trunk_compact:
            os.environ["STRATA_Q4_TRUNK_COMPACT"] = trunk_compact
        else:
            os.environ.pop("STRATA_Q4_TRUNK_COMPACT", None)
        os.environ["STRATA_Q4_TIERED_HEAD"] = tiered_k
        res = bq.run_config(tok, label, model_path, act_q8=act_q8, use_mtp=use_mtp)
        res["trunk_compact"] = trunk_compact or "s8"
        res["tiered_head_k"] = int(tiered_k)
        results[label] = res
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    print("\n=== S-004 Tiered lm_head Summary ===", flush=True)
    for label, r in results.items():
        acc = r.get("accuracy", {})
        print(
            f"{label:22s} | trunk={r['trunk_compact']:2s} | K={r['tiered_head_k']:5d} | "
            f"{acc.get('passed')}/{acc.get('total')} (loops={acc.get('loops')}) | "
            f"pp128={r['pp128_tps']:7.1f} | pp512={r['pp512_tps']:7.1f} | "
            f"tg128={r['tg128_tps']:6.1f} | avg16={r['avg16_tps']:6.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
