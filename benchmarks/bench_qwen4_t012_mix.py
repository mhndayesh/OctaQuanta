"""
bench_qwen4_t012_mix.py
=======================
Head-to-head 1x RX 9070 XT benchmark for T-012 mixed `E8P12 + QTIP-3.0`
sensitivity-knapsack Qwen4-35B-A3B (`qwen4_v4_mix_e8p12_qtip30.strata`)
vs S-004/S-005 `QTIP-2.5` records.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench_qwen4_strata as bq
import bench_qwen4_s005_mtp_shortlist as bm

MODEL_PATH = Path(
    os.environ.get(
        "OCTAQUANTA_MIX_STRATA",
        str(Path.cwd() / "checkpoints" / "strata_v2" / "qwen4_v4_mix_e8p12_qtip30.strata"),
    )
)
OUT_JSON = Path(
    os.environ.get(
        "OCTAQUANTA_T012_OUT",
        str(SCRIPT_DIR.parent / "audits" / "qwen4_v4_mix_e8p12_qtip30_vs_qtip25.json"),
    )
)


def main() -> None:
    tok = Tokenizer.from_file(str(bq._find_qwen4_tokenizer()))
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Mixed model not found: {MODEL_PATH}")

    results: dict[str, dict[str, Any]] = {}

    # Plain decode (S8 and S6 trunks, Tiered 32k lm_head)
    for label, trunk in [("mix_s8_plain_tiered32k", None), ("mix_s6_plain_tiered32k", "s6")]:
        if trunk:
            os.environ["STRATA_Q4_TRUNK_COMPACT"] = trunk
        else:
            os.environ.pop("STRATA_Q4_TRUNK_COMPACT", None)
        os.environ["STRATA_Q4_TIERED_HEAD"] = "32768"
        res = bq.run_config(tok, label, MODEL_PATH, act_q8=1, use_mtp=False)
        res["trunk_compact"] = trunk or "s8"
        res["tiered_head_k"] = 32768
        results[label] = res
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    # MTP(2) decode (32k Q4 draft head & full 248k Q4 draft head)
    for label, trunk, spec_k, mtp_vocab in [
        ("mix_s8_mtp2_q4head_32k", None, 2, 32768),
        ("mix_s8_mtp2_q4head_full", None, 2, 0),
    ]:
        res = bm.run_mtp_cfg(tok, label, MODEL_PATH, trunk, spec_k, mtp_vocab, tiered_k="32768")
        results[label] = res
        OUT_JSON.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    print("\n=== T-012 Mix E8P12+QTIP-3.0 Summary ===", flush=True)
    for label, r in results.items():
        acc = r["accuracy"]
        print(
            f"{label:26s} | {acc['passed']}/{acc['total']} (loops={acc['loops']}) | "
            f"pp128={r['pp128_tps']:7.1f} | pp512={r['pp512_tps']:7.1f} | "
            f"tg128={r['tg128_tps']:6.1f} | avg16={r['avg16_tps']:6.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
