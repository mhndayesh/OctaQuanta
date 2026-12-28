#!/usr/bin/env python3
"""Generate 4 crisp 200 DPI T-026 benchmark charts from audits/t026_tuning_fa_kv4_all7.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
T26_JSON = ROOT / "audits" / "t026_tuning_fa_kv4_all7.json"
T25_JSON = ROOT / "audits" / "t025_all_models_master_verify.json"
OUT_DIR = ROOT / "assets" / "benchmarks"
OUT_DIR.mkdir(parents=True, exist_ok=True)

t26 = json.loads(T26_JSON.read_text(encoding="utf-8"))
t25 = json.loads(T25_JSON.read_text(encoding="utf-8"))
M = t26["models"]
SIZES = {k: v["strata_gb"] for k, v in t25["models"].items()}

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9})
TEAL, BLUE, PURPLE, ORANGE = "#0f9b8e", "#1d63ed", "#7c3aed", "#d97706"
SLATE, DARK_SLATE, GREEN = "#94a3b8", "#334155", "#059669"
BG, GRID, DARK, MUTED = "#f4f7fb", "#dce4ee", "#0f172a", "#475569"

ORDER = ["e8p12", "fast_mix", "mix", "qtip25", "qtip30", "ultra_lite", "ultra"]
NICE = {
    "e8p12": "E8P12",
    "fast_mix": "Fast-Mix",
    "mix": "Mix",
    "qtip25": "QTIP-2.5",
    "qtip30": "QTIP-3.0",
    "ultra_lite": "Ultra-Lite",
    "ultra": "Ultra",
}
SHORT_CFG = {
    "e8p12": "E8P12\n11.9 GB (1×)",
    "fast_mix": "Fast-Mix\n13.7 GB (1×)",
    "mix": "Mix\n13.7 GB (1×)",
    "qtip25": "QTIP-2.5\n13.9 GB (1×)",
    "qtip30": "QTIP-3.0\n15.9 GB (S:1×/L:2×)",
    "ultra_lite": "Ultra-Lite\n17.5 GB (2×)",
    "ultra": "Ultra\n19.9 GB (2×)",
}


def make_quality_vs_size() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=200, gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Qwen4-35B-A3B OctaQuanta v5 — Size & Quality vs. BF16 and FP8 (T-026 Verified, FA KV)",
        fontsize=14.4, fontweight="bold", color=DARK, y=0.96,
    )

    # Left: Sizes vs BF16 / FP8
    s_names = ["Official BF16", "Official FP8"] + [f"v5 {NICE[k]}" for k in reversed(ORDER)]
    s_vals = [112.8, 60.2] + [SIZES[k] for k in reversed(ORDER)]
    s_cols = [SLATE, DARK_SLATE, TEAL, GREEN, ORANGE, PURPLE, BLUE, "#0d9488", TEAL]
    y1 = np.arange(len(s_names))[::-1]
    ax1.set_facecolor(BG)
    ax1.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    bars1 = ax1.barh(y1, s_vals, height=0.60, color=s_cols, edgecolor="white", linewidth=0.8, zorder=3)
    for bar, sz in zip(bars1, s_vals):
        lbl = f"{sz:.1f} GB  ({112.8/sz:.1f}× smaller)" if sz < 100 else f"{sz:.1f} GB  (1.0×)"
        ax1.text(sz + 1.8, bar.get_y() + bar.get_height() / 2, lbl,
                 ha="left", va="center", fontsize=8.4, fontweight="bold", color=DARK)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(s_names, fontsize=9.0, fontweight="bold", color=DARK)
    ax1.set_xlabel("Active .strata Size (GB) ← Smaller is better", fontsize=9.8, fontweight="bold", color=DARK)
    ax1.set_title("Model Size vs. Official BF16 & FP8", fontsize=11.8, fontweight="bold", color=DARK, pad=10)
    ax1.set_xlim(0, 166)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: WikiText-2 60x512 PPL comparing q8_0 vs q4_0 FA KV
    fp8_ppl = 7.2061
    p_keys = ["ultra", "qtip30", "ultra_lite", "qtip25", "mix", "fast_mix", "e8p12"]
    p_labels = [f"v5 {NICE[k]}" for k in p_keys]
    p_q8 = [M[k]["llamacpp"]["ppl_q8_0"]["ppl"] for k in p_keys]
    p_q4 = [M[k]["llamacpp"]["ppl_q4_0"]["ppl"] for k in p_keys]
    y2 = np.arange(len(p_keys))[::-1]
    h = 0.36
    ax2.set_facecolor(BG)
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.axvline(fp8_ppl, color=DARK_SLATE, linestyle="--", linewidth=1.4, zorder=2, label=f"Official FP8 ({fp8_ppl:.3f})")
    b_q8 = ax2.barh(y2 + h / 2, p_q8, height=h, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3, label="FA q8_0 KV")
    b_q4 = ax2.barh(y2 - h / 2, p_q4, height=h, color=TEAL, edgecolor="white", linewidth=0.6, zorder=3, label="FA q4_0 KV")
    for bar, val in zip(b_q8, p_q8):
        tag = " (beats FP8!)" if val < fp8_ppl else ""
        ax2.text(val + 0.006, bar.get_y() + bar.get_height() / 2, f"{val:.3f}{tag}",
                 ha="left", va="center", fontsize=7.6, fontweight="bold", color=BLUE, zorder=5,
                 bbox=dict(boxstyle="square,pad=0.08", facecolor=BG, edgecolor="none", alpha=0.88))
    for bar, val in zip(b_q4, p_q4):
        tag = " (beats FP8!)" if val < fp8_ppl else ""
        ax2.text(val + 0.006, bar.get_y() + bar.get_height() / 2, f"{val:.3f}{tag}",
                 ha="left", va="center", fontsize=7.6, fontweight="bold", color=TEAL, zorder=5,
                 bbox=dict(boxstyle="square,pad=0.08", facecolor=BG, edgecolor="none", alpha=0.88))
    ax2.set_yticks(y2)
    ax2.set_yticklabels(p_labels, fontsize=9.0, fontweight="bold", color=DARK)
    ax2.set_xlabel("WikiText-2 Perplexity (60×512) ← Lower is better", fontsize=9.8, fontweight="bold", color=DARK)
    ax2.set_title("Perplexity: 8-bit vs. 4-bit Flash Attention KV", fontsize=11.8, fontweight="bold", color=DARK, pad=10)
    ax2.set_xlim(7.05, 7.66)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5, 0.022,
        "Measured on 2× RX 9070 XT (gfx1201), 9-arch fat build (gfx1030..gfx1201), zero manual env vars. All 7 models passed 5/5 buried needles at 3K, 8K (7.1K), and 16K (14.8K) context.",
        ha="center", fontsize=8.1, color=MUTED,
    )
    fig.subplots_adjust(left=0.11, right=0.97, top=0.84, bottom=0.13, wspace=0.30)
    out = OUT_DIR / "bench_quality_vs_size.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("WROTE", out)


def make_strata_speed() -> None:
    keys = ORDER
    labels = [
        "E8P12\n11.9 GB\n(1×)",
        "Fast-Mix\n13.7 GB\n(1×)",
        "Mix\n13.7 GB\n(1×)",
        "QTIP-2.5\n13.9 GB\n(1×)",
        "QTIP-3.0\n15.9 GB\n(1× spill)",
        "Ultra-Lite\n17.5 GB\n(2× sp3)",
        "Ultra\n19.9 GB\n(2× sp3)",
    ]
    plain = [M[k]["strata"]["plain_k8v4_8k"]["tg128"] for k in keys]
    best_mtp = [
        max(M[k]["strata"][f"kv_{kv}_8k"]["tg128"] for kv in ("fp16", "int8", "fp8", "k8v4", "q4_0"))
        for k in keys
    ]
    pf_plain = [M[k]["strata"]["plain_k8v4_8k"]["pp512"] for k in keys]
    pf_colors = [TEAL, "#0d9488", BLUE, PURPLE, ORANGE, GREEN, TEAL]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=200, gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Strata-odce8 (.strata v1.1) — All 7 v5 Models Speed (T-026, WDDM Cliff Fixed)",
        fontsize=14.4, fontweight="bold", color=DARK, y=0.96,
    )

    x = np.arange(len(keys))
    w = 0.37
    ax1.set_facecolor(BG)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    b1 = ax1.bar(x - w / 2, plain, w, label="Plain k8v4 (tg128)", color=TEAL, edgecolor="white", linewidth=0.7, zorder=3)
    b2 = ax1.bar(x + w / 2, best_mtp, w, label="Best MTP (tg128, 8K ctx)", color=BLUE, edgecolor="white", linewidth=0.7, zorder=3)
    for bar, col in [(bb, TEAL) for bb in b1] + [(bb, BLUE) for bb in b2]:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.8, f"{bar.get_height():.0f}",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.1, fontweight="bold", color=DARK)
    ax1.set_ylabel("Tokens / sec → Higher is better", fontsize=9.8, fontweight="bold", color=DARK)
    ax1.set_title("Decode Speed (RX 9070 XT 16 GB, Auto WDDM Headroom)", fontsize=11.5, fontweight="bold", color=DARK, pad=10)
    ax1.set_ylim(0, 228)
    ax1.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.8, ncol=2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    y = np.arange(len(keys))[::-1]
    pf_labels = [NICE[k] for k in keys]
    ax2.set_facecolor(BG)
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    bars = ax2.barh(y, pf_plain, height=0.58, color=pf_colors, edgecolor="white", linewidth=0.7, zorder=3)
    for bar, val in zip(bars, pf_plain):
        ax2.text(val + 50, bar.get_y() + bar.get_height() / 2, f"{val:,.0f} t/s",
                 ha="left", va="center", fontsize=8.8, fontweight="bold", color=DARK)
    ax2.set_yticks(y)
    ax2.set_yticklabels(pf_labels, fontsize=9.0, fontweight="bold", color=DARK)
    ax2.set_xlabel("Prefill pp512 (tok/s) → Higher is better", fontsize=9.8, fontweight="bold", color=DARK)
    ax2.set_title("Prompt Reading Speed (Plain k8v4, pp512)", fontsize=11.5, fontweight="bold", color=DARK, pad=10)
    ax2.set_xlim(0, 3650)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5, 0.022,
        "Zero manual --vram-reserve or STRATA_* env vars. WDDM fix eliminated the 2 t/s eviction cliff on Fast-Mix, Mix, and QTIP-2.5. QTIP-3.0 ran on 1× 16 GB here (~14% host-spilled experts; 2× hits 93.4 t/s).",
        ha="center", fontsize=8.0, color=MUTED,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.16, wspace=0.25)
    out = OUT_DIR / "bench_strata_speed.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("WROTE", out)


def make_llamacpp_speed() -> None:
    keys = ORDER
    labels = [
        "E8P12\n(1×)",
        "Fast-Mix\n(1×)",
        "Mix\n(1×)",
        "QTIP-2.5\n(1×)",
        "QTIP-3.0\n(2×)",
        "Ultra-Lite\n(2×)",
        "Ultra\n(2×)",
    ]
    tg_short = [M[k]["llamacpp"]["bench_q4_0"]["tg128"] for k in keys]
    tg_8k = [M[k]["llamacpp"]["ctx_8k_q4_0"]["gen_tps"] for k in keys]
    tg_16k = [M[k]["llamacpp"]["ctx_16k_q4_0"]["gen_tps"] for k in keys]
    pp_4k = [M[k]["llamacpp"]["bench_q4_0"]["pp4096"] for k in keys]
    pp_16k = [M[k]["llamacpp"]["bench_ctx_q4_0"]["pp16384"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=200, gridspec_kw={"width_ratios": [1.22, 1.05]})
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "octaquanta-llama.cpp (-fa 1, q4_0 KV) — All 7 v5 Models Speed Across Contexts (T-026)",
        fontsize=14.4, fontweight="bold", color=DARK, y=0.96,
    )

    x = np.arange(len(keys))
    w = 0.26
    ax1.set_facecolor(BG)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    b1 = ax1.bar(x - w, tg_short, w, label="Short (tg128)", color=BLUE, edgecolor="white", linewidth=0.5, zorder=3)
    b2 = ax1.bar(x, tg_8k, w, label="Real 8K (7.1K prompt)", color=TEAL, edgecolor="white", linewidth=0.5, zorder=3)
    b3 = ax1.bar(x + w, tg_16k, w, label="Real 16K (14.8K prompt)", color=ORANGE, edgecolor="white", linewidth=0.5, zorder=3)
    for bars, col in ((b1, BLUE), (b2, TEAL), (b3, ORANGE)):
        for bar in bars:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.0f}",
                     ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.4, fontweight="bold", color=DARK)
    ax1.set_ylabel("Tokens / sec → Higher is better", fontsize=9.8, fontweight="bold", color=DARK)
    ax1.set_title("Decode Speed: Short vs. 8K vs. 16K Context", fontsize=11.5, fontweight="bold", color=DARK, pad=10)
    ax1.set_ylim(0, 122)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    y = np.arange(len(keys))[::-1]
    h = 0.36
    ax2.set_facecolor(BG)
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    bp4 = ax2.barh(y + h / 2, pp_4k, height=h, label="pp4096", color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    bp16 = ax2.barh(y - h / 2, pp_16k, height=h, label="pp16384", color=GREEN, edgecolor="white", linewidth=0.6, zorder=3)
    for bar, val in zip(bp4, pp_4k):
        ax2.text(val + 45, bar.get_y() + bar.get_height() / 2, f"{val:,.0f}",
                 ha="left", va="center", fontsize=7.6, fontweight="bold", color=BLUE)
    for bar, val in zip(bp16, pp_16k):
        ax2.text(val + 45, bar.get_y() + bar.get_height() / 2, f"{val:,.0f}",
                 ha="left", va="center", fontsize=7.6, fontweight="bold", color=GREEN)
    ax2.set_yticks(y)
    ax2.set_yticklabels([NICE[k] for k in keys], fontsize=9.0, fontweight="bold", color=DARK)
    ax2.set_xlabel("Prefill (tok/s) → Higher is better", fontsize=9.8, fontweight="bold", color=DARK)
    ax2.set_title("Prompt Reading: 4K vs. 16K Flash Attention", fontsize=11.5, fontweight="bold", color=DARK, pad=10)
    ax2.set_xlim(0, 4150)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5, 0.022,
        "9-arch fat build (gfx1030..gfx1201, scratch_ops=0). All 10 valid Flash Attention KV pairs verified (f16, bf16, q8_0, q8_0-q4_0, q4_0, q4_1, q5_0, q5_1, f16-q8_0, q8_0-f16). All 7 models passed 5/5 needles at 3K/8K/16K.",
        ha="center", fontsize=7.9, color=MUTED,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.15, wspace=0.25)
    out = OUT_DIR / "bench_llamacpp_speed.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("WROTE", out)


def make_context_8k_16k() -> None:
    keys = ORDER
    s_labels = [
        "E8P12\n(1×)",
        "Fast-Mix\n(1×)",
        "Mix\n(1×)",
        "QTIP-2.5\n(1×)",
        "QTIP-3.0\n(1× spill)",
        "Ultra-Lite\n(2× sp3)",
        "Ultra\n(2× sp3)",
    ]
    l_labels = [
        "E8P12\n(1×)",
        "Fast-Mix\n(1×)",
        "Mix\n(1×)",
        "QTIP-2.5\n(1×)",
        "QTIP-3.0\n(2×)",
        "Ultra-Lite\n(2×)",
        "Ultra\n(2×)",
    ]
    s_8k = [M[k]["strata"]["kv_k8v4_8k"]["ctx_8k"]["gen_tps"] for k in keys]
    s_16k_auto = [M[k]["strata"]["auto_16k"]["ctx_16k"]["gen_tps"] for k in keys]
    s_16k_q4 = [M[k]["strata"]["kv_q4_0_16k"]["ctx_16k"]["gen_tps"] for k in keys]
    l_8k = [M[k]["llamacpp"]["ctx_8k_q4_0"]["gen_tps"] for k in keys]
    l_16k = [M[k]["llamacpp"]["ctx_16k_q4_0"]["gen_tps"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=200, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Usable 8K (7,135-tok) & 16K (14,855-tok) Real-Context Decode — All 7 Models Pass 5/5 Needles",
        fontsize=14.0, fontweight="bold", color=DARK, y=0.96,
    )

    x = np.arange(len(keys))
    w = 0.26
    ax1.set_facecolor(BG)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    b1 = ax1.bar(x - w, s_8k, w, label="8K (k8v4)", color=BLUE, edgecolor="white", linewidth=0.5, zorder=3)
    b2 = ax1.bar(x, s_16k_auto, w, label="16K (auto k8v4)", color=TEAL, edgecolor="white", linewidth=0.5, zorder=3)
    b3 = ax1.bar(x + w, s_16k_q4, w, label="16K (q4_0 KV)", color=GREEN, edgecolor="white", linewidth=0.5, zorder=3)
    for bars, col in ((b1, BLUE), (b2, TEAL), (b3, GREEN)):
        for bar in bars:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.2, f"{bar.get_height():.0f}",
                     ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)
    for xi, top_v in zip(x, [max(a, b, c) for a, b, c in zip(s_8k, s_16k_auto, s_16k_q4)]):
        ax1.text(xi, top_v + 12.5, "5/5", ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                 color="#065f46", bbox=dict(boxstyle="round,pad=0.18", facecolor="#d1fae5", edgecolor="#10b981", lw=0.6))
    ax1.set_xticks(x)
    ax1.set_xticklabels(s_labels, fontsize=8.0, fontweight="bold", color=DARK)
    ax1.set_ylabel("Decode tok/s at Full Depth → Higher is better", fontsize=9.6, fontweight="bold", color=DARK)
    ax1.set_title("Strata-odce8 MTP (Real Memo Generation)", fontsize=11.6, fontweight="bold", color=DARK, pad=10)
    ax1.set_ylim(0, 212)
    ax1.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.1, ncol=3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    w2 = 0.34
    ax2.set_facecolor(BG)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    bl1 = ax2.bar(x - w2 / 2, l_8k, w2, label="8K (7.1K prompt, q4_0)", color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    bl2 = ax2.bar(x + w2 / 2, l_16k, w2, label="16K (14.8K prompt, q4_0)", color=ORANGE, edgecolor="white", linewidth=0.6, zorder=3)
    for bars, col in ((bl1, BLUE), (bl2, ORANGE)):
        for bar in bars:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.6, f"{bar.get_height():.0f}",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    for xi, top_v in zip(x, [max(a, b) for a, b in zip(l_8k, l_16k)]):
        ax2.text(xi, top_v + 8.5, "5/5", ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                 color="#065f46", bbox=dict(boxstyle="round,pad=0.18", facecolor="#d1fae5", edgecolor="#10b981", lw=0.6))
    ax2.set_xticks(x)
    ax2.set_xticklabels(l_labels, fontsize=8.0, fontweight="bold", color=DARK)
    ax2.set_ylabel("Decode tok/s at Full Depth → Higher is better", fontsize=9.6, fontweight="bold", color=DARK)
    ax2.set_title("octaquanta-llama.cpp (-fa 1, q4_0 KV)", fontsize=11.6, fontweight="bold", color=DARK, pad=10)
    ax2.set_ylim(0, 120)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5, 0.022,
        "Greedy temp=0, 256 generated tokens after reading full 7,135-token (8K ctx) or 14,855-token (16K ctx) memo with 5 buried needles at 10%/30%/50%/75%/93% depth. 0 echoes, 0 loops across all 7 models.",
        ha="center", fontsize=8.0, color=MUTED,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.15, wspace=0.20)
    out = OUT_DIR / "bench_context_8k_16k.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("WROTE", out)


if __name__ == "__main__":
    make_quality_vs_size()
    make_strata_speed()
    make_llamacpp_speed()
    make_context_8k_16k()
