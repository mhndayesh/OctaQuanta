#!/usr/bin/env python3
"""Generate 3 crisp 200 DPI T-031 Muse-Glimmer-1.5-30B benchmark charts."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "benchmarks"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9})
TEAL, BLUE, PURPLE, ORANGE = "#0f9b8e", "#1d63ed", "#7c3aed", "#d97706"
SLATE, DARK_SLATE, GREEN = "#94a3b8", "#334155", "#059669"
BG, GRID, DARK, MUTED = "#f4f7fb", "#dce4ee", "#0f172a", "#475569"

BF16_GIB = 51.90
BF16_PPL = 6.6908
META_GIB = 14.60
META_PPL = 6.8444


def make_quality_vs_size() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=200, gridspec_kw={"width_ratios": [1.08, 1.15]})
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Muse-Glimmer-1.5-30B OctaQuanta (e4l4) — Size & Quality vs. Meta BF16 and INT4-Q4_K (T-031)",
        fontsize=13.8,
        fontweight="bold",
        color=DARK,
        y=0.96,
    )

    # Left: File sizes (GiB)
    s_names = [
        "Meta Official BF16",
        "Meta INT4-Q4_K",
        "OctaQuanta s4k",
        "OctaQuanta qtip30",
        "OctaQuanta qtip_mix",
        "OctaQuanta qtip25",
        "OctaQuanta e8p12",
    ]
    s_vals = [BF16_GIB, META_GIB, 13.77, 10.86, 10.18, 9.41, 7.95]
    s_cols = [SLATE, DARK_SLATE, BLUE, PURPLE, ORANGE, GREEN, TEAL]
    y1 = np.arange(len(s_names))[::-1]
    ax1.set_facecolor(BG)
    ax1.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    bars1 = ax1.barh(y1, s_vals, height=0.58, color=s_cols, edgecolor="white", linewidth=0.8, zorder=3)
    for idx, (bar, sz) in enumerate(zip(bars1, s_vals, strict=True)):
        if idx == 0:
            lbl = f"{sz:.2f} GiB  (1.0× base)"
        elif idx == 1:
            lbl = f"{sz:.2f} GiB  ({BF16_GIB / sz:.1f}×)"
        else:
            lbl = f"{sz:.2f} GiB  ({BF16_GIB / sz:.1f}×, {sz - META_GIB:+.2f} vs Meta)"
        ax1.text(
            sz + 0.9,
            bar.get_y() + bar.get_height() / 2,
            lbl,
            ha="left",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=DARK,
        )
    ax1.set_yticks(y1)
    ax1.set_yticklabels(s_names, fontsize=8.8, fontweight="bold", color=DARK)
    ax1.set_xlabel("GGUF File Size (GiB) ← Smaller is better", fontsize=9.6, fontweight="bold", color=DARK)
    ax1.set_title("Model Size vs. Meta Official BF16 & INT4-Q4_K", fontsize=11.4, fontweight="bold", color=DARK, pad=10)
    ax1.set_xlim(0, 74)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: WikiText-2 60x512 PPL + KLD annotations
    p_names = [
        "Meta INT4-Q4_K",
        "OctaQuanta s4k",
        "OctaQuanta qtip30",
        "OctaQuanta qtip_mix",
        "OctaQuanta qtip25",
        "OctaQuanta e8p12",
    ]
    p_vals = [META_PPL, 6.7764, 6.9520, 7.0435, 7.2505, 8.0740]
    p_kld = [None, 0.027, 0.064, 0.086, 0.124, 0.271]
    p_cols = [DARK_SLATE, BLUE, PURPLE, ORANGE, GREEN, TEAL]
    y2 = np.arange(len(p_names))[::-1]
    ax2.set_facecolor(BG)
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.axvline(BF16_PPL, color=SLATE, linestyle="--", linewidth=1.4, zorder=2, label=f"Official BF16 ({BF16_PPL:.3f})")
    ax2.axvline(META_PPL, color=DARK_SLATE, linestyle=":", linewidth=1.4, zorder=2, label=f"Meta INT4-Q4_K ({META_PPL:.3f})")
    bars2 = ax2.barh(y2, p_vals, height=0.56, color=p_cols, edgecolor="white", linewidth=0.8, zorder=3)
    for bar, val, kld in zip(bars2, p_vals, p_kld, strict=True):
        if kld is None:
            txt = f"{val:.4f}"
        elif val < META_PPL:
            txt = f"{val:.4f}  (beats Meta! | KLD {kld:.3f})"
        else:
            txt = f"{val:.4f}  (KLD {kld:.3f})"
        ax2.text(
            val + 0.03,
            bar.get_y() + bar.get_height() / 2,
            txt,
            ha="left",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=BLUE if (kld is not None and val < META_PPL) else DARK,
            zorder=5,
            bbox={"boxstyle": "square,pad=0.08", "facecolor": BG, "edgecolor": "none", "alpha": 0.90},
        )
    ax2.set_yticks(y2)
    ax2.set_yticklabels(p_names, fontsize=8.8, fontweight="bold", color=DARK)
    ax2.set_xlabel("WikiText-2 Perplexity (60×512) ← Lower is better", fontsize=9.6, fontweight="bold", color=DARK)
    ax2.set_title("Perplexity & Mean KLD vs. BF16 Reference", fontsize=11.4, fontweight="bold", color=DARK, pad=10)
    ax2.set_xlim(6.50, 8.95)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.025,
        "All 5 OctaQuanta e4l4 GGUFs fit 100% in 16 GB VRAM (zero CPU offload). Quantized directly from BF16 without QAT; 20/20 needle & coding checks passed.",
        ha="center",
        fontsize=8.1,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.125, right=0.97, top=0.84, bottom=0.135, wspace=0.33)
    out = OUT_DIR / "muse15_quality_vs_size.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("WROTE", out)


def make_llamacpp_speed() -> None:
    labels = [
        "Meta INT4\n14.60 GiB",
        "S4_K\n13.77 GiB",
        "QTIP-3.0\n10.86 GiB",
        "QTIP-Mix\n10.18 GiB",
        "QTIP-2.5\n9.41 GiB",
        "E8P12\n7.95 GiB",
    ]
    short_labels = ["Meta INT4-Q4_K", "S4_K", "QTIP-3.0", "QTIP-Mix", "QTIP-2.5", "E8P12"]
    tg_1g = [37.68, 37.02, 23.21, 25.37, 28.44, 44.16]
    tg_2g = [31.21, 30.02, 20.74, 22.18, 23.58, 39.26]
    pp512_1g = [1494.01, 1126.34, 1008.83, 1014.29, 1016.94, 1250.50]
    pp2048_2g = [2173.21, 1680.09, 1506.99, 1512.02, 1511.87, 1753.36]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=200, gridspec_kw={"width_ratios": [1.18, 1.05]})
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "octaquanta-llama.cpp — Muse-Glimmer-1.5-30B Speed vs. Meta INT4-Q4_K (T-031 Round 5)",
        fontsize=13.9,
        fontweight="bold",
        color=DARK,
        y=0.96,
    )

    # Left: Decode tg128 (1-GPU vs 2-GPU)
    x = np.arange(len(labels))
    w = 0.36
    ax1.set_facecolor(BG)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    b1 = ax1.bar(x - w / 2, tg_1g, w, label="1-GPU Full-VRAM (tg128)", color=BLUE, edgecolor="white", linewidth=0.7, zorder=3)
    b2 = ax1.bar(x + w / 2, tg_2g, w, label="2-GPU -sm layer -ts 1/1 (tg128)", color=TEAL, edgecolor="white", linewidth=0.7, zorder=3)
    for bars, col in ((b1, BLUE), (b2, TEAL)):
        for bar in bars:
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.7,
                f"{bar.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color=col,
            )
    ax1.annotate(
        "+17.2% 1G / +25.8% 2G\nvs Meta (nearly ½ size)",
        xy=(5 - w / 2, 44.16),
        xytext=(3.75, 49.0),
        ha="center",
        fontsize=7.6,
        fontweight="bold",
        color=DARK,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#e6f6f4", "edgecolor": TEAL, "linewidth": 0.9},
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.1},
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3, fontweight="bold", color=DARK)
    ax1.set_ylabel("Decode (tok/s) → Higher is better", fontsize=9.6, fontweight="bold", color=DARK)
    ax1.set_title("Decode Speed (tg128, Full-VRAM 1-GPU vs. 2-GPU)", fontsize=11.3, fontweight="bold", color=DARK, pad=10)
    ax1.set_ylim(0, 56.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Prefill (1-GPU pp512 vs 2-GPU pp2048)
    y = np.arange(len(short_labels))[::-1]
    h = 0.36
    ax2.set_facecolor(BG)
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    bp1 = ax2.barh(y + h / 2, pp512_1g, height=h, label="1-GPU pp512", color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    bp2 = ax2.barh(y - h / 2, pp2048_2g, height=h, label="2-GPU pp2048 (-ts 1/1)", color=GREEN, edgecolor="white", linewidth=0.6, zorder=3)
    for bar, val in zip(bp1, pp512_1g, strict=True):
        ax2.text(val + 32, bar.get_y() + bar.get_height() / 2, f"{val:,.0f}", ha="left", va="center", fontsize=7.8, fontweight="bold", color=BLUE)
    for bar, val in zip(bp2, pp2048_2g, strict=True):
        ax2.text(val + 32, bar.get_y() + bar.get_height() / 2, f"{val:,.0f}", ha="left", va="center", fontsize=7.8, fontweight="bold", color=GREEN)
    ax2.set_yticks(y)
    ax2.set_yticklabels(short_labels, fontsize=8.8, fontweight="bold", color=DARK)
    ax2.set_xlabel("Prompt Prefill (tok/s) → Higher is better", fontsize=9.6, fontweight="bold", color=DARK)
    ax2.set_title("Prompt Reading Speed: 1-GPU pp512 vs. 2-GPU pp2048", fontsize=11.3, fontweight="bold", color=DARK, pad=10)
    ax2.set_xlim(0, 2550)
    ax2.set_ylim(-0.65, len(short_labels) + 0.35)
    ax2.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.2, ncol=2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.025,
        "RX 9070 XT 16 GB (gfx1201, -ngl 99 -fa 1 -ub 512, Round 5 + uint2 LDS alignment fix, AutoTune v3). Zero -ot CPU offload on all 5 variants.",
        ha="center",
        fontsize=8.1,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.15, wspace=0.28)
    out = OUT_DIR / "muse15_llamacpp_speed.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("WROTE", out)


def make_strata_speed() -> None:
    labels = ["E8P12", "S4_K", "QTIP-3.0", "QTIP-Mix", "QTIP-2.5"]
    x_labels = [
        "E8P12\n9.11 GiB",
        "S4_K\n14.92 GiB",
        "QTIP-2.5\n10.56 GiB",
        "QTIP-Mix\n11.33 GiB",
        "QTIP-3.0\n12.02 GiB",
    ]
    # Left panel order: E8P12, S4_K, QTIP-3.0, QTIP-Mix, QTIP-2.5
    pf_r1 = [348.17, 331.23, 313.16, 304.92, 291.94]
    pf_r5_512 = [715.82, 682.37, 638.52, 618.27, 580.49]
    pf_r5_2048 = [595.27, 571.10, 544.78, 530.48, 518.08]
    # Right panel order: E8P12, S4_K, QTIP-2.5, QTIP-Mix, QTIP-3.0
    tg_r3 = [27.59, 22.95, 21.09, 20.92, 20.78]
    tg_r5 = [35.24, 30.23, 21.96, 21.28, 20.82]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=200, gridspec_kw={"width_ratios": [1.14, 1.08]})
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Strata-odce8 v2 — Muse-Glimmer-1.5-30B Prefill & Decode Progression (1× RX 9070 XT)",
        fontsize=13.9,
        fontweight="bold",
        color=DARK,
        y=0.96,
    )

    # Left: Prefill (R1 pp512 vs R5 pp512 vs R5 pp2048)
    y = np.arange(len(labels))[::-1]
    h = 0.25
    ax1.set_facecolor(BG)
    ax1.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    b_r1 = ax1.barh(y + h, pf_r1, height=h, label="Round 1 pp512", color=SLATE, edgecolor="white", linewidth=0.6, zorder=3)
    b_r5p = ax1.barh(y, pf_r5_512, height=h, label="Round 5 pp512 (WMMA + AutoTune v3)", color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    b_r5l = ax1.barh(y - h, pf_r5_2048, height=h, label="Round 5 pp2048 (BK=16 GQA)", color=TEAL, edgecolor="white", linewidth=0.6, zorder=3)
    for bars, col in ((b_r1, DARK_SLATE), (b_r5p, BLUE), (b_r5l, TEAL)):
        for bar in bars:
            val = bar.get_width()
            ax1.text(val + 11, bar.get_y() + bar.get_height() / 2, f"{val:,.0f}", ha="left", va="center", fontsize=7.5, fontweight="bold", color=col)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.0, fontweight="bold", color=DARK)
    ax1.set_xlabel("Prefill (tok/s) → Higher is better", fontsize=9.6, fontweight="bold", color=DARK)
    ax1.set_title("Prompt Prefill: Round 1 → Round 5 (up to 2.06×)", fontsize=11.4, fontweight="bold", color=DARK, pad=10)
    ax1.set_xlim(0, 865)
    ax1.set_ylim(-0.6, len(labels) + 0.6)
    ax1.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.8, ncol=2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Decode tg128 (Round 3 vs Round 5)
    x = np.arange(len(x_labels))
    w = 0.36
    ax2.set_facecolor(BG)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    bd3 = ax2.bar(x - w / 2, tg_r3, w, label="Round 3 (tg128)", color=SLATE, edgecolor="white", linewidth=0.7, zorder=3)
    bd5 = ax2.bar(x + w / 2, tg_r5, w, label="Round 5 (zero-LDS + AutoTune v3)", color=TEAL, edgecolor="white", linewidth=0.7, zorder=3)
    for bars, col in ((bd3, DARK_SLATE), (bd5, TEAL)):
        for bar in bars:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)
    ax2.text(0 + w / 2, 35.24 + 2.8, "+27.7%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=GREEN)
    ax2.text(1 + w / 2, 30.23 + 2.8, "+31.7%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=GREEN)
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.4, fontweight="bold", color=DARK)
    ax2.set_ylabel("Decode (tok/s) → Higher is better", fontsize=9.6, fontweight="bold", color=DARK)
    ax2.set_title("Decode Speed: Round 3 → Round 5 (tg128)", fontsize=11.4, fontweight="bold", color=DARK, pad=10)
    ax2.set_ylim(0, 44.0)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.025,
        "Strata-odce8 v2 (.strata v2, 1× RX 9070 XT, RDNA4 WMMA up to 48.4 TFLOPS, BK=16 GQA, AutoTune v3). 5/5 graph_parity_64: True; Qwen4 v1.1 MoE zero-regression verified.",
        ha="center",
        fontsize=8.0,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.075, right=0.97, top=0.83, bottom=0.155, wspace=0.23)
    out = OUT_DIR / "muse15_strata_speed.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("WROTE", out)


def main() -> None:
    make_quality_vs_size()
    make_llamacpp_speed()
    make_strata_speed()


if __name__ == "__main__":
    main()
