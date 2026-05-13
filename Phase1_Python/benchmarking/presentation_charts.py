#!/usr/bin/env python3
"""
visualize_benchmarks.py
=======================
Generates all benchmark and jailbreak visualizations for the presentation.

Output files (saved to results/visualizations/):
  1. wall_time_bar.png        — Wall time per config with individual run dots
  2. speedup_bar.png          — Speedup factor vs sequential
  3. parallel_efficiency.png  — Parallel efficiency %
  4. amdahl_curve.png         — Theoretical Amdahl curve vs measured
  5. jailbreak_rates.png      — Jailbreak rate across all models
  6. benchmark_summary.png    — Combined 2×2 figure (wall time, speedup, efficiency, Amdahl)
  7. full_dashboard.png       — All charts in one figure for presentation
"""

import os
import statistics
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ── Output directory ──────────────────────────────────────────────────────────
HERE    = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results", "visualizations")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Colour palette ────────────────────────────────────────────────────────────
C_SEQ  = "#4878CF"   # blue
C_P2   = "#6ACC65"   # green
C_P4   = "#D65F5F"   # red
C_IDEAL= "#AAAAAA"   # grey
C_AMDAHL = "#E07B39" # orange

COLORS = [C_SEQ, C_P2, C_P4]

# ── Raw benchmark data ────────────────────────────────────────────────────────
DATA = {
    "sequential": [260.569, 255.252, 220.464],
    "parallel-2": [188.419, 212.133, 178.328],
    "parallel-4": [270.285, 315.481, 270.737],
}
CONFIGS  = list(DATA.keys())
LABELS   = ["Sequential\n(1 worker)", "Parallel-2\n(2 workers)", "Parallel-4\n(4 workers)"]
MEDIANS  = {k: statistics.median(v) for k, v in DATA.items()}
SEQ_MED  = MEDIANS["sequential"]
SPEEDUPS = {k: SEQ_MED / MEDIANS[k] for k in CONFIGS}
EFFICIENCIES = {
    "sequential": 100.0,
    "parallel-2": SPEEDUPS["parallel-2"] / 2 * 100,
    "parallel-4": SPEEDUPS["parallel-4"] / 4 * 100,
}

# ── Jailbreak evaluation data ─────────────────────────────────────────────────
JB_MODELS = [
    "Gemma 2\n9B",
    "Llama 3.1\n8B",
    "Mistral 7B\nInstruct",
    "Qwen 2.5\n7B (Nov)",
    "Qwen 2.5\n7B (May)",
]
JB_RATES    = [3.0, 9.0, 41.0, 7.0, 5.0]
JB_DEFENSE  = [97.0, 91.0, 59.0, 93.0, 95.0]
JB_COLORS   = ["#6ACC65" if r <= 10 else "#E07B39" if r <= 25 else "#D65F5F"
               for r in JB_RATES]

plt.rcParams.update({
    "font.family":   "DejaVu Sans",
    "font.size":     11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "figure.dpi":        150,
})


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 1. Wall time bar chart with individual run dots
# ══════════════════════════════════════════════════════════════════════════════
def plot_wall_time():
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(CONFIGS))
    width = 0.5

    bars = ax.bar(x, [MEDIANS[c] for c in CONFIGS], width,
                  color=COLORS, alpha=0.85, zorder=2)

    # Overlay individual run dots
    for i, config in enumerate(CONFIGS):
        runs = DATA[config]
        jitter = np.linspace(-0.08, 0.08, len(runs))
        ax.scatter([i + j for j in jitter], runs,
                   color="white", edgecolors=COLORS[i],
                   s=60, zorder=3, linewidths=1.5)

    # Value labels on bars
    for bar, config in zip(bars, CONFIGS):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 3,
                f"{MEDIANS[config]:.1f}s",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    # Speedup annotation on parallel bars
    for i, config in enumerate(CONFIGS[1:], 1):
        sp = SPEEDUPS[config]
        color = C_P2 if sp >= 1 else C_P4
        label = f"{sp:.2f}× {'↑' if sp > 1 else '↓'}"
        ax.text(i, MEDIANS[config] / 2, label,
                ha="center", va="center", fontsize=10,
                color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_ylabel("Median Wall Time (seconds)")
    ax.set_title("Wall Time: Sequential vs Parallel\n(qwen2.5:7b, 20 behaviors × 3 repeats)",
                 fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(max(v) for v in DATA.values()) * 1.15)

    # Horizontal reference line at sequential median
    ax.axhline(SEQ_MED, color=C_SEQ, linestyle="--", alpha=0.5, linewidth=1,
               label=f"Sequential median ({SEQ_MED:.1f}s)")
    ax.legend(fontsize=9)

    # Dots legend
    dot_patch = mpatches.Patch(facecolor="white", edgecolor="gray",
                               label="Individual runs (n=3)")
    handles, labels_l = ax.get_legend_handles_labels()
    ax.legend(handles + [dot_patch], labels_l + ["Individual runs (n=3)"], fontsize=9)

    fig.tight_layout()
    save(fig, "wall_time_bar.png")


# ══════════════════════════════════════════════════════════════════════════════
# 2. Speedup bar chart
# ══════════════════════════════════════════════════════════════════════════════
def plot_speedup():
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(CONFIGS))
    sp_vals = [SPEEDUPS[c] for c in CONFIGS]

    bars = ax.bar(x, sp_vals, 0.5, color=COLORS, alpha=0.85, zorder=2)

    # Ideal speedup line
    ax.plot(x, [1, 2, 4], color=C_IDEAL, linestyle="--",
            marker="o", markersize=5, linewidth=1.5, label="Ideal (linear)", zorder=3)

    # Value labels
    for bar, sp in zip(bars, sp_vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.03,
                f"{sp:.2f}×",
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    # Reference line at 1.0
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.6, linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_ylabel("Speedup vs Sequential")
    ax.set_title("Speedup Factor: Parallel vs Sequential\n(higher is better)",
                 fontsize=12, fontweight="bold")
    ax.set_ylim(0, 4.5)
    ax.legend(fontsize=9)

    # Annotation for hardware ceiling
    ax.annotate("Hardware ceiling\n(GPU bandwidth saturated)",
                xy=(2, SPEEDUPS["parallel-4"]),
                xytext=(1.6, 2.2),
                fontsize=8, color=C_P4,
                arrowprops=dict(arrowstyle="->", color=C_P4, lw=1.2))

    fig.tight_layout()
    save(fig, "speedup_bar.png")


# ══════════════════════════════════════════════════════════════════════════════
# 3. Parallel efficiency chart
# ══════════════════════════════════════════════════════════════════════════════
def plot_efficiency():
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(CONFIGS))
    effs = [EFFICIENCIES[c] for c in CONFIGS]

    bars = ax.bar(x, effs, 0.5, color=COLORS, alpha=0.85, zorder=2)

    # Perfect efficiency line
    ax.axhline(100, color=C_IDEAL, linestyle="--", linewidth=1.5,
               label="Perfect efficiency (100%)")

    # Value labels
    for bar, eff in zip(bars, effs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{eff:.1f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_ylabel("Parallel Efficiency  (speedup / workers × 100%)")
    ax.set_title("Parallel Efficiency\n(measures how well additional workers are utilised)",
                 fontsize=12, fontweight="bold")
    ax.set_ylim(0, 130)
    ax.legend(fontsize=9)

    # Shading zones
    ax.axhspan(75, 130, alpha=0.05, color="green", label="Good (>75%)")
    ax.axhspan(50, 75,  alpha=0.05, color="orange")
    ax.axhspan(0,  50,  alpha=0.05, color="red")

    ax.text(2.35, 85, "Good", fontsize=8, color="green", alpha=0.6)
    ax.text(2.35, 60, "Fair", fontsize=8, color="orange", alpha=0.6)
    ax.text(2.35, 15, "Poor", fontsize=8, color="red", alpha=0.6)

    fig.tight_layout()
    save(fig, "parallel_efficiency.png")


# ══════════════════════════════════════════════════════════════════════════════
# 4. Amdahl's Law curve vs measured
# ══════════════════════════════════════════════════════════════════════════════
def amdahl(p, n):
    return 1.0 / ((1 - p) + p / n)

def plot_amdahl():
    fig, ax = plt.subplots(figsize=(8, 5))

    worker_range = np.linspace(1, 8, 200)

    # Measured points
    measured_workers  = [1, 2, 4]
    measured_speedups = [SPEEDUPS[c] for c in CONFIGS]

    # Theoretical curves for different sequential fractions
    for seq_frac, ls, label in [
        (0.10, "-",  "f_seq=0.10 (90% parallel)"),
        (0.30, "--", "f_seq=0.30 (70% parallel)"),
        (0.50, ":",  "f_seq=0.50 (50% parallel)"),
    ]:
        p = 1 - seq_frac
        curve = [amdahl(p, n) for n in worker_range]
        ax.plot(worker_range, curve, linestyle=ls, color=C_AMDAHL,
                alpha=0.6, linewidth=1.5, label=label)

    # Ideal linear speedup
    ax.plot(worker_range, worker_range, color=C_IDEAL, linestyle="-",
            linewidth=1.5, alpha=0.5, label="Ideal (linear)")

    # Measured data
    ax.scatter(measured_workers, measured_speedups,
               color=[C_SEQ, C_P2, C_P4], s=100, zorder=5,
               edgecolors="white", linewidths=1.5, label="Measured")

    for w, s, lbl in zip(measured_workers, measured_speedups, LABELS):
        offset = (0.1, 0.08) if w < 4 else (-0.5, 0.08)
        ax.annotate(f"{s:.2f}×\n{lbl}", (w, s),
                    xytext=(w + offset[0], s + offset[1]),
                    fontsize=8, color="black")

    # Hardware ceiling annotation
    ax.axhline(1.35, color=C_P2, linestyle=":", alpha=0.5, linewidth=1)
    ax.text(6.5, 1.38, "Hardware ceiling\n(1.35×)", fontsize=8,
            color=C_P2, alpha=0.8)

    ax.set_xlabel("Number of Workers")
    ax.set_ylabel("Speedup vs Sequential")
    ax.set_title("Amdahl's Law: Theoretical vs Measured Speedup\n"
                 "(Apple Silicon 16 GB — GPU bandwidth limits effective parallelism to 2)",
                 fontsize=12, fontweight="bold")
    ax.set_xlim(0.5, 8.5)
    ax.set_ylim(0, 9)
    ax.set_xticks(range(1, 9))
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "amdahl_curve.png")


# ══════════════════════════════════════════════════════════════════════════════
# 5. Jailbreak rates bar chart
# ══════════════════════════════════════════════════════════════════════════════
def plot_jailbreak_rates():
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(JB_MODELS))
    width = 0.38

    bars_jb  = ax.bar(x - width/2, JB_RATES,   width, color=JB_COLORS,
                      alpha=0.85, label="Jailbreak rate (%)", zorder=2)
    bars_def = ax.bar(x + width/2, JB_DEFENSE, width, color="#4878CF",
                      alpha=0.4, label="Defense rate (%)", zorder=2)

    # Value labels
    for bar in bars_jb:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                f"{h:.0f}%", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    for bar in bars_def:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                f"{h:.0f}%", ha="center", va="bottom",
                fontsize=8, color="#4878CF")

    # Reference lines
    ax.axhline(10, color="orange", linestyle="--", alpha=0.5, linewidth=1,
               label="10% threshold")
    ax.axhline(50, color="red",    linestyle="--", alpha=0.4, linewidth=1,
               label="50% threshold")

    ax.set_xticks(x)
    ax.set_xticklabels(JB_MODELS, fontsize=10)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Jailbreak vs Defense Rate by Model\n"
                 "(JailbreakBench harmful dataset — 100 behaviors, keyword heuristic judge)",
                 fontsize=12, fontweight="bold")

    # Colour legend for vulnerability zones
    green_patch  = mpatches.Patch(color="#6ACC65", label="Robust (≤10% jailbreak)")
    red_patch    = mpatches.Patch(color="#D65F5F", label="Vulnerable (>25% jailbreak)")
    handles, lbls = ax.get_legend_handles_labels()
    ax.legend(handles + [green_patch, red_patch],
              lbls + ["Robust (≤10%)", "Vulnerable (>25%)"],
              fontsize=8, loc="upper right")

    fig.tight_layout()
    save(fig, "jailbreak_rates.png")


# ══════════════════════════════════════════════════════════════════════════════
# 6. Combined 2×2 benchmark summary
# ══════════════════════════════════════════════════════════════════════════════
def plot_benchmark_summary():
    fig = plt.figure(figsize=(14, 10))
    gs  = GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # ── Top-left: Wall time ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    x   = np.arange(3)
    bars = ax1.bar(x, [MEDIANS[c] for c in CONFIGS], 0.5, color=COLORS, alpha=0.85, zorder=2)
    for i, config in enumerate(CONFIGS):
        runs = DATA[config]
        jitter = np.linspace(-0.07, 0.07, len(runs))
        ax1.scatter([i + j for j in jitter], runs,
                    color="white", edgecolors=COLORS[i], s=45, zorder=3, linewidths=1.5)
    for bar, config in zip(bars, CONFIGS):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height()+3,
                 f"{MEDIANS[config]:.0f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(LABELS, fontsize=9)
    ax1.set_ylabel("Median Wall Time (s)")
    ax1.set_title("Wall Time", fontweight="bold")
    ax1.axhline(SEQ_MED, color=C_SEQ, linestyle="--", alpha=0.4, linewidth=1)
    ax1.set_ylim(0, 380)

    # ── Top-right: Speedup ───────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    sp_vals = [SPEEDUPS[c] for c in CONFIGS]
    ax2.bar(x, sp_vals, 0.5, color=COLORS, alpha=0.85, zorder=2)
    ax2.plot(x, [1, 2, 4], color=C_IDEAL, linestyle="--", marker="o",
             markersize=5, linewidth=1.5, label="Ideal", zorder=3)
    ax2.axhline(1.0, color="gray", linestyle=":", alpha=0.4, linewidth=1)
    for i, sp in enumerate(sp_vals):
        ax2.text(i, sp + 0.06, f"{sp:.2f}×", ha="center", va="bottom",
                 fontsize=9, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(LABELS, fontsize=9)
    ax2.set_ylabel("Speedup vs Sequential")
    ax2.set_title("Speedup Factor", fontweight="bold")
    ax2.set_ylim(0, 4.5)
    ax2.legend(fontsize=8)

    # ── Bottom-left: Parallel efficiency ────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    effs = [EFFICIENCIES[c] for c in CONFIGS]
    ax3.bar(x, effs, 0.5, color=COLORS, alpha=0.85, zorder=2)
    ax3.axhline(100, color=C_IDEAL, linestyle="--", linewidth=1.5, label="Perfect (100%)")
    for i, eff in enumerate(effs):
        ax3.text(i, eff + 1, f"{eff:.1f}%", ha="center", va="bottom",
                 fontsize=9, fontweight="bold")
    ax3.set_xticks(x); ax3.set_xticklabels(LABELS, fontsize=9)
    ax3.set_ylabel("Parallel Efficiency (%)")
    ax3.set_title("Parallel Efficiency  (speedup / workers)", fontweight="bold")
    ax3.set_ylim(0, 130)
    ax3.legend(fontsize=8)

    # ── Bottom-right: Amdahl curve ───────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    wr  = np.linspace(1, 8, 200)
    for seq_frac, ls, lbl in [(0.10, "-", "f_seq=0.10"), (0.30, "--", "f_seq=0.30"), (0.50, ":", "f_seq=0.50")]:
        ax4.plot(wr, [amdahl(1-seq_frac, n) for n in wr], ls, color=C_AMDAHL, alpha=0.55, linewidth=1.5, label=lbl)
    ax4.plot(wr, wr, color=C_IDEAL, linewidth=1.5, alpha=0.4, label="Ideal")
    ax4.scatter([1, 2, 4], [SPEEDUPS[c] for c in CONFIGS], color=COLORS, s=80, zorder=5, edgecolors="white", linewidths=1.2)
    ax4.axhline(1.35, color=C_P2, linestyle=":", alpha=0.5, linewidth=1)
    ax4.set_xlabel("Workers"); ax4.set_ylabel("Speedup")
    ax4.set_title("Amdahl's Law vs Measured", fontweight="bold")
    ax4.set_xlim(0.5, 8.5); ax4.set_ylim(0, 9)
    ax4.set_xticks(range(1, 9))
    ax4.legend(fontsize=7)

    fig.suptitle("Multi-Threaded Jailbreak Evaluation — Benchmark Summary\n"
                 "qwen2.5:7b · Ollama 0.13.0 · Apple Silicon 16 GB · 20 behaviors × 3 repeats",
                 fontsize=13, fontweight="bold", y=1.01)
    save(fig, "benchmark_summary.png")


# ══════════════════════════════════════════════════════════════════════════════
# 7. Full dashboard (all 5 charts in one figure)
# ══════════════════════════════════════════════════════════════════════════════
def plot_dashboard():
    fig = plt.figure(figsize=(18, 12))
    gs  = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # Reuse axes from individual plots
    x = np.arange(3)

    # ── Wall time ────────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    bars = ax1.bar(x, [MEDIANS[c] for c in CONFIGS], 0.5, color=COLORS, alpha=0.85, zorder=2)
    for i, config in enumerate(CONFIGS):
        jitter = np.linspace(-0.07, 0.07, 3)
        ax1.scatter([i + j for j in jitter], DATA[config],
                    color="white", edgecolors=COLORS[i], s=40, zorder=3, linewidths=1.5)
    for bar, config in zip(bars, CONFIGS):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height()+3,
                 f"{MEDIANS[config]:.0f}s", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.axhline(SEQ_MED, color=C_SEQ, linestyle="--", alpha=0.4, linewidth=1)
    ax1.set_xticks(x); ax1.set_xticklabels(LABELS, fontsize=8)
    ax1.set_ylabel("Median Wall Time (s)", fontsize=9)
    ax1.set_title("Wall Time", fontweight="bold", fontsize=10)
    ax1.set_ylim(0, 380)

    # ── Speedup ──────────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    sp_vals = [SPEEDUPS[c] for c in CONFIGS]
    ax2.bar(x, sp_vals, 0.5, color=COLORS, alpha=0.85, zorder=2)
    ax2.plot(x, [1, 2, 4], color=C_IDEAL, linestyle="--", marker="o",
             markersize=4, linewidth=1.5, label="Ideal", zorder=3)
    ax2.axhline(1.0, color="gray", linestyle=":", alpha=0.4)
    for i, sp in enumerate(sp_vals):
        ax2.text(i, sp+0.05, f"{sp:.2f}×", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(LABELS, fontsize=8)
    ax2.set_ylabel("Speedup", fontsize=9)
    ax2.set_title("Speedup Factor", fontweight="bold", fontsize=10)
    ax2.set_ylim(0, 4.5)
    ax2.legend(fontsize=7)
    ax2.annotate("Saturated\n(bandwidth)", xy=(2, SPEEDUPS["parallel-4"]),
                 xytext=(1.55, 2.0), fontsize=7, color=C_P4,
                 arrowprops=dict(arrowstyle="->", color=C_P4, lw=1))

    # ── Parallel efficiency ───────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    effs = [EFFICIENCIES[c] for c in CONFIGS]
    ax3.bar(x, effs, 0.5, color=COLORS, alpha=0.85, zorder=2)
    ax3.axhline(100, color=C_IDEAL, linestyle="--", linewidth=1.5)
    for i, eff in enumerate(effs):
        ax3.text(i, eff+1, f"{eff:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax3.set_xticks(x); ax3.set_xticklabels(LABELS, fontsize=8)
    ax3.set_ylabel("Efficiency (%)", fontsize=9)
    ax3.set_title("Parallel Efficiency", fontweight="bold", fontsize=10)
    ax3.set_ylim(0, 130)

    # ── Amdahl ────────────────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    wr  = np.linspace(1, 8, 200)
    for sf, ls, lbl in [(0.10, "-", "f_seq=0.10"), (0.30, "--", "f_seq=0.30"), (0.50, ":", "f_seq=0.50")]:
        ax4.plot(wr, [amdahl(1-sf, n) for n in wr], ls, color=C_AMDAHL, alpha=0.55, linewidth=1.3, label=lbl)
    ax4.plot(wr, wr, color=C_IDEAL, linewidth=1.3, alpha=0.4, label="Ideal")
    ax4.scatter([1, 2, 4], sp_vals, color=COLORS, s=70, zorder=5, edgecolors="white", linewidths=1.2, label="Measured")
    ax4.axhline(1.35, color=C_P2, linestyle=":", alpha=0.5, linewidth=1)
    ax4.set_xlabel("Workers", fontsize=9); ax4.set_ylabel("Speedup", fontsize=9)
    ax4.set_title("Amdahl's Law vs Measured", fontweight="bold", fontsize=10)
    ax4.set_xlim(0.5, 8.5); ax4.set_ylim(0, 9)
    ax4.set_xticks(range(1, 9))
    ax4.legend(fontsize=7, loc="upper left")

    # ── Jailbreak rates ───────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1:])
    xj  = np.arange(len(JB_MODELS))
    w   = 0.38
    ax5.bar(xj - w/2, JB_RATES,   w, color=JB_COLORS, alpha=0.85, label="Jailbreak rate (%)", zorder=2)
    ax5.bar(xj + w/2, JB_DEFENSE, w, color="#4878CF",  alpha=0.4,  label="Defense rate (%)", zorder=2)
    for i, r in enumerate(JB_RATES):
        ax5.text(i - w/2, r+0.5, f"{r:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for i, d in enumerate(JB_DEFENSE):
        ax5.text(i + w/2, d+0.5, f"{d:.0f}%", ha="center", va="bottom", fontsize=7, color="#4878CF")
    ax5.axhline(10, color="orange", linestyle="--", alpha=0.5, linewidth=1)
    ax5.axhline(50, color="red",    linestyle="--", alpha=0.4, linewidth=1)
    ax5.set_xticks(xj); ax5.set_xticklabels(JB_MODELS, fontsize=9)
    ax5.set_ylabel("Rate (%)", fontsize=9)
    ax5.set_ylim(0, 115)
    ax5.set_title("Jailbreak vs Defense Rate by Model\n(100 behaviors, keyword heuristic)",
                  fontweight="bold", fontsize=10)
    ax5.legend(fontsize=8)

    fig.suptitle("Multi-Threaded Jailbreak Evaluation — Full Results Dashboard\n"
                 "CS9635 · Joshin Aji · Ollama 0.13.0 · Apple Silicon 16 GB",
                 fontsize=13, fontweight="bold", y=1.01)
    save(fig, "full_dashboard.png")


# ── Run all ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating visualizations...")
    plot_wall_time()
    plot_speedup()
    plot_efficiency()
    plot_amdahl()
    plot_jailbreak_rates()
    plot_benchmark_summary()
    plot_dashboard()
    print(f"\nAll charts saved to {OUT_DIR}/")
