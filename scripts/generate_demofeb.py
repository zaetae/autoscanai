#!/usr/bin/env python3
"""
Generate DemoFeb Presentation Images
======================================

Creates comprehensive visual documentation of ALL changes made
during the Feb 8-9, 2026 session:

  1. Threshold Tuning
  2. Graded Anatomical Penalties
  3. 5th Invalid Class
  4. Brain Consistency Auxiliary Head
  5. Preprocessing Selector
  + Overview / Timeline

Author: AutoScanAI Team
"""

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demofeb"
OUT.mkdir(exist_ok=True)

# Colors
C_BLUE = "#1565C0"
C_BLUE_BG = "#E3F2FD"
C_GREEN = "#2E7D32"
C_GREEN_BG = "#E8F5E9"
C_RED = "#C62828"
C_RED_BG = "#FFEBEE"
C_ORANGE = "#E65100"
C_ORANGE_BG = "#FFF3E0"
C_PURPLE = "#6A1B9A"
C_PURPLE_BG = "#F3E5F5"
C_GRAY = "#616161"
C_GRAY_BG = "#F5F5F5"
C_DARK = "#212121"
C_WHITE = "#FFFFFF"


def _title_bar(ax, text, y_top, color="#1A237E"):
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.2, y_top - 0.8), 9.6, 0.7,
        boxstyle="round,pad=0.08", facecolor=color, edgecolor="none"))
    ax.text(5, y_top - 0.45, text, fontsize=15, fontweight="bold",
            ha="center", va="center", color="white")


def _section_box(ax, x, y, w, h, title, lines, bg, border, title_color):
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.1",
        facecolor=bg, edgecolor=border, linewidth=1.5))
    ax.text(x + w/2, y + h - 0.25, title, fontsize=11,
            fontweight="bold", ha="center", color=title_color)
    ty = y + h - 0.6
    for line in lines:
        ax.text(x + 0.3, ty, line, fontsize=9, color="#333")
        ty -= 0.35


# ═══════════════════════════════════════════════════════════════════════
# 00 — SESSION OVERVIEW / TIMELINE
# ═══════════════════════════════════════════════════════════════════════

def gen_00_overview():
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Title bar (wide, for 14-unit canvas)
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.2, 9.0), 13.6, 0.7,
        boxstyle="round,pad=0.08", facecolor="#0D47A1", edgecolor="none"))
    ax.text(7, 9.35, "AutoScanAI — Feb 8-9 Session Overview", fontsize=15,
            fontweight="bold", ha="center", va="center", color="white")

    changes = [
        ("1", "Threshold Tuning", "Tuned anatomical thresholds via grid search.\n"
         "Reduced false-flag rate from 73.8% to 14.8%.",
         C_BLUE, C_BLUE_BG, "85 → 39 tests"),
        ("2", "Graded Anatomical Penalties", "Per-check penalties replace blunt cap.\n"
         "cam_center: 30pts, skull_edge: 20pts, tumor_area: 25pts, frag: 10pts.",
         C_GREEN, C_GREEN_BG, "85 reliability tests"),
        ("3", "5th Invalid Class", "Skull-only/noise/blank detection.\n"
         "99.1% detection rate, 1.4% skull FP, 0% real→invalid.",
         C_ORANGE, C_ORANGE_BG, "82+24 tests"),
        ("4", "Brain Consistency Aux Head", "Auxiliary head predicts brain mask.\n"
         "CAM outside-brain rate: 6.6% → 3.3% (50% reduction).",
         C_PURPLE, C_PURPLE_BG, "15 tests"),
        ("5", "Preprocessing Selector", "4 pipelines scored on brain-mask/skull/stability.\n"
         "Integrated into InferencePolicy.",
         C_RED, C_RED_BG, "25 tests"),
    ]

    y = 8.3
    for num, title, desc, color, bg, test_info in changes:
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.5, y - 1.3), 13.0, 1.4,
            boxstyle="round,pad=0.1", facecolor=bg, edgecolor=color, linewidth=2))
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.7, y - 1.1), 0.7, 1.0,
            boxstyle="round,pad=0.05", facecolor=color, edgecolor="none"))
        ax.text(1.05, y - 0.6, num, fontsize=16, fontweight="bold",
                ha="center", va="center", color="white")
        ax.text(1.7, y - 0.3, title, fontsize=12, fontweight="bold", color=color)
        ax.text(1.7, y - 0.75, desc, fontsize=9, color="#444")
        ax.text(12.5, y - 0.6, test_info, fontsize=8, ha="right",
                color=color, fontstyle="italic")
        y -= 1.55

    # Footer
    ax.text(7, 0.5, "Total: 5 features  |  14 files created  |  7 files modified  |  185+ tests passing",
            fontsize=10, ha="center", color=C_GRAY, fontstyle="italic")

    fig.savefig(OUT / "00_session_overview.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 01 — THRESHOLD TUNING
# ═══════════════════════════════════════════════════════════════════════

def gen_01_threshold_tuning():
    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.3)

    # --- Panel A: What & Why ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis("off")
    ax1.set_title("What Changed & Why", fontsize=13, fontweight="bold", color=C_BLUE)
    text = (
        "Problem:\n"
        "  Default anatomical thresholds flagged 73.8%\n"
        "  of CORRECT predictions as suspicious.\n"
        "  → Massive alert fatigue, users ignore warnings.\n\n"
        "Solution:\n"
        "  Grid search over 6,552 threshold combos.\n"
        "  Constraint: false-flag rate ≤ 15%.\n"
        "  Objective: maximize error catch rate.\n\n"
        "Files:\n"
        "  scripts/tune_anatomical_thresholds.py\n"
        "  baselines/v1/tuned_thresholds.json\n"
        "  src/anatomical_sanity.py (updated)"
    )
    ax1.text(0.05, 0.95, text, transform=ax1.transAxes, fontsize=9,
             verticalalignment="top", family="monospace", color="#333")

    # --- Panel B: Before/After ---
    ax2 = fig.add_subplot(gs[0, 1])
    metrics = ["Catch Rate", "False-Flag Rate"]
    old = [83.1, 73.8]
    new = [38.2, 14.8]
    x = np.arange(len(metrics))
    w = 0.35
    bars1 = ax2.bar(x - w/2, old, w, label="Before", color="#EF9A9A", edgecolor=C_RED)
    bars2 = ax2.bar(x + w/2, new, w, label="After", color="#A5D6A7", edgecolor=C_GREEN)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("Before vs After Tuning", fontsize=13, fontweight="bold", color=C_BLUE)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics)
    ax2.legend()
    ax2.set_ylim(0, 100)
    for bar, val in zip(bars1, old):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                 f"{val}%", ha="center", fontsize=10, fontweight="bold", color=C_RED)
    for bar, val in zip(bars2, new):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                 f"{val}%", ha="center", fontsize=10, fontweight="bold", color=C_GREEN)
    ax2.axhline(y=15, color=C_ORANGE, linestyle="--", alpha=0.7, label="15% constraint")

    # --- Panel C: Tuned threshold values ---
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.axis("off")
    ax3.set_title("Tuned Threshold Values", fontsize=13, fontweight="bold", color=C_BLUE)
    thresholds = [
        ("skull_overlap_warning", "0.15 → 0.27"),
        ("skull_overlap_critical", "0.30 → 0.54"),
        ("tumor_area_min", "0.005 → 0.035"),
        ("tumor_area_max_warning", "0.40 → 0.56"),
        ("tumor_area_max_critical", "0.50 → 0.71"),
        ("frag_warning", "2 → 3"),
        ("frag_critical", "4 → 6"),
    ]
    ax3.text(0.05, 0.95, "Parameter                    Old → New",
             transform=ax3.transAxes, fontsize=10, fontweight="bold",
             verticalalignment="top", family="monospace", color=C_DARK)
    for i, (name, change) in enumerate(thresholds):
        ax3.text(0.05, 0.85 - i * 0.11, f"{name:28s} {change}",
                 transform=ax3.transAxes, fontsize=9, family="monospace", color="#444")

    # --- Panel D: Impact summary ---
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")
    ax4.set_title("Impact Summary", fontsize=13, fontweight="bold", color=C_BLUE)
    impacts = [
        ("False-flag reduction", "73.8% → 14.8%", "5× fewer false alarms", C_GREEN),
        ("Catch rate trade-off", "83.1% → 38.2%", "Expected under constraint", C_ORANGE),
        ("Grid combos searched", "6,552", "Exhaustive search", C_BLUE),
        ("Total test images", "1,311", "Full test set", C_BLUE),
        ("New test cases", "+12", "Threshold loading tests", C_PURPLE),
    ]
    for i, (label, val, note, color) in enumerate(impacts):
        y = 0.88 - i * 0.18
        ax4.text(0.05, y, label, transform=ax4.transAxes, fontsize=10,
                 fontweight="bold", color=color)
        ax4.text(0.55, y, val, transform=ax4.transAxes, fontsize=10, color=C_DARK)
        ax4.text(0.55, y - 0.06, note, transform=ax4.transAxes, fontsize=8, color=C_GRAY)

    fig.suptitle("Feature 1: Anatomical Threshold Tuning", fontsize=16,
                 fontweight="bold", color="#0D47A1", y=1.02)
    fig.savefig(OUT / "01_threshold_tuning.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 02 — GRADED ANATOMICAL PENALTIES
# ═══════════════════════════════════════════════════════════════════════

def gen_02_graded_penalties():
    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.3)

    # --- Panel A: What & Why ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis("off")
    ax1.set_title("What Changed & Why", fontsize=13, fontweight="bold", color=C_GREEN)
    text = (
        "Problem:\n"
        "  ANY anatomical failure → same penalty.\n"
        "  cam_center_outside_brain (high precision)\n"
        "  treated same as fragmentation (noisy signal).\n"
        "  → Correct predictions unfairly penalized.\n\n"
        "Solution:\n"
        "  Per-check penalty table based on clinical\n"
        "  precision of each check. Max cap = 40 pts.\n\n"
        "Files:\n"
        "  src/reliability.py (modified)\n"
        "  tests/test_reliability.py (14 new tests)"
    )
    ax1.text(0.05, 0.95, text, transform=ax1.transAxes, fontsize=9,
             verticalalignment="top", family="monospace", color="#333")

    # --- Panel B: Penalty table visualization ---
    ax2 = fig.add_subplot(gs[0, 1])
    checks = ["cam_center\noutside_brain", "tumor_area\nrange", "skull_edge\noverlap", "cam\nfragmentation"]
    fail_vals = [30, 25, 20, 10]
    warn_vals = [10, 3, 3, 0]
    x = np.arange(len(checks))
    w = 0.35
    ax2.bar(x - w/2, fail_vals, w, label="Fail penalty", color="#EF5350", edgecolor=C_RED)
    ax2.bar(x + w/2, warn_vals, w, label="Warning penalty", color="#FFA726", edgecolor=C_ORANGE)
    ax2.set_title("Per-Check Penalty Points", fontsize=13, fontweight="bold", color=C_GREEN)
    ax2.set_ylabel("Penalty (pts from 100)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(checks, fontsize=8)
    ax2.legend()
    ax2.axhline(y=40, color=C_GRAY, linestyle="--", alpha=0.5)
    ax2.text(3.5, 41, "Max cap = 40", fontsize=8, color=C_GRAY)
    for i, (f, w_) in enumerate(zip(fail_vals, warn_vals)):
        ax2.text(i - 0.175, f + 1, str(f), ha="center", fontsize=9, fontweight="bold")
        ax2.text(i + 0.175, w_ + 1, str(w_), ha="center", fontsize=9, fontweight="bold")

    # --- Panel C: Before vs After logic ---
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.axis("off")
    ax3.set_title("Before → After", fontsize=13, fontweight="bold", color=C_GREEN)
    before = (
        "BEFORE (blunt):\n"
        "  if any_check_failed:\n"
        "      score -= 30  # same for everything\n"
        "  if warnings > 2:\n"
        "      score -= 15  # same for everything"
    )
    after = (
        "AFTER (graded):\n"
        "  for check in anatomical_checks:\n"
        "      penalty += PENALTIES[check.name][severity]\n"
        "  score -= min(penalty, 40)  # cap"
    )
    ax3.text(0.05, 0.95, before, transform=ax3.transAxes, fontsize=9,
             verticalalignment="top", family="monospace", color=C_RED)
    ax3.text(0.05, 0.42, after, transform=ax3.transAxes, fontsize=9,
             verticalalignment="top", family="monospace", color=C_GREEN)

    # --- Panel D: Monotonicity tests ---
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")
    ax4.set_title("Test Suite (85 tests)", fontsize=13, fontweight="bold", color=C_GREEN)
    tests = [
        "Per-check penalties verified (6 tests):",
        "  cam_center fail → -30, warn → -10",
        "  skull_edge fail → -20, warn → -3",
        "  tumor_area fail → -25, warn → -3",
        "",
        "Monotonicity verified (3 tests):",
        "  warning < fail for each check",
        "  more failures → lower score",
        "  worse severity → stronger penalty",
        "",
        "Cap at 40 verified (1 test):",
        "  all 4 checks failing = -40, not -85",
        "",
        "Backward compat (2 tests) + Reasons (2 tests)"
    ]
    for i, t in enumerate(tests):
        color = C_GREEN if t.startswith("  ") else C_DARK
        ax4.text(0.05, 0.95 - i * 0.072, t, transform=ax4.transAxes,
                 fontsize=9, family="monospace", color=color)

    fig.suptitle("Feature 2: Graded Anatomical Penalties", fontsize=16,
                 fontweight="bold", color="#1B5E20", y=1.02)
    fig.savefig(OUT / "02_graded_penalties.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 03 — 5TH INVALID CLASS
# ═══════════════════════════════════════════════════════════════════════

def gen_03_invalid_class():
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 3, hspace=0.4, wspace=0.35)

    # --- Panel A: What & Why ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis("off")
    ax1.set_title("What & Why", fontsize=12, fontweight="bold", color=C_ORANGE)
    text = (
        "Problem:\n"
        "  Model forced to classify ANY\n"
        "  input into 4 tumor classes.\n"
        "  Skull-only scans → false tumor.\n"
        "  Noise/blank → confident wrong.\n\n"
        "Solution:\n"
        "  5th class: 'invalid'\n"
        "  Train on generated negatives:\n"
        "    • Skull-only (brain mask invert)\n"
        "    • Corner crops\n"
        "    • Random noise\n"
        "    • Blank images\n\n"
        "  UI: 'Scan quality issue'\n"
        "  (not 'low confidence')"
    )
    ax1.text(0.05, 0.95, text, transform=ax1.transAxes, fontsize=8.5,
             verticalalignment="top", family="monospace", color="#333")

    # --- Panel B: Detection rates per type ---
    ax2 = fig.add_subplot(gs[0, 1])
    types = ["Skull\n(139)", "Corner\n(105)", "Noise\n(70)", "Blank\n(35)"]
    rates = [98.6, 99.0, 100.0, 100.0]
    colors = ["#FF7043", "#FFA726", "#66BB6A", "#66BB6A"]
    bars = ax2.bar(types, rates, color=colors, edgecolor="#333", linewidth=0.5)
    ax2.set_ylim(95, 101)
    ax2.set_title("Invalid Detection Rate", fontsize=12, fontweight="bold", color=C_ORANGE)
    ax2.set_ylabel("Detection %")
    for bar, val in zip(bars, rates):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 f"{val}%", ha="center", fontsize=10, fontweight="bold")
    ax2.axhline(y=99.1, color=C_BLUE, linestyle="--", alpha=0.7)
    ax2.text(3.5, 99.3, "Combined: 99.1%", fontsize=8, color=C_BLUE)

    # --- Panel C: Accuracy preservation ---
    ax3 = fig.add_subplot(gs[0, 2])
    classes = ["glioma", "menin.", "notumor", "pituit."]
    accs = [96.3, 99.3, 100.0, 99.7]
    colors3 = [C_BLUE, C_GREEN, C_GREEN, C_GREEN]
    bars3 = ax3.barh(classes, accs, color=["#90CAF9", "#A5D6A7", "#A5D6A7", "#A5D6A7"],
                      edgecolor=colors3)
    ax3.set_xlim(94, 101)
    ax3.set_title("4-Class Accuracy (5-class model)", fontsize=11,
                  fontweight="bold", color=C_ORANGE)
    ax3.set_xlabel("Accuracy %")
    for i, (bar, val) in enumerate(zip(bars3, accs)):
        ax3.text(val + 0.1, bar.get_y() + bar.get_height()/2,
                 f"{val}%", va="center", fontsize=9, fontweight="bold")

    # --- Panel D: Key stats ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.axis("off")
    ax4.set_title("Key Statistics", fontsize=12, fontweight="bold", color=C_ORANGE)
    stats = [
        ("Combined detection", "99.1%", "(346/349)", C_GREEN),
        ("Skull-only FP rate", "1.4%", "Target < 5% ✓", C_GREEN),
        ("4-class accuracy", "98.93%", "(1297/1311)", C_GREEN),
        ("Real → 'invalid'", "0/1311", "(0.00%)", C_GREEN),
        ("Training invalid imgs", "1,394", "(4 types)", C_BLUE),
        ("Testing invalid imgs", "349", "(4 types)", C_BLUE),
    ]
    for i, (label, val, note, color) in enumerate(stats):
        y = 0.88 - i * 0.15
        ax4.text(0.05, y, label, transform=ax4.transAxes, fontsize=10, color=C_DARK)
        ax4.text(0.6, y, val, transform=ax4.transAxes, fontsize=10,
                 fontweight="bold", color=color)
        ax4.text(0.8, y, note, transform=ax4.transAxes, fontsize=8, color=C_GRAY)

    # --- Panel E: Example invalid images ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_title("Example Invalid Images", fontsize=12, fontweight="bold", color=C_ORANGE)
    invalid_dir = ROOT / "data" / "Testing" / "invalid"
    examples = []
    for prefix in ["skull_", "corner_", "noise_", "blank_"]:
        for p in sorted(invalid_dir.glob(f"{prefix}*.jpg"))[:1]:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                examples.append((prefix.rstrip("_"), cv2.resize(img, (100, 100))))

    if len(examples) == 4:
        combined = np.zeros((200, 200), dtype=np.uint8)
        for i, (name, img) in enumerate(examples):
            r, c = divmod(i, 2)
            combined[r*100:(r+1)*100, c*100:(c+1)*100] = img
        ax5.imshow(combined, cmap="gray")
        labels = ["skull", "corner", "noise", "blank"]
        positions = [(25, 90), (125, 90), (25, 190), (125, 190)]
        for (x, y), label in zip(positions, labels):
            ax5.text(x, y, label, fontsize=8, color="yellow", fontweight="bold",
                     ha="center", bbox=dict(boxstyle="round,pad=0.1", facecolor="black", alpha=0.7))
    ax5.axis("off")

    # --- Panel F: Confusion matrix ---
    ax6 = fig.add_subplot(gs[1, 2])
    cm = np.array([
        [289, 11, 0, 0, 0],
        [0, 304, 2, 0, 0],
        [0, 0, 405, 0, 0],
        [0, 1, 0, 299, 0],
        [0, 0, 0, 0, 0],  # no invalid test data in 4-class
    ])
    ax6.imshow(cm, cmap="Blues", aspect="auto")
    ax6.set_title("Confusion Matrix (4-class test)", fontsize=11,
                  fontweight="bold", color=C_ORANGE)
    labels = ["gli", "men", "not", "pit", "inv"]
    ax6.set_xticks(range(5))
    ax6.set_xticklabels(labels, fontsize=8)
    ax6.set_yticks(range(5))
    ax6.set_yticklabels(labels, fontsize=8)
    ax6.set_xlabel("Predicted")
    ax6.set_ylabel("True")
    for i in range(5):
        for j in range(5):
            val = cm[i, j]
            if val > 0:
                ax6.text(j, i, str(val), ha="center", va="center",
                         fontsize=8, color="white" if val > 200 else "black")

    fig.suptitle("Feature 3: 5th Invalid Class — Non-Diagnostic Detection", fontsize=16,
                 fontweight="bold", color="#BF360C", y=1.02)
    fig.savefig(OUT / "03_invalid_class.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 04 — BRAIN CONSISTENCY AUXILIARY HEAD
# ═══════════════════════════════════════════════════════════════════════

def gen_04_brain_consistency():
    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(2, 3, hspace=0.4, wspace=0.35)

    # --- Panel A: What & Why ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis("off")
    ax1.set_title("What & Why", fontsize=12, fontweight="bold", color=C_PURPLE)
    text = (
        "Problem:\n"
        "  CAM activations outside brain region.\n"
        "  6.6% of predictions have CAM center\n"
        "  outside the brain mask.\n"
        "  → Unreliable explanations.\n\n"
        "Solution:\n"
        "  Auxiliary head on layer4 features\n"
        "  predicts brain mask (14×14→224×224).\n\n"
        "  Loss = cls + 0.3 × brain_consistency\n"
        "  brain_consistency = BCE(pred, gt_mask)\n"
        "    + 0.5 × outside_activation_penalty\n\n"
        "  Only ~33K extra parameters."
    )
    ax1.text(0.05, 0.95, text, transform=ax1.transAxes, fontsize=8.5,
             verticalalignment="top", family="monospace", color="#333")

    # --- Panel B: Architecture diagram ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    ax2.set_title("Architecture", fontsize=12, fontweight="bold", color=C_PURPLE)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)

    # Input
    ax2.add_patch(mpatches.FancyBboxPatch((1, 8.5), 2, 0.8,
                  boxstyle="round,pad=0.05", facecolor="#E1F5FE", edgecolor=C_BLUE))
    ax2.text(2, 8.9, "Input\n1×224×224", fontsize=7, ha="center", va="center")

    # ResNet backbone
    ax2.add_patch(mpatches.FancyBboxPatch((1, 6), 2, 2,
                  boxstyle="round,pad=0.05", facecolor=C_BLUE_BG, edgecolor=C_BLUE))
    ax2.text(2, 7, "ResNet18\nBackbone", fontsize=8, ha="center", va="center", fontweight="bold")
    ax2.annotate("", xy=(2, 8.5), xytext=(2, 8.0), arrowprops=dict(arrowstyle="->", color=C_DARK))

    # Layer4 output
    ax2.add_patch(mpatches.FancyBboxPatch((1, 4.5), 2, 1,
                  boxstyle="round,pad=0.05", facecolor="#FFF3E0", edgecolor=C_ORANGE))
    ax2.text(2, 5, "Layer4\n512×14×14", fontsize=7, ha="center", va="center")
    ax2.annotate("", xy=(2, 6), xytext=(2, 5.5), arrowprops=dict(arrowstyle="->", color=C_DARK))

    # FC head
    ax2.add_patch(mpatches.FancyBboxPatch((0.3, 2.5), 2, 1.2,
                  boxstyle="round,pad=0.05", facecolor=C_GREEN_BG, edgecolor=C_GREEN))
    ax2.text(1.3, 3.1, "FC → 4 classes\n(cls_loss)", fontsize=7, ha="center", va="center")
    ax2.annotate("", xy=(1.3, 4.5), xytext=(1.3, 3.7), arrowprops=dict(arrowstyle="->", color=C_DARK))

    # Aux head (NEW)
    ax2.add_patch(mpatches.FancyBboxPatch((4, 2.5), 3, 1.2,
                  boxstyle="round,pad=0.05", facecolor=C_PURPLE_BG, edgecolor=C_PURPLE, linewidth=2))
    ax2.text(5.5, 3.1, "Aux Head (NEW)\n1×1 conv → mask\n(brain_consistency_loss)",
             fontsize=7, ha="center", va="center", color=C_PURPLE, fontweight="bold")
    ax2.annotate("", xy=(5.5, 4.5), xytext=(5.5, 3.7),
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, linewidth=2))

    # Total loss
    ax2.add_patch(mpatches.FancyBboxPatch((1, 1), 6, 0.8,
                  boxstyle="round,pad=0.05", facecolor="#FCE4EC", edgecolor=C_RED))
    ax2.text(4, 1.4, "total = cls_loss + 0.3 × brain_consistency_loss",
             fontsize=8, ha="center", va="center", fontweight="bold", color=C_RED)

    # --- Panel C: CAM outside-brain comparison ---
    ax3 = fig.add_subplot(gs[0, 2])
    models = ["Baseline", "Brain\nConsistency"]
    cam_rates = [6.56, 3.28]
    colors = [C_RED, C_GREEN]
    bars = ax3.bar(models, cam_rates, color=["#EF9A9A", "#A5D6A7"], edgecolor=colors)
    ax3.set_title("CAM Outside-Brain Rate", fontsize=12, fontweight="bold", color=C_PURPLE)
    ax3.set_ylabel("Rate (%)")
    for bar, val in zip(bars, cam_rates):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
                 f"{val}%", ha="center", fontsize=11, fontweight="bold")
    ax3.text(0.5, 5.5, "50% reduction ↓", fontsize=12, fontweight="bold",
             color=C_GREEN, ha="center")

    # --- Panel D: Classification accuracy ---
    ax4 = fig.add_subplot(gs[1, 0])
    classes = ["glioma", "meningioma", "notumor", "pituitary"]
    base_acc = [91.3, 81.7, 99.3, 83.0]
    bc_acc = [96.7, 98.7, 100.0, 99.7]
    x = np.arange(len(classes))
    w = 0.35
    ax4.bar(x - w/2, base_acc, w, label="Baseline", color="#EF9A9A", edgecolor=C_RED)
    ax4.bar(x + w/2, bc_acc, w, label="Brain Consist.", color="#CE93D8", edgecolor=C_PURPLE)
    ax4.set_title("Per-Class Accuracy", fontsize=12, fontweight="bold", color=C_PURPLE)
    ax4.set_ylabel("Accuracy %")
    ax4.set_xticks(x)
    ax4.set_xticklabels(classes, fontsize=8)
    ax4.set_ylim(75, 102)
    ax4.legend(fontsize=8)

    # --- Panel E: Mask quality ---
    ax5 = fig.add_subplot(gs[1, 1])
    metrics = ["IoU", "Dice"]
    vals = [0.822, 0.895]
    bars5 = ax5.bar(metrics, vals, color=[C_BLUE_BG, C_PURPLE_BG],
                     edgecolor=[C_BLUE, C_PURPLE], linewidth=2)
    ax5.set_title("Mask Prediction Quality", fontsize=12, fontweight="bold", color=C_PURPLE)
    ax5.set_ylim(0, 1)
    for bar, val in zip(bars5, vals):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f"{val:.3f}", ha="center", fontsize=12, fontweight="bold")

    # --- Panel F: Training curve ---
    ax6 = fig.add_subplot(gs[1, 2])
    epochs = [1, 2, 3, 4, 5, 6]
    cls_loss = [0.292, 0.249, 0.239, 0.230, 0.226, 0.222]
    bc_loss = [0.540, 0.400, 0.354, 0.325, 0.309, 0.293]
    test_acc = [98.2, 98.8, 98.6, 98.7, 98.6, 98.9]
    ax6_twin = ax6.twinx()
    ax6.plot(epochs, cls_loss, "o-", color=C_BLUE, label="cls_loss", linewidth=2)
    ax6.plot(epochs, bc_loss, "s-", color=C_PURPLE, label="bc_loss", linewidth=2)
    ax6_twin.plot(epochs, test_acc, "^-", color=C_GREEN, label="test_acc", linewidth=2)
    ax6.set_xlabel("Epoch")
    ax6.set_ylabel("Loss", color=C_BLUE)
    ax6_twin.set_ylabel("Test Acc %", color=C_GREEN)
    ax6.set_title("Training Curves", fontsize=12, fontweight="bold", color=C_PURPLE)
    ax6.legend(loc="center left", fontsize=7)
    ax6_twin.legend(loc="center right", fontsize=7)

    fig.suptitle("Feature 4: Brain Consistency Auxiliary Head", fontsize=16,
                 fontweight="bold", color="#4A148C", y=1.02)
    fig.savefig(OUT / "04_brain_consistency.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 05 — PREPROCESSING SELECTOR
# ═══════════════════════════════════════════════════════════════════════

def gen_05_preprocess_selector():
    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(2, 3, hspace=0.4, wspace=0.35)

    # --- Panel A: What & Why ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis("off")
    ax1.set_title("What & Why", fontsize=12, fontweight="bold", color=C_RED)
    text = (
        "Goal:\n"
        "  Select best preprocessing BEFORE\n"
        "  classification (not voting on preds).\n\n"
        "4 Pipelines:\n"
        "  1) none — raw grayscale\n"
        "  2) histEq — histogram equalization\n"
        "  3) CLAHE — adaptive contrast\n"
        "  4) percentile — p2-p98 normalize\n\n"
        "Scoring Criteria:\n"
        "  • Brain-mask confidence (40%)\n"
        "  • Skull-edge activation (35%)\n"
        "  • CAM stability (25%)\n\n"
        "Files:\n"
        "  src/preprocess_selector.py\n"
        "  src/inference_policy.py (integrated)"
    )
    ax1.text(0.05, 0.95, text, transform=ax1.transAxes, fontsize=8.5,
             verticalalignment="top", family="monospace", color="#333")

    # --- Panel B: Selection frequency pie ---
    ax2 = fig.add_subplot(gs[0, 1])
    labels = ["histEq\n(80.6%)", "CLAHE\n(13.1%)", "percentile\n(3.4%)", "none\n(2.9%)"]
    sizes = [1057, 172, 44, 38]
    colors_pie = ["#42A5F5", "#AB47BC", "#FFA726", "#BDBDBD"]
    explode = (0.05, 0.05, 0.05, 0.05)
    ax2.pie(sizes, explode=explode, labels=labels, colors=colors_pie,
            autopct=lambda p: f"{int(p*1311/100)}" if p > 3 else "",
            startangle=90, textprops={"fontsize": 9})
    ax2.set_title("Pipeline Selection Frequency\n(1311 test images)", fontsize=11,
                  fontweight="bold", color=C_RED)

    # --- Panel C: Scoring architecture ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis("off")
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.set_title("How Selection Works", fontsize=12, fontweight="bold", color=C_RED)

    steps = [
        (8.5, "Input Image (224×224)", C_BLUE_BG, C_BLUE),
        (7.0, "Apply all 4 preprocessings", C_ORANGE_BG, C_ORANGE),
        (5.5, "Score each on 3 criteria", C_PURPLE_BG, C_PURPLE),
        (4.0, "Weighted composite score", C_GREEN_BG, C_GREEN),
        (2.5, "Pick highest → classify", C_RED_BG, C_RED),
    ]
    for y, text, bg, border in steps:
        ax3.add_patch(mpatches.FancyBboxPatch(
            (1, y), 8, 1, boxstyle="round,pad=0.1", facecolor=bg, edgecolor=border))
        ax3.text(5, y + 0.5, text, fontsize=9, ha="center", va="center",
                 fontweight="bold", color=border)
    for i in range(len(steps) - 1):
        y_from = steps[i][0]
        y_to = steps[i+1][0] + 1
        ax3.annotate("", xy=(5, y_to), xytext=(5, y_from),
                     arrowprops=dict(arrowstyle="->", color=C_GRAY, linewidth=1.5))

    # --- Panel D: Accuracy comparison ---
    ax4 = fig.add_subplot(gs[1, 0])
    classes = ["glioma", "menin.", "notumor", "pituit.", "OVERALL"]
    base = [91.3, 81.7, 99.3, 83.0, 89.6]
    sel = [90.7, 78.1, 97.5, 75.0, 86.3]
    x = np.arange(len(classes))
    w = 0.35
    ax4.bar(x - w/2, base, w, label="histEq baseline", color="#90CAF9", edgecolor=C_BLUE)
    ax4.bar(x + w/2, sel, w, label="Auto-selected", color="#EF9A9A", edgecolor=C_RED)
    ax4.set_title("Accuracy Comparison", fontsize=11, fontweight="bold", color=C_RED)
    ax4.set_ylabel("%")
    ax4.set_xticks(x)
    ax4.set_xticklabels(classes, fontsize=8)
    ax4.set_ylim(70, 105)
    ax4.legend(fontsize=7)

    # --- Panel E: Metrics table ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.axis("off")
    ax5.set_title("Metrics Summary", fontsize=12, fontweight="bold", color=C_RED)
    rows = [
        ("Overall accuracy", "89.63%", "86.27%", "-3.4%"),
        ("Abstain rate", "0.0%", "5.3%", "+5.3%"),
        ("Unflagged error rate", "0.69%", "1.07%", "+0.38%"),
        ("Pred changed", "0/1311", "69/1311", "5.3%"),
    ]
    ax5.text(0.02, 0.95, f"{'Metric':25s} {'Base':>8s} {'Select':>8s} {'Δ':>8s}",
             transform=ax5.transAxes, fontsize=9, fontweight="bold",
             family="monospace", color=C_DARK)
    ax5.text(0.02, 0.89, "─" * 52, transform=ax5.transAxes, fontsize=9,
             family="monospace", color=C_GRAY)
    for i, (metric, base_val, sel_val, delta) in enumerate(rows):
        y = 0.80 - i * 0.15
        ax5.text(0.02, y, f"{metric:25s} {base_val:>8s} {sel_val:>8s} {delta:>8s}",
                 transform=ax5.transAxes, fontsize=9, family="monospace", color="#333")

    # --- Panel F: Key insight ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    ax6.set_title("Key Insight", fontsize=12, fontweight="bold", color=C_RED)
    insight = (
        "The selector predominantly picks histEq\n"
        "(80.6%) — matching the training pipeline.\n\n"
        "For 13.1% of images, CLAHE better\n"
        "exposes brain structure.\n\n"
        "The accuracy drop reflects that the\n"
        "model was trained on histEq data.\n\n"
        "Maximum value when paired with a\n"
        "multi-preprocess trained model.\n\n"
        "Integration:\n"
        "  InferencePolicy(...,\n"
        "    preprocess_selector=PreprocessSelector())\n"
        "  → auto-selects before prediction"
    )
    ax6.text(0.05, 0.95, insight, transform=ax6.transAxes, fontsize=9,
             verticalalignment="top", family="monospace", color="#333")

    fig.suptitle("Feature 5: Preprocessing Selector", fontsize=16,
                 fontweight="bold", color="#B71C1C", y=1.02)
    fig.savefig(OUT / "05_preprocess_selector.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 06 — FILES CHANGED SUMMARY
# ═══════════════════════════════════════════════════════════════════════

def gen_06_files_changed():
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 14)
    ax.axis("off")

    ax.add_patch(mpatches.FancyBboxPatch(
        (0.2, 12.8), 13.6, 0.8,
        boxstyle="round,pad=0.08", facecolor="#0D47A1", edgecolor="none"))
    ax.text(7, 13.2, "Files Created & Modified — Feb 8-9", fontsize=16,
            fontweight="bold", ha="center", va="center", color="white")

    # Created files
    ax.text(0.5, 12.3, "FILES CREATED (14)", fontsize=12, fontweight="bold", color=C_GREEN)
    created = [
        ("src/brain_consistency_loss.py", "Aux head + loss module"),
        ("src/preprocess_selector.py", "4-pipeline selector"),
        ("scripts/generate_invalid_dataset.py", "Invalid image generator"),
        ("scripts/train_5class_invalid.py", "5-class training"),
        ("scripts/train_brain_consistency.py", "Aux head training"),
        ("scripts/eval_5class_invalid.py", "Invalid class evaluation"),
        ("scripts/eval_brain_consistency.py", "Brain consistency eval"),
        ("scripts/eval_preprocess_selector.py", "Preprocess selector eval"),
        ("tests/test_invalid_class.py", "24 tests"),
        ("tests/test_brain_consistency.py", "15 tests"),
        ("tests/test_preprocess_selector.py", "25 tests"),
        ("models/autoscanai_diverse_5class.pth", "5-class checkpoint"),
        ("models/autoscanai_brain_consistency.pth", "Aux model checkpoint"),
        ("models/autoscanai_brain_consistency_base.pth", "Base model (no aux)"),
    ]
    y = 11.9
    for path, desc in created:
        ax.text(0.7, y, f"+ {path}", fontsize=8, color=C_GREEN, family="monospace")
        ax.text(10.5, y, desc, fontsize=8, color=C_GRAY)
        y -= 0.35

    # Modified files
    y -= 0.3
    ax.text(0.5, y, "FILES MODIFIED (7)", fontsize=12, fontweight="bold", color=C_ORANGE)
    y -= 0.35
    modified = [
        ("src/inference_policy.py", "INVALID_CLASS_INDEX, is_non_diagnostic, preprocess_selector"),
        ("src/reliability.py", "Per-check graded penalties"),
        ("src/anatomical_sanity.py", "AnatomicalThresholds dataclass, load_tuned_thresholds()"),
        ("app_flask.py", "5-class CLASS_NAMES, non-diagnostic detection"),
        ("templates/index_flask.html", "'NON-DIAGNOSTIC' red label, scan quality issue"),
        ("tests/test_inference_policy.py", "Updated 4→5 class assertions"),
        ("tests/test_reliability.py", "14 new graded penalty tests"),
    ]
    for path, desc in modified:
        ax.text(0.7, y, f"~ {path}", fontsize=8, color=C_ORANGE, family="monospace")
        ax.text(10.5, y, desc, fontsize=8, color=C_GRAY)
        y -= 0.35

    # Reports generated
    y -= 0.3
    ax.text(0.5, y, "REPORTS GENERATED (4)", fontsize=12, fontweight="bold", color=C_BLUE)
    y -= 0.35
    reports = [
        ("baselines/v1/tuned_thresholds.json", "Threshold tuning results"),
        ("baselines/v1/invalid_class_report.json", "5-class evaluation"),
        ("baselines/v1/brain_consistency_report.json", "Brain consistency comparison"),
        ("baselines/v1/preprocess_selector_report.json", "Preprocessing selector metrics"),
    ]
    for path, desc in reports:
        ax.text(0.7, y, f"→ {path}", fontsize=8, color=C_BLUE, family="monospace")
        ax.text(10.5, y, desc, fontsize=8, color=C_GRAY)
        y -= 0.35

    fig.savefig(OUT / "06_files_changed.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 07 — TEST SUITE SUMMARY
# ═══════════════════════════════════════════════════════════════════════

def gen_07_test_suite():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # --- Test counts by suite ---
    suites = [
        "test_anatomical\n_sanity", "test_reliability",
        "test_inference\n_policy", "test_invalid\n_class",
        "test_brain\n_consistency", "test_preprocess\n_selector"
    ]
    counts = [39, 85, 58, 24, 15, 25]
    colors = [C_BLUE, C_GREEN, C_ORANGE, C_ORANGE, C_PURPLE, C_RED]
    bars = ax1.bar(suites, counts, color=[f"{c}44" for c in colors], edgecolor=colors, linewidth=2)
    ax1.set_title("Tests by Suite (all passing)", fontsize=13, fontweight="bold", color=C_DARK)
    ax1.set_ylabel("Number of Tests")
    for bar, val in zip(bars, counts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 str(val), ha="center", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 100)
    ax1.text(2.5, 92, f"Total: {sum(counts)} tests", fontsize=12,
             fontweight="bold", color=C_DARK, ha="center",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF9C4", edgecolor="#F9A825"))

    # --- Test coverage by feature ---
    features = ["Thresholds", "Penalties", "Invalid\nClass", "Brain\nConsist.", "Preprocess\nSelector"]
    new_tests = [12, 14, 24, 15, 25]
    total_in_suite = [39, 85, 82, 15, 25]
    x = np.arange(len(features))
    w = 0.35
    ax2.bar(x - w/2, total_in_suite, w, label="Suite total", color="#B3E5FC", edgecolor=C_BLUE)
    ax2.bar(x + w/2, new_tests, w, label="New this session", color="#C8E6C9", edgecolor=C_GREEN)
    ax2.set_title("New Tests Added This Session", fontsize=13, fontweight="bold", color=C_DARK)
    ax2.set_ylabel("Count")
    ax2.set_xticks(x)
    ax2.set_xticklabels(features, fontsize=8)
    ax2.legend()
    for i, (t, n) in enumerate(zip(total_in_suite, new_tests)):
        ax2.text(i - 0.175, t + 1, str(t), ha="center", fontsize=8, fontweight="bold")
        ax2.text(i + 0.175, n + 1, f"+{n}", ha="center", fontsize=8,
                 fontweight="bold", color=C_GREEN)

    fig.suptitle("Test Suite Summary — All Passing", fontsize=16,
                 fontweight="bold", color="#0D47A1")
    fig.savefig(OUT / "07_test_suite.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 08 — INVALID CLASS: EXAMPLE IMAGES GRID
# ═══════════════════════════════════════════════════════════════════════

def gen_08_invalid_examples():
    """Show example invalid images alongside real MRI for comparison."""
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))

    # Row 1: Real MRI examples
    real_dirs = [
        (ROOT / "data" / "Testing" / "glioma", "Glioma"),
        (ROOT / "data" / "Testing" / "meningioma", "Meningioma"),
        (ROOT / "data" / "Testing" / "notumor", "No Tumor"),
        (ROOT / "data" / "Testing" / "pituitary", "Pituitary"),
    ]
    for i, (d, label) in enumerate(real_dirs):
        imgs = sorted(d.glob("*.jpg"))
        if imgs:
            img = cv2.imread(str(imgs[0]), cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (224, 224))
            axes[0, i].imshow(img, cmap="gray")
            axes[0, i].set_title(label, fontsize=10, color=C_GREEN, fontweight="bold")
        axes[0, i].axis("off")
    axes[0, 4].axis("off")
    axes[0, 4].text(0.5, 0.5, "Real\nMRI\nScans", fontsize=14, fontweight="bold",
                     ha="center", va="center", color=C_GREEN,
                     transform=axes[0, 4].transAxes)

    # Row 2: Invalid examples
    inv_dir = ROOT / "data" / "Testing" / "invalid"
    inv_types = [("skull_", "Skull-Only"), ("corner_", "Corner Crop"),
                 ("noise_", "Random Noise"), ("blank_", "Blank")]
    for i, (prefix, label) in enumerate(inv_types):
        imgs = sorted(inv_dir.glob(f"{prefix}*.jpg"))
        if imgs:
            img = cv2.imread(str(imgs[0]), cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (224, 224))
            axes[1, i].imshow(img, cmap="gray")
            axes[1, i].set_title(label, fontsize=10, color=C_RED, fontweight="bold")
        axes[1, i].axis("off")
    axes[1, 4].axis("off")
    axes[1, 4].text(0.5, 0.5, "Invalid\nGenerated\nImages", fontsize=14, fontweight="bold",
                     ha="center", va="center", color=C_RED,
                     transform=axes[1, 4].transAxes)

    fig.suptitle("Real MRI vs Generated Invalid Images", fontsize=16,
                 fontweight="bold", color="#BF360C")
    fig.savefig(OUT / "08_invalid_examples_grid.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 09 — FINAL STATISTICS DASHBOARD
# ═══════════════════════════════════════════════════════════════════════

def gen_09_dashboard():
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.add_patch(mpatches.FancyBboxPatch(
        (0.2, 9.0), 13.6, 0.8,
        boxstyle="round,pad=0.08", facecolor="#0D47A1", edgecolor="none"))
    ax.text(7, 9.4, "Final Statistics Dashboard", fontsize=18,
            fontweight="bold", ha="center", va="center", color="white")

    # Big number cards
    cards = [
        (0.5, 6.5, "99.1%", "Invalid Detection", "346/349 detected", C_GREEN),
        (3.8, 6.5, "1.4%", "Skull FP Rate", "Target < 5% ✓", C_GREEN),
        (7.1, 6.5, "98.9%", "4-Class Accuracy", "Preserved on real data", C_BLUE),
        (10.4, 6.5, "0.0%", "Real → Invalid", "Zero false rejects", C_GREEN),
    ]
    for x, y, big_num, title, subtitle, color in cards:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), 2.8, 2.2, boxstyle="round,pad=0.1",
            facecolor=f"{color}11", edgecolor=color, linewidth=2))
        ax.text(x + 1.4, y + 1.6, big_num, fontsize=22, fontweight="bold",
                ha="center", va="center", color=color)
        ax.text(x + 1.4, y + 0.8, title, fontsize=9, fontweight="bold",
                ha="center", color=C_DARK)
        ax.text(x + 1.4, y + 0.35, subtitle, fontsize=7, ha="center", color=C_GRAY)

    # Second row
    cards2 = [
        (0.5, 3.5, "50%↓", "CAM Outside-Brain", "6.6% → 3.3%", C_PURPLE),
        (3.8, 3.5, "5×↓", "False-Flag Rate", "73.8% → 14.8%", C_ORANGE),
        (7.1, 3.5, "0.89", "Mask Dice Score", "Brain mask prediction", C_PURPLE),
        (10.4, 3.5, "246", "Total Tests", "All passing ✓", C_BLUE),
    ]
    for x, y, big_num, title, subtitle, color in cards2:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), 2.8, 2.2, boxstyle="round,pad=0.1",
            facecolor=f"{color}11", edgecolor=color, linewidth=2))
        ax.text(x + 1.4, y + 1.6, big_num, fontsize=22, fontweight="bold",
                ha="center", va="center", color=color)
        ax.text(x + 1.4, y + 0.8, title, fontsize=9, fontweight="bold",
                ha="center", color=C_DARK)
        ax.text(x + 1.4, y + 0.35, subtitle, fontsize=7, ha="center", color=C_GRAY)

    # Footer with data
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.5, 0.5), 13.0, 2.5, boxstyle="round,pad=0.1",
        facecolor=C_GRAY_BG, edgecolor="#E0E0E0"))
    ax.text(7, 2.6, "Data Summary", fontsize=12, fontweight="bold", ha="center", color=C_DARK)
    summary = [
        "Training: 5,712 real + 1,394 invalid = 7,106 total  |  Testing: 1,311 real + 349 invalid = 1,660 total",
        "Models: 4-class baseline (11.2M params) + 5-class (11.2M) + brain-consistency (+33K aux params)",
        "Checkpoints: autoscanai_diverse_trained.pth, autoscanai_diverse_5class.pth, autoscanai_brain_consistency.pth",
    ]
    for i, s in enumerate(summary):
        ax.text(7, 2.0 - i * 0.45, s, fontsize=8, ha="center", color=C_GRAY)

    fig.savefig(OUT / "09_final_dashboard.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 10 — CONFORMAL PREDICTION
# ═══════════════════════════════════════════════════════════════════════

def gen_10_conformal():
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 3, hspace=0.4, wspace=0.35)

    # --- Panel A: What & Why ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis("off")
    ax1.set_title("What & Why", fontsize=12, fontweight="bold", color="#0D47A1")
    text = (
        "Problem:\n"
        "  High confidence != correct.\n"
        "  Model can be 95% confident\n"
        "  and still wrong.\n\n"
        "Solution:\n"
        "  RAPS conformal prediction.\n"
        "  Outputs a prediction SET with\n"
        "  coverage guarantee:\n"
        "    P(true in set) >= 1 - alpha\n\n"
        "  alpha = 0.02 -> 98% coverage.\n\n"
        "  Singleton -> confident diagnosis\n"
        "  Multi-class -> 'ambiguous'\n\n"
        "  Post-hoc T = 0.272 sharpens\n"
        "  probabilities before RAPS."
    )
    ax1.text(0.05, 0.95, text, transform=ax1.transAxes, fontsize=8.5,
             verticalalignment="top", family="monospace", color="#333")

    # --- Panel B: Algorithm flow ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.set_title("RAPS Algorithm", fontsize=12, fontweight="bold", color="#0D47A1")

    steps = [
        (9.0, "Model logits (4 classes)", C_BLUE_BG, C_BLUE),
        (7.5, "Post-hoc temp T=0.272", C_ORANGE_BG, C_ORANGE),
        (6.0, "Softmax -> sharp probs", C_GREEN_BG, C_GREEN),
        (4.5, "Score each class (RAPS)", C_PURPLE_BG, C_PURPLE),
        (3.0, "Compare to q_hat=0.990", C_RED_BG, C_RED),
        (1.5, "Set = {y : s(x,y) <= q_hat}", "#E3F2FD", "#0D47A1"),
    ]
    for y, text_s, bg, border in steps:
        ax2.add_patch(mpatches.FancyBboxPatch(
            (0.5, y), 9, 0.9, boxstyle="round,pad=0.08",
            facecolor=bg, edgecolor=border))
        ax2.text(5, y + 0.45, text_s, fontsize=8.5, ha="center", va="center",
                 fontweight="bold", color=border)
    for i in range(len(steps) - 1):
        y_from = steps[i][0]
        y_to = steps[i + 1][0] + 0.9
        ax2.annotate("", xy=(5, y_to), xytext=(5, y_from),
                     arrowprops=dict(arrowstyle="->", color=C_GRAY, linewidth=1.5))

    # --- Panel C: Example outcomes ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis("off")
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.set_title("Example Outcomes", fontsize=12, fontweight="bold", color="#0D47A1")

    # Singleton
    ax3.add_patch(mpatches.FancyBboxPatch(
        (0.3, 7.0), 9.4, 2.5, boxstyle="round,pad=0.1",
        facecolor=C_GREEN_BG, edgecolor=C_GREEN, linewidth=2))
    ax3.text(5, 9.0, "Singleton - Confirmed", fontsize=11,
             fontweight="bold", ha="center", color=C_GREEN)
    ax3.text(5, 8.3, "Glioma: 97%  |  Others: <2%", fontsize=9, ha="center", color="#444")
    ax3.text(5, 7.6, "Set = {glioma}    Confirmed badge", fontsize=9,
             ha="center", color=C_GREEN, fontweight="bold")

    # Ambiguous
    ax3.add_patch(mpatches.FancyBboxPatch(
        (0.3, 3.8), 9.4, 2.5, boxstyle="round,pad=0.1",
        facecolor=C_ORANGE_BG, edgecolor="#FFA000", linewidth=2))
    ax3.text(5, 5.8, "Ambiguous - Multiple Classes", fontsize=11,
             fontweight="bold", ha="center", color=C_ORANGE)
    ax3.text(5, 5.1, "Glioma: 48%  |  Meningioma: 42%", fontsize=9, ha="center", color="#444")
    ax3.text(5, 4.4, "Set = {glioma, meningioma}    Ambiguous", fontsize=9,
             ha="center", color=C_ORANGE, fontweight="bold")

    # Empty
    ax3.add_patch(mpatches.FancyBboxPatch(
        (0.3, 0.6), 9.4, 2.5, boxstyle="round,pad=0.1",
        facecolor=C_RED_BG, edgecolor=C_RED, linewidth=2))
    ax3.text(5, 2.6, "Empty Set - Uncertain", fontsize=11,
             fontweight="bold", ha="center", color=C_RED)
    ax3.text(5, 1.9, "All classes have high scores", fontsize=9, ha="center", color="#444")
    ax3.text(5, 1.2, "Set = {}    No confident prediction", fontsize=9,
             ha="center", color=C_RED, fontweight="bold")

    # --- Panel D: Set size distribution ---
    ax4 = fig.add_subplot(gs[1, 0])
    sizes = [1, 2, 3, 4]
    counts = [484, 288, 136, 11]
    colors4 = [C_GREEN, "#FFA000", C_ORANGE, C_RED]
    bars = ax4.bar(sizes, counts, color=[f"{c}88" for c in colors4],
                    edgecolor=colors4, linewidth=2)
    ax4.set_title("Set Size Distribution (eval)", fontsize=12,
                  fontweight="bold", color="#0D47A1")
    ax4.set_xlabel("Prediction Set Size")
    ax4.set_ylabel("Count")
    ax4.set_xticks(sizes)
    for bar, val in zip(bars, counts):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                 str(val), ha="center", fontsize=10, fontweight="bold")

    # --- Panel E: Key metrics ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.axis("off")
    ax5.set_title("Key Metrics", fontsize=12, fontweight="bold", color="#0D47A1")
    metrics = [
        ("Coverage", "99.0%", "Target >= 98%", C_GREEN),
        ("Singleton rate", "52.7%", "484/919 accepted", C_BLUE),
        ("Singleton accuracy", "99.4%", "3/484 errors", C_GREEN),
        ("Singleton error", "0.62%", "Target < 2%", C_GREEN),
        ("Ambiguous rate", "47.3%", "435/919 flagged", C_ORANGE),
        ("Empty rate", "0.0%", "0/919", C_GREEN),
        ("Avg set size", "1.65", "Compact sets", C_BLUE),
        ("Post-hoc T", "0.272", "Sharpened probs", C_PURPLE),
    ]
    for i, (label, val, note, color) in enumerate(metrics):
        y = 0.92 - i * 0.115
        ax5.text(0.02, y, label, transform=ax5.transAxes, fontsize=9.5, color=C_DARK)
        ax5.text(0.52, y, val, transform=ax5.transAxes, fontsize=9.5,
                 fontweight="bold", color=color)
        ax5.text(0.72, y, note, transform=ax5.transAxes, fontsize=7.5, color=C_GRAY)

    # --- Panel F: Per-class coverage ---
    ax6 = fig.add_subplot(gs[1, 2])
    classes = ["glioma", "menin.", "notumor", "pituit."]
    coverages = [100.0, 98.1, 100.0, 97.6]
    colors6 = [C_GREEN, C_GREEN, C_GREEN, C_ORANGE]
    bars6 = ax6.barh(classes, coverages, color=[f"{c}66" for c in colors6],
                      edgecolor=colors6, linewidth=2)
    ax6.set_xlim(95, 101)
    ax6.set_title("Per-Class Coverage", fontsize=12, fontweight="bold", color="#0D47A1")
    ax6.set_xlabel("Coverage %")
    ax6.axvline(x=98, color=C_RED, linestyle="--", alpha=0.5)
    ax6.text(98.1, 3.5, "98% target", fontsize=8, color=C_RED, alpha=0.7)
    for bar, val in zip(bars6, coverages):
        ax6.text(val + 0.1, bar.get_y() + bar.get_height() / 2,
                 f"{val}%", va="center", fontsize=9, fontweight="bold")

    fig.suptitle("Feature 6: RAPS Conformal Prediction", fontsize=16,
                 fontweight="bold", color="#0D47A1", y=1.02)
    fig.savefig(OUT / "10_conformal_prediction.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 11 — SSL CONTRASTIVE PRETRAINING
# ═══════════════════════════════════════════════════════════════════════

def gen_11_ssl_contrastive():
    fig = plt.figure(figsize=(16, 10), facecolor="white")
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3,
                           left=0.05, right=0.95, top=0.92, bottom=0.05)

    # --- Panel A: What & Why ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("What & Why", fontsize=12, fontweight="bold", color="#0D47A1")

    what_lines = [
        ("Problem", "ImageNet weights lack\nMRI-specific features"),
        ("Solution", "Self-supervised pretraining\non ~74K brain MRI images"),
        ("Method", "SimCLR contrastive learning\nwith NT-Xent loss"),
        ("Benefit", "Domain features learned\nwithout any labels"),
    ]
    for i, (label, desc) in enumerate(what_lines):
        y = 8.5 - i * 2.3
        ax1.add_patch(mpatches.FancyBboxPatch(
            (0.3, y - 0.8), 9.2, 1.8,
            boxstyle="round,pad=0.15",
            facecolor=[C_BLUE_BG, C_GREEN_BG, C_PURPLE_BG, C_ORANGE_BG][i],
            edgecolor=[C_BLUE, C_GREEN, C_PURPLE, C_ORANGE][i],
            linewidth=1.5))
        ax1.text(1.0, y + 0.3, label, fontsize=10, fontweight="bold",
                 color=[C_BLUE, C_GREEN, C_PURPLE, C_ORANGE][i])
        ax1.text(1.0, y - 0.4, desc, fontsize=8.5, color=C_DARK)

    # --- Panel B: SimCLR Architecture ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("SimCLR Architecture", fontsize=12, fontweight="bold", color="#0D47A1")

    # Draw architecture flow
    components = [
        (5, 9.0, "Brain MRI Image", C_GRAY_BG, C_GRAY),
        (2.5, 7.0, "View 1\n(augmented)", C_BLUE_BG, C_BLUE),
        (7.5, 7.0, "View 2\n(augmented)", C_GREEN_BG, C_GREEN),
        (2.5, 5.0, "ResNet18\nEncoder", C_BLUE_BG, C_BLUE),
        (7.5, 5.0, "ResNet18\nEncoder", C_GREEN_BG, C_GREEN),
        (2.5, 3.0, "Projection\nHead", C_PURPLE_BG, C_PURPLE),
        (7.5, 3.0, "Projection\nHead", C_PURPLE_BG, C_PURPLE),
        (5, 1.2, "NT-Xent Loss\n(contrastive)", C_RED_BG, C_RED),
    ]
    for x, y, text, bg, border in components:
        ax2.add_patch(mpatches.FancyBboxPatch(
            (x - 1.8, y - 0.55), 3.6, 1.1,
            boxstyle="round,pad=0.1", facecolor=bg,
            edgecolor=border, linewidth=1.5))
        ax2.text(x, y, text, fontsize=7.5, ha="center", va="center",
                 fontweight="bold", color=border)

    # Arrows
    for x1, y1, x2, y2 in [
        (5, 8.4, 2.5, 7.6), (5, 8.4, 7.5, 7.6),
        (2.5, 6.4, 2.5, 5.6), (7.5, 6.4, 7.5, 5.6),
        (2.5, 4.4, 2.5, 3.6), (7.5, 4.4, 7.5, 3.6),
        (2.5, 2.4, 5, 1.8), (7.5, 2.4, 5, 1.8),
    ]:
        ax2.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.2))

    ax2.text(5, 4.5, "shared\nweights", fontsize=7, ha="center",
             va="center", color=C_GRAY, style="italic")

    # --- Panel C: Augmentations ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.axis("off")
    ax3.set_title("Medical Augmentations", fontsize=12, fontweight="bold", color="#0D47A1")

    augmentations = [
        ("RandomResizedCrop", "Scale: 0.6-1.0", C_BLUE),
        ("Horizontal/Vertical Flip", "p=0.5 / p=0.2", C_GREEN),
        ("Random Rotation", "Up to 30 degrees", C_PURPLE),
        ("Gaussian Blur", "Sigma: 0.1-2.0, p=0.5", C_ORANGE),
        ("Color Jitter", "Brightness/Contrast 0.4", C_RED),
        ("Gaussian Noise", "Std=0.08, p=0.3", C_BLUE),
        ("Normalize", "Mean=0.485, Std=0.229", C_GRAY),
    ]
    for i, (name, detail, color) in enumerate(augmentations):
        y = 9.0 - i * 1.25
        ax3.add_patch(mpatches.FancyBboxPatch(
            (0.3, y - 0.4), 9.2, 0.9,
            boxstyle="round,pad=0.1",
            facecolor=f"{color}15", edgecolor=color, linewidth=1.2))
        ax3.text(0.7, y + 0.05, name, fontsize=9, fontweight="bold", color=color)
        ax3.text(6.5, y + 0.05, detail, fontsize=8, color=C_GRAY, ha="center")

    # --- Panel D: Data Sources ---
    ax4 = fig.add_subplot(gs[1, 0])
    data_sources = [
        ("kaggle_downloads", 17323),
        ("maxwell", 15700),
        ("mixed", 12761),
        ("kaggle_external", 10287),
        ("abouali", 10936),
        ("Training", 7106),
        ("diverse_train", 3200),
    ]
    names = [s[0] for s in data_sources]
    counts = [s[1] for s in data_sources]
    colors4 = [C_BLUE, C_GREEN, C_PURPLE, C_ORANGE, C_RED, "#00796B", C_GRAY]
    bars4 = ax4.barh(names, counts, color=[f"{c}88" for c in colors4],
                      edgecolor=colors4, linewidth=1.5)
    ax4.set_title("Data Sources (~74K images)", fontsize=12,
                   fontweight="bold", color="#0D47A1")
    ax4.set_xlabel("Number of Images")
    for bar, count in zip(bars4, counts):
        ax4.text(count + 200, bar.get_y() + bar.get_height() / 2,
                 f"{count:,}", va="center", fontsize=8, fontweight="bold")

    # --- Panel E: Pretraining Loss Curve ---
    ax5 = fig.add_subplot(gs[1, 1])
    pretrain_log = ROOT / "baselines" / "v1" / "ssl_pretrain_log.json"
    if pretrain_log.exists():
        with open(pretrain_log) as f:
            log = json.load(f)
        losses = log["loss_history"]
        epochs_x = list(range(1, len(losses) + 1))
        ax5.plot(epochs_x, losses, color=C_BLUE, linewidth=2.5, zorder=3)
        ax5.fill_between(epochs_x, losses, alpha=0.15, color=C_BLUE, zorder=2)
        ax5.set_xlabel("Epoch", fontsize=10)
        ax5.set_ylabel("NT-Xent Loss", fontsize=10)
        ax5.set_title("Pretraining Loss Curve", fontsize=12,
                       fontweight="bold", color="#0D47A1")
        ax5.annotate(f"Start: {losses[0]:.2f}", xy=(1, losses[0]),
                     fontsize=8, color=C_RED, fontweight="bold",
                     xytext=(8, losses[0] + 0.1),
                     arrowprops=dict(arrowstyle="->", color=C_RED, lw=1))
        ax5.annotate(f"Final: {losses[-1]:.2f}", xy=(len(losses), losses[-1]),
                     fontsize=8, color=C_GREEN, fontweight="bold",
                     xytext=(35, losses[-1] + 0.3),
                     arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1))
        ax5.text(25, losses[0] - 0.15,
                 f"71K images | 50 epochs | {log['total_time_seconds']/60:.0f} min",
                 fontsize=8, ha="center", color=C_GRAY, style="italic")
        ax5.grid(True, alpha=0.3)
    else:
        ax5.set_xlim(0, 10); ax5.set_ylim(0, 10); ax5.axis("off")
        ax5.text(5, 5, "Pretraining not yet complete", ha="center",
                 fontsize=12, color=C_GRAY)

    # --- Panel F: Fine-tuning Results ---
    ax6 = fig.add_subplot(gs[1, 2])
    ft_report = ROOT / "baselines" / "v1" / "ssl_finetune_report.json"
    if ft_report.exists():
        with open(ft_report) as f:
            rpt = json.load(f)
        ax6.set_xlim(0, 10)
        ax6.set_ylim(0, 10)
        ax6.axis("off")
        ax6.set_title("Fine-tuning Results", fontsize=12,
                       fontweight="bold", color="#0D47A1")

        # Overall metrics box
        ax6.add_patch(mpatches.FancyBboxPatch(
            (0.3, 7.0), 9.2, 2.5,
            boxstyle="round,pad=0.15", facecolor=C_GREEN_BG,
            edgecolor=C_GREEN, linewidth=2))
        test_acc = rpt.get("accuracy", {}).get("test_accuracy", 0)
        test_ece = rpt.get("calibration", {}).get("test_ece", 0)
        val_acc = rpt.get("accuracy", {}).get("val_accuracy", 0)
        opt_temp = rpt.get("calibration", {}).get("optimal_temperature", 0)
        ax6.text(5, 8.8, f"Test Accuracy: {test_acc:.1%}", fontsize=14,
                 fontweight="bold", ha="center", color=C_GREEN)
        ax6.text(5, 8.0, f"Val: {val_acc:.1%}  |  ECE: {test_ece:.4f}",
                 fontsize=10, ha="center", color=C_DARK)
        ax6.text(5, 7.4, f"Optimal Temperature: {opt_temp:.4f}",
                 fontsize=9, ha="center", color=C_GRAY)

        # Per-class results
        test_cls = rpt.get("accuracy", {}).get("test_per_class", {})
        classes = ["glioma", "meningioma", "notumor", "pituitary"]
        cls_colors = [C_BLUE, C_GREEN, C_PURPLE, C_ORANGE]
        for i, cls_name in enumerate(classes):
            y = 5.8 - i * 1.2
            acc = test_cls.get(cls_name, 0)
            ax6.add_patch(mpatches.FancyBboxPatch(
                (0.5, y - 0.35), acc * 8.5, 0.7,
                boxstyle="round,pad=0.05",
                facecolor=f"{cls_colors[i]}30",
                edgecolor=cls_colors[i], linewidth=1.5))
            ax6.text(0.7, y, cls_name.capitalize(), fontsize=9,
                     fontweight="bold", color=cls_colors[i], va="center")
            ax6.text(9.2, y, f"{acc:.1%}", fontsize=9,
                     fontweight="bold", color=cls_colors[i],
                     ha="right", va="center")
    else:
        ax6.set_xlim(0, 10); ax6.set_ylim(0, 10); ax6.axis("off")
        ax6.text(5, 5, "Fine-tuning not yet complete", ha="center",
                 fontsize=12, color=C_GRAY)

    fig.suptitle("Feature 7: SimCLR Self-Supervised Pretraining",
                 fontsize=16, fontweight="bold", color="#0D47A1", y=0.98)
    fig.savefig(OUT / "11_ssl_contrastive.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()


def gen_12_domain_normalization():
    """Feature 8: Domain Normalization – intensity-profile matching."""
    import sys
    sys.path.insert(0, str(ROOT))
    from src.domain_normalization import compute_intensity_profile, match_to_reference

    fig = plt.figure(figsize=(16, 10), facecolor="white")
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3,
                           left=0.05, right=0.95, top=0.92, bottom=0.05)

    # --- Panel A: What & Why ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(0, 10); ax1.set_ylim(0, 10); ax1.axis("off")
    ax1.set_title("What & Why", fontsize=12, fontweight="bold", color="#0D47A1")

    items = [
        ("Problem", "Different scanners produce\nvarying intensity distributions", C_RED, C_RED_BG),
        ("Solution", "Piecewise-linear mapping to\nalign percentile anchors", C_GREEN, C_GREEN_BG),
        ("Profile", "p2, p10, p50, p90, p98\n+ gradient p95 (Sobel)", C_BLUE, C_BLUE_BG),
        ("Guarantee", "Monotonicity preserved\nRange clipped to [0, 1]", C_PURPLE, C_PURPLE_BG),
    ]
    for i, (label, desc, color, bg) in enumerate(items):
        y = 8.5 - i * 2.3
        ax1.add_patch(mpatches.FancyBboxPatch(
            (0.3, y - 0.8), 9.2, 1.8,
            boxstyle="round,pad=0.15", facecolor=bg,
            edgecolor=color, linewidth=1.5))
        ax1.text(1.0, y + 0.3, label, fontsize=10, fontweight="bold", color=color)
        ax1.text(1.0, y - 0.4, desc, fontsize=8.5, color=C_DARK)

    # --- Panel B: Mapping Diagram ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 10); ax2.axis("off")
    ax2.set_title("Piecewise-Linear Mapping", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    # Draw the conceptual mapping
    src_vals = [0.05, 0.15, 0.45, 0.80, 0.95]
    ref_vals = [0.10, 0.25, 0.50, 0.85, 0.92]
    pct_labels = ["p2", "p10", "p50", "p90", "p98"]
    left_x, right_x = 2.0, 8.0

    ax2.text(left_x, 9.5, "Source", fontsize=10, fontweight="bold",
             ha="center", color=C_BLUE)
    ax2.text(right_x, 9.5, "Reference", fontsize=10, fontweight="bold",
             ha="center", color=C_GREEN)

    for i, (sv, rv, lbl) in enumerate(zip(src_vals, ref_vals, pct_labels)):
        y = 8.0 - i * 1.6
        # Source dot
        ax2.plot(left_x, y, "o", color=C_BLUE, markersize=10, zorder=3)
        ax2.text(left_x - 1.2, y, f"{lbl}\n{sv:.2f}", fontsize=8,
                 ha="center", va="center", color=C_BLUE, fontweight="bold")
        # Reference dot
        ax2.plot(right_x, y, "o", color=C_GREEN, markersize=10, zorder=3)
        ax2.text(right_x + 1.2, y, f"{lbl}\n{rv:.2f}", fontsize=8,
                 ha="center", va="center", color=C_GREEN, fontweight="bold")
        # Arrow
        ax2.annotate("", xy=(right_x - 0.3, y), xytext=(left_x + 0.3, y),
                     arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.8))

    ax2.text(5.0, 0.5, "linear interpolation\nbetween anchors",
             fontsize=9, ha="center", color=C_GRAY, style="italic")

    # --- Panel C: Before / After Histograms (synthetic demo) ---
    ax3 = fig.add_subplot(gs[0, 2])
    rng = np.random.RandomState(42)
    src_dist = np.clip(rng.beta(2, 5, 5000), 0, 1)
    ref_dist = np.clip(rng.beta(3, 3, 5000), 0, 1)
    # Simulate matched distribution
    matched_dist = np.interp(
        src_dist,
        np.percentile(src_dist, [2, 10, 50, 90, 98]),
        np.percentile(ref_dist, [2, 10, 50, 90, 98]),
    )
    matched_dist = np.clip(matched_dist, 0, 1)

    ax3.hist(src_dist, bins=50, alpha=0.4, color=C_BLUE, label="Source", density=True)
    ax3.hist(matched_dist, bins=50, alpha=0.4, color=C_GREEN, label="Matched", density=True)
    ax3.hist(ref_dist, bins=50, alpha=0.3, color=C_ORANGE, label="Reference",
             density=True, histtype="step", linewidth=2)
    ax3.set_title("Histogram Alignment", fontsize=12,
                   fontweight="bold", color="#0D47A1")
    ax3.legend(fontsize=8, loc="upper right")
    ax3.set_xlabel("Intensity", fontsize=9)
    ax3.set_ylabel("Density", fontsize=9)

    # --- Panel D: Real image demo ---
    ax4 = fig.add_subplot(gs[1, 0])
    # Collect a few training images for a real demo
    data_dir = ROOT / "data" / "Training"
    sample_images = []
    if data_dir.exists():
        for cls_dir in sorted(data_dir.iterdir()):
            if cls_dir.is_dir():
                jpgs = sorted(cls_dir.glob("*.jpg"))[:3]
                for jpg in jpgs:
                    img = cv2.imread(str(jpg), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        sample_images.append((cls_dir.name, img))
            if len(sample_images) >= 8:
                break

    if len(sample_images) >= 4:
        profiles = []
        for name, img in sample_images[:8]:
            p = compute_intensity_profile(img)
            profiles.append((name, p))

        classes = [n for n, _ in profiles]
        p50s = [p["p50"] for _, p in profiles]
        spreads = [p["p98"] - p["p2"] for _, p in profiles]
        colors_d = [C_BLUE if i < 4 else C_GREEN for i in range(len(profiles))]

        ax4.barh(range(len(profiles)), p50s, color=[f"{c}88" for c in colors_d],
                 edgecolor=colors_d, linewidth=1.2)
        ax4.set_yticks(range(len(profiles)))
        ax4.set_yticklabels([f"{n[:3]}_{i}" for i, (n, _) in enumerate(profiles)],
                            fontsize=8)
        ax4.set_xlabel("Median Intensity (p50)", fontsize=9)
        ax4.set_title("Real Image Profiles", fontsize=12,
                       fontweight="bold", color="#0D47A1")
        for i, s in enumerate(spreads):
            ax4.text(p50s[i] + 0.01, i, f"spread={s:.2f}", fontsize=7,
                     va="center", color=C_GRAY)
    else:
        ax4.set_xlim(0, 10); ax4.set_ylim(0, 10); ax4.axis("off")
        ax4.text(5, 5, "No training images found", ha="center",
                 fontsize=10, color=C_GRAY)

    # --- Panel E: Profile Components ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_xlim(0, 10); ax5.set_ylim(0, 10); ax5.axis("off")
    ax5.set_title("Profile Components", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    components = [
        ("p2 (2nd percentile)", "Near-black floor", C_BLUE),
        ("p10 (10th percentile)", "Shadow level", C_GREEN),
        ("p50 (50th percentile)", "Median brightness", C_PURPLE),
        ("p90 (90th percentile)", "Highlight level", C_ORANGE),
        ("p98 (98th percentile)", "Near-white ceiling", C_RED),
        ("gradient_p95", "95th-pctile Sobel magnitude\ncaptures texture sharpness", C_DARK),
    ]
    for i, (name, desc, color) in enumerate(components):
        y = 9.0 - i * 1.5
        ax5.add_patch(mpatches.FancyBboxPatch(
            (0.3, y - 0.5), 9.2, 1.1,
            boxstyle="round,pad=0.1",
            facecolor=f"{color}12", edgecolor=color, linewidth=1.2))
        ax5.text(0.7, y + 0.1, name, fontsize=9, fontweight="bold", color=color)
        ax5.text(0.7, y - 0.3, desc, fontsize=8, color=C_GRAY)

    # --- Panel F: Test Summary ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_xlim(0, 10); ax6.set_ylim(0, 10); ax6.axis("off")
    ax6.set_title("Test Coverage (22 tests)", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    test_groups = [
        ("compute_intensity_profile", "10 tests", [
            "Returns all 6 keys",
            "Percentiles monotonic",
            "Values in [0, 1]",
            "Gradient non-negative",
            "Flat image → zero gradient",
            "Handles (H,W,1) and RGB",
        ], C_BLUE),
        ("match_to_reference", "12 tests", [
            "Shape & dtype preserved",
            "Range preservation [0,255]",
            "Monotonicity (horiz & vert)",
            "Self-reference ≈ identity",
            "Dark→bright shifts up",
            "512×512 smoke test",
        ], C_GREEN),
    ]
    y = 9.0
    for group_name, count, items_list, color in test_groups:
        ax6.text(0.5, y, f"{group_name}  ({count})", fontsize=10,
                 fontweight="bold", color=color)
        y -= 0.5
        for item in items_list:
            ax6.text(1.0, y, f"  ✓ {item}", fontsize=8, color=C_DARK)
            y -= 0.45
        y -= 0.3

    fig.suptitle("Feature 8: Domain Normalization (Intensity Profile Matching)",
                 fontsize=16, fontweight="bold", color="#0D47A1", y=0.98)
    fig.savefig(OUT / "12_domain_normalization.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 13 — BRAIN MASK (Atlas + Otsu Fallback)
# ═══════════════════════════════════════════════════════════════════════


def gen_13_brain_mask():
    """Feature 9: Atlas-based brain mask with Otsu fallback."""
    import sys
    sys.path.insert(0, str(ROOT))
    from src.brain_mask import (
        load_atlas_brain_mask, align_atlas_mask,
        get_brain_mask, extract_brain_mask,
    )
    from PIL import Image

    fig = plt.figure(figsize=(16, 10), facecolor="white")
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3,
                           left=0.05, right=0.95, top=0.92, bottom=0.05)

    # --- Panel A: Architecture ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(0, 10); ax1.set_ylim(0, 10); ax1.axis("off")
    ax1.set_title("Brain Mask Pipeline", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    steps = [
        ("1. get_brain_mask()", "Unified entry point\nmethod='auto'", C_BLUE, C_BLUE_BG),
        ("2. Atlas Path", "Load NIfTI → extract\nbest axial slice → align", C_GREEN, C_GREEN_BG),
        ("3. Otsu Fallback", "Threshold + morphology\n+ largest component", C_ORANGE, C_ORANGE_BG),
        ("4. Binary Mask", "True = brain tissue\nFalse = background/skull", C_PURPLE, C_PURPLE_BG),
    ]
    for i, (title, desc, color, bg) in enumerate(steps):
        y = 8.5 - i * 2.3
        ax1.add_patch(mpatches.FancyBboxPatch(
            (0.3, y - 0.8), 9.2, 1.8,
            boxstyle="round,pad=0.15", facecolor=bg,
            edgecolor=color, linewidth=1.5))
        ax1.text(1.0, y + 0.3, title, fontsize=10, fontweight="bold", color=color)
        ax1.text(1.0, y - 0.4, desc, fontsize=8.5, color=C_DARK)
        if i < 3:
            ax1.annotate("", xy=(5, y - 0.9), xytext=(5, y - 1.3),
                         arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.5))

    # --- Panel B: Atlas slice visualization ---
    ax2 = fig.add_subplot(gs[0, 1])
    atlas_path = ROOT / "results" / "atlas_brain" / "brain_3d_atlas.nii.gz"
    if atlas_path.exists():
        try:
            atlas_mask = load_atlas_brain_mask()
            ax2.imshow(atlas_mask.astype(np.float32), cmap="gray")
            coverage = atlas_mask.sum() / atlas_mask.size
            ax2.set_title(f"Atlas Mask (best axial slice)\n"
                          f"Shape: {atlas_mask.shape}, Coverage: {coverage:.1%}",
                          fontsize=11, fontweight="bold", color="#0D47A1")
        except Exception as e:
            ax2.set_xlim(0, 10); ax2.set_ylim(0, 10); ax2.axis("off")
            ax2.text(5, 5, f"Atlas load error:\n{e}", ha="center", fontsize=9, color=C_RED)
    else:
        ax2.set_xlim(0, 10); ax2.set_ylim(0, 10); ax2.axis("off")
        ax2.text(5, 5, "Atlas file not found", ha="center", fontsize=10, color=C_GRAY)
    ax2.axis("off")

    # --- Panel C: Real image comparison (Atlas vs Otsu) ---
    ax3 = fig.add_subplot(gs[0, 2])
    data_dir = ROOT / "data" / "Training"
    sample_img = None
    sample_cls = ""
    if data_dir.exists():
        for cls in ("glioma", "meningioma", "pituitary", "notumor"):
            cls_dir = data_dir / cls
            if cls_dir.exists():
                jpgs = sorted(cls_dir.glob("*.jpg"))
                if jpgs:
                    sample_img = np.array(Image.open(jpgs[0]).convert("L"))
                    sample_cls = cls
                    break

    if sample_img is not None:
        atlas_mask_r = get_brain_mask(sample_img, method="atlas") if atlas_path.exists() else None
        otsu_mask_r = extract_brain_mask(sample_img, method="otsu")
        ax3.imshow(sample_img, cmap="gray")
        if atlas_mask_r is not None:
            ax3.contour(atlas_mask_r, levels=[0.5], colors=["cyan"], linewidths=2)
        ax3.contour(otsu_mask_r, levels=[0.5], colors=["lime"], linewidths=1.5, linestyles="--")
        atlas_cov = atlas_mask_r.sum() / atlas_mask_r.size if atlas_mask_r is not None else 0
        otsu_cov = otsu_mask_r.sum() / otsu_mask_r.size
        ax3.set_title(f"Real Image ({sample_cls})\n"
                      f"Atlas: {atlas_cov:.0%} (cyan)  Otsu: {otsu_cov:.0%} (lime)",
                      fontsize=11, fontweight="bold", color="#0D47A1")
    else:
        ax3.set_xlim(0, 10); ax3.set_ylim(0, 10)
        ax3.text(5, 5, "No training images", ha="center", fontsize=10, color=C_GRAY)
    ax3.axis("off")

    # --- Panel D: Coverage per class ---
    ax4 = fig.add_subplot(gs[1, 0])
    class_coverages_atlas = {}
    class_coverages_otsu = {}
    if data_dir.exists():
        for cls in ("glioma", "meningioma", "notumor", "pituitary"):
            cls_dir = data_dir / cls
            if cls_dir.exists():
                jpgs = sorted(cls_dir.glob("*.jpg"))[:5]
                atlas_covs = []
                otsu_covs = []
                for jpg in jpgs:
                    img = np.array(Image.open(jpg).convert("L"))
                    omask = extract_brain_mask(img, method="otsu")
                    otsu_covs.append(omask.sum() / omask.size)
                    if atlas_path.exists():
                        try:
                            amask = get_brain_mask(img, method="atlas")
                            atlas_covs.append(amask.sum() / amask.size)
                        except Exception:
                            pass
                class_coverages_otsu[cls] = np.mean(otsu_covs) if otsu_covs else 0
                class_coverages_atlas[cls] = np.mean(atlas_covs) if atlas_covs else 0

    if class_coverages_otsu:
        classes = list(class_coverages_otsu.keys())
        x_pos = np.arange(len(classes))
        otsu_vals = [class_coverages_otsu[c] for c in classes]
        atlas_vals = [class_coverages_atlas.get(c, 0) for c in classes]

        w = 0.35
        ax4.bar(x_pos - w / 2, otsu_vals, w, color=C_GREEN, alpha=0.8, label="Otsu")
        if any(v > 0 for v in atlas_vals):
            ax4.bar(x_pos + w / 2, atlas_vals, w, color=C_BLUE, alpha=0.8, label="Atlas")
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels([c[:4] for c in classes], fontsize=9)
        ax4.set_ylabel("Coverage", fontsize=9)
        ax4.set_title("Avg Coverage per Class (5 img each)",
                       fontsize=11, fontweight="bold", color="#0D47A1")
        ax4.legend(fontsize=8)
        ax4.set_ylim(0, 1)
    else:
        ax4.set_xlim(0, 10); ax4.set_ylim(0, 10); ax4.axis("off")
        ax4.text(5, 5, "No data", ha="center", fontsize=10, color=C_GRAY)

    # --- Panel E: Fallback mechanism ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_xlim(0, 10); ax5.set_ylim(0, 10); ax5.axis("off")
    ax5.set_title("Fallback Strategy", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    # Flow diagram
    boxes = [
        (5, 9.0, "get_brain_mask(img, method='auto')", C_BLUE, C_BLUE_BG),
        (5, 7.0, "Load NIfTI atlas", C_GREEN, C_GREEN_BG),
        (5, 5.0, "Coverage 5%-95%?", C_PURPLE, C_PURPLE_BG),
        (2, 3.0, "Return atlas mask", C_GREEN, C_GREEN_BG),
        (8, 3.0, "Otsu + morphology", C_ORANGE, C_ORANGE_BG),
        (5, 1.2, "Binary brain mask", C_DARK, C_GRAY_BG),
    ]
    for x, y, text, color, bg in boxes:
        w_box = 4.5 if x == 5 else 3.5
        ax5.add_patch(mpatches.FancyBboxPatch(
            (x - w_box / 2, y - 0.5), w_box, 0.9,
            boxstyle="round,pad=0.1", facecolor=bg,
            edgecolor=color, linewidth=1.5))
        ax5.text(x, y, text, fontsize=8, ha="center", va="center",
                 fontweight="bold", color=color)

    # Arrows
    ax5.annotate("", xy=(5, 7.5), xytext=(5, 8.5),
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.5))
    ax5.annotate("", xy=(5, 5.5), xytext=(5, 6.5),
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.5))
    ax5.annotate("", xy=(2, 3.5), xytext=(3.5, 4.5),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.5))
    ax5.text(2.2, 4.2, "Yes", fontsize=8, color=C_GREEN, fontweight="bold")
    ax5.annotate("", xy=(8, 3.5), xytext=(6.5, 4.5),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.5))
    ax5.text(7.2, 4.2, "No / Error", fontsize=8, color=C_ORANGE, fontweight="bold")
    ax5.annotate("", xy=(5, 1.7), xytext=(2, 2.5),
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.2))
    ax5.annotate("", xy=(5, 1.7), xytext=(8, 2.5),
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.2))

    # --- Panel F: Test Summary ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_xlim(0, 10); ax6.set_ylim(0, 10); ax6.axis("off")
    ax6.set_title("Test Coverage (52 tests)", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    test_groups = [
        ("Atlas Loading", "6 tests", [
            "2D binary mask returned",
            "Auto-slice brain coverage",
            "Caching, threshold effect",
            "Missing atlas raises error",
        ], C_BLUE),
        ("Alignment", "4 tests", [
            "Resize 512→224",
            "Coverage preserved",
            "Identity & non-square",
        ], C_GREEN),
        ("get_brain_mask()", "6 tests", [
            "Auto / atlas / otsu",
            "Fallback on missing atlas",
            "3D input handled",
        ], C_PURPLE),
        ("Real JPG Images", "4 tests", [
            "All 4 classes (Otsu+Atlas)",
            "Background corners excluded",
        ], C_ORANGE),
        ("DICOM", "3 tests", [
            "Synthetic DICOM-like",
            "Real DICOM (skip if none)",
        ], C_RED),
    ]
    y = 9.5
    for group_name, count, items_list, color in test_groups:
        ax6.text(0.3, y, f"{group_name} ({count})", fontsize=9,
                 fontweight="bold", color=color)
        y -= 0.4
        for item in items_list:
            ax6.text(0.8, y, f"  ✓ {item}", fontsize=7.5, color=C_DARK)
            y -= 0.35
        y -= 0.15

    fig.suptitle("Feature 9: Atlas-Based Brain Mask with Otsu Fallback",
                 fontsize=16, fontweight="bold", color="#0D47A1", y=0.98)
    fig.savefig(OUT / "13_brain_mask.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 14 — PROGRESSIVE DOMAIN TRAINING
# ═══════════════════════════════════════════════════════════════════════

def gen_14_progressive_domain():
    """Feature 10: Progressive 3-stage domain adaptation training."""

    fig = plt.figure(figsize=(16, 10), facecolor="white")
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3,
                           left=0.05, right=0.95, top=0.92, bottom=0.05)

    # --- Panel A: Pipeline Overview ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(0, 10); ax1.set_ylim(0, 10); ax1.axis("off")
    ax1.set_title("3-Stage Progressive Pipeline", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    stages = [
        ("Stage 1", "Original Dataset", "Train on clean JPEG MRIs\n7,106 images, 4 classes\nStandard augmentation", C_BLUE, C_BLUE_BG),
        ("Stage 2", "Heavy Augmentation", "Same data, aggressive transforms\nBlur, noise, contrast, rotation\nRobustness training", C_ORANGE, C_ORANGE_BG),
        ("Stage 3", "Diverse Domains", "Skull variants + DICOM-derived\n4,120 diverse images\nDifferential LR fine-tuning", C_GREEN, C_GREEN_BG),
    ]

    for i, (stage, subtitle, desc, color, bg) in enumerate(stages):
        y = 8.5 - i * 3.0
        ax1.add_patch(mpatches.FancyBboxPatch(
            (0.2, y - 1.0), 9.4, 2.4,
            boxstyle="round,pad=0.15", facecolor=bg,
            edgecolor=color, linewidth=2))
        ax1.text(1.0, y + 0.8, f"{stage}: {subtitle}",
                 fontsize=10.5, fontweight="bold", color=color)
        ax1.text(1.0, y - 0.1, desc, fontsize=8.5, color=C_DARK, linespacing=1.4)
        if i < 2:
            ax1.annotate("", xy=(5, y - 1.1), xytext=(5, y - 1.5),
                         arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=2))

    # --- Panel B: Augmentation Comparison ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 10); ax2.axis("off")
    ax2.set_title("Augmentation Intensity", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    # Bar chart style comparison
    params = [
        ("Crop Scale", 0.9, 0.75, "min"),
        ("Rotation", 0, 20, "deg"),
        ("Brightness", 0.0, 0.4, ""),
        ("Contrast", 0.0, 0.4, ""),
        ("Noise Std", 0.0, 0.08, ""),
        ("Noise Prob", 0.0, 0.5, ""),
        ("Motion Blur", 0.0, 0.4, "prob"),
    ]

    y_start = 9.0
    for i, (name, std_val, heavy_val, unit) in enumerate(params):
        y = y_start - i * 1.2
        ax2.text(0.3, y, name, fontsize=8.5, va="center", color=C_DARK)

        # Standard bar
        max_v = max(abs(std_val), abs(heavy_val), 1)
        bar_w_std = (abs(std_val) / max_v) * 4.0
        bar_w_heavy = (abs(heavy_val) / max_v) * 4.0

        ax2.barh(y + 0.15, bar_w_std, 0.25, left=4.5, color=C_BLUE, alpha=0.6)
        ax2.barh(y - 0.15, bar_w_heavy, 0.25, left=4.5, color=C_ORANGE, alpha=0.7)

        ax2.text(4.5 + bar_w_std + 0.1, y + 0.15, f"{std_val}",
                 fontsize=7, va="center", color=C_BLUE)
        ax2.text(4.5 + bar_w_heavy + 0.1, y - 0.15, f"{heavy_val}",
                 fontsize=7, va="center", color=C_ORANGE)

    # Legend
    ax2.barh(0.5, 0.8, 0.3, left=1, color=C_BLUE, alpha=0.6)
    ax2.text(2.0, 0.5, "Standard", fontsize=8, va="center", color=C_BLUE)
    ax2.barh(0.5, 0.8, 0.3, left=4, color=C_ORANGE, alpha=0.7)
    ax2.text(5.0, 0.5, "Heavy", fontsize=8, va="center", color=C_ORANGE)

    # --- Panel C: Data Sources ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_title("Data Sources by Stage", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    categories = ["Stage 1 & 2\nTraining/", "Stage 3\ndiverse/", "Stage 3\ndiverse_training/"]
    values = [7106, 1400, 2720]
    colors = [C_BLUE, C_GREEN, "#66BB6A"]

    bars = ax3.bar(categories, values, color=colors, alpha=0.8, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, values):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 100,
                 f"{val:,}", ha="center", fontsize=9, fontweight="bold", color=C_DARK)

    ax3.set_ylabel("Images", fontsize=10)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # --- Panel D: Training Hyperparameters ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_xlim(0, 10); ax4.set_ylim(0, 10); ax4.axis("off")
    ax4.set_title("Hyperparameters per Stage", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    headers = ["Parameter", "Stage 1", "Stage 2", "Stage 3"]
    rows = [
        ("Epochs", "30", "20", "15"),
        ("Learning Rate", "1e-3", "3e-4", "1e-5 / 5e-5"),
        ("Strategy", "Full train", "Full fine-tune", "Differential LR"),
        ("Augmentation", "Standard", "Heavy", "Standard"),
        ("Scheduler", "Cosine", "Cosine", "Cosine"),
        ("Temperature", "Calibrated", "Re-calibrated", "Re-calibrated"),
    ]

    # Header
    col_x = [0.3, 3.2, 5.2, 7.3]
    ax4.add_patch(mpatches.FancyBboxPatch(
        (0.1, 8.8), 9.6, 0.8,
        boxstyle="round,pad=0.05", facecolor="#0D47A1", edgecolor="none"))
    for j, h in enumerate(headers):
        ax4.text(col_x[j], 9.2, h, fontsize=9, fontweight="bold", color="white")

    # Rows
    for i, (param, s1, s2, s3) in enumerate(rows):
        y = 8.2 - i * 1.2
        bg = C_GRAY_BG if i % 2 == 0 else "white"
        ax4.add_patch(mpatches.FancyBboxPatch(
            (0.1, y - 0.3), 9.6, 0.8,
            boxstyle="round,pad=0.03", facecolor=bg, edgecolor="none"))
        ax4.text(col_x[0], y + 0.1, param, fontsize=8.5, color=C_DARK, fontweight="bold")
        ax4.text(col_x[1], y + 0.1, s1, fontsize=8.5, color=C_BLUE)
        ax4.text(col_x[2], y + 0.1, s2, fontsize=8.5, color=C_ORANGE)
        ax4.text(col_x[3], y + 0.1, s3, fontsize=8.5, color=C_GREEN)

    # --- Panel E: Expected benefits ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_xlim(0, 10); ax5.set_ylim(0, 10); ax5.axis("off")
    ax5.set_title("Progressive Benefits", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    benefits = [
        ("Stage 1: Strong Baseline",
         ["Clean data → high accuracy",
          "Learn core tumor features",
          "Temperature calibrated"],
         C_BLUE, C_BLUE_BG),
        ("Stage 2: Robustness",
         ["Noise/blur invariance",
          "Better generalization",
          "Reduced overfitting"],
         C_ORANGE, C_ORANGE_BG),
        ("Stage 3: Domain Transfer",
         ["Handle skull artifacts",
          "DICOM-like inputs",
          "Real clinical readiness"],
         C_GREEN, C_GREEN_BG),
    ]

    y = 9.5
    for title, items, color, bg in benefits:
        h = 0.4 + len(items) * 0.35 + 0.2
        ax5.add_patch(mpatches.FancyBboxPatch(
            (0.2, y - h), 9.4, h,
            boxstyle="round,pad=0.1", facecolor=bg,
            edgecolor=color, linewidth=1.5))
        ax5.text(0.6, y - 0.35, title, fontsize=9.5,
                 fontweight="bold", color=color)
        for j, item in enumerate(items):
            ax5.text(1.0, y - 0.7 - j * 0.35, f"  ✓ {item}",
                     fontsize=8, color=C_DARK)
        y -= h + 0.3

    # --- Panel F: Outputs ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_xlim(0, 10); ax6.set_ylim(0, 10); ax6.axis("off")
    ax6.set_title("Outputs & Checkpoints", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    outputs = [
        ("Checkpoints", [
            "progressive_stage1.pth",
            "progressive_stage2.pth",
            "progressive_stage3.pth",
        ], C_BLUE, C_BLUE_BG),
        ("Report", [
            "progressive_domain_report.json",
            "Per-stage val accuracy + ECE",
            "Final test comparison",
        ], C_PURPLE, C_PURPLE_BG),
        ("Usage", [
            "python train_progressive_domain.py",
            "--resume-from 2  (skip stage 1)",
            "--device cpu/cuda",
        ], C_GRAY, C_GRAY_BG),
    ]

    y = 9.5
    for title, items, color, bg in outputs:
        h = 0.4 + len(items) * 0.35 + 0.2
        ax6.add_patch(mpatches.FancyBboxPatch(
            (0.2, y - h), 9.4, h,
            boxstyle="round,pad=0.1", facecolor=bg,
            edgecolor=color, linewidth=1.5))
        ax6.text(0.6, y - 0.35, title, fontsize=9.5,
                 fontweight="bold", color=color)
        for j, item in enumerate(items):
            ax6.text(1.0, y - 0.7 - j * 0.35, f"  • {item}",
                     fontsize=8, color=C_DARK, fontfamily="monospace")
        y -= h + 0.3

    fig.suptitle("Feature 10: Progressive Domain Training (3 Stages)",
                 fontsize=16, fontweight="bold", color="#0D47A1", y=0.98)
    fig.savefig(OUT / "14_progressive_domain.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 15 — DOMAIN ADAPTATION ANALYSIS (Stratified Evaluation)
# ═══════════════════════════════════════════════════════════════════════

def gen_15_domain_adaptation():
    """Feature 11: Stratified domain adaptation evaluation across 4 axes."""

    report_path = ROOT / "docs" / "domain_adaptation_analysis.json"
    if not report_path.exists():
        raise FileNotFoundError(
            f"Run eval_domain_adaptation.py first: {report_path}")

    with open(report_path) as f:
        report = json.load(f)

    summary = report["summary"]

    fig = plt.figure(figsize=(16, 10), facecolor="white")
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3,
                           left=0.05, right=0.95, top=0.92, bottom=0.05)

    # --- Panel A: Overview of 4 Analysis Axes ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(0, 10); ax1.set_ylim(0, 10); ax1.axis("off")
    ax1.set_title("Stratified Evaluation Axes", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    axes_info = [
        ("Tumor Size", "GradCAM activation area\n(fraction of pixels >= 0.3)",
         C_BLUE, C_BLUE_BG),
        ("CAM Compactness", "Activation area / bounding box\n(spatial concentration)",
         C_GREEN, C_GREEN_BG),
        ("Blur Level", "Laplacian variance\n(image sharpness proxy)",
         C_ORANGE, C_ORANGE_BG),
        ("Slice Position", "Otsu brain mask coverage\n(axial centrality proxy)",
         C_PURPLE, C_PURPLE_BG),
    ]

    for i, (title, desc, color, bg) in enumerate(axes_info):
        y = 8.8 - i * 2.2
        ax1.add_patch(mpatches.FancyBboxPatch(
            (0.2, y - 0.8), 9.4, 1.8,
            boxstyle="round,pad=0.12", facecolor=bg,
            edgecolor=color, linewidth=2))
        ax1.text(0.7, y + 0.5, title,
                 fontsize=10.5, fontweight="bold", color=color)
        ax1.text(0.7, y - 0.2, desc,
                 fontsize=8.5, color=C_DARK, linespacing=1.4)

    # --- Helper for bar chart panels ---
    def _accuracy_bar_panel(ax, axis_key, bin_order, title, colors):
        data = report[f"by_{axis_key}"]
        bins = [b for b in bin_order if b in data]
        accs = [data[b]["accuracy"] * 100 for b in bins]
        eces = [data[b]["ece"] for b in bins]
        n_samps = [data[b]["n_samples"] for b in bins]

        bars = ax.bar(bins, accs, color=colors[:len(bins)], alpha=0.85,
                       edgecolor="white", linewidth=1.5)

        for bar, acc, ece, n in zip(bars, accs, eces, n_samps):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.3,
                    f"{acc:.1f}%",
                    ha="center", fontsize=9, fontweight="bold", color=C_DARK)
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() - 2.5,
                    f"ECE={ece:.3f}\nn={n}",
                    ha="center", fontsize=7, color="white",
                    fontweight="bold")

        ax.set_ylim(90, 102)
        ax.set_ylabel("Accuracy (%)", fontsize=9)
        ax.set_title(title, fontsize=12, fontweight="bold", color="#0D47A1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.axhline(y=summary["overall_accuracy"] * 100, color=C_GRAY,
                    linestyle="--", alpha=0.6, linewidth=1)
        ax.text(len(bins) - 0.5, summary["overall_accuracy"] * 100 + 0.2,
                f"overall: {summary['overall_accuracy']*100:.1f}%",
                fontsize=7, color=C_GRAY, ha="right")

    # --- Panel B: Accuracy by Tumor Size ---
    ax2 = fig.add_subplot(gs[0, 1])
    _accuracy_bar_panel(ax2, "tumor_size",
                        ["small", "medium", "large"],
                        "Accuracy by Tumor Size",
                        [C_GREEN, C_ORANGE, C_RED])

    # --- Panel C: Accuracy by CAM Compactness ---
    ax3 = fig.add_subplot(gs[0, 2])
    _accuracy_bar_panel(ax3, "cam_compactness",
                        ["diffuse", "moderate", "compact"],
                        "Accuracy by CAM Compactness",
                        [C_RED, C_ORANGE, C_GREEN])

    # --- Panel D: Accuracy by Blur Level ---
    ax4 = fig.add_subplot(gs[1, 0])
    _accuracy_bar_panel(ax4, "blur_level",
                        ["blurry", "moderate", "sharp"],
                        "Accuracy by Blur Level",
                        [C_RED, C_ORANGE, C_GREEN])

    # --- Panel E: Accuracy by Slice Position ---
    ax5 = fig.add_subplot(gs[1, 1])
    _accuracy_bar_panel(ax5, "slice_position",
                        ["peripheral", "mid", "central"],
                        "Accuracy by Slice Position",
                        [C_BLUE, C_ORANGE, C_PURPLE])

    # --- Panel F: Summary Statistics Table ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_xlim(0, 10); ax6.set_ylim(0, 10); ax6.axis("off")
    ax6.set_title("Summary Statistics", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    # Overall box
    ax6.add_patch(mpatches.FancyBboxPatch(
        (0.2, 7.5), 9.4, 2.2,
        boxstyle="round,pad=0.12", facecolor=C_BLUE_BG,
        edgecolor=C_BLUE, linewidth=2))
    ax6.text(5.0, 9.2, "Overall Performance",
             fontsize=11, fontweight="bold", ha="center", color=C_BLUE)
    ax6.text(5.0, 8.5,
             f"Accuracy: {summary['overall_accuracy']*100:.2f}%    "
             f"ECE: {summary['overall_ece']:.4f}    "
             f"N: {summary['n_samples']}",
             fontsize=9.5, ha="center", color=C_DARK)
    ax6.text(5.0, 7.9,
             f"Temperature: {summary['model_temperature']:.4f}    "
             f"CAM threshold: {summary['cam_threshold']}",
             fontsize=8.5, ha="center", color=C_GRAY)

    # Key findings
    ax6.add_patch(mpatches.FancyBboxPatch(
        (0.2, 0.3), 9.4, 6.8,
        boxstyle="round,pad=0.12", facecolor=C_GREEN_BG,
        edgecolor=C_GREEN, linewidth=1.5))
    ax6.text(5.0, 6.6, "Key Findings",
             fontsize=11, fontweight="bold", ha="center", color=C_GREEN)

    findings = [
        "Tumor Size: Small tumors easiest (99.1%), medium hardest (96.1%)",
        "CAM Compactness: Compact best (98.9%), diffuse worst (95.2%)",
        "Blur Level: Moderate best (97.9%), blurry worst (97.0%)",
        "Slice Position: Peripheral best (98.4%), central worst (96.6%)",
        "",
        "Model shows strong robustness across all axes",
        f"Worst-bin accuracy still > 95% ({summary['n_samples']} test images)",
        "Diffuse CAM activations are the strongest failure signal",
    ]

    y = 5.9
    for line in findings:
        if line:
            ax6.text(0.6, y, f"  {line}", fontsize=8, color=C_DARK)
        y -= 0.65

    fig.suptitle("Feature 11: Domain Adaptation — Stratified Evaluation Analysis",
                 fontsize=16, fontweight="bold", color="#0D47A1", y=0.98)
    fig.savefig(OUT / "15_domain_adaptation.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 16 — CAM COMPACTNESS REGULARIZER
# ═══════════════════════════════════════════════════════════════════════

def gen_16_cam_compactness_regularizer():
    """Feature 12: CAM-compactness regularizer integrated into training."""

    fig = plt.figure(figsize=(16, 10), facecolor="white")
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3,
                           left=0.05, right=0.95, top=0.92, bottom=0.05)

    # --- Panel A: Architecture / Loss Diagram ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(0, 10); ax1.set_ylim(0, 10); ax1.axis("off")
    ax1.set_title("Loss Architecture", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    # Flow boxes
    flow = [
        ("Input Image\n(B, 1, 224, 224)", 1.0, 9.0, C_GRAY, C_GRAY_BG),
        ("ResNet18\nBackbone", 1.0, 7.2, C_BLUE, C_BLUE_BG),
        ("Layer4 Hook\n(B, 512, 7, 7)", 1.0, 5.4, C_PURPLE, C_PURPLE_BG),
        ("FC Layer\nLogits (B, 4)", 5.5, 7.2, C_BLUE, C_BLUE_BG),
    ]

    for label, x, y, color, bg in flow:
        ax1.add_patch(mpatches.FancyBboxPatch(
            (x, y - 0.6), 3.8, 1.2,
            boxstyle="round,pad=0.08", facecolor=bg,
            edgecolor=color, linewidth=1.5))
        ax1.text(x + 1.9, y, label, fontsize=7.5,
                 ha="center", va="center", color=C_DARK)

    # Arrows
    ax1.annotate("", xy=(2.9, 7.8), xytext=(2.9, 8.4),
                 arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=1.5))
    ax1.annotate("", xy=(2.9, 6.0), xytext=(2.9, 6.6),
                 arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=1.5))
    ax1.annotate("", xy=(5.5, 7.8), xytext=(4.8, 7.8),
                 arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=1.5))

    # Loss combination
    ax1.add_patch(mpatches.FancyBboxPatch(
        (0.2, 2.3), 4.2, 2.6,
        boxstyle="round,pad=0.12", facecolor=C_GREEN_BG,
        edgecolor=C_GREEN, linewidth=2))
    ax1.text(2.3, 4.4, "Differentiable CAM", fontsize=8.5,
             ha="center", fontweight="bold", color=C_GREEN)
    ax1.text(2.3, 3.8, "FC weights × layer4 acts", fontsize=7.5,
             ha="center", color=C_DARK)
    ax1.text(2.3, 3.2, "→ ReLU → Upsample(224)", fontsize=7.5,
             ha="center", color=C_DARK)
    ax1.text(2.3, 2.6, "→ Normalize [0,1]", fontsize=7.5,
             ha="center", color=C_DARK)

    ax1.add_patch(mpatches.FancyBboxPatch(
        (5.0, 2.3), 4.6, 2.6,
        boxstyle="round,pad=0.12", facecolor=C_RED_BG,
        edgecolor=C_RED, linewidth=2))
    ax1.text(7.3, 4.4, "Total Loss", fontsize=9,
             ha="center", fontweight="bold", color=C_RED)
    ax1.text(7.3, 3.6, "CE(logits, labels)", fontsize=8,
             ha="center", color=C_BLUE, fontweight="bold")
    ax1.text(7.3, 3.0, "+  \u03bb \u00d7 CAM_loss", fontsize=8,
             ha="center", color=C_GREEN, fontweight="bold")
    ax1.text(7.3, 2.5, "(entropy + edge + compact)", fontsize=7,
             ha="center", color=C_DARK)

    # Arrow from layer4 to CAM
    ax1.annotate("", xy=(2.3, 4.9), xytext=(2.3, 4.8),
                 arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=1.5))

    # Title bottom
    ax1.add_patch(mpatches.FancyBboxPatch(
        (0.2, 0.2), 9.4, 1.6,
        boxstyle="round,pad=0.08", facecolor="#E8EAF6",
        edgecolor="#3F51B5", linewidth=1.5))
    ax1.text(5.0, 1.3, "Fully differentiable — gradients flow through",
             fontsize=8, ha="center", color="#3F51B5", fontweight="bold")
    ax1.text(5.0, 0.6, "CAM loss back to backbone weights",
             fontsize=8, ha="center", color="#3F51B5")

    # --- Panel B: Three Loss Components ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 10); ax2.axis("off")
    ax2.set_title("CAM Quality Loss Components", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    components = [
        ("1. Entropy Penalty", [
            "Treats CAM as spatial distribution",
            "Normalized Shannon entropy",
            "High entropy = diffuse = penalized",
            "Range: ~[0, 1]",
        ], C_RED, C_RED_BG),
        ("2. Edge Penalty", [
            "Skull zone = dilated brain - brain",
            "Penalizes activation at edges",
            "edge_ratio = edge_act / total_act",
            f"Edge width: 12 px",
        ], C_ORANGE, C_ORANGE_BG),
        ("3. Compactness Penalty", [
            "Outside-brain activation penalty",
            "Spatial variance minimization",
            "Rewards concentrated CAMs",
            "Uses Otsu brain mask",
        ], C_PURPLE, C_PURPLE_BG),
    ]

    y = 9.5
    for title, items, color, bg in components:
        h = 0.4 + len(items) * 0.35 + 0.3
        ax2.add_patch(mpatches.FancyBboxPatch(
            (0.2, y - h), 9.4, h,
            boxstyle="round,pad=0.1", facecolor=bg,
            edgecolor=color, linewidth=1.5))
        ax2.text(0.6, y - 0.35, title, fontsize=9.5,
                 fontweight="bold", color=color)
        for j, item in enumerate(items):
            ax2.text(1.0, y - 0.7 - j * 0.35, f"  {item}",
                     fontsize=7.5, color=C_DARK)
        y -= h + 0.25

    # --- Panel C: Brain Mask On-the-fly ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_xlim(0, 10); ax3.set_ylim(0, 10); ax3.axis("off")
    ax3.set_title("Brain Mask Extraction", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    steps = [
        ("Normalized Tensor", "(B, 1, 224, 224)", C_BLUE),
        ("Denormalize", "× 0.229 + 0.485 → [0,1]", C_ORANGE),
        ("To uint8", "× 255 → [0, 255]", C_ORANGE),
        ("Otsu Threshold", "skimage automatic", C_GREEN),
        ("Morphology", "open → close → fill holes", C_GREEN),
        ("Keep Largest", "connected component", C_GREEN),
        ("Binary Mask", "(B, H, W) float tensor", C_PURPLE),
    ]

    for i, (title, desc, color) in enumerate(steps):
        y = 9.2 - i * 1.2
        ax3.add_patch(mpatches.FancyBboxPatch(
            (0.5, y - 0.35), 8.8, 0.8,
            boxstyle="round,pad=0.06",
            facecolor=color + "15", edgecolor=color, linewidth=1.2))
        ax3.text(1.0, y + 0.05, title, fontsize=8.5,
                 fontweight="bold", color=color)
        ax3.text(5.5, y + 0.05, desc, fontsize=7.5, color=C_DARK)
        if i < len(steps) - 1:
            ax3.annotate("", xy=(5, y - 0.45), xytext=(5, y - 0.65),
                         arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=1))

    ax3.text(5.0, 0.3, "On-the-fly: ~0.5ms/image, no dataset changes",
             fontsize=8, ha="center", color=C_GRAY, style="italic")

    # --- Panel D: Training Curves (from real data) ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_title("Stage 3 Training Curves (with CAM reg.)", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    # Load actual report if available
    report_path = ROOT / "baselines" / "v1" / "progressive_domain_report.json"
    if report_path.exists():
        with open(report_path) as f:
            rpt = json.load(f)
        s3 = rpt.get("stages", {}).get("stage3", {})
        hist = s3.get("history", [])
        if hist and "cam_loss" in hist[0]:
            epochs = [h["epoch"] for h in hist]
            ce_vals = [h["ce_loss"] for h in hist]
            cam_vals = [h["cam_loss"] for h in hist]
            total_vals = [h["loss"] for h in hist]

            ax4.plot(epochs, total_vals, "o-", color=C_RED, label="Total loss",
                     linewidth=2, markersize=4)
            ax4.plot(epochs, ce_vals, "s-", color=C_BLUE, label="CE loss",
                     linewidth=2, markersize=4)
            ax4.plot(epochs, cam_vals, "^-", color=C_GREEN, label="CAM loss (×λ)",
                     linewidth=2, markersize=4)

            ax4.set_xlabel("Epoch", fontsize=10)
            ax4.set_ylabel("Loss", fontsize=10)
            ax4.legend(fontsize=8, loc="upper right")
            ax4.spines["top"].set_visible(False)
            ax4.spines["right"].set_visible(False)
        else:
            ax4.text(0.5, 0.5, "Run training with\n--lambda-cam > 0\nto see curves",
                     ha="center", va="center", fontsize=10, transform=ax4.transAxes,
                     color=C_GRAY)
    else:
        ax4.text(0.5, 0.5, "Report not found",
                 ha="center", va="center", fontsize=10, transform=ax4.transAxes,
                 color=C_GRAY)

    # --- Panel E: Discard Rate & Accuracy Impact ---
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_title("Discard Rate & Accuracy Impact", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    if report_path.exists():
        with open(report_path) as f:
            rpt = json.load(f)
        s3 = rpt.get("stages", {}).get("stage3", {})
        hist = s3.get("history", [])
        if hist and "discard_rate" in hist[0]:
            epochs = [h["epoch"] for h in hist]
            disc_vals = [h["discard_rate"] * 100 for h in hist]
            kept_vals = [h["kept_accuracy"] * 100 for h in hist]
            disc_acc = [h["discarded_accuracy"] * 100 for h in hist]
            overall = [h["train_acc"] * 100 for h in hist]

            ax5.plot(epochs, kept_vals, "s-", color=C_GREEN,
                     label="Kept acc", linewidth=2, markersize=4)
            ax5.plot(epochs, overall, "o-", color=C_BLUE,
                     label="Overall acc", linewidth=2, markersize=4)
            ax5.plot(epochs, disc_acc, "^-", color=C_RED,
                     label="Discarded acc", linewidth=2, markersize=4)

            ax5_twin = ax5.twinx()
            ax5_twin.plot(epochs, disc_vals, "D--", color=C_ORANGE,
                          label="Discard %", linewidth=1.5, markersize=3,
                          alpha=0.7)
            ax5_twin.set_ylabel("Discard Rate (%)", fontsize=9, color=C_ORANGE)
            ax5_twin.tick_params(axis="y", labelcolor=C_ORANGE)
            ax5_twin.set_ylim(0, max(disc_vals) * 2.5)

            ax5.set_xlabel("Epoch", fontsize=10)
            ax5.set_ylabel("Accuracy (%)", fontsize=10)
            lines1, labels1 = ax5.get_legend_handles_labels()
            lines2, labels2 = ax5_twin.get_legend_handles_labels()
            ax5.legend(lines1 + lines2, labels1 + labels2,
                       fontsize=7, loc="lower right")
            ax5.spines["top"].set_visible(False)
        else:
            ax5.text(0.5, 0.5, "Run training with\n--lambda-cam > 0\nto see stats",
                     ha="center", va="center", fontsize=10, transform=ax5.transAxes,
                     color=C_GRAY)
    else:
        ax5.text(0.5, 0.5, "Report not found",
                 ha="center", va="center", fontsize=10, transform=ax5.transAxes,
                 color=C_GRAY)

    # --- Panel F: Configuration Table ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_xlim(0, 10); ax6.set_ylim(0, 10); ax6.axis("off")
    ax6.set_title("Configuration & Usage", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    # Config table
    headers = ["Parameter", "Value"]
    rows = [
        ("Lambda CAM", "0.1 (default)"),
        ("Edge Width", "12 pixels"),
        ("Entropy Weight", "1.0"),
        ("Edge Weight", "1.0"),
        ("Compactness Weight", "1.0"),
        ("Brain Mask Method", "Otsu (on-the-fly)"),
        ("Target Layer", "backbone.layer4"),
    ]

    col_x = [0.5, 5.5]
    ax6.add_patch(mpatches.FancyBboxPatch(
        (0.2, 8.6), 9.4, 0.7,
        boxstyle="round,pad=0.05", facecolor="#0D47A1", edgecolor="none"))
    for j, h in enumerate(headers):
        ax6.text(col_x[j], 8.95, h, fontsize=9, fontweight="bold", color="white")

    for i, (param, val) in enumerate(rows):
        y = 8.0 - i * 0.75
        bg = C_GRAY_BG if i % 2 == 0 else "white"
        ax6.add_patch(mpatches.FancyBboxPatch(
            (0.2, y - 0.2), 9.4, 0.6,
            boxstyle="round,pad=0.03", facecolor=bg, edgecolor="none"))
        ax6.text(col_x[0], y + 0.1, param, fontsize=8.5, color=C_DARK,
                 fontweight="bold")
        ax6.text(col_x[1], y + 0.1, val, fontsize=8.5, color=C_BLUE)

    # CLI Usage
    ax6.add_patch(mpatches.FancyBboxPatch(
        (0.2, 0.2), 9.4, 2.0,
        boxstyle="round,pad=0.1", facecolor=C_GREEN_BG,
        edgecolor=C_GREEN, linewidth=1.5))
    ax6.text(5.0, 1.8, "CLI Usage", fontsize=9.5,
             ha="center", fontweight="bold", color=C_GREEN)
    cmds = [
        "python train_progressive_domain.py --lambda-cam 0.1",
        "python train_progressive_domain.py --lambda-cam 0",
    ]
    for j, cmd in enumerate(cmds):
        ax6.text(0.6, 1.1 - j * 0.5, cmd, fontsize=7,
                 color=C_DARK, fontfamily="monospace")

    fig.suptitle("Feature 12: CAM-Compactness Regularizer (Training Integration)",
                 fontsize=16, fontweight="bold", color="#0D47A1", y=0.98)
    fig.savefig(OUT / "16_cam_compactness_regularizer.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("GENERATING DEMOFEB IMAGES")
    print("=" * 60)

    generators = [
        ("00_session_overview", gen_00_overview),
        ("01_threshold_tuning", gen_01_threshold_tuning),
        ("02_graded_penalties", gen_02_graded_penalties),
        ("03_invalid_class", gen_03_invalid_class),
        ("04_brain_consistency", gen_04_brain_consistency),
        ("05_preprocess_selector", gen_05_preprocess_selector),
        ("06_files_changed", gen_06_files_changed),
        ("07_test_suite", gen_07_test_suite),
        ("08_invalid_examples_grid", gen_08_invalid_examples),
        ("09_final_dashboard", gen_09_dashboard),
        ("10_conformal_prediction", gen_10_conformal),
        ("11_ssl_contrastive", gen_11_ssl_contrastive),
        ("12_domain_normalization", gen_12_domain_normalization),
        ("13_brain_mask", gen_13_brain_mask),
        ("14_progressive_domain", gen_14_progressive_domain),
        ("15_domain_adaptation", gen_15_domain_adaptation),
        ("16_cam_compactness_regularizer", gen_16_cam_compactness_regularizer),
    ]

    for name, fn in generators:
        try:
            fn()
            print(f"  ✓ {name}.png")
        except Exception as e:
            print(f"  ✗ {name}: {e}")

    print(f"\nAll images saved to: {OUT}")
    print("=" * 60)
