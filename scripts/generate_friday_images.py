#!/usr/bin/env python3
"""
Generate Friday Presentation Images
====================================

Creates presentation-ready images for items that don't have existing
screenshots: AI explanations, disclaimer text, and key lessons.

Author: AutoScanAI Team
"""

import textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "friday"
OUT.mkdir(exist_ok=True)


def make_structured_explanation():
    """1. AI-generated explanation appearing on screen (structured version)."""
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis("off")

    # Header
    ax.add_patch(patches.FancyBboxPatch((0.3, 12.5), 9.4, 1.2,
                 boxstyle="round,pad=0.1", facecolor="#2196F3", edgecolor="none"))
    ax.text(5, 13.1, "AI-Generated Explanation", fontsize=18,
            fontweight="bold", ha="center", va="center", color="white")

    # Quick Summary Table
    ax.add_patch(patches.FancyBboxPatch((0.3, 8.5), 9.4, 3.8,
                 boxstyle="round,pad=0.1", facecolor="#E3F2FD", edgecolor="#90CAF9"))
    ax.text(5, 12.0, "Quick Summary", fontsize=14, fontweight="bold",
            ha="center", color="#1565C0")

    table_data = [
        ("Diagnosis", "Diffuse Glioma"),
        ("Location", "Left Temporal Lobe"),
        ("Size", "32 x 28 x 24 mm"),
        ("Volume", "11.2 cm\u00b3 (medium)"),
        ("AI Confidence", "92% (High)"),
    ]
    y = 11.4
    for label, value in table_data:
        ax.text(1.5, y, label, fontsize=11, fontweight="bold", color="#333")
        ax.text(5.5, y, value, fontsize=11, color="#555")
        y -= 0.55

    # What is section
    ax.add_patch(patches.FancyBboxPatch((0.3, 5.2), 9.4, 3.0,
                 boxstyle="round,pad=0.1", facecolor="#FFF8E1", edgecolor="#FFE082"))
    ax.text(5, 7.9, "What is a Glioma?", fontsize=13, fontweight="bold",
            ha="center", color="#F57F17")
    lines = [
        "\u2022 Primary brain tumor from glial cells",
        "\u2022 Intra-axial: grows within brain tissue",
        "\u2022 Infiltrative borders into surrounding brain",
        "\u2022 WHO Grade I-IV classification",
    ]
    y = 7.2
    for line in lines:
        ax.text(1.5, y, line, fontsize=10, color="#555")
        y -= 0.5

    # Next Steps
    ax.add_patch(patches.FancyBboxPatch((0.3, 2.5), 9.4, 2.4,
                 boxstyle="round,pad=0.1", facecolor="#E8F5E9", edgecolor="#A5D6A7"))
    ax.text(5, 4.6, "Recommended Next Steps", fontsize=13,
            fontweight="bold", ha="center", color="#2E7D32")
    steps = [
        "\u2022 Contrast-enhanced MRI for better delineation",
        "\u2022 Neurosurgery consultation for biopsy planning",
        "\u2022 Molecular testing (IDH, 1p19q, MGMT)",
    ]
    y = 4.0
    for step in steps:
        ax.text(1.5, y, step, fontsize=10, color="#555")
        y -= 0.5

    # Disclaimer
    ax.add_patch(patches.FancyBboxPatch((0.3, 0.5), 9.4, 1.7,
                 boxstyle="round,pad=0.1", facecolor="#FFEBEE", edgecolor="#EF9A9A"))
    ax.text(5, 1.8, "\u26a0\ufe0f  Medical Disclaimer", fontsize=11,
            fontweight="bold", ha="center", color="#C62828")
    ax.text(5, 1.2, "This AI analysis is for research/educational purposes only.",
            fontsize=9, ha="center", color="#B71C1C")
    ax.text(5, 0.8, "Not a substitute for professional medical diagnosis.",
            fontsize=9, ha="center", color="#B71C1C")

    fig.tight_layout()
    fig.savefig(OUT / "01_structured_explanation.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()


def make_generic_explanation():
    """2. Example of too-long/generic explanation (the problem version)."""
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis("off")

    # Header
    ax.add_patch(patches.FancyBboxPatch((0.3, 12.5), 9.4, 1.2,
                 boxstyle="round,pad=0.1", facecolor="#9E9E9E", edgecolor="none"))
    ax.text(5, 13.1, "Generic Explanation (Problem Version)", fontsize=16,
            fontweight="bold", ha="center", va="center", color="white")

    # Wall of text
    ax.add_patch(patches.FancyBboxPatch((0.3, 1.0), 9.4, 11.2,
                 boxstyle="round,pad=0.1", facecolor="#F5F5F5", edgecolor="#E0E0E0"))

    generic_text = """The AI model has analyzed the uploaded MRI scan and determined that there is
a potential abnormality present. Brain tumors are growths of abnormal cells
in the brain. There are many different types of brain tumors. Some brain
tumors are noncancerous (benign), and some brain tumors are cancerous
(malignant). Brain tumors can begin in your brain (primary brain tumors),
or cancer can begin in other parts of your body and spread to your brain as
secondary (metastatic) brain tumors. How quickly a brain tumor grows can
vary greatly. The growth rate as well as the location of a brain tumor
determines how it will affect the function of your nervous system. Brain
tumor treatment options depend on the type of brain tumor you have, as well
as its size and location. The scan has been processed using our deep learning
model which uses a ResNet-18 convolutional neural network architecture that
was trained on a dataset of brain MRI images. The model outputs a probability
distribution across four categories: glioma, meningioma, pituitary tumor, and
no tumor. The highest probability class is selected as the prediction. For
this scan, the model predicted glioma with a confidence of 0.92. Note that
this is a computer-aided detection system and results should be interpreted
by qualified medical professionals. The accuracy of the model on the test
dataset was approximately 98%. The model uses gradient-weighted class
activation mapping (Grad-CAM) to highlight regions that contributed most to
the prediction decision..."""

    y = 11.8
    for line in generic_text.split("\n"):
        wrapped = textwrap.wrap(line.strip(), width=72)
        for wl in wrapped:
            if y < 1.5:
                break
            ax.text(0.8, y, wl, fontsize=9, color="#666", family="monospace")
            y -= 0.4

    # Red X overlay
    ax.plot([1, 9], [2, 12], color="red", linewidth=4, alpha=0.3)
    ax.plot([1, 9], [12, 2], color="red", linewidth=4, alpha=0.3)
    ax.text(5, 7, "TOO LONG\nNOT ACTIONABLE", fontsize=28, fontweight="bold",
            ha="center", va="center", color="red", alpha=0.5, rotation=15)

    fig.tight_layout()
    fig.savefig(OUT / "02_generic_explanation_problem.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()


def make_disclaimer():
    """3. Disclaimer text in UI."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    # Main disclaimer box
    ax.add_patch(patches.FancyBboxPatch((0.3, 0.5), 9.4, 4.0,
                 boxstyle="round,pad=0.2", facecolor="#FFF3E0", edgecolor="#FF9800",
                 linewidth=2))

    ax.text(5, 4.0, "\u26a0\ufe0f  Important Medical Disclaimer", fontsize=16,
            fontweight="bold", ha="center", color="#E65100")

    disclaimers = [
        "\u2022 This AI system is for RESEARCH and EDUCATIONAL purposes only",
        "\u2022 Results are NOT a medical diagnosis",
        "\u2022 Always consult a qualified radiologist/neurologist",
        "\u2022 Do not make treatment decisions based on AI output alone",
        "\u2022 3D reconstructions are approximate — for reference only",
        "\u2022 Model accuracy is not 100% — false positives/negatives occur",
    ]
    y = 3.2
    for d in disclaimers:
        ax.text(1.0, y, d, fontsize=11, color="#BF360C")
        y -= 0.45

    fig.tight_layout()
    fig.savefig(OUT / "03_disclaimer_text.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()


def make_reference_only_label():
    """9. 'Reference only' label and atlas disclaimer in UI."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # Title
    ax.text(5, 5.5, "3D Visualization Disclaimer Labels", fontsize=16,
            fontweight="bold", ha="center", color="#333")

    # Reference Only badge
    ax.add_patch(patches.FancyBboxPatch((0.5, 3.5), 4.0, 1.5,
                 boxstyle="round,pad=0.15", facecolor="#FFECB3", edgecolor="#FFA000",
                 linewidth=2))
    ax.text(2.5, 4.55, "REFERENCE ONLY", fontsize=14, fontweight="bold",
            ha="center", color="#E65100")
    ax.text(2.5, 4.0, "3D model is an approximation\nbased on a single 2D slice",
            fontsize=9, ha="center", color="#BF360C")

    # Atlas disclaimer badge
    ax.add_patch(patches.FancyBboxPatch((5.5, 3.5), 4.0, 1.5,
                 boxstyle="round,pad=0.15", facecolor="#E1F5FE", edgecolor="#0288D1",
                 linewidth=2))
    ax.text(7.5, 4.55, "ATLAS-BASED", fontsize=14, fontweight="bold",
            ha="center", color="#01579B")
    ax.text(7.5, 4.0, "Brain shape from MNI152 atlas\nNot patient-specific anatomy",
            fontsize=9, ha="center", color="#0D47A1")

    # Combined warning
    ax.add_patch(patches.FancyBboxPatch((0.5, 1.0), 9.0, 2.0,
                 boxstyle="round,pad=0.15", facecolor="#FCE4EC", edgecolor="#E91E63",
                 linewidth=2))
    ax.text(5, 2.5, "\u26a0\ufe0f  As shown in UI:", fontsize=12,
            fontweight="bold", ha="center", color="#880E4F")
    ax.text(5, 1.9,
            '"This 3D visualization is for reference only. Brain anatomy is derived\n'
            'from the MNI152 standard atlas, not from the patient\'s actual scan.\n'
            'Tumor shape is estimated from a single 2D slice — use with caution."',
            fontsize=10, ha="center", color="#AD1457", style="italic")

    fig.tight_layout()
    fig.savefig(OUT / "09_reference_only_atlas_disclaimer.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()


def make_key_lessons():
    """10. Key lessons as text overlays."""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Title
    ax.add_patch(patches.FancyBboxPatch((0.3, 8.8), 11.4, 1.0,
                 boxstyle="round,pad=0.1", facecolor="#1A237E", edgecolor="none"))
    ax.text(6, 9.3, "Key Lessons Learned", fontsize=20,
            fontweight="bold", ha="center", va="center", color="white")

    lessons = [
        ("\u2460", "Single 2D slice \u2192 3D is inherently lossy",
         "A single MRI slice cannot capture full 3D anatomy.\n"
         "Every 3D reconstruction is an educated guess.", "#E3F2FD", "#1565C0"),
        ("\u2461", "Atlas brain \u2260 Patient brain",
         "MNI152 provides shape reference, but individual anatomy varies.\n"
         "Always label as 'reference only'.", "#FFF3E0", "#E65100"),
        ("\u2462", "CAM \u2260 Segmentation",
         "GradCAM highlights discriminative regions, not tumor boundaries.\n"
         "Use it for explainability, not for surgical planning.", "#F3E5F5", "#6A1B9A"),
        ("\u2463", "Confidence \u2260 Correctness",
         "High confidence doesn't guarantee accuracy.\n"
         "Multi-view agreement + anatomical checks catch failures.", "#E8F5E9", "#2E7D32"),
        ("\u2464", "Data leakage invalidates everything",
         "103 exact duplicates between train/test were found.\n"
         "Always audit data before trusting accuracy numbers.", "#FFEBEE", "#C62828"),
    ]

    y = 8.2
    for num, title, desc, bg_color, text_color in lessons:
        ax.add_patch(patches.FancyBboxPatch((0.5, y - 1.3), 11.0, 1.4,
                     boxstyle="round,pad=0.1", facecolor=bg_color,
                     edgecolor=text_color, linewidth=1.5, alpha=0.8))
        ax.text(1.0, y - 0.3, num, fontsize=16, fontweight="bold", color=text_color)
        ax.text(1.6, y - 0.3, title, fontsize=12, fontweight="bold", color=text_color)
        ax.text(1.6, y - 0.85, desc, fontsize=9, color="#555")
        y -= 1.6

    fig.tight_layout()
    fig.savefig(OUT / "10_key_lessons.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()


if __name__ == "__main__":
    print("Generating Friday presentation images...")
    make_structured_explanation()
    print("  1. Structured explanation")
    make_generic_explanation()
    print("  2. Generic explanation (problem)")
    make_disclaimer()
    print("  3. Disclaimer text")
    make_reference_only_label()
    print("  9. Reference only / atlas disclaimer")
    make_key_lessons()
    print("  10. Key lessons")
    print("Done!")
