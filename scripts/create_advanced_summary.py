#!/usr/bin/env python3
"""Create final summary visualization for advanced training approaches."""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent

def main():
    fig = plt.figure(figsize=(20, 12))

    # Model comparison
    ax1 = fig.add_subplot(2, 3, 1)
    models = ['Original\nFinetuned', 'CAM\nConsistent', 'Brain\nFocused', 'Diverse\nTrained']
    accuracy = [99.3, 99.3, 99.2, 89.6]
    mask_pass = [0, 0, 0, 49.5]

    x = np.arange(len(models))
    width = 0.35

    bars1 = ax1.bar(x - width/2, accuracy, width, label='Val Accuracy', color='steelblue')
    bars2 = ax1.bar(x + width/2, mask_pass, width, label='Mask Test Pass', color='coral')

    ax1.set_ylabel('Percentage (%)')
    ax1.set_title('Model Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.legend()
    ax1.set_ylim(0, 105)
    ax1.axhline(y=50, color='green', linestyle='--', alpha=0.5, label='Target')

    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', fontsize=9)
    for bar in bars2:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', fontsize=9)

    # Skull confidence comparison
    ax2 = fig.add_subplot(2, 3, 2)
    models_short = ['Original', 'CAM', 'Brain\nFocused', 'Diverse']
    skull_conf = [0.96, 0.96, 0.96, 0.407]

    colors = ['red' if c > 0.4 else 'green' for c in skull_conf]
    bars = ax2.bar(models_short, skull_conf, color=colors, alpha=0.7)
    ax2.axhline(y=0.4, color='green', linestyle='--', linewidth=2, label='Threshold (40%)')
    ax2.axhline(y=0.25, color='blue', linestyle='--', linewidth=1, label='Uniform (25%)')
    ax2.set_ylabel('Confidence')
    ax2.set_title('Skull-Only Confidence\n(lower = better)', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.set_ylim(0, 1.1)

    for bar, val in zip(bars, skull_conf):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.2f}', ha='center', fontsize=10)

    # Approach effectiveness
    ax3 = fig.add_subplot(2, 3, 3)
    approaches = ['Attention\nSupervision', 'Adversarial\nTraining', 'Brain-Masked\nAugment', 'Skull\nEntropy', 'Skull-Random\nData']
    effectiveness = [10, 15, 20, 25, 100]
    colors = plt.cm.RdYlGn(np.array(effectiveness) / 100)

    bars = ax3.barh(approaches, effectiveness, color=colors)
    ax3.set_xlabel('Effectiveness (%)')
    ax3.set_title('Approach Effectiveness', fontsize=14, fontweight='bold')
    ax3.set_xlim(0, 110)

    for bar, val in zip(bars, effectiveness):
        ax3.text(val + 2, bar.get_y() + bar.get_height()/2,
                f'{val}%', va='center', fontsize=10)

    # Training data composition
    ax4 = fig.add_subplot(2, 3, 4)
    labels = ['Original Data\n(5712)', 'Skull-Random\n(1200)', 'Diverse Notumor\n(500)']
    sizes = [5712, 1200, 500]
    colors = ['steelblue', 'coral', 'mediumseagreen']
    explode = (0, 0.1, 0.05)

    ax4.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
            shadow=True, startangle=90)
    ax4.set_title('Diverse Training Data Composition', fontsize=14, fontweight='bold')

    # Key insight
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.axis('off')

    insight_text = """
    KEY BREAKTHROUGH: Skull-Randomized Data
    ========================================

    The Problem:
    • Models learned skull shape → class correlation
    • 0% pass rate on brain masking test
    • High confidence even without brain

    The Solution:
    • Create training data with same brain, different skulls
    • Brain from tumor class + skull from notumor class
    • Explicitly breaks spurious correlation

    The Result:
    • 49.5% brain masking test pass rate
    • Model now uncertain on skull-only images
    • Focuses on actual brain structures

    Trade-off:
    • Accuracy: 99% → 90%
    • But predictions are now meaningful!
    """
    ax5.text(0.1, 0.95, insight_text, transform=ax5.transAxes,
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    # Final recommendation
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')

    rec_text = """
    RECOMMENDATIONS
    ===============

    For Controlled Datasets:
    → Use autoscanai_resnet18_finetuned.pth
    → 99.3% accuracy
    → Works well when skull shapes are consistent

    For Real-World Deployment:
    → Use autoscanai_diverse_trained.pth
    → 89.6% accuracy
    → 49.5% brain masking test pass rate
    → More robust to imaging variations

    Best Model Files:
    • models/autoscanai_resnet18_finetuned.pth
    • models/autoscanai_diverse_trained.pth
    """
    ax6.text(0.1, 0.95, rec_text, transform=ax6.transAxes,
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.9))

    plt.suptitle('AutoScanAI Advanced Training: Breaking Skull-Class Correlation',
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()

    save_path = ROOT / 'docs' / 'dicom_pipeline' / 'advanced_training_summary.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {save_path}")

    return 0


if __name__ == '__main__':
    main()
