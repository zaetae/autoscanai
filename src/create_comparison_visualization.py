#!/usr/bin/env python3
"""
Create comprehensive comparison visualization for all three external datasets.
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Data from evaluations
datasets = ['Testing_noisy', 'Kaggle RM1000', 'Kaggle Sartaj']
samples = [1311, 7023, 394]

# Per-class accuracies
glioma = [0.00, 99.63, 19.00]
meningioma = [37.58, 99.64, 98.26]
notumor = [98.02, 100.00, 100.00]
pituitary = [78.33, 99.89, 82.43]
overall = [56.98, 99.80, 75.63]

# Create figure with subplots
fig = plt.figure(figsize=(16, 10))

# 1. Overall Accuracy Comparison
ax1 = plt.subplot(2, 3, 1)
colors = ['#e74c3c', '#2ecc71', '#f39c12']
bars = ax1.bar(datasets, overall, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax1.set_title('Overall Accuracy Comparison', fontsize=14, fontweight='bold')
ax1.set_ylim([0, 105])
ax1.grid(axis='y', alpha=0.3)
for i, (bar, acc) in enumerate(zip(bars, overall)):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 2,
             f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
ax1.axhline(y=90, color='green', linestyle='--', alpha=0.5, label='Clinical threshold (90%)')
ax1.legend()

# 2. Per-Class Accuracy Heatmap
ax2 = plt.subplot(2, 3, 2)
class_data = np.array([glioma, meningioma, notumor, pituitary])
im = ax2.imshow(class_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)
ax2.set_xticks(range(len(datasets)))
ax2.set_xticklabels(datasets, rotation=15, ha='right')
ax2.set_yticks(range(4))
ax2.set_yticklabels(['Glioma', 'Meningioma', 'No Tumor', 'Pituitary'])
ax2.set_title('Per-Class Accuracy Heatmap', fontsize=14, fontweight='bold')
for i in range(4):
    for j in range(3):
        text = ax2.text(j, i, f'{class_data[i, j]:.1f}%',
                       ha="center", va="center", color="black", fontweight='bold')
plt.colorbar(im, ax=ax2, label='Accuracy (%)')

# 3. Dataset Size Comparison
ax3 = plt.subplot(2, 3, 3)
bars = ax3.bar(datasets, samples, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
ax3.set_ylabel('Number of Samples', fontsize=12, fontweight='bold')
ax3.set_title('Dataset Size Comparison', fontsize=14, fontweight='bold')
ax3.grid(axis='y', alpha=0.3)
for bar, count in zip(bars, samples):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + 200,
             f'{count:,}', ha='center', va='bottom', fontweight='bold', fontsize=11)

# 4. Class-Specific Performance
ax4 = plt.subplot(2, 3, 4)
x = np.arange(len(datasets))
width = 0.2
ax4.bar(x - 1.5*width, glioma, width, label='Glioma', color='#e74c3c', alpha=0.7, edgecolor='black')
ax4.bar(x - 0.5*width, meningioma, width, label='Meningioma', color='#3498db', alpha=0.7, edgecolor='black')
ax4.bar(x + 0.5*width, notumor, width, label='No Tumor', color='#2ecc71', alpha=0.7, edgecolor='black')
ax4.bar(x + 1.5*width, pituitary, width, label='Pituitary', color='#9b59b6', alpha=0.7, edgecolor='black')
ax4.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax4.set_title('Per-Class Performance by Dataset', fontsize=14, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(datasets, rotation=15, ha='right')
ax4.legend(loc='lower right')
ax4.set_ylim([0, 105])
ax4.grid(axis='y', alpha=0.3)
ax4.axhline(y=90, color='green', linestyle='--', alpha=0.5)

# 5. Error Rate Comparison
ax5 = plt.subplot(2, 3, 5)
error_rates = [100 - acc for acc in overall]
bars = ax5.bar(datasets, error_rates, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
ax5.set_ylabel('Error Rate (%)', fontsize=12, fontweight='bold')
ax5.set_title('Error Rate Comparison', fontsize=14, fontweight='bold')
ax5.grid(axis='y', alpha=0.3)
for bar, err in zip(bars, error_rates):
    height = bar.get_height()
    ax5.text(bar.get_x() + bar.get_width()/2., height + 1,
             f'{err:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)

# 6. Quality vs Performance
ax6 = plt.subplot(2, 3, 6)
quality_labels = ['Noisy', 'Clean', 'Mixed']
quality_scores = [30, 95, 65]  # Subjective quality scores
ax6.scatter(quality_scores, overall, s=np.array(samples)/10, c=colors, alpha=0.6, edgecolors='black', linewidth=2)
for i, label in enumerate(datasets):
    ax6.annotate(label, (quality_scores[i], overall[i]), 
                xytext=(5, 5), textcoords='offset points', fontweight='bold')
ax6.set_xlabel('Image Quality Score', fontsize=12, fontweight='bold')
ax6.set_ylabel('Overall Accuracy (%)', fontsize=12, fontweight='bold')
ax6.set_title('Quality vs Performance\n(bubble size = dataset size)', fontsize=14, fontweight='bold')
ax6.grid(alpha=0.3)
ax6.set_xlim([20, 100])
ax6.set_ylim([50, 105])

# Add correlation line
z = np.polyfit(quality_scores, overall, 1)
p = np.poly1d(z)
x_line = np.linspace(20, 100, 100)
ax6.plot(x_line, p(x_line), "r--", alpha=0.5, linewidth=2, label=f'Trend: y={z[0]:.2f}x+{z[1]:.2f}')
ax6.legend()

plt.suptitle('External Validation - Three Dataset Comparison\nResNet18 Model Performance Analysis', 
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()

# Save
output_dir = Path(__file__).resolve().parents[1] / "results"
output_dir.mkdir(exist_ok=True)
output_file = output_dir / "three_dataset_comparison.png"
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"[Saved] {output_file}")
plt.close()

print("\n" + "="*60)
print("✓ Comparison visualization created!")
print(f"  File: {output_file}")
print("="*60)
