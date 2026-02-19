#!/usr/bin/env python3
"""
Visualize DICOM Pipeline Results for Documentation

Creates visual documentation of:
1. Sample DICOM images processed
2. Classification results with confidence bars
3. Model comparison (MRI vs Maxwell models)
4. Before/After fine-tuning comparison template
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent / 'src'))

DICOM_DIR = Path(__file__).parent / 'sample_data' / 'dicom_samples'
OUTPUT_DIR = Path(__file__).parent / 'docs' / 'dicom_pipeline'
MODEL_DIR = Path(__file__).parent / 'models'

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_COLORS = {
    'glioma': '#e74c3c',      # Red
    'meningioma': '#f39c12',  # Orange
    'notumor': '#27ae60',     # Green
    'pituitary': '#3498db',   # Blue
}


def create_sample_grid(samples_data, output_path):
    """Create a grid showing sample DICOM images with classifications."""
    n_samples = len(samples_data)
    cols = min(4, n_samples)
    rows = (n_samples + cols - 1) // cols

    fig = plt.figure(figsize=(4 * cols, 5 * rows))
    fig.suptitle('Brain MRI DICOM Samples - Classification Results', fontsize=16, fontweight='bold')

    for i, sample in enumerate(samples_data):
        ax = fig.add_subplot(rows, cols, i + 1)

        # Show image
        ax.imshow(sample['image'], cmap='gray')
        ax.axis('off')

        # Title with classification
        pred = sample['prediction']
        conf = sample['confidence']
        color = CLASS_COLORS.get(pred, 'gray')

        ax.set_title(f"{sample['name']}\n{pred.upper()} ({conf:.1%})",
                    fontsize=10, color=color, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def create_confidence_comparison(samples_data, output_path):
    """Create bar chart comparing model confidences."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle('Model Confidence Comparison: MRI vs Maxwell', fontsize=14, fontweight='bold')

    sample_names = [s['name'][:15] for s in samples_data]
    x = np.arange(len(sample_names))
    width = 0.35

    # Extract predictions
    mri_preds = [s.get('mri_pred', ('unknown', 0)) for s in samples_data]
    maxwell_preds = [s.get('maxwell_pred', ('unknown', 0)) for s in samples_data]

    # Top plot: Confidence values
    ax1 = axes[0]
    mri_confs = [p[1] for p in mri_preds]
    maxwell_confs = [p[1] for p in maxwell_preds]

    bars1 = ax1.bar(x - width/2, mri_confs, width, label='MRI Model', color='#3498db', alpha=0.8)
    bars2 = ax1.bar(x + width/2, maxwell_confs, width, label='Maxwell Model', color='#e74c3c', alpha=0.8)

    ax1.set_ylabel('Confidence', fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sample_names, rotation=45, ha='right', fontsize=9)
    ax1.legend()
    ax1.set_ylim(0, 1.1)
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='50% threshold')
    ax1.set_title('Confidence Scores by Model')

    # Add prediction labels on bars
    for bar, pred in zip(bars1, mri_preds):
        height = bar.get_height()
        ax1.annotate(pred[0][:3],
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=7, rotation=90)

    for bar, pred in zip(bars2, maxwell_preds):
        height = bar.get_height()
        ax1.annotate(pred[0][:3],
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=7, rotation=90)

    # Bottom plot: Agreement indicator
    ax2 = axes[1]
    agreements = []
    for mri, maxwell in zip(mri_preds, maxwell_preds):
        if mri[0] == maxwell[0]:
            agreements.append(1)  # Agree
        else:
            agreements.append(0)  # Disagree

    colors = ['#27ae60' if a else '#e74c3c' for a in agreements]
    ax2.bar(x, [1]*len(agreements), color=colors, alpha=0.7)
    ax2.set_ylabel('Agreement')
    ax2.set_xticks(x)
    ax2.set_xticklabels(sample_names, rotation=45, ha='right', fontsize=9)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['Disagree', 'Agree'])
    ax2.set_title(f'Model Agreement: {sum(agreements)}/{len(agreements)} samples agree')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def create_class_distribution(samples_data, output_path):
    """Create pie chart of classification distribution."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Classification Distribution Across Models', fontsize=14, fontweight='bold')

    # Ensemble predictions
    ensemble_counts = {}
    for s in samples_data:
        pred = s['prediction']
        ensemble_counts[pred] = ensemble_counts.get(pred, 0) + 1

    # MRI model predictions
    mri_counts = {}
    for s in samples_data:
        pred = s.get('mri_pred', ('unknown', 0))[0]
        mri_counts[pred] = mri_counts.get(pred, 0) + 1

    # Maxwell model predictions
    maxwell_counts = {}
    for s in samples_data:
        pred = s.get('maxwell_pred', ('unknown', 0))[0]
        maxwell_counts[pred] = maxwell_counts.get(pred, 0) + 1

    for ax, (title, counts) in zip(axes, [
        ('Ensemble', ensemble_counts),
        ('MRI Model', mri_counts),
        ('Maxwell Model', maxwell_counts)
    ]):
        labels = list(counts.keys())
        sizes = list(counts.values())
        colors = [CLASS_COLORS.get(l, 'gray') for l in labels]

        wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors,
                                          autopct='%1.0f%%', startangle=90)
        ax.set_title(title, fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def create_before_after_template(output_path):
    """Create a template for before/after fine-tuning comparison."""
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.2)

    fig.suptitle('Fine-Tuning Results: Before vs After\n(Template - Replace with actual results)',
                 fontsize=14, fontweight='bold')

    # Sample images row
    for i in range(4):
        ax = fig.add_subplot(gs[0, i])
        # Placeholder gray image
        ax.imshow(np.random.rand(224, 224) * 0.3 + 0.3, cmap='gray')
        ax.set_title(f'Sample {i+1}', fontsize=10)
        ax.axis('off')

    # Before fine-tuning row
    ax_before = fig.add_subplot(gs[1, :2])
    categories = ['glioma', 'meningioma', 'notumor', 'pituitary']
    before_acc = [0.75, 0.68, 0.82, 0.71]  # Placeholder
    bars = ax_before.bar(categories, before_acc, color=[CLASS_COLORS[c] for c in categories], alpha=0.7)
    ax_before.set_ylim(0, 1)
    ax_before.set_ylabel('Accuracy')
    ax_before.set_title('BEFORE Fine-Tuning (Baseline)', fontsize=12)
    ax_before.axhline(y=0.75, color='gray', linestyle='--', alpha=0.5)
    for bar, acc in zip(bars, before_acc):
        ax_before.annotate(f'{acc:.0%}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                          xytext=(0, 3), textcoords="offset points", ha='center', fontsize=10)

    # After fine-tuning row
    ax_after = fig.add_subplot(gs[1, 2:])
    after_acc = [0.88, 0.85, 0.92, 0.86]  # Placeholder (improved)
    bars = ax_after.bar(categories, after_acc, color=[CLASS_COLORS[c] for c in categories], alpha=0.9)
    ax_after.set_ylim(0, 1)
    ax_after.set_ylabel('Accuracy')
    ax_after.set_title('AFTER Fine-Tuning (Improved)', fontsize=12)
    ax_after.axhline(y=0.75, color='gray', linestyle='--', alpha=0.5)
    for bar, acc in zip(bars, after_acc):
        ax_after.annotate(f'{acc:.0%}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                          xytext=(0, 3), textcoords="offset points", ha='center', fontsize=10)

    # Improvement summary
    ax_summary = fig.add_subplot(gs[2, :])
    improvements = [a - b for a, b in zip(after_acc, before_acc)]
    colors = ['#27ae60' if imp > 0 else '#e74c3c' for imp in improvements]
    bars = ax_summary.bar(categories, improvements, color=colors)
    ax_summary.set_ylabel('Improvement')
    ax_summary.set_title('Accuracy Improvement by Class', fontsize=12)
    ax_summary.axhline(y=0, color='black', linewidth=0.5)
    for bar, imp in zip(bars, improvements):
        ax_summary.annotate(f'+{imp:.0%}' if imp > 0 else f'{imp:.0%}',
                           xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                           xytext=(0, 3 if imp > 0 else -12), textcoords="offset points",
                           ha='center', fontsize=10, fontweight='bold')

    # Add note
    fig.text(0.5, 0.02,
             'Note: This is a template. Run fine-tuning to generate actual results.',
             ha='center', fontsize=10, style='italic', color='gray')

    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")


def run_visualization():
    """Run all visualizations."""
    print("\n" + "#"*60)
    print("# DICOM Pipeline Visualization")
    print("#"*60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Import modules
    try:
        import torch
        from torchvision import transforms
        from PIL import Image
        from dicom_loader import DICOMLoader
        from model_factory import load_model
    except ImportError as e:
        print(f"Import error: {e}")
        return 1

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load models
    print("\nLoading models...")
    models = {}
    model_paths = {
        'mri': MODEL_DIR / 'autoscanai_resnet18_best.pth',
        'maxwell': MODEL_DIR / 'autoscanai_resnet18_maxwell_aug_ft_calibrated.pth',
    }

    for name, path in model_paths.items():
        if path.exists():
            try:
                model, T_cal, _ = load_model(str(path), num_classes=4, device=str(device))
                model.eval()
                models[name] = (model, T_cal if T_cal else 1.0)
                print(f"  Loaded: {name}")
            except Exception as e:
                print(f"  Failed: {name} - {e}")

    # Setup preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # Process samples
    print("\nProcessing DICOM samples...")
    loader = DICOMLoader(verbose=False)

    def is_dicom(f):
        try:
            with open(f, 'rb') as fp:
                fp.seek(128)
                return fp.read(4) == b'DICM'
        except:
            return False

    # Find samples
    samples = []
    priority_files = ['MRBRAIN.DCM', 'MR000000.dcm', 'MR_SIEMENS_WithOverlays.dcm']

    for name in priority_files:
        for f in DICOM_DIR.rglob('*'):
            if f.name == name and is_dicom(f):
                samples.append(f)
                break

    # Add more from different dirs
    seen_dirs = {s.parent for s in samples}
    for f in DICOM_DIR.rglob('*'):
        if len(samples) >= 8:
            break
        if f.is_file() and is_dicom(f) and f.parent not in seen_dirs:
            try:
                import pydicom
                ds = pydicom.dcmread(str(f), stop_before_pixels=True)
                if getattr(ds, 'Modality', '') == 'MR':
                    samples.append(f)
                    seen_dirs.add(f.parent)
            except:
                pass

    # Process and classify
    samples_data = []
    for dcm_path in samples:
        try:
            image, _ = loader.load_file(dcm_path)

            # Convert to PIL and transform
            img_uint8 = (image * 255).astype(np.uint8)
            if img_uint8.ndim == 2:
                img_rgb = np.stack([img_uint8] * 3, axis=-1)
            pil_img = Image.fromarray(img_rgb)
            img_tensor = transform(pil_img).unsqueeze(0).to(device)

            # Classify
            all_probs = []
            model_preds = {}

            with torch.no_grad():
                for name, (model, T) in models.items():
                    logits = model(img_tensor)
                    probs = torch.softmax(logits / T, dim=1)
                    all_probs.append(probs)
                    pred_idx = probs.argmax(dim=1).item()
                    model_preds[name] = (CLASS_NAMES[pred_idx], probs[0, pred_idx].item())

            # Ensemble
            if all_probs:
                ensemble = torch.stack(all_probs).mean(dim=0)
                pred_idx = ensemble.argmax(dim=1).item()
                pred_class = CLASS_NAMES[pred_idx]
                confidence = ensemble[0, pred_idx].item()
            else:
                pred_class, confidence = 'unknown', 0

            samples_data.append({
                'name': dcm_path.name[:20],
                'path': dcm_path,
                'image': image,
                'prediction': pred_class,
                'confidence': confidence,
                'mri_pred': model_preds.get('mri', ('unknown', 0)),
                'maxwell_pred': model_preds.get('maxwell', ('unknown', 0)),
            })
            print(f"  Processed: {dcm_path.name} -> {pred_class} ({confidence:.1%})")

        except Exception as e:
            print(f"  Failed: {dcm_path.name} - {e}")

    if not samples_data:
        print("No samples processed!")
        return 1

    # Generate visualizations
    print("\nGenerating visualizations...")

    create_sample_grid(samples_data, OUTPUT_DIR / 'dicom_samples_grid.png')
    create_confidence_comparison(samples_data, OUTPUT_DIR / 'model_confidence_comparison.png')
    create_class_distribution(samples_data, OUTPUT_DIR / 'classification_distribution.png')
    create_before_after_template(OUTPUT_DIR / 'finetune_before_after_template.png')

    # Summary image
    print(f"\n{'='*60}")
    print(f"Documentation images saved to: {OUTPUT_DIR}")
    print(f"{'='*60}")
    print(f"  1. dicom_samples_grid.png - Sample images with classifications")
    print(f"  2. model_confidence_comparison.png - Model agreement analysis")
    print(f"  3. classification_distribution.png - Class distribution pie charts")
    print(f"  4. finetune_before_after_template.png - Fine-tuning comparison template")

    return 0


if __name__ == '__main__':
    sys.exit(run_visualization())
