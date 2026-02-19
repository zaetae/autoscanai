#!/usr/bin/env python3
"""
CAM-Constrained Blur Augmentation Training

During augmentation, apply blur only on a subset of samples (30%), and only
accept the augmented sample if GradCAM on the augmented image overlaps the
brain mask by >= 0.85. Otherwise discard that augmentation sample.

Train 5 epochs with low LR. Compare edge-blur robustness vs baseline Diverse.
Save: cam_constrained_blur_results.png

Author: AutoScanAI Team
"""

import sys, copy
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brain_mask import extract_brain_mask

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


# -- Model -------------------------------------------------------------------

class DiverseModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


# -- GradCAM -----------------------------------------------------------------

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._fwd_hook)
        target_layer.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, module, inp, out):
        self.activations = out

    def _bwd_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate(self, x, target_class=None):
        self.model.zero_grad()
        out = self.model(x)
        if target_class is None:
            target_class = out.argmax(dim=1)
        one_hot = torch.zeros_like(out)
        for i, tc in enumerate(target_class):
            one_hot[i, tc] = 1
        out.backward(gradient=one_hot, retain_graph=True)
        w = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cmin = cam.view(cam.size(0), -1).min(1)[0].view(-1, 1, 1, 1)
        cmax = cam.view(cam.size(0), -1).max(1)[0].view(-1, 1, 1, 1)
        cam = (cam - cmin) / (cmax - cmin + 1e-8)
        return cam.squeeze(1), out


# -- Blur helpers ------------------------------------------------------------

def apply_edge_blur(image, level="light"):
    cfg = {"light": (0.5, 5), "medium": (1.0, 9), "heavy": (1.5, 11)}
    sigma, d = cfg[level]
    out = cv2.bilateralFilter(image.astype(np.uint8), d, 75, 75)
    return cv2.GaussianBlur(out, (3, 3), sigma)


def cam_brain_overlap(cam_np, brain_mask):
    """Fraction of CAM activation that falls within the brain mask."""
    cam_binary = cam_np > 0.3  # top-activating regions
    if cam_binary.sum() == 0:
        return 0.0
    overlap = (cam_binary & brain_mask).sum()
    return float(overlap / cam_binary.sum())


# -- Dataset -----------------------------------------------------------------

class CAMConstrainedDataset(Dataset):
    """Training set with CAM-constrained blur augmentation.

    For each image:
      - Always include the original (histogram-equalized).
      - With 30% probability, attempt blur augmentation. Accept only if
        GradCAM on the blurred version overlaps the brain mask by >= 0.85.
    """

    def __init__(self, data_dir, model, device, transform,
                 blur_prob=0.3, overlap_threshold=0.85):
        self.transform = transform
        self.samples = []  # (img_np, label)
        self.device = device

        data_dir = Path(data_dir)
        rng = np.random.RandomState(42)

        accepted, rejected, total_blur = 0, 0, 0

        model.eval()
        target_layer = model.backbone.layer4[-1]

        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = data_dir / cls_name
            if not cls_dir.exists():
                continue
            paths = sorted(cls_dir.glob("*.jpg"))
            for p in tqdm(paths, desc=f"  {cls_name}"):
                img = np.array(Image.open(p).convert("L"))
                img = cv2.resize(img, (224, 224))
                img_eq = cv2.equalizeHist(img)

                # Always keep original
                self.samples.append((img_eq, cls_idx))

                # 30% chance to try blur augmentation
                if rng.random() < blur_prob:
                    total_blur += 1
                    level = rng.choice(["light", "medium", "heavy"])
                    img_blur = apply_edge_blur(img_eq, level)

                    # Compute brain mask
                    brain_mask = extract_brain_mask(img_eq, method="otsu")
                    if brain_mask.shape != (224, 224):
                        from skimage.transform import resize as sk_resize
                        brain_mask = sk_resize(brain_mask, (224, 224)) > 0.5

                    # Compute GradCAM on blurred image
                    tensor = self._to_tensor(img_blur).unsqueeze(0).to(device)
                    gradcam = GradCAM(model, target_layer)
                    with torch.enable_grad():
                        cam, _ = gradcam.generate(tensor)
                    cam_np = cam.detach().cpu().numpy()[0]

                    overlap = cam_brain_overlap(cam_np, brain_mask)

                    if overlap >= overlap_threshold:
                        self.samples.append((img_blur, cls_idx))
                        accepted += 1
                    else:
                        rejected += 1

        print(f"\n  CAM-constrained blur: {accepted} accepted, "
              f"{rejected} rejected out of {total_blur} attempts "
              f"(acceptance rate {accepted/max(total_blur,1)*100:.1f}%)")
        print(f"  Total training samples: {len(self.samples)}")

    def _to_tensor(self, img_np):
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return self.transform(pil)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_np, label = self.samples[idx]
        return self._to_tensor(img_np), label


# -- Training ----------------------------------------------------------------

def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += logits.argmax(1).eq(labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, data_dir, device, transform, prep_fn=None, desc="eval"):
    model.eval()
    correct, total = 0, 0
    data_dir = Path(data_dir)

    def to_tensor(img_np):
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)

    with torch.no_grad():
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = data_dir / cls_name
            if not cls_dir.exists():
                continue
            for p in cls_dir.glob("*.jpg"):
                img = np.array(Image.open(p).convert("L"))
                img = cv2.resize(img, (224, 224))
                img = cv2.equalizeHist(img)
                if prep_fn is not None:
                    img = prep_fn(img)
                t = to_tensor(img)
                pred = model(t).argmax(1).item()
                correct += int(pred == cls_idx)
                total += 1
    return correct / total if total > 0 else 0.0


# -- Main --------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("CAM-CONSTRAINED BLUR AUGMENTATION TRAINING")
    print("=" * 70)
    print(f"Device: {device}\n")

    # Load baseline model
    ckpt_path = ROOT / "models" / "autoscanai_diverse_trained.pth"
    model = DiverseModel(4)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    test_dir = ROOT / "data" / "Testing"
    train_dir = ROOT / "data" / "Training"

    # -- Baseline evaluation --------------------------------------------------
    print("Evaluating baseline model...")
    baseline_results = {}
    preps = [
        ("normal", None),
        ("blur_light", lambda img: apply_edge_blur(img, "light")),
        ("blur_medium", lambda img: apply_edge_blur(img, "medium")),
        ("blur_heavy", lambda img: apply_edge_blur(img, "heavy")),
    ]
    for tag, fn in preps:
        acc = evaluate(model, test_dir, device, transform, fn, tag)
        baseline_results[tag] = acc
        print(f"  baseline {tag}: {acc:.1%}")

    # -- Build CAM-constrained dataset ----------------------------------------
    print("\nBuilding CAM-constrained blur dataset from training data...")
    baseline_model = copy.deepcopy(model)  # frozen copy for CAM gating
    baseline_model.eval()

    dataset = CAMConstrainedDataset(
        train_dir, baseline_model, device, transform,
        blur_prob=0.3, overlap_threshold=0.85,
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)

    # -- Fine-tune ------------------------------------------------------------
    print("\nFine-tuning with CAM-constrained blur data...")
    finetuned = copy.deepcopy(model)
    finetuned = finetuned.to(device)
    optimizer = torch.optim.Adam(finetuned.parameters(), lr=1e-5)

    history = []
    for epoch in range(5):
        loss, acc = train_epoch(finetuned, loader, optimizer, device)
        history.append({"loss": loss, "acc": acc})
        print(f"  Epoch {epoch+1}/5  loss={loss:.4f}  train_acc={acc:.1%}")

    # -- Evaluate fine-tuned model --------------------------------------------
    print("\nEvaluating fine-tuned model...")
    finetuned.eval()
    finetuned_results = {}
    for tag, fn in preps:
        acc = evaluate(finetuned, test_dir, device, transform, fn, tag)
        finetuned_results[tag] = acc
        print(f"  finetuned {tag}: {acc:.1%}")

    # -- Save model -----------------------------------------------------------
    save_path = ROOT / "models" / "autoscanai_cam_blur_constrained.pth"
    torch.save({
        "model_state_dict": finetuned.state_dict(),
        "baseline_results": baseline_results,
        "finetuned_results": finetuned_results,
        "epochs": 5,
        "lr": 1e-5,
    }, str(save_path))
    print(f"\nModel saved: {save_path}")

    # -- Visualisation --------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    tags = list(baseline_results.keys())
    x = np.arange(len(tags))
    w = 0.35

    # Panel 1 — accuracy comparison
    ax = axes[0]
    b_vals = [baseline_results[t] * 100 for t in tags]
    f_vals = [finetuned_results[t] * 100 for t in tags]
    b1 = ax.bar(x - w / 2, b_vals, w, label="Baseline Diverse", color="steelblue")
    b2 = ax.bar(x + w / 2, f_vals, w, label="CAM-Constrained Blur", color="coral")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy: Baseline vs CAM-Constrained Blur", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tags, rotation=15)
    ax.legend()
    ax.set_ylim(0, 100)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                f"{bar.get_height():.1f}", ha="center", fontsize=8)

    # Panel 2 — training loss curve
    ax = axes[1]
    epochs_x = range(1, 6)
    ax.plot(epochs_x, [h["loss"] for h in history], "b-o", label="Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(epochs_x, [h["acc"] * 100 for h in history], "r--s", label="Train Acc")
    ax2.set_ylabel("Train Accuracy (%)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right")

    # Panel 3 — delta summary
    ax = axes[2]
    ax.axis("off")
    deltas = {t: finetuned_results[t] - baseline_results[t] for t in tags}
    txt = (
        "CAM-CONSTRAINED BLUR SUMMARY\n"
        "=" * 34 + "\n\n"
        "Blur prob: 30%\n"
        "CAM-brain overlap threshold: 0.85\n"
        "Epochs: 5, LR: 1e-5\n\n"
        "Accuracy deltas:\n"
    )
    for t in tags:
        txt += f"  {t:15s}: {deltas[t]:+.2%}\n"
    avg_blur_delta = np.mean([deltas[t] for t in tags if "blur" in t])
    txt += f"\n  Avg blur delta : {avg_blur_delta:+.2%}\n"

    ax.text(0.05, 0.95, txt, transform=ax.transAxes,
            fontsize=11, va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("CAM-Constrained Blur Augmentation Training", fontsize=14, fontweight="bold")
    plt.tight_layout()
    png_path = ROOT / "docs" / "dicom_pipeline" / "cam_constrained_blur_results.png"
    png_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"PNG saved: {png_path}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
