#!/usr/bin/env python3
"""
Compute Baseline Metrics
========================

Runs the full inference pipeline on the test set and saves a
deterministic baseline_metrics.json to baselines/v1/.

Metrics saved:
  - accuracy (overall)
  - confident_accuracy (accuracy among non-abstained samples)
  - abstention_rate
  - unflagged_error_rate
  - ece (Expected Calibration Error)
  - per_class_accuracy
  - sample_count

Author: AutoScanAI Team
"""

import json
import sys
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inference_policy import (
    CLASS_NAMES, get_view_images, _softmax, DomainTemperatureScaler,
    OVERRIDE_CONF_THRESHOLD, OVERRIDE_MARGIN_THRESHOLD,
    MEDIUM_CONF_THRESHOLD,
)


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


# -- GradCAM (for CAM overlap) -----------------------------------------------

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach()))
        target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach()))

    def generate(self, x, target_class=None):
        self.model.zero_grad()
        out = self.model(x)
        if target_class is None:
            target_class = out.argmax(dim=1)
        oh = torch.zeros_like(out)
        for i, tc in enumerate(target_class):
            oh[i, tc] = 1
        out.backward(gradient=oh, retain_graph=True)
        w = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear",
                            align_corners=False)
        cmin = cam.view(cam.size(0), -1).min(1)[0].view(-1, 1, 1, 1)
        cmax = cam.view(cam.size(0), -1).max(1)[0].view(-1, 1, 1, 1)
        cam = (cam - cmin) / (cmax - cmin + 1e-8)
        return cam.squeeze(1), out


def cam_iou(c1, c2, th=0.5):
    m1 = (c1 > th).astype(np.float32)
    m2 = (c2 > th).astype(np.float32)
    inter = (m1 * m2).sum()
    union = ((m1 + m2) > 0).sum()
    return float(inter / union) if union > 0 else 1.0


# -- Evaluation ---------------------------------------------------------------

def evaluate(model, device, transform, temp_scaler, test_dir, thresholds):
    """Run full pipeline evaluation and return metrics dict."""
    test_dir = Path(test_dir)
    target_layer = model.backbone.layer4[-1]

    def to_tensor(arr):
        rgb = np.stack([arr] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return transform(pil).unsqueeze(0).to(device)

    def predict(arr):
        with torch.no_grad():
            return model(to_tensor(arr)).cpu().numpy()[0]

    all_confs = []
    all_preds = []
    all_labels = []
    all_correct = []
    all_probs = []

    # Abstention thresholds
    conf_thresh = thresholds["conf_thresh"]
    preproc_thresh = thresholds["preproc_thresh"]
    cam_thresh = thresholds["cam_thresh"]

    abstained = 0
    unflagged_errors = 0
    unflagged_total = 0

    per_class_correct = {i: 0 for i in range(4)}
    per_class_total = {i: 0 for i in range(4)}

    for ci, cn in enumerate(CLASS_NAMES):
        cd = test_dir / cn
        if not cd.exists():
            continue
        for p in tqdm(sorted(cd.glob("*.jpg")), desc=f"  {cn}"):
            img = np.array(Image.open(p).convert("L"))
            img = cv2.resize(img, (224, 224))
            img_eq = cv2.equalizeHist(img)

            # Primary prediction with domain temperature
            logits = predict(img_eq)
            T = temp_scaler.get_temperature(img_eq)
            scaled = logits / T
            probs = _softmax(scaled)
            primary_pred = int(probs.argmax())
            primary_conf = float(probs.max())

            all_confs.append(primary_conf)
            all_preds.append(primary_pred)
            all_labels.append(ci)
            correct = primary_pred == ci
            all_correct.append(correct)
            all_probs.append(probs)

            per_class_total[ci] += 1
            if correct:
                per_class_correct[ci] += 1

            # 4-preproc agreement
            views = get_view_images(img_eq)
            preproc_preds = []
            for name in ["original", "histeq", "clahe", "blur0.5"]:
                vl = predict(views[name])
                preproc_preds.append(int(vl.argmax()))
            preproc_agree = Counter(preproc_preds).most_common(1)[0][1]

            # 3-slice simulation
            img_f = img.astype(np.float32)
            prev = np.clip(img_f * 0.95, 0, 255).astype(np.uint8)
            prev = cv2.warpAffine(prev,
                                  np.float32([[1, 0, -2], [0, 1, -1]]),
                                  (224, 224))
            prev = cv2.equalizeHist(prev)
            nxt = np.clip(img_f * 1.05, 0, 255).astype(np.uint8)
            nxt = cv2.warpAffine(nxt,
                                 np.float32([[1, 0, 2], [0, 1, 1]]),
                                 (224, 224))
            nxt = cv2.equalizeHist(nxt)

            # CAM overlap
            gradcam = GradCAM(model, target_layer)
            slices_t = torch.cat([to_tensor(prev), to_tensor(img_eq),
                                  to_tensor(nxt)])
            with torch.enable_grad():
                cams, _ = gradcam.generate(slices_t)
            cn_np = cams.detach().cpu().numpy()
            iou_01 = cam_iou(cn_np[0], cn_np[1])
            iou_12 = cam_iou(cn_np[1], cn_np[2])
            iou_02 = cam_iou(cn_np[0], cn_np[2])
            cam_overlap = (iou_01 + iou_12 + iou_02) / 3.0

            # Abstention check
            flag = (
                primary_conf < conf_thresh
                or preproc_agree < preproc_thresh
                or cam_overlap < cam_thresh
            )
            if flag:
                abstained += 1
            else:
                unflagged_total += 1
                if not correct:
                    unflagged_errors += 1

    n = len(all_labels)
    accuracy = sum(all_correct) / n

    # Confident accuracy (non-abstained)
    confident_acc = ((unflagged_total - unflagged_errors) / unflagged_total
                     if unflagged_total > 0 else 0.0)
    abstention_rate = abstained / n
    unflagged_err = (unflagged_errors / unflagged_total
                     if unflagged_total > 0 else 0.0)

    # ECE
    probs_t = torch.tensor(np.array(all_probs), dtype=torch.float32)
    labels_t = torch.tensor(all_labels, dtype=torch.long)
    ece = _compute_ece(probs_t, labels_t, n_bins=15)

    # Per-class accuracy
    per_class_acc = {}
    for i in range(4):
        if per_class_total[i] > 0:
            per_class_acc[CLASS_NAMES[i]] = round(
                per_class_correct[i] / per_class_total[i], 4)
        else:
            per_class_acc[CLASS_NAMES[i]] = None

    return {
        "accuracy": round(accuracy, 4),
        "confident_accuracy": round(confident_acc, 4),
        "abstention_rate": round(abstention_rate, 4),
        "unflagged_error_rate": round(unflagged_err, 4),
        "ece": round(ece, 4),
        "per_class_accuracy": per_class_acc,
        "sample_count": n,
        "abstained_count": abstained,
        "unflagged_errors": unflagged_errors,
    }


def _compute_ece(probs, labels, n_bins=15):
    """Compute ECE from numpy-backed tensors."""
    confidences, predictions = probs.max(dim=1)
    accuracies = (predictions == labels).float()
    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = ((confidences > bin_boundaries[i])
                & (confidences <= bin_boundaries[i + 1]))
        count = mask.sum().item()
        if count > 0:
            bin_conf = confidences[mask].mean().item()
            bin_acc = accuracies[mask].mean().item()
            bin_frac = count / len(labels)
            ece += bin_frac * abs(bin_acc - bin_conf)
    return ece


# -- Main --------------------------------------------------------------------

def main():
    print("=" * 60)
    print("COMPUTE BASELINE METRICS")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load primary model
    ckpt_path = ROOT / "models" / "autoscanai_diverse_trained.pth"
    model = DiverseModel(4)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device).eval()
    print(f"  Model: {ckpt_path.name}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    temp_scaler = DomainTemperatureScaler()

    # Load abstention thresholds from snapshot
    thresholds_path = ROOT / "baselines" / "v1" / "thresholds.json"
    with open(thresholds_path) as f:
        all_thresholds = json.load(f)
    abstention = all_thresholds["abstention_rules"]

    test_dir = ROOT / "data" / "Testing"
    print(f"  Test dir: {test_dir}")
    print(f"  Abstention: conf<{abstention['conf_thresh']}, "
          f"preproc<{abstention['preproc_thresh']}, "
          f"cam<{abstention['cam_thresh']}")
    print()

    metrics = evaluate(model, device, transform, temp_scaler, test_dir,
                       abstention)

    # Save
    out_path = ROOT / "baselines" / "v1" / "baseline_metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'BASELINE METRICS':=^50}")
    print(f"  accuracy            : {metrics['accuracy']:.4f}")
    print(f"  confident_accuracy  : {metrics['confident_accuracy']:.4f}")
    print(f"  abstention_rate     : {metrics['abstention_rate']:.4f}")
    print(f"  unflagged_error_rate: {metrics['unflagged_error_rate']:.4f}")
    print(f"  ece                 : {metrics['ece']:.4f}")
    print(f"  sample_count        : {metrics['sample_count']}")
    print()
    for cls, acc in metrics["per_class_accuracy"].items():
        print(f"    {cls:12s} : {acc:.4f}" if acc is not None else
              f"    {cls:12s} : N/A")
    print(f"\n  Saved: {out_path}")


if __name__ == "__main__":
    main()
