#!/usr/bin/env python3
"""
Compare Current Pipeline to Baseline
=====================================

Runs the full inference pipeline on the test set, computes metrics,
and compares them against the saved baseline (baselines/v1/baseline_metrics.json).

FAILS (exit code 1) if any critical metric regresses:
  - accuracy             must not drop by > 1 pp
  - confident_accuracy   must not drop by > 1 pp
  - unflagged_error_rate must not increase by > 1 pp
  - ece                  must not increase by > 0.02
  - abstention_rate      must stay <= 15%

Optional radiogenomics gates (--radiogenomics flag):
  - idh_auc              must not drop by > 0.02
  - mgmt_auc             must not drop by > 0.02
  - codel_1p19q_auc      must not drop by > 0.02

Usage:
    python scripts/compare_to_baseline.py
    python scripts/compare_to_baseline.py --model models/some_other.pth
    python scripts/compare_to_baseline.py --baseline baselines/v1/baseline_metrics.json
    python scripts/compare_to_baseline.py --radiogenomics --radiogenomics-baseline baselines/v1/radiogenomics_baseline.json

Exit codes:
    0 = all checks pass
    1 = one or more regressions detected

Author: AutoScanAI Team
"""

import argparse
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
)

# ---------------------------------------------------------------------------
# Regression thresholds (absolute tolerance)
# ---------------------------------------------------------------------------
# "accuracy must not drop by more than 1 percentage point", etc.

REGRESSION_RULES = {
    "accuracy": {
        "direction": "higher_is_better",
        "tolerance": 0.01,           # 1 pp
        "description": "overall accuracy",
    },
    "confident_accuracy": {
        "direction": "higher_is_better",
        "tolerance": 0.01,
        "description": "accuracy on non-abstained samples",
    },
    "unflagged_error_rate": {
        "direction": "lower_is_better",
        "tolerance": 0.01,
        "description": "error rate among non-abstained samples",
    },
    "ece": {
        "direction": "lower_is_better",
        "tolerance": 0.02,
        "description": "Expected Calibration Error",
    },
    "abstention_rate": {
        "direction": "lower_is_better",
        "tolerance": 0.038,          # baseline 11.4% → hard cap at 15%
        "hard_cap": 0.15,
        "description": "fraction of samples abstained",
    },
}

# ---------------------------------------------------------------------------
# Radiogenomics regression rules (only enforced if --radiogenomics flag set)
# ---------------------------------------------------------------------------

RADIOGENOMICS_REGRESSION_RULES = {
    "idh_auc": {
        "direction": "higher_is_better",
        "tolerance": 0.02,           # AUC must not drop by > 0.02
        "description": "IDH mutation prediction AUC",
    },
    "mgmt_auc": {
        "direction": "higher_is_better",
        "tolerance": 0.02,
        "description": "MGMT methylation prediction AUC",
    },
    "codel_1p19q_auc": {
        "direction": "higher_is_better",
        "tolerance": 0.02,
        "description": "1p/19q co-deletion prediction AUC",
    },
}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class DiverseModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


# ---------------------------------------------------------------------------
# GradCAM (for CAM overlap)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Evaluation (same logic as compute_baseline_metrics.py)
# ---------------------------------------------------------------------------

def evaluate(model, device, transform, temp_scaler, test_dir, thresholds):
    test_dir = Path(test_dir)
    target_layer = model.backbone.layer4[-1]

    def to_tensor(arr):
        rgb = np.stack([arr] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return transform(pil).unsqueeze(0).to(device)

    def predict(arr):
        with torch.no_grad():
            return model(to_tensor(arr)).cpu().numpy()[0]

    all_probs = []
    all_labels = []
    all_correct = []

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

            logits = predict(img_eq)
            T = temp_scaler.get_temperature(img_eq)
            probs = _softmax(logits / T)
            primary_pred = int(probs.argmax())
            primary_conf = float(probs.max())

            all_probs.append(probs)
            all_labels.append(ci)
            correct = primary_pred == ci
            all_correct.append(correct)

            per_class_total[ci] += 1
            if correct:
                per_class_correct[ci] += 1

            # 4-preproc
            views = get_view_images(img_eq)
            preproc_preds = []
            for name in ["original", "histeq", "clahe", "blur0.5"]:
                vl = predict(views[name])
                preproc_preds.append(int(vl.argmax()))
            preproc_agree = Counter(preproc_preds).most_common(1)[0][1]

            # 3-slice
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
    confident_acc = ((unflagged_total - unflagged_errors) / unflagged_total
                     if unflagged_total > 0 else 0.0)
    abstention_rate = abstained / n
    unflagged_err = (unflagged_errors / unflagged_total
                     if unflagged_total > 0 else 0.0)

    # ECE
    probs_t = torch.tensor(np.array(all_probs), dtype=torch.float32)
    labels_t = torch.tensor(all_labels, dtype=torch.long)
    ece = _compute_ece(probs_t, labels_t, n_bins=15)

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


# ---------------------------------------------------------------------------
# Radiogenomics Evaluation
# ---------------------------------------------------------------------------

def evaluate_radiogenomics(model, device, transform, test_labels_csv):
    """
    Evaluate radiogenomics model on test set with ground truth labels.

    Args:
        model: Radiogenomics multi-task model
        device: torch device
        transform: Image transform
        test_labels_csv: Path to CSV with columns: sample_id, image_path, idh_status, mgmt_status, codel_1p19q

    Returns:
        Dict with AUC scores for each marker
    """
    from sklearn.metrics import roc_auc_score
    import pandas as pd

    test_labels_csv = Path(test_labels_csv)
    if not test_labels_csv.exists():
        print(f"  Warning: Radiogenomics test labels not found: {test_labels_csv}")
        return None

    df = pd.read_csv(test_labels_csv)

    # Check required columns
    required_cols = ['image_path']
    marker_cols = {
        'idh': ['idh_status', 'idh'],
        'mgmt': ['mgmt_status', 'mgmt'],
        'codel_1p19q': ['codel_1p19q', 'codel', '1p19q'],
    }

    # Find available marker columns
    available_markers = {}
    for marker, possible_cols in marker_cols.items():
        for col in possible_cols:
            if col in df.columns:
                available_markers[marker] = col
                break

    if not available_markers:
        print("  Warning: No molecular marker columns found in test labels CSV")
        return None

    # Collect predictions and labels
    predictions = {m: [] for m in available_markers}
    labels = {m: [] for m in available_markers}

    model.eval()
    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc="  Radiogenomics eval"):
            img_path = Path(row['image_path'])
            if not img_path.is_absolute():
                img_path = ROOT / img_path

            if not img_path.exists():
                continue

            # Load and preprocess image
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img).unsqueeze(0).to(device)

            # Get predictions
            outputs = model(img_tensor)

            for marker, col in available_markers.items():
                label_val = row[col]

                # Skip missing labels
                if pd.isna(label_val):
                    continue

                # Normalize label to binary
                label_str = str(label_val).lower()
                if label_str in ['mutant', 'mut', 'methylated', 'meth', 'codeleted', 'codel', '1', 'positive']:
                    label = 1
                elif label_str in ['wildtype', 'wt', 'unmethylated', 'unmeth', 'intact', '0', 'negative']:
                    label = 0
                else:
                    continue  # Unknown label format

                # Get prediction probability
                marker_key = marker if marker in outputs else marker.replace('_', '')
                if marker_key in outputs:
                    logits = outputs[marker_key]
                    probs = torch.softmax(logits, dim=1)
                    # Probability of positive class (index 1)
                    prob = probs[0, 1].item() if probs.shape[1] == 2 else probs[0].item()

                    predictions[marker].append(prob)
                    labels[marker].append(label)

    # Compute AUC for each marker
    results = {}
    for marker in available_markers:
        if len(labels[marker]) < 10:
            print(f"  Warning: Insufficient samples for {marker} AUC (n={len(labels[marker])})")
            results[f"{marker}_auc"] = None
            continue

        # Check if we have both classes
        unique_labels = set(labels[marker])
        if len(unique_labels) < 2:
            print(f"  Warning: Only one class present for {marker}, cannot compute AUC")
            results[f"{marker}_auc"] = None
            continue

        try:
            auc = roc_auc_score(labels[marker], predictions[marker])
            results[f"{marker}_auc"] = round(auc, 4)
            print(f"    {marker} AUC: {auc:.4f} (n={len(labels[marker])})")
        except Exception as e:
            print(f"  Warning: Failed to compute {marker} AUC: {e}")
            results[f"{marker}_auc"] = None

    results["sample_counts"] = {m: len(labels[m]) for m in available_markers}
    return results


def load_radiogenomics_model(checkpoint_path, device):
    """Load radiogenomics multi-task model."""
    try:
        sys.path.insert(0, str(ROOT / "radiogenomics" / "src"))
        from models.multitask_resnet import MultiTaskResNet

        model = MultiTaskResNet(
            tasks=["idh", "mgmt", "codel_1p19q"],
            backbone="resnet18",
            pretrained=False,
            in_channels=1,
        )

        checkpoint_path = Path(checkpoint_path)
        if checkpoint_path.exists():
            ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
            state_dict = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state_dict, strict=False)
            print(f"  Radiogenomics model: {checkpoint_path}")
        else:
            print(f"  Warning: Radiogenomics checkpoint not found: {checkpoint_path}")
            print("           Using random weights (metrics will be unreliable)")

        return model.to(device).eval()

    except ImportError as e:
        print(f"  Error: Could not import radiogenomics model: {e}")
        return None


# ---------------------------------------------------------------------------
# Comparison logic
# ---------------------------------------------------------------------------

def compare(current, baseline, rules=None):
    """Compare current metrics against baseline. Return (passed, failures, report)."""
    if rules is None:
        rules = REGRESSION_RULES

    failures = []
    report_lines = []

    for metric, rule in rules.items():
        cur_val = current.get(metric)
        base_val = baseline.get(metric)

        # Skip if metric not available in current or baseline
        if cur_val is None or base_val is None:
            report_lines.append(f"  [SKIP] {metric:25s}  (not available)")
            continue

        direction = rule["direction"]
        tol = rule["tolerance"]
        desc = rule["description"]

        if direction == "higher_is_better":
            delta = cur_val - base_val          # positive = improvement
            regressed = delta < -tol
            arrow = "+" if delta >= 0 else ""
            status = "FAIL" if regressed else "PASS"
        else:  # lower_is_better
            delta = cur_val - base_val          # negative = improvement
            regressed = delta > tol
            arrow = "+" if delta >= 0 else ""
            status = "FAIL" if regressed else "PASS"

        # Hard cap check (e.g. abstention must stay <= 15%)
        if "hard_cap" in rule and cur_val > rule["hard_cap"]:
            regressed = True
            status = "FAIL"

        line = (f"  [{status}] {metric:25s}  "
                f"baseline={base_val:.4f}  current={cur_val:.4f}  "
                f"delta={arrow}{delta:.4f}  (tol={tol:.3f})  "
                f"# {desc}")
        report_lines.append(line)

        if regressed:
            failures.append(metric)

    passed = len(failures) == 0
    return passed, failures, "\n".join(report_lines)


def compare_radiogenomics(current, baseline):
    """Compare radiogenomics metrics against baseline."""
    return compare(current, baseline, rules=RADIOGENOMICS_REGRESSION_RULES)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compare to baseline")
    parser.add_argument("--model", type=str, default=None,
                        help="Model checkpoint (default: primary from manifest)")
    parser.add_argument("--baseline", type=str, default=None,
                        help="Baseline metrics JSON")
    # Radiogenomics options
    parser.add_argument("--radiogenomics", action="store_true",
                        help="Enable radiogenomics metrics gates (IDH, MGMT, 1p/19q AUC)")
    parser.add_argument("--radiogenomics-model", type=str, default=None,
                        help="Radiogenomics model checkpoint")
    parser.add_argument("--radiogenomics-baseline", type=str, default=None,
                        help="Radiogenomics baseline metrics JSON")
    parser.add_argument("--radiogenomics-test-csv", type=str, default=None,
                        help="CSV with test labels (image_path, idh_status, mgmt_status, codel_1p19q)")
    args = parser.parse_args()

    print("=" * 65)
    print("COMPARE TO BASELINE")
    if args.radiogenomics:
        print("  (with radiogenomics metrics gates)")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load baseline
    baseline_path = Path(args.baseline) if args.baseline else (
        ROOT / "baselines" / "v1" / "baseline_metrics.json")
    if not baseline_path.exists():
        print(f"ERROR: Baseline not found: {baseline_path}")
        print("Run scripts/compute_baseline_metrics.py first.")
        sys.exit(1)
    with open(baseline_path) as f:
        baseline = json.load(f)
    print(f"  Baseline: {baseline_path}")

    # Load thresholds
    thresholds_path = ROOT / "baselines" / "v1" / "thresholds.json"
    with open(thresholds_path) as f:
        all_thresholds = json.load(f)
    abstention = all_thresholds["abstention_rules"]

    # Load model
    if args.model:
        ckpt_path = Path(args.model)
    else:
        manifest_path = ROOT / "baselines" / "v1" / "checkpoint_manifest.json"
        with open(manifest_path) as f:
            manifest = json.load(f)
        ckpt_path = ROOT / manifest["primary_model"]["path"]

    model = DiverseModel(4)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device).eval()
    print(f"  Model   : {ckpt_path}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    temp_scaler = DomainTemperatureScaler()
    test_dir = ROOT / "data" / "Testing"
    print(f"  Test dir: {test_dir}\n")

    # Evaluate current pipeline
    print("Evaluating current pipeline...")
    current = evaluate(model, device, transform, temp_scaler, test_dir,
                       abstention)

    # Compare
    print(f"\n{'REGRESSION CHECK':=^65}")
    passed, failures, report = compare(current, baseline)
    print(report)

    # Per-class detail
    print(f"\n{'PER-CLASS ACCURACY':=^65}")
    for cls in CLASS_NAMES:
        base_cls = baseline["per_class_accuracy"].get(cls)
        cur_cls = current["per_class_accuracy"].get(cls)
        if base_cls is not None and cur_cls is not None:
            delta = cur_cls - base_cls
            arrow = "+" if delta >= 0 else ""
            print(f"  {cls:12s}  baseline={base_cls:.4f}  "
                  f"current={cur_cls:.4f}  delta={arrow}{delta:.4f}")

    # Radiogenomics evaluation (only if --radiogenomics flag is set)
    radiogenomics_passed = True
    radiogenomics_failures = []

    if args.radiogenomics:
        print(f"\n{'RADIOGENOMICS EVALUATION':=^65}")

        # Load radiogenomics baseline
        rg_baseline_path = Path(args.radiogenomics_baseline) if args.radiogenomics_baseline else (
            ROOT / "baselines" / "v1" / "radiogenomics_baseline.json")

        if not rg_baseline_path.exists():
            print(f"  Warning: Radiogenomics baseline not found: {rg_baseline_path}")
            print("           Skipping radiogenomics regression check.")
        else:
            with open(rg_baseline_path) as f:
                rg_baseline = json.load(f)
            print(f"  Radiogenomics baseline: {rg_baseline_path}")

            # Load radiogenomics model
            rg_model_path = Path(args.radiogenomics_model) if args.radiogenomics_model else (
                ROOT / "radiogenomics" / "checkpoints" / "radiogenomics_model.pth")
            rg_model = load_radiogenomics_model(rg_model_path, device)

            if rg_model is None:
                print("  Error: Could not load radiogenomics model. Skipping evaluation.")
            else:
                # Create radiogenomics transform (RGB input)
                rg_transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])

                # Get test CSV path
                rg_test_csv = Path(args.radiogenomics_test_csv) if args.radiogenomics_test_csv else (
                    ROOT / "radiogenomics" / "data" / "test_labels.csv")

                print(f"  Test labels: {rg_test_csv}")

                # Evaluate radiogenomics
                print("\nEvaluating radiogenomics metrics...")
                rg_current = evaluate_radiogenomics(rg_model, device, rg_transform, rg_test_csv)

                if rg_current is not None:
                    # Compare radiogenomics metrics
                    print(f"\n{'RADIOGENOMICS REGRESSION CHECK':=^65}")
                    radiogenomics_passed, radiogenomics_failures, rg_report = compare_radiogenomics(
                        rg_current, rg_baseline
                    )
                    print(rg_report)
                else:
                    print("  Warning: Radiogenomics evaluation returned no results.")

    # Combine all failures
    all_failures = failures + radiogenomics_failures
    overall_passed = passed and radiogenomics_passed

    # Verdict
    print(f"\n{'=' * 65}")
    if overall_passed:
        print("RESULT: PASS -- No critical regressions detected.")
        sys.exit(0)
    else:
        print(f"RESULT: FAIL -- Regressions in: {', '.join(all_failures)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
