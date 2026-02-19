#!/usr/bin/env python3
"""
Data Leakage & Evaluation Contamination Audit
===============================================

Full audit pipeline:

1. Verify train/test are disjoint:
   - Filename ID overlap
   - SHA-256 exact duplicates
   - pHash near-duplicates (Hamming ≤ 8)
   - SSIM > 0.98 confirmation
   - DICOM identifier overlap (if applicable)

2. Detect pipeline contamination:
   - Test samples used in hard-negative training
   - Temperature fitting on evaluation data

3. Re-run evaluation with strict protocol:
   - Fixed random seed
   - No augmentation at eval
   - Strict train/test separation
   - Corrected metrics for baseline vs finetuned

Outputs:
   - baselines/v1/leakage_report.json
   - Exit code 1 if leakage detected (CI fail)

Usage:
    python scripts/audit_data_leakage.py
    python scripts/audit_data_leakage.py --max-hamming 6 --ssim 0.98

Author: AutoScanAI Team
"""

import sys, json, time
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inference_policy import CLASS_NAMES, _softmax, DomainTemperatureScaler
from leakage_audit import (
    run_full_audit,
    check_pipeline_leakage,
    LeakageReport,
)


# ---------------------------------------------------------------------------
# Model (same as other scripts)
# ---------------------------------------------------------------------------

class DiverseModel(nn.Module):
    def __init__(self, num_classes=4, dropout=0.0):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        in_feat = self.backbone.fc.in_features
        if dropout > 0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_feat, num_classes),
            )
        else:
            self.backbone.fc = nn.Linear(in_feat, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


# ---------------------------------------------------------------------------
# Strict evaluation (no augmentation, fixed seed)
# ---------------------------------------------------------------------------

def strict_evaluate(model, data_dir, device, transform, seed=42):
    """Evaluate with strict protocol: fixed seed, no augmentation, deterministic.

    Returns per-class and overall accuracy, plus per-sample results.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model.eval()
    data_dir = Path(data_dir)
    temp_scaler = DomainTemperatureScaler()

    results = []
    per_class = {cn: {"correct": 0, "total": 0} for cn in CLASS_NAMES}

    with torch.no_grad():
        for ci, cn in enumerate(CLASS_NAMES):
            cd = data_dir / cn
            if not cd.exists():
                continue
            for p in sorted(cd.glob("*.jpg")):
                img = np.array(Image.open(p).convert("L"))
                img = cv2.resize(img, (224, 224))
                # Standard preprocessing only — no random augmentation
                img_eq = cv2.equalizeHist(img)

                rgb = np.stack([img_eq] * 3, axis=-1).astype(np.uint8)
                pil = Image.fromarray(rgb)
                tensor = transform(pil).unsqueeze(0).to(device)

                logits = model(tensor).cpu().numpy()[0]
                T = temp_scaler.get_temperature(img_eq)
                probs = _softmax(logits / T)
                pred = int(probs.argmax())
                conf = float(probs.max())

                is_correct = (pred == ci)
                per_class[cn]["total"] += 1
                per_class[cn]["correct"] += int(is_correct)

                results.append({
                    "path": str(p.name),
                    "true_class": ci,
                    "pred": pred,
                    "confidence": conf,
                    "correct": is_correct,
                })

    total = len(results)
    correct = sum(r["correct"] for r in results)
    overall_acc = correct / total if total > 0 else 0.0

    class_acc = {}
    for cn in CLASS_NAMES:
        t = per_class[cn]["total"]
        c = per_class[cn]["correct"]
        class_acc[cn] = c / t if t > 0 else 0.0

    return {
        "overall_accuracy": overall_acc,
        "per_class_accuracy": class_acc,
        "total": total,
        "correct": correct,
        "per_sample": results,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Data Leakage & Evaluation Contamination Audit")
    parser.add_argument("--max-hamming", type=int, default=8,
                        help="Max Hamming distance for pHash near-duplicates")
    parser.add_argument("--ssim", type=float, default=0.98,
                        help="SSIM threshold for near-duplicate confirmation")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for strict evaluation")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dir = ROOT / "data" / "Training"
    test_dir = ROOT / "data" / "Testing"

    print("=" * 70)
    print("DATA LEAKAGE & EVALUATION CONTAMINATION AUDIT")
    print("=" * 70)
    print(f"Train dir    : {train_dir}")
    print(f"Test dir     : {test_dir}")
    print(f"Max Hamming  : {args.max_hamming}")
    print(f"SSIM thresh  : {args.ssim}")
    print(f"Seed         : {args.seed}")
    print()

    # ===================================================================
    # PHASE 1: Data integrity checks
    # ===================================================================
    print("PHASE 1: DATA INTEGRITY CHECKS")
    print("=" * 70)

    t0 = time.time()
    report = run_full_audit(
        train_dir=train_dir,
        test_dir=test_dir,
        class_names=CLASS_NAMES,
        project_root=ROOT,
        max_hamming=args.max_hamming,
        ssim_threshold=args.ssim,
        progress_fn=lambda msg: print(msg),
    )
    audit_time = time.time() - t0
    print(f"\nAudit completed in {audit_time:.1f}s")

    # Summary
    print(f"\n{'PHASE 1 SUMMARY':=^70}")
    print(f"  Train images    : {report.train_count}")
    print(f"  Test images     : {report.test_count}")
    print(f"  Filename overlaps (ID match)  : {len(report.filename_overlaps)}")
    print(f"  SHA-256 exact duplicates      : {len(report.sha256_duplicates)}")
    print(f"  pHash near-duplicates         : {len(report.phash_near_dupes)}")
    print(f"  SSIM-confirmed near-dupes     : {len(report.ssim_near_dupes)}")
    print(f"  DICOM UID overlaps            : {len(report.dicom_overlap)}")
    print(f"  Pipeline leakages             : {len(report.pipeline_leakages)}")

    if report.sha256_duplicates:
        print(f"\n  EXACT DUPLICATES (first 10):")
        for d in report.sha256_duplicates[:10]:
            print(f"    Train: {Path(d.train_path).name}  "
                  f"Test: {Path(d.test_path).name}  "
                  f"Class: {d.train_class}")

    if report.ssim_near_dupes:
        print(f"\n  SSIM NEAR-DUPLICATES (first 10):")
        for d in report.ssim_near_dupes[:10]:
            print(f"    Train: {Path(d.train_path).name}  "
                  f"Test: {Path(d.test_path).name}  "
                  f"SSIM: {d.similarity:.4f}")

    for pl in report.pipeline_leakages:
        print(f"\n  [{pl.severity.upper()}] {pl.script}")
        print(f"    {pl.description}")
        print(f"    Affected: {pl.affected_data}")
        print(f"    Fix: {pl.recommendation}")

    # ===================================================================
    # PHASE 2: Identify contaminated test samples
    # ===================================================================
    print(f"\n{'PHASE 2: CONTAMINATED SAMPLE IDENTIFICATION':=^70}")

    # Collect all test files that appear in any duplicate pair
    contaminated_test_files = set()
    for dup_list in [report.sha256_duplicates, report.ssim_near_dupes]:
        for d in dup_list:
            contaminated_test_files.add(d.test_path)

    print(f"  Test files with train duplicates: {len(contaminated_test_files)}")

    # For the hard-negative pipeline: identify which test files were mined
    # (All test files were candidates, but only low-reliability ones were
    #  added to training. We flag ALL test files as potentially compromised
    #  for the finetuned model.)
    print(f"  Hard-negative pipeline: ALL {report.test_count} test files "
          f"are compromised for the finetuned model")
    print(f"  Temperature scaling: ALL {report.test_count} test files "
          f"are compromised for temperature-calibrated metrics")

    # ===================================================================
    # PHASE 3: Strict re-evaluation
    # ===================================================================
    print(f"\n{'PHASE 3: STRICT RE-EVALUATION':=^70}")
    print(f"  Seed: {args.seed}")
    print(f"  Augmentation: NONE (histEq only)")
    print(f"  Patient grouping: N/A (no patient IDs in JPG dataset)")
    print()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    # Evaluate baseline model (trained on Training only — clean)
    print("  Evaluating BASELINE model (autoscanai_diverse_trained.pth)...")
    ckpt_path = ROOT / "models" / "autoscanai_diverse_trained.pth"
    model_baseline = DiverseModel(4)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model_baseline.load_state_dict(ckpt["model_state_dict"], strict=False)
    model_baseline = model_baseline.to(device)

    baseline_eval = strict_evaluate(
        model_baseline, test_dir, device, transform, seed=args.seed)

    print(f"    Overall accuracy : {baseline_eval['overall_accuracy']:.1%}")
    for cn in CLASS_NAMES:
        print(f"    {cn:15s}  : {baseline_eval['per_class_accuracy'][cn]:.1%}")

    # Evaluate hard-negative finetuned model
    hn_path = ROOT / "models" / "autoscanai_hard_negative_finetuned.pth"
    hn_eval = None
    if hn_path.exists():
        print(f"\n  Evaluating HARD-NEGATIVE FINETUNED model...")
        print(f"  *** WARNING: This model was trained on test data (CONTAMINATED) ***")
        model_hn = DiverseModel(4, dropout=0.3)
        hn_ckpt = torch.load(str(hn_path), map_location="cpu", weights_only=False)
        model_hn.load_state_dict(hn_ckpt["model_state_dict"], strict=False)
        model_hn = model_hn.to(device)

        hn_eval = strict_evaluate(
            model_hn, test_dir, device, transform, seed=args.seed)

        print(f"    Overall accuracy : {hn_eval['overall_accuracy']:.1%} "
              f"(INVALID — trained on test data)")
        for cn in CLASS_NAMES:
            print(f"    {cn:15s}  : "
                  f"{hn_eval['per_class_accuracy'][cn]:.1%}")

    # Evaluate CAM-regularized model (trained on Training only — clean)
    cam_path = ROOT / "models" / "autoscanai_cam_regularized.pth"
    cam_eval = None
    if cam_path.exists():
        print(f"\n  Evaluating CAM-REGULARIZED model (clean — trained on Training)...")
        model_cam = DiverseModel(4)
        cam_ckpt = torch.load(str(cam_path), map_location="cpu", weights_only=False)
        model_cam.load_state_dict(cam_ckpt["model_state_dict"], strict=False)
        model_cam = model_cam.to(device)

        cam_eval = strict_evaluate(
            model_cam, test_dir, device, transform, seed=args.seed)

        print(f"    Overall accuracy : {cam_eval['overall_accuracy']:.1%}")
        for cn in CLASS_NAMES:
            print(f"    {cn:15s}  : {cam_eval['per_class_accuracy'][cn]:.1%}")

    # ===================================================================
    # PHASE 4: Corrected metrics comparison
    # ===================================================================
    print(f"\n{'PHASE 4: CORRECTED METRICS':=^70}")
    print(f"\n  VALID models (trained only on Training data):")
    print(f"  {'Model':30s} {'Accuracy':>10s} {'Status':>10s}")
    print(f"  {'-' * 55}")
    print(f"  {'Baseline (diverse_trained)':30s} "
          f"{baseline_eval['overall_accuracy']:10.1%} {'CLEAN':>10s}")
    if cam_eval:
        print(f"  {'CAM-Regularized':30s} "
              f"{cam_eval['overall_accuracy']:10.1%} {'CLEAN':>10s}")

    print(f"\n  INVALIDATED models (trained/calibrated on test data):")
    print(f"  {'Model':30s} {'Reported Acc':>12s} {'Status':>12s}")
    print(f"  {'-' * 60}")
    if hn_eval:
        print(f"  {'Hard-Neg Finetuned':30s} "
              f"{hn_eval['overall_accuracy']:12.1%} {'CONTAMINATED':>12s}")
    print(f"  {'Classwise Temperature':30s} "
          f"{'(ECE invalid)':>12s} {'CONTAMINATED':>12s}")

    # ===================================================================
    # PHASE 5: Save report
    # ===================================================================
    print(f"\n{'PHASE 5: SAVE REPORT':=^70}")

    # Build full report
    full_report = report.to_dict()
    full_report["strict_evaluation"] = {
        "seed": args.seed,
        "augmentation": "histEq_only",
        "baseline": {
            "model": "autoscanai_diverse_trained.pth",
            "status": "clean",
            "overall_accuracy": baseline_eval["overall_accuracy"],
            "per_class_accuracy": baseline_eval["per_class_accuracy"],
        },
    }

    if cam_eval:
        full_report["strict_evaluation"]["cam_regularized"] = {
            "model": "autoscanai_cam_regularized.pth",
            "status": "clean",
            "overall_accuracy": cam_eval["overall_accuracy"],
            "per_class_accuracy": cam_eval["per_class_accuracy"],
        }

    if hn_eval:
        full_report["strict_evaluation"]["hard_negative_finetuned"] = {
            "model": "autoscanai_hard_negative_finetuned.pth",
            "status": "CONTAMINATED",
            "contamination_type": "test_data_in_training",
            "overall_accuracy": hn_eval["overall_accuracy"],
            "per_class_accuracy": hn_eval["per_class_accuracy"],
            "note": "INVALID — model trained on test data via hard-negative mining",
        }

    full_report["strict_evaluation"]["classwise_temperature"] = {
        "status": "CONTAMINATED",
        "contamination_type": "test_data_in_calibration",
        "note": "INVALID — temperatures fitted on test set logits",
    }

    # Corrected comparison (only valid models)
    full_report["corrected_metrics"] = {
        "baseline_accuracy": baseline_eval["overall_accuracy"],
        "baseline_per_class": baseline_eval["per_class_accuracy"],
    }
    if cam_eval:
        full_report["corrected_metrics"]["cam_regularized_accuracy"] = cam_eval["overall_accuracy"]
        full_report["corrected_metrics"]["cam_regularized_per_class"] = cam_eval["per_class_accuracy"]

    # Duplicate list
    all_dupes = []
    for d in (report.sha256_duplicates + report.ssim_near_dupes):
        all_dupes.append({
            "train": Path(d.train_path).name,
            "test": Path(d.test_path).name,
            "type": d.match_type,
            "similarity": d.similarity,
        })
    full_report["duplicate_list"] = all_dupes

    # CI status
    full_report["ci_status"] = {
        "should_fail": report.ci_should_fail,
        "reasons": [],
    }
    if report.sha256_duplicates:
        full_report["ci_status"]["reasons"].append(
            f"{len(report.sha256_duplicates)} exact duplicates between train/test")
    if report.ssim_near_dupes:
        full_report["ci_status"]["reasons"].append(
            f"{len(report.ssim_near_dupes)} SSIM near-duplicates between train/test")
    for pl in report.pipeline_leakages:
        if pl.severity == "critical":
            full_report["ci_status"]["reasons"].append(
                f"Pipeline leakage in {pl.script}")

    # Save
    report_path = ROOT / "baselines" / "v1" / "leakage_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"  Report: {report_path}")

    # ===================================================================
    # FINAL VERDICT
    # ===================================================================
    print(f"\n{'FINAL VERDICT':=^70}")

    if report.ci_should_fail:
        print("\n  STATUS: FAIL")
        print("  Leakage detected. CI should fail.")
        for reason in full_report["ci_status"]["reasons"]:
            print(f"    - {reason}")
        print()
        print("  REQUIRED ACTIONS:")
        print("  1. Create proper val split from Training data")
        print("  2. Mine hard negatives from val split (not test)")
        print("  3. Fit temperature scaling on val split (not test)")
        print("  4. Re-train and re-evaluate with strict split")
        if report.sha256_duplicates or report.ssim_near_dupes:
            print("  5. Remove duplicate images between train/test")
    else:
        print("\n  STATUS: PASS")
        print("  No data leakage detected.")

    print("\n" + "=" * 70)
    print("AUDIT COMPLETE")
    print("=" * 70)

    # Exit with appropriate code
    sys.exit(1 if report.ci_should_fail else 0)


if __name__ == "__main__":
    main()
