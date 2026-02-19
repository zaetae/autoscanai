#!/usr/bin/env python3
"""
Data Leakage & Evaluation Contamination Audit
===============================================

Checks for contamination between train/test splits:
  1. Filename overlap  — same base filename in both splits
  2. Exact duplicates  — SHA-256 hash match
  3. Near-duplicates   — perceptual hash (pHash, Hamming distance ≤ 8)
                       — structural similarity (SSIM > 0.98)
  4. DICOM identifiers — StudyInstanceUID / SeriesInstanceUID overlap
  5. Pipeline leakage  — test samples used in training pipelines

Returns structured report with all findings.

Usage:
    from leakage_audit import run_full_audit
    report = run_full_audit(train_dir, test_dir)

Author: AutoScanAI Team
"""

import hashlib
import warnings
from pathlib import Path
from typing import Dict, Any, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np
import cv2
from PIL import Image


# =============================================================================
# Hash Utilities
# =============================================================================

def file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def image_phash(path: Path, hash_size: int = 16) -> int:
    """Compute perceptual hash (pHash) of an image.

    Uses DCT-based hashing:
      1. Resize to (hash_size, hash_size)
      2. Convert to grayscale
      3. Compute DCT
      4. Keep top-left low-frequency coefficients
      5. Threshold at median to get binary hash

    Args:
        path: Path to image file.
        hash_size: Size of hash (bits = hash_size^2).

    Returns:
        Integer hash value.
    """
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0
    img = cv2.resize(img, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32)

    dct = cv2.dct(img)
    # Use top-left 8x8 block of DCT coefficients
    dct_low = dct[:8, :8]
    median = np.median(dct_low)
    bits = (dct_low > median).flatten()

    hash_val = 0
    for bit in bits:
        hash_val = (hash_val << 1) | int(bit)
    return hash_val


def hamming_distance(h1: int, h2: int) -> int:
    """Hamming distance between two integer hashes."""
    return bin(h1 ^ h2).count("1")


def compute_ssim(path1: Path, path2: Path, target_size: int = 224) -> float:
    """Compute Structural Similarity Index (SSIM) between two images.

    Uses luminance-only SSIM with simplified formula for speed.
    """
    img1 = cv2.imread(str(path1), cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(str(path2), cv2.IMREAD_GRAYSCALE)
    if img1 is None or img2 is None:
        return 0.0

    img1 = cv2.resize(img1, (target_size, target_size)).astype(np.float64)
    img2 = cv2.resize(img2, (target_size, target_size)).astype(np.float64)

    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1 ** 2, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 ** 2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return float(ssim_map.mean())


# =============================================================================
# File Collection
# =============================================================================

def collect_image_paths(
    data_dir: Path,
    class_names: List[str],
    extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png"),
) -> Dict[str, List[Path]]:
    """Collect image paths organized by class.

    Args:
        data_dir: Root directory containing class subdirectories.
        class_names: List of class folder names.
        extensions: File extensions to include.

    Returns:
        Dict mapping class_name → list of Path objects.
    """
    result = {}
    for cn in class_names:
        cd = data_dir / cn
        if not cd.exists():
            result[cn] = []
            continue
        files = sorted(
            p for p in cd.iterdir()
            if p.suffix.lower() in extensions
        )
        result[cn] = files
    return result


def extract_numeric_id(filename: str) -> Optional[str]:
    """Extract numeric ID from filename like Tr-gl_1234.jpg → '1234'."""
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) >= 2:
        return parts[-1]
    return None


# =============================================================================
# Audit Checks
# =============================================================================

@dataclass
class DuplicatePair:
    """A pair of files that are duplicates or near-duplicates."""
    train_path: str
    test_path: str
    train_class: str
    test_class: str
    match_type: str   # "filename", "sha256", "phash", "ssim"
    similarity: float  # 1.0 for exact, Hamming distance for phash, SSIM value
    details: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "train_path": self.train_path,
            "test_path": self.test_path,
            "train_class": self.train_class,
            "test_class": self.test_class,
            "match_type": self.match_type,
            "similarity": self.similarity,
            "details": self.details,
        }


@dataclass
class PipelineLeakage:
    """A detected pipeline leakage issue."""
    script: str
    severity: str  # "critical", "warning"
    description: str
    affected_data: str
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "script": self.script,
            "severity": self.severity,
            "description": self.description,
            "affected_data": self.affected_data,
            "recommendation": self.recommendation,
        }


@dataclass
class LeakageReport:
    """Complete leakage audit report."""
    train_dir: str
    test_dir: str
    train_count: int = 0
    test_count: int = 0

    # Duplicate findings
    filename_overlaps: List[DuplicatePair] = field(default_factory=list)
    sha256_duplicates: List[DuplicatePair] = field(default_factory=list)
    phash_near_dupes: List[DuplicatePair] = field(default_factory=list)
    ssim_near_dupes: List[DuplicatePair] = field(default_factory=list)

    # Pipeline issues
    pipeline_leakages: List[PipelineLeakage] = field(default_factory=list)

    # DICOM
    dicom_overlap: List[Dict[str, str]] = field(default_factory=list)

    # Summary
    leakage_detected: bool = False
    ci_should_fail: bool = False

    def total_duplicates(self) -> int:
        """Total unique duplicate pairs across all checks."""
        seen = set()
        count = 0
        for dup in (self.filename_overlaps + self.sha256_duplicates +
                     self.phash_near_dupes + self.ssim_near_dupes):
            key = (dup.train_path, dup.test_path)
            if key not in seen:
                seen.add(key)
                count += 1
        return count

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": {
                "train_dir": self.train_dir,
                "test_dir": self.test_dir,
                "train_count": self.train_count,
                "test_count": self.test_count,
                "leakage_detected": self.leakage_detected,
                "ci_should_fail": self.ci_should_fail,
                "total_duplicate_pairs": self.total_duplicates(),
            },
            "filename_overlaps": [d.to_dict() for d in self.filename_overlaps],
            "sha256_duplicates": [d.to_dict() for d in self.sha256_duplicates],
            "phash_near_duplicates": [d.to_dict() for d in self.phash_near_dupes],
            "ssim_near_duplicates": [d.to_dict() for d in self.ssim_near_dupes],
            "pipeline_leakages": [p.to_dict() for p in self.pipeline_leakages],
            "dicom_overlap": self.dicom_overlap,
        }


# =============================================================================
# Check 1: Filename Overlap
# =============================================================================

def check_filename_overlap(
    train_files: Dict[str, List[Path]],
    test_files: Dict[str, List[Path]],
) -> List[DuplicatePair]:
    """Check for numeric ID overlap between train and test filenames.

    Even though train files use 'Tr-' prefix and test files use 'Te-',
    matching numeric IDs could indicate the same underlying image.
    """
    duplicates = []

    for cn_train, paths_train in train_files.items():
        train_ids = {}
        for p in paths_train:
            nid = extract_numeric_id(p.name)
            if nid is not None:
                train_ids[nid] = p

        for cn_test, paths_test in test_files.items():
            if cn_train != cn_test:
                continue
            for p_test in paths_test:
                nid = extract_numeric_id(p_test.name)
                if nid is not None and nid in train_ids:
                    duplicates.append(DuplicatePair(
                        train_path=str(train_ids[nid]),
                        test_path=str(p_test),
                        train_class=cn_train,
                        test_class=cn_test,
                        match_type="filename_id",
                        similarity=1.0,
                        details=f"Shared numeric ID: {nid}",
                    ))

    return duplicates


# =============================================================================
# Check 2: SHA-256 Exact Duplicate
# =============================================================================

def check_sha256_duplicates(
    train_files: Dict[str, List[Path]],
    test_files: Dict[str, List[Path]],
    progress_fn=None,
) -> List[DuplicatePair]:
    """Check for exact file duplicates via SHA-256 hash."""
    # Build hash → path map for training set
    train_hashes = {}  # hash → (path, class)
    total = sum(len(v) for v in train_files.values())
    done = 0
    for cn, paths in train_files.items():
        for p in paths:
            h = file_sha256(p)
            train_hashes[h] = (p, cn)
            done += 1
            if progress_fn and done % 500 == 0:
                progress_fn(f"  SHA-256 train: {done}/{total}")

    # Check test set against training hashes
    duplicates = []
    total_test = sum(len(v) for v in test_files.values())
    done = 0
    for cn, paths in test_files.items():
        for p in paths:
            h = file_sha256(p)
            if h in train_hashes:
                tr_path, tr_class = train_hashes[h]
                duplicates.append(DuplicatePair(
                    train_path=str(tr_path),
                    test_path=str(p),
                    train_class=tr_class,
                    test_class=cn,
                    match_type="sha256",
                    similarity=1.0,
                    details=f"Exact hash match: {h[:16]}...",
                ))
            done += 1
            if progress_fn and done % 500 == 0:
                progress_fn(f"  SHA-256 test: {done}/{total_test}")

    return duplicates


# =============================================================================
# Check 3: Perceptual Hash (pHash) Near-Duplicates
# =============================================================================

def check_phash_near_duplicates(
    train_files: Dict[str, List[Path]],
    test_files: Dict[str, List[Path]],
    max_hamming: int = 8,
    progress_fn=None,
) -> List[DuplicatePair]:
    """Check for near-duplicates using perceptual hashing.

    pHash is robust to resizing, minor color changes, and light compression.
    Hamming distance ≤ 8 (out of 64 bits) indicates near-duplicate.
    """
    # Compute pHash for all training images
    train_phashes = []  # (hash, path, class)
    total = sum(len(v) for v in train_files.values())
    done = 0
    for cn, paths in train_files.items():
        for p in paths:
            h = image_phash(p)
            train_phashes.append((h, p, cn))
            done += 1
            if progress_fn and done % 500 == 0:
                progress_fn(f"  pHash train: {done}/{total}")

    # Check each test image against all training pHashes
    duplicates = []
    total_test = sum(len(v) for v in test_files.values())
    done = 0
    for cn_test, paths_test in test_files.items():
        for p_test in paths_test:
            h_test = image_phash(p_test)
            for h_train, p_train, cn_train in train_phashes:
                dist = hamming_distance(h_test, h_train)
                if dist <= max_hamming:
                    duplicates.append(DuplicatePair(
                        train_path=str(p_train),
                        test_path=str(p_test),
                        train_class=cn_train,
                        test_class=cn_test,
                        match_type="phash",
                        similarity=1.0 - dist / 64.0,
                        details=f"Hamming distance: {dist}/64",
                    ))
            done += 1
            if progress_fn and done % 200 == 0:
                progress_fn(f"  pHash test: {done}/{total_test}")

    return duplicates


# =============================================================================
# Check 4: SSIM Near-Duplicates (on pHash candidates only)
# =============================================================================

def check_ssim_near_duplicates(
    phash_candidates: List[DuplicatePair],
    ssim_threshold: float = 0.98,
    progress_fn=None,
) -> List[DuplicatePair]:
    """Refine pHash candidates with SSIM verification.

    Only runs SSIM on pairs already flagged by pHash to keep it fast.
    """
    duplicates = []
    total = len(phash_candidates)
    for i, pair in enumerate(phash_candidates):
        ssim = compute_ssim(Path(pair.train_path), Path(pair.test_path))
        if ssim > ssim_threshold:
            duplicates.append(DuplicatePair(
                train_path=pair.train_path,
                test_path=pair.test_path,
                train_class=pair.train_class,
                test_class=pair.test_class,
                match_type="ssim",
                similarity=ssim,
                details=f"SSIM={ssim:.4f} (threshold={ssim_threshold})",
            ))
        if progress_fn and (i + 1) % 100 == 0:
            progress_fn(f"  SSIM: {i + 1}/{total}")

    return duplicates


# =============================================================================
# Check 5: Pipeline Contamination
# =============================================================================

def check_pipeline_leakage(project_root: Path) -> List[PipelineLeakage]:
    """Static analysis of training scripts for data leakage patterns."""
    leakages = []

    # Check 1: hard_negative_finetuning.py
    hn_script = project_root / "scripts" / "hard_negative_finetuning.py"
    if hn_script.exists():
        content = hn_script.read_text()
        # Check if test_dir is used for mining AND evaluation
        mines_from_test = ("mine_hard_negatives" in content and
                           'data" / "Testing"' in content.replace("'", '"'))
        trains_on_mined = ("HardNegativeDataset" in content and
                           "hard_negatives" in content)
        evals_on_same = ("evaluate_accuracy" in content and
                         "test_dir" in content)

        if mines_from_test and trains_on_mined and evals_on_same:
            leakages.append(PipelineLeakage(
                script="scripts/hard_negative_finetuning.py",
                severity="critical",
                description=(
                    "Hard negatives are mined from the TEST set, added to "
                    "training data (5x oversampled), then the finetuned model "
                    "is evaluated on the SAME test set. Test images are "
                    "directly memorized during training."
                ),
                affected_data="data/Testing/* → training → evaluation on data/Testing/*",
                recommendation=(
                    "Mine hard negatives from a VALIDATION split (held-out "
                    "from training). Evaluate on a completely separate test "
                    "set that was never seen during mining or training."
                ),
            ))

    # Check 2: classwise_temperature.py
    ct_script = project_root / "scripts" / "classwise_temperature.py"
    if ct_script.exists():
        content = ct_script.read_text()
        fits_on_test = (".fit(" in content and
                        'data" / "Testing"' in content.replace("'", '"'))
        evals_on_same = ("compute_ece" in content and
                         "raw_logits" in content)

        if fits_on_test and evals_on_same:
            leakages.append(PipelineLeakage(
                script="scripts/classwise_temperature.py",
                severity="critical",
                description=(
                    "Class-wise temperature parameters are fitted (LBFGS "
                    "optimization of NLL) directly on TEST set logits and "
                    "labels. Calibration metrics (ECE) are then computed on "
                    "the SAME data. This is circular evaluation."
                ),
                affected_data="data/Testing/* → temperature fitting → ECE evaluation",
                recommendation=(
                    "Fit temperatures on a VALIDATION split. Evaluate ECE "
                    "on a held-out test set."
                ),
            ))

    return leakages


# =============================================================================
# Check 6: DICOM Identifier Overlap
# =============================================================================

def check_dicom_overlap(
    train_dir: Path,
    test_dir: Path,
) -> List[Dict[str, str]]:
    """Check for DICOM identifier overlap.

    Looks for .dcm files and extracts StudyInstanceUID / SeriesInstanceUID.
    Returns empty list if no DICOM files found.
    """
    try:
        import pydicom
    except ImportError:
        return []

    def collect_uids(directory: Path) -> Dict[str, Set[str]]:
        uids = {"study": set(), "series": set()}
        for dcm in directory.rglob("*.dcm"):
            try:
                ds = pydicom.dcmread(str(dcm), stop_before_pixels=True)
                if hasattr(ds, "StudyInstanceUID"):
                    uids["study"].add(str(ds.StudyInstanceUID))
                if hasattr(ds, "SeriesInstanceUID"):
                    uids["series"].add(str(ds.SeriesInstanceUID))
            except Exception:
                continue
        return uids

    train_uids = collect_uids(train_dir)
    test_uids = collect_uids(test_dir)

    overlaps = []
    for uid_type in ["study", "series"]:
        shared = train_uids[uid_type] & test_uids[uid_type]
        for uid in shared:
            overlaps.append({
                "uid_type": uid_type,
                "uid_value": uid,
            })

    return overlaps


# =============================================================================
# Full Audit
# =============================================================================

def run_full_audit(
    train_dir: Path,
    test_dir: Path,
    class_names: List[str],
    project_root: Optional[Path] = None,
    max_hamming: int = 8,
    ssim_threshold: float = 0.98,
    progress_fn=None,
) -> LeakageReport:
    """Run complete leakage audit.

    Args:
        train_dir: Training data directory.
        test_dir: Testing data directory.
        class_names: List of class names (subdirectories).
        project_root: Project root for pipeline analysis.
        max_hamming: Max Hamming distance for pHash near-duplicates.
        ssim_threshold: SSIM threshold for near-duplicate confirmation.
        progress_fn: Optional callback for progress reporting.

    Returns:
        LeakageReport with all findings.
    """
    def log(msg):
        if progress_fn:
            progress_fn(msg)

    report = LeakageReport(
        train_dir=str(train_dir),
        test_dir=str(test_dir),
    )

    # Collect files
    log("Collecting image files...")
    train_files = collect_image_paths(train_dir, class_names)
    test_files = collect_image_paths(test_dir, class_names)
    report.train_count = sum(len(v) for v in train_files.values())
    report.test_count = sum(len(v) for v in test_files.values())
    log(f"  Train: {report.train_count}, Test: {report.test_count}")

    # Check 1: Filename overlap
    log("\nCheck 1: Filename overlap...")
    report.filename_overlaps = check_filename_overlap(train_files, test_files)
    log(f"  Found {len(report.filename_overlaps)} filename ID overlaps")

    # Check 2: SHA-256 exact duplicates
    log("\nCheck 2: SHA-256 exact duplicates...")
    report.sha256_duplicates = check_sha256_duplicates(
        train_files, test_files, progress_fn=log)
    log(f"  Found {len(report.sha256_duplicates)} exact duplicates")

    # Check 3: pHash near-duplicates
    log("\nCheck 3: pHash near-duplicates (Hamming ≤ {})...".format(max_hamming))
    report.phash_near_dupes = check_phash_near_duplicates(
        train_files, test_files, max_hamming=max_hamming, progress_fn=log)
    log(f"  Found {len(report.phash_near_dupes)} pHash near-duplicates")

    # Check 4: SSIM confirmation on pHash candidates
    if report.phash_near_dupes:
        log(f"\nCheck 4: SSIM verification on {len(report.phash_near_dupes)} candidates...")
        report.ssim_near_dupes = check_ssim_near_duplicates(
            report.phash_near_dupes, ssim_threshold=ssim_threshold,
            progress_fn=log)
        log(f"  Confirmed {len(report.ssim_near_dupes)} SSIM near-duplicates "
            f"(>{ssim_threshold})")
    else:
        log("\nCheck 4: SSIM — skipped (no pHash candidates)")

    # Check 5: Pipeline contamination
    if project_root is not None:
        log("\nCheck 5: Pipeline contamination...")
        report.pipeline_leakages = check_pipeline_leakage(project_root)
        for pl in report.pipeline_leakages:
            log(f"  [{pl.severity.upper()}] {pl.script}: {pl.description[:80]}...")

    # Check 6: DICOM overlap
    log("\nCheck 6: DICOM identifier overlap...")
    report.dicom_overlap = check_dicom_overlap(train_dir, test_dir)
    if report.dicom_overlap:
        log(f"  Found {len(report.dicom_overlap)} DICOM UID overlaps")
    else:
        log("  No DICOM files found (dataset is JPG-only)")

    # Determine overall status
    report.leakage_detected = (
        len(report.sha256_duplicates) > 0 or
        len(report.ssim_near_dupes) > 0 or
        len(report.pipeline_leakages) > 0 or
        len(report.dicom_overlap) > 0
    )

    report.ci_should_fail = (
        len(report.sha256_duplicates) > 0 or
        len(report.ssim_near_dupes) > 0 or
        any(pl.severity == "critical" for pl in report.pipeline_leakages)
    )

    return report
