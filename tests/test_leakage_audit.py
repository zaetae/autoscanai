#!/usr/bin/env python3
"""
Tests for Data Leakage Audit Module
======================================

Tests:
  - file_sha256
  - image_phash / hamming_distance
  - compute_ssim
  - extract_numeric_id
  - check_filename_overlap
  - check_sha256_duplicates
  - check_phash_near_duplicates
  - check_pipeline_leakage
  - LeakageReport
  - run_full_audit (integration)

Run with:
    pytest tests/test_leakage_audit.py -v

Author: AutoScanAI Team
"""

import sys, shutil
from pathlib import Path
import numpy as np
import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from leakage_audit import (
    file_sha256,
    image_phash,
    hamming_distance,
    compute_ssim,
    extract_numeric_id,
    collect_image_paths,
    check_filename_overlap,
    check_sha256_duplicates,
    check_phash_near_duplicates,
    check_ssim_near_duplicates,
    check_pipeline_leakage,
    DuplicatePair,
    PipelineLeakage,
    LeakageReport,
    run_full_audit,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def tmp_data(tmp_path):
    """Create a temporary train/test directory structure with test images."""
    train_dir = tmp_path / "Training"
    test_dir = tmp_path / "Testing"

    for split_dir in [train_dir, test_dir]:
        for cn in ["glioma", "notumor"]:
            (split_dir / cn).mkdir(parents=True)

    # Create distinct training images
    for i in range(5):
        img = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        cv2.imwrite(str(train_dir / "glioma" / f"Tr-gl_{i:04d}.jpg"), img)
        img2 = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        cv2.imwrite(str(train_dir / "notumor" / f"Tr-no_{i:04d}.jpg"), img2)

    # Create distinct test images
    for i in range(3):
        img = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        cv2.imwrite(str(test_dir / "glioma" / f"Te-gl_{i + 100:04d}.jpg"), img)
        img2 = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        cv2.imwrite(str(test_dir / "notumor" / f"Te-no_{i + 100:04d}.jpg"), img2)

    return train_dir, test_dir


@pytest.fixture
def tmp_data_with_dupe(tmp_path):
    """Train/test with an EXACT duplicate and a filename ID overlap."""
    train_dir = tmp_path / "Training"
    test_dir = tmp_path / "Testing"
    for split_dir in [train_dir, test_dir]:
        (split_dir / "glioma").mkdir(parents=True)

    # Create a training image
    img = np.full((64, 64), 128, dtype=np.uint8)
    train_path = train_dir / "glioma" / "Tr-gl_0001.jpg"
    cv2.imwrite(str(train_path), img)

    # Copy EXACT same file to test set (SHA-256 match)
    test_path = test_dir / "glioma" / "Te-gl_0999.jpg"
    shutil.copy2(str(train_path), str(test_path))

    # Also create a filename ID overlap (different content)
    img2 = np.full((64, 64), 200, dtype=np.uint8)
    cv2.imwrite(str(test_dir / "glioma" / "Te-gl_0001.jpg"), img2)

    # Distinct train image
    img3 = np.full((64, 64), 50, dtype=np.uint8)
    cv2.imwrite(str(train_dir / "glioma" / "Tr-gl_0002.jpg"), img3)

    return train_dir, test_dir


# =============================================================================
# Tests: Utility functions
# =============================================================================

class TestSha256:
    def test_deterministic(self, tmp_path):
        f = tmp_path / "test.bin"
        f.write_bytes(b"hello world")
        h1 = file_sha256(f)
        h2 = file_sha256(f)
        assert h1 == h2

    def test_different_content(self, tmp_path):
        f1 = tmp_path / "a.bin"
        f2 = tmp_path / "b.bin"
        f1.write_bytes(b"hello")
        f2.write_bytes(b"world")
        assert file_sha256(f1) != file_sha256(f2)

    def test_same_content(self, tmp_path):
        f1 = tmp_path / "a.bin"
        f2 = tmp_path / "b.bin"
        f1.write_bytes(b"identical")
        f2.write_bytes(b"identical")
        assert file_sha256(f1) == file_sha256(f2)


class TestPHash:
    def test_identical_images(self, tmp_path):
        img = np.full((64, 64), 128, dtype=np.uint8)
        p1 = tmp_path / "a.jpg"
        p2 = tmp_path / "b.jpg"
        cv2.imwrite(str(p1), img)
        cv2.imwrite(str(p2), img)
        h1 = image_phash(p1)
        h2 = image_phash(p2)
        assert hamming_distance(h1, h2) == 0

    def test_different_images(self, tmp_path):
        p1 = tmp_path / "a.jpg"
        p2 = tmp_path / "b.jpg"
        # Use structured content so DCT produces distinct coefficients
        np.random.seed(42)
        cv2.imwrite(str(p1), np.random.randint(0, 255, (64, 64), dtype=np.uint8))
        np.random.seed(99)
        cv2.imwrite(str(p2), np.random.randint(0, 255, (64, 64), dtype=np.uint8))
        h1 = image_phash(p1)
        h2 = image_phash(p2)
        assert hamming_distance(h1, h2) > 4  # distinct random images

    def test_hamming_same(self):
        assert hamming_distance(0, 0) == 0

    def test_hamming_all_different(self):
        assert hamming_distance(0, 0xFF) == 8


class TestSSIM:
    def test_identical(self, tmp_path):
        img = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        p1 = tmp_path / "a.jpg"
        p2 = tmp_path / "b.jpg"
        cv2.imwrite(str(p1), img)
        cv2.imwrite(str(p2), img)
        ssim = compute_ssim(p1, p2, target_size=64)
        assert ssim > 0.95

    def test_different(self, tmp_path):
        p1 = tmp_path / "a.jpg"
        p2 = tmp_path / "b.jpg"
        cv2.imwrite(str(p1), np.zeros((64, 64), dtype=np.uint8))
        cv2.imwrite(str(p2), np.full((64, 64), 255, dtype=np.uint8))
        ssim = compute_ssim(p1, p2, target_size=64)
        assert ssim < 0.5


class TestExtractNumericId:
    def test_training_format(self):
        assert extract_numeric_id("Tr-gl_1234.jpg") == "1234"

    def test_testing_format(self):
        assert extract_numeric_id("Te-me_0456.jpg") == "0456"

    def test_no_underscore(self):
        assert extract_numeric_id("nounderscore.jpg") is None


# =============================================================================
# Tests: Check functions
# =============================================================================

class TestCheckFilenameOverlap:
    def test_no_overlap(self, tmp_data):
        train_dir, test_dir = tmp_data
        train_files = collect_image_paths(train_dir, ["glioma", "notumor"])
        test_files = collect_image_paths(test_dir, ["glioma", "notumor"])
        overlaps = check_filename_overlap(train_files, test_files)
        assert len(overlaps) == 0

    def test_with_overlap(self, tmp_data_with_dupe):
        train_dir, test_dir = tmp_data_with_dupe
        train_files = collect_image_paths(train_dir, ["glioma"])
        test_files = collect_image_paths(test_dir, ["glioma"])
        overlaps = check_filename_overlap(train_files, test_files)
        assert len(overlaps) == 1
        assert overlaps[0].details == "Shared numeric ID: 0001"


class TestCheckSha256:
    def test_no_dupes(self, tmp_data):
        train_dir, test_dir = tmp_data
        train_files = collect_image_paths(train_dir, ["glioma", "notumor"])
        test_files = collect_image_paths(test_dir, ["glioma", "notumor"])
        dupes = check_sha256_duplicates(train_files, test_files)
        assert len(dupes) == 0

    def test_detects_exact_dupe(self, tmp_data_with_dupe):
        train_dir, test_dir = tmp_data_with_dupe
        train_files = collect_image_paths(train_dir, ["glioma"])
        test_files = collect_image_paths(test_dir, ["glioma"])
        dupes = check_sha256_duplicates(train_files, test_files)
        assert len(dupes) == 1
        assert dupes[0].match_type == "sha256"


class TestCheckPhash:
    def test_detects_near_dupe(self, tmp_data_with_dupe):
        train_dir, test_dir = tmp_data_with_dupe
        train_files = collect_image_paths(train_dir, ["glioma"])
        test_files = collect_image_paths(test_dir, ["glioma"])
        dupes = check_phash_near_duplicates(train_files, test_files, max_hamming=8)
        # The exact copy should be detected
        assert any(d.match_type == "phash" for d in dupes)


class TestPipelineLeakage:
    def test_detects_hard_negative_leakage(self):
        leakages = check_pipeline_leakage(ROOT)
        scripts = [pl.script for pl in leakages]
        assert "scripts/hard_negative_finetuning.py" in scripts

    def test_detects_temperature_leakage(self):
        leakages = check_pipeline_leakage(ROOT)
        scripts = [pl.script for pl in leakages]
        assert "scripts/classwise_temperature.py" in scripts

    def test_both_are_critical(self):
        leakages = check_pipeline_leakage(ROOT)
        assert all(pl.severity == "critical" for pl in leakages)


# =============================================================================
# Tests: LeakageReport
# =============================================================================

class TestLeakageReport:
    def test_empty_report(self):
        r = LeakageReport(train_dir="a", test_dir="b")
        assert r.total_duplicates() == 0
        assert r.leakage_detected is False
        assert r.ci_should_fail is False

    def test_with_pipeline_leakage(self):
        r = LeakageReport(train_dir="a", test_dir="b")
        r.pipeline_leakages = [PipelineLeakage(
            "test.py", "critical", "test", "test", "fix it")]
        r.leakage_detected = True
        r.ci_should_fail = True
        d = r.to_dict()
        assert d["summary"]["leakage_detected"] is True
        assert d["summary"]["ci_should_fail"] is True

    def test_to_dict_structure(self):
        r = LeakageReport(train_dir="a", test_dir="b",
                           train_count=100, test_count=50)
        d = r.to_dict()
        assert "summary" in d
        assert "filename_overlaps" in d
        assert "sha256_duplicates" in d
        assert "pipeline_leakages" in d
        assert d["summary"]["train_count"] == 100


# =============================================================================
# Integration test
# =============================================================================

class TestRunFullAudit:
    def test_clean_data(self, tmp_data):
        train_dir, test_dir = tmp_data
        report = run_full_audit(
            train_dir, test_dir,
            class_names=["glioma", "notumor"],
        )
        assert report.train_count == 10
        assert report.test_count == 6
        assert len(report.sha256_duplicates) == 0

    def test_contaminated_data(self, tmp_data_with_dupe):
        train_dir, test_dir = tmp_data_with_dupe
        report = run_full_audit(
            train_dir, test_dir,
            class_names=["glioma"],
        )
        assert len(report.sha256_duplicates) == 1
        assert report.leakage_detected is True
        assert report.ci_should_fail is True
