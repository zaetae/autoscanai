#!/usr/bin/env python3
"""
End-to-End Test: Patient Tracking API (Server-Based)

Tests the Patient Tracking REST API against a running Flask server.
Server URL: http://100.127.20.62:5001

Tests:
  1. GET /health
  2. GET /api/patient/status
  3. POST /api/patient/register
  4. POST /api/patient/login
  5. POST /api/patient/<id>/upload (scan 1)
  6. POST /api/patient/<id>/upload (scan 2)
  7. GET /api/patient/<id>/scans
  8. POST /api/patient/<id>/compare
  9. GET /api/patient/<id>/trajectory

Usage:
    python scripts/e2e_patient_api_server.py [--server URL]

Author: AutoScanAI Team
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime, timedelta

# Add parent directory to path for imports
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Check for requests library
try:
    import requests
except ImportError:
    print("[ERROR] 'requests' library not found. Install with: pip install requests")
    sys.exit(1)


# ============================================================================
# Configuration
# ============================================================================

DEFAULT_SERVER_URL = "http://100.127.20.62:5001"
TIMEOUT = 60  # seconds for upload requests

# Test images - use actual MRI scans from the dataset
TEST_IMAGE_1 = REPO_ROOT / "data" / "maxwell_brain_tumor" / "multi_class_dataset" / "glioma" / "glioma (1).png"
TEST_IMAGE_2 = REPO_ROOT / "data" / "maxwell_brain_tumor" / "multi_class_dataset" / "glioma" / "glioma (2).png"

# Fallback to JPG images if PNG not found
TEST_IMAGE_1_ALT = REPO_ROOT / "data" / "kaggle_external" / "nickparvar" / "Testing" / "glioma" / "Te-glTr_0000.jpg"
TEST_IMAGE_2_ALT = REPO_ROOT / "data" / "kaggle_external" / "nickparvar" / "Testing" / "glioma" / "Te-glTr_0001.jpg"

# 3D NIfTI test volumes
TEST_NIFTI_1 = REPO_ROOT / "data" / "mri_3d" / "BT-MRI_Test_GL_1_3d_baseline.nii.gz"
TEST_NIFTI_2 = REPO_ROOT / "data" / "mri_3d" / "BT-MRI_Test_GL_1_3d_treatment.nii.gz"
TEST_NIFTI_ALT = REPO_ROOT / "assets" / "atlases" / "MNI152_T1_1mm_brain.nii.gz"

# Output directory for artifacts
ARTIFACTS_DIR = REPO_ROOT / "results" / "e2e_patient_api_test"


# ============================================================================
# Test Result Tracking
# ============================================================================

class TestResults:
    def __init__(self):
        self.tests = []
        self.start_time = datetime.now()

    def add(self, name: str, status: str, details: str = "", response: dict = None):
        """Add test result. status: PASS, FAIL, SKIP"""
        self.tests.append({
            "name": name,
            "status": status,
            "details": details,
            "response": response,
            "timestamp": datetime.now().isoformat()
        })

        # Print immediate feedback
        icon = {"PASS": "✅", "FAIL": "❌", "SKIP": "⏭️"}.get(status, "?")
        print(f"  {icon} {status}: {name}")
        if details:
            print(f"       {details}")

    def summary(self):
        """Print summary and return exit code."""
        passed = sum(1 for t in self.tests if t["status"] == "PASS")
        failed = sum(1 for t in self.tests if t["status"] == "FAIL")
        skipped = sum(1 for t in self.tests if t["status"] == "SKIP")

        print("\n" + "=" * 70)
        print("E2E PATIENT API TEST SUMMARY")
        print("=" * 70)
        print(f"Total:   {len(self.tests)}")
        print(f"Passed:  {passed}")
        print(f"Failed:  {failed}")
        print(f"Skipped: {skipped}")
        print(f"Duration: {(datetime.now() - self.start_time).total_seconds():.1f}s")
        print("=" * 70)

        if failed > 0:
            print("\n❌ OVERALL: FAIL")
            print("\nFailed tests:")
            for t in self.tests:
                if t["status"] == "FAIL":
                    print(f"  - {t['name']}: {t['details']}")
            return 1
        else:
            print("\n✅ OVERALL: PASS")
            return 0

    def save_artifacts(self, path: Path):
        """Save test results to JSON file."""
        path.mkdir(parents=True, exist_ok=True)
        artifact_file = path / f"e2e_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(artifact_file, 'w') as f:
            json.dump({
                "summary": {
                    "passed": sum(1 for t in self.tests if t["status"] == "PASS"),
                    "failed": sum(1 for t in self.tests if t["status"] == "FAIL"),
                    "skipped": sum(1 for t in self.tests if t["status"] == "SKIP"),
                    "duration_seconds": (datetime.now() - self.start_time).total_seconds()
                },
                "tests": self.tests
            }, f, indent=2, default=str)
        print(f"\nArtifacts saved to: {artifact_file}")


# ============================================================================
# Test Functions
# ============================================================================

def test_health(server_url: str, results: TestResults) -> bool:
    """Test GET /health endpoint."""
    try:
        resp = requests.get(f"{server_url}/health", timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("status") == "ok":
                results.add("GET /health", "PASS", f"status={data.get('status')}", data)
                return True
            else:
                results.add("GET /health", "FAIL", f"Unexpected response: {data}", data)
                return False
        else:
            results.add("GET /health", "FAIL", f"HTTP {resp.status_code}: {resp.text}")
            return False
    except Exception as e:
        results.add("GET /health", "FAIL", f"Exception: {e}")
        return False


def test_patient_status(server_url: str, results: TestResults) -> bool:
    """Test GET /api/patient/status endpoint."""
    try:
        resp = requests.get(f"{server_url}/api/patient/status", timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("available") is True:
                results.add("GET /api/patient/status", "PASS",
                           f"available=True, features={len(data.get('features', []))}", data)
                return True
            else:
                results.add("GET /api/patient/status", "FAIL",
                           f"Patient tracking not available: {data}", data)
                return False
        else:
            results.add("GET /api/patient/status", "FAIL", f"HTTP {resp.status_code}: {resp.text}")
            return False
    except Exception as e:
        results.add("GET /api/patient/status", "FAIL", f"Exception: {e}")
        return False


def test_register(server_url: str, patient_id: str, pin: str, results: TestResults) -> tuple:
    """Test POST /api/patient/register. Returns (token, patient_db_id) or (None, None)."""
    try:
        resp = requests.post(
            f"{server_url}/api/patient/register",
            json={"patient_id": patient_id, "pin": pin},
            timeout=10
        )
        if resp.status_code == 200:
            data = resp.json()
            if data.get("success"):
                token = data.get("token")
                # Note: register may not return patient_db_id directly
                patient_db_id = data.get("patient_db_id")
                results.add("POST /api/patient/register", "PASS",
                           f"patient_id={patient_id}, token_len={len(token) if token else 0}", data)
                return token, patient_db_id
            else:
                results.add("POST /api/patient/register", "FAIL",
                           f"Registration failed: {data}", data)
                return None, None
        else:
            results.add("POST /api/patient/register", "FAIL",
                       f"HTTP {resp.status_code}: {resp.text}")
            return None, None
    except Exception as e:
        results.add("POST /api/patient/register", "FAIL", f"Exception: {e}")
        return None, None


def test_login(server_url: str, patient_id: str, pin: str, results: TestResults) -> tuple:
    """Test POST /api/patient/login. Returns (token, patient_db_id) or (None, None)."""
    try:
        resp = requests.post(
            f"{server_url}/api/patient/login",
            json={"patient_id": patient_id, "pin": pin},
            timeout=10
        )
        if resp.status_code == 200:
            data = resp.json()
            if data.get("success"):
                token = data.get("token")
                patient_db_id = data.get("patient_db_id")
                results.add("POST /api/patient/login", "PASS",
                           f"patient_id={patient_id}, db_id={patient_db_id}", data)
                return token, patient_db_id
            else:
                results.add("POST /api/patient/login", "FAIL",
                           f"Login failed: {data}", data)
                return None, None
        else:
            results.add("POST /api/patient/login", "FAIL",
                       f"HTTP {resp.status_code}: {resp.text}")
            return None, None
    except Exception as e:
        results.add("POST /api/patient/login", "FAIL", f"Exception: {e}")
        return None, None


def test_upload_scan(server_url: str, patient_id: str, token: str,
                     image_path: Path, scan_date: str, scan_num: int,
                     results: TestResults) -> int:
    """Test POST /api/patient/<id>/upload. Returns scan_db_id or None."""
    if not image_path.exists():
        results.add(f"POST /api/patient/<id>/upload (scan {scan_num})", "SKIP",
                   f"Image not found: {image_path}")
        return None

    try:
        with open(image_path, 'rb') as f:
            files = {'file': (image_path.name, f, 'image/png' if image_path.suffix == '.png' else 'image/jpeg')}
            data = {'scan_date': scan_date}
            headers = {'Authorization': f'Bearer {token}'}

            resp = requests.post(
                f"{server_url}/api/patient/{patient_id}/upload",
                files=files,
                data=data,
                headers=headers,
                timeout=TIMEOUT
            )

        if resp.status_code == 200:
            resp_data = resp.json()
            if resp_data.get("success"):
                scan = resp_data.get("scan", {})
                scan_db_id = scan.get("id")
                pred_class = resp_data.get("prediction", {}).get("class", "unknown")
                confidence = resp_data.get("prediction", {}).get("confidence", 0)
                results.add(f"POST /api/patient/<id>/upload (scan {scan_num})", "PASS",
                           f"scan_id={scan_db_id}, pred={pred_class}, conf={confidence:.2%}", resp_data)
                return scan_db_id
            else:
                results.add(f"POST /api/patient/<id>/upload (scan {scan_num})", "FAIL",
                           f"Upload failed: {resp_data}", resp_data)
                return None
        else:
            results.add(f"POST /api/patient/<id>/upload (scan {scan_num})", "FAIL",
                       f"HTTP {resp.status_code}: {resp.text}")
            return None
    except Exception as e:
        results.add(f"POST /api/patient/<id>/upload (scan {scan_num})", "FAIL", f"Exception: {e}")
        return None


def test_upload_nifti_scan(server_url: str, patient_id: str, token: str,
                           nifti_path: Path, scan_date: str, test_name: str,
                           results: TestResults) -> int:
    """
    Test POST /api/patient/<id>/upload with NIfTI file.
    Returns scan_db_id or None.
    """
    if not nifti_path.exists():
        results.add(f"POST /api/patient/<id>/upload ({test_name})", "SKIP",
                   f"NIfTI not found: {nifti_path}")
        return None

    try:
        # Determine MIME type
        mime_type = 'application/gzip' if str(nifti_path).endswith('.gz') else 'application/octet-stream'

        with open(nifti_path, 'rb') as f:
            files = {'file': (nifti_path.name, f, mime_type)}
            data = {'scan_date': scan_date, 'modality': 'T1'}
            headers = {'Authorization': f'Bearer {token}'}

            resp = requests.post(
                f"{server_url}/api/patient/{patient_id}/upload",
                files=files,
                data=data,
                headers=headers,
                timeout=120  # Longer timeout for 3D
            )

        if resp.status_code == 200:
            resp_data = resp.json()
            if resp_data.get("success"):
                scan = resp_data.get("scan", {})
                scan_db_id = scan.get("id")
                is_3d = resp_data.get("is_3d", False)
                pred_class = resp_data.get("prediction", {}).get("class", "unknown")
                confidence = resp_data.get("prediction", {}).get("confidence", 0)
                volume_info = resp_data.get("volume_info", {})
                tumor_vol = volume_info.get("tumor_volume_mm3", 0)

                details = f"scan_id={scan_db_id}, is_3d={is_3d}, pred={pred_class}, conf={confidence:.2%}"
                if is_3d and tumor_vol:
                    details += f", vol={tumor_vol:.1f}mm³"

                results.add(f"POST /api/patient/<id>/upload ({test_name})", "PASS",
                           details, resp_data)
                return scan_db_id
            else:
                results.add(f"POST /api/patient/<id>/upload ({test_name})", "FAIL",
                           f"Upload failed: {resp_data}", resp_data)
                return None
        else:
            results.add(f"POST /api/patient/<id>/upload ({test_name})", "FAIL",
                       f"HTTP {resp.status_code}: {resp.text}")
            return None
    except Exception as e:
        results.add(f"POST /api/patient/<id>/upload ({test_name})", "FAIL", f"Exception: {e}")
        return None


def test_list_scans(server_url: str, patient_id: str, token: str,
                    expected_count: int, results: TestResults) -> list:
    """Test GET /api/patient/<id>/scans. Returns list of scans or empty list."""
    try:
        headers = {'Authorization': f'Bearer {token}'}
        resp = requests.get(
            f"{server_url}/api/patient/{patient_id}/scans",
            headers=headers,
            timeout=10
        )

        if resp.status_code == 200:
            data = resp.json()
            if data.get("success"):
                scans = data.get("scans", [])
                if len(scans) >= expected_count:
                    results.add("GET /api/patient/<id>/scans", "PASS",
                               f"Found {len(scans)} scans (expected >= {expected_count})", data)
                    return scans
                else:
                    results.add("GET /api/patient/<id>/scans", "FAIL",
                               f"Found {len(scans)} scans, expected >= {expected_count}", data)
                    return scans
            else:
                results.add("GET /api/patient/<id>/scans", "FAIL",
                           f"List scans failed: {data}", data)
                return []
        else:
            results.add("GET /api/patient/<id>/scans", "FAIL",
                       f"HTTP {resp.status_code}: {resp.text}")
            return []
    except Exception as e:
        results.add("GET /api/patient/<id>/scans", "FAIL", f"Exception: {e}")
        return []


def test_compare_scans(server_url: str, patient_id: str, token: str,
                       baseline_id: int, followup_id: int, results: TestResults) -> dict:
    """Test POST /api/patient/<id>/compare. Returns comparison dict or None."""
    if baseline_id is None or followup_id is None:
        results.add("POST /api/patient/<id>/compare", "SKIP",
                   f"Missing scan IDs: baseline={baseline_id}, followup={followup_id}")
        return None

    try:
        headers = {
            'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json'
        }
        resp = requests.post(
            f"{server_url}/api/patient/{patient_id}/compare",
            json={"baseline_scan_id": baseline_id, "followup_scan_id": followup_id},
            headers=headers,
            timeout=30
        )

        if resp.status_code == 200:
            data = resp.json()
            if data.get("success"):
                comparison = data.get("comparison", {})
                progression = comparison.get("progression_status", "unknown")
                volume_change = comparison.get("volume_change", {})
                pct_change = volume_change.get("percent_change", 0)

                # Check for new metadata fields
                metadata = comparison.get("metadata", {})
                method = metadata.get("comparison_method", "unknown")
                mixed = metadata.get("mixed_dimensionality", False)
                warnings = metadata.get("warnings", [])

                details = f"progression={progression}, volume_change={pct_change:.1f}%, method={method}"
                if mixed:
                    details += ", MIXED_2D_3D"
                if warnings:
                    details += f", warnings={len(warnings)}"

                results.add("POST /api/patient/<id>/compare", "PASS", details, data)
                return data
            else:
                results.add("POST /api/patient/<id>/compare", "FAIL",
                           f"Compare failed: {data}", data)
                return None
        else:
            results.add("POST /api/patient/<id>/compare", "FAIL",
                       f"HTTP {resp.status_code}: {resp.text}")
            return None
    except Exception as e:
        results.add("POST /api/patient/<id>/compare", "FAIL", f"Exception: {e}")
        return None


def test_trajectory(server_url: str, patient_id: str, token: str, results: TestResults) -> dict:
    """Test GET /api/patient/<id>/trajectory. Returns trajectory dict or None."""
    try:
        headers = {'Authorization': f'Bearer {token}'}
        resp = requests.get(
            f"{server_url}/api/patient/{patient_id}/trajectory",
            headers=headers,
            timeout=30
        )

        if resp.status_code == 200:
            data = resp.json()
            if data.get("success"):
                trajectory = data.get("trajectory", {})
                overall_trend = trajectory.get("overall_trend", "unknown")
                scan_count = trajectory.get("scan_count", 0)

                # Check for new dimensionality fields
                dimensionality = trajectory.get("dimensionality", {})
                num_2d = dimensionality.get("num_2d_scans", 0)
                num_3d = dimensionality.get("num_3d_scans", 0)
                has_mixed = dimensionality.get("has_mixed_scans", False)
                warnings = trajectory.get("warnings", [])

                details = f"trend={overall_trend}, scans={scan_count}"
                if dimensionality:
                    details += f", 2D={num_2d}, 3D={num_3d}"
                if has_mixed:
                    details += ", MIXED"
                if warnings:
                    details += f", warnings={len(warnings)}"

                results.add("GET /api/patient/<id>/trajectory", "PASS", details, data)
                return data
            else:
                results.add("GET /api/patient/<id>/trajectory", "FAIL",
                           f"Trajectory failed: {data}", data)
                return None
        else:
            results.add("GET /api/patient/<id>/trajectory", "FAIL",
                       f"HTTP {resp.status_code}: {resp.text}")
            return None
    except Exception as e:
        results.add("GET /api/patient/<id>/trajectory", "FAIL", f"Exception: {e}")
        return None


# ============================================================================
# Database Verification
# ============================================================================

def verify_database(results: TestResults):
    """Verify database contains expected data."""
    db_path = REPO_ROOT / "data" / "autoscanai_patients.db"

    if not db_path.exists():
        results.add("Database verification", "FAIL", f"Database not found: {db_path}")
        return

    try:
        import sqlite3
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()

        # Count patients
        cursor.execute("SELECT COUNT(*) FROM patients")
        patient_count = cursor.fetchone()[0]

        # Count scans
        cursor.execute("SELECT COUNT(*) FROM scans")
        scan_count = cursor.fetchone()[0]

        # Count comparisons
        cursor.execute("SELECT COUNT(*) FROM scan_comparisons")
        comparison_count = cursor.fetchone()[0]

        conn.close()

        results.add("Database verification", "PASS",
                   f"patients={patient_count}, scans={scan_count}, comparisons={comparison_count}")

        print(f"\n📊 Database Stats:")
        print(f"   Path: {db_path}")
        print(f"   Patients: {patient_count}")
        print(f"   Scans: {scan_count}")
        print(f"   Comparisons: {comparison_count}")

    except Exception as e:
        results.add("Database verification", "FAIL", f"Exception: {e}")


# ============================================================================
# Main
# ============================================================================

def find_test_images():
    """Find available test images, preferring PNG, falling back to JPG."""
    image1, image2 = None, None

    # Try primary PNG images
    if TEST_IMAGE_1.exists():
        image1 = TEST_IMAGE_1
    elif TEST_IMAGE_1_ALT.exists():
        image1 = TEST_IMAGE_1_ALT

    if TEST_IMAGE_2.exists():
        image2 = TEST_IMAGE_2
    elif TEST_IMAGE_2_ALT.exists():
        image2 = TEST_IMAGE_2_ALT

    return image1, image2


def find_test_nifti():
    """Find available NIfTI test files for 3D upload tests."""
    nifti = None

    if TEST_NIFTI_1.exists():
        nifti = TEST_NIFTI_1
    elif TEST_NIFTI_2.exists():
        nifti = TEST_NIFTI_2
    elif TEST_NIFTI_ALT.exists():
        nifti = TEST_NIFTI_ALT

    return nifti


def main():
    parser = argparse.ArgumentParser(description="E2E Patient Tracking API Test")
    parser.add_argument("--server", default=DEFAULT_SERVER_URL,
                       help=f"Server URL (default: {DEFAULT_SERVER_URL})")
    args = parser.parse_args()

    server_url = args.server.rstrip('/')

    print("=" * 70)
    print("E2E PATIENT TRACKING API TEST")
    print("=" * 70)
    print(f"Server:    {server_url}")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Repo:      {REPO_ROOT}")
    print("=" * 70)

    results = TestResults()

    # Find test images (2D)
    image1, image2 = find_test_images()
    print(f"\nTest images (2D):")
    print(f"  Image 1: {image1 or 'NOT FOUND'}")
    print(f"  Image 2: {image2 or 'NOT FOUND'}")

    # Find test NIfTI (3D)
    nifti_file = find_test_nifti()
    print(f"\nTest NIfTI (3D):")
    print(f"  NIfTI:   {nifti_file or 'NOT FOUND'}")

    # Generate unique patient ID for this test run
    test_patient_id = f"PAT-E2E-{int(time.time())}"
    test_pin = "1234"

    print(f"\nTest patient: {test_patient_id}")
    print("-" * 70)

    # ========================================================================
    # Run Tests
    # ========================================================================

    print("\n[1/12] Testing /health...")
    if not test_health(server_url, results):
        print("\n❌ Server not healthy. Aborting remaining tests.")
        results.save_artifacts(ARTIFACTS_DIR)
        return results.summary()

    print("\n[2/12] Testing /api/patient/status...")
    if not test_patient_status(server_url, results):
        print("\n❌ Patient tracking not available. Aborting remaining tests.")
        results.save_artifacts(ARTIFACTS_DIR)
        return results.summary()

    print("\n[3/12] Testing /api/patient/register...")
    token, patient_db_id = test_register(server_url, test_patient_id, test_pin, results)
    if not token:
        print("\n❌ Registration failed. Aborting remaining tests.")
        results.save_artifacts(ARTIFACTS_DIR)
        return results.summary()

    print("\n[4/12] Testing /api/patient/login...")
    token2, patient_db_id = test_login(server_url, test_patient_id, test_pin, results)
    if token2:
        token = token2  # Use fresh login token

    # Upload scans (use dates 30 days apart for volume change logic)
    baseline_date = (datetime.now() - timedelta(days=30)).isoformat()
    followup_date = datetime.now().isoformat()

    print("\n[5/12] Testing /api/patient/<id>/upload (2D scan 1 - baseline)...")
    scan1_id = None
    if image1:
        scan1_id = test_upload_scan(server_url, test_patient_id, token,
                                    image1, baseline_date, 1, results)
    else:
        results.add("POST /api/patient/<id>/upload (scan 1)", "SKIP",
                   "No test image available")

    print("\n[6/12] Testing /api/patient/<id>/upload (2D scan 2 - followup)...")
    scan2_id = None
    if image2:
        scan2_id = test_upload_scan(server_url, test_patient_id, token,
                                    image2, followup_date, 2, results)
    else:
        results.add("POST /api/patient/<id>/upload (scan 2)", "SKIP",
                   "No test image available")

    # 3D NIfTI upload test
    print("\n[7/12] Testing /api/patient/<id>/upload (3D NIfTI)...")
    nifti_date = datetime.now().isoformat()
    scan3d_id = None
    if nifti_file:
        scan3d_id = test_upload_nifti_scan(server_url, test_patient_id, token,
                                           nifti_file, nifti_date, "3D NIfTI",
                                           results)
    else:
        results.add("POST /api/patient/<id>/upload (3D NIfTI)", "SKIP",
                   "No NIfTI test file available")

    print("\n[8/12] Testing /api/patient/<id>/scans...")
    expected_scans = sum([1 for s in [scan1_id, scan2_id, scan3d_id] if s is not None])
    scans = test_list_scans(server_url, test_patient_id, token, expected_scans, results)

    # Identify 2D and 3D scans from the list for specific comparison tests
    scan_2d_ids = []
    scan_3d_ids = []
    if scans:
        for s in scans:
            if s.get('is_3d', False):
                scan_3d_ids.append(s.get('id'))
            else:
                scan_2d_ids.append(s.get('id'))

    # Test 2D→2D comparison (should work with proxy_2d method)
    print("\n[9/12] Testing /api/patient/<id>/compare (2D→2D)...")
    if len(scan_2d_ids) >= 2:
        comparison_2d = test_compare_scans(server_url, test_patient_id, token,
                                           scan_2d_ids[0], scan_2d_ids[1], results)
        # Verify it's not mixed
        if comparison_2d:
            comp = comparison_2d.get("comparison", {})
            meta = comp.get("metadata", {})
            if meta.get("mixed_dimensionality"):
                print("    ⚠️ WARNING: 2D→2D comparison incorrectly marked as mixed!")
    else:
        results.add("POST /api/patient/<id>/compare (2D→2D)", "SKIP",
                   "Not enough 2D scans for 2D→2D comparison")

    # Test 2D→3D comparison (should produce mixed_dimensionality warning)
    print("\n[10/12] Testing /api/patient/<id>/compare (2D→3D mixed)...")
    if scan_2d_ids and scan_3d_ids:
        comparison_mixed = test_compare_scans(server_url, test_patient_id, token,
                                              scan_2d_ids[0], scan_3d_ids[0], results)
        # Verify it's marked as mixed with warnings
        if comparison_mixed:
            comp = comparison_mixed.get("comparison", {})
            meta = comp.get("metadata", {})
            if meta.get("mixed_dimensionality"):
                print("    ✓ Correctly detected mixed 2D/3D comparison")
                if meta.get("warnings"):
                    print(f"    ✓ Contains {len(meta['warnings'])} warning(s)")
            else:
                print("    ⚠️ WARNING: 2D→3D comparison NOT marked as mixed!")
    else:
        results.add("POST /api/patient/<id>/compare (2D→3D mixed)", "SKIP",
                   "No 2D+3D scan pair available for mixed comparison test")

    print("\n[11/12] Testing /api/patient/<id>/trajectory...")
    trajectory = test_trajectory(server_url, test_patient_id, token, results)

    # ========================================================================
    # Database Verification
    # ========================================================================

    print("\n[12/12] Verifying database...")
    verify_database(results)

    # ========================================================================
    # Save Artifacts and Summary
    # ========================================================================

    results.save_artifacts(ARTIFACTS_DIR)
    return results.summary()


if __name__ == "__main__":
    sys.exit(main())
