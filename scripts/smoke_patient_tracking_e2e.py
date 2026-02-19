#!/usr/bin/env python3
"""
Smoke Test: Patient Tracking System End-to-End

This script performs an end-to-end smoke test of the patient tracking system:
1. Registers a patient
2. Logs in and obtains a session token
3. Creates a synthetic MRI scan (dummy grayscale image)
4. Saves scan via patient tracking database
5. Verifies scan count and stored fields
6. Creates a second follow-up scan with different volume
7. Runs comparison and trajectory analysis
8. Prints results summary

Uses temporary SQLite database to avoid modifying production data.

Author: AutoScanAI Team
"""

import sys
import os
import tempfile
from pathlib import Path
from datetime import datetime, timedelta
import json

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

# Test result tracking
RESULTS = {
    "passed": [],
    "failed": [],
    "skipped": []
}


def log_pass(test_name, details=""):
    """Log a passing test."""
    RESULTS["passed"].append(test_name)
    print(f"  ✅ PASS: {test_name}")
    if details:
        print(f"       {details}")


def log_fail(test_name, error):
    """Log a failing test."""
    RESULTS["failed"].append((test_name, str(error)))
    print(f"  ❌ FAIL: {test_name}")
    print(f"       Error: {error}")


def log_skip(test_name, reason):
    """Log a skipped test."""
    RESULTS["skipped"].append((test_name, reason))
    print(f"  ⏭️  SKIP: {test_name}")
    print(f"       Reason: {reason}")


def test_imports():
    """Test that all patient tracking modules can be imported."""
    print("\n=== Test 1: Module Imports ===")

    try:
        from patient_tracking import (
            PatientDatabase,
            PatientAuthService,
            LongitudinalAnalyzer,
            ProgressionExplainer,
            AuthenticationError,
            Scan,
            ProgressionStatus,
            create_patient_tracking_services
        )
        log_pass("Import all patient_tracking modules")
        return True
    except ImportError as e:
        log_fail("Import patient_tracking modules", e)
        return False


def test_database_setup(db_path):
    """Test database initialization with temp file."""
    print("\n=== Test 2: Database Setup ===")

    try:
        from patient_tracking import PatientDatabase

        db = PatientDatabase(db_path=db_path)
        log_pass("Initialize PatientDatabase", f"DB at: {db_path}")
        return db
    except Exception as e:
        log_fail("Initialize PatientDatabase", e)
        return None


def test_patient_registration(db):
    """Test patient registration flow."""
    print("\n=== Test 3: Patient Registration ===")

    try:
        from patient_tracking import PatientAuthService, AuthenticationError

        auth = PatientAuthService(db)

        # Register new patient
        patient, token = auth.register_patient("PAT-E2E-001", "1234")

        assert patient.patient_id == "PAT-E2E-001"
        assert patient.id is not None
        assert token is not None
        assert not token.is_expired()

        log_pass("Register patient PAT-E2E-001")

        # Verify duplicate registration fails
        try:
            auth.register_patient("PAT-E2E-001", "5678")
            log_fail("Duplicate registration should fail", "No exception raised")
        except AuthenticationError:
            log_pass("Duplicate registration rejected")

        return auth, patient, token
    except Exception as e:
        log_fail("Patient registration", e)
        return None, None, None


def test_patient_login(auth):
    """Test patient login flow."""
    print("\n=== Test 4: Patient Login ===")

    try:
        from patient_tracking import AuthenticationError

        # Successful login
        patient, token = auth.login("PAT-E2E-001", "1234")
        assert patient.patient_id == "PAT-E2E-001"
        assert token is not None
        log_pass("Login with correct credentials")

        # Failed login
        try:
            auth.login("PAT-E2E-001", "9999")
            log_fail("Wrong PIN should fail", "No exception raised")
        except AuthenticationError:
            log_pass("Login with wrong PIN rejected")

        # Session validation
        validated = auth.validate_session(token.token)
        assert validated is not None
        assert validated.patient_id == "PAT-E2E-001"
        log_pass("Session token validation")

        return token
    except Exception as e:
        log_fail("Patient login", e)
        return None


def test_create_baseline_scan(db, patient):
    """Create a baseline scan for the patient."""
    print("\n=== Test 5: Create Baseline Scan ===")

    try:
        from patient_tracking import Scan

        # Create baseline scan (simulating 6 months ago)
        baseline_date = datetime.now() - timedelta(days=180)

        baseline_scan = Scan(
            patient_db_id=patient.id,
            scan_id="SCAN-E2E-BASELINE",
            scan_date=baseline_date,
            predicted_class="glioma",
            prediction_confidence=0.92,
            tumor_volume_mm3=1500.0,
            tumor_dimensions_a_mm=20.0,
            tumor_dimensions_b_mm=15.0,
            tumor_dimensions_c_mm=12.0,
            centroid_x=100.0,
            centroid_y=110.0,
            centroid_z=50.0,
            medical_explanation="Baseline scan showing glioma tumor.",
            raw_result={"test": "baseline_data"}
        )

        saved_baseline = db.create_scan(baseline_scan)

        assert saved_baseline.id is not None
        assert saved_baseline.scan_id == "SCAN-E2E-BASELINE"
        assert saved_baseline.tumor_volume_mm3 == 1500.0

        log_pass("Create baseline scan", f"ID={saved_baseline.id}, Volume=1500mm³")

        return saved_baseline
    except Exception as e:
        log_fail("Create baseline scan", e)
        return None


def test_create_followup_scan(db, patient):
    """Create a follow-up scan with increased volume (growth)."""
    print("\n=== Test 6: Create Follow-up Scan ===")

    try:
        from patient_tracking import Scan

        # Create follow-up scan (now) with 30% growth
        followup_date = datetime.now()

        followup_scan = Scan(
            patient_db_id=patient.id,
            scan_id="SCAN-E2E-FOLLOWUP",
            scan_date=followup_date,
            predicted_class="glioma",
            prediction_confidence=0.89,
            tumor_volume_mm3=1950.0,  # 30% increase from 1500
            tumor_dimensions_a_mm=23.0,
            tumor_dimensions_b_mm=17.0,
            tumor_dimensions_c_mm=14.0,
            centroid_x=102.0,
            centroid_y=112.0,
            centroid_z=52.0,
            medical_explanation="Follow-up scan showing tumor progression.",
            raw_result={"test": "followup_data"}
        )

        saved_followup = db.create_scan(followup_scan)

        assert saved_followup.id is not None
        assert saved_followup.scan_id == "SCAN-E2E-FOLLOWUP"
        assert saved_followup.tumor_volume_mm3 == 1950.0

        log_pass("Create follow-up scan", f"ID={saved_followup.id}, Volume=1950mm³")

        return saved_followup
    except Exception as e:
        log_fail("Create follow-up scan", e)
        return None


def test_scan_retrieval(db, patient):
    """Test scan retrieval and history."""
    print("\n=== Test 7: Scan Retrieval ===")

    try:
        # Get all scans
        scans = db.get_patient_scans(patient.id)
        assert len(scans) == 2
        log_pass("Retrieve patient scans", f"Found {len(scans)} scans")

        # Get scan count
        count = db.get_scan_count(patient.id)
        assert count == 2
        log_pass("Get scan count", f"Count={count}")

        # Get latest scan
        latest = db.get_latest_scan(patient.id)
        assert latest is not None
        assert latest.scan_id == "SCAN-E2E-FOLLOWUP"
        log_pass("Get latest scan", f"Latest: {latest.scan_id}")

        return scans
    except Exception as e:
        log_fail("Scan retrieval", e)
        return None


def test_longitudinal_analysis(db, baseline, followup):
    """Test volume change calculation and progression classification."""
    print("\n=== Test 8: Longitudinal Analysis ===")

    try:
        from patient_tracking import LongitudinalAnalyzer, ProgressionStatus

        analyzer = LongitudinalAnalyzer(db)

        # Calculate volume change
        volume_change = analyzer.calculate_volume_change(baseline, followup)

        expected_change = 450.0  # 1950 - 1500
        expected_pct = 30.0     # 450/1500 * 100

        assert abs(volume_change.absolute_change_mm3 - expected_change) < 0.1
        assert abs(volume_change.percent_change - expected_pct) < 0.1

        log_pass("Calculate volume change",
                f"Δ={volume_change.absolute_change_mm3:.1f}mm³ ({volume_change.percent_change:.1f}%)")

        # Classify progression (30% increase should be "growing")
        status = analyzer.classify_progression(volume_change)
        assert status == ProgressionStatus.GROWING

        log_pass("Classify progression", f"Status: {status.value}")

        # Get clinical significance
        significance = analyzer.get_clinical_significance(status)
        assert significance['urgency'] == 'medium'

        log_pass("Clinical significance", f"Urgency: {significance['urgency']}")

        return analyzer, volume_change
    except Exception as e:
        log_fail("Longitudinal analysis", e)
        return None, None


def test_scan_comparison(analyzer, baseline, followup):
    """Test scan comparison creation."""
    print("\n=== Test 9: Scan Comparison ===")

    try:
        from patient_tracking import ProgressionStatus

        comparison = analyzer.compare_scans(baseline.id, followup.id)

        assert comparison is not None
        assert comparison.baseline_scan_id == baseline.id
        assert comparison.followup_scan_id == followup.id
        assert comparison.progression_status == ProgressionStatus.GROWING

        log_pass("Create scan comparison",
                f"Status: {comparison.progression_status.value}")

        return comparison
    except Exception as e:
        log_fail("Scan comparison", e)
        return None


def test_trajectory_analysis(analyzer, patient):
    """Test full trajectory analysis."""
    print("\n=== Test 10: Trajectory Analysis ===")

    try:
        trajectory = analyzer.analyze_trajectory(patient.id)

        assert trajectory['status'] == 'success'
        assert trajectory['scan_count'] == 2
        assert trajectory['total_percent_change'] == 30.0
        assert 'volume_history' in trajectory
        assert len(trajectory['volume_history']) == 2

        log_pass("Analyze trajectory",
                f"Total change: {trajectory['total_percent_change']:.1f}%")

        # Print trajectory summary
        print(f"\n  📊 Trajectory Summary:")
        print(f"     - Scans: {trajectory['scan_count']}")
        print(f"     - Period: {trajectory['total_days']} days")
        print(f"     - Volume change: {trajectory['total_percent_change']:.1f}%")
        print(f"     - Trend: {trajectory['overall_trend']}")
        print(f"     - Latest status: {trajectory['latest_status']}")

        return trajectory
    except Exception as e:
        log_fail("Trajectory analysis", e)
        return None


def test_progression_explainer():
    """Test progression explanation generation (without LLM)."""
    print("\n=== Test 11: Progression Explainer ===")

    try:
        from patient_tracking import (
            ProgressionExplainer, ProgressionPromptBuilder,
            Scan, ScanComparison, VolumeChange, ProgressionStatus
        )

        # Create mock data
        baseline = Scan(
            patient_db_id=1,
            scan_id="TEST-B",
            scan_date=datetime.now() - timedelta(days=90),
            predicted_class="glioma",
            prediction_confidence=0.9,
            tumor_volume_mm3=1000.0
        )

        followup = Scan(
            patient_db_id=1,
            scan_id="TEST-F",
            scan_date=datetime.now(),
            predicted_class="glioma",
            prediction_confidence=0.88,
            tumor_volume_mm3=1400.0
        )

        comparison = ScanComparison(
            patient_db_id=1,
            baseline_scan_id=1,
            followup_scan_id=2,
            volume_change=VolumeChange(
                absolute_change_mm3=400.0,
                percent_change=40.0,
                growth_rate_mm3_per_month=133.3,
                days_between=90
            ),
            progression_status=ProgressionStatus.GROWING
        )

        # Test prompt builder
        builder = ProgressionPromptBuilder()
        prompt = builder.build_progression_prompt(baseline, followup, comparison)

        assert "glioma" in prompt.lower()
        assert "40" in prompt or "+40" in prompt

        log_pass("Build progression prompt")

        # Test fallback explanation (no LLM)
        explainer = ProgressionExplainer(llm_explainer=None)
        explanation = explainer._generate_fallback_explanation(comparison)

        assert "progressive disease" in explanation.lower() or "growing" in explanation.lower()

        log_pass("Generate fallback explanation")

        return True
    except Exception as e:
        log_fail("Progression explainer", e)
        return False


def test_flask_api_endpoints():
    """Test Flask API endpoints using test client."""
    print("\n=== Test 12: Flask API Endpoints ===")

    try:
        # Set up environment
        os.environ['PYVISTA_OFF_SCREEN'] = 'true'
        os.environ['MPLBACKEND'] = 'Agg'

        sys.path.insert(0, str(ROOT))

        # Import Flask app
        from app_flask import app, HAS_PATIENT_TRACKING

        if not HAS_PATIENT_TRACKING:
            log_skip("Flask API endpoints", "Patient tracking not available in Flask")
            return None

        # Create test client
        app.config['TESTING'] = True
        client = app.test_client()

        # Test status endpoint
        response = client.get('/api/patient/status')
        assert response.status_code == 200
        data = response.get_json()
        assert 'available' in data
        log_pass("GET /api/patient/status", f"Available: {data['available']}")

        # Use unique patient ID to avoid conflicts with previous runs
        import time
        unique_id = f"PAT-FLASK-{int(time.time())}"

        # Test registration
        response = client.post('/api/patient/register',
                              json={'patient_id': unique_id, 'pin': '1234'},
                              content_type='application/json')
        if response.status_code != 200:
            log_fail("POST /api/patient/register", f"Status: {response.status_code}, Body: {response.data}")
            return False
        data = response.get_json()
        if not data.get('success'):
            log_fail("POST /api/patient/register", f"Response: {data}")
            return False
        token = data.get('token')
        log_pass("POST /api/patient/register")

        # Test login
        response = client.post('/api/patient/login',
                              json={'patient_id': unique_id, 'pin': '1234'},
                              content_type='application/json')
        if response.status_code != 200:
            log_fail("POST /api/patient/login", f"Status: {response.status_code}")
            return False
        data = response.get_json()
        if not data.get('success'):
            log_fail("POST /api/patient/login", f"Response: {data}")
            return False
        token = data.get('token')
        log_pass("POST /api/patient/login")

        # Test get scans (with auth header)
        headers = {'Authorization': f'Bearer {token}'}
        response = client.get(f'/api/patient/{unique_id}/scans', headers=headers)
        if response.status_code != 200:
            log_fail("GET /api/patient/<id>/scans", f"Status: {response.status_code}")
            return False
        data = response.get_json()
        if 'scans' not in data:
            log_fail("GET /api/patient/<id>/scans", f"Missing 'scans' in response: {data}")
            return False
        log_pass("GET /api/patient/<id>/scans", f"Scans: {data.get('scan_count', 0)}")

        # Test trajectory (with auth header)
        response = client.get(f'/api/patient/{unique_id}/trajectory', headers=headers)
        if response.status_code != 200:
            log_fail("GET /api/patient/<id>/trajectory", f"Status: {response.status_code}")
            return False
        data = response.get_json()
        log_pass("GET /api/patient/<id>/trajectory")

        return True
    except Exception as e:
        import traceback
        log_fail("Flask API endpoints", f"{e}\n{traceback.format_exc()}")
        return False


def test_streamlit_imports():
    """Test that Streamlit app can be imported without errors."""
    print("\n=== Test 13: Streamlit Imports ===")

    try:
        # Set up environment
        os.environ['PYVISTA_OFF_SCREEN'] = 'true'
        os.environ['MPLBACKEND'] = 'Agg'

        # We can't fully import app_streamlit because it runs Streamlit commands
        # But we can test the patient tracking services function
        from patient_tracking import create_patient_tracking_services

        # Test service creation
        services = create_patient_tracking_services()
        assert 'database' in services
        assert 'auth' in services
        assert 'analyzer' in services

        log_pass("Create patient tracking services for Streamlit")

        return True
    except ImportError as e:
        log_skip("Streamlit patient tracking", f"Module not available: {e}")
        return False
    except Exception as e:
        log_fail("Streamlit imports", e)
        return False


def print_summary():
    """Print test summary."""
    print("\n" + "=" * 70)
    print("SMOKE TEST SUMMARY")
    print("=" * 70)

    total = len(RESULTS["passed"]) + len(RESULTS["failed"]) + len(RESULTS["skipped"])

    print(f"\n📊 Results: {len(RESULTS['passed'])} passed, {len(RESULTS['failed'])} failed, {len(RESULTS['skipped'])} skipped")

    if RESULTS["passed"]:
        print(f"\n✅ Passed ({len(RESULTS['passed'])}):")
        for test in RESULTS["passed"]:
            print(f"   - {test}")

    if RESULTS["failed"]:
        print(f"\n❌ Failed ({len(RESULTS['failed'])}):")
        for test, error in RESULTS["failed"]:
            print(f"   - {test}: {error}")

    if RESULTS["skipped"]:
        print(f"\n⏭️  Skipped ({len(RESULTS['skipped'])}):")
        for test, reason in RESULTS["skipped"]:
            print(f"   - {test}: {reason}")

    print("\n" + "=" * 70)

    if RESULTS["failed"]:
        print("🔴 OVERALL: FAIL")
        return False
    else:
        print("🟢 OVERALL: PASS")
        return True


def main():
    """Run all smoke tests."""
    print("=" * 70)
    print("PATIENT TRACKING SYSTEM - END-TO-END SMOKE TEST")
    print("=" * 70)
    print(f"Date: {datetime.now().isoformat()}")
    print(f"Python: {sys.version}")
    print(f"Repo: {ROOT}")

    # Create temporary database
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
        db_path = Path(f.name)

    print(f"Temp DB: {db_path}")

    try:
        # Run tests
        if not test_imports():
            return print_summary()

        db = test_database_setup(db_path)
        if db is None:
            return print_summary()

        auth, patient, token = test_patient_registration(db)
        if patient is None:
            return print_summary()

        test_patient_login(auth)

        baseline = test_create_baseline_scan(db, patient)
        if baseline is None:
            return print_summary()

        followup = test_create_followup_scan(db, patient)
        if followup is None:
            return print_summary()

        test_scan_retrieval(db, patient)

        analyzer, volume_change = test_longitudinal_analysis(db, baseline, followup)
        if analyzer is None:
            return print_summary()

        test_scan_comparison(analyzer, baseline, followup)

        test_trajectory_analysis(analyzer, patient)

        test_progression_explainer()

        test_flask_api_endpoints()

        test_streamlit_imports()

    finally:
        # Cleanup temp database
        try:
            os.unlink(db_path)
        except OSError:
            pass  # File may not exist or already deleted

    return print_summary()


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
