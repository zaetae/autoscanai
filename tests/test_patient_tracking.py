#!/usr/bin/env python3
"""
Tests for Patient Tracking System

Tests authentication, database operations, longitudinal analysis,
and progression classification.

Author: AutoScanAI Team
"""

import pytest
import tempfile
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))


class TestPatientTrackingImports:
    """Test that all modules can be imported."""

    def test_import_models(self):
        """Test models.py imports."""
        from patient_tracking.models import (
            Patient, Scan, VolumeChange, ScanComparison,
            SessionToken, PatientTrajectory, ProgressionStatus, TriageLevel
        )
        assert ProgressionStatus.STABLE.value == "stable"
        assert TriageLevel.HIGH.value == "high"

    def test_import_database(self):
        """Test database.py imports."""
        from patient_tracking.database import PatientDatabase, DEFAULT_DB_PATH
        assert DEFAULT_DB_PATH is not None

    def test_import_auth(self):
        """Test auth.py imports."""
        from patient_tracking.auth import (
            PatientAuthService, AuthenticationError
        )

    def test_import_longitudinal(self):
        """Test longitudinal.py imports."""
        from patient_tracking.longitudinal import (
            LongitudinalAnalyzer, THRESHOLDS
        )
        assert THRESHOLDS['progressive'] == 25.0

    def test_import_comparison(self):
        """Test comparison.py imports."""
        from patient_tracking.comparison import VisualComparisonGenerator

    def test_import_prompts(self):
        """Test progression_prompts.py imports."""
        from patient_tracking.progression_prompts import (
            ProgressionPromptBuilder, ProgressionExplainer
        )

    def test_import_main_module(self):
        """Test main __init__.py exports."""
        from patient_tracking import (
            PatientDatabase,
            PatientAuthService,
            LongitudinalAnalyzer,
            create_patient_tracking_services
        )


class TestPatientDatabase:
    """Test database operations."""

    @pytest.fixture
    def temp_db(self):
        """Create temporary database for testing."""
        from patient_tracking.database import PatientDatabase

        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)

        db = PatientDatabase(db_path=db_path)
        yield db

        # Cleanup
        os.unlink(db_path)

    def test_create_patient(self, temp_db):
        """Test patient creation."""
        patient = temp_db.create_patient(
            patient_id="PAT-TEST-001",
            pin_hash="hashed_pin_123",
            metadata={"test": True}
        )

        assert patient.id is not None
        assert patient.patient_id == "PAT-TEST-001"
        assert patient.metadata == {"test": True}

    def test_get_patient_by_id(self, temp_db):
        """Test patient retrieval by ID."""
        temp_db.create_patient("PAT-TEST-002", "hash")

        patient = temp_db.get_patient_by_id("PAT-TEST-002")
        assert patient is not None
        assert patient.patient_id == "PAT-TEST-002"

        # Non-existent patient
        missing = temp_db.get_patient_by_id("PAT-NONEXISTENT")
        assert missing is None

    def test_patient_exists(self, temp_db):
        """Test patient existence check."""
        temp_db.create_patient("PAT-EXISTS", "hash")

        assert temp_db.patient_exists("PAT-EXISTS") is True
        assert temp_db.patient_exists("PAT-MISSING") is False

    def test_create_scan(self, temp_db):
        """Test scan creation."""
        from patient_tracking.models import Scan

        patient = temp_db.create_patient("PAT-SCAN-001", "hash")

        scan = Scan(
            patient_db_id=patient.id,
            scan_id="SCAN-001",
            scan_date=datetime.now(),
            predicted_class="glioma",
            prediction_confidence=0.92,
            tumor_volume_mm3=1500.0
        )

        saved = temp_db.create_scan(scan)
        assert saved.id is not None
        assert saved.scan_id == "SCAN-001"

    def test_get_patient_scans(self, temp_db):
        """Test retrieving patient scans."""
        from patient_tracking.models import Scan

        patient = temp_db.create_patient("PAT-SCANS", "hash")

        # Create multiple scans
        for i in range(3):
            scan = Scan(
                patient_db_id=patient.id,
                scan_id=f"SCAN-{i:03d}",
                scan_date=datetime.now() - timedelta(days=30*i),
                predicted_class="glioma",
                prediction_confidence=0.9,
                tumor_volume_mm3=1000 + i * 100
            )
            temp_db.create_scan(scan)

        scans = temp_db.get_patient_scans(patient.id)
        assert len(scans) == 3

    def test_get_latest_scan(self, temp_db):
        """Test getting most recent scan."""
        from patient_tracking.models import Scan

        patient = temp_db.create_patient("PAT-LATEST", "hash")

        # Create scans with different dates
        dates = [
            datetime.now() - timedelta(days=60),
            datetime.now() - timedelta(days=30),
            datetime.now()
        ]

        for i, date in enumerate(dates):
            scan = Scan(
                patient_db_id=patient.id,
                scan_id=f"SCAN-LATEST-{i}",
                scan_date=date,
                predicted_class="glioma",
                prediction_confidence=0.9,
                tumor_volume_mm3=1000 + i * 100
            )
            temp_db.create_scan(scan)

        latest = temp_db.get_latest_scan(patient.id)
        assert latest is not None
        assert latest.scan_id == "SCAN-LATEST-2"


class TestPatientAuth:
    """Test authentication functionality."""

    @pytest.fixture
    def auth_service(self):
        """Create auth service with temporary database."""
        from patient_tracking.database import PatientDatabase
        from patient_tracking.auth import PatientAuthService

        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)

        db = PatientDatabase(db_path=db_path)
        auth = PatientAuthService(db)

        yield auth, db_path

        os.unlink(db_path)

    def test_register_patient(self, auth_service):
        """Test patient registration."""
        auth, _ = auth_service

        patient, token = auth.register_patient("PAT-REG-001", "1234")

        assert patient.patient_id == "PAT-REG-001"
        assert token is not None
        assert not token.is_expired()

    def test_register_duplicate_fails(self, auth_service):
        """Test duplicate registration fails."""
        from patient_tracking.auth import AuthenticationError

        auth, _ = auth_service
        auth.register_patient("PAT-DUP", "1234")

        with pytest.raises(AuthenticationError):
            auth.register_patient("PAT-DUP", "5678")

    def test_login_success(self, auth_service):
        """Test successful login."""
        auth, _ = auth_service
        auth.register_patient("PAT-LOGIN", "1234")

        patient, token = auth.login("PAT-LOGIN", "1234")

        assert patient.patient_id == "PAT-LOGIN"
        assert token is not None

    def test_login_wrong_pin(self, auth_service):
        """Test login with wrong PIN fails."""
        from patient_tracking.auth import AuthenticationError

        auth, _ = auth_service
        auth.register_patient("PAT-WRONG", "1234")

        with pytest.raises(AuthenticationError):
            auth.login("PAT-WRONG", "9999")

    def test_login_nonexistent(self, auth_service):
        """Test login with non-existent patient fails."""
        from patient_tracking.auth import AuthenticationError

        auth, _ = auth_service

        with pytest.raises(AuthenticationError):
            auth.login("PAT-GHOST", "1234")

    def test_validate_session(self, auth_service):
        """Test session validation."""
        auth, _ = auth_service
        patient, token = auth.register_patient("PAT-SESSION", "1234")

        validated = auth.validate_session(token.token)
        assert validated is not None
        assert validated.patient_id == "PAT-SESSION"

    def test_validate_invalid_session(self, auth_service):
        """Test invalid session returns None."""
        auth, _ = auth_service

        validated = auth.validate_session("invalid_token_123")
        assert validated is None

    def test_logout(self, auth_service):
        """Test logout invalidates session."""
        auth, _ = auth_service
        _, token = auth.register_patient("PAT-LOGOUT", "1234")

        assert auth.validate_session(token.token) is not None

        auth.logout(token.token)

        assert auth.validate_session(token.token) is None

    def test_pin_validation(self, auth_service):
        """Test PIN format validation."""
        from patient_tracking.auth import AuthenticationError

        auth, _ = auth_service

        # Too short
        with pytest.raises(AuthenticationError):
            auth.register_patient("PAT-SHORT", "123")

        # Too long
        with pytest.raises(AuthenticationError):
            auth.register_patient("PAT-LONG", "123456789")

        # Non-numeric
        with pytest.raises(AuthenticationError):
            auth.register_patient("PAT-ALPHA", "abcd")

    def test_patient_id_validation(self, auth_service):
        """Test patient ID format validation."""
        from patient_tracking.auth import AuthenticationError

        auth, _ = auth_service

        # Too short
        with pytest.raises(AuthenticationError):
            auth.register_patient("AB", "1234")

        # Invalid characters
        with pytest.raises(AuthenticationError):
            auth.register_patient("PAT@INVALID!", "1234")


class TestLongitudinalAnalysis:
    """Test longitudinal analysis functionality."""

    @pytest.fixture
    def analyzer_with_data(self):
        """Create analyzer with test patient and scans."""
        from patient_tracking.database import PatientDatabase
        from patient_tracking.longitudinal import LongitudinalAnalyzer
        from patient_tracking.models import Scan

        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)

        db = PatientDatabase(db_path=db_path)
        analyzer = LongitudinalAnalyzer(db)

        # Create patient with scans showing growth
        patient = db.create_patient("PAT-ANALYSIS", "hash")

        scans_data = [
            (datetime.now() - timedelta(days=180), 1000.0),  # Baseline
            (datetime.now() - timedelta(days=90), 1200.0),   # +20%
            (datetime.now(), 1500.0),                        # +50% total
        ]

        scans = []
        for i, (date, volume) in enumerate(scans_data):
            scan = Scan(
                patient_db_id=patient.id,
                scan_id=f"SCAN-ANAL-{i}",
                scan_date=date,
                predicted_class="glioma",
                prediction_confidence=0.9,
                tumor_volume_mm3=volume
            )
            scans.append(db.create_scan(scan))

        yield analyzer, db, patient, scans, db_path

        os.unlink(db_path)

    def test_calculate_volume_change(self, analyzer_with_data):
        """Test volume change calculation."""
        analyzer, db, patient, scans, _ = analyzer_with_data

        volume_change = analyzer.calculate_volume_change(scans[0], scans[2])

        assert volume_change.absolute_change_mm3 == 500.0
        assert volume_change.percent_change == 50.0
        assert volume_change.days_between == 180

    def test_classify_progression_growing(self, analyzer_with_data):
        """Test progression classification for growing tumor."""
        from patient_tracking.models import ProgressionStatus

        analyzer, db, patient, scans, _ = analyzer_with_data

        volume_change = analyzer.calculate_volume_change(scans[0], scans[2])
        status = analyzer.classify_progression(volume_change)

        assert status == ProgressionStatus.GROWING

    def test_classify_progression_stable(self):
        """Test progression classification for stable tumor."""
        from patient_tracking.models import ProgressionStatus, VolumeChange
        from patient_tracking.longitudinal import LongitudinalAnalyzer
        from patient_tracking.database import PatientDatabase

        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)

        try:
            db = PatientDatabase(db_path=db_path)
            analyzer = LongitudinalAnalyzer(db)

            # Simulate stable disease (10% change)
            volume_change = VolumeChange(
                absolute_change_mm3=100.0,
                percent_change=10.0,
                growth_rate_mm3_per_month=11.1,
                days_between=270
            )

            status = analyzer.classify_progression(volume_change)
            assert status == ProgressionStatus.STABLE
        finally:
            os.unlink(db_path)

    def test_classify_progression_shrinking(self):
        """Test progression classification for shrinking tumor."""
        from patient_tracking.models import ProgressionStatus, VolumeChange
        from patient_tracking.longitudinal import LongitudinalAnalyzer
        from patient_tracking.database import PatientDatabase

        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)

        try:
            db = PatientDatabase(db_path=db_path)
            analyzer = LongitudinalAnalyzer(db)

            # Simulate tumor regression (-40% change)
            volume_change = VolumeChange(
                absolute_change_mm3=-400.0,
                percent_change=-40.0,
                growth_rate_mm3_per_month=-44.4,
                days_between=270
            )

            status = analyzer.classify_progression(volume_change)
            assert status == ProgressionStatus.SHRINKING
        finally:
            os.unlink(db_path)

    def test_compare_scans(self, analyzer_with_data):
        """Test scan comparison."""
        analyzer, db, patient, scans, _ = analyzer_with_data

        comparison = analyzer.compare_scans(scans[0].id, scans[2].id)

        assert comparison is not None
        assert comparison.baseline_scan_id == scans[0].id
        assert comparison.followup_scan_id == scans[2].id
        assert comparison.volume_change.percent_change == 50.0

    def test_analyze_trajectory(self, analyzer_with_data):
        """Test full trajectory analysis."""
        analyzer, db, patient, scans, _ = analyzer_with_data

        trajectory = analyzer.analyze_trajectory(patient.id)

        assert trajectory['status'] == 'success'
        assert trajectory['scan_count'] == 3
        assert trajectory['total_percent_change'] == 50.0
        assert 'volume_history' in trajectory

    def test_get_clinical_significance(self, analyzer_with_data):
        """Test clinical significance lookup."""
        from patient_tracking.models import ProgressionStatus

        analyzer, _, _, _, _ = analyzer_with_data

        sig = analyzer.get_clinical_significance(ProgressionStatus.RAPID_GROWTH)

        assert sig['urgency'] == 'high'
        assert 'urgent' in sig['description'].lower()


class TestProgressionClassification:
    """Test RANO-inspired progression thresholds."""

    @pytest.fixture
    def analyzer(self):
        """Create analyzer for testing."""
        from patient_tracking.database import PatientDatabase
        from patient_tracking.longitudinal import LongitudinalAnalyzer

        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)

        db = PatientDatabase(db_path=db_path)
        analyzer = LongitudinalAnalyzer(db)

        yield analyzer, db_path

        os.unlink(db_path)

    def test_rapid_growth_threshold(self, analyzer):
        """Test >= 100% is classified as rapid growth."""
        from patient_tracking.models import ProgressionStatus, VolumeChange

        analyzer_obj, _ = analyzer

        vc = VolumeChange(
            absolute_change_mm3=1000.0,
            percent_change=100.0,
            growth_rate_mm3_per_month=333.3,
            days_between=90
        )

        status = analyzer_obj.classify_progression(vc)
        assert status == ProgressionStatus.RAPID_GROWTH

    def test_growing_threshold(self, analyzer):
        """Test >= 25% is classified as growing."""
        from patient_tracking.models import ProgressionStatus, VolumeChange

        analyzer_obj, _ = analyzer

        vc = VolumeChange(
            absolute_change_mm3=300.0,
            percent_change=30.0,
            growth_rate_mm3_per_month=100.0,
            days_between=90
        )

        status = analyzer_obj.classify_progression(vc)
        assert status == ProgressionStatus.GROWING

    def test_partial_response_threshold(self, analyzer):
        """Test <= -50% is classified as partial response."""
        from patient_tracking.models import ProgressionStatus, VolumeChange

        analyzer_obj, _ = analyzer

        vc = VolumeChange(
            absolute_change_mm3=-600.0,
            percent_change=-60.0,
            growth_rate_mm3_per_month=-200.0,
            days_between=90
        )

        status = analyzer_obj.classify_progression(vc)
        assert status == ProgressionStatus.PARTIAL_RESPONSE


class TestVolumeChange:
    """Test VolumeChange calculations."""

    def test_volume_change_to_dict(self):
        """Test VolumeChange serialization."""
        from patient_tracking.models import VolumeChange

        vc = VolumeChange(
            absolute_change_mm3=300.0,
            percent_change=20.0,
            growth_rate_mm3_per_month=100.0,
            days_between=90,
            doubling_time_days=450.0
        )

        d = vc.to_dict()

        assert d['absolute_change_mm3'] == 300.0
        assert d['percent_change'] == 20.0
        assert d['doubling_time_days'] == 450.0


class TestPatientModels:
    """Test data model functionality."""

    def test_patient_to_dict(self):
        """Test Patient serialization."""
        from patient_tracking.models import Patient

        patient = Patient(
            id=1,
            patient_id="PAT-001",
            pin_hash="hash",
            created_at=datetime(2024, 1, 1),
            metadata={"study": "test"}
        )

        d = patient.to_dict()

        assert d['patient_id'] == "PAT-001"
        assert 'pin_hash' not in d  # Should not expose hash
        assert d['metadata'] == {"study": "test"}

    def test_scan_to_dict(self):
        """Test Scan serialization."""
        from patient_tracking.models import Scan

        scan = Scan(
            id=1,
            patient_db_id=1,
            scan_id="SCAN-001",
            scan_date=datetime(2024, 1, 1),
            predicted_class="glioma",
            prediction_confidence=0.95,
            tumor_volume_mm3=1500.0,
            tumor_dimensions_a_mm=20.0,
            tumor_dimensions_b_mm=15.0,
            tumor_dimensions_c_mm=10.0
        )

        d = scan.to_dict()

        assert d['scan_id'] == "SCAN-001"
        assert d['predicted_class'] == "glioma"
        assert d['tumor_volume_mm3'] == 1500.0
        assert d['tumor_dimensions']['a_mm'] == 20.0

    def test_session_token_expiry(self):
        """Test SessionToken expiry check."""
        from patient_tracking.models import SessionToken

        # Not expired
        valid_token = SessionToken(
            token="abc",
            patient_db_id=1,
            patient_id="PAT-001",
            created_at=datetime.now(),
            expires_at=datetime.now() + timedelta(hours=24)
        )
        assert not valid_token.is_expired()

        # Expired
        expired_token = SessionToken(
            token="xyz",
            patient_db_id=1,
            patient_id="PAT-001",
            created_at=datetime.now() - timedelta(hours=48),
            expires_at=datetime.now() - timedelta(hours=24)
        )
        assert expired_token.is_expired()


class TestPromptBuilder:
    """Test progression prompt generation."""

    def test_build_progression_prompt(self):
        """Test progression prompt building."""
        from patient_tracking.progression_prompts import ProgressionPromptBuilder
        from patient_tracking.models import Scan, ScanComparison, VolumeChange, ProgressionStatus

        builder = ProgressionPromptBuilder()

        baseline = Scan(
            patient_db_id=1,
            scan_id="SCAN-B",
            scan_date=datetime(2024, 1, 1),
            predicted_class="glioma",
            prediction_confidence=0.9,
            tumor_volume_mm3=1000.0,
            tumor_dimensions_a_mm=10.0,
            tumor_dimensions_b_mm=10.0,
            tumor_dimensions_c_mm=10.0
        )

        followup = Scan(
            patient_db_id=1,
            scan_id="SCAN-F",
            scan_date=datetime(2024, 6, 1),
            predicted_class="glioma",
            prediction_confidence=0.88,
            tumor_volume_mm3=1300.0,
            tumor_dimensions_a_mm=12.0,
            tumor_dimensions_b_mm=11.0,
            tumor_dimensions_c_mm=11.0
        )

        comparison = ScanComparison(
            patient_db_id=1,
            baseline_scan_id=1,
            followup_scan_id=2,
            volume_change=VolumeChange(
                absolute_change_mm3=300.0,
                percent_change=30.0,
                growth_rate_mm3_per_month=60.0,
                days_between=150
            ),
            progression_status=ProgressionStatus.GROWING
        )

        prompt = builder.build_progression_prompt(baseline, followup, comparison)

        assert "glioma" in prompt.lower()
        assert "1000" in prompt or "1,000" in prompt
        assert "1300" in prompt or "1,300" in prompt
        assert "+30" in prompt
        assert "GROWING" in prompt


class Test2D3DProgressionClassification:
    """Test 2D/3D-aware progression classification."""

    @pytest.fixture
    def analyzer_with_mixed_scans(self):
        """Create analyzer with mixed 2D and 3D scans."""
        from patient_tracking.database import PatientDatabase
        from patient_tracking.longitudinal import LongitudinalAnalyzer
        from patient_tracking.models import Scan

        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)

        db = PatientDatabase(db_path=db_path)
        analyzer = LongitudinalAnalyzer(db)

        patient = db.create_patient("PAT-MIXED", "hash")

        # Create 2D baseline scan
        scan_2d = Scan(
            patient_db_id=patient.id,
            scan_id="SCAN-2D-001",
            scan_date=datetime.now() - timedelta(days=90),
            predicted_class="glioma",
            prediction_confidence=0.85,
            tumor_volume_mm3=1000.0,
            is_3d=False
        )
        saved_2d = db.create_scan(scan_2d)

        # Create 3D follow-up scan
        scan_3d = Scan(
            patient_db_id=patient.id,
            scan_id="SCAN-3D-001",
            scan_date=datetime.now(),
            predicted_class="glioma",
            prediction_confidence=0.92,
            tumor_volume_mm3=1500.0,
            is_3d=True,
            voxel_spacing=[1.0, 1.0, 1.0]
        )
        saved_3d = db.create_scan(scan_3d)

        yield analyzer, db, patient, saved_2d, saved_3d, db_path

        os.unlink(db_path)

    @pytest.fixture
    def analyzer_with_3d_scans(self):
        """Create analyzer with two 3D scans."""
        from patient_tracking.database import PatientDatabase
        from patient_tracking.longitudinal import LongitudinalAnalyzer
        from patient_tracking.models import Scan

        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)

        db = PatientDatabase(db_path=db_path)
        analyzer = LongitudinalAnalyzer(db)

        patient = db.create_patient("PAT-3D", "hash")

        # Create 3D baseline scan
        scan_3d_base = Scan(
            patient_db_id=patient.id,
            scan_id="SCAN-3D-BASE",
            scan_date=datetime.now() - timedelta(days=90),
            predicted_class="glioma",
            prediction_confidence=0.88,
            tumor_volume_mm3=1000.0,
            is_3d=True,
            voxel_spacing=[1.0, 1.0, 1.0]
        )
        saved_base = db.create_scan(scan_3d_base)

        # Create 3D follow-up scan with increased volume
        scan_3d_follow = Scan(
            patient_db_id=patient.id,
            scan_id="SCAN-3D-FOLLOW",
            scan_date=datetime.now(),
            predicted_class="glioma",
            prediction_confidence=0.91,
            tumor_volume_mm3=1400.0,  # 40% increase
            is_3d=True,
            voxel_spacing=[1.0, 1.0, 1.0]
        )
        saved_follow = db.create_scan(scan_3d_follow)

        yield analyzer, db, patient, saved_base, saved_follow, db_path

        os.unlink(db_path)

    def test_3d_to_3d_comparison_is_volumetric(self, analyzer_with_3d_scans):
        """Test that 3D→3D comparison uses volumetric_3d method."""
        from patient_tracking.models import ProgressionStatus, ComparisonMethod

        analyzer, db, patient, baseline, followup, _ = analyzer_with_3d_scans

        comparison = analyzer.compare_scans(baseline.id, followup.id, save_comparison=False)

        assert comparison is not None
        assert comparison.metadata is not None
        assert comparison.metadata.is_3d_baseline is True
        assert comparison.metadata.is_3d_followup is True
        assert comparison.metadata.mixed_dimensionality is False
        assert comparison.metadata.comparison_method == ComparisonMethod.VOLUMETRIC_3D
        # 40% increase should be GROWING
        assert comparison.progression_status == ProgressionStatus.GROWING

    def test_2d_to_2d_comparison_is_proxy(self, analyzer_with_mixed_scans):
        """Test that 2D→2D comparison uses proxy_2d method."""
        from patient_tracking.models import Scan, ComparisonMethod

        analyzer, db, patient, scan_2d, _, db_path = analyzer_with_mixed_scans

        # Create another 2D scan for comparison
        scan_2d_follow = Scan(
            patient_db_id=patient.id,
            scan_id="SCAN-2D-002",
            scan_date=datetime.now() - timedelta(days=30),
            predicted_class="glioma",
            prediction_confidence=0.87,
            tumor_volume_mm3=1100.0,
            is_3d=False
        )
        saved_2d_follow = db.create_scan(scan_2d_follow)

        comparison = analyzer.compare_scans(scan_2d.id, saved_2d_follow.id, save_comparison=False)

        assert comparison is not None
        assert comparison.metadata is not None
        assert comparison.metadata.is_3d_baseline is False
        assert comparison.metadata.is_3d_followup is False
        assert comparison.metadata.mixed_dimensionality is False
        assert comparison.metadata.comparison_method == ComparisonMethod.PROXY_2D
        # Should have warning about 2D proxy/proxies
        assert any("2D" in w and "prox" in w.lower() for w in comparison.metadata.warnings)

    def test_mixed_2d_3d_returns_unknown_status(self, analyzer_with_mixed_scans):
        """Test that mixed 2D↔3D comparison returns UNKNOWN status with warning."""
        from patient_tracking.models import ProgressionStatus, ComparisonMethod

        analyzer, db, patient, scan_2d, scan_3d, _ = analyzer_with_mixed_scans

        comparison = analyzer.compare_scans(scan_2d.id, scan_3d.id, save_comparison=False)

        assert comparison is not None
        assert comparison.metadata is not None
        assert comparison.metadata.is_3d_baseline is False  # 2D baseline
        assert comparison.metadata.is_3d_followup is True    # 3D followup
        assert comparison.metadata.mixed_dimensionality is True
        assert comparison.metadata.comparison_method == ComparisonMethod.MIXED_UNRELIABLE
        # Must return UNKNOWN for mixed comparisons
        assert comparison.progression_status == ProgressionStatus.UNKNOWN
        # Must have warning about mixed dimensionality
        assert any("WARNING" in w and "2D and 3D" in w for w in comparison.metadata.warnings)

    def test_comparison_metadata_in_to_dict(self, analyzer_with_mixed_scans):
        """Test that metadata is included in to_dict() output."""
        analyzer, db, patient, scan_2d, scan_3d, _ = analyzer_with_mixed_scans

        comparison = analyzer.compare_scans(scan_2d.id, scan_3d.id, save_comparison=False)
        result = comparison.to_dict()

        assert 'metadata' in result
        assert result['metadata']['is_3d_baseline'] is False
        assert result['metadata']['is_3d_followup'] is True
        assert result['metadata']['mixed_dimensionality'] is True
        assert 'warnings' in result['metadata']
        assert len(result['metadata']['warnings']) > 0

    def test_trajectory_with_mixed_scans_has_warnings(self, analyzer_with_mixed_scans):
        """Test that trajectory analysis includes dimensionality warnings."""
        analyzer, db, patient, scan_2d, scan_3d, _ = analyzer_with_mixed_scans

        trajectory = analyzer.analyze_trajectory(patient.id)

        assert trajectory['status'] == 'success'
        assert 'dimensionality' in trajectory
        assert trajectory['dimensionality']['num_2d_scans'] == 1
        assert trajectory['dimensionality']['num_3d_scans'] == 1
        assert trajectory['dimensionality']['has_mixed_scans'] is True
        assert 'warnings' in trajectory
        assert any("mixed" in w.lower() for w in trajectory['warnings'])

    def test_volume_history_includes_is_3d_flag(self, analyzer_with_mixed_scans):
        """Test that volume history includes is_3d flag for each scan."""
        analyzer, db, patient, scan_2d, scan_3d, _ = analyzer_with_mixed_scans

        trajectory = analyzer.analyze_trajectory(patient.id)

        assert trajectory['status'] == 'success'
        assert 'volume_history' in trajectory
        assert len(trajectory['volume_history']) == 2

        # Check that is_3d is present for each scan
        for entry in trajectory['volume_history']:
            assert 'is_3d' in entry

    def test_deterministic_scan_ordering(self):
        """Test that scans with same date are ordered deterministically by id."""
        from patient_tracking.database import PatientDatabase
        from patient_tracking.models import Scan

        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)

        try:
            db = PatientDatabase(db_path=db_path)
            patient = db.create_patient("PAT-ORDER", "hash")

            same_date = datetime.now()

            # Create multiple scans with the same date
            for i in range(5):
                scan = Scan(
                    patient_db_id=patient.id,
                    scan_id=f"SCAN-SAME-{i}",
                    scan_date=same_date,
                    predicted_class="glioma",
                    prediction_confidence=0.9,
                    tumor_volume_mm3=1000.0 + i * 100
                )
                db.create_scan(scan)

            # Get scans multiple times - should always return same order
            scans1 = db.get_patient_scans(patient.id)
            scans2 = db.get_patient_scans(patient.id)

            assert len(scans1) == 5
            assert len(scans2) == 5

            # Order should be deterministic (by id when dates are equal)
            for i in range(5):
                assert scans1[i].id == scans2[i].id
                assert scans1[i].scan_id == scans2[i].scan_id

        finally:
            os.unlink(db_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
