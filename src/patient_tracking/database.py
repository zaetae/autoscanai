#!/usr/bin/env python3
"""
Patient Tracking Database Layer

SQLite database operations for patient tracking system.
Handles schema initialization, CRUD operations, and data retrieval.

Author: AutoScanAI Team
"""

import sqlite3
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any
from contextlib import contextmanager

from .models import (
    Patient, Scan, ScanComparison, VolumeChange,
    ProgressionStatus, PatientTrajectory
)


# Default database location
DEFAULT_DB_PATH = Path(__file__).parent.parent.parent / "data" / "autoscanai_patients.db"


def _make_json_serializable(obj):
    """
    Recursively convert numpy types to native Python types for JSON serialization.

    Args:
        obj: Any object that may contain numpy types

    Returns:
        Object with numpy types converted to native Python types
    """
    try:
        import numpy as np
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: _make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [_make_json_serializable(item) for item in obj]
        return obj
    except ImportError:
        return obj


class PatientDatabase:
    """
    SQLite database layer for patient tracking.

    Thread-safe database operations with connection pooling.
    Automatically initializes schema on first use.
    """

    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize database connection.

        Args:
            db_path: Path to SQLite database file. Defaults to data/autoscanai_patients.db
        """
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _get_connection(self):
        """Get database connection with automatic cleanup."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self):
        """Initialize database schema if not exists."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Patients table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS patients (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id VARCHAR(50) UNIQUE NOT NULL,
                    pin_hash VARCHAR(256) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    metadata JSON
                )
            """)

            # Scans table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_db_id INTEGER NOT NULL REFERENCES patients(id),
                    scan_id VARCHAR(100) UNIQUE NOT NULL,
                    scan_date TIMESTAMP NOT NULL,
                    predicted_class VARCHAR(50),
                    prediction_confidence FLOAT,
                    tumor_volume_mm3 FLOAT DEFAULT 0,
                    tumor_dimensions_a_mm FLOAT DEFAULT 0,
                    tumor_dimensions_b_mm FLOAT DEFAULT 0,
                    tumor_dimensions_c_mm FLOAT DEFAULT 0,
                    centroid_x FLOAT DEFAULT 0,
                    centroid_y FLOAT DEFAULT 0,
                    centroid_z FLOAT DEFAULT 0,
                    output_dir VARCHAR(500),
                    medical_explanation TEXT,
                    raw_result JSON,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Scan comparisons table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS scan_comparisons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_db_id INTEGER NOT NULL REFERENCES patients(id),
                    baseline_scan_id INTEGER NOT NULL REFERENCES scans(id),
                    followup_scan_id INTEGER NOT NULL REFERENCES scans(id),
                    volume_change_mm3 FLOAT,
                    volume_change_percent FLOAT,
                    growth_rate_mm3_per_month FLOAT,
                    days_between INTEGER,
                    doubling_time_days FLOAT,
                    progression_status VARCHAR(50),
                    progression_explanation TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(baseline_scan_id, followup_scan_id)
                )
            """)

            # Create indexes for common queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_scans_patient
                ON scans(patient_db_id)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_scans_date
                ON scans(scan_date)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_comparisons_patient
                ON scan_comparisons(patient_db_id)
            """)

            # Safe migration: Add 3D scan columns if they don't exist
            # Check existing columns first
            cursor.execute("PRAGMA table_info(scans)")
            existing_columns = {row[1] for row in cursor.fetchall()}

            new_columns = [
                ("is_3d", "BOOLEAN DEFAULT 0"),
                ("modality", "VARCHAR(50)"),
                ("voxel_spacing_json", "JSON"),
                ("affine_json", "JSON"),
                ("nifti_path", "VARCHAR(500)")
            ]

            for col_name, col_def in new_columns:
                if col_name not in existing_columns:
                    try:
                        cursor.execute(f"ALTER TABLE scans ADD COLUMN {col_name} {col_def}")
                    except Exception as e:
                        # Column might already exist in some edge cases
                        pass

    # =====================================================================
    # PATIENT OPERATIONS
    # =====================================================================

    def create_patient(self, patient_id: str, pin_hash: str, metadata: Optional[Dict] = None) -> Patient:
        """
        Create a new patient record.

        Args:
            patient_id: Human-readable patient identifier
            pin_hash: Bcrypt-hashed PIN
            metadata: Optional additional patient info

        Returns:
            Created Patient object with database ID

        Raises:
            sqlite3.IntegrityError: If patient_id already exists
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO patients (patient_id, pin_hash, metadata)
                VALUES (?, ?, ?)
                """,
                (patient_id, pin_hash, json.dumps(metadata or {}))
            )
            db_id = cursor.lastrowid

        return Patient(
            id=db_id,
            patient_id=patient_id,
            pin_hash=pin_hash,
            created_at=datetime.now(),
            metadata=metadata or {}
        )

    def get_patient_by_id(self, patient_id: str) -> Optional[Patient]:
        """
        Get patient by human-readable ID.

        Args:
            patient_id: Human-readable patient identifier (e.g., "PAT-2024-001")

        Returns:
            Patient object or None if not found
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM patients WHERE patient_id = ?",
                (patient_id,)
            )
            row = cursor.fetchone()

        if row is None:
            return None

        return self._row_to_patient(row)

    def get_patient_by_db_id(self, db_id: int) -> Optional[Patient]:
        """
        Get patient by database ID.

        Args:
            db_id: Database primary key

        Returns:
            Patient object or None if not found
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM patients WHERE id = ?",
                (db_id,)
            )
            row = cursor.fetchone()

        if row is None:
            return None

        return self._row_to_patient(row)

    def update_patient_metadata(self, patient_id: str, metadata: Dict) -> bool:
        """
        Update patient metadata.

        Args:
            patient_id: Human-readable patient identifier
            metadata: New metadata dictionary (merged with existing)

        Returns:
            True if update successful, False if patient not found
        """
        patient = self.get_patient_by_id(patient_id)
        if patient is None:
            return False

        merged_metadata = {**patient.metadata, **metadata}

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE patients SET metadata = ? WHERE patient_id = ?",
                (json.dumps(merged_metadata), patient_id)
            )
            return cursor.rowcount > 0

    def _row_to_patient(self, row: sqlite3.Row) -> Patient:
        """Convert database row to Patient object."""
        return Patient(
            id=row['id'],
            patient_id=row['patient_id'],
            pin_hash=row['pin_hash'],
            created_at=datetime.fromisoformat(row['created_at']) if row['created_at'] else None,
            metadata=json.loads(row['metadata']) if row['metadata'] else {}
        )

    # =====================================================================
    # SCAN OPERATIONS
    # =====================================================================

    def create_scan(self, scan: Scan) -> Scan:
        """
        Create a new scan record.

        Args:
            scan: Scan object to save (id will be ignored)

        Returns:
            Scan object with database ID populated

        Raises:
            sqlite3.IntegrityError: If scan_id already exists
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO scans (
                    patient_db_id, scan_id, scan_date, predicted_class, prediction_confidence,
                    tumor_volume_mm3, tumor_dimensions_a_mm, tumor_dimensions_b_mm, tumor_dimensions_c_mm,
                    centroid_x, centroid_y, centroid_z,
                    output_dir, medical_explanation, raw_result,
                    is_3d, modality, voxel_spacing_json, affine_json, nifti_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scan.patient_db_id,
                    scan.scan_id,
                    scan.scan_date.isoformat() if scan.scan_date else None,
                    scan.predicted_class,
                    scan.prediction_confidence,
                    scan.tumor_volume_mm3,
                    scan.tumor_dimensions_a_mm,
                    scan.tumor_dimensions_b_mm,
                    scan.tumor_dimensions_c_mm,
                    scan.centroid_x,
                    scan.centroid_y,
                    scan.centroid_z,
                    scan.output_dir,
                    scan.medical_explanation,
                    json.dumps(_make_json_serializable(scan.raw_result)) if scan.raw_result else None,
                    # 3D fields
                    1 if scan.is_3d else 0,
                    scan.modality,
                    json.dumps(_make_json_serializable(scan.voxel_spacing)) if scan.voxel_spacing else None,
                    json.dumps(_make_json_serializable(scan.affine)) if scan.affine else None,
                    scan.nifti_path
                )
            )
            scan.id = cursor.lastrowid

        return scan

    def get_scan_by_id(self, scan_id: str) -> Optional[Scan]:
        """
        Get scan by unique scan ID.

        Args:
            scan_id: Unique scan identifier

        Returns:
            Scan object or None if not found
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM scans WHERE scan_id = ?",
                (scan_id,)
            )
            row = cursor.fetchone()

        if row is None:
            return None

        return self._row_to_scan(row)

    def get_scan_by_db_id(self, db_id: int) -> Optional[Scan]:
        """
        Get scan by database ID.

        Args:
            db_id: Database primary key

        Returns:
            Scan object or None if not found
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM scans WHERE id = ?",
                (db_id,)
            )
            row = cursor.fetchone()

        if row is None:
            return None

        return self._row_to_scan(row)

    def get_patient_scans(
        self,
        patient_db_id: int,
        order_by: str = "scan_date",
        ascending: bool = True,
        limit: Optional[int] = None
    ) -> List[Scan]:
        """
        Get all scans for a patient.

        Args:
            patient_db_id: Patient database ID
            order_by: Column to sort by (scan_date, created_at, tumor_volume_mm3)
            ascending: Sort direction
            limit: Maximum number of results

        Returns:
            List of Scan objects
        """
        valid_columns = {'scan_date', 'created_at', 'tumor_volume_mm3', 'prediction_confidence'}
        if order_by not in valid_columns:
            order_by = 'scan_date'

        direction = "ASC" if ascending else "DESC"

        # Use secondary sort by id for deterministic ordering when dates are equal
        query = f"""
            SELECT * FROM scans
            WHERE patient_db_id = ?
            ORDER BY {order_by} {direction}, id {direction}
        """

        if limit:
            query += f" LIMIT {int(limit)}"

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, (patient_db_id,))
            rows = cursor.fetchall()

        return [self._row_to_scan(row) for row in rows]

    def get_latest_scan(self, patient_db_id: int) -> Optional[Scan]:
        """Get the most recent scan for a patient."""
        scans = self.get_patient_scans(patient_db_id, order_by="scan_date", ascending=False, limit=1)
        return scans[0] if scans else None

    def _row_to_scan(self, row: sqlite3.Row) -> Scan:
        """Convert database row to Scan object."""
        # Safe access for 3D columns (may not exist in older databases)
        row_keys = row.keys() if hasattr(row, 'keys') else []

        # Parse 3D fields with safe fallbacks
        is_3d = bool(row['is_3d']) if 'is_3d' in row_keys else False
        modality = row['modality'] if 'modality' in row_keys else None
        voxel_spacing = None
        affine = None
        nifti_path = None

        if 'voxel_spacing_json' in row_keys and row['voxel_spacing_json']:
            try:
                voxel_spacing = json.loads(row['voxel_spacing_json'])
            except (json.JSONDecodeError, TypeError):
                pass

        if 'affine_json' in row_keys and row['affine_json']:
            try:
                affine = json.loads(row['affine_json'])
            except (json.JSONDecodeError, TypeError):
                pass

        if 'nifti_path' in row_keys:
            nifti_path = row['nifti_path']

        return Scan(
            id=row['id'],
            patient_db_id=row['patient_db_id'],
            scan_id=row['scan_id'],
            scan_date=datetime.fromisoformat(row['scan_date']) if row['scan_date'] else None,
            predicted_class=row['predicted_class'],
            prediction_confidence=row['prediction_confidence'] or 0.0,
            tumor_volume_mm3=row['tumor_volume_mm3'] or 0.0,
            tumor_dimensions_a_mm=row['tumor_dimensions_a_mm'] or 0.0,
            tumor_dimensions_b_mm=row['tumor_dimensions_b_mm'] or 0.0,
            tumor_dimensions_c_mm=row['tumor_dimensions_c_mm'] or 0.0,
            centroid_x=row['centroid_x'] or 0.0,
            centroid_y=row['centroid_y'] or 0.0,
            centroid_z=row['centroid_z'] or 0.0,
            output_dir=row['output_dir'],
            medical_explanation=row['medical_explanation'],
            raw_result=json.loads(row['raw_result']) if row['raw_result'] else None,
            # 3D fields
            is_3d=is_3d,
            modality=modality,
            voxel_spacing=voxel_spacing,
            affine=affine,
            nifti_path=nifti_path
        )

    # =====================================================================
    # SCAN COMPARISON OPERATIONS
    # =====================================================================

    def create_comparison(self, comparison: ScanComparison) -> ScanComparison:
        """
        Create a new scan comparison record.

        Args:
            comparison: ScanComparison object to save

        Returns:
            ScanComparison object with database ID populated
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO scan_comparisons (
                    patient_db_id, baseline_scan_id, followup_scan_id,
                    volume_change_mm3, volume_change_percent, growth_rate_mm3_per_month,
                    days_between, doubling_time_days,
                    progression_status, progression_explanation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    comparison.patient_db_id,
                    comparison.baseline_scan_id,
                    comparison.followup_scan_id,
                    comparison.volume_change.absolute_change_mm3,
                    comparison.volume_change.percent_change,
                    comparison.volume_change.growth_rate_mm3_per_month,
                    comparison.volume_change.days_between,
                    comparison.volume_change.doubling_time_days,
                    comparison.progression_status.value,
                    comparison.progression_explanation
                )
            )
            comparison.id = cursor.lastrowid

        return comparison

    def get_comparison(self, baseline_scan_id: int, followup_scan_id: int) -> Optional[ScanComparison]:
        """
        Get existing comparison between two scans.

        Args:
            baseline_scan_id: Baseline scan database ID
            followup_scan_id: Follow-up scan database ID

        Returns:
            ScanComparison object or None if not found
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT * FROM scan_comparisons
                WHERE baseline_scan_id = ? AND followup_scan_id = ?
                """,
                (baseline_scan_id, followup_scan_id)
            )
            row = cursor.fetchone()

        if row is None:
            return None

        return self._row_to_comparison(row)

    def get_patient_comparisons(self, patient_db_id: int) -> List[ScanComparison]:
        """
        Get all comparisons for a patient.

        Args:
            patient_db_id: Patient database ID

        Returns:
            List of ScanComparison objects
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT * FROM scan_comparisons
                WHERE patient_db_id = ?
                ORDER BY created_at DESC
                """,
                (patient_db_id,)
            )
            rows = cursor.fetchall()

        return [self._row_to_comparison(row) for row in rows]

    def update_comparison_explanation(self, comparison_id: int, explanation: str) -> bool:
        """
        Update progression explanation for a comparison.

        Args:
            comparison_id: Comparison database ID
            explanation: New explanation text

        Returns:
            True if update successful
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE scan_comparisons SET progression_explanation = ? WHERE id = ?",
                (explanation, comparison_id)
            )
            return cursor.rowcount > 0

    def _row_to_comparison(self, row: sqlite3.Row) -> ScanComparison:
        """Convert database row to ScanComparison object."""
        volume_change = VolumeChange(
            absolute_change_mm3=row['volume_change_mm3'] or 0.0,
            percent_change=row['volume_change_percent'] or 0.0,
            growth_rate_mm3_per_month=row['growth_rate_mm3_per_month'] or 0.0,
            days_between=row['days_between'] or 0,
            doubling_time_days=row['doubling_time_days']
        )

        return ScanComparison(
            id=row['id'],
            patient_db_id=row['patient_db_id'],
            baseline_scan_id=row['baseline_scan_id'],
            followup_scan_id=row['followup_scan_id'],
            volume_change=volume_change,
            progression_status=ProgressionStatus(row['progression_status']) if row['progression_status'] else ProgressionStatus.UNKNOWN,
            progression_explanation=row['progression_explanation']
        )

    # =====================================================================
    # TRAJECTORY / LONGITUDINAL ANALYSIS
    # =====================================================================

    def get_patient_trajectory(self, patient_db_id: int) -> Optional[PatientTrajectory]:
        """
        Get complete longitudinal trajectory for a patient.

        Args:
            patient_db_id: Patient database ID

        Returns:
            PatientTrajectory object with all scans and comparisons
        """
        patient = self.get_patient_by_db_id(patient_db_id)
        if patient is None:
            return None

        scans = self.get_patient_scans(patient_db_id, order_by="scan_date", ascending=True)
        comparisons = self.get_patient_comparisons(patient_db_id)

        # Determine overall trend
        overall_trend = "unknown"
        latest_status = ProgressionStatus.UNKNOWN

        if comparisons:
            # Use most recent comparison
            latest_comparison = max(comparisons, key=lambda c: c.id)
            latest_status = latest_comparison.progression_status

            # Calculate overall trend
            growing_count = sum(1 for c in comparisons if c.progression_status in [ProgressionStatus.GROWING, ProgressionStatus.RAPID_GROWTH])
            shrinking_count = sum(1 for c in comparisons if c.progression_status in [ProgressionStatus.SHRINKING, ProgressionStatus.PARTIAL_RESPONSE])
            stable_count = sum(1 for c in comparisons if c.progression_status == ProgressionStatus.STABLE)

            if growing_count > shrinking_count and growing_count > stable_count:
                overall_trend = "progressive"
            elif shrinking_count > growing_count and shrinking_count > stable_count:
                overall_trend = "responding"
            elif stable_count >= growing_count and stable_count >= shrinking_count:
                overall_trend = "stable"

        return PatientTrajectory(
            patient=patient,
            scans=scans,
            comparisons=comparisons,
            overall_trend=overall_trend,
            latest_status=latest_status
        )

    # =====================================================================
    # UTILITY METHODS
    # =====================================================================

    def patient_exists(self, patient_id: str) -> bool:
        """Check if patient with given ID exists."""
        return self.get_patient_by_id(patient_id) is not None

    def get_scan_count(self, patient_db_id: int) -> int:
        """Get total number of scans for a patient."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT COUNT(*) FROM scans WHERE patient_db_id = ?",
                (patient_db_id,)
            )
            return cursor.fetchone()[0]

    def delete_patient(self, patient_id: str) -> bool:
        """
        Delete patient and all associated data.

        WARNING: This permanently deletes all patient data including scans and comparisons.

        Args:
            patient_id: Human-readable patient identifier

        Returns:
            True if deletion successful
        """
        patient = self.get_patient_by_id(patient_id)
        if patient is None:
            return False

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Delete comparisons first (foreign key)
            cursor.execute(
                "DELETE FROM scan_comparisons WHERE patient_db_id = ?",
                (patient.id,)
            )

            # Delete scans
            cursor.execute(
                "DELETE FROM scans WHERE patient_db_id = ?",
                (patient.id,)
            )

            # Delete patient
            cursor.execute(
                "DELETE FROM patients WHERE id = ?",
                (patient.id,)
            )

            return cursor.rowcount > 0
