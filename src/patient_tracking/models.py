#!/usr/bin/env python3
"""
Patient Tracking Data Models

Dataclasses for Patient, Scan, VolumeChange, and related entities.
These models are used throughout the patient tracking system.

Author: AutoScanAI Team
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any, List
from enum import Enum


class ProgressionStatus(Enum):
    """RANO-inspired progression classification."""
    RAPID_GROWTH = "rapid_growth"   # >= +100% volume change
    GROWING = "growing"             # >= +25% volume change
    STABLE = "stable"               # -25% to +25% volume change
    SHRINKING = "shrinking"         # <= -25% volume change
    PARTIAL_RESPONSE = "partial_response"  # <= -50% volume change
    UNKNOWN = "unknown"             # Insufficient data


class TriageLevel(Enum):
    """Clinical urgency levels."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class Patient:
    """
    Patient entity for tracking MRI scans over time.

    Attributes:
        id: Database primary key (auto-generated)
        patient_id: Human-readable patient identifier (e.g., "PAT-2024-001")
        pin_hash: Bcrypt-hashed PIN for authentication
        created_at: Account creation timestamp
        metadata: Additional patient information (JSON)
    """
    patient_id: str
    pin_hash: str
    id: Optional[int] = None
    created_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (excluding sensitive data)."""
        return {
            'id': self.id,
            'patient_id': self.patient_id,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'metadata': self.metadata
        }


@dataclass
class Scan:
    """
    Individual MRI scan record.

    Attributes:
        id: Database primary key
        patient_db_id: Foreign key to patients table
        scan_id: Unique scan identifier (e.g., "SCAN-2024-001-001")
        scan_date: When the scan was performed
        predicted_class: Tumor classification result
        prediction_confidence: Model confidence (0-1)
        tumor_volume_mm3: Estimated tumor volume in cubic millimeters
        tumor_dimensions_*: ABC dimensions for volume calculation
        centroid_*: Tumor centroid coordinates
        output_dir: Path to scan output files
        medical_explanation: LLM-generated analysis
        raw_result: Full ScanResult as JSON
        is_3d: Whether this is a true 3D volumetric scan
        modality: Scan modality (e.g., 'T1', 'T2', 'FLAIR')
        voxel_spacing: Voxel dimensions in mm (x, y, z)
        affine: 4x4 affine transformation matrix (stored as list)
        nifti_path: Path to the NIfTI volume file
    """
    patient_db_id: int
    scan_id: str
    scan_date: datetime
    predicted_class: str
    prediction_confidence: float

    # Volume metrics
    tumor_volume_mm3: float = 0.0
    tumor_dimensions_a_mm: float = 0.0
    tumor_dimensions_b_mm: float = 0.0
    tumor_dimensions_c_mm: float = 0.0

    # Location metrics
    centroid_x: float = 0.0
    centroid_y: float = 0.0
    centroid_z: float = 0.0

    # Storage
    output_dir: Optional[str] = None
    medical_explanation: Optional[str] = None
    raw_result: Optional[Dict[str, Any]] = None

    # Database fields
    id: Optional[int] = None

    # 3D scan fields (new)
    is_3d: bool = False
    modality: Optional[str] = None
    voxel_spacing: Optional[List[float]] = None  # [x, y, z] in mm
    affine: Optional[List[List[float]]] = None   # 4x4 matrix as nested list
    nifti_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API responses."""
        return {
            'id': self.id,
            'patient_db_id': self.patient_db_id,
            'scan_id': self.scan_id,
            'scan_date': self.scan_date.isoformat() if self.scan_date else None,
            'predicted_class': self.predicted_class,
            'prediction_confidence': self.prediction_confidence,
            'tumor_volume_mm3': self.tumor_volume_mm3,
            'tumor_dimensions': {
                'a_mm': self.tumor_dimensions_a_mm,
                'b_mm': self.tumor_dimensions_b_mm,
                'c_mm': self.tumor_dimensions_c_mm
            },
            'centroid': {
                'x': self.centroid_x,
                'y': self.centroid_y,
                'z': self.centroid_z
            },
            'output_dir': self.output_dir,
            'medical_explanation': self.medical_explanation,
            # 3D fields
            'is_3d': self.is_3d,
            'modality': self.modality,
            'voxel_spacing': self.voxel_spacing,
            'nifti_path': self.nifti_path
        }

    @property
    def tumor_dimensions_mm(self) -> tuple:
        """Return dimensions as tuple (A, B, C)."""
        return (self.tumor_dimensions_a_mm, self.tumor_dimensions_b_mm, self.tumor_dimensions_c_mm)


@dataclass
class VolumeChange:
    """
    Volume change metrics between two scans.

    Attributes:
        absolute_change_mm3: Volume difference (followup - baseline)
        percent_change: Percentage change from baseline
        growth_rate_mm3_per_month: Monthly growth rate
        doubling_time_days: Estimated tumor doubling time (if growing)
        days_between: Number of days between scans
    """
    absolute_change_mm3: float
    percent_change: float
    growth_rate_mm3_per_month: float
    days_between: int
    doubling_time_days: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'absolute_change_mm3': self.absolute_change_mm3,
            'percent_change': self.percent_change,
            'growth_rate_mm3_per_month': self.growth_rate_mm3_per_month,
            'days_between': self.days_between,
            'doubling_time_days': self.doubling_time_days
        }


class ComparisonMethod:
    """Comparison method constants for progression analysis."""
    VOLUMETRIC_3D = "volumetric_3d"      # Both scans are 3D - reliable volume comparison
    PROXY_2D = "proxy_2d"                 # Both scans are 2D - proxy/estimated volumes
    MIXED_UNRELIABLE = "mixed_unreliable" # Mixed 2D/3D - comparison not clinically reliable


@dataclass
class ComparisonMetadata:
    """
    Metadata about a scan comparison for clinical context.

    Provides information about data quality, dimensionality mismatch,
    and any warnings that should be surfaced to clinicians.

    Attributes:
        is_3d_baseline: Whether baseline scan is true 3D volumetric
        is_3d_followup: Whether follow-up scan is true 3D volumetric
        mixed_dimensionality: True if one scan is 2D and other is 3D
        comparison_method: Method used for comparison (volumetric_3d/proxy_2d/mixed_unreliable)
        warnings: List of warning messages about comparison reliability
        baseline_has_volume: Whether baseline has valid tumor volume data
        followup_has_volume: Whether followup has valid tumor volume data
    """
    is_3d_baseline: bool = False
    is_3d_followup: bool = False
    mixed_dimensionality: bool = False
    comparison_method: str = ComparisonMethod.PROXY_2D
    warnings: List[str] = field(default_factory=list)
    baseline_has_volume: bool = True
    followup_has_volume: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API responses."""
        return {
            'is_3d_baseline': self.is_3d_baseline,
            'is_3d_followup': self.is_3d_followup,
            'mixed_dimensionality': self.mixed_dimensionality,
            'comparison_method': self.comparison_method,
            'warnings': self.warnings,
            'baseline_has_volume': self.baseline_has_volume,
            'followup_has_volume': self.followup_has_volume
        }


@dataclass
class ScanComparison:
    """
    Comparison between two scans with progression analysis.

    Attributes:
        id: Database primary key
        patient_db_id: Foreign key to patients table
        baseline_scan_id: Foreign key to baseline scan
        followup_scan_id: Foreign key to follow-up scan
        volume_change: Volume change metrics
        progression_status: RANO-inspired classification
        progression_explanation: LLM-generated progression analysis
        metadata: Comparison metadata with warnings and flags
    """
    patient_db_id: int
    baseline_scan_id: int
    followup_scan_id: int
    volume_change: VolumeChange
    progression_status: ProgressionStatus
    progression_explanation: Optional[str] = None
    metadata: Optional[ComparisonMetadata] = None

    # Database fields
    id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API responses."""
        result = {
            'id': self.id,
            'patient_db_id': self.patient_db_id,
            'baseline_scan_id': self.baseline_scan_id,
            'followup_scan_id': self.followup_scan_id,
            'volume_change': self.volume_change.to_dict(),
            'progression_status': self.progression_status.value,
            'progression_explanation': self.progression_explanation
        }
        if self.metadata:
            result['metadata'] = self.metadata.to_dict()
        return result


@dataclass
class SessionToken:
    """
    Authentication session token.

    Attributes:
        token: Session token string
        patient_db_id: Associated patient database ID
        patient_id: Human-readable patient ID
        created_at: Token creation time
        expires_at: Token expiration time
    """
    token: str
    patient_db_id: int
    patient_id: str
    created_at: datetime
    expires_at: datetime

    def is_expired(self) -> bool:
        """Check if token has expired."""
        return datetime.now() > self.expires_at

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (for API responses)."""
        return {
            'token': self.token,
            'patient_id': self.patient_id,
            'expires_at': self.expires_at.isoformat()
        }


@dataclass
class PatientTrajectory:
    """
    Complete longitudinal analysis for a patient.

    Attributes:
        patient: Patient information
        scans: Chronologically ordered list of scans
        comparisons: All scan comparisons
        overall_trend: Summary of disease trajectory
        latest_status: Most recent progression status
    """
    patient: Patient
    scans: List[Scan] = field(default_factory=list)
    comparisons: List[ScanComparison] = field(default_factory=list)
    overall_trend: str = "unknown"
    latest_status: ProgressionStatus = ProgressionStatus.UNKNOWN

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API responses."""
        return {
            'patient': self.patient.to_dict(),
            'scans': [s.to_dict() for s in self.scans],
            'comparisons': [c.to_dict() for c in self.comparisons],
            'overall_trend': self.overall_trend,
            'latest_status': self.latest_status.value,
            'scan_count': len(self.scans),
            'time_span_days': self._calculate_time_span()
        }

    def _calculate_time_span(self) -> int:
        """Calculate total time span of tracking in days."""
        if len(self.scans) < 2:
            return 0
        sorted_scans = sorted(self.scans, key=lambda s: s.scan_date)
        return (sorted_scans[-1].scan_date - sorted_scans[0].scan_date).days
