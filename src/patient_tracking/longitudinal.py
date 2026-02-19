#!/usr/bin/env python3
"""
Longitudinal Analysis Module

Volume change calculation, progression classification, and trajectory analysis.
Based on RANO (Response Assessment in Neuro-Oncology) criteria.

Author: AutoScanAI Team
"""

import math
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple

from .models import (
    Scan, VolumeChange, ScanComparison, ProgressionStatus, PatientTrajectory,
    ComparisonMetadata, ComparisonMethod
)
from .database import PatientDatabase


# Minimum volume threshold for meaningful comparison (in mm³)
# Below this, volume measurements are considered unreliable
MIN_MEANINGFUL_VOLUME_MM3 = 10.0


# RANO-inspired thresholds for progression classification
THRESHOLDS = {
    'rapid_growth': 100.0,      # >= 100% increase
    'progressive': 25.0,        # >= 25% increase
    'stable_upper': 25.0,       # < 25% increase
    'stable_lower': -25.0,      # > -25% decrease
    'partial_response': -50.0,  # <= -50% decrease
}


class LongitudinalAnalyzer:
    """
    Longitudinal analysis for tumor volume tracking.

    Implements RANO-inspired criteria for:
    - Volume change calculation
    - Progression status classification
    - Growth rate estimation
    - Doubling time calculation
    - Trajectory trend analysis
    """

    def __init__(self, database: PatientDatabase):
        """
        Initialize longitudinal analyzer.

        Args:
            database: PatientDatabase instance for data access
        """
        self.db = database

    # =====================================================================
    # VOLUME CHANGE CALCULATION
    # =====================================================================

    def calculate_volume_change(
        self,
        baseline_scan: Scan,
        followup_scan: Scan
    ) -> VolumeChange:
        """
        Calculate volume change between two scans.

        Args:
            baseline_scan: Earlier scan (reference)
            followup_scan: Later scan (comparison)

        Returns:
            VolumeChange object with all metrics
        """
        baseline_volume = baseline_scan.tumor_volume_mm3
        followup_volume = followup_scan.tumor_volume_mm3

        # Calculate days between scans
        days_between = (followup_scan.scan_date - baseline_scan.scan_date).days

        # Handle edge case of same-day scans
        if days_between <= 0:
            days_between = 1

        # Absolute change
        absolute_change = followup_volume - baseline_volume

        # Percent change (handle zero baseline)
        if baseline_volume > 0:
            percent_change = (absolute_change / baseline_volume) * 100
        else:
            percent_change = 100.0 if followup_volume > 0 else 0.0

        # Growth rate (mm³ per month, assuming 30 days)
        growth_rate_per_month = (absolute_change / days_between) * 30

        # Doubling time (only if growing)
        doubling_time = None
        if followup_volume > baseline_volume and baseline_volume > 0:
            doubling_time = self._calculate_doubling_time(
                baseline_volume, followup_volume, days_between
            )

        return VolumeChange(
            absolute_change_mm3=absolute_change,
            percent_change=percent_change,
            growth_rate_mm3_per_month=growth_rate_per_month,
            days_between=days_between,
            doubling_time_days=doubling_time
        )

    def _calculate_doubling_time(
        self,
        v1: float,
        v2: float,
        days: int
    ) -> Optional[float]:
        """
        Calculate tumor doubling time using exponential growth model.

        Formula: doubling_time = ln(2) / ln(V2/V1) * days

        Args:
            v1: Baseline volume
            v2: Follow-up volume
            days: Days between measurements

        Returns:
            Doubling time in days, or None if not applicable
        """
        if v1 <= 0 or v2 <= v1:
            return None

        try:
            ratio = v2 / v1
            doubling_time = (math.log(2) / math.log(ratio)) * days
            return doubling_time
        except (ValueError, ZeroDivisionError):
            return None

    # =====================================================================
    # 2D/3D DIMENSIONALITY HELPERS
    # =====================================================================

    def _scan_is_3d(self, scan: Scan) -> bool:
        """
        Check if a scan is a true 3D volumetric scan.

        Args:
            scan: Scan to check

        Returns:
            True if scan has 3D volumetric data
        """
        return getattr(scan, 'is_3d', False)

    def _scan_has_valid_volume(self, scan: Scan) -> bool:
        """
        Check if a scan has a valid, meaningful tumor volume.

        Args:
            scan: Scan to check

        Returns:
            True if tumor_volume_mm3 is present and above threshold
        """
        vol = getattr(scan, 'tumor_volume_mm3', 0.0) or 0.0
        return vol >= MIN_MEANINGFUL_VOLUME_MM3

    def _create_comparison_metadata(
        self,
        baseline: Scan,
        followup: Scan
    ) -> ComparisonMetadata:
        """
        Create comparison metadata with dimensionality flags and warnings.

        Args:
            baseline: Baseline scan
            followup: Follow-up scan

        Returns:
            ComparisonMetadata with appropriate flags and warnings
        """
        is_3d_baseline = self._scan_is_3d(baseline)
        is_3d_followup = self._scan_is_3d(followup)
        baseline_has_volume = self._scan_has_valid_volume(baseline)
        followup_has_volume = self._scan_has_valid_volume(followup)

        mixed_dimensionality = is_3d_baseline != is_3d_followup
        warnings = []

        # Determine comparison method
        if is_3d_baseline and is_3d_followup:
            comparison_method = ComparisonMethod.VOLUMETRIC_3D
        elif not is_3d_baseline and not is_3d_followup:
            comparison_method = ComparisonMethod.PROXY_2D
            warnings.append(
                "Both scans are 2D. Volume estimates are proxies derived from "
                "2D slice measurements and may not reflect true tumor volume."
            )
        else:
            comparison_method = ComparisonMethod.MIXED_UNRELIABLE
            warnings.append(
                "WARNING: Comparing 2D and 3D scans. Volume comparison is not "
                "clinically reliable. Recommend comparing scans of the same type."
            )

        # Check for missing volume data
        if not baseline_has_volume:
            warnings.append(
                f"Baseline scan (id={baseline.id}) has no meaningful tumor volume "
                f"(< {MIN_MEANINGFUL_VOLUME_MM3} mm³). Progression analysis may be unreliable."
            )

        if not followup_has_volume:
            warnings.append(
                f"Follow-up scan (id={followup.id}) has no meaningful tumor volume "
                f"(< {MIN_MEANINGFUL_VOLUME_MM3} mm³). Progression analysis may be unreliable."
            )

        return ComparisonMetadata(
            is_3d_baseline=is_3d_baseline,
            is_3d_followup=is_3d_followup,
            mixed_dimensionality=mixed_dimensionality,
            comparison_method=comparison_method,
            warnings=warnings,
            baseline_has_volume=baseline_has_volume,
            followup_has_volume=followup_has_volume
        )

    # =====================================================================
    # PROGRESSION CLASSIFICATION
    # =====================================================================

    def classify_progression(
        self,
        volume_change: VolumeChange,
        comparison_method: str = ComparisonMethod.PROXY_2D
    ) -> ProgressionStatus:
        """
        Classify progression status based on RANO-inspired criteria.

        Classification thresholds (for volumetric_3d and proxy_2d):
        - rapid_growth: >= +100% (significant tumor growth)
        - growing: >= +25% (progressive disease)
        - stable: -25% to +25% (stable disease)
        - shrinking: <= -25% (tumor regression)
        - partial_response: <= -50% (partial response)

        For mixed_unreliable comparisons (2D vs 3D):
        - Always returns UNKNOWN to prevent misleading clinical decisions

        Args:
            volume_change: VolumeChange metrics
            comparison_method: Method of comparison (volumetric_3d, proxy_2d, mixed_unreliable)

        Returns:
            ProgressionStatus classification
        """
        # Mixed dimensionality comparisons are not reliable
        if comparison_method == ComparisonMethod.MIXED_UNRELIABLE:
            return ProgressionStatus.UNKNOWN

        pct = volume_change.percent_change

        if pct >= THRESHOLDS['rapid_growth']:
            return ProgressionStatus.RAPID_GROWTH
        elif pct >= THRESHOLDS['progressive']:
            return ProgressionStatus.GROWING
        elif pct <= THRESHOLDS['partial_response']:
            return ProgressionStatus.PARTIAL_RESPONSE
        elif pct <= THRESHOLDS['stable_lower']:
            return ProgressionStatus.SHRINKING
        else:
            return ProgressionStatus.STABLE

    def get_clinical_significance(self, status: ProgressionStatus) -> Dict[str, str]:
        """
        Get clinical significance description for progression status.

        Args:
            status: ProgressionStatus classification

        Returns:
            Dictionary with urgency level and clinical description
        """
        significance_map = {
            ProgressionStatus.RAPID_GROWTH: {
                'urgency': 'high',
                'description': 'Significant tumor growth requiring urgent clinical attention',
                'recommendation': 'Immediate oncology consultation recommended'
            },
            ProgressionStatus.GROWING: {
                'urgency': 'medium',
                'description': 'Progressive disease - tumor size increasing',
                'recommendation': 'Treatment reassessment may be warranted'
            },
            ProgressionStatus.STABLE: {
                'urgency': 'low',
                'description': 'Stable disease - no significant change',
                'recommendation': 'Continue current monitoring schedule'
            },
            ProgressionStatus.SHRINKING: {
                'urgency': 'low',
                'description': 'Tumor regression observed',
                'recommendation': 'Continue current treatment if applicable'
            },
            ProgressionStatus.PARTIAL_RESPONSE: {
                'urgency': 'low',
                'description': 'Significant tumor response to treatment',
                'recommendation': 'Continue effective treatment regimen'
            },
            ProgressionStatus.UNKNOWN: {
                'urgency': 'medium',
                'description': 'Unable to determine progression status',
                'recommendation': 'Additional imaging may be required'
            }
        }

        return significance_map.get(status, significance_map[ProgressionStatus.UNKNOWN])

    # =====================================================================
    # SCAN COMPARISON
    # =====================================================================

    def compare_scans(
        self,
        baseline_scan_id: int,
        followup_scan_id: int,
        save_comparison: bool = True
    ) -> Optional[ScanComparison]:
        """
        Compare two scans and generate progression analysis.

        Handles 2D vs 3D dimensionality:
        - 3D→3D: Full volumetric comparison (most reliable)
        - 2D→2D: Proxy comparison using estimated volumes
        - Mixed 2D↔3D: Returns UNKNOWN status with warning

        Args:
            baseline_scan_id: Database ID of baseline scan
            followup_scan_id: Database ID of follow-up scan
            save_comparison: Whether to save comparison to database

        Returns:
            ScanComparison object with metadata, or None if scans not found
        """
        # Check for existing comparison
        existing = self.db.get_comparison(baseline_scan_id, followup_scan_id)
        if existing:
            # Add metadata to existing comparison if not present
            if existing.metadata is None:
                baseline = self.db.get_scan_by_db_id(baseline_scan_id)
                followup = self.db.get_scan_by_db_id(followup_scan_id)
                if baseline and followup:
                    existing.metadata = self._create_comparison_metadata(baseline, followup)
            return existing

        # Get scans
        baseline = self.db.get_scan_by_db_id(baseline_scan_id)
        followup = self.db.get_scan_by_db_id(followup_scan_id)

        if baseline is None or followup is None:
            return None

        # Validate same patient
        if baseline.patient_db_id != followup.patient_db_id:
            raise ValueError("Cannot compare scans from different patients")

        # Ensure correct temporal order
        if followup.scan_date < baseline.scan_date:
            baseline, followup = followup, baseline

        # Create comparison metadata with 2D/3D awareness
        metadata = self._create_comparison_metadata(baseline, followup)

        # Calculate volume change
        volume_change = self.calculate_volume_change(baseline, followup)

        # Classify progression using comparison method
        status = self.classify_progression(volume_change, metadata.comparison_method)

        # Create comparison object with metadata
        comparison = ScanComparison(
            patient_db_id=baseline.patient_db_id,
            baseline_scan_id=baseline.id,
            followup_scan_id=followup.id,
            volume_change=volume_change,
            progression_status=status,
            metadata=metadata
        )

        # Save to database
        if save_comparison:
            comparison = self.db.create_comparison(comparison)

        return comparison

    def compare_with_baseline(
        self,
        patient_db_id: int,
        followup_scan_id: int
    ) -> Optional[ScanComparison]:
        """
        Compare a scan with the patient's first (baseline) scan.

        Args:
            patient_db_id: Patient database ID
            followup_scan_id: Database ID of follow-up scan

        Returns:
            ScanComparison object or None
        """
        # Get first scan as baseline
        scans = self.db.get_patient_scans(
            patient_db_id,
            order_by="scan_date",
            ascending=True,
            limit=1
        )

        if not scans:
            return None

        baseline = scans[0]

        if baseline.id == followup_scan_id:
            return None  # Can't compare scan with itself

        return self.compare_scans(baseline.id, followup_scan_id)

    def compare_consecutive(
        self,
        patient_db_id: int
    ) -> List[ScanComparison]:
        """
        Generate comparisons between all consecutive scans for a patient.

        Args:
            patient_db_id: Patient database ID

        Returns:
            List of ScanComparison objects
        """
        scans = self.db.get_patient_scans(
            patient_db_id,
            order_by="scan_date",
            ascending=True
        )

        if len(scans) < 2:
            return []

        comparisons = []
        for i in range(len(scans) - 1):
            comparison = self.compare_scans(
                scans[i].id,
                scans[i + 1].id
            )
            if comparison:
                comparisons.append(comparison)

        return comparisons

    # =====================================================================
    # TRAJECTORY ANALYSIS
    # =====================================================================

    def analyze_trajectory(self, patient_db_id: int) -> Dict[str, Any]:
        """
        Comprehensive longitudinal trajectory analysis.

        Args:
            patient_db_id: Patient database ID

        Returns:
            Dictionary with trajectory metrics and analysis
        """
        trajectory = self.db.get_patient_trajectory(patient_db_id)

        if trajectory is None or len(trajectory.scans) < 2:
            return {
                'status': 'insufficient_data',
                'message': 'At least 2 scans required for trajectory analysis',
                'scan_count': len(trajectory.scans) if trajectory else 0
            }

        # Ensure we have consecutive comparisons
        comparisons = self.compare_consecutive(patient_db_id)

        # Calculate aggregate metrics
        scans = trajectory.scans
        first_scan = scans[0]
        last_scan = scans[-1]

        total_days = (last_scan.scan_date - first_scan.scan_date).days
        total_volume_change = last_scan.tumor_volume_mm3 - first_scan.tumor_volume_mm3

        if first_scan.tumor_volume_mm3 > 0:
            total_percent_change = (total_volume_change / first_scan.tumor_volume_mm3) * 100
        else:
            total_percent_change = 100.0 if last_scan.tumor_volume_mm3 > 0 else 0.0

        # Overall growth rate
        overall_growth_rate = (total_volume_change / max(total_days, 1)) * 30

        # Count progression patterns
        status_counts = {}
        for comp in comparisons:
            status = comp.progression_status.value
            status_counts[status] = status_counts.get(status, 0) + 1

        # Determine trend
        trend = self._determine_overall_trend(comparisons)

        # Volume history for visualization (with 3D flag)
        volume_history = [
            {
                'date': scan.scan_date.isoformat(),
                'volume_mm3': scan.tumor_volume_mm3,
                'predicted_class': scan.predicted_class,
                'confidence': scan.prediction_confidence,
                'is_3d': self._scan_is_3d(scan)
            }
            for scan in scans
        ]

        # Calculate trajectory-level dimensionality info
        num_3d_scans = sum(1 for s in scans if self._scan_is_3d(s))
        num_2d_scans = len(scans) - num_3d_scans
        has_mixed_scans = num_3d_scans > 0 and num_2d_scans > 0

        # Collect all warnings from comparisons
        trajectory_warnings = []
        if has_mixed_scans:
            trajectory_warnings.append(
                f"Trajectory contains mixed 2D ({num_2d_scans}) and 3D ({num_3d_scans}) scans. "
                "Volume comparisons across scan types are not clinically reliable."
            )

        # Collect unique warnings from comparisons
        seen_warnings = set()
        for comp in comparisons:
            if comp.metadata and comp.metadata.warnings:
                for w in comp.metadata.warnings:
                    if w not in seen_warnings:
                        seen_warnings.add(w)
                        trajectory_warnings.append(w)

        return {
            'status': 'success',
            'patient_db_id': patient_db_id,
            'scan_count': len(scans),
            'first_scan_date': first_scan.scan_date.isoformat(),
            'last_scan_date': last_scan.scan_date.isoformat(),
            'total_days': total_days,
            'total_volume_change_mm3': total_volume_change,
            'total_percent_change': total_percent_change,
            'overall_growth_rate_mm3_per_month': overall_growth_rate,
            'overall_trend': trend,
            'status_counts': status_counts,
            'latest_status': comparisons[-1].progression_status.value if comparisons else 'unknown',
            'volume_history': volume_history,
            'comparisons': [c.to_dict() for c in comparisons],
            # Dimensionality summary
            'dimensionality': {
                'num_3d_scans': num_3d_scans,
                'num_2d_scans': num_2d_scans,
                'has_mixed_scans': has_mixed_scans
            },
            'warnings': trajectory_warnings
        }

    def _determine_overall_trend(self, comparisons: List[ScanComparison]) -> str:
        """Determine overall trajectory trend from comparison history."""
        if not comparisons:
            return "unknown"

        growing_weight = 0
        shrinking_weight = 0

        for comp in comparisons:
            status = comp.progression_status
            if status == ProgressionStatus.RAPID_GROWTH:
                growing_weight += 2
            elif status == ProgressionStatus.GROWING:
                growing_weight += 1
            elif status == ProgressionStatus.PARTIAL_RESPONSE:
                shrinking_weight += 2
            elif status == ProgressionStatus.SHRINKING:
                shrinking_weight += 1

        if growing_weight > shrinking_weight:
            return "progressive" if growing_weight >= 2 else "slightly_progressive"
        elif shrinking_weight > growing_weight:
            return "responding" if shrinking_weight >= 2 else "slightly_responding"
        else:
            return "stable"

    # =====================================================================
    # UTILITY METHODS
    # =====================================================================

    def get_volume_statistics(self, patient_db_id: int) -> Dict[str, float]:
        """
        Calculate volume statistics across all patient scans.

        Args:
            patient_db_id: Patient database ID

        Returns:
            Dictionary with min, max, mean, std of tumor volumes
        """
        scans = self.db.get_patient_scans(patient_db_id)

        if not scans:
            return {'min': 0, 'max': 0, 'mean': 0, 'std': 0, 'count': 0}

        volumes = [s.tumor_volume_mm3 for s in scans]

        mean_vol = sum(volumes) / len(volumes)
        variance = sum((v - mean_vol) ** 2 for v in volumes) / len(volumes)
        std_vol = math.sqrt(variance)

        return {
            'min': min(volumes),
            'max': max(volumes),
            'mean': mean_vol,
            'std': std_vol,
            'count': len(volumes)
        }

    def estimate_next_volume(
        self,
        patient_db_id: int,
        days_ahead: int = 90
    ) -> Optional[Dict[str, float]]:
        """
        Estimate future tumor volume based on growth rate.

        Uses exponential growth model based on recent trajectory.
        NOTE: This is a rough estimate for visualization only.

        Args:
            patient_db_id: Patient database ID
            days_ahead: Days to project ahead

        Returns:
            Dictionary with estimated volume and confidence interval
        """
        scans = self.db.get_patient_scans(
            patient_db_id,
            order_by="scan_date",
            ascending=True
        )

        if len(scans) < 2:
            return None

        # Use last two scans for growth rate
        baseline = scans[-2]
        latest = scans[-1]

        volume_change = self.calculate_volume_change(baseline, latest)

        # Project forward using daily growth rate
        daily_rate = volume_change.growth_rate_mm3_per_month / 30
        projected_volume = latest.tumor_volume_mm3 + (daily_rate * days_ahead)

        # Ensure non-negative
        projected_volume = max(0, projected_volume)

        # Calculate confidence interval (rough estimate: ±20% based on variability)
        lower_bound = projected_volume * 0.8
        upper_bound = projected_volume * 1.2

        return {
            'projected_volume_mm3': projected_volume,
            'lower_bound_mm3': lower_bound,
            'upper_bound_mm3': upper_bound,
            'projection_days': days_ahead,
            'based_on_growth_rate': volume_change.growth_rate_mm3_per_month,
            'disclaimer': 'Estimate based on recent growth rate. Not a clinical prediction.'
        }
