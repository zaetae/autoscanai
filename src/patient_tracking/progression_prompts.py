#!/usr/bin/env python3
"""
Progression LLM Prompts

Enhanced prompt templates for AI-generated progression analysis.
Used with MedicalLLMExplainer to generate longitudinal explanations.

Author: AutoScanAI Team
"""

from typing import Dict, Any, Optional
from datetime import datetime

from .models import (
    Scan, ScanComparison, VolumeChange, ProgressionStatus,
    PatientTrajectory
)


# Progression-specific prompt templates
PROGRESSION_ANALYSIS_PROMPT = """You are a neuroradiologist analyzing longitudinal MRI scans for tumor progression.

## PATIENT TRACKING DATA

**Baseline Scan ({baseline_date}):**
- Tumor Type: {baseline_class} (Confidence: {baseline_confidence:.0%})
- Tumor Volume: {baseline_volume:.1f} mm³
- Tumor Dimensions: {baseline_dimensions}

**Follow-up Scan ({followup_date}):**
- Tumor Type: {followup_class} (Confidence: {followup_confidence:.0%})
- Tumor Volume: {followup_volume:.1f} mm³
- Tumor Dimensions: {followup_dimensions}

## VOLUME CHANGE ANALYSIS

- Absolute Change: {volume_change:+.1f} mm³
- Percent Change: {percent_change:+.1f}%
- Time Between Scans: {days_between} days
- Growth Rate: {growth_rate:+.1f} mm³/month
{doubling_time_line}

## PROGRESSION STATUS: {status}

**Clinical Significance:** {significance}

---

## TASK

Provide a professional neuroradiology progression report that includes:

1. **IMPRESSION**: One-sentence summary of findings

2. **PROGRESSION ASSESSMENT**: Detailed analysis of tumor changes including:
   - Volume change interpretation
   - Clinical significance of the changes
   - Comparison with RANO criteria thresholds

3. **DIFFERENTIAL CONSIDERATIONS**: Possible explanations for observed changes:
   - Treatment effects (if applicable)
   - Natural disease progression
   - Technical/measurement factors

4. **CLINICAL CORRELATION**: Recommended next steps based on findings

**Important Guidelines:**
- Use professional medical terminology
- Reference specific numeric values from the data
- Avoid definitive diagnoses - frame as AI-assisted analysis
- Include appropriate caveats about AI interpretation limitations

Begin your analysis:"""


TRAJECTORY_SUMMARY_PROMPT = """You are a neuroradiologist providing a comprehensive longitudinal summary.

## PATIENT TRAJECTORY SUMMARY

**Tracking Period:** {first_date} to {last_date} ({total_days} days)
**Total Scans:** {scan_count}
**Overall Trend:** {overall_trend}

## VOLUME HISTORY

{volume_history}

## PROGRESSION PATTERN

{status_summary}

**Latest Status:** {latest_status}
**Overall Volume Change:** {total_percent_change:+.1f}%

---

## TASK

Provide a comprehensive trajectory summary that includes:

1. **EXECUTIVE SUMMARY**: 2-3 sentence overview of the patient's trajectory

2. **TRAJECTORY ANALYSIS**:
   - Pattern of changes over time
   - Periods of stability, growth, or regression
   - Any notable inflection points

3. **CLINICAL INTERPRETATION**:
   - What the trajectory suggests about disease behavior
   - Comparison with typical patterns for this tumor type

4. **OUTLOOK AND RECOMMENDATIONS**:
   - Suggested monitoring frequency
   - Warning signs to watch for
   - When to consider treatment reassessment

Include the standard disclaimer about AI-assisted analysis.

Begin your summary:"""


COMPARISON_BRIEF_PROMPT = """Generate a brief (2-3 sentences) clinical summary of the following scan comparison:

Baseline ({baseline_date}): {baseline_class}, {baseline_volume:.0f} mm³
Follow-up ({followup_date}): {followup_class}, {followup_volume:.0f} mm³
Change: {percent_change:+.1f}% over {days_between} days
Status: {status}

Brief clinical summary:"""


class ProgressionPromptBuilder:
    """
    Build LLM prompts for progression analysis.

    Provides structured prompts for:
    - Single scan comparison analysis
    - Full trajectory summaries
    - Brief comparison descriptions
    """

    def build_progression_prompt(
        self,
        baseline_scan: Scan,
        followup_scan: Scan,
        comparison: ScanComparison
    ) -> str:
        """
        Build detailed progression analysis prompt.

        Args:
            baseline_scan: Earlier scan
            followup_scan: Later scan
            comparison: Comparison analysis

        Returns:
            Formatted prompt string
        """
        # Format dimensions
        baseline_dims = f"{baseline_scan.tumor_dimensions_a_mm:.1f} x {baseline_scan.tumor_dimensions_b_mm:.1f} x {baseline_scan.tumor_dimensions_c_mm:.1f} mm"
        followup_dims = f"{followup_scan.tumor_dimensions_a_mm:.1f} x {followup_scan.tumor_dimensions_b_mm:.1f} x {followup_scan.tumor_dimensions_c_mm:.1f} mm"

        # Doubling time line
        doubling_line = ""
        if comparison.volume_change.doubling_time_days:
            doubling_line = f"- Doubling Time: {comparison.volume_change.doubling_time_days:.0f} days"

        # Get clinical significance
        significance = self._get_significance_text(comparison.progression_status)

        return PROGRESSION_ANALYSIS_PROMPT.format(
            baseline_date=baseline_scan.scan_date.strftime("%Y-%m-%d"),
            baseline_class=baseline_scan.predicted_class or "Unknown",
            baseline_confidence=baseline_scan.prediction_confidence,
            baseline_volume=baseline_scan.tumor_volume_mm3,
            baseline_dimensions=baseline_dims,
            followup_date=followup_scan.scan_date.strftime("%Y-%m-%d"),
            followup_class=followup_scan.predicted_class or "Unknown",
            followup_confidence=followup_scan.prediction_confidence,
            followup_volume=followup_scan.tumor_volume_mm3,
            followup_dimensions=followup_dims,
            volume_change=comparison.volume_change.absolute_change_mm3,
            percent_change=comparison.volume_change.percent_change,
            days_between=comparison.volume_change.days_between,
            growth_rate=comparison.volume_change.growth_rate_mm3_per_month,
            doubling_time_line=doubling_line,
            status=comparison.progression_status.value.upper().replace('_', ' '),
            significance=significance
        )

    def build_trajectory_prompt(self, trajectory: PatientTrajectory) -> str:
        """
        Build comprehensive trajectory summary prompt.

        Args:
            trajectory: PatientTrajectory with all scans and comparisons

        Returns:
            Formatted prompt string
        """
        if len(trajectory.scans) < 2:
            return "Insufficient data for trajectory analysis. At least 2 scans required."

        scans = sorted(trajectory.scans, key=lambda s: s.scan_date)

        # Build volume history
        volume_lines = []
        for i, scan in enumerate(scans):
            marker = "📍" if i == 0 else "  " if i < len(scans) - 1 else "📌"
            volume_lines.append(
                f"{marker} {scan.scan_date.strftime('%Y-%m-%d')}: "
                f"{scan.tumor_volume_mm3:.0f} mm³ ({scan.predicted_class})"
            )
        volume_history = "\n".join(volume_lines)

        # Build status summary
        status_counts = {}
        for comp in trajectory.comparisons:
            status = comp.progression_status.value
            status_counts[status] = status_counts.get(status, 0) + 1

        status_lines = [
            f"- {status.replace('_', ' ').title()}: {count} interval(s)"
            for status, count in status_counts.items()
        ]
        status_summary = "\n".join(status_lines) if status_lines else "No comparisons available"

        # Calculate total change
        total_change = 0.0
        if scans[0].tumor_volume_mm3 > 0:
            total_change = ((scans[-1].tumor_volume_mm3 - scans[0].tumor_volume_mm3) /
                           scans[0].tumor_volume_mm3) * 100

        return TRAJECTORY_SUMMARY_PROMPT.format(
            first_date=scans[0].scan_date.strftime("%Y-%m-%d"),
            last_date=scans[-1].scan_date.strftime("%Y-%m-%d"),
            total_days=trajectory._calculate_time_span(),
            scan_count=len(scans),
            overall_trend=trajectory.overall_trend.replace('_', ' ').title(),
            volume_history=volume_history,
            status_summary=status_summary,
            latest_status=trajectory.latest_status.value.replace('_', ' ').title(),
            total_percent_change=total_change
        )

    def build_brief_prompt(
        self,
        baseline_scan: Scan,
        followup_scan: Scan,
        comparison: ScanComparison
    ) -> str:
        """
        Build brief comparison summary prompt.

        Args:
            baseline_scan: Earlier scan
            followup_scan: Later scan
            comparison: Comparison analysis

        Returns:
            Formatted prompt string
        """
        return COMPARISON_BRIEF_PROMPT.format(
            baseline_date=baseline_scan.scan_date.strftime("%Y-%m-%d"),
            baseline_class=baseline_scan.predicted_class or "Unknown",
            baseline_volume=baseline_scan.tumor_volume_mm3,
            followup_date=followup_scan.scan_date.strftime("%Y-%m-%d"),
            followup_class=followup_scan.predicted_class or "Unknown",
            followup_volume=followup_scan.tumor_volume_mm3,
            percent_change=comparison.volume_change.percent_change,
            days_between=comparison.volume_change.days_between,
            status=comparison.progression_status.value.replace('_', ' ').title()
        )

    def _get_significance_text(self, status: ProgressionStatus) -> str:
        """Get clinical significance text for status."""
        significance_map = {
            ProgressionStatus.RAPID_GROWTH: (
                "Significant tumor growth (≥100% increase) indicating rapid progression. "
                "This warrants urgent clinical attention and treatment reassessment."
            ),
            ProgressionStatus.GROWING: (
                "Progressive disease (≥25% increase) by RANO criteria. "
                "The tumor demonstrates continued growth that may require intervention."
            ),
            ProgressionStatus.STABLE: (
                "Stable disease (-25% to +25% change) by RANO criteria. "
                "No significant change in tumor burden observed."
            ),
            ProgressionStatus.SHRINKING: (
                "Tumor regression (>25% decrease) observed. "
                "This suggests positive response to treatment if applicable."
            ),
            ProgressionStatus.PARTIAL_RESPONSE: (
                "Partial response (≥50% decrease) by RANO criteria. "
                "Significant tumor regression consistent with treatment response."
            ),
            ProgressionStatus.UNKNOWN: (
                "Unable to determine progression status due to insufficient data."
            )
        }
        return significance_map.get(status, significance_map[ProgressionStatus.UNKNOWN])


class ProgressionExplainer:
    """
    Generate AI progression explanations using MedicalLLMExplainer.

    Integrates with existing LLM infrastructure for progression analysis.
    """

    def __init__(self, llm_explainer=None):
        """
        Initialize progression explainer.

        Args:
            llm_explainer: Optional MedicalLLMExplainer instance.
                          If None, will attempt to create one when needed.
        """
        self._explainer = llm_explainer
        self.prompt_builder = ProgressionPromptBuilder()

    def _get_explainer(self):
        """Get or create LLM explainer."""
        if self._explainer is None:
            try:
                from ..medical_llm_explainer import MedicalLLMExplainer
                self._explainer = MedicalLLMExplainer(
                    use_4bit=True,
                    verbose=False
                )
            except Exception as e:
                print(f"[Warning] Could not initialize LLM explainer: {e}")
                return None
        return self._explainer

    def explain_progression(
        self,
        baseline_scan: Scan,
        followup_scan: Scan,
        comparison: ScanComparison,
        max_new_tokens: int = 768
    ) -> Optional[str]:
        """
        Generate AI explanation for scan progression.

        Args:
            baseline_scan: Earlier scan
            followup_scan: Later scan
            comparison: Comparison analysis
            max_new_tokens: Maximum tokens for response

        Returns:
            Generated explanation or None if LLM unavailable
        """
        explainer = self._get_explainer()
        if explainer is None:
            return self._generate_fallback_explanation(comparison)

        prompt = self.prompt_builder.build_progression_prompt(
            baseline_scan, followup_scan, comparison
        )

        try:
            # Use raw generation if available
            if hasattr(explainer, '_generate_raw'):
                return explainer._generate_raw(prompt, max_new_tokens)
            else:
                # Fallback to standard explanation with custom context
                return explainer.generate_explanation(
                    predicted_class=followup_scan.predicted_class,
                    confidence=followup_scan.prediction_confidence,
                    tumor_metrics={
                        'volume_mm3': followup_scan.tumor_volume_mm3,
                        'progression_context': prompt
                    }
                )
        except Exception as e:
            print(f"[Warning] Progression explanation failed: {e}")
            return self._generate_fallback_explanation(comparison)

    def explain_trajectory(
        self,
        trajectory: PatientTrajectory,
        max_new_tokens: int = 1024
    ) -> Optional[str]:
        """
        Generate AI explanation for patient trajectory.

        Args:
            trajectory: Full patient trajectory
            max_new_tokens: Maximum tokens for response

        Returns:
            Generated explanation or None if LLM unavailable
        """
        explainer = self._get_explainer()
        if explainer is None:
            return self._generate_fallback_trajectory_summary(trajectory)

        prompt = self.prompt_builder.build_trajectory_prompt(trajectory)

        try:
            if hasattr(explainer, '_generate_raw'):
                return explainer._generate_raw(prompt, max_new_tokens)
            else:
                return None
        except Exception as e:
            print(f"[Warning] Trajectory explanation failed: {e}")
            return self._generate_fallback_trajectory_summary(trajectory)

    def _generate_fallback_explanation(self, comparison: ScanComparison) -> str:
        """Generate rule-based fallback explanation."""
        vc = comparison.volume_change
        status = comparison.progression_status

        status_text = {
            ProgressionStatus.RAPID_GROWTH: "demonstrates rapid tumor growth",
            ProgressionStatus.GROWING: "shows progressive disease",
            ProgressionStatus.STABLE: "shows stable disease",
            ProgressionStatus.SHRINKING: "demonstrates tumor regression",
            ProgressionStatus.PARTIAL_RESPONSE: "shows partial response",
            ProgressionStatus.UNKNOWN: "has uncertain progression status"
        }

        return f"""## Progression Analysis

The follow-up scan {status_text.get(status, 'shows changes')} compared to baseline.

**Key Findings:**
- Volume change: {vc.percent_change:+.1f}% ({vc.absolute_change_mm3:+.1f} mm³)
- Growth rate: {vc.growth_rate_mm3_per_month:+.1f} mm³/month
- Time interval: {vc.days_between} days

**Classification:** {status.value.replace('_', ' ').title()} by RANO-inspired criteria

**Note:** This is an automated analysis. Clinical correlation and expert review are recommended for treatment decisions.

---
*AI-generated analysis for research purposes only. Not intended for clinical decision-making.*"""

    def _generate_fallback_trajectory_summary(self, trajectory: PatientTrajectory) -> str:
        """Generate rule-based fallback trajectory summary."""
        if len(trajectory.scans) < 2:
            return "Insufficient scan history for trajectory analysis."

        scans = sorted(trajectory.scans, key=lambda s: s.scan_date)
        first = scans[0]
        last = scans[-1]
        days = (last.scan_date - first.scan_date).days

        if first.tumor_volume_mm3 > 0:
            total_change = ((last.tumor_volume_mm3 - first.tumor_volume_mm3) /
                           first.tumor_volume_mm3) * 100
        else:
            total_change = 0.0

        return f"""## Trajectory Summary

**Tracking Period:** {first.scan_date.strftime('%Y-%m-%d')} to {last.scan_date.strftime('%Y-%m-%d')} ({days} days)

**Scans Analyzed:** {len(scans)}

**Overall Trend:** {trajectory.overall_trend.replace('_', ' ').title()}

**Volume Change:**
- Baseline: {first.tumor_volume_mm3:.0f} mm³
- Latest: {last.tumor_volume_mm3:.0f} mm³
- Total Change: {total_change:+.1f}%

**Current Status:** {trajectory.latest_status.value.replace('_', ' ').title()}

---
*AI-generated summary for research purposes only. Clinical correlation recommended.*"""
