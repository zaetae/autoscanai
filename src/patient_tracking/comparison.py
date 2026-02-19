#!/usr/bin/env python3
"""
Visual Comparison Utilities

Side-by-side and overlay diff visualization for scan comparisons.
Generates comparison images showing tumor changes over time.

Author: AutoScanAI Team
"""

import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List
from datetime import datetime

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend for server use
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

from .models import Scan, ScanComparison, ProgressionStatus


# Color scheme for diff visualization
COLORS = {
    'growth': (1.0, 0.0, 0.0, 0.7),       # Red for growth
    'shrinkage': (0.0, 1.0, 0.0, 0.7),    # Green for shrinkage
    'stable': (1.0, 1.0, 0.0, 0.7),       # Yellow for stable
    'tumor_baseline': (0.0, 0.5, 1.0, 0.5),  # Blue for baseline tumor
    'tumor_followup': (1.0, 0.5, 0.0, 0.5),  # Orange for followup tumor
}


class VisualComparisonGenerator:
    """
    Generate visual comparisons between MRI scans.

    Provides:
    - Side-by-side comparison images
    - Overlay diff visualization (growth/shrinkage heatmap)
    - Tumor contour comparisons
    - Volume trend charts
    """

    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize visual comparison generator.

        Args:
            output_dir: Directory for saving comparison images
        """
        self.output_dir = Path(output_dir) if output_dir else Path("results/comparisons")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if not MATPLOTLIB_AVAILABLE:
            print("[Warning] matplotlib not available - some visualizations disabled")
        if not PIL_AVAILABLE:
            print("[Warning] PIL not available - some visualizations disabled")

    # =====================================================================
    # SIDE-BY-SIDE COMPARISON
    # =====================================================================

    def generate_side_by_side(
        self,
        baseline_image: np.ndarray,
        followup_image: np.ndarray,
        baseline_mask: Optional[np.ndarray] = None,
        followup_mask: Optional[np.ndarray] = None,
        baseline_scan: Optional[Scan] = None,
        followup_scan: Optional[Scan] = None,
        save_path: Optional[Path] = None
    ) -> Optional[np.ndarray]:
        """
        Generate side-by-side comparison image.

        Args:
            baseline_image: Baseline MRI image (H, W) or (H, W, C)
            followup_image: Follow-up MRI image (H, W) or (H, W, C)
            baseline_mask: Optional tumor mask for baseline
            followup_mask: Optional tumor mask for follow-up
            baseline_scan: Scan metadata for baseline
            followup_scan: Scan metadata for follow-up
            save_path: Optional path to save image

        Returns:
            Combined image as numpy array, or None if generation fails
        """
        if not MATPLOTLIB_AVAILABLE:
            return None

        fig, axes = plt.subplots(1, 2, figsize=(14, 7))

        # Process baseline
        ax_baseline = axes[0]
        self._plot_scan_with_mask(
            ax_baseline,
            baseline_image,
            baseline_mask,
            title=self._format_scan_title(baseline_scan, "Baseline"),
            mask_color=COLORS['tumor_baseline']
        )

        # Add volume annotation
        if baseline_scan and baseline_scan.tumor_volume_mm3 > 0:
            ax_baseline.annotate(
                f"Volume: {baseline_scan.tumor_volume_mm3:.1f} mm³",
                xy=(0.05, 0.05),
                xycoords='axes fraction',
                fontsize=10,
                color='white',
                backgroundcolor='black'
            )

        # Process follow-up
        ax_followup = axes[1]
        self._plot_scan_with_mask(
            ax_followup,
            followup_image,
            followup_mask,
            title=self._format_scan_title(followup_scan, "Follow-up"),
            mask_color=COLORS['tumor_followup']
        )

        # Add volume annotation
        if followup_scan and followup_scan.tumor_volume_mm3 > 0:
            ax_followup.annotate(
                f"Volume: {followup_scan.tumor_volume_mm3:.1f} mm³",
                xy=(0.05, 0.05),
                xycoords='axes fraction',
                fontsize=10,
                color='white',
                backgroundcolor='black'
            )

        plt.tight_layout()

        # Save or return
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            return None
        else:
            # Convert figure to array
            fig.canvas.draw()
            img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            plt.close(fig)
            return img_array

    def _plot_scan_with_mask(
        self,
        ax: plt.Axes,
        image: np.ndarray,
        mask: Optional[np.ndarray],
        title: str,
        mask_color: Tuple[float, ...]
    ):
        """Plot MRI image with optional tumor mask overlay."""
        # Ensure 2D image
        if len(image.shape) == 3:
            image = np.mean(image, axis=2)

        # Normalize
        if image.max() > 1:
            image = image / image.max()

        ax.imshow(image, cmap='gray')

        # Overlay mask
        if mask is not None:
            mask_rgba = np.zeros((*mask.shape, 4))
            mask_rgba[mask > 0] = mask_color
            ax.imshow(mask_rgba)

        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.axis('off')

    def _format_scan_title(self, scan: Optional[Scan], label: str) -> str:
        """Format scan title with date and classification."""
        if scan is None:
            return label

        date_str = scan.scan_date.strftime("%Y-%m-%d") if scan.scan_date else "Unknown"
        class_str = scan.predicted_class or "Unknown"
        conf_str = f"{scan.prediction_confidence*100:.0f}%" if scan.prediction_confidence else ""

        return f"{label}\n{date_str}\n{class_str} ({conf_str})"

    # =====================================================================
    # OVERLAY DIFF VISUALIZATION
    # =====================================================================

    def generate_overlay_diff(
        self,
        baseline_mask: np.ndarray,
        followup_mask: np.ndarray,
        background_image: Optional[np.ndarray] = None,
        comparison: Optional[ScanComparison] = None,
        save_path: Optional[Path] = None
    ) -> Optional[np.ndarray]:
        """
        Generate overlay diff showing growth/shrinkage regions.

        Color coding:
        - Red: Growth (new tumor regions)
        - Green: Shrinkage (regions no longer present)
        - Yellow: Stable (unchanged tumor regions)

        Args:
            baseline_mask: Binary tumor mask from baseline scan
            followup_mask: Binary tumor mask from follow-up scan
            background_image: Optional MRI to use as background
            comparison: ScanComparison object for metadata
            save_path: Optional path to save image

        Returns:
            Diff image as numpy array, or None if generation fails
        """
        if not MATPLOTLIB_AVAILABLE:
            return None

        # Ensure masks are boolean
        baseline_mask = baseline_mask.astype(bool)
        followup_mask = followup_mask.astype(bool)

        # Compute diff regions
        growth_region = followup_mask & ~baseline_mask      # New tumor
        shrinkage_region = baseline_mask & ~followup_mask   # Disappeared tumor
        stable_region = baseline_mask & followup_mask       # Unchanged

        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))

        # Background
        if background_image is not None:
            if len(background_image.shape) == 3:
                background_image = np.mean(background_image, axis=2)
            if background_image.max() > 1:
                background_image = background_image / background_image.max()
            ax.imshow(background_image, cmap='gray')
        else:
            # Create dark background
            ax.imshow(np.zeros_like(baseline_mask), cmap='gray')

        # Overlay diff regions
        h, w = baseline_mask.shape
        overlay = np.zeros((h, w, 4))

        overlay[stable_region] = COLORS['stable']
        overlay[growth_region] = COLORS['growth']
        overlay[shrinkage_region] = COLORS['shrinkage']

        ax.imshow(overlay)

        # Add title and legend
        title = "Tumor Change Overlay"
        if comparison:
            pct = comparison.volume_change.percent_change
            status = comparison.progression_status.value.replace('_', ' ').title()
            title += f"\n{status} ({pct:+.1f}%)"

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.axis('off')

        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=COLORS['growth'][:3], alpha=0.7, label='Growth'),
            Patch(facecolor=COLORS['shrinkage'][:3], alpha=0.7, label='Shrinkage'),
            Patch(facecolor=COLORS['stable'][:3], alpha=0.7, label='Stable'),
        ]
        ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

        plt.tight_layout()

        # Save or return
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            return None
        else:
            fig.canvas.draw()
            img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            plt.close(fig)
            return img_array

    # =====================================================================
    # VOLUME TREND VISUALIZATION
    # =====================================================================

    def generate_volume_trend_chart(
        self,
        scans: List[Scan],
        comparisons: Optional[List[ScanComparison]] = None,
        save_path: Optional[Path] = None,
        show_thresholds: bool = True
    ) -> Optional[np.ndarray]:
        """
        Generate volume trend chart over time.

        Args:
            scans: List of Scan objects (chronologically ordered)
            comparisons: Optional list of ScanComparison for annotations
            save_path: Optional path to save chart
            show_thresholds: Whether to show RANO threshold lines

        Returns:
            Chart image as numpy array, or None if generation fails
        """
        if not MATPLOTLIB_AVAILABLE or len(scans) < 2:
            return None

        # Sort scans by date
        scans = sorted(scans, key=lambda s: s.scan_date)

        # Extract data
        dates = [s.scan_date for s in scans]
        volumes = [s.tumor_volume_mm3 for s in scans]

        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))

        # Plot volume trend
        ax.plot(dates, volumes, 'b-o', linewidth=2, markersize=8, label='Tumor Volume')
        ax.fill_between(dates, volumes, alpha=0.2)

        # Add baseline reference
        baseline_vol = volumes[0]
        ax.axhline(y=baseline_vol, color='gray', linestyle='--', alpha=0.5, label='Baseline')

        # Add RANO threshold lines if requested
        if show_thresholds and baseline_vol > 0:
            # +25% (progressive disease)
            ax.axhline(
                y=baseline_vol * 1.25,
                color='orange', linestyle=':', alpha=0.7,
                label='+25% (Progressive)'
            )
            # -25% (response)
            ax.axhline(
                y=baseline_vol * 0.75,
                color='green', linestyle=':', alpha=0.7,
                label='-25% (Response)'
            )
            # -50% (partial response)
            ax.axhline(
                y=baseline_vol * 0.5,
                color='green', linestyle='--', alpha=0.7,
                label='-50% (Partial Response)'
            )

        # Annotate comparison points
        if comparisons:
            for comp in comparisons:
                followup = next((s for s in scans if s.id == comp.followup_scan_id), None)
                if followup:
                    color = self._get_status_color(comp.progression_status)
                    ax.plot(
                        followup.scan_date,
                        followup.tumor_volume_mm3,
                        'o', color=color, markersize=12, alpha=0.7
                    )

        # Formatting
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Tumor Volume (mm³)', fontsize=12)
        ax.set_title('Tumor Volume Progression', fontsize=14, fontweight='bold')
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3)

        # Rotate date labels
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        # Save or return
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            return None
        else:
            fig.canvas.draw()
            img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            plt.close(fig)
            return img_array

    def _get_status_color(self, status: ProgressionStatus) -> str:
        """Get color for progression status."""
        color_map = {
            ProgressionStatus.RAPID_GROWTH: 'red',
            ProgressionStatus.GROWING: 'orange',
            ProgressionStatus.STABLE: 'yellow',
            ProgressionStatus.SHRINKING: 'lightgreen',
            ProgressionStatus.PARTIAL_RESPONSE: 'green',
            ProgressionStatus.UNKNOWN: 'gray'
        }
        return color_map.get(status, 'gray')

    # =====================================================================
    # COMPARISON REPORT GENERATION
    # =====================================================================

    def generate_comparison_report(
        self,
        baseline_image: np.ndarray,
        followup_image: np.ndarray,
        baseline_mask: np.ndarray,
        followup_mask: np.ndarray,
        baseline_scan: Scan,
        followup_scan: Scan,
        comparison: ScanComparison,
        output_dir: Optional[Path] = None
    ) -> Dict[str, Any]:
        """
        Generate complete visual comparison report.

        Creates:
        - Side-by-side comparison
        - Overlay diff
        - Volume metrics summary

        Args:
            baseline_image: Baseline MRI image
            followup_image: Follow-up MRI image
            baseline_mask: Baseline tumor mask
            followup_mask: Follow-up tumor mask
            baseline_scan: Baseline Scan metadata
            followup_scan: Follow-up Scan metadata
            comparison: ScanComparison with analysis

        Returns:
            Dictionary with file paths and summary data
        """
        if output_dir is None:
            output_dir = self.output_dir / f"comparison_{comparison.id or datetime.now().strftime('%Y%m%d_%H%M%S')}"

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        report = {
            'comparison_id': comparison.id,
            'baseline_scan_id': baseline_scan.scan_id,
            'followup_scan_id': followup_scan.scan_id,
            'volume_change': comparison.volume_change.to_dict(),
            'progression_status': comparison.progression_status.value,
            'files': {}
        }

        # Generate side-by-side
        side_by_side_path = output_dir / "side_by_side.png"
        self.generate_side_by_side(
            baseline_image=baseline_image,
            followup_image=followup_image,
            baseline_mask=baseline_mask,
            followup_mask=followup_mask,
            baseline_scan=baseline_scan,
            followup_scan=followup_scan,
            save_path=side_by_side_path
        )
        report['files']['side_by_side'] = str(side_by_side_path)

        # Generate overlay diff
        diff_path = output_dir / "overlay_diff.png"
        # Use follow-up image as background
        self.generate_overlay_diff(
            baseline_mask=baseline_mask,
            followup_mask=followup_mask,
            background_image=followup_image,
            comparison=comparison,
            save_path=diff_path
        )
        report['files']['overlay_diff'] = str(diff_path)

        report['output_dir'] = str(output_dir)
        report['generated_at'] = datetime.now().isoformat()

        return report

    # =====================================================================
    # CONTOUR COMPARISON
    # =====================================================================

    def generate_contour_comparison(
        self,
        baseline_mask: np.ndarray,
        followup_mask: np.ndarray,
        background_image: Optional[np.ndarray] = None,
        save_path: Optional[Path] = None
    ) -> Optional[np.ndarray]:
        """
        Generate contour comparison showing tumor boundaries.

        Args:
            baseline_mask: Binary tumor mask from baseline scan
            followup_mask: Binary tumor mask from follow-up scan
            background_image: Optional MRI to use as background
            save_path: Optional path to save image

        Returns:
            Contour comparison image as numpy array
        """
        if not MATPLOTLIB_AVAILABLE:
            return None

        fig, ax = plt.subplots(figsize=(10, 10))

        # Background
        if background_image is not None:
            if len(background_image.shape) == 3:
                background_image = np.mean(background_image, axis=2)
            if background_image.max() > 1:
                background_image = background_image / background_image.max()
            ax.imshow(background_image, cmap='gray')
        else:
            ax.imshow(np.zeros_like(baseline_mask), cmap='gray')

        # Draw contours
        ax.contour(baseline_mask, levels=[0.5], colors=['blue'], linewidths=2, linestyles='dashed')
        ax.contour(followup_mask, levels=[0.5], colors=['red'], linewidths=2, linestyles='solid')

        ax.set_title('Tumor Contour Comparison\n(Blue=Baseline, Red=Follow-up)', fontsize=12)
        ax.axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            return None
        else:
            fig.canvas.draw()
            img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            plt.close(fig)
            return img_array
