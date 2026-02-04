"""
AutoScanAI Global Configuration

This module contains global configuration flags that control application behavior.
"""

import os

# =============================================================================
# UI MODE CONFIGURATION
# =============================================================================

# LEGACY_UI_MODE: When True, the UI renders ALL panels (classification, GradCAM,
# explanation, 3D) regardless of reliability scores, CAM availability, or input mode.
# This preserves backward compatibility with the original UI behavior.
#
# When False (strict mode), panels may be hidden based on:
#   - Reliability badge color (red = hide some panels)
#   - CAM generation status (if CAM failed, hide GradCAM section)
#   - Input mode (2D input may limit 3D visualization)
#
# Set via environment variable or directly here.
# Default: True (legacy behavior)
LEGACY_UI_MODE = os.environ.get('AUTOSCAN_LEGACY_UI', 'true').lower() in ('true', '1', 'yes')

# =============================================================================
# FEATURE FLAGS
# =============================================================================

# Master 3D functionality enable flag (SDF extrusion + mesh generation)
# When disabled (default), 3D reconstruction is completely bypassed for performance/stability
# Set AUTOSCANAI_ENABLE_3D=1 to enable 3D features
ENABLE_3D = os.environ.get('AUTOSCANAI_ENABLE_3D', '0').lower() in ('1', 'true', 'yes')

# Show 3D visualization even for 2D inputs (uses atlas-based reconstruction)
# Only applies if ENABLE_3D is True
SHOW_3D_FOR_2D_INPUT = os.environ.get('AUTOSCAN_SHOW_3D_FOR_2D', 'true').lower() in ('true', '1', 'yes') and ENABLE_3D

# Show GradCAM section even when CAM generation fails (shows placeholder)
SHOW_GRADCAM_ON_FAILURE = os.environ.get('AUTOSCAN_SHOW_GRADCAM_ON_FAILURE', 'true').lower() in ('true', '1', 'yes')

# Show explanation section even when LLM is unavailable (shows basic template)
SHOW_EXPLANATION_ON_FAILURE = os.environ.get('AUTOSCAN_SHOW_EXPLANATION_ON_FAILURE', 'true').lower() in ('true', '1', 'yes')

# =============================================================================
# DEBUG FLAGS
# =============================================================================

# Enable verbose logging for debugging
DEBUG_VERBOSE = os.environ.get('AUTOSCAN_DEBUG', 'false').lower() in ('true', '1', 'yes')

# Save CAM debug outputs (preprocessed tensor, raw CAM, etc.)
DEBUG_CAM = os.environ.get('AUTOSCAN_DEBUG_CAM', 'false').lower() in ('true', '1', 'yes')


def get_ui_config():
    """Return a dict of UI configuration for templates."""
    return {
        'legacy_mode': LEGACY_UI_MODE,
        'enable_3d': ENABLE_3D,
        'show_3d_for_2d': SHOW_3D_FOR_2D_INPUT,
        'show_gradcam_on_failure': SHOW_GRADCAM_ON_FAILURE,
        'show_explanation_on_failure': SHOW_EXPLANATION_ON_FAILURE,
    }


def log_config():
    """Log current configuration for debugging."""
    print("=" * 60)
    print("AUTOSCANAI CONFIGURATION")
    print("=" * 60)
    print(f"  LEGACY_UI_MODE:           {LEGACY_UI_MODE}")
    print(f"  ENABLE_3D:                {ENABLE_3D}")
    print(f"  SHOW_3D_FOR_2D_INPUT:     {SHOW_3D_FOR_2D_INPUT}")
    print(f"  SHOW_GRADCAM_ON_FAILURE:  {SHOW_GRADCAM_ON_FAILURE}")
    print(f"  SHOW_EXPLANATION_ON_FAILURE: {SHOW_EXPLANATION_ON_FAILURE}")
    print(f"  DEBUG_VERBOSE:            {DEBUG_VERBOSE}")
    print(f"  DEBUG_CAM:                {DEBUG_CAM}")
    print("=" * 60)
