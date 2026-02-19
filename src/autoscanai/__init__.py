"""
AutoScanAI - AI-powered Brain Tumor Analysis Pipeline

This package provides tools for:
- DICOM and NIfTI medical image loading
- Brain tumor classification (4 classes: glioma, meningioma, notumor, pituitary)
- 3D reconstruction and visualization
- Medical report generation

Usage:
    from autoscanai import AutoScanOrchestrator

    orchestrator = AutoScanOrchestrator()
    result = orchestrator.process_volume("path/to/scan")
"""

import sys
from pathlib import Path

# Add parent src to path for imports
_src_path = Path(__file__).parent.parent
if str(_src_path) not in sys.path:
    sys.path.insert(0, str(_src_path))

# Version
__version__ = "1.0.0"

# Public API
try:
    from app_orchestrator import AutoScanOrchestrator, ScanResult
except ImportError:
    AutoScanOrchestrator = None
    ScanResult = None

try:
    from dicom_loader import DICOMLoader, load_dicom_for_autoscanai, DICOMMetadata
except ImportError:
    DICOMLoader = None
    load_dicom_for_autoscanai = None
    DICOMMetadata = None

try:
    from multi_slice_loader import MultiSliceLoader
    from multimodal_loader import MultiModalLoader
except ImportError:
    MultiSliceLoader = None
    MultiModalLoader = None

__all__ = [
    'AutoScanOrchestrator',
    'ScanResult',
    'DICOMLoader',
    'load_dicom_for_autoscanai',
    'DICOMMetadata',
    'MultiSliceLoader',
    'MultiModalLoader',
    '__version__',
]
