#!/usr/bin/env python3
"""
AutoScanAI Patient Tracking Module

Provides patient authentication, scan history tracking, and longitudinal analysis
for monitoring tumor progression over time.

Features:
- Patient ID + PIN authentication
- SQLite-based scan storage
- RANO-inspired progression classification
- Visual comparison tools
- AI-powered progression explanations

Usage:
    from patient_tracking import PatientDatabase, PatientAuthService, LongitudinalAnalyzer

    # Initialize services
    db = PatientDatabase()
    auth = PatientAuthService(db)
    analyzer = LongitudinalAnalyzer(db)

    # Register patient
    patient, token = auth.register_patient("PAT-2024-001", "1234")

    # ... process scans ...

    # Analyze progression
    trajectory = analyzer.analyze_trajectory(patient.id)

Author: AutoScanAI Team
"""

# Version
__version__ = "1.0.0"

# Data models
from .models import (
    Patient,
    Scan,
    VolumeChange,
    ScanComparison,
    SessionToken,
    PatientTrajectory,
    ProgressionStatus,
    TriageLevel
)

# Database layer
from .database import (
    PatientDatabase,
    DEFAULT_DB_PATH
)

# Authentication
from .auth import (
    PatientAuthService,
    AuthenticationError
)

# Longitudinal analysis
from .longitudinal import (
    LongitudinalAnalyzer,
    THRESHOLDS
)

# Visual comparison
from .comparison import (
    VisualComparisonGenerator
)

# Progression prompts
from .progression_prompts import (
    ProgressionPromptBuilder,
    ProgressionExplainer
)


# Convenience factory function
def create_patient_tracking_services(db_path=None):
    """
    Create all patient tracking services with shared database.

    Args:
        db_path: Optional path to SQLite database file

    Returns:
        Dictionary with initialized services:
        - 'database': PatientDatabase
        - 'auth': PatientAuthService
        - 'analyzer': LongitudinalAnalyzer
        - 'visualizer': VisualComparisonGenerator
        - 'explainer': ProgressionExplainer
    """
    db = PatientDatabase(db_path=db_path)
    auth = PatientAuthService(db)
    analyzer = LongitudinalAnalyzer(db)
    visualizer = VisualComparisonGenerator()
    explainer = ProgressionExplainer()

    return {
        'database': db,
        'auth': auth,
        'analyzer': analyzer,
        'visualizer': visualizer,
        'explainer': explainer
    }


__all__ = [
    # Version
    '__version__',

    # Models
    'Patient',
    'Scan',
    'VolumeChange',
    'ScanComparison',
    'SessionToken',
    'PatientTrajectory',
    'ProgressionStatus',
    'TriageLevel',

    # Database
    'PatientDatabase',
    'DEFAULT_DB_PATH',

    # Authentication
    'PatientAuthService',
    'AuthenticationError',

    # Analysis
    'LongitudinalAnalyzer',
    'THRESHOLDS',

    # Visualization
    'VisualComparisonGenerator',

    # Prompts
    'ProgressionPromptBuilder',
    'ProgressionExplainer',

    # Factory
    'create_patient_tracking_services'
]
