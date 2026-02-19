"""
Radiogenomics Module

Molecular marker prediction from MRI imaging.
Optional inference-time predictors for IDH, 1p19q, MGMT, etc.
"""

from .idh_predictor import load_idh_model, predict_idh

__all__ = [
    'load_idh_model',
    'predict_idh',
]

__version__ = '0.1.0-alpha'
