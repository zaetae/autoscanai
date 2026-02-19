"""
WHO-Aware Post-Processing Layer

Optional inference-time feature extraction and WHO classification mapping.
Runs AFTER Stage-1 and Stage-2 without modifying their outputs.

This is a WHO-aware (not WHO-complete) layer:
- Imaging-only estimates
- No molecular marker prediction (placeholders only)
- Must be confirmed with clinical data and pathology
"""

from .features import extract_who_features, compute_phenotype_tags
from .schema import WHOAgeDomain, WHOTumorFamily, WHOAwareResult
from .mapping import map_to_who

__all__ = [
    'extract_who_features',
    'compute_phenotype_tags',
    'WHOAgeDomain',
    'WHOTumorFamily',
    'WHOAwareResult',
    'map_to_who',
]

__version__ = '0.1.0-beta'
