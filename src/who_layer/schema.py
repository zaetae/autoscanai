"""
WHO-Aware Schema Definitions

Enums and data structures for WHO classification mapping.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional


class WHOAgeDomain(str, Enum):
    """WHO age domain classification."""
    PEDIATRIC = "pediatric"
    ADULT = "adult"
    UNKNOWN = "unknown"


class WHOTumorFamily(str, Enum):
    """WHO tumor family classification (simplified)."""
    DIFFUSE_GLIOMA = "diffuse_glioma"
    MENINGIOMA = "meningioma"
    PITUITARY_SELLAR = "pituitary_sellar"
    METASTASIS = "metastasis"
    EPENDYMOMA = "ependymoma"
    EMBRYONAL = "embryonal"
    OTHER = "other"
    UNKNOWN = "unknown"


@dataclass
class WHOMolecularStatus:
    """Molecular marker status with radiogenomics support."""
    idh: str = "unknown"
    codeletion_1p19q: str = "unknown"
    mgmt: str = "unknown"
    h3k27: str = "unknown"
    idh_prob: Optional[float] = None
    idh_supported: bool = False
    idh_reason: str = "No IDH model loaded"
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        result = {
            "idh": self.idh,
            "codeletion_1p19q": self.codeletion_1p19q,
            "mgmt": self.mgmt,
            "h3k27": self.h3k27,
            "idh_supported": self.idh_supported,
            "idh_reason": self.idh_reason,
        }
        if self.idh_prob is not None:
            result["idh_prob"] = self.idh_prob
        return result


@dataclass
class WHOAwareResult:
    """
    WHO-aware classification result.
    
    This is a WHO-aware (not WHO-complete) result:
    - Based on imaging features only
    - Molecular markers are placeholders
    - Must be confirmed with clinical data and pathology
    """
    age_domain: WHOAgeDomain
    tumor_family: WHOTumorFamily
    molecular: Dict[str, str]
    confidence: Dict[str, float]
    disclaimers: List[str]
    features: Dict
    phenotype: Dict[str, any] = field(default_factory=dict)
    molecular_supported: bool = False
    molecular_reason: str = "No radiogenomics model loaded"
    molecular_available_markers: List[str] = field(default_factory=list)
    age_years: Optional[int] = None
    timestamp: str = ""
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        result = {
            "age_domain": self.age_domain.value if isinstance(self.age_domain, WHOAgeDomain) else self.age_domain,
            "tumor_family": self.tumor_family.value if isinstance(self.tumor_family, WHOTumorFamily) else self.tumor_family,
            "molecular": self.molecular,
            "confidence": self.confidence,
            "disclaimers": self.disclaimers,
            "features": self.features,
            "phenotype": self.phenotype,
            "molecular_supported": self.molecular_supported,
            "molecular_reason": self.molecular_reason,
            "molecular_available_markers": self.molecular_available_markers,
            "timestamp": self.timestamp,
        }
        if self.age_years is not None:
            result["age_years"] = self.age_years
        return result
