"""
WHO-Aware Mapping

Maps Stage-1 predictions and extracted features to WHO classification schema.
Simple rule-based mapping for imaging-only inference.
"""

from datetime import datetime
from typing import Dict, Optional
from .schema import WHOAgeDomain, WHOTumorFamily, WHOMolecularStatus, WHOAwareResult


def map_to_who(
    features: Dict,
    stage1_pred: Optional[Dict] = None,
    age_years: Optional[int] = None,
    dataset_name: Optional[str] = None,
    molecular_pred: Optional[Dict] = None
) -> Dict:
    """
    Map imaging features and Stage-1 predictions to WHO classification.
    
    Args:
        features: Dictionary from extract_who_features()
        stage1_pred: Optional Stage-1 prediction dict with keys:
            - label: str (glioma, meningioma, pituitary, notumor)
            - confidence: float
        age_years: Optional patient age in years (0-120)
            - If None: age_domain = "unknown"
            - If < 18: age_domain = "pediatric"
            - If >= 18: age_domain = "adult"
        dataset_name: Optional dataset context for molecular support gating
            - TCGA/TCIA_TCGA/CPTAC: molecular_supported=True (placeholders)
            - BraTS/BT-MRI/Kaggle: molecular_supported=False
            - None: molecular_supported=False
        molecular_pred: Optional molecular prediction dict (e.g., from IDH predictor):
            - idh: "mutant" | "wildtype" | "unknown"
            - idh_prob: float | None
            - supported: bool
            - reason: str
            
    Returns:
        Dictionary (WHOAwareResult-like) containing:
        - age_domain: str
        - age_years: int | None
        - tumor_family: str
        - molecular: dict (with IDH if predicted)
        - molecular_supported: bool
        - molecular_reason: str
        - molecular_available_markers: list[str]
        - confidence: dict
        - disclaimers: list[str]
        - features: dict (passed through)
        - phenotype: dict
        - timestamp: str
        
    Never crashes - returns safe defaults if inputs are invalid.
    """
    timestamp = datetime.now().isoformat()
    
    # Determine age domain based on provided age
    age_domain = WHOAgeDomain.UNKNOWN
    if age_years is not None:
        try:
            age = int(age_years)
            if 0 <= age < 18:
                age_domain = WHOAgeDomain.PEDIATRIC
            elif age >= 18:
                age_domain = WHOAgeDomain.ADULT
            else:
                age_domain = WHOAgeDomain.UNKNOWN
        except (ValueError, TypeError):
            age_domain = WHOAgeDomain.UNKNOWN
            age_years = None
    
    # Map Stage-1 label to WHO tumor family
    tumor_family = WHOTumorFamily.UNKNOWN
    confidence = {}
    
    if stage1_pred and isinstance(stage1_pred, dict):
        label = stage1_pred.get("label", "").lower()
        conf = stage1_pred.get("confidence", 0.0)
        
        # Simple mapping from Stage-1 classes to WHO families
        label_to_family = {
            "glioma": WHOTumorFamily.DIFFUSE_GLIOMA,
            "meningioma": WHOTumorFamily.MENINGIOMA,
            "pituitary": WHOTumorFamily.PITUITARY_SELLAR,
            "notumor": WHOTumorFamily.UNKNOWN,
        }
        
        tumor_family = label_to_family.get(label, WHOTumorFamily.UNKNOWN)
        
        # Store confidence from Stage-1
        confidence = {
            "stage1_confidence": float(conf),
            "stage1_label": label,
        }
    
    # Dataset-aware molecular support gating (check FIRST)
    molecular_supported = False
    molecular_reason = "Dataset unknown - no molecular context provided"
    molecular_available_markers = []
    dataset_supports_molecular = False
    
    if dataset_name:
        dataset_upper = dataset_name.upper()
        
        # Radiogenomics-ready datasets (with molecular data available)
        if dataset_upper in ["TCGA", "TCIA_TCGA", "CPTAC", "PBTA"]:
            molecular_supported = True
            molecular_reason = f"Dataset '{dataset_name}' supports radiogenomics (placeholders only - no model loaded)"
            molecular_available_markers = ["idh", "1p19q", "mgmt"]
            dataset_supports_molecular = True
        
        # Imaging-only datasets (no molecular data)
        elif dataset_upper in ["BRATS", "BT-MRI", "KAGGLE"]:
            molecular_supported = False
            molecular_reason = f"Dataset '{dataset_name}' is imaging-only (no molecular annotations)"
            molecular_available_markers = []
        
        # Unknown dataset
        else:
            molecular_supported = False
            molecular_reason = f"Dataset '{dataset_name}' not recognized for molecular support"
            molecular_available_markers = []
    
    # Molecular markers - integrate radiogenomics predictions if dataset supports it
    molecular_status = WHOMolecularStatus()
    
    # Integrate IDH prediction ONLY if:
    # 1. Dataset supports molecular markers (TCGA/CPTAC/PBTA)
    # 2. Tumor family is diffuse_glioma
    # 3. Molecular prediction is provided and supported
    if dataset_supports_molecular and molecular_pred and molecular_pred.get("supported", False):
        if tumor_family == WHOTumorFamily.DIFFUSE_GLIOMA:
            molecular_status.idh = molecular_pred.get("idh", "unknown")
            molecular_status.idh_prob = molecular_pred.get("idh_prob")
            molecular_status.idh_supported = True
            molecular_status.idh_reason = molecular_pred.get("reason", "IDH prediction successful")
        else:
            molecular_status.idh_supported = False
            molecular_status.idh_reason = f"IDH prediction not applicable for {tumor_family.value}"
    elif molecular_pred and molecular_pred.get("supported", False) and not dataset_supports_molecular:
        # Dataset doesn't support molecular - ignore prediction
        molecular_status.idh_supported = False
        molecular_status.idh_reason = f"Dataset '{dataset_name}' is imaging-only - IDH prediction disabled"
    
    molecular = molecular_status.to_dict()
    
    # Compute phenotype tags from features
    from .features import compute_phenotype_tags
    phenotype = compute_phenotype_tags(features)
    
    # WHO-aware disclaimers (REQUIRED)
    disclaimers = [
        "WHO 2021 CNS5 classification requires integrated diagnosis combining histology AND molecular markers.",
        "This imaging-only analysis provides WHO-AWARE (not WHO-complete) estimates; molecular pathology required for definitive classification.",
        "This is a research tool and not approved for clinical diagnosis.",
    ]
    
    # Molecular disclaimer
    if molecular_pred and molecular_pred.get("supported", False) and tumor_family == WHOTumorFamily.DIFFUSE_GLIOMA:
        disclaimers.append("IDH mutation status predicted by radiogenomics model - confirm with molecular pathology.")
        if molecular_status.idh == "mutant":
            disclaimers.append("Per WHO 2021: IDH-mutant gliomas are classified as Astrocytoma, IDH-mutant (grades 2-4) or Oligodendroglioma, IDH-mutant 1p/19q-codeleted (grades 2-3). 1p/19q testing required.")
        elif molecular_status.idh == "wildtype":
            disclaimers.append("Per WHO 2021: IDH-wildtype diffuse astrocytic gliomas in adults are classified as Glioblastoma (grade 4) if they have TERT promoter mutation, EGFR amplification, or +7/-10.")
    elif molecular_supported:
        disclaimers.append("No molecular inference performed unless a radiogenomics model is explicitly enabled.")
        disclaimers.append("Molecular marker values remain 'unknown' - placeholders only.")
    else:
        disclaimers.append("No molecular inference performed unless a radiogenomics model is explicitly enabled.")
    
    # Age-specific disclaimer
    if age_years is not None:
        disclaimers.append("Age domain is user-provided metadata; verify clinically.")
    else:
        disclaimers.append("Age domain is unknown without patient metadata.")
    
    # Phenotype disclaimer
    if features.get("available", False):
        disclaimers.append("Phenotype tags (laterality, compartment, size) are approximate and imaging-derived.")
    
    # Add feature-specific disclaimers
    if not features.get("available", False):
        disclaimers.append(f"Feature extraction incomplete: {features.get('reason', 'unknown')}")
    
    # Build result
    result = {
        "age_domain": age_domain.value,
        "tumor_family": tumor_family.value,
        "molecular": molecular,
        "confidence": confidence,
        "phenotype": phenotype,
        "molecular_supported": molecular_supported,
        "molecular_reason": molecular_reason,
        "molecular_available_markers": molecular_available_markers,
        "disclaimers": disclaimers,
        "features": features,
        "timestamp": timestamp,
    }
    
    # Include age_years if provided
    if age_years is not None:
        result["age_years"] = age_years
    
    return result


def format_who_summary(who_result: Dict) -> str:
    """
    Format WHO-aware result as human-readable text summary.
    
    Args:
        who_result: Dictionary from map_to_who()
        
    Returns:
        Formatted string summary
    """
    lines = []
    lines.append("=" * 60)
    lines.append("WHO-AWARE SUMMARY (BETA)")
    lines.append("=" * 60)
    lines.append("")
    
    # Age domain
    age_domain = who_result.get("age_domain", "unknown")
    lines.append(f"Age Domain: {age_domain.upper()}")
    
    # Tumor family
    tumor_family = who_result.get("tumor_family", "unknown")
    lines.append(f"Tumor Family: {tumor_family.replace('_', ' ').title()}")
    
    # Confidence
    confidence = who_result.get("confidence", {})
    if "stage1_confidence" in confidence:
        lines.append(f"Stage-1 Confidence: {confidence['stage1_confidence']:.1%}")
    
    lines.append("")
    
    # Molecular markers
    lines.append("Molecular Markers (Imaging-Only):")
    molecular = who_result.get("molecular", {})
    for marker, value in molecular.items():
        lines.append(f"  - {marker.upper()}: {value}")
    
    lines.append("")
    
    # Features
    features = who_result.get("features", {})
    if features.get("available", False):
        lines.append("Tumor Volume Features:")
        lines.append(f"  - Brain Volume: {features.get('brain_volume_voxels', 0):,} voxels")
        lines.append(f"  - Tumor Volume: {features.get('tumor_volume_voxels', 0):,} voxels")
        ratio = features.get('tumor_to_brain_ratio', 0.0)
        lines.append(f"  - Tumor/Brain Ratio: {ratio:.4f} ({ratio*100:.2f}%)")
        
        if features.get("centroid"):
            centroid = features["centroid"]
            lines.append(f"  - Tumor Centroid: ({centroid['x']:.1f}, {centroid['y']:.1f}, {centroid['z']:.1f})")
    else:
        lines.append(f"Features: Not available ({features.get('reason', 'unknown')})")
    
    lines.append("")
    
    # Disclaimers
    lines.append("DISCLAIMERS:")
    for disclaimer in who_result.get("disclaimers", []):
        lines.append(f"  ⚠️  {disclaimer}")
    
    lines.append("")
    lines.append("=" * 60)
    
    return "\n".join(lines)
