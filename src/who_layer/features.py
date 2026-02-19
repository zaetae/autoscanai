"""
WHO-Aware Feature Extraction

Extracts imaging features from Stage-2 outputs for WHO classification mapping.
Safe extraction with graceful failure handling.
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Tuple


def extract_who_features(output_dir: Path, scan_id: str) -> Dict:
    """
    Extract WHO-relevant features from Stage-2 outputs.
    
    Args:
        output_dir: Path to Stage-2 output directory (e.g., results/streamlit_runs/<scan_id>)
        scan_id: Scan identifier
        
    Returns:
        Dictionary containing:
        - available: bool (True if features extracted successfully)
        - reason: str (if available=False, explains why)
        - scan_id: str
        - output_dir: str
        - timestamp: str (ISO format)
        - files: dict (existence and sizes)
        - brain_volume_voxels: int (if available)
        - tumor_volume_voxels: int (if available)
        - tumor_to_brain_ratio: float (if available)
        - bbox: dict (min/max indices if tumor exists)
        - centroid: dict (x,y,z in voxel coords if tumor exists)
        
    Never crashes - returns dict with available=False if anything fails.
    """
    output_dir = Path(output_dir)
    timestamp = datetime.now().isoformat()
    
    # Initialize result with metadata
    result = {
        "available": False,
        "reason": "not_yet_extracted",
        "scan_id": scan_id,
        "output_dir": str(output_dir),
        "timestamp": timestamp,
        "files": {},
    }
    
    # Check if output directory exists
    if not output_dir.exists():
        result["reason"] = f"Output directory does not exist: {output_dir}"
        return result
    
    # Define expected file paths
    volumes_dir = output_dir / "volumes"
    meshes_dir = output_dir / "meshes"
    viz_dir = output_dir / "visualizations"
    
    brain_nifti_path = volumes_dir / f"{scan_id}_brain_3d.nii.gz"
    tumor_nifti_path = volumes_dir / f"{scan_id}_tumor_mask_3d.nii.gz"
    
    # Check file existence and sizes
    result["files"] = {
        "brain_nifti": {
            "exists": brain_nifti_path.exists(),
            "path": str(brain_nifti_path),
            "size_bytes": brain_nifti_path.stat().st_size if brain_nifti_path.exists() else 0,
        },
        "tumor_nifti": {
            "exists": tumor_nifti_path.exists(),
            "path": str(tumor_nifti_path),
            "size_bytes": tumor_nifti_path.stat().st_size if tumor_nifti_path.exists() else 0,
        },
        "meshes_dir": {
            "exists": meshes_dir.exists(),
            "path": str(meshes_dir),
        },
        "visualizations_dir": {
            "exists": viz_dir.exists(),
            "path": str(viz_dir),
        },
    }
    
    # Check if required NIfTI files exist
    if not brain_nifti_path.exists():
        result["reason"] = "Brain NIfTI file not found"
        return result
    
    if not tumor_nifti_path.exists():
        result["reason"] = "Tumor NIfTI file not found"
        return result
    
    # Try to load and extract features
    try:
        # Load brain volume
        brain_nii = nib.load(str(brain_nifti_path))
        brain_data = brain_nii.get_fdata()
        
        # Load tumor mask
        tumor_nii = nib.load(str(tumor_nifti_path))
        tumor_data = tumor_nii.get_fdata()
        
        # Compute brain volume (count non-zero voxels)
        brain_volume_voxels = int(np.count_nonzero(brain_data > 0))
        
        # Compute tumor volume (count non-zero voxels in mask)
        tumor_volume_voxels = int(np.count_nonzero(tumor_data > 0))
        
        # Compute ratio
        tumor_to_brain_ratio = tumor_volume_voxels / brain_volume_voxels if brain_volume_voxels > 0 else 0.0
        
        # Compute brain centroid (for phenotype analysis)
        brain_centroid = None
        if brain_volume_voxels > 0:
            brain_indices = np.argwhere(brain_data > 0)
            if len(brain_indices) > 0:
                brain_centroid_coords = brain_indices.mean(axis=0)
                brain_centroid = {
                    "x": float(brain_centroid_coords[0]),
                    "y": float(brain_centroid_coords[1]),
                    "z": float(brain_centroid_coords[2]),
                }
        
        # Extract tumor bounding box and centroid if tumor exists
        bbox = None
        centroid = None
        
        if tumor_volume_voxels > 0:
            # Find indices where tumor exists
            tumor_indices = np.argwhere(tumor_data > 0)
            
            if len(tumor_indices) > 0:
                # Bounding box
                min_coords = tumor_indices.min(axis=0)
                max_coords = tumor_indices.max(axis=0)
                
                bbox = {
                    "min": {"x": int(min_coords[0]), "y": int(min_coords[1]), "z": int(min_coords[2])},
                    "max": {"x": int(max_coords[0]), "y": int(max_coords[1]), "z": int(max_coords[2])},
                }
                
                # Centroid
                centroid_coords = tumor_indices.mean(axis=0)
                centroid = {
                    "x": float(centroid_coords[0]),
                    "y": float(centroid_coords[1]),
                    "z": float(centroid_coords[2]),
                }
        
        # Update result with extracted features
        result.update({
            "available": True,
            "reason": "success",
            "brain_volume_voxels": brain_volume_voxels,
            "tumor_volume_voxels": tumor_volume_voxels,
            "tumor_to_brain_ratio": float(tumor_to_brain_ratio),
            "brain_centroid": brain_centroid,
            "bbox": bbox,
            "centroid": centroid,
            "volume_shape": {
                "brain": list(brain_data.shape),
                "tumor": list(tumor_data.shape),
            },
        })
        
        return result
        
    except Exception as e:
        result["reason"] = f"Feature extraction failed: {str(e)}"
        result["error"] = str(e)
        return result


def compute_phenotype_tags(features: Dict) -> Dict[str, any]:
    """
    Compute phenotype tags from extracted features.
    
    Args:
        features: Dictionary from extract_who_features()
        
    Returns:
        Dictionary with phenotype tags:
        - laterality: "left" | "right" | "midline" | "unknown"
        - compartment: "supratentorial" | "infratentorial" | "unknown"
        - size_category: "small" | "medium" | "large" | "unknown"
        - notes: list[str] (additional observations)
        
    Never crashes - returns "unknown" for all tags if data insufficient.
    """
    phenotype = {
        "laterality": "unknown",
        "compartment": "unknown",
        "size_category": "unknown",
        "notes": [],
    }
    
    # Check if features are available
    if not features.get("available", False):
        phenotype["notes"].append("Phenotype analysis requires Stage-2 outputs")
        return phenotype
    
    # Extract centroids
    brain_centroid = features.get("brain_centroid")
    tumor_centroid = features.get("centroid")
    tumor_to_brain_ratio = features.get("tumor_to_brain_ratio", 0.0)
    
    # Compute laterality (left/right/midline)
    if brain_centroid and tumor_centroid:
        try:
            brain_x = brain_centroid["x"]
            tumor_x = tumor_centroid["x"]
            
            # Tolerance: within 10% of brain width is considered midline
            volume_shape = features.get("volume_shape", {}).get("brain", [224, 224, 16])
            brain_width = volume_shape[0] if len(volume_shape) > 0 else 224
            midline_tolerance = brain_width * 0.1
            
            x_diff = tumor_x - brain_x
            
            if abs(x_diff) < midline_tolerance:
                phenotype["laterality"] = "midline"
            elif x_diff < 0:
                phenotype["laterality"] = "left"
            else:
                phenotype["laterality"] = "right"
                
        except (KeyError, TypeError, ValueError):
            phenotype["laterality"] = "unknown"
            phenotype["notes"].append("Laterality computation failed")
    
    # Compute compartment (supratentorial/infratentorial)
    if brain_centroid and tumor_centroid:
        try:
            brain_z = brain_centroid["z"]
            tumor_z = tumor_centroid["z"]
            
            # Approximate: if tumor is in lower half of brain (z < brain_z), 
            # it's more likely infratentorial
            # This is a rough heuristic for 2D->3D reconstructed volumes
            if tumor_z < brain_z * 0.6:
                phenotype["compartment"] = "infratentorial"
            else:
                phenotype["compartment"] = "supratentorial"
                
        except (KeyError, TypeError, ValueError):
            phenotype["compartment"] = "unknown"
            phenotype["notes"].append("Compartment computation failed")
    
    # Compute size category based on tumor/brain ratio
    try:
        if tumor_to_brain_ratio < 0.01:
            phenotype["size_category"] = "small"
        elif tumor_to_brain_ratio <= 0.05:
            phenotype["size_category"] = "medium"
        else:
            phenotype["size_category"] = "large"
    except (TypeError, ValueError):
        phenotype["size_category"] = "unknown"
        phenotype["notes"].append("Size category computation failed")
    
    # Add informational notes
    if phenotype["laterality"] != "unknown":
        phenotype["notes"].append(f"Tumor laterality: {phenotype['laterality']}")
    if phenotype["compartment"] != "unknown":
        phenotype["notes"].append(f"Tumor compartment: {phenotype['compartment']}")
    if phenotype["size_category"] != "unknown":
        phenotype["notes"].append(f"Tumor size: {phenotype['size_category']} ({tumor_to_brain_ratio*100:.2f}% of brain)")
    
    return phenotype
