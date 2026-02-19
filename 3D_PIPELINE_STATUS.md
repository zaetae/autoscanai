# AutoScanAI 3D Pipeline - Current State Summary

**Date**: 2026-01-26
**Author**: 3D Medical Imaging Audit

---

## Executive Summary

| Component | Source | Patient-Specific? |
|-----------|--------|-------------------|
| Brain 3D Volume | MNI152 Atlas | **NO** (population template) |
| Brain Mask | Thresholded MNI152 | **NO** |
| Tumor 3D Volume | GradCAM 2D → Synthetic extrusion | **PARTIAL** (2D patient, 3D synthetic) |
| Brain Mesh | Marching cubes on atlas | **NO** |
| Tumor Mesh | Marching cubes on synthetic volume | **PARTIAL** |

**Current Mode**: `atlas-only` (brain) + `synthetic` (tumor)

---

## Artifact Provenance

### 1. brain_3d_atlas.nii.gz
- **File**: `src/atlas_brain_3d.py` → `AtlasBrain3D.load_mni152_atlas()` (line 76)
- **Input**: Downloaded MNI152 T1 brain template from FSL
- **Process**: Resample to target size (default 128³)
- **Patient Data Used**: NONE

### 2. brain_mask.nii.gz
- **File**: `src/atlas_brain_3d.py` → `AtlasBrain3D.create_brain_mask()` (line 118)
- **Input**: MNI152 atlas volume
- **Process**: Threshold → largest connected component → fill holes
- **Patient Data Used**: NONE

### 3. tumor_3d.nii.gz
- **File**: `src/atlas_brain_3d.py` → `AtlasBrain3D.project_tumor_to_3d()` (line 155)
- **Input**: 2D tumor mask from GradCAM heatmap (derived from patient image)
- **Process**: Place 2D mask at center slice → Gaussian depth falloff → 3D smoothing
- **Patient Data Used**: 2D image → GradCAM → synthetic 3D projection

### 4. brain_with_tumor.nii.gz
- **File**: `src/atlas_brain_3d.py` → `reconstruct_3d_brain()` (line 354)
- **Input**: brain_3d_atlas + tumor_3d
- **Process**: Overlay with intensity boost for tumor regions

### 5. Web Meshes (JSON vertices/faces)
- **File**: `app_flask.py` → `extract_brain_and_tumor_meshes()` (line 1092)
- **Input**: NIfTI volumes
- **Process**: Marching cubes → vertex decimation → normalization

---

## Code Path Diagram

```
User uploads JPG
        ↓
run_prediction_pipeline() → GradCAM heatmap (2D)
        ↓
run_3d_reconstruction()
        ↓
AtlasBrain3D.reconstruct_3d_brain()
        │
        ├─→ load_mni152_atlas() ─────────────→ brain_3d_atlas.nii.gz
        │         [MNI152 TEMPLATE]
        │
        ├─→ create_brain_mask() ─────────────→ brain_mask.nii.gz
        │
        ├─→ project_tumor_to_3d() ───────────→ tumor_3d.nii.gz
        │         [GradCAM 2D → SYNTHETIC 3D]
        │
        └─→ overlay ─────────────────────────→ brain_with_tumor.nii.gz
                ↓
extract_brain_and_tumor_meshes()
        ↓
JSON response with vertices/faces
```

---

## NIfTI Upload Path (Existing but Limited)

When user uploads `.nii.gz`:
1. `run_3d_nifti_pipeline()` loads the volume
2. Extracts center slice for 2D classification
3. Runs GradCAM on 2D slice
4. **DOES NOT** use patient volume for mesh generation
5. Falls back to atlas-based brain mesh

**Upgrade Opportunity**: Can add patient-specific brain mesh when NIfTI uploaded.

---

## Key Limitations

1. **Brain anatomy is NOT patient-specific** - always uses population average
2. **Tumor depth is estimated**, not measured from volumetric data
3. **No OBJ/GLB export** currently (only in-memory JSON mesh)
4. **Depth map warning** may trigger when GradCAM heatmap is too uniform

---

## Recommended Improvements

1. ✅ Add `3d_status.json` with mode/source documentation
2. ✅ Add clear UI badge showing "Atlas Reference" vs "Patient-Specific"
3. ✅ When NIfTI uploaded, use patient volume for brain mesh
4. ⏳ (Future) Add OBJ/GLB export support
