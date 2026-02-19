# AutoScanAI Project Roadmap

**Generated**: 2026-01-24
**Repository State**: Patient Tracking v1.0.0, Stage-1/Stage-2 Pipeline Complete
**Test Status**: 91 tests passing (see TEST_REPORT_patient_tracking_and_gaps.md)

---

## Executive Summary

AutoScanAI is a brain tumor analysis platform with two-stage processing:
- **Stage 1**: Classification (ResNet-50 ensemble + explainability)
- **Stage 2**: 3D Reconstruction (segmentation + volume generation)
- **Patient Tracking**: Longitudinal analysis with RANO-inspired progression

This roadmap prioritizes **clinical correctness** before scaling, then upgrades modeling capabilities, productionizes the system, and finally hardens infrastructure and safety.

---

## Current State (Implemented Features)

| Feature | Status | Key Files |
|---------|--------|-----------|
| ResNet-50 Ensemble (4 models) | Complete | `src/stage1_loader.py` |
| Temperature Calibration | Complete | `models/*.pth` |
| Motion Detection/Correction | Complete | `src/motion_utils.py` |
| GradCAM Explainability | Complete | `app_flask.py`, `app_streamlit.py` |
| Medical LLM Explainer | Complete | `src/medical_llm_explainer.py` |
| WHO-Aware Layer (Beta) | Complete | `src/who_layer/` |
| 3D Reconstruction Pipeline | Complete | `src/app_orchestrator.py`, `src/reconstruct_3d_pipeline.py` |
| MedSAM Refinement (Optional) | Complete | `src/medsam_segmenter.py` |
| Patient Tracking System | Complete | `src/patient_tracking/` |
| Flask API | Complete | `app_flask.py` |
| Streamlit UI | Complete | `app_streamlit.py` |
| Multi-slice Loader | Available | `src/multi_slice_loader.py` |
| Multimodal Loader | Available | `src/multimodal_loader.py` |
| nnU-Net Segmenter | Stub | `src/nnunet_segmenter.py` (requires nnunetv2) |
| Flying Edges Mesh | Stub | `src/flying_edges_mesh.py` (requires vtk) |
| BraTS Evaluator | Available | `src/eval_brats_benchmark.py` |

---

## Phase 1: Clinical Correctness

**Goal**: Ensure all outputs are clinically defensible before scaling.

### 1.1 RANO-BNO Compliance for Progression

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - Enables standardized reporting for neuro-oncology |
| **Dependencies** | Current longitudinal.py, WHO 2021 guidelines |
| **Complexity** | Medium (2-3 weeks) |
| **Definition of Done** | Progression status matches RANO-BNO thresholds (CR/PR/SD/PD) with >95% agreement against manual review on 50+ cases |

**Tasks**:
- [ ] Align `ProgressionStatus` enum with official RANO-BNO criteria
- [ ] Add bidimensional measurement support (not just volumetric)
- [ ] Implement T2/FLAIR progression detection for non-enhancing tumors
- [ ] Add steroid dose documentation field
- [ ] Create RANO-BNO validation test suite with published case examples

---

### 1.2 Volumetric Measurement Accuracy

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - Volume is the primary tracking metric |
| **Dependencies** | ABC/2 formula, ground truth masks |
| **Complexity** | Medium (2 weeks) |
| **Definition of Done** | ABC/2 estimate within 15% of marching-cubes volume on 100+ tumor masks; voxel spacing correctly applied |

**Tasks**:
- [ ] Validate ABC/2 formula against true volumetric integration
- [ ] Add voxel spacing awareness (currently assumes 1mm isotropic)
- [ ] Implement connected-component filtering for multi-focal tumors
- [ ] Add volume confidence intervals based on segmentation uncertainty

---

### 1.3 Multi-Reader Ground Truth Validation

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - Establishes clinical credibility |
| **Dependencies** | Expert annotations, IRB approval |
| **Complexity** | High (4-6 weeks, requires clinical collaboration) |
| **Definition of Done** | Inter-rater agreement (Cohen's kappa > 0.7) documented; system performance within expert variability |

**Tasks**:
- [ ] Partner with neuroradiology for 100-case annotation set
- [ ] Implement Dice/Hausdorff metrics vs. expert consensus
- [ ] Document systematic biases (over/under-segmentation by region)
- [ ] Create "expert disagreement" flag for ambiguous cases

---

### 1.4 WHO 2021 Molecular Integration

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - Modern glioma classification requires molecular markers |
| **Dependencies** | `src/who_layer/`, `src/radiogenomics/` |
| **Complexity** | High (6-8 weeks) |
| **Definition of Done** | IDH prediction AUC > 0.80 on held-out TCGA/CPTAC test set; 1p/19q placeholder for future |

**Tasks**:
- [ ] Train IDH mutation predictor on TCGA-GBM/LGG
- [ ] Validate on CPTAC-GBM external cohort
- [ ] Integrate IDH status into WHO tumor family mapping
- [ ] Add molecular marker confidence thresholds (refuse prediction below threshold)
- [ ] Document limitations: imaging-only, not tissue diagnosis

---

### 1.5 Age-Aware Grading

| Attribute | Value |
|-----------|-------|
| **Impact** | Medium - Pediatric tumors have different biology |
| **Dependencies** | `src/who_layer/mapping.py`, age input from UI |
| **Complexity** | Low (1 week) |
| **Definition of Done** | Pediatric (<18) vs. adult domain correctly applied; pediatric-specific tumor types (DIPG, ependymoma) in vocabulary |

**Tasks**:
- [ ] Expand tumor family taxonomy for pediatric types
- [ ] Add age-specific prevalence priors
- [ ] Test against PBTA (Pediatric Brain Tumor Atlas) cases

---

## Phase 2: Modeling Upgrade

**Goal**: Replace stubs with SOTA models and enable true 3D analysis.

### 2.1 nnU-Net SOTA Segmentation

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - nnU-Net is current SOTA for medical segmentation |
| **Dependencies** | `nnunetv2>=2.2`, pretrained BraTS weights |
| **Complexity** | Medium (2-3 weeks) |
| **Definition of Done** | nnU-Net inference runs on BraTS-style input; Dice > 0.85 on BraTS 2021 test set |

**Tasks**:
- [ ] Uncomment nnunetv2 in requirements.txt
- [ ] Download pretrained BraTS 2021 weights
- [ ] Implement `NNUNetSegmenter.segment()` with proper preprocessing
- [ ] Add GPU memory management for 3D volumes
- [ ] Benchmark against current ResNet-50 segmentation

---

### 2.2 VTK Flying Edges Mesh Generation

| Attribute | Value |
|-----------|-------|
| **Impact** | Medium - Faster mesh generation with better topology |
| **Dependencies** | `vtk>=9.0`, `src/flying_edges_mesh.py` |
| **Complexity** | Low (1 week) |
| **Definition of Done** | Mesh generation 2x faster than skimage marching_cubes; watertight meshes for 3D printing |

**Tasks**:
- [ ] Uncomment vtk in requirements.txt
- [ ] Implement VTK Flying Edges backend
- [ ] Add mesh simplification and smoothing
- [ ] Export STL/PLY formats for 3D printing

---

### 2.3 True 3D Volume from DICOM Series

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - Enables real volumetric analysis (not 2D-to-3D hallucination) |
| **Dependencies** | `src/multi_slice_loader.py`, `src/dicom_loader.py` |
| **Complexity** | Medium (3 weeks) |
| **Definition of Done** | Load DICOM series, preserve spacing/orientation, segment in 3D |

**Tasks**:
- [ ] Implement DICOM series sorting by InstanceNumber/SliceLocation
- [ ] Handle oblique acquisitions (preserve affine transform)
- [ ] Add series selection UI for multi-series studies
- [ ] Integrate with nnU-Net for true 3D segmentation

---

### 2.4 Multimodal Fusion (T1, T1ce, T2, FLAIR)

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - BraTS-style analysis requires all modalities |
| **Dependencies** | `src/multimodal_loader.py`, co-registered volumes |
| **Complexity** | Medium (3 weeks) |
| **Definition of Done** | Load 4 modalities, perform channel-wise fusion, improve segmentation Dice by 5% |

**Tasks**:
- [ ] Implement modality co-registration (FSL FLIRT or ANTs)
- [ ] Add modality-specific normalization (z-score per modality)
- [ ] Train or fine-tune model on multi-channel input
- [ ] Handle missing modalities gracefully

---

### 2.5 Radiogenomics Predictor Suite

| Attribute | Value |
|-----------|-------|
| **Impact** | Medium - Enables molecular subtyping from imaging |
| **Dependencies** | `src/radiogenomics/`, TCGA/CPTAC datasets |
| **Complexity** | High (6-8 weeks) |
| **Definition of Done** | IDH AUC > 0.80, MGMT methylation AUC > 0.70 |

**Tasks**:
- [ ] Implement IDH-mutant vs. IDH-wildtype classifier
- [ ] Add MGMT methylation prediction
- [ ] Add 1p/19q codeletion prediction for oligodendroglioma
- [ ] Document radiogenomics limitations and uncertainty

---

## Phase 3: Productization

**Goal**: Make the system deployable and integrable with hospital systems.

### 3.1 DICOM Server Integration (Orthanc/DCM4CHEE)

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - Enables clinical workflow integration |
| **Dependencies** | pynetdicom, Orthanc REST API |
| **Complexity** | Medium (3 weeks) |
| **Definition of Done** | Query/Retrieve studies from PACS, auto-route results back |

**Tasks**:
- [ ] Implement DICOM C-FIND/C-MOVE client
- [ ] Add DICOM C-STORE for sending results
- [ ] Create structured report (DICOM SR) output
- [ ] Add worklist integration for study selection

---

### 3.2 HL7 FHIR API

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - Modern healthcare interoperability |
| **Dependencies** | fhir.resources, SMART on FHIR |
| **Complexity** | High (4-6 weeks) |
| **Definition of Done** | FHIR DiagnosticReport resource generated; SMART on FHIR launch context supported |

**Tasks**:
- [ ] Implement FHIR DiagnosticReport for findings
- [ ] Add FHIR ImagingStudy reference
- [ ] Implement SMART on FHIR authentication
- [ ] Support EHR launch context (patient ID, encounter)

---

### 3.3 Docker Production Deployment

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - Enables reproducible deployment |
| **Dependencies** | Dockerfile, docker-compose.yml (already exist) |
| **Complexity** | Low (1-2 weeks) |
| **Definition of Done** | Single-command deployment; GPU support; health checks |

**Tasks**:
- [ ] Optimize Dockerfile for smaller image size
- [ ] Add NVIDIA Container Toolkit integration
- [ ] Implement readiness/liveness probes
- [ ] Add Kubernetes manifests for orchestration
- [ ] Document deployment procedures

---

### 3.4 Performance Optimization

| Attribute | Value |
|-----------|-------|
| **Impact** | Medium - Reduces inference latency |
| **Dependencies** | ONNX Runtime, TensorRT |
| **Complexity** | Medium (3 weeks) |
| **Definition of Done** | Stage-1 inference < 500ms; Stage-2 inference < 30s on GPU |

**Tasks**:
- [ ] Export models to ONNX format
- [ ] Benchmark ONNX Runtime vs. PyTorch
- [ ] Implement batch inference for throughput
- [ ] Add TensorRT optimization for NVIDIA GPUs
- [ ] Profile memory usage and optimize

---

### 3.5 Multi-Tenant Patient Database

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - Enables multi-site deployment |
| **Dependencies** | PostgreSQL, SQLAlchemy ORM |
| **Complexity** | Medium (3 weeks) |
| **Definition of Done** | Site isolation enforced; connection pooling; backup/restore procedures |

**Tasks**:
- [ ] Migrate from SQLite to PostgreSQL
- [ ] Add site_id column for multi-tenancy
- [ ] Implement row-level security
- [ ] Add database migration tooling (Alembic)
- [ ] Document backup and disaster recovery

---

## Phase 4: Infrastructure & Safety

**Goal**: Ensure the system is secure, auditable, and maintainable.

### 4.1 Audit Logging (HIPAA/GDPR)

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - Required for regulatory compliance |
| **Dependencies** | Structured logging, immutable audit store |
| **Complexity** | Medium (2-3 weeks) |
| **Definition of Done** | All PHI access logged; logs immutable; retention policy enforced |

**Tasks**:
- [ ] Implement audit log for all patient data access
- [ ] Add user identity tracking (who accessed what)
- [ ] Create immutable audit storage (append-only)
- [ ] Implement log retention and purging policies
- [ ] Add GDPR data subject request support (export/delete)

---

### 4.2 Input Validation & Rate Limiting

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - Security hardening |
| **Dependencies** | Flask-Limiter, pydantic |
| **Complexity** | Low (1-2 weeks) |
| **Definition of Done** | All inputs validated; rate limits enforced; no injection vulnerabilities |

**Tasks**:
- [ ] Add pydantic models for API request validation
- [ ] Implement file type verification (not just extension)
- [ ] Add rate limiting per user/IP
- [ ] Sanitize all user inputs for XSS/injection
- [ ] Add CORS policy configuration

---

### 4.3 Model Versioning & A/B Testing

| Attribute | Value |
|-----------|-------|
| **Impact** | Medium - Enables safe model updates |
| **Dependencies** | MLflow or custom registry |
| **Complexity** | Medium (3 weeks) |
| **Definition of Done** | Models versioned with metadata; A/B rollout supported; rollback < 5 minutes |

**Tasks**:
- [ ] Implement model registry with version tracking
- [ ] Add model metadata (training data, metrics, timestamp)
- [ ] Implement A/B testing framework (split traffic)
- [ ] Add rollback mechanism for model versions
- [ ] Create model promotion pipeline (staging -> production)

---

### 4.4 Continuous Monitoring & Drift Detection

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - Catches degradation before clinical impact |
| **Dependencies** | Prometheus, Grafana, custom metrics |
| **Complexity** | Medium (3 weeks) |
| **Definition of Done** | Dashboard with key metrics; drift alerts; weekly performance reports |

**Tasks**:
- [ ] Instrument code with Prometheus metrics
- [ ] Track inference latency, throughput, error rates
- [ ] Implement input distribution monitoring (detect domain shift)
- [ ] Add prediction confidence distribution tracking
- [ ] Create alerting rules for anomalies

---

### 4.5 Uncertainty Thresholds for Clinical Flags

| Attribute | Value |
|-----------|-------|
| **Impact** | HIGH - Prevents overconfident predictions in ambiguous cases |
| **Dependencies** | `src/uncertainty_utils.py`, calibration |
| **Complexity** | Medium (2-3 weeks) |
| **Definition of Done** | Entropy threshold calibrated on validation set; "needs review" flag for uncertain cases |

**Tasks**:
- [ ] Calibrate entropy thresholds on held-out data
- [ ] Add "needs review" flag for high-entropy predictions
- [ ] Implement Monte Carlo Dropout for epistemic uncertainty
- [ ] Track uncertainty distribution over time
- [ ] Document uncertainty interpretation for clinicians

---

### 4.6 Explainability Audit Trail

| Attribute | Value |
|-----------|-------|
| **Impact** | Medium - Supports clinical decision-making |
| **Dependencies** | GradCAM, SHAP, structured storage |
| **Complexity** | Medium (2-3 weeks) |
| **Definition of Done** | GradCAM saved with every prediction; SHAP values available on request |

**Tasks**:
- [ ] Store GradCAM overlays with prediction results
- [ ] Add SHAP explanation generation (on-demand)
- [ ] Create explainability summary in reports
- [ ] Document interpretation guidelines for clinicians
- [ ] Add explanation comparison across model versions

---

## Priority Matrix

| Phase | Item | Priority | Effort | Impact |
|-------|------|----------|--------|--------|
| 1 | RANO-BNO Compliance | P0 | Medium | HIGH |
| 1 | Volumetric Accuracy | P0 | Medium | HIGH |
| 1 | WHO Molecular Integration | P1 | High | HIGH |
| 2 | nnU-Net Segmentation | P1 | Medium | HIGH |
| 2 | True 3D from DICOM | P1 | Medium | HIGH |
| 3 | DICOM Server Integration | P1 | Medium | HIGH |
| 3 | Docker Production Deploy | P2 | Low | HIGH |
| 4 | Audit Logging | P0 | Medium | HIGH |
| 4 | Uncertainty Thresholds | P1 | Medium | HIGH |
| 4 | Monitoring & Drift | P2 | Medium | HIGH |

---

## Immediate Next Steps (Top 3 Tasks)

1. **Implement RANO-BNO Compliant Progression** (`src/patient_tracking/longitudinal.py`)
   - Align thresholds with published RANO-BNO criteria
   - Add bidimensional measurement support
   - Estimated: 2-3 weeks

2. **Enable nnU-Net Segmentation** (`src/nnunet_segmenter.py`)
   - Uncomment nnunetv2 dependency
   - Download pretrained BraTS weights
   - Implement full inference pipeline
   - Estimated: 2-3 weeks

3. **Add Audit Logging** (new `src/audit/` module)
   - Create audit log schema
   - Instrument patient data access
   - Add immutable storage backend
   - Estimated: 2-3 weeks

---

## Appendix: Key File References

| Module | Path | Purpose |
|--------|------|---------|
| Orchestrator | `src/app_orchestrator.py` | Unified processing interface |
| Stage-1 Loader | `src/stage1_loader.py` | Model loading and preprocessing |
| Patient DB | `src/patient_tracking/database.py` | SQLite patient storage |
| Longitudinal | `src/patient_tracking/longitudinal.py` | RANO-inspired analysis |
| WHO Layer | `src/who_layer/mapping.py` | Tumor family classification |
| nnU-Net | `src/nnunet_segmenter.py` | SOTA segmentation (stub) |
| Multimodal | `src/multimodal_loader.py` | BraTS-style loading |
| BraTS Eval | `src/eval_brats_benchmark.py` | Dice/Hausdorff metrics |

---

*Roadmap generated by AutoScanAI analysis pipeline. Research use only.*
