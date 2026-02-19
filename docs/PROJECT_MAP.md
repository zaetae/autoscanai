# AutoScanAI Project Map

Generated: 2026-02-13

---

## System Diagram (Text)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              INPUT LAYER                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│  [DICOM/NIfTI/JPEG]  →  dicom_loader.py / multi_slice_loader.py             │
│                       →  dicom_preprocessing.py                              │
│                       →  pipeline_modes.py (2D vs 3D detection)              │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           PREPROCESSING                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│  transforms_config.py      →  Normalize (ImageNet grayscale)                 │
│  preprocessing_enhancement.py →  Adaptive preprocessing                      │
│  brain_mask.py             →  Brain extraction / skull stripping             │
│  domain_normalization.py   →  Domain adaptation                              │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        MODEL INFERENCE                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│  model_factory.py          →  ResNet18/ResNet50 (1-ch grayscale, 4-class)   │
│  model_prediction.py       →  Inference wrapper                              │
│  tta_inference.py          →  Test-time augmentation                         │
│  uncertainty_quantification.py →  MC Dropout / ensemble uncertainty          │
│  calibration_utils.py      →  Temperature scaling                            │
│                                                                              │
│  Classes: glioma | meningioma | pituitary | notumor                          │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │
                        ┌────────┴────────┐
                        ▼                 ▼
┌─────────────────────────────┐  ┌────────────────────────────────────────────┐
│     EXPLAINABILITY          │  │        3D RECONSTRUCTION                    │
├─────────────────────────────┤  ├────────────────────────────────────────────┤
│ cam_methods.py (GradCAM++)  │  │ brain_3d_reconstructor.py (depth network)  │
│ cam_volume.py (3D CAM)      │  │ sdf_tumor_extruder.py (SDF extrusion)      │
│ cam_fusion.py (multi-CAM)   │  │ flying_edges_mesh.py (mesh generation)     │
│ cam_quality_gate.py         │  │ atlas_brain_3d.py (brain atlas)            │
│ tumor_mask_from_gradcam.py  │  │ spatial_metadata.py (coordinate tracking)  │
│ medical_llm_explainer.py    │  │ medsam_segmenter.py (optional refinement)  │
└────────────────┬────────────┘  └─────────────────────┬──────────────────────┘
                 │                                      │
                 └──────────────┬───────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         RELIABILITY & METRICS                                │
├─────────────────────────────────────────────────────────────────────────────┤
│  reliability.py            →  Green/Yellow/Red badge system                  │
│  metrics.py                →  2D/3D metrics (area, volume, centroid)         │
│  geometry_metrics.py       →  Shape analysis (circularity, compactness)      │
│  conformal.py              →  Conformal prediction sets                      │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          OUTPUT LAYER                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│  app_orchestrator.py       →  ScanResult dataclass (single output contract)  │
│                                                                              │
│  Outputs:                                                                    │
│    - tumor_mask_2d (H,W)           - brain_volume_3d (H,W,D)                │
│    - gradcam_heatmap               - medical_explanation (LLM text)          │
│    - mesh exports (.obj/.stl)      - confidence + uncertainty                │
│    - reliability badge             - volume metrics (ABC/2)                  │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           UI / API                                           │
├─────────────────────────────────────────────────────────────────────────────┤
│  app.py / app_flask.py     →  Flask REST API (port 5001)                     │
│  app_streamlit.py          →  Streamlit UI (port 8501)                       │
│  templates/                →  HTML templates                                 │
│  static/                   →  CSS, JS, images                                │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Key Files by Category

### 1. Entry Points & Orchestration
| File | Description |
|------|-------------|
| `app.py` | Flask app entry point (basic) |
| `app_flask.py` | Full-featured Flask API with all endpoints |
| `app_streamlit.py` | Streamlit interactive UI |
| `src/app_orchestrator.py` | Central orchestrator, single output contract (ScanResult) |
| `src/pipeline_modes.py` | Detects 2D vs 3D input mode, sets reliability flags |

### 2. Data Loading & Preprocessing
| File | Description |
|------|-------------|
| `src/dicom_loader.py` | DICOM file loading with metadata extraction |
| `src/dicom_preprocessing.py` | DICOM-specific preprocessing pipeline |
| `src/multi_slice_loader.py` | Multi-slice DICOM series loader |
| `src/multimodal_loader.py` | T1/T2/FLAIR multimodal MRI loader |
| `src/stage1_loader.py` | Stage 1 classifier input preparation |
| `src/transforms_config.py` | Centralized transforms (ImageNet normalization) |
| `src/preprocessing_enhancement.py` | Adaptive preprocessing strategies |
| `src/brain_mask.py` | Brain extraction / skull stripping |
| `src/domain_normalization.py` | Domain shift normalization |

### 3. Datasets & Splits
| File | Description |
|------|-------------|
| `src/dataset.py` | Basic PyTorch dataset for brain MRI |
| `src/dataset_mixed.py` | Mixed-domain dataset handling |
| `src/datasets/external_dataset.py` | External dataset adapter (Kaggle, etc.) |
| `configs/datasets/` | Dataset path configurations |

### 4. Model Architecture & Factory
| File | Description |
|------|-------------|
| `src/model_factory.py` | Centralized model creation (ResNet18/50) |
| `src/model.py` | Basic model definition |
| `src/model_prediction.py` | Inference wrapper with softmax/logits |
| `src/tta_inference.py` | Test-time augmentation ensemble |
| `models/` | Checkpoint storage (~50 weights) |

### 5. Training Scripts
| File | Description |
|------|-------------|
| `src/train_resnet18_improved.py` | Main ResNet18 training with augmentation |
| `src/train_unified_ft.py` | Unified fine-tuning across domains |
| `src/train_distillation.py` | Knowledge distillation training |
| `scripts/train_cam_consistency.py` | CAM-guided consistency training |
| `scripts/train_progressive_domain.py` | Progressive domain adaptation |

### 6. Evaluation & Metrics
| File | Description |
|------|-------------|
| `src/metrics.py` | Centralized 2D/3D metrics (area, volume, centroid) |
| `src/metrics_logger.py` | Metrics logging to JSON |
| `src/geometry_metrics.py` | Shape metrics (circularity, elongation) |
| `src/eval_external.py` | External dataset evaluation |
| `src/eval_brats_benchmark.py` | BraTS benchmark evaluation |
| `src/calibration_utils.py` | Temperature scaling calibration |
| `src/conformal.py` | Conformal prediction for uncertainty sets |
| `scripts/eval_classifier.py` | Classification evaluation script |

### 7. Explainability (Grad-CAM & LLM)
| File | Description |
|------|-------------|
| `src/cam_methods.py` | GradCAM, GradCAM++, ScoreCAM implementations |
| `src/cam_volume.py` | 3D CAM volume generation |
| `src/cam_fusion.py` | Multi-method CAM fusion |
| `src/cam_postprocess.py` | CAM thresholding and cleanup |
| `src/cam_quality_gate.py` | Quality gate for CAM validity |
| `src/tumor_mask_from_gradcam.py` | Convert CAM to tumor mask |
| `src/medical_llm_explainer.py` | Medical LLM explanations (OpenBioLLM, BioMistral) |
| `src/explanation_context.py` | Context builder for LLM prompts |

### 8. 3D Reconstruction
| File | Description |
|------|-------------|
| `src/brain_3d_reconstructor.py` | U-Net depth estimation for 3D from 2D |
| `src/reconstruct_3d_pipeline.py` | Full 3D reconstruction pipeline |
| `src/sdf_tumor_extruder.py` | SDF-based tumor extrusion |
| `src/flying_edges_mesh.py` | Fast mesh generation (Flying Edges) |
| `src/atlas_brain_3d.py` | Brain atlas overlay |
| `src/spatial_metadata.py` | Coordinate system tracking |
| `src/medsam_segmenter.py` | Optional MedSAM refinement |

### 9. Reliability & Uncertainty
| File | Description |
|------|-------------|
| `src/reliability.py` | Unified reliability badge (green/yellow/red) |
| `src/uncertainty_quantification.py` | MC Dropout, ensemble uncertainty |
| `src/inference_policy.py` | Abstention and routing logic |

---

## Gaps & Risks

### Critical
1. **No type checking** - No mypy/pyright configured; runtime type errors possible
2. **50+ model checkpoints** - No versioning strategy, unclear which is production
3. **Hardcoded paths in training scripts** - Data paths scattered across files

### High
4. **No integration tests** - Unit tests exist but no end-to-end pipeline tests
5. **DICOM PHI handling** - Anonymization exists but no audit trail
6. **LLM explanations unvalidated** - No ground truth for explanation quality
7. **3D from 2D is approximation** - Users may mistake for true volumetric

### Medium
8. **Transform train/inference mismatch risk** - Centralized but easy to bypass
9. **No CI/CD pipeline** - GitHub Actions folder exists but sparse
10. **Duplicate code in app files** - app.py, app_flask.py, app_complete.py overlap
11. **No rate limiting** - Flask API has no request throttling
12. **Memory management** - Large 3D volumes could OOM on small GPUs

---

## Prioritized Improvement Backlog

| # | Priority | Task | Impact | Effort |
|---|----------|------|--------|--------|
| 1 | 🔴 Critical | **Add mypy + strict type checking** | Catch bugs early, safer refactoring | Medium |
| 2 | 🔴 Critical | **Consolidate checkpoints** - Create `models/production/` with versioned weights and manifest | Deployment clarity | Low |
| 3 | 🔴 Critical | **Add integration tests** - End-to-end tests for Flask API and Streamlit | Regression prevention | High |
| 4 | 🟠 High | **Centralize data paths** - Move all paths to `configs/paths.yaml` | Maintainability | Low |
| 5 | 🟠 High | **Add DICOM audit logging** - Track anonymization and access | Compliance | Medium |
| 6 | 🟠 High | **Consolidate app files** - Merge app.py/app_flask.py into single entry | Reduce confusion | Medium |
| 7 | 🟡 Medium | **Add CI pipeline** - Lint + test on PR, type check | Quality gate | Medium |
| 8 | 🟡 Medium | **Document 3D limitations** - Clear disclaimer on 2D→3D approximation | User safety | Low |
| 9 | 🟡 Medium | **Add API rate limiting** - Use Flask-Limiter | Security | Low |
| 10 | 🟢 Low | **GPU memory profiling** - Add memory guards for 3D reconstruction | Stability | Medium |

---

## Quick Reference Commands

```bash
# Run app
python app_flask.py              # Flask API on :5001
streamlit run app_streamlit.py   # Streamlit on :8501

# Test & Lint
make test                        # pytest tests/ -v
make lint                        # flake8 src/

# Training
python src/train_resnet18_improved.py --config configs/baseline.yaml

# Evaluation
python src/eval_external.py --data_root /path/to/data --tag my_eval

# Generate demo artifacts
make demo
```
