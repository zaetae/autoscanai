# AutoScanAI Demo Assets Index
## February 2026

---

## Summary Statistics

| Category | Count |
|----------|-------|
| **Total image files in project** | 95,284 |
| **Demo presentation images** | 100+ |
| **Demo folders** | 3 main directories |

---

## 1. February Demo (demofeb/)

Key slides for the main presentation:

| File | Description |
|------|-------------|
| `00_session_overview.png` | Project overview and scope |
| `01_threshold_tuning.png` | Reliability threshold optimization |
| `02_graded_penalties.png` | Graded penalty system for errors |
| `03_invalid_class.png` | Invalid class detection |
| `04_brain_consistency.png` | Multi-view brain consistency checking |
| `05_preprocess_selector.png` | Automatic preprocessing selection |
| `07_test_suite.png` | Comprehensive test coverage |
| `08_invalid_examples_grid.png` | Examples of detected invalid inputs |
| `09_final_dashboard.png` | Final system dashboard view |
| `10_conformal_prediction.png` | Conformal prediction sets |
| `11_ssl_contrastive.png` | Self-supervised contrastive learning |
| `12_domain_normalization.png` | Cross-domain normalization |
| `12b_domain_profiles.png` | Domain profile analysis |
| `13_brain_mask.png` | Brain masking pipeline |
| `14_progressive_domain.png` | Progressive domain adaptation |
| `15_domain_adaptation.png` | Full domain adaptation results |
| `16_cam_compactness_regularizer.png` | CAM regularization training |
| `debug_mask_vs_unmasked.png` | Masked vs unmasked comparison |

---

## 2. Friday Presentation (friday/)

Focused demo materials:

| File | Description |
|------|-------------|
| `01_structured_explanation.png` | Structured explanation interface |
| `02_generic_explanation_problem.png` | Why generic explanations fail |
| `03_disclaimer_text.png` | Medical disclaimer requirements |
| `04_3d_brain_tumor_visualization.png` | 3D brain tumor rendering |
| `05_single_2d_mri_slice.png` | Input 2D MRI slice example |
| `06_mni152_atlas_brain_reference.png` | MNI152 atlas reference |
| `07a_artifact_slab_tumor.png` | Artifact: slab-like tumor |
| `07b_artifact_streaks_banding.png` | Artifact: streaks/banding |
| `07c_improved_realistic_tumor.png` | Improved realistic tumor |
| `08a_debug_slice_montage.png` | Debug: slice montage view |
| `08b_debug_pipeline_visualization.png` | Debug: full pipeline steps |
| `08c_debug_multiview.png` | Debug: multi-view analysis |
| `09_reference_only_atlas_disclaimer.png` | Atlas disclaimer notice |
| `10_key_lessons.png` | Key lessons learned |

---

## 3. Demo Artifacts (demo_artifacts/)

### Latest Evaluation (demo_artifacts/latest_eval/perf/)

| File | Description |
|------|-------------|
| `perf_bar_chart.png` | Performance bar chart comparison |
| `confusion_matrices.png` | Confusion matrices for all models |
| `calibration_curve.png` | ECE calibration curves |

### GradCAM Examples (demo_artifacts/20260202_*/gradcam/)

| Category | Files |
|----------|-------|
| **Good cases** | `looks_ok_pituitary_*.png` |
| **Problematic cases** | `problematic_diffuse_*.png` |
| **Skull background issues** | `skull_background_*.png` |

### Uncertainty Visualization (demo_artifacts/20260202_*/perf/)

| File | Description |
|------|-------------|
| `uncertainty_card_high.png` | High confidence example |
| `uncertainty_card_medium.png` | Medium confidence example |
| `uncertainty_card_low.png` | Low confidence example |

### Architecture Diagrams (demo_artifacts/*/arch/)

| File | Description |
|------|-------------|
| `architecture_comparison.png` | ResNet-18 vs ResNet-50 |
| `architecture_details.png` | Detailed layer breakdown |
| `resnet18_torchviz.png` | ResNet-18 graph visualization |
| `resnet50_torchviz.png` | ResNet-50 graph visualization |

### Training Metrics (demo_artifacts/*/train/)

| File | Description |
|------|-------------|
| `loss_curve.png` | Training loss over epochs |
| `accuracy_curve.png` | Accuracy progression |
| `combined_metrics.png` | All metrics combined |
| `training_metrics.png` | Summary metrics |

### UI Screenshots (demo_artifacts/ui/)

| File | Description |
|------|-------------|
| `ui_ok_http404.png` | Normal prediction UI |
| `ui_low_conf_warning_http404.png` | Low confidence warning |
| `ui_no_cam_warning_http404.png` | No CAM available warning |
| `ui_reliability_red_http404.png` | Low reliability alert |

---

## 4. Key Metrics Files (JSON)

### Performance Data
- `demo_artifacts/latest_eval/perf/detailed_results.json` - Full evaluation results
- `demo_artifacts/latest_eval/perf/calibration_summary.json` - ECE metrics

### Model Configuration
- `models/conformal_params.json` - Conformal prediction parameters
- `baselines/v1/thresholds.json` - All reliability thresholds

### Training Logs
- `demo_artifacts/*/train/training_metrics.json` - Training histories

---

## 5. Recommended Presentation Order

### For Technical Audience:

1. `demofeb/00_session_overview.png` - Start here
2. `demo_artifacts/latest_eval/perf/perf_bar_chart.png` - Show accuracy
3. `demo_artifacts/latest_eval/perf/calibration_curve.png` - Show calibration
4. `demofeb/10_conformal_prediction.png` - Uncertainty quantification
5. `demofeb/13_brain_mask.png` - Brain segmentation
6. GradCAM panels - Explainability
7. `friday/04_3d_brain_tumor_visualization.png` - 3D output

### For Clinical Audience:

1. `friday/05_single_2d_mri_slice.png` - Input example
2. `friday/01_structured_explanation.png` - Output explanation
3. `friday/03_disclaimer_text.png` - Safety disclaimers
4. `demofeb/09_final_dashboard.png` - Dashboard overview
5. Uncertainty cards - Confidence communication
6. `friday/04_3d_brain_tumor_visualization.png` - 3D visualization

---

## 6. How to View

```bash
# Open specific image
open demofeb/00_session_overview.png

# Open all February demo images
open demofeb/*.png

# Open all Friday presentation images
open friday/*.png

# View in image viewer
eog demo_artifacts/latest_eval/perf/*.png
```

---

*Generated: February 11, 2026*
