# AutoScanAI Pre-Demo Hardening Audit Report

**Date**: 2026-01-26
**Scope**: Shape realism, uncertainty quantification, evaluation pipeline additions

---

## Executive Summary

| Category | Status |
|----------|--------|
| Compilation | **OK** - All .py files compile |
| Tests | **OK** - 343 tests pass |
| Critical Bugs | **None** |
| Demo Killers | **1 Fixed** (bare except), **1 Noted** (large mesh JSON) |
| Overlaps | **3 Identified** - documented below |

---

## 1. What's OK

### Compilation & Tests
- All Python files compile without syntax errors
- **343 tests pass** in 60.78s
- No import errors in main application paths

### API Consistency
- Flask \`/upload\` response fields are stable and documented:
  - \`prediction\`, \`confidence\`, \`probabilities\`, \`entropy\`
  - \`reliability\` (badge, label, color, is_inconclusive, guidance)
  - \`needs_review\`, \`has_3d\`, \`gradcam_image\`, \`explanation\`
  - \`motion_detected\`, \`triage_level\`
- Environment variables follow \`UNCERTAINTY_*\` naming convention

### Output Directories
- All scripts use \`mkdir(parents=True, exist_ok=True)\` pattern - safe

---

## 2. What's Risky (But Not Blocking)

### 2.1 Large JSON Payloads (Mesh Data)
**Location**: \`app_flask.py:1038-1039\`
**Issue**: Vertices/faces returned inline as \`.tolist()\` - up to 50K vertices = ~600KB JSON
**Risk**: Slow response, client memory issues on mobile
**Recommendation**: For demo, acceptable. Long-term: return mesh file paths + metadata only.

### 2.2 Hardcoded Absolute Paths (Training Scripts Only)
**Files affected** (not demo-critical):
- \`src/export_maxwell_to_onnx_legacy.py\`
- \`src/train_maxwell_motion_ft.py\`
- \`src/train_resnet50_motion_ft.py\`
- \`src/eval_abouali_maxwell_aug.py\`
- And 10+ other training/eval scripts

**Risk**: Zero for demo - these are development/training scripts
**Recommendation**: Leave as-is; refactor post-demo if needed

### 2.3 Hardcoded CUDA in Examples
**Location**: \`src/app_orchestrator.py:1082, 1111\`
**Issue**: \`device='cuda'\` in example functions only
**Risk**: Low - these are docstring examples, not production code
**Recommendation**: Changed to 'auto' (see fixes below)

---

## 3. What Was Broken (Fixed)

### 3.1 Bare \`except:\` Statements
**Fixed**:
- \`src/slicer_3d_generator.py:141\` - Changed to \`except Exception:\`
- \`scripts/smoke_patient_tracking_e2e.py:639\` - Changed to \`except OSError:\`

---

## 4. Overlapping/Duplicate Implementations

### 4.1 \`predictive_entropy()\` - 3 Implementations
| File | Line | Status |
|------|------|--------|
| \`src/uncertainty_utils.py\` | 101 | **KEEP** - Used by app_flask, app_streamlit |
| \`src/uncertainty_quantification.py\` | 96 | **KEEP** - Uses numpy, for new uncertainty module |
| \`src/predict_with_uncertainty.py\` | 71 | **DEPRECATE** - Duplicate of utils version |

**Recommendation**: Add deprecation note to \`predict_with_uncertainty.py\`

### 4.2 ECE/Calibration Metrics - 2 Implementations
| File | Function | Status |
|------|----------|--------|
| \`src/metrics/calibration_metrics.py\` | \`expected_calibration_error()\` | **KEEP** - Original |
| \`scripts/eval_uncertainty.py\` | \`compute_ece()\` | **KEEP** - Script-specific, simpler |

**Recommendation**: No action needed - different use cases

### 4.3 \`compute_metrics()\` - 3 Implementations
| File | Purpose | Status |
|------|---------|--------|
| \`scripts/eval_classifier.py:381\` | Classification eval | **KEEP** - New unified |
| \`src/eval_external.py:152\` | External dataset eval | **KEEP** - Dataset-specific |
| \`src/tumor_regularizer.py:413\` | 3D shape metrics | **KEEP** - Different domain |

**Recommendation**: No action - different domains

---

## 5. Dead Code (Never Imported)

The following \`src/\` modules are not directly imported by apps/scripts/tests:
- \`advanced_3d_visualizer.py\`
- \`baseline_eval.py\`
- \`calibrate_*_temperature.py\` (multiple)
- \`demo_reporting_multidomain50.py\`
- \`diffusion_slice_generator.py\`

**Assessment**: These are standalone scripts/experiments, not dead code.
**Recommendation**: Leave as-is; they're utility scripts run directly.

---

## 6. TODO/FIXME Audit

Only **1 TODO** found in production code:
\`\`\`
src/sdf_tumor_extruder.py:683: # TODO (Phase 2): Add learned shape prior integration
\`\`\`
**Risk**: None - clearly marked as future work

---

## 7. Recommended Next Actions (Ordered)

1. **[DONE]** Fix bare except statements
2. **[DONE]** Fix hardcoded CUDA in app_orchestrator examples
3. **[DONE]** Add deprecation note to predict_with_uncertainty.py
4. **[POST-DEMO]** Refactor mesh API to return file paths instead of inline data
5. **[POST-DEMO]** Consolidate uncertainty implementations behind single API
6. **[POST-DEMO]** Replace hardcoded paths in training scripts with Path(__file__).parent

---

## 8. Verification Commands

Run these after applying fixes:

\`\`\`bash
# 1. Compile check all files
find . -name "*.py" -type f | xargs -I {} python -m py_compile {}

# 2. Run full test suite
python -m pytest tests/ -v --tb=short

# 3. Verify Flask app starts
python app_flask.py &
curl http://localhost:5001/health
kill %1

# 4. Verify no bare except remaining
grep -rn "except:\s*$" --include="*.py" src/ scripts/ | grep -v "#"
\`\`\`

---

*Report generated by pre-demo hardening audit*
