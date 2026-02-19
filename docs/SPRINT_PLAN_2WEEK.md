# AutoScanAI 2-Week Reliability & Demo Sprint Plan

**Goal:** Improve reproducibility, evaluation correctness, explainability clarity, and demo readiness.

**Duration:** 2 weeks (10 working days)

---

## Sprint Backlog (10 Tasks)

| # | Task | Impact | Effort | Week | Priority |
|---|------|--------|--------|------|----------|
| 1 | **Create model version manifest** | High | S | 1 | 🔴 P0 |
| 2 | **Add end-to-end integration test** | High | M | 1 | 🔴 P0 |
| 3 | **Add GradCAM quality validation tests** | High | M | 1 | 🔴 P0 |
| 4 | **Create single-command demo script** | High | S | 1 | 🟠 P1 |
| 5 | **Add reproducibility seed controls** | Med | S | 1 | 🟠 P1 |
| 6 | **Consolidate app entry points** | Med | M | 2 | 🟠 P1 |
| 7 | **Add metrics regression tests** | Med | M | 2 | 🟡 P2 |
| 8 | **Document 3D limitations in UI** | Med | S | 2 | 🟡 P2 |
| 9 | **Add LLM explanation validation** | Low | M | 2 | 🟡 P2 |
| 10 | **Create evaluation golden dataset** | Med | L | 2 | 🟢 P3 |

**Effort Key:** S = <4 hours, M = 4-8 hours, L = 1-2 days

---

## Top 3 Task Details

### Task 1: Create Model Version Manifest

**Problem:** 50+ checkpoints in `models/` with no clear production model. `latest.json` only tracks 2 files.

**Files to change:**
- `models/manifest.json` - CREATE: Version manifest with metadata
- `src/model_factory.py` - MODIFY: Load from manifest instead of hardcoded paths
- `configs/model_versions.yaml` - CREATE: Human-readable model registry

**Implementation steps:**

1. Audit all `.pth` files, identify production candidates
2. Create `models/manifest.json`:
```json
{
  "version": "1.0.0",
  "production": {
    "classifier": {
      "path": "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth",
      "backbone": "resnet18",
      "num_classes": 4,
      "accuracy": 0.94,
      "trained_on": "maxwell_aug",
      "calibrated": true,
      "sha256": "abc123..."
    }
  },
  "experimental": { ... }
}
```
3. Update `model_factory.py` to read from manifest:
```python
def get_production_checkpoint() -> Path:
    manifest = load_manifest()
    return MODELS_DIR / manifest["production"]["classifier"]["path"]
```
4. Add SHA256 verification on load (optional but recommended)
5. Archive unused checkpoints to `models/archive/`

**Acceptance criteria:**
- [ ] `models/manifest.json` exists with all production model metadata
- [ ] `model_factory.py` loads from manifest by default
- [ ] Running `python -c "from src.model_factory import get_model; get_model()"` succeeds
- [ ] SHA256 of loaded weights matches manifest (if implemented)

**Tests to add:**
- `tests/test_model_manifest.py::test_manifest_exists` - Verify manifest file present
- `tests/test_model_manifest.py::test_manifest_valid_json` - JSON schema validation
- `tests/test_model_manifest.py::test_production_checkpoint_loadable` - Can load production model
- `tests/test_model_manifest.py::test_checkpoint_sha256_matches` - Integrity check

---

### Task 2: Add End-to-End Integration Test

**Problem:** 1578 unit tests exist but no test that exercises the full pipeline from input to output.

**Files to change:**
- `tests/test_integration_e2e.py` - CREATE: End-to-end integration test
- `tests/fixtures/` - CREATE: Test fixtures directory
- `tests/fixtures/sample_mri.jpg` - ADD: Sample test image (public domain or synthetic)

**Implementation steps:**

1. Create test fixtures directory with sample inputs:
   - `sample_mri.jpg` - Valid brain MRI slice
   - `sample_notumor.jpg` - Brain without tumor
   - `invalid_image.txt` - For error handling test

2. Create `tests/test_integration_e2e.py`:
```python
"""End-to-end integration tests for AutoScanAI pipeline."""

import pytest
from pathlib import Path
from PIL import Image
import numpy as np

# Test the main orchestrator
from src.app_orchestrator import AutoScanOrchestrator, ScanResult

FIXTURES = Path(__file__).parent / "fixtures"


class TestEndToEndPipeline:
    """Integration tests for full pipeline."""

    @pytest.fixture
    def orchestrator(self):
        return AutoScanOrchestrator()

    def test_full_pipeline_tumor_image(self, orchestrator):
        """Test complete pipeline with tumor image."""
        result = orchestrator.process_image(FIXTURES / "sample_mri.jpg")

        assert isinstance(result, ScanResult)
        assert result.status in ("success", "partial")
        assert result.predicted_class in ("glioma", "meningioma", "pituitary", "notumor")
        assert 0.0 <= result.prediction_confidence <= 1.0
        assert result.tumor_mask_2d.shape[0] > 0
        assert result.gradcam_heatmap is not None

    def test_full_pipeline_no_tumor(self, orchestrator):
        """Test pipeline with notumor image."""
        result = orchestrator.process_image(FIXTURES / "sample_notumor.jpg")

        assert result.status == "success"
        assert result.predicted_class == "notumor"

    def test_reliability_badge_present(self, orchestrator):
        """Test reliability badge is computed."""
        result = orchestrator.process_image(FIXTURES / "sample_mri.jpg")

        result_dict = result.to_dict()
        assert "reliability" in result_dict or result.reliability is not None

    def test_invalid_input_handled(self, orchestrator):
        """Test graceful handling of invalid input."""
        result = orchestrator.process_image(FIXTURES / "invalid_image.txt")

        assert result.status == "failed"
        assert len(result.warnings) > 0
```

3. Add Makefile target:
```makefile
test-integration:
    python3 -m pytest tests/test_integration_e2e.py -v
```

**Acceptance criteria:**
- [ ] `make test-integration` passes
- [ ] Tests exercise: image load → preprocess → classify → CAM → reliability
- [ ] Invalid inputs are handled gracefully (no crashes)
- [ ] Test runs in < 30 seconds on CPU

**Tests to add:**
- `tests/test_integration_e2e.py::TestEndToEndPipeline::test_full_pipeline_tumor_image`
- `tests/test_integration_e2e.py::TestEndToEndPipeline::test_full_pipeline_no_tumor`
- `tests/test_integration_e2e.py::TestEndToEndPipeline::test_reliability_badge_present`
- `tests/test_integration_e2e.py::TestEndToEndPipeline::test_invalid_input_handled`
- `tests/test_integration_e2e.py::TestEndToEndPipeline::test_output_json_serializable`

---

### Task 3: Add GradCAM Quality Validation Tests

**Problem:** CAM quality gate exists (`cam_quality_gate.py`) but edge cases aren't fully tested. Bad CAMs can lead to incorrect tumor masks.

**Files to change:**
- `tests/test_cam_quality_gate.py` - EXPAND: Add comprehensive edge case tests
- `src/cam_quality_gate.py` - MODIFY: Add logging for gate failures
- `tests/fixtures/cam_samples/` - CREATE: Synthetic CAM arrays for testing

**Implementation steps:**

1. Create synthetic CAM fixtures:
```python
# tests/fixtures/cam_samples.py
import numpy as np

def make_diffuse_cam(shape=(224, 224)):
    """CAM that's too spread out - should FAIL gate."""
    return np.random.uniform(0.3, 0.7, shape).astype(np.float32)

def make_focused_cam(shape=(224, 224)):
    """CAM with clear focal point - should PASS gate."""
    cam = np.zeros(shape, dtype=np.float32)
    cy, cx = shape[0] // 2, shape[1] // 2
    y, x = np.ogrid[:shape[0], :shape[1]]
    mask = ((y - cy)**2 + (x - cx)**2) < 30**2
    cam[mask] = 0.9
    return cam

def make_edge_cam(shape=(224, 224)):
    """CAM activated on edges (skull) - should FAIL gate."""
    cam = np.zeros(shape, dtype=np.float32)
    cam[:20, :] = 0.8  # Top edge
    cam[-20:, :] = 0.8  # Bottom edge
    return cam

def make_fragmented_cam(shape=(224, 224)):
    """CAM with many disconnected regions - should FAIL gate."""
    cam = np.zeros(shape, dtype=np.float32)
    for _ in range(10):
        cy, cx = np.random.randint(20, 200, 2)
        y, x = np.ogrid[:shape[0], :shape[1]]
        mask = ((y - cy)**2 + (x - cx)**2) < 10**2
        cam[mask] = 0.8
    return cam
```

2. Add edge case tests to `test_cam_quality_gate.py`:
```python
class TestCAMQualityGateEdgeCases:
    """Edge case tests for CAM quality gate."""

    def test_diffuse_cam_fails_gate(self):
        """Diffuse CAM should fail quality gate."""
        cam = make_diffuse_cam()
        result = evaluate_cam_quality(cam)
        assert result.status == QualityGateStatus.FAILED
        assert "entropy" in str(result.reasons).lower() or "diffuse" in str(result.reasons).lower()

    def test_focused_cam_passes_gate(self):
        """Well-focused CAM should pass quality gate."""
        cam = make_focused_cam()
        result = evaluate_cam_quality(cam)
        assert result.status == QualityGateStatus.PASSED
        assert result.localization_reliable

    def test_edge_cam_fails_gate(self):
        """Edge-activated CAM should fail (likely skull/background)."""
        cam = make_edge_cam()
        result = evaluate_cam_quality(cam)
        assert result.status == QualityGateStatus.FAILED

    def test_fragmented_cam_fails_gate(self):
        """Fragmented CAM should fail gate."""
        cam = make_fragmented_cam()
        result = evaluate_cam_quality(cam)
        assert result.status == QualityGateStatus.FAILED
        assert "fragment" in str(result.reasons).lower() or "component" in str(result.reasons).lower()

    def test_empty_cam_handled(self):
        """Empty CAM should fail gracefully."""
        cam = np.zeros((224, 224), dtype=np.float32)
        result = evaluate_cam_quality(cam)
        assert result.status == QualityGateStatus.FAILED
        assert not result.localization_reliable

    def test_gate_metrics_returned(self):
        """Gate should return computed metrics for debugging."""
        cam = make_focused_cam()
        result = evaluate_cam_quality(cam)
        assert "entropy" in result.metrics or "coverage" in result.metrics
```

3. Add logging to `cam_quality_gate.py`:
```python
import logging
logger = logging.getLogger(__name__)

def evaluate_cam_quality(cam: np.ndarray, ...) -> QualityGateResult:
    # ... existing code ...
    if result.status == QualityGateStatus.FAILED:
        logger.warning(f"CAM quality gate FAILED: {result.reasons}")
    return result
```

**Acceptance criteria:**
- [ ] All 4 failure modes (diffuse, edge, fragmented, empty) are tested
- [ ] `make test` passes with new tests
- [ ] Failed gates log a warning message
- [ ] Gate returns metrics dict for debugging

**Tests to add:**
- `tests/test_cam_quality_gate.py::TestCAMQualityGateEdgeCases::test_diffuse_cam_fails_gate`
- `tests/test_cam_quality_gate.py::TestCAMQualityGateEdgeCases::test_focused_cam_passes_gate`
- `tests/test_cam_quality_gate.py::TestCAMQualityGateEdgeCases::test_edge_cam_fails_gate`
- `tests/test_cam_quality_gate.py::TestCAMQualityGateEdgeCases::test_fragmented_cam_fails_gate`
- `tests/test_cam_quality_gate.py::TestCAMQualityGateEdgeCases::test_empty_cam_handled`
- `tests/test_cam_quality_gate.py::TestCAMQualityGateEdgeCases::test_gate_metrics_returned`

---

## Remaining Tasks (Brief)

### Task 4: Create Single-Command Demo Script
- Create `scripts/run_demo.py` that runs full pipeline on sample image
- Output: classification, CAM overlay, reliability badge, LLM explanation
- Usage: `python scripts/run_demo.py --image sample.jpg --output demo_output/`

### Task 5: Add Reproducibility Seed Controls
- Add `AUTOSCANAI_SEED` environment variable
- Set `torch.manual_seed()`, `np.random.seed()`, `random.seed()` in model_factory.py
- Add `--deterministic` flag to training scripts

### Task 6: Consolidate App Entry Points
- Merge `app.py` and `app_flask.py` into single `app.py`
- Keep `app_streamlit.py` separate (different framework)
- Archive old files to `archive/`

### Task 7: Add Metrics Regression Tests
- Create golden output files for known inputs
- Test that `metrics.py` outputs match golden values
- Catch accidental changes to metric calculations

### Task 8: Document 3D Limitations in UI
- Add disclaimer banner in Streamlit: "3D visualization is reference only"
- Add tooltip in Flask UI explaining 2D→3D approximation
- Update README with clear limitations section

### Task 9: Add LLM Explanation Validation
- Create rubric for explanation quality
- Add test that checks required sections present
- Validate no hallucinated measurements

### Task 10: Create Evaluation Golden Dataset
- Curate 20 images with ground truth labels
- Store in `tests/golden_dataset/`
- Add `make test-golden` target

---

## Risks and Open Questions

### Risks

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Model manifest breaks existing scripts | Medium | High | Add backwards-compatible fallback to old paths |
| Integration tests flaky on CI | Medium | Medium | Use fixed seeds, mock GPU if unavailable |
| CAM quality thresholds too strict | Low | Medium | Make thresholds configurable via env vars |
| LLM explanations vary between runs | High | Low | Accept semantic equivalence, not exact match |

### Open Questions

1. **Which checkpoint is production?**
   - `autoscanai_resnet18_maxwell_aug_ft_calibrated.pth` appears most recent and calibrated
   - Need confirmation from team or accuracy benchmarks

2. **Should we support both ResNet18 and ResNet50 in production?**
   - Currently both in model_factory.py
   - Recommend: single production model, others for research

3. **What's the minimum acceptable CAM quality for demo?**
   - Current thresholds in `cam_quality_gate.py` - are these validated?
   - May need tuning based on demo feedback

4. **Is the LLM explanation required for demo?**
   - Adds latency (~5-10s) and GPU memory
   - Could make optional with `--no-explanation` flag

5. **Do we need DICOM support for demo?**
   - Current demo path uses JPEG/PNG
   - DICOM adds complexity, may defer to post-demo

---

## Week-by-Week Schedule

### Week 1 (Days 1-5)
| Day | Task | Owner |
|-----|------|-------|
| 1-2 | Task 1: Model manifest | - |
| 2-3 | Task 2: Integration tests | - |
| 3-4 | Task 3: CAM quality tests | - |
| 4-5 | Task 4: Demo script | - |
| 5 | Task 5: Seed controls | - |

### Week 2 (Days 6-10)
| Day | Task | Owner |
|-----|------|-------|
| 6-7 | Task 6: Consolidate apps | - |
| 7-8 | Task 7: Metrics regression | - |
| 8 | Task 8: 3D disclaimers | - |
| 9 | Task 9: LLM validation | - |
| 9-10 | Task 10: Golden dataset | - |

---

## Success Metrics

After 2 weeks:
- [ ] `make test && make test-integration` passes 100%
- [ ] Single command `python scripts/run_demo.py` works
- [ ] Production model clearly identified in manifest
- [ ] Demo runs reproducibly (same input → same output)
- [ ] 3D limitations clearly communicated in UI
