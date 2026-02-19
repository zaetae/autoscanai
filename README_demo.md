# AutoScanAI Demo Mode

This document describes the demo mode features for testing and demonstrating the AutoScanAI web interface.

## Demo Mode Overview

When `AUTOSCANAI_DEMO_MODE=1` (default), the `/debug/*` endpoints support query parameters that override prediction values for demonstration purposes. This allows testing different UI states without needing actual edge cases.

**Important:** Demo overrides only affect the displayed values - they do not modify actual model inference.

---

## Demo Endpoints

### Debug Viewer

```
GET /debug/viewer?case=<CASE_ID>&<force_params>
```

Web page that loads and displays results from the demo case API.

### Demo Case API

```
GET /debug/demo_case/<CASE_ID>?<force_params>
```

JSON API that returns prediction results with optional forced values.

### Demo Cases List

```
GET /debug/demo_cases
```

Returns available demo cases organized by category.

---

## Demo Query Parameters

| Parameter | Value | Effect | Simulated Value |
|-----------|-------|--------|-----------------|
| `force_low_conf` | `1` | Low confidence warning state | confidence = 0.35 (35%) |
| `force_medium_conf` | `1` | Medium confidence (review needed) | confidence = 0.72 (72%) |
| `force_high_entropy` | `1` | High entropy uncertainty | entropy = 1.5 |
| `force_unreliable` | `1` | Forces UNRELIABLE badge (red) | reliability = "unreliable" |
| `force_review` | `1` | Forces REVIEW NEEDED badge (yellow) | reliability = "review" |
| `force_no_cam` | `1` | Hides GradCAM visualization | gradcam_path = null |

### Standard Parameters (always available)

| Parameter | Description |
|-----------|-------------|
| `grounded` | `1` = Use grounded explanation mode |
| `debug` | `1` = Enable debug artifacts |
| `cam_source` | `resnet18`, `resnet50`, or `consensus` |

---

## Exact URLs for Demo Screenshots

### High Confidence (Normal)
```
http://localhost:5001/debug/viewer?case=Te-no_0010
```
Shows a normal, high-confidence prediction with GradCAM visualization.

### Low Confidence Warning
```
http://localhost:5001/debug/viewer?case=Te-no_0010&force_low_conf=1
```
Simulates a low confidence prediction (35%) that triggers warning display.

### Medium Confidence (Review Needed)
```
http://localhost:5001/debug/viewer?case=Te-no_0010&force_medium_conf=1
```
Simulates medium confidence (72%) that requires specialist review.

### High Entropy (Uncertain)
```
http://localhost:5001/debug/viewer?case=Te-no_0010&force_high_entropy=1
```
Simulates high prediction entropy (1.5) indicating uncertainty.

### Unreliable Badge (Red)
```
http://localhost:5001/debug/viewer?case=Te-no_0010&force_unreliable=1
```
Forces the red "UNRELIABLE" badge regardless of actual confidence.

### Review Badge (Yellow)
```
http://localhost:5001/debug/viewer?case=Te-no_0010&force_review=1
```
Forces the yellow "REVIEW NEEDED" badge.

### No GradCAM
```
http://localhost:5001/debug/viewer?case=Te-no_0010&force_no_cam=1
```
Simulates a case where GradCAM visualization could not be generated.

### Combined Flags
```
http://localhost:5001/debug/viewer?case=Te-no_0010&force_low_conf=1&force_high_entropy=1
```
Multiple flags can be combined to create specific scenarios.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `AUTOSCANAI_DEMO_MODE` | `1` | Enable/disable demo mode (`1`/`0`) |
| `FLASK_HOST` | `0.0.0.0` | Server bind address |
| `FLASK_PORT` | `5001` | Server port |

---

## Running the Demo Server

### Using the demo server script (recommended)
```bash
python scripts/run_demo_server.py
```

### With custom port
```bash
python scripts/run_demo_server.py --port 8080
```

### Disable demo mode (force_* params won't work)
```bash
python scripts/run_demo_server.py --no-demo-mode
```

---

## Generating Demo Screenshots

### UI Demo Pack (curated set)
```bash
python scripts/make_ui_demo_pack.py --output-dir demo_artifacts/ui_pack
```

Generates:
- `ui_ok_high_conf.png` + `.json`
- `ui_low_conf_warning.png` + `.json`
- `ui_medium_conf.png` + `.json`
- `ui_unreliable_badge.png` + `.json`
- `ui_entropy_warning.png` + `.json`
- `ui_no_cam.png` + `.json`
- `index.html` (gallery viewer)

### Full Screenshot Capture
```bash
python tests/ui_capture_demo_screenshots.py --output-dir demo_artifacts/ui --cases Te-no_0010
```

### Complete Demo Bundle
```bash
python scripts/build_sendable_demo_bundle.py
```

Creates a timestamped bundle with all demo artifacts and a zip archive.

---

## API Response Structure

When demo overrides are applied, the response includes:

```json
{
  "success": true,
  "prediction": "glioma",
  "confidence": 0.35,
  "entropy": 0.15,
  "reliability": {
    "badge": "unreliable",
    "color": "#dc3545",
    "label": "UNRELIABLE",
    "guidance": "This prediction should not be trusted."
  },
  "demo_simulation": {
    "enabled": true,
    "label": "Demo Simulation: confidence overridden",
    "overridden_values": ["confidence"],
    "warning": "These values have been artificially modified for demonstration."
  },
  "forced_overrides": {
    "confidence": 0.35,
    "original_confidence": 0.95
  }
}
```

---

## Best Practices

1. **Always use demo mode for testing** - Don't rely on finding actual edge cases
2. **Document screenshots** - Use the JSON metadata files to track what was simulated
3. **Combine flags carefully** - Some combinations may produce unexpected UI states
4. **Test with different cases** - Some cases may have different baseline values

---

## Troubleshooting

### Force params not working
- Check that `AUTOSCANAI_DEMO_MODE=1` is set
- The server logs will show: `DEMO_MODE=ENABLED`

### Screenshots timing out
- Increase `--max-time` parameter
- Check server is responding: `curl http://localhost:5001/health`

### UI not loading
- Check browser console for JavaScript errors
- Verify the case ID exists: `curl http://localhost:5001/debug/demo_cases`
