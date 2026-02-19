#!/usr/bin/env python3
"""
Generate HTML Failure Reports

For each misclassified sample, create a detailed report with:
- Original image
- GradCAM visualization
- Occlusion sensitivity map
- Ensemble predictions (multi-preprocessing)
- ROI prediction
- Uncertainty metrics

Label each failure as:
- Model error: Clear anatomy, model made wrong decision
- Ambiguous anatomy: Difficult case, unclear features
- Data quality issue: Poor image quality, artifacts

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import base64
from io import BytesIO
import argparse

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


class DiverseModel(nn.Module):
    """Diverse-trained model architecture."""
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


class GradCAM:
    """GradCAM for visualization."""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, target_class=None):
        self.model.zero_grad()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1)

        one_hot = torch.zeros_like(output)
        for i, tc in enumerate(target_class):
            one_hot[i, tc] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode='bilinear', align_corners=False)

        cam_min = cam.view(cam.size(0), -1).min(dim=1)[0].view(-1, 1, 1, 1)
        cam_max = cam.view(cam.size(0), -1).max(dim=1)[0].view(-1, 1, 1, 1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.squeeze(1).cpu().numpy()[0], output.detach()


def compute_occlusion_map(model, image_tensor, device, patch_size=16, stride=8):
    """Compute occlusion sensitivity map."""
    model.eval()
    _, _, H, W = image_tensor.shape

    with torch.no_grad():
        base_output = model(image_tensor)
        base_pred = base_output.argmax(dim=1).item()
        base_conf = F.softmax(base_output, dim=1).max().item()

    occlusion_map = np.zeros((H, W))
    counts = np.zeros((H, W))

    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            # Create occluded image
            occluded = image_tensor.clone()
            occluded[:, :, y:y+patch_size, x:x+patch_size] = 0

            with torch.no_grad():
                output = model(occluded)
                conf = F.softmax(output, dim=1)[0, base_pred].item()

            # Sensitivity = drop in confidence
            sensitivity = base_conf - conf
            occlusion_map[y:y+patch_size, x:x+patch_size] += sensitivity
            counts[y:y+patch_size, x:x+patch_size] += 1

    # Normalize
    counts = np.maximum(counts, 1)
    occlusion_map = occlusion_map / counts

    # Normalize to [0, 1]
    if occlusion_map.max() > occlusion_map.min():
        occlusion_map = (occlusion_map - occlusion_map.min()) / (occlusion_map.max() - occlusion_map.min())

    return occlusion_map


def get_ensemble_predictions(model, img_np, device, transform):
    """Get predictions from multiple preprocessing methods."""
    preprocess_fns = {
        'Original': lambda x: x,
        'HistEq': lambda x: cv2.equalizeHist(x.astype(np.uint8)),
        'CLAHE': lambda x: cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(x.astype(np.uint8)),
        'Blur': lambda x: cv2.GaussianBlur(x.astype(np.uint8), (3, 3), 0.5),
    }

    def to_tensor(img):
        img_rgb = np.stack([img] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)

    results = {}

    for name, fn in preprocess_fns.items():
        processed = fn(img_np)
        tensor = to_tensor(processed)

        with torch.no_grad():
            logits = model(tensor)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        pred = probs.argmax()
        conf = probs.max()

        results[name] = {
            'pred': pred,
            'pred_name': CLASS_NAMES[pred],
            'conf': conf,
            'probs': probs,
        }

    return results


def get_roi_prediction(model, img_np, cam, device, transform):
    """Get prediction from ROI-cropped image."""
    # Extract ROI from top 20% CAM activation
    threshold = np.percentile(cam, 80)
    roi_mask = (cam > threshold).astype(np.uint8)

    coords = np.where(roi_mask > 0)
    if len(coords[0]) == 0:
        return None

    y_min, y_max = coords[0].min(), coords[0].max()
    x_min, x_max = coords[1].min(), coords[1].max()

    # Add padding
    pad = 10
    y_min = max(0, y_min - pad)
    y_max = min(223, y_max + pad)
    x_min = max(0, x_min - pad)
    x_max = min(223, x_max + pad)

    # Crop and resize
    roi_crop = img_np[y_min:y_max+1, x_min:x_max+1]
    roi_resized = cv2.resize(roi_crop, (224, 224))

    # Get prediction
    def to_tensor(img):
        img_rgb = np.stack([img] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)

    tensor = to_tensor(roi_resized)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    return {
        'pred': probs.argmax(),
        'pred_name': CLASS_NAMES[probs.argmax()],
        'conf': probs.max(),
        'probs': probs,
        'roi_image': roi_resized,
        'bbox': (x_min, y_min, x_max, y_max),
    }


def classify_failure(img_np, cam, ensemble_results, roi_result, label, predicted):
    """
    Classify the failure type.

    Returns one of:
    - 'model_error': Clear anatomy, model made wrong decision
    - 'ambiguous_anatomy': Difficult case, unclear features
    - 'data_quality': Poor image quality, artifacts
    """
    # Check ensemble agreement
    preds = [r['pred'] for r in ensemble_results.values()]
    agreement = len(set(preds)) == 1

    # Check confidence levels
    confs = [r['conf'] for r in ensemble_results.values()]
    avg_conf = np.mean(confs)
    conf_std = np.std(confs)

    # Check image quality
    laplacian_var = cv2.Laplacian(img_np, cv2.CV_64F).var()
    contrast = img_np.std()

    # Check CAM focus
    cam_entropy = -np.sum(cam * np.log(cam + 1e-10)) / np.log(cam.size)

    # Decision rules
    if laplacian_var < 100 or contrast < 30:
        return 'data_quality', f"Low image quality (laplacian_var={laplacian_var:.1f}, contrast={contrast:.1f})"

    if not agreement or conf_std > 0.1:
        return 'ambiguous_anatomy', f"Ensemble disagrees (agreement={agreement}, conf_std={conf_std:.3f})"

    if avg_conf < 0.5:
        return 'ambiguous_anatomy', f"Low confidence (avg_conf={avg_conf:.3f})"

    if cam_entropy > 0.8:
        return 'ambiguous_anatomy', f"Diffuse CAM activation (entropy={cam_entropy:.3f})"

    return 'model_error', f"Clear case, model error (conf={avg_conf:.3f})"


def image_to_base64(img_np, colormap=None):
    """Convert numpy image to base64 string."""
    if colormap is not None:
        img_colored = cv2.applyColorMap((img_np * 255).astype(np.uint8), colormap)
        img_pil = Image.fromarray(cv2.cvtColor(img_colored, cv2.COLOR_BGR2RGB))
    else:
        if img_np.dtype == np.float64 or img_np.max() <= 1.0:
            img_np = (img_np * 255).astype(np.uint8)
        img_pil = Image.fromarray(img_np)

    buffer = BytesIO()
    img_pil.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode()


def create_overlay(img_np, cam_np, alpha=0.5):
    """Create CAM overlay on image."""
    # Ensure proper types
    if img_np.dtype == np.float64 or img_np.max() <= 1.0:
        img_np = (img_np * 255).astype(np.uint8)

    # Convert grayscale to RGB
    img_rgb = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)

    # Create heatmap
    heatmap = cv2.applyColorMap((cam_np * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = cv2.addWeighted(img_rgb, 1 - alpha, heatmap, alpha, 0)

    return overlay


def generate_failure_report(failure, model, device, transform, output_dir):
    """Generate HTML report for a single failure."""
    img_path = failure['path']
    label = failure['label']
    predicted = failure['predicted']
    img_np = failure['image']

    # Get GradCAM
    target_layer = model.backbone.layer4[-1]
    gradcam = GradCAM(model, target_layer)

    def to_tensor(img):
        img_rgb = np.stack([img] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)

    tensor = to_tensor(img_np)

    with torch.enable_grad():
        cam, logits = gradcam.generate(tensor)

    probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    # Compute occlusion map (smaller patch for speed)
    occlusion_map = compute_occlusion_map(model, tensor, device, patch_size=28, stride=14)

    # Get ensemble predictions
    ensemble_results = get_ensemble_predictions(model, img_np, device, transform)

    # Get ROI prediction
    roi_result = get_roi_prediction(model, img_np, cam, device, transform)

    # Classify failure type
    failure_type, failure_reason = classify_failure(
        img_np, cam, ensemble_results, roi_result, label, predicted
    )

    # Create images
    img_base64 = image_to_base64(img_np)
    cam_overlay = create_overlay(img_np, cam)
    cam_base64 = image_to_base64(cam_overlay)
    occlusion_base64 = image_to_base64(occlusion_map, colormap=cv2.COLORMAP_JET)

    roi_base64 = ""
    if roi_result:
        roi_base64 = image_to_base64(roi_result['roi_image'])

    # Generate HTML
    html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Failure Report: {img_path.name}</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background-color: #2c3e50;
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }}
        .failure-type {{
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            font-weight: bold;
            margin-top: 10px;
        }}
        .model_error {{ background-color: #e74c3c; }}
        .ambiguous_anatomy {{ background-color: #f39c12; }}
        .data_quality {{ background-color: #9b59b6; }}
        .section {{
            background-color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        .section h2 {{
            color: #2c3e50;
            border-bottom: 2px solid #3498db;
            padding-bottom: 10px;
        }}
        .image-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
        }}
        .image-card {{
            text-align: center;
        }}
        .image-card img {{
            max-width: 100%;
            border: 1px solid #ddd;
            border-radius: 5px;
        }}
        .image-card p {{
            margin-top: 10px;
            font-weight: bold;
        }}
        .prob-bar {{
            height: 25px;
            background-color: #ecf0f1;
            border-radius: 5px;
            margin: 5px 0;
            overflow: hidden;
        }}
        .prob-fill {{
            height: 100%;
            border-radius: 5px;
            display: flex;
            align-items: center;
            padding-left: 10px;
            color: white;
            font-size: 12px;
        }}
        .correct {{ background-color: #27ae60; }}
        .wrong {{ background-color: #e74c3c; }}
        .neutral {{ background-color: #3498db; }}
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        th, td {{
            padding: 10px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{ background-color: #3498db; color: white; }}
        .metric-value {{
            font-size: 24px;
            font-weight: bold;
            color: #2c3e50;
        }}
        .metric-label {{
            color: #7f8c8d;
            font-size: 14px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Failure Analysis Report</h1>
        <p><strong>File:</strong> {img_path.name}</p>
        <p><strong>Ground Truth:</strong> {CLASS_NAMES[label]} | <strong>Predicted:</strong> {CLASS_NAMES[predicted]}</p>
        <span class="failure-type {failure_type}">{failure_type.replace('_', ' ').title()}</span>
        <p style="margin-top: 10px; font-size: 14px;">{failure_reason}</p>
    </div>

    <div class="section">
        <h2>Visual Analysis</h2>
        <div class="image-grid">
            <div class="image-card">
                <img src="data:image/png;base64,{img_base64}" alt="Original">
                <p>Original Image</p>
            </div>
            <div class="image-card">
                <img src="data:image/png;base64,{cam_base64}" alt="GradCAM">
                <p>GradCAM Overlay</p>
            </div>
            <div class="image-card">
                <img src="data:image/png;base64,{occlusion_base64}" alt="Occlusion">
                <p>Occlusion Sensitivity</p>
            </div>
            {"<div class='image-card'><img src='data:image/png;base64," + roi_base64 + "' alt='ROI'><p>ROI Region</p></div>" if roi_base64 else ""}
        </div>
    </div>

    <div class="section">
        <h2>Class Probabilities</h2>
        {"".join([f'''
        <div class="prob-bar">
            <div class="prob-fill {'correct' if i == label else 'wrong' if i == predicted else 'neutral'}"
                 style="width: {probs[i]*100}%;">
                {CLASS_NAMES[i]}: {probs[i]*100:.1f}%
            </div>
        </div>
        ''' for i in range(4)])}
    </div>

    <div class="section">
        <h2>Ensemble Predictions</h2>
        <table>
            <tr>
                <th>Preprocessing</th>
                <th>Prediction</th>
                <th>Confidence</th>
                <th>Status</th>
            </tr>
            {"".join([f'''
            <tr>
                <td>{name}</td>
                <td>{r['pred_name']}</td>
                <td>{r['conf']*100:.1f}%</td>
                <td style="color: {'#27ae60' if r['pred'] == label else '#e74c3c'};">
                    {'✓ Correct' if r['pred'] == label else '✗ Wrong'}
                </td>
            </tr>
            ''' for name, r in ensemble_results.items()])}
        </table>
    </div>

    {f'''
    <div class="section">
        <h2>ROI Analysis</h2>
        <p><strong>ROI Prediction:</strong> {roi_result['pred_name']} ({roi_result['conf']*100:.1f}%)</p>
        <p><strong>ROI Status:</strong>
            <span style="color: {'#27ae60' if roi_result['pred'] == label else '#e74c3c'};">
                {'✓ Correct' if roi_result['pred'] == label else '✗ Wrong'}
            </span>
        </p>
        <p><strong>Bounding Box:</strong> x={roi_result['bbox'][0]}-{roi_result['bbox'][2]}, y={roi_result['bbox'][1]}-{roi_result['bbox'][3]}</p>
    </div>
    ''' if roi_result else ''}

    <div class="section">
        <h2>Uncertainty Metrics</h2>
        <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; text-align: center;">
            <div>
                <div class="metric-value">{probs.max()*100:.1f}%</div>
                <div class="metric-label">Max Confidence</div>
            </div>
            <div>
                <div class="metric-value">{-np.sum(probs * np.log(probs + 1e-10)):.3f}</div>
                <div class="metric-label">Entropy</div>
            </div>
            <div>
                <div class="metric-value">{np.std([r['conf'] for r in ensemble_results.values()]):.3f}</div>
                <div class="metric-label">Ensemble Std</div>
            </div>
            <div>
                <div class="metric-value">{len(set([r['pred'] for r in ensemble_results.values()]))}</div>
                <div class="metric-label">Unique Predictions</div>
            </div>
        </div>
    </div>

    <div class="section">
        <h2>Diagnosis</h2>
        <p><strong>Failure Type:</strong> <span class="failure-type {failure_type}">{failure_type.replace('_', ' ').title()}</span></p>
        <p><strong>Reason:</strong> {failure_reason}</p>
        <p><strong>Recommended Action:</strong>
        {
            "Review model architecture or training data for this class." if failure_type == 'model_error'
            else "Consider this a borderline case. May need expert review." if failure_type == 'ambiguous_anatomy'
            else "Improve image quality or preprocess to enhance features."
        }
        </p>
    </div>

    <footer style="text-align: center; color: #7f8c8d; margin-top: 30px;">
        Generated by AutoScanAI Failure Analysis System
    </footer>
</body>
</html>
"""

    # Save HTML
    output_path = output_dir / f"failure_{img_path.stem}.html"
    with open(output_path, 'w') as f:
        f.write(html)

    return {
        'path': output_path,
        'failure_type': failure_type,
        'label': label,
        'predicted': predicted,
    }


def generate_index_html(reports, output_dir):
    """Generate index page listing all failure reports."""

    # Count by type
    type_counts = {'model_error': 0, 'ambiguous_anatomy': 0, 'data_quality': 0}
    for r in reports:
        type_counts[r['failure_type']] += 1

    html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Failure Analysis Index</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background-color: #2c3e50;
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }}
        .stats {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 20px;
            margin-bottom: 20px;
        }}
        .stat-card {{
            background: white;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        .stat-value {{
            font-size: 36px;
            font-weight: bold;
            color: #2c3e50;
        }}
        .model_error {{ color: #e74c3c; }}
        .ambiguous_anatomy {{ color: #f39c12; }}
        .data_quality {{ color: #9b59b6; }}
        table {{
            width: 100%;
            background: white;
            border-collapse: collapse;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{ background-color: #3498db; color: white; }}
        tr:hover {{ background-color: #f5f5f5; }}
        a {{ color: #3498db; text-decoration: none; }}
        a:hover {{ text-decoration: underline; }}
        .badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 15px;
            font-size: 12px;
            color: white;
        }}
        .badge.model_error {{ background-color: #e74c3c; }}
        .badge.ambiguous_anatomy {{ background-color: #f39c12; }}
        .badge.data_quality {{ background-color: #9b59b6; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Failure Analysis Reports</h1>
        <p>Total failures analyzed: {len(reports)}</p>
    </div>

    <div class="stats">
        <div class="stat-card">
            <div class="stat-value">{len(reports)}</div>
            <div>Total Failures</div>
        </div>
        <div class="stat-card">
            <div class="stat-value model_error">{type_counts['model_error']}</div>
            <div>Model Errors</div>
        </div>
        <div class="stat-card">
            <div class="stat-value ambiguous_anatomy">{type_counts['ambiguous_anatomy']}</div>
            <div>Ambiguous Cases</div>
        </div>
        <div class="stat-card">
            <div class="stat-value data_quality">{type_counts['data_quality']}</div>
            <div>Quality Issues</div>
        </div>
    </div>

    <table>
        <tr>
            <th>#</th>
            <th>File</th>
            <th>Ground Truth</th>
            <th>Predicted</th>
            <th>Failure Type</th>
            <th>Report</th>
        </tr>
        {"".join([f'''
        <tr>
            <td>{i+1}</td>
            <td>{r['path'].stem.replace('failure_', '')}</td>
            <td>{CLASS_NAMES[r['label']]}</td>
            <td>{CLASS_NAMES[r['predicted']]}</td>
            <td><span class="badge {r['failure_type']}">{r['failure_type'].replace('_', ' ').title()}</span></td>
            <td><a href="{r['path'].name}">View Report</a></td>
        </tr>
        ''' for i, r in enumerate(reports)])}
    </table>

    <footer style="text-align: center; color: #7f8c8d; margin-top: 30px;">
        Generated by AutoScanAI Failure Analysis System
    </footer>
</body>
</html>
"""

    index_path = output_dir / "index.html"
    with open(index_path, 'w') as f:
        f.write(html)

    return index_path


def main():
    parser = argparse.ArgumentParser(description='Generate Failure Reports')
    parser.add_argument('--model', default='models/autoscanai_diverse_trained.pth',
                       help='Model checkpoint path')
    parser.add_argument('--data', default='data/Testing',
                       help='Test data directory')
    parser.add_argument('--max-reports', type=int, default=50,
                       help='Maximum number of reports to generate')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 70)
    print("GENERATE HTML FAILURE REPORTS")
    print("=" * 70)
    print(f"\nDevice: {device}")

    # Load model
    model_path = ROOT / args.model
    print(f"Loading model: {model_path.name}")

    model = DiverseModel(num_classes=4)
    checkpoint = torch.load(str(model_path), map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model = model.to(device)
    model.eval()

    # Setup transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    def to_tensor(img_np):
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)

    # Collect failures
    print("\nCollecting failures...")
    failures = []
    data_dir = Path(ROOT / args.data)

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = data_dir / cls_name
        if cls_dir.exists():
            for img_path in cls_dir.glob('*.jpg'):
                img = np.array(Image.open(img_path).convert('L'))
                img = cv2.resize(img, (224, 224))
                img_eq = cv2.equalizeHist(img)

                tensor = to_tensor(img_eq)
                with torch.no_grad():
                    logits = model(tensor)
                    pred = logits.argmax(dim=1).item()

                if pred != cls_idx:
                    failures.append({
                        'path': img_path,
                        'label': cls_idx,
                        'predicted': pred,
                        'image': img_eq,
                    })

    print(f"Found {len(failures)} failures")

    # Limit number of reports
    if len(failures) > args.max_reports:
        print(f"Limiting to {args.max_reports} reports")
        failures = failures[:args.max_reports]

    # Create output directory
    output_dir = ROOT / 'docs' / 'failure_reports'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate reports
    print(f"\nGenerating {len(failures)} HTML reports...")
    reports = []

    for failure in tqdm(failures, desc="Generating"):
        report = generate_failure_report(failure, model, device, transform, output_dir)
        reports.append(report)

    # Generate index page
    index_path = generate_index_html(reports, output_dir)

    # Summary
    print("\n" + "=" * 70)
    print("REPORT GENERATION COMPLETE")
    print("=" * 70)

    type_counts = {'model_error': 0, 'ambiguous_anatomy': 0, 'data_quality': 0}
    for r in reports:
        type_counts[r['failure_type']] += 1

    print(f"\nReports generated: {len(reports)}")
    print(f"  Model errors: {type_counts['model_error']}")
    print(f"  Ambiguous anatomy: {type_counts['ambiguous_anatomy']}")
    print(f"  Data quality issues: {type_counts['data_quality']}")
    print(f"\nOutput directory: {output_dir}")
    print(f"Index page: {index_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
