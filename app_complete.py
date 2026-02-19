#!/usr/bin/env python3
"""
Complete AutoScanAI Flask Web App

Features:
1. Tumor Detection & Classification
2. GradCAM Heatmap Visualization
3. Predictions & Explanations
4. 3D Brain Reconstruction

Improvements:
- Better error handling and validation
- Model caching for faster inference
- Structured logging
- Input sanitization
"""

import os
import sys
import time
import logging
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from io import BytesIO

from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import numpy as np
import nibabel as nib
from PIL import Image

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('AutoScanAI')

# PyTorch for predictions
import torch
import torch.nn as nn
import torchvision.transforms as T

# GradCAM
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    HAS_GRADCAM = True
except ImportError:
    HAS_GRADCAM = False
    logger.warning("pytorch-grad-cam not installed. GradCAM will not work.")
    logger.warning("Install with: pip install grad-cam")

# Import our modules
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Centralized model factory
from model_factory import (
    get_model, load_model, BACKBONE, SUPPORTED_BACKBONES,
    get_checkpoint_path, log_startup_config, MODELS_DIR as FACTORY_MODELS_DIR
)
from atlas_brain_3d import AtlasBrain3D

# Try to import advanced Medical LLM explainer (BioMistral/OpenBioLLM)
try:
    from medical_llm_explainer import MedicalLLMExplainer, generate_medical_explanation
    HAS_ADVANCED_EXPLAINER = True
    logger.info("Advanced Medical LLM Explainer available (BioMistral/OpenBioLLM)")
except ImportError:
    HAS_ADVANCED_EXPLAINER = False
    logger.warning("Advanced Medical LLM not available.")

# CaseFacts and explanation context for facts-grounded explanations
try:
    from case_facts import CaseFacts
    from explanation_context import build_explanation_context
    HAS_CASE_FACTS = True
    logger.info("CaseFacts and explanation_context available for grounded explanations")
except ImportError:
    HAS_CASE_FACTS = False
    CaseFacts = None
    build_explanation_context = None
    logger.warning("case_facts/explanation_context not found - grounded explanations unavailable")

# Try basic explainer as fallback
try:
    from med_explainer import generate_explanation as generate_explanation_basic
    HAS_BASIC_EXPLAINER = True
except ImportError:
    HAS_BASIC_EXPLAINER = False
    logger.warning("Basic med_explainer not found.")

# Pipeline input mode detection
try:
    from pipeline_modes import (
        InputMode,
        ReliabilityFlags,
        decide_input_mode,
    )
    HAS_PIPELINE_MODES = True
    logger.info("Pipeline modes detection available")
except ImportError:
    HAS_PIPELINE_MODES = False
    logger.warning("pipeline_modes not found - input mode detection unavailable")

# Import LEGACY_UI_MODE config
try:
    from config import LEGACY_UI_MODE, get_ui_config, log_config
    log_config()
except ImportError:
    logger.warning("config.py not found, using default LEGACY_UI_MODE=True")
    LEGACY_UI_MODE = True
    def get_ui_config():
        return {'legacy_mode': True}


def generate_fallback_cam(image_path, output_dir, img_size=224):
    """
    Generate a fallback CAM/heatmap when GradCAM fails.
    Creates a centered gaussian blob as a placeholder.
    """
    try:
        from scipy.ndimage import gaussian_filter
        import matplotlib.cm as cm

        # Create a centered gaussian blob
        y, x = np.ogrid[:img_size, :img_size]
        center = img_size // 2
        sigma = img_size // 4
        gaussian = np.exp(-((x - center)**2 + (y - center)**2) / (2 * sigma**2))
        gaussian = (gaussian - gaussian.min()) / (gaussian.max() - gaussian.min())

        # Load original image for overlay
        img = Image.open(image_path).convert('RGB').resize((img_size, img_size))
        img_array = np.array(img).astype(np.float32) / 255.0

        # Create heatmap overlay
        heatmap = cm.jet(gaussian)[:, :, :3]
        overlay = 0.6 * img_array + 0.4 * heatmap
        overlay = (overlay * 255).astype(np.uint8)

        # Save
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fallback_path = output_dir / 'fallback_cam.png'
        Image.fromarray(overlay).save(fallback_path)

        # Create a simple mask (center region)
        mask = (gaussian > 0.3).astype(np.float32)

        cam_status = {
            'status': 'fallback',
            'reason': 'gradcam_failed_using_gaussian_placeholder',
            'is_fallback': True
        }

        logger.info(f"Generated fallback CAM at {fallback_path}")
        return str(fallback_path), mask, cam_status

    except Exception as e:
        logger.error(f"Fallback CAM generation failed: {e}")
        return None, None, {'status': 'failed', 'error': str(e)}


# Flask app configuration
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'static/outputs'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
app.config['JSON_SORT_KEYS'] = False  # Preserve order in JSON responses

# Create folders
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)
Path(app.config['OUTPUT_FOLDER']).mkdir(exist_ok=True)

# Model settings - uses centralized model_factory
ROOT = Path(__file__).parent
MODELS_DIR = FACTORY_MODELS_DIR

# Checkpoint paths resolved via model_factory
CKPT_RESNET18_CAL = get_checkpoint_path(purpose='tumor_4class', backbone='resnet18')
CKPT_RESNET50_CAL = get_checkpoint_path(purpose='tumor_4class', backbone='resnet50')

# Ensemble weights (ResNet-18, ResNet-50) - higher weight = more influence
# ResNet-50 gets slightly higher weight due to larger capacity
ENSEMBLE_WEIGHTS = [0.4, 0.6]

IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# Log startup configuration
logger.info(f"Using backbone config: BACKBONE={BACKBONE} (env configurable)")
logger.info(f"Ensemble mode: ResNet-18 ({ENSEMBLE_WEIGHTS[0]:.0%}) + ResNet-50 ({ENSEMBLE_WEIGHTS[1]:.0%})")

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Constants for validation
MAX_IMAGE_DIMENSION = 4096
MIN_IMAGE_DIMENSION = 32


class ModelCache:
    """Singleton cache for loaded models."""
    _instance = None
    _ensemble_models = None
    _reconstructor = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def get_ensemble(self):
        """Get or load the ensemble models (ResNet-18 + ResNet-50)."""
        if self._ensemble_models is None:
            self._ensemble_models = load_ensemble_models()
        return self._ensemble_models

    def get_primary_model(self):
        """Get primary model for GradCAM (uses ResNet-50 if available, else ResNet-18)."""
        ensemble = self.get_ensemble()
        if 'resnet50' in ensemble:
            return ensemble['resnet50']['model'], ensemble['resnet50']['temperature']
        elif 'resnet18' in ensemble:
            return ensemble['resnet18']['model'], ensemble['resnet18']['temperature']
        return None, 1.0

    def get_reconstructor(self):
        """Get or load the 3D reconstructor."""
        if self._reconstructor is None:
            self._reconstructor = AtlasBrain3D()
        return self._reconstructor


model_cache = ModelCache()


def build_resnet18_gray4() -> nn.Module:
    """ResNet-18 via centralized factory."""
    return get_model(backbone='resnet18', num_classes=4, in_channels=1, dropout=0.3)


def build_resnet50_gray4() -> nn.Module:
    """ResNet-50 via centralized factory."""
    return get_model(backbone='resnet50', num_classes=4, in_channels=1, dropout=0.3)


def load_resnet18_model():
    """Load calibrated ResNet-18 model using centralized factory."""
    if not CKPT_RESNET18_CAL.exists():
        logger.error(f"ResNet-18 checkpoint not found: {CKPT_RESNET18_CAL}")
        return None, 1.0

    try:
        model, temp, _ = load_model(
            checkpoint_path=CKPT_RESNET18_CAL,
            num_classes=4,
            backbone='resnet18',
            device=str(DEVICE),
        )
        logger.info(f"Loaded ResNet-18 (T={temp or 1.0:.4f}) on {DEVICE}")
        return model, temp or 1.0
    except Exception as e:
        logger.error(f"Failed to load ResNet-18: {e}")
        return None, 1.0


def load_resnet50_model():
    """Load calibrated ResNet-50 model using centralized factory."""
    if not CKPT_RESNET50_CAL.exists():
        logger.error(f"ResNet-50 checkpoint not found: {CKPT_RESNET50_CAL}")
        return None, 1.0

    try:
        model, temp, _ = load_model(
            checkpoint_path=CKPT_RESNET50_CAL,
            num_classes=4,
            backbone='resnet50',
            device=str(DEVICE),
        )
        logger.info(f"Loaded ResNet-50 (T={temp or 1.0:.4f}) on {DEVICE}")
        return model, temp or 1.0
    except Exception as e:
        logger.error(f"Failed to load ResNet-50: {e}")
        return None, 1.0


def load_ensemble_models():
"""
    Load both ResNet-18 and ResNet-50 for ensemble prediction.

    Returns:
        dict with 'resnet18' and 'resnet50' entries, each containing (model, temperature)
    """
    logger.info("=" * 60)
    logger.info("LOADING ENSEMBLE MODELS (ResNet-18 + ResNet-50)")
    logger.info("=" * 60)

    models = {}

    # Load ResNet-18
    model18, temp18 = load_resnet18_model()
    if model18 is not None:
        models['resnet18'] = {'model': model18, 'temperature': temp18, 'weight': ENSEMBLE_WEIGHTS[0]}
        logger.info(f"  ResNet-18: loaded (weight={ENSEMBLE_WEIGHTS[0]:.1%})")
    else:
        logger.warning("  ResNet-18: FAILED to load")

    # Load ResNet-50
    model50, temp50 = load_resnet50_model()
    if model50 is not None:
        models['resnet50'] = {'model': model50, 'temperature': temp50, 'weight': ENSEMBLE_WEIGHTS[1]}
        logger.info(f"  ResNet-50: loaded (weight={ENSEMBLE_WEIGHTS[1]:.1%})")
    else:
        logger.warning("  ResNet-50: FAILED to load")

    logger.info("=" * 60)
    logger.info(f"ENSEMBLE READY: {len(models)} models loaded")
    logger.info("=" * 60)

    return models


# Preprocessing transform
preprocess = T.Compose([
    T.Grayscale(1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])


def pil_to_rgb01(img_L: Image.Image) -> np.ndarray:
    """Convert L-mode PIL image to float32 HxWx3 in [0,1]."""
    arr = np.array(img_L).astype(np.float32) / 255.0
    return np.stack([arr, arr, arr], axis=-1)


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_image(file_path: Path) -> tuple[bool, str]:
    """
    Validate that the uploaded file is a valid image.

    Returns:
        (is_valid, error_message)
    """
    try:
        with Image.open(file_path) as img:
            # Check dimensions
            width, height = img.size
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                return False, f"Image too large. Maximum dimension is {MAX_IMAGE_DIMENSION}px."
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                return False, f"Image too small. Minimum dimension is {MIN_IMAGE_DIMENSION}px."

            # Check format
            if img.format not in ['JPEG', 'PNG']:
                return False, "Invalid image format. Please use JPG or PNG."

            # Check if it's a valid image by trying to load it
            img.verify()

        return True, ""
    except Exception as e:
        return False, f"Invalid image file: {str(e)}"


def ensemble_predict(x: torch.Tensor, ensemble_models: dict) -> tuple:
    """
    Run ensemble prediction using weighted averaging.

    Args:
        x: Preprocessed input tensor (1, 1, 224, 224)
        ensemble_models: Dict of model entries from ModelCache

    Returns:
        (ensemble_probs, individual_results) where ensemble_probs is numpy array
    """
    if not ensemble_models:
        return None, {}

    weighted_probs = None
    total_weight = 0.0
    individual_results = {}

    with torch.no_grad():
        for name, entry in ensemble_models.items():
            model = entry['model']
            temperature = entry['temperature']
            weight = entry['weight']

            # Get logits and apply temperature scaling
            logits = model(x)
            probs = torch.softmax(logits / temperature, dim=1)[0].cpu().numpy()

            # Store individual result
            pred_idx = int(probs.argmax())
            individual_results[name] = {
                'probs': probs,
                'prediction': CLASS_NAMES[pred_idx],
                'confidence': float(probs[pred_idx]),
                'weight': weight
            }

            # Weighted accumulation
            if weighted_probs is None:
                weighted_probs = weight * probs
            else:
                weighted_probs += weight * probs
            total_weight += weight

    # Normalize by total weight
    if total_weight > 0:
        weighted_probs /= total_weight

    return weighted_probs, individual_results


def predict_and_gradcam(img_path: Path) -> dict:
    """
    Run ensemble prediction and generate GradCAM heatmap.

    Uses weighted averaging of ResNet-18 and ResNet-50 predictions.

    Returns dict with:
    - prediction: class name
    - confidence: float
    - probabilities: dict
    - gradcam_path: path to heatmap image
    - ensemble_details: individual model predictions
    """
    ensemble_models = model_cache.get_ensemble()

    if not ensemble_models:
        return {
            'error': 'No models loaded. Please check server logs.',
            'prediction': 'unknown',
            'confidence': 0.0,
            'probabilities': {},
            'gradcam_path': None
        }

    start_time = time.time()

    # Load image
    img_L = Image.open(img_path).convert("L")
    img_resized = img_L.resize((IMG_SIZE, IMG_SIZE))

    # Preprocess
    x = preprocess(img_L).unsqueeze(0).to(DEVICE)

    # Ensemble prediction with weighted averaging
    probs_np, individual_results = ensemble_predict(x, ensemble_models)

    if probs_np is None:
        return {
            'error': 'Ensemble prediction failed.',
            'prediction': 'unknown',
            'confidence': 0.0,
            'probabilities': {},
            'gradcam_path': None
        }

    pred_idx = int(probs_np.argmax())
    pred_name = CLASS_NAMES[pred_idx]
    conf = float(probs_np[pred_idx])

    probs_dict = {CLASS_NAMES[i]: float(probs_np[i]) for i in range(len(CLASS_NAMES))}

    inference_time = time.time() - start_time

    # Log ensemble results
    logger.info(f"ENSEMBLE Classification: {pred_name} ({conf:.2%}) in {inference_time:.3f}s")
    for name, result in individual_results.items():
        logger.info(f"  {name}: {result['prediction']} ({result['confidence']:.2%}) [weight={result['weight']:.0%}]")

    # GradCAM - use primary model (ResNet-50 preferred)
    gradcam_path = None
    tumor_mask_2d = None
    primary_model, _ = model_cache.get_primary_model()

    if HAS_GRADCAM and primary_model is not None:
        try:
            # Enable gradients
            for p in primary_model.parameters():
                p.requires_grad_(True)

            x_for_cam = x.detach().clone().requires_grad_(True)
            target_layers = [primary_model.layer4[-1]]

            cam = GradCAM(model=primary_model, target_layers=target_layers)
            grayscale_cam = cam(input_tensor=x_for_cam)[0]
            cam.activations_and_grads.release()

            # Create overlay
            base_rgb01 = pil_to_rgb01(img_resized)
            overlay = show_cam_on_image(base_rgb01, grayscale_cam, use_rgb=True)

            # Save
            stem = img_path.stem.replace(" ", "_")
            output_dir = Path(app.config['OUTPUT_FOLDER']) / stem
            output_dir.mkdir(exist_ok=True)

            gradcam_path = output_dir / f"{stem}_gradcam.png"
            Image.fromarray(overlay).save(gradcam_path)
            gradcam_path = f"/static/outputs/{stem}/{stem}_gradcam.png"

            # Extract tumor mask from GradCAM (threshold at 0.4 for significant attention)
            # This will be used for 3D tumor visualization
            if pred_name != 'notumor':
                tumor_mask_2d = (grayscale_cam > 0.4).astype(np.float32)
                # Apply some morphological operations for cleaner mask
                from scipy.ndimage import binary_dilation, binary_erosion
                tumor_mask_2d = binary_dilation(tumor_mask_2d, iterations=2)
                tumor_mask_2d = binary_erosion(tumor_mask_2d, iterations=1)
                tumor_mask_2d = tumor_mask_2d.astype(np.float32)
                logger.info(f"Tumor mask extracted: {tumor_mask_2d.sum():.0f} pixels")

            logger.info("GradCAM generated successfully")

        except Exception as e:
            logger.error(f"GradCAM error: {e}")

    # Format ensemble details for response (convert numpy arrays to lists)
    ensemble_details = {}
    for name, result in individual_results.items():
        ensemble_details[name] = {
            'prediction': result['prediction'],
            'confidence': result['confidence'],
            'weight': result['weight'],
            'probabilities': {CLASS_NAMES[i]: float(result['probs'][i]) for i in range(len(CLASS_NAMES))}
        }

    return {
        'prediction': pred_name,
        'confidence': conf,
        'probabilities': probs_dict,
        'gradcam_path': gradcam_path,
        'tumor_mask_2d': tumor_mask_2d,
        'inference_time_ms': int(inference_time * 1000),
        'ensemble_method': 'weighted_average',
        'ensemble_details': ensemble_details,
        'models_used': list(ensemble_models.keys())
    }


def generate_basic_explanation(pred_name: str, confidence: float) -> str:
    """Generate basic explanation if LLM not available."""
    explanations = {
        'glioma': (
            "Glioma is a type of tumor that occurs in the brain and spinal cord. "
            "It originates from glial cells, which are supportive cells in the nervous system. "
            "Gliomas are classified by grade (I-IV) based on their aggressiveness."
        ),
        'meningioma': (
            "Meningioma is a tumor that arises from the meninges, the membranes that surround "
            "the brain and spinal cord. Most meningiomas are benign (non-cancerous) and slow-growing. "
            "They are more common in women and often discovered incidentally."
        ),
        'pituitary': (
            "Pituitary tumor is a growth of abnormal cells in the tissues of the pituitary gland, "
            "located at the base of the brain. Most pituitary tumors are benign adenomas. "
            "They may cause hormonal imbalances or vision problems depending on size and location."
        ),
        'notumor': (
            "No tumor detected in this scan. The brain tissue appears within normal limits. "
            "This assessment is based on the AI model's analysis of the image features."
        )
    }

    base_explanation = explanations.get(pred_name, "Analysis complete.")

    if pred_name != 'notumor':
        if confidence > 0.85:
            certainty = "The AI model shows high confidence in this classification."
        elif confidence > 0.70:
            certainty = "The AI model has moderate confidence in this classification."
        elif confidence > 0.50:
            certainty = "The AI model has lower confidence in this classification. Additional review may be warranted."
        else:
            certainty = "The AI model has low confidence. Clinical correlation is strongly recommended."
    else:
        if confidence > 0.85:
            certainty = "The AI model is highly confident no tumor is present."
        else:
            certainty = "While no tumor was detected, clinical evaluation is always recommended."

    disclaimer = (
        "\n\nIMPORTANT: This is an AI-generated analysis for research purposes only. "
        "It should not be used for clinical diagnosis. Please consult qualified "
        "healthcare professionals for medical advice."
    )

    return f"{base_explanation}\n\n{certainty}{disclaimer}"


def extract_mesh_data(brain_path, tumor_path=None, threshold_percentile=25) -> dict | None:
    """
    Extract mesh data from NIfTI volumes for web visualization.
    Creates separate brain and tumor meshes for different coloring.
    """
    from skimage.measure import marching_cubes
    from scipy.ndimage import gaussian_filter, zoom

    def create_mesh(volume, threshold, max_faces=80000, step_size=1):
        """Helper to create mesh from volume."""
        try:
            verts, faces, normals, values = marching_cubes(
                volume,
                level=threshold,
                spacing=(1.0, 1.0, 1.0),
                step_size=step_size
            )

            if len(verts) == 0 or len(faces) == 0:
                return None, None

            # Decimate if needed
            if len(faces) > max_faces:
                step = len(faces) // max_faces + 1
                faces = faces[::step]
                used_verts = np.unique(faces.flatten())
                vert_map = {old: new for new, old in enumerate(used_verts)}
                verts = verts[used_verts]
                faces = np.array([[vert_map[f[0]], vert_map[f[1]], vert_map[f[2]]] for f in faces])

            return verts, faces
        except Exception as e:
            logger.error(f"Mesh creation error: {e}")
            return None, None

    try:
        # Load brain volume
        img = nib.load(str(brain_path))
        brain_vol = img.get_fdata()

        logger.info(f"Original brain volume: {brain_vol.shape}, range: [{brain_vol.min():.2f}, {brain_vol.max():.2f}]")

        # Higher resolution for better detail
        target_size = 96
        max_dim = max(brain_vol.shape)
        zoom_factors = None

        if max_dim > target_size * 1.5:
            zoom_factors = [target_size / s for s in brain_vol.shape]
            logger.info(f"Resampling from {brain_vol.shape} to ~{target_size}^3...")
            brain_vol = zoom(brain_vol, zoom_factors, order=1)
            logger.info(f"Resampled shape: {brain_vol.shape}")

        # Smooth for better surface (less smoothing for more detail)
        brain_vol = gaussian_filter(brain_vol, sigma=1.0)

        # Normalize
        if brain_vol.max() > brain_vol.min():
            brain_vol = (brain_vol - brain_vol.min()) / (brain_vol.max() - brain_vol.min())

        non_zero = brain_vol[brain_vol > 0.05]
        if len(non_zero) == 0:
            logger.error("No non-zero voxels")
            return None

        # Brain mesh - use lower threshold for more detail
        brain_threshold = np.percentile(non_zero, threshold_percentile)
        logger.info(f"Brain threshold: {brain_threshold:.3f}")

        brain_verts, brain_faces = create_mesh(brain_vol, brain_threshold, max_faces=100000)

        if brain_verts is None:
            logger.error("Failed to create brain mesh")
            return None

        logger.info(f"Brain mesh: {len(brain_verts)} vertices, {len(brain_faces)} faces")

        # Load and process tumor volume if available
        tumor_verts, tumor_faces = None, None
        if tumor_path and Path(tumor_path).exists():
            try:
                tumor_img = nib.load(str(tumor_path))
                tumor_vol = tumor_img.get_fdata()

                # Apply same zoom as brain
                if zoom_factors:
                    tumor_vol = zoom(tumor_vol, zoom_factors, order=1)

                tumor_vol = gaussian_filter(tumor_vol, sigma=0.8)

                # Normalize
                if tumor_vol.max() > 0:
                    tumor_vol = tumor_vol / tumor_vol.max()

                # Tumor threshold - capture the tumor region
                tumor_non_zero = tumor_vol[tumor_vol > 0.1]
                if len(tumor_non_zero) > 100:
                    tumor_threshold = np.percentile(tumor_non_zero, 40)
                    tumor_verts, tumor_faces = create_mesh(tumor_vol, tumor_threshold, max_faces=30000)
                    if tumor_verts is not None:
                        logger.info(f"Tumor mesh: {len(tumor_verts)} vertices, {len(tumor_faces)} faces")

            except Exception as e:
                logger.warning(f"Could not load tumor volume: {e}")

        # Normalize all vertices to same coordinate system
        all_verts = brain_verts
        if tumor_verts is not None and len(tumor_verts) > 0:
            all_verts = np.vstack([brain_verts, tumor_verts])

        center = all_verts.mean(axis=0)
        max_dist = np.abs(all_verts - center).max()

        # Normalize brain vertices
        brain_verts = (brain_verts - center) / max_dist if max_dist > 0 else brain_verts - center

        # Normalize tumor vertices with same transform
        if tumor_verts is not None and len(tumor_verts) > 0:
            tumor_verts = (tumor_verts - center) / max_dist if max_dist > 0 else tumor_verts - center

        result = {
            'brain': {
                'vertices': brain_verts.tolist(),
                'faces': brain_faces.tolist(),
                'vertex_count': len(brain_verts),
                'face_count': len(brain_faces)
            },
            'vertex_count': len(brain_verts),
            'face_count': len(brain_faces)
        }

        # Add tumor mesh if available
        if tumor_verts is not None and len(tumor_verts) > 0:
            result['tumor'] = {
                'vertices': tumor_verts.tolist(),
                'faces': tumor_faces.tolist(),
                'vertex_count': len(tumor_verts),
                'face_count': len(tumor_faces)
            }
            result['vertex_count'] += len(tumor_verts)
            result['face_count'] += len(tumor_faces)
            logger.info(f"Total: {result['vertex_count']} vertices, {result['face_count']} faces (brain + tumor)")
        else:
            logger.info(f"Final mesh: {result['vertex_count']} vertices, {result['face_count']} faces (brain only)")

        return result

    except Exception as e:
        logger.error(f"Mesh extraction error: {e}")
        import traceback
        traceback.print_exc()
        return None


# Flask Routes

@app.route('/')
def index():
    """Main page"""
    return render_template('index_complete.html')


@app.route('/health')
def health():
    """Health check endpoint."""
    model, _ = model_cache.get_model()
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(DEVICE),
        'timestamp': datetime.utcnow().isoformat()
    })


@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle MRI image upload and run complete pipeline.

    Grounded Explanation Mode:
        By default, returns standard text explanation.
        To get structured JSON explanation, pass one of:
        - Query param: ?grounded=1
        - Header: X-Grounded: 1

    Returns JSON with:
        - explanation_text: Text explanation (always)
        - explanation_json: Parsed JSON dict (only if grounded=1 + parse ok)
        - facts_context: Compact facts string (only if grounded=1)
        - model_info: Dict with model name, fallback status, etc.
    """
    request_start = time.time()

    # Validate request
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded. Please select an MRI image.'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected. Please choose an MRI image to upload.'}), 400

    if not allowed_file(file.filename):
        return jsonify({
            'error': 'Invalid file type. Please upload a JPG or PNG image.',
            'allowed_types': list(ALLOWED_EXTENSIONS)
        }), 400

    # Check for grounded explanation mode (query param OR header)
    # Default is text mode; only use grounded JSON when explicitly requested
    grounded_param = request.args.get('grounded', '').lower()
    grounded_header = request.headers.get('X-Grounded', '').lower()
    use_grounded = grounded_param in ('1', 'true', 'yes') or grounded_header in ('1', 'true', 'yes')

    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        # Add timestamp to prevent filename collisions
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        safe_filename = f"{timestamp}_{filename}"
        filepath = Path(app.config['UPLOAD_FOLDER']) / safe_filename
        file.save(str(filepath))

        logger.info(f"File uploaded: {safe_filename}, grounded={use_grounded}")

        # Detect input mode (2D vs 3D)
        input_mode = None
        input_mode_str = "unknown"
        reliability_flags = None
        if HAS_PIPELINE_MODES:
            input_mode, reliability_flags = decide_input_mode(filepath)
            input_mode_str = str(input_mode)
            logger.info(f"Input mode detected: {input_mode_str}")
            logger.info(f"  Reason: {'Volumetric file format' if input_mode == InputMode.THREE_D else '2D image format'}")
            logger.info(f"  Is 2D projection: {reliability_flags.is_2d_projection}")
            logger.info(f"  Spacing known: {reliability_flags.spacing_known}")
            if reliability_flags.warnings:
                for w in reliability_flags.warnings:
                    logger.warning(f"  Mode detection warning: {w}")

        # Validate image
        is_valid, error_msg = validate_image(filepath)
        if not is_valid:
            filepath.unlink(missing_ok=True)  # Clean up
            return jsonify({'error': error_msg}), 400

        output_name = filepath.stem
        output_dir = Path(app.config['OUTPUT_FOLDER']) / output_name
        output_dir.mkdir(exist_ok=True)

        # Step 1: Tumor Detection & Classification
        logger.info(f"[1/3] Running tumor detection on {filename}...")
        prediction_results = predict_and_gradcam(filepath)

        if 'error' in prediction_results and prediction_results.get('prediction') == 'unknown':
            return jsonify({'error': prediction_results['error']}), 500

        # Step 2: Generate Explanation (WHO 2021 compliant, with optional grounded JSON)
        logger.info(f"[2/3] Generating explanation (grounded={use_grounded})...")

        pred_name = prediction_results['prediction']
        confidence = prediction_results['confidence']
        explanation_text = None
        explanation_json = None
        facts_context = None
        model_info = None

        # Build CaseFacts for grounded explanation
        case_facts = None
        if HAS_CASE_FACTS and use_grounded:
            try:
                case_facts = CaseFacts(
                    predicted_class=pred_name,
                    confidence=confidence,
                    tumor_percentage=prediction_results.get('tumor_percentage', 0),
                    volume_mm3=prediction_results.get('tumor_volume_mm3', 0),
                    dimensions_mm=prediction_results.get('tumor_dimensions_mm'),
                    motion_detected=False,
                    noise_detected=False,
                    output_dir=str(output_dir),
                    tumor_type=pred_name,
                )
                facts_context = build_explanation_context(case_facts)
            except Exception as e:
                logger.warning(f"Failed to build CaseFacts: {e}")
                case_facts = None

        # Build tumor_metrics dict for explainer
        if case_facts:
            tumor_metrics = {
                'tumor_percentage': case_facts.tumor_percentage,
                'volume_mm3': case_facts.volume_mm3,
                'dimensions_mm': case_facts.dimensions_mm or (0, 0, 0),
                'area_px': case_facts.area_px,
                'area_ratio': case_facts.area_ratio,
                'centroid_2d': case_facts.centroid_2d,
                'voxel_count': case_facts.voxel_count,
                'z_extent': case_facts.z_extent,
                'z_bounds': case_facts.z_bounds,
                'volume_efficiency': case_facts.volume_efficiency,
            }
        else:
            tumor_metrics = {
                'tumor_percentage': prediction_results.get('tumor_percentage', 0),
                'volume_mm3': prediction_results.get('tumor_volume_mm3', 0),
                'dimensions_mm': prediction_results.get('tumor_dimensions_mm', (0, 0, 0)),
            }

        # Generate explanation
        if HAS_ADVANCED_EXPLAINER:
            try:
                output_format = "json" if use_grounded else "text"
                explanation_raw = generate_medical_explanation(
                    predicted_class=pred_name,
                    confidence=confidence,
                    tumor_metrics=tumor_metrics,
                    motion_detected=False,
                    noise_detected=False,
                    output_format=output_format,
                )

                model_info = {
                    'model_name': 'MedicalLLMExplainer',
                    'is_fallback': False,
                    'output_format': output_format,
                    'grounded': use_grounded,
                }

                # Parse JSON if grounded mode
                if use_grounded and output_format == "json":
                    try:
                        import json
                        explanation_json = json.loads(explanation_raw)
                        explanation_text = explanation_json.get('summary', explanation_raw)
                    except (json.JSONDecodeError, TypeError):
                        explanation_text = explanation_raw
                        explanation_json = None
                else:
                    explanation_text = explanation_raw

                logger.info(f"Generated {'grounded JSON' if use_grounded else 'text'} explanation")

            except Exception as e:
                logger.warning(f"Advanced LLM explanation failed: {e}, falling back to basic")
                if HAS_BASIC_EXPLAINER:
                    explanation_text = generate_explanation_basic(pred_name, confidence, False, False)
                else:
                    explanation_text = generate_basic_explanation(pred_name, confidence)
                model_info = {'model_name': 'basic_fallback', 'is_fallback': True, 'output_format': 'text', 'grounded': False}
        elif HAS_BASIC_EXPLAINER:
            try:
                explanation_text = generate_explanation_basic(pred_name, confidence, False, False)
            except Exception as e:
                logger.warning(f"Basic LLM explanation failed: {e}")
                explanation_text = generate_basic_explanation(pred_name, confidence)
            model_info = {'model_name': 'basic_explainer', 'is_fallback': True, 'output_format': 'text', 'grounded': False}
        else:
            explanation_text = generate_basic_explanation(pred_name, confidence)
            model_info = {'model_name': 'template', 'is_fallback': True, 'output_format': 'text', 'grounded': False}

        # For backward compatibility
        explanation = explanation_text

        # Step 3: 3D Reconstruction
        logger.info(f"[3/3] Creating 3D brain reconstruction...")
        reconstructor = model_cache.get_reconstructor()
        results_3d = reconstructor.reconstruct_3d_brain(
            image_path=str(filepath),
            output_dir=output_dir,
            atlas_size=128,
            tumor_mask_2d=prediction_results.get('tumor_mask_2d'),
            tumor_type=prediction_results['prediction']
        )

        # Extract mesh for web viewer (brain + tumor separately)
        logger.info("Extracting mesh data...")
        mesh_data = extract_mesh_data(
            brain_path=results_3d['nifti_path'],
            tumor_path=results_3d.get('tumor_path'),
            threshold_percentile=25
        )

        # In legacy mode, don't fail if mesh_data is None
        if mesh_data is None and not LEGACY_UI_MODE:
            return jsonify({
                'error': 'Failed to create 3D mesh. The image may not contain enough brain tissue features.'
            }), 500

        total_time = time.time() - request_start
        logger.info(f"Complete pipeline finished in {total_time:.2f}s")

        # === LEGACY_UI_MODE: Prediction guard ===
        pred_name = prediction_results['prediction']
        conf = prediction_results['confidence']
        if pred_name in (None, '', 'unknown') and conf == 0.0:
            if LEGACY_UI_MODE:
                logger.warning("Prediction is UNKNOWN with 0% confidence - model may have failed")
                pred_name = 'error'
            else:
                pred_name = 'unknown'
        elif pred_name is None:
            pred_name = 'unknown'

        # === LEGACY_UI_MODE: Fallback CAM ===
        gradcam_image = prediction_results.get('gradcam_path')
        cam_status = {'status': 'ok'} if gradcam_image else {'status': 'missing'}

        if not gradcam_image and LEGACY_UI_MODE:
            logger.info("[LEGACY] GradCAM missing, generating fallback...")
            fallback_path, fallback_mask, cam_status = generate_fallback_cam(
                filepath, output_dir, img_size=224
            )
            if fallback_path:
                gradcam_image = f'/static/outputs/{output_name}/fallback_cam.png'

        # === LEGACY_UI_MODE: Always show 3D ===
        has_3d = mesh_data is not None
        if LEGACY_UI_MODE and not has_3d:
            logger.info("[LEGACY] No mesh data but LEGACY_UI_MODE=True, setting has_3d=True")
            has_3d = True

        # Create response
        response = {
            'success': True,
            'filename': filename,
            # UI mode flag
            'legacy_ui_mode': LEGACY_UI_MODE,
            # Input mode detection
            'input_mode': input_mode_str,
            'input_mode_details': reliability_flags.to_dict() if reliability_flags else None,
            # Prediction results
            'prediction': pred_name,
            'confidence': conf,
            'probabilities': prediction_results['probabilities'],
            'gradcam_image': gradcam_image,
            'cam_status': cam_status,
            # Explanation results (new structured format)
            'explanation': explanation,  # Backward compatibility
            'explanation_text': explanation_text,
            'explanation_json': explanation_json,  # Only if grounded + parse ok
            'facts_context': facts_context if use_grounded else None,
            'model_info': model_info,
            # 3D results
            'has_3d': has_3d,
            'mesh': mesh_data,
            'brain_mesh': mesh_data.get('brain') if mesh_data else None,
            'tumor_mesh': mesh_data.get('tumor') if mesh_data else None,
            'overview_image': f'/static/outputs/{output_name}/reconstruction_overview.png',
            'nifti_file': f'/static/outputs/{output_name}/brain_3d_atlas.nii.gz',
            # 3D badge (always show in legacy mode)
            '3d_badge': {
                'label': 'Legacy 2D→3D projection (approx)' if LEGACY_UI_MODE and not mesh_data else 'Atlas-Based 3D',
                'color': '#ffc107' if LEGACY_UI_MODE and not mesh_data else '#28a745',
                'description': 'Approximate 3D from 2D input (legacy mode)' if LEGACY_UI_MODE and not mesh_data else 'Brain reconstructed from MNI152 atlas',
            } if has_3d else None,
            # Metadata
            'processing_time_ms': int(total_time * 1000),
            'device': str(DEVICE)
        }

        return jsonify(response)

    except Exception as e:
        logger.exception(f"Error processing file: {e}")
        return jsonify({
            'error': f'An error occurred while processing your image. Please try again or use a different image.',
            'details': str(e) if app.debug else None
        }), 500


@app.route('/download/<path:filename>')
def download_file(filename):
    """Download generated files."""
    # Sanitize path to prevent directory traversal
    safe_path = Path(app.config['OUTPUT_FOLDER']) / Path(filename).name
    if safe_path.exists() and safe_path.is_file():
        return send_file(safe_path, as_attachment=True)
    return jsonify({'error': 'File not found'}), 404


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error."""
    return jsonify({
        'error': 'File too large. Maximum file size is 16MB.',
        'max_size_mb': 16
    }), 413


@app.errorhandler(500)
def internal_server_error(error):
    """Handle internal server errors."""
    logger.exception("Internal server error")
    return jsonify({
        'error': 'An internal error occurred. Please try again later.'
    }), 500


if __name__ == '__main__':
    print("\n" + "=" * 80)
    print("AutoScanAI - Brain Tumor Analysis & 3D Visualization")
    print("=" * 80)
    print("\nFeatures:")
    print("  - Tumor Detection & Classification (4 classes)")
    print("  - ENSEMBLE: ResNet-18 + ResNet-50 (weighted averaging)")
    print("  - GradCAM Heatmap Visualization")
    print("  - AI-Generated Medical Explanations")
    print("  - Interactive 3D Brain Reconstruction")
    print(f"\nDevice: {DEVICE}")
    print(f"ResNet-18: {CKPT_RESNET18_CAL.name if CKPT_RESNET18_CAL.exists() else 'NOT FOUND'}")
    print(f"ResNet-50: {CKPT_RESNET50_CAL.name if CKPT_RESNET50_CAL.exists() else 'NOT FOUND'}")
    print(f"Ensemble weights: ResNet-18={ENSEMBLE_WEIGHTS[0]:.0%}, ResNet-50={ENSEMBLE_WEIGHTS[1]:.0%}")
    print(f"GradCAM: {'Available' if HAS_GRADCAM else 'Not available'}")
    print(f"LLM Explainer: {'Advanced (WHO 2021)' if HAS_ADVANCED_EXPLAINER else 'Basic' if HAS_BASIC_EXPLAINER else 'Fallback only'}")
    print("\nStarting server...")
    print("Open your browser and go to: http://100.127.20.62:5002")
    print("\nPress Ctrl+C to stop the server")
    print("=" * 80 + "\n")

    # Pre-load ensemble models
    logger.info("Pre-loading ensemble models...")
    model_cache.get_ensemble()
    model_cache.get_reconstructor()
    logger.info("Ensemble models loaded, starting server...")

    app.run(debug=False, host='0.0.0.0', port=5002, threaded=True)
