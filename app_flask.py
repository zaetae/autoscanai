#!/usr/bin/env python3
"""
Flask Web App - AutoScanAI
Predictions + GradCAM + 3D Reconstruction

Step-by-step integration without affecting existing models
"""

from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import os
from pathlib import Path
import numpy as np
from PIL import Image
import json
from io import BytesIO

# PyTorch for predictions
import torch
import torch.nn as nn
import torchvision.transforms as T
import logging

# Import your existing modules (UNCHANGED)
import sys
ROOT = Path(__file__).parent
sys.path.append(str(ROOT / "src"))

# Centralized model factory
from src.model_factory import (
    get_model, load_model, BACKBONE, SUPPORTED_BACKBONES,
    PREDICT_BACKBONE, EXPLAIN_BACKBONE,
    CAM_TARGET_LAYER, CAM_TARGET_LAYERS,
    get_checkpoint_path, log_startup_config, MODELS_DIR as FACTORY_MODELS_DIR
)

# GradCAM with backbone selection and consensus support
from src.tumor_mask_from_gradcam import (
    GradCAMTumorMask, ConsensusGradCAM, create_gradcam,
    CAM_SOURCES, CONSENSUS_MODES
)

# Precision CAM fusion (consensus + adaptive thresholding)
try:
    from src.cam_fusion import (
        PrecisionCAMFusion, FusionConfig, generate_precise_mask,
        compute_adaptive_otsu_threshold
    )
    HAS_PRECISION_FUSION = True
except ImportError:
    HAS_PRECISION_FUSION = False

# CAM layer utilities
from src.cam_layer_utils import get_cam_target_layer, get_cam_layer_info

# CAM debug export
from src.cam_visualization import save_cam_debug, CAMDebugResult

# Centralized reliability evaluation
try:
    from src.reliability import (
        evaluate_reliability,
        evaluate_3d_reliability,
        ReliabilityResult,
        BADGE_GREEN,
        BADGE_YELLOW,
        BADGE_RED,
    )
    HAS_RELIABILITY_MODULE = True
except ImportError:
    HAS_RELIABILITY_MODULE = False
    print("Warning: reliability module not found")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Try to import your existing utilities
try:
    from motion_utils import detect_and_correct_motion
    HAS_MOTION = True
except ImportError:
    HAS_MOTION = False
    print("Warning: motion_utils not found")

# Patient Tracking System
try:
    from patient_tracking import (
        PatientDatabase,
        PatientAuthService,
        LongitudinalAnalyzer,
        ProgressionExplainer,
        AuthenticationError,
        Scan as PatientScan,
        create_patient_tracking_services
    )
    HAS_PATIENT_TRACKING = True
    print("✓ Patient tracking system available")
except ImportError as e:
    HAS_PATIENT_TRACKING = False
    print(f"Warning: Patient tracking not available: {e}")

try:
    from medical_llm_explainer import MedicalLLMExplainer, generate_medical_explanation
    HAS_ADVANCED_EXPLAINER = True
except ImportError:
    HAS_ADVANCED_EXPLAINER = False
    print("Warning: medical_llm_explainer not found - will use legacy explainer")

# CaseFacts and explanation context for facts-grounded explanations
try:
    from case_facts import CaseFacts
    from explanation_context import build_explanation_context
    HAS_CASE_FACTS = True
except ImportError:
    HAS_CASE_FACTS = False
    CaseFacts = None
    build_explanation_context = None
    print("Warning: case_facts/explanation_context not found - grounded explanations unavailable")

try:
    from med_explainer import generate_explanation as generate_explanation_legacy
    HAS_EXPLAINER = True
except ImportError:
    HAS_EXPLAINER = False
    print("Warning: med_explainer not found")

# Conformal prediction support
try:
    from src.conformal import RAPSConformalPredictor
    _conformal_params_path = Path(__file__).resolve().parent / "models" / "conformal_params.json"
    if _conformal_params_path.exists():
        conformal_predictor = RAPSConformalPredictor.from_json(_conformal_params_path)
        HAS_CONFORMAL = True
        print(f"Conformal prediction loaded (q_hat={conformal_predictor.q_hat:.4f}, alpha={conformal_predictor.alpha})")
    else:
        HAS_CONFORMAL = False
        conformal_predictor = None
except ImportError:
    HAS_CONFORMAL = False
    conformal_predictor = None

# Cached advanced explainer instance
_medical_explainer = None

def get_medical_llm_explainer():
    """Get or create cached MedicalLLMExplainer instance."""
    global _medical_explainer
    if _medical_explainer is None and HAS_ADVANCED_EXPLAINER:
        try:
            _medical_explainer = MedicalLLMExplainer(use_4bit=True, verbose=True)
        except Exception as e:
            print(f"Warning: Failed to initialize MedicalLLMExplainer: {e}")
    return _medical_explainer

try:
    from uncertainty_utils import predictive_entropy
    HAS_UNCERTAINTY = True
except ImportError:
    HAS_UNCERTAINTY = False
    print("Warning: uncertainty_utils not found")

# Enhanced uncertainty quantification
try:
    from uncertainty_quantification import (
        get_reliability_badge,
        compute_uncertainty_metrics,
        UncertaintyConfig
    )
    HAS_UNCERTAINTY_ENHANCED = True
except ImportError:
    HAS_UNCERTAINTY_ENHANCED = False
    print("Warning: uncertainty_quantification not found")

try:
    from reporting import TriageInput, compute_triage_level, build_structured_report
    HAS_REPORTING = True
except ImportError:
    HAS_REPORTING = False
    print("Warning: reporting not found")

# 3D Reliability Badge (from cam_volume)
try:
    from cam_volume import (
        compute_reliability_badge,
        SpacingMetadata,
        SanityCheckResult,
        check_tumor_brain_ratio,
    )
    HAS_3D_RELIABILITY = True
except ImportError:
    HAS_3D_RELIABILITY = False
    print("Warning: cam_volume reliability badge not found")

# Pipeline input mode detection
try:
    from pipeline_modes import (
        InputMode,
        ReliabilityFlags,
        decide_input_mode,
    )
    HAS_PIPELINE_MODES = True
except ImportError:
    HAS_PIPELINE_MODES = False
    print("Warning: pipeline_modes not found")

# Import LEGACY_UI_MODE config
try:
    from config import LEGACY_UI_MODE, ENABLE_3D, get_ui_config, log_config
    log_config()
except ImportError:
    print("[Config] config.py not found, using default LEGACY_UI_MODE=True")
    LEGACY_UI_MODE = True
    def get_ui_config():
        return {'legacy_mode': True}

# GradCAM
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    HAS_GRADCAM = True
except ImportError:
    HAS_GRADCAM = False
    print("Warning: pytorch-grad-cam not installed. Install with: pip install grad-cam")

# CAM Quality Gate
try:
    from cam_quality_gate import (
        evaluate_quality_gate,
        QUALITY_GATE_THRESHOLDS,
        QualityGateResult,
    )
    HAS_CAM_QUALITY_GATE = True
except ImportError:
    HAS_CAM_QUALITY_GATE = False
    print("Warning: cam_quality_gate module not found")

# Relative Tumor Burden
try:
    from relative_tumor_burden import (
        compute_relative_tumor_burden,
        compute_burden_from_cam,
        RelativeTumorBurden,
    )
    HAS_TUMOR_BURDEN = True
except ImportError:
    HAS_TUMOR_BURDEN = False
    print("Warning: relative_tumor_burden module not found")

# Enhanced prediction support
try:
    from src.model_prediction import ModelPredictor
    from src.enhanced_routes import register_enhanced_routes
    import src.model_viz_generator as viz_gen
    HAS_ENHANCED_PREDICTION = True
except ImportError:
    HAS_ENHANCED_PREDICTION = False
    print("Warning: Enhanced prediction modules not found")

# Radiogenomics molecular marker prediction
try:
    from radiogenomics.src.models.multitask_resnet import MultiTaskResNet, TASK_CONFIGS
    HAS_RADIOGENOMICS_MODEL = True
    _radiogenomics_model = None
    print("✓ Radiogenomics model available")
except ImportError:
    HAS_RADIOGENOMICS_MODEL = False
    _radiogenomics_model = None
    print("Warning: Radiogenomics model not found")

# Radiogenomics Fusion Module (combines tumor-type + molecular markers)
try:
    from radiogenomics.src.fusion import (
        PredictionFusion,
        PredictionInput,
        FusionResult,
        ConfusionDashboard,
        create_prediction_from_model_output,
    )
    HAS_RADIOGENOMICS_FUSION = True
    _prediction_fusion = None
    _confusion_dashboard = None
    print("✓ Radiogenomics fusion module available")
except ImportError:
    HAS_RADIOGENOMICS_FUSION = False
    _prediction_fusion = None
    _confusion_dashboard = None
    print("Warning: Radiogenomics fusion module not found")

# Radiogenomics Triage Suggestion Module (research therapy associations)
try:
    from radiogenomics.src.triage_suggestion import (
        TriageSuggestionEngine,
        TriageSuggestion,
        validate_suggestion_safety,
        SHORT_DISCLAIMER,
        MANDATORY_DISCLAIMER,
    )
    HAS_TRIAGE_SUGGESTION = True
    _triage_engine = None
    print("✓ Triage suggestion module available")
except ImportError:
    HAS_TRIAGE_SUGGESTION = False
    _triage_engine = None
    print("Warning: Triage suggestion module not found")


def get_radiogenomics_model():
    """Lazy-load radiogenomics model."""
    global _radiogenomics_model
    if _radiogenomics_model is None and HAS_RADIOGENOMICS_MODEL:
        try:
            _radiogenomics_model = MultiTaskResNet(
                tasks=["idh", "mgmt", "codel_1p19q"],
                backbone="resnet18",
                pretrained=False,
                in_channels=1,
            )
            # Try to load checkpoint if it exists
            checkpoint_path = Path(__file__).parent / "models" / "radiogenomics_multitask.pth"
            if checkpoint_path.exists():
                checkpoint = torch.load(checkpoint_path, map_location="cpu")
                _radiogenomics_model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
                print(f"✓ Loaded radiogenomics checkpoint from {checkpoint_path}")
            else:
                print("Warning: Radiogenomics checkpoint not found, using random weights (demo mode)")
            _radiogenomics_model.eval()
        except Exception as e:
            print(f"Warning: Failed to initialize radiogenomics model: {e}")
            return None
    return _radiogenomics_model


def predict_molecular_markers(image_tensor, tumor_type_prediction):
    """
    Predict molecular markers from MRI image.

    Only runs for glioma predictions (markers not applicable to meningioma/pituitary).
    Returns dict with IDH, MGMT, 1p/19q predictions.
    """
    # Only predict markers for gliomas
    if tumor_type_prediction.lower() != 'glioma':
        return None

    model = get_radiogenomics_model()
    if model is None:
        return None

    try:
        with torch.no_grad():
            # Ensure correct input format
            if image_tensor.dim() == 3:
                image_tensor = image_tensor.unsqueeze(0)  # Add batch dim
            if image_tensor.shape[1] == 3:
                # Convert RGB to grayscale
                image_tensor = image_tensor.mean(dim=1, keepdim=True)

            predictions = model.predict(image_tensor, return_probs=True)

            # Build response with calibration info
            # Note: In production, calibration would be loaded from saved parameters
            idh_prob = predictions["idh"].item() if predictions["idh"].numel() == 1 else predictions["idh"][0].item()
            mgmt_prob = predictions["mgmt"].item() if predictions["mgmt"].numel() == 1 else predictions["mgmt"][0].item()
            codel_prob = predictions["codel_1p19q"].item() if predictions["codel_1p19q"].numel() == 1 else predictions["codel_1p19q"][0].item()

            return {
                "idh": {
                    "probability": idh_prob,
                    "calibrated_confidence": idh_prob,  # Placeholder - real calibration would adjust this
                    "stable_across_slices": True,  # Placeholder - would check multi-slice consistency
                },
                "mgmt": {
                    "probability": mgmt_prob,
                    "calibrated_confidence": mgmt_prob,
                    "stable_across_slices": True,
                },
                "codel_1p19q": {
                    "probability": codel_prob,
                    "calibrated_confidence": codel_prob,
                    "stable_across_slices": True,
                },
                "overall_stability": True,  # Placeholder
            }
    except Exception as e:
        logger.warning(f"Molecular marker prediction failed: {e}")
        return None


def get_prediction_fusion():
    """Lazy-load PredictionFusion engine."""
    global _prediction_fusion
    if _prediction_fusion is None and HAS_RADIOGENOMICS_FUSION:
        try:
            _prediction_fusion = PredictionFusion(
                high_confidence_threshold=0.75,
                enable_discordance_detection=True,
            )
            logger.info("PredictionFusion engine initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize PredictionFusion: {e}")
            return None
    return _prediction_fusion


def get_confusion_dashboard():
    """Lazy-load ConfusionDashboard for statistics."""
    global _confusion_dashboard
    if _confusion_dashboard is None and HAS_RADIOGENOMICS_FUSION:
        try:
            _confusion_dashboard = ConfusionDashboard()
            logger.info("ConfusionDashboard initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize ConfusionDashboard: {e}")
            return None
    return _confusion_dashboard


def get_triage_engine():
    """Lazy-load TriageSuggestionEngine."""
    global _triage_engine
    if _triage_engine is None and HAS_TRIAGE_SUGGESTION:
        try:
            _triage_engine = TriageSuggestionEngine(
                include_investigational=True
            )
            logger.info("TriageSuggestionEngine initialized (RESEARCH USE ONLY)")
        except Exception as e:
            logger.warning(f"Failed to initialize TriageSuggestionEngine: {e}")
            return None
    return _triage_engine


def compute_fusion_and_triage(tumor_type, tumor_probs, molecular_markers, sample_id=None):
    """
    Compute phenotype fusion and triage suggestions.

    Args:
        tumor_type: Predicted tumor type string (e.g., 'glioma')
        tumor_probs: List of probabilities for each tumor class
        molecular_markers: Dict from predict_molecular_markers() or None
        sample_id: Optional sample identifier

    Returns:
        Dict with fusion_result and triage_suggestion, or None if unavailable
    """
    if not HAS_RADIOGENOMICS_FUSION:
        return None

    fusion_engine = get_prediction_fusion()
    if fusion_engine is None:
        return None

    # Extract molecular marker probabilities
    idh_prob = 0.5
    mgmt_prob = 0.5
    codel_prob = 0.5

    if molecular_markers:
        idh_prob = molecular_markers.get("idh", {}).get("probability", 0.5)
        mgmt_prob = molecular_markers.get("mgmt", {}).get("probability", 0.5)
        codel_prob = molecular_markers.get("codel_1p19q", {}).get("probability", 0.5)

    # Create prediction input for fusion
    pred_input = PredictionInput(
        tumor_type_probs=tumor_probs,
        idh_mutant_prob=idh_prob,
        mgmt_methylated_prob=mgmt_prob,
        codel_1p19q_prob=codel_prob,
        sample_id=sample_id,
    )

    # Run fusion
    try:
        fusion_result = fusion_engine.fuse(pred_input)

        # Track in dashboard
        dashboard = get_confusion_dashboard()
        if dashboard:
            dashboard.add(fusion_result)

        result = {
            "fusion": fusion_result.to_clinical_dict(),
            "reliability_score": fusion_result.reliability_score,
            # Internal flags (not shown to users, but available for debugging)
            "_internal": {
                "discordant_biology": fusion_result.discordant_biology,
                "discordance_type": fusion_result.discordance_type.value,
            }
        }

        # Generate triage suggestions if available
        if HAS_TRIAGE_SUGGESTION:
            triage_engine = get_triage_engine()
            if triage_engine:
                # Determine marker status strings
                idh_status = "IDH-mutant" if idh_prob >= 0.5 else "IDH-wildtype"
                mgmt_status = "Methylated" if mgmt_prob >= 0.5 else "Unmethylated"
                codel_status = "Co-deleted" if codel_prob >= 0.5 else "Non-codeleted"

                triage_suggestion = triage_engine.generate(
                    phenotype=fusion_result.phenotype_label,
                    idh_status=idh_status,
                    mgmt_status=mgmt_status,
                    codel_status=codel_status,
                    sample_id=sample_id,
                )

                # Validate safety
                violations = validate_suggestion_safety(triage_suggestion)
                if violations:
                    logger.warning(f"Triage safety violations: {violations}")

                result["triage_suggestion"] = triage_suggestion.to_dict()

        return result

    except Exception as e:
        logger.warning(f"Fusion/triage computation failed: {e}")
        return None


# Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'static/outputs'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)
Path(app.config['OUTPUT_FOLDER']).mkdir(exist_ok=True)

# ============= DEMO MODE FLAG =============
# When enabled, /debug/* routes can override confidence/entropy values
# to simulate various UI states (low confidence, high entropy, etc.)
# This is ONLY used for demo/testing purposes and adds a visible label
# to prevent confusion with real predictions.
DEMO_MODE = os.environ.get('AUTOSCANAI_DEMO_MODE', '1').lower() in ('1', 'true', 'yes')
logger.info(f"DEMO_MODE={'ENABLED' if DEMO_MODE else 'DISABLED'} (set AUTOSCANAI_DEMO_MODE=0 to disable)")

# Model settings - uses centralized model_factory
MODELS_DIR = FACTORY_MODELS_DIR

# Prediction backbone checkpoint - for classification
CKPT_MAXWELL_CAL = get_checkpoint_path(purpose='tumor_4class', backbone=PREDICT_BACKBONE)

# Legacy checkpoint paths (for backwards compatibility) - use PREDICT_BACKBONE
CKPT_MRI = MODELS_DIR / f"autoscanai_{PREDICT_BACKBONE}_best.pth"
CKPT_MIXED = MODELS_DIR / f"autoscanai_mixed_{PREDICT_BACKBONE}_best.pth"

# Explainer backbone checkpoint - for GradCAM
CKPT_EXPLAINER = get_checkpoint_path(purpose='tumor_4class', backbone=EXPLAIN_BACKBONE)

IMG_SIZE = 224
DEVICE = torch.device("cpu")
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary", "invalid"]

logger.info(f"PREDICT_BACKBONE={PREDICT_BACKBONE}, EXPLAIN_BACKBONE={EXPLAIN_BACKBONE}")
logger.info(f"Supported backbones: {SUPPORTED_BACKBONES}")

# =============================================================================
# CAM SOURCE CONFIGURATION
# =============================================================================
# Available CAM sources: 'resnet18', 'resnet50', 'consensus'
# Consensus modes: 'and' (intersection), 'average' (union-like)

# Default CAM source uses EXPLAIN_BACKBONE, can be overridden via environment variable
import os
DEFAULT_CAM_SOURCE = os.environ.get('AUTOSCANAI_CAM_SOURCE', EXPLAIN_BACKBONE)
DEFAULT_CONSENSUS_MODE = os.environ.get('AUTOSCANAI_CONSENSUS_MODE', 'and')

# Checkpoint paths for each backbone (for GradCAM)
CAM_CHECKPOINTS = {}
for bb in ['resnet18', 'resnet50']:
    try:
        ckpt = get_checkpoint_path(purpose='tumor_4class', backbone=bb)
        if ckpt.exists():
            CAM_CHECKPOINTS[bb] = ckpt
            logger.info(f"CAM checkpoint for {bb}: {ckpt.name}")
    except (ValueError, FileNotFoundError):
        pass

EXTENDED_CAM_SOURCES = list(CAM_CHECKPOINTS.keys()) + ['consensus', 'precision']
logger.info(f"Available CAM sources: {EXTENDED_CAM_SOURCES}")
logger.info(f"Default CAM source: {DEFAULT_CAM_SOURCE} (from EXPLAIN_BACKBONE)")
if HAS_PRECISION_FUSION:
    logger.info(f"✓ Precision CAM fusion available (consensus + adaptive thresholding)")
logger.info(f"CAM target layer: {CAM_TARGET_LAYER}")
logger.info(f"Explainer checkpoint: {CKPT_EXPLAINER.name}")

# File type configuration
ALLOWED_2D_EXTENSIONS = {'png', 'jpg', 'jpeg'}
ALLOWED_3D_EXTENSIONS = {'nii', 'gz', 'zip', 'dcm'}  # .nii, .nii.gz, .zip (DICOM), .dcm (single DICOM)
ALLOWED_EXTENSIONS = ALLOWED_2D_EXTENSIONS | ALLOWED_3D_EXTENSIONS

# Upload limits
MAX_FILE_SIZE_MB = 500  # Max file size for uploads

# ============= MODEL CODE - USES CENTRALIZED MODEL FACTORY =============

def build_model_gray4() -> nn.Module:
    """Build model using centralized factory (uses PREDICT_BACKBONE for classification)."""
    return get_model(num_classes=4, backbone=PREDICT_BACKBONE, in_channels=1, dropout=0.3)


def load_model_with_temperature(ckpt_path: Path, label: str, backbone: str = None):
    """Load a model using centralized factory.

    Args:
        ckpt_path: Path to checkpoint file
        label: Label for logging
        backbone: Override backbone (default: PREDICT_BACKBONE)
    """
    if not ckpt_path.exists():
        logger.warning(f"{label} model not found at {ckpt_path}")
        return None, 1.0

    backbone = backbone or PREDICT_BACKBONE
    try:
        model, temperature, detected_backbone = load_model(
            checkpoint_path=ckpt_path,
            num_classes=4,
            backbone=backbone,
            device=str(DEVICE),
        )
        temp = temperature if temperature is not None else 1.0
        logger.info(f"Loaded {label} model (backbone={detected_backbone}, T={temp:.4f})")
        return model, temp
    except Exception as e:
        logger.error(f"Failed to load {label} model: {e}")
        return None, 1.0


# Load models at startup
logger.info("=" * 60)
logger.info("AutoScanAI Flask - Loading models...")
logger.info(f"PREDICT_BACKBONE={PREDICT_BACKBONE} (for classification)")
logger.info(f"EXPLAIN_BACKBONE={EXPLAIN_BACKBONE} (for GradCAM)")
logger.info("=" * 60)

model_mri, T_mri = load_model_with_temperature(CKPT_MRI, "MRI")
model_mix, T_mix = load_model_with_temperature(CKPT_MIXED, "Mixed")
model_maxwell, T_max = load_model_with_temperature(CKPT_MAXWELL_CAL, "Maxwell (calibrated)")

logger.info("=" * 60)
logger.info("Model loading complete")
logger.info("=" * 60)

# Preprocessing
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


def extract_tumor_metrics_from_gradcam(gradcam_heatmap, threshold=0.5, image_size_mm=220):
    """
    Extract detailed tumor metrics from GradCAM heatmap.

    Args:
        gradcam_heatmap: 2D numpy array (H, W) with values 0-1
        threshold: Threshold to define tumor region (higher = more conservative)
        image_size_mm: Typical brain MRI field of view in mm (default 220mm)

    Returns:
        dict with tumor metrics including location, size, dimensions
    """
    if gradcam_heatmap is None:
        return None

    H, W = gradcam_heatmap.shape

    # Use higher threshold for more accurate tumor delineation
    # GradCAM tends to show larger attention regions than actual tumor
    tumor_mask = gradcam_heatmap >= threshold
    tumor_pixels = tumor_mask.sum()
    total_pixels = H * W

    if tumor_pixels == 0:
        return {
            'detected': False,
            'coverage_percent': 0,
            'location': 'none',
            'hemisphere': 'none',
            'quadrant': 'none',
            'size_category': 'none',
            'center_x': 0,
            'center_y': 0,
            'width_mm': 0,
            'height_mm': 0,
            'estimated_volume_mm3': 0,
            'max_intensity': 0,
            'mean_intensity': 0
        }

    # Find tumor region properties
    from scipy import ndimage
    labeled, num_features = ndimage.label(tumor_mask)

    # Get the largest connected component
    if num_features > 0:
        component_sizes = ndimage.sum(tumor_mask, labeled, range(1, num_features + 1))
        largest_label = np.argmax(component_sizes) + 1
        tumor_mask = (labeled == largest_label)
        tumor_pixels = tumor_mask.sum()

    # Find centroid
    coords = np.where(tumor_mask)
    center_y = coords[0].mean()
    center_x = coords[1].mean()

    # Determine location - Hemisphere (left/right based on x position)
    # Note: In radiological convention, left side of image = right side of patient
    if center_x < W * 0.45:
        hemisphere = "right hemisphere"
    elif center_x > W * 0.55:
        hemisphere = "left hemisphere"
    else:
        hemisphere = "midline/bilateral"

    # Vertical position
    if center_y < H * 0.35:
        vertical_pos = "anterior"
    elif center_y > H * 0.65:
        vertical_pos = "posterior"
    else:
        vertical_pos = "central"

    # Quadrant (for legacy compatibility)
    if center_x < W * 0.5:
        if center_y < H * 0.5:
            quadrant = "anterior-right"
        else:
            quadrant = "posterior-right"
    else:
        if center_y < H * 0.5:
            quadrant = "anterior-left"
        else:
            quadrant = "posterior-left"

    # Detailed anatomical location estimation
    # Based on typical axial MRI slice through centrum semiovale level
    relative_y = center_y / H
    relative_x = abs(center_x - W/2) / (W/2)  # Distance from midline

    if relative_y < 0.25:
        if relative_x < 0.3:
            location = "prefrontal cortex"
            region_detail = "anterior frontal lobe, near interhemispheric fissure"
        else:
            location = "frontal lobe"
            region_detail = "frontal convexity, involving frontal gyri"
    elif relative_y < 0.4:
        if relative_x < 0.2:
            location = "anterior cingulate region"
            region_detail = "medial frontal structures, near corpus callosum"
        elif relative_x < 0.5:
            location = "frontal lobe"
            region_detail = "middle frontal gyrus region"
        else:
            location = "frontoparietal junction"
            region_detail = "lateral frontal convexity"
    elif relative_y < 0.55:
        if relative_x < 0.15:
            location = "periventricular region"
            region_detail = "deep white matter, adjacent to lateral ventricles"
        elif relative_x < 0.35:
            location = "corona radiata"
            region_detail = "deep white matter tracts"
        else:
            location = "insular region"
            region_detail = "insular cortex and adjacent structures"
    elif relative_y < 0.7:
        if relative_x < 0.2:
            location = "posterior periventricular"
            region_detail = "trigone of lateral ventricle region"
        elif relative_x < 0.5:
            location = "parietal lobe"
            region_detail = "superior parietal lobule"
        else:
            location = "temporoparietal junction"
            region_detail = "angular/supramarginal gyrus region"
    else:
        if relative_x < 0.3:
            location = "occipital lobe"
            region_detail = "primary visual cortex region"
        else:
            location = "temporo-occipital region"
            region_detail = "posterior temporal and occipital junction"

    # Calculate dimensions with realistic pixel-to-mm conversion
    y_coords, x_coords = coords
    width_pixels = x_coords.max() - x_coords.min() + 1
    height_pixels = y_coords.max() - y_coords.min() + 1

    # Realistic pixel size calculation
    # Typical brain MRI: 220-240mm FOV, image resized to 224x224 for model
    pixel_size_mm = image_size_mm / max(H, W)

    # GradCAM attention regions are typically 30-50% larger than actual tumor
    # Apply correction factor for more realistic measurements
    gradcam_correction_factor = 0.6

    width_mm = width_pixels * pixel_size_mm * gradcam_correction_factor
    height_mm = height_pixels * pixel_size_mm * gradcam_correction_factor

    # Estimate depth based on tumor type heuristics
    # Most brain tumors have depth roughly 70-90% of their largest 2D dimension
    max_2d = max(width_mm, height_mm)
    depth_mm = max_2d * 0.75

    # Estimate volume using ABC/2 formula (standard clinical ellipsoid approximation)
    # V = (A × B × C) / 2, where A, B, C are the three orthogonal diameters
    estimated_volume_mm3 = (width_mm * height_mm * depth_mm) * 0.52  # 0.52 ≈ π/6 for ellipsoid

    # Ensure realistic bounds for brain tumors
    # Typical gliomas: 1-100 cm³, meningiomas: 0.5-50 cm³
    estimated_volume_mm3 = max(500, min(estimated_volume_mm3, 80000))  # 0.5 to 80 cm³
    width_mm = max(8, min(width_mm, 70))  # 8-70mm
    height_mm = max(8, min(height_mm, 70))
    depth_mm = max(6, min(depth_mm, 60))

    # Coverage percentage (corrected for GradCAM overestimation)
    coverage_percent = (tumor_pixels / total_pixels) * 100 * gradcam_correction_factor

    # Size category based on volume (more clinically relevant)
    volume_cm3 = estimated_volume_mm3 / 1000
    if volume_cm3 < 1:
        size_category = "small"
        size_description = "small lesion (<1 cm³)"
    elif volume_cm3 < 5:
        size_category = "small-to-moderate"
        size_description = "small-to-moderate lesion (1-5 cm³)"
    elif volume_cm3 < 15:
        size_category = "moderate"
        size_description = "moderate-sized lesion (5-15 cm³)"
    elif volume_cm3 < 30:
        size_category = "moderate-to-large"
        size_description = "moderate-to-large lesion (15-30 cm³)"
    elif volume_cm3 < 50:
        size_category = "large"
        size_description = "large lesion (30-50 cm³)"
    else:
        size_category = "very large"
        size_description = "very large/extensive lesion (>50 cm³)"

    # Intensity metrics
    max_intensity = gradcam_heatmap[tumor_mask].max()
    mean_intensity = gradcam_heatmap[tumor_mask].mean()

    return {
        'detected': True,
        'coverage_percent': round(coverage_percent, 1),
        'location': location,
        'region_detail': region_detail,
        'hemisphere': hemisphere,
        'vertical_pos': vertical_pos,
        'quadrant': quadrant,
        'size_category': size_category,
        'size_description': size_description,
        'center_x': round(center_x / W * 100, 1),  # As percentage
        'center_y': round(center_y / H * 100, 1),
        'width_mm': round(width_mm, 1),
        'height_mm': round(height_mm, 1),
        'depth_mm': round(depth_mm, 1),
        'estimated_volume_mm3': round(estimated_volume_mm3, 1),
        'estimated_volume_cm3': round(estimated_volume_mm3 / 1000, 2),
        'max_intensity': round(max_intensity, 2),
        'mean_intensity': round(mean_intensity, 2),
        'pixel_count': int(tumor_pixels)
    }


# ============= PREDICTION & GRADCAM (YOUR EXISTING LOGIC) =============

def run_prediction_pipeline(
    img_path: Path,
    grounded: bool = False,
    output_dir: Path = None,
    cam_source: str = None,
    consensus_mode: str = None,
    debug: bool = False,
):
    """
    Run complete prediction pipeline:
    1. Motion detection (if available)
    2. Ensemble prediction
    3. GradCAM (with selectable source)
    4. Explanation (with optional facts-grounded JSON output)
    5. Debug artifacts (if debug=True)

    Args:
        img_path: Path to input image
        grounded: If True, use facts-grounded JSON explanation
        output_dir: Optional output directory for debug logging
        cam_source: 'resnet18', 'resnet50', 'consensus', or 'precision' (default: DEFAULT_CAM_SOURCE)
            - 'resnet18'/'resnet50': Single model GradCAM
            - 'consensus': Combines multiple models using AND/AVERAGE fusion
            - 'precision': Advanced fusion with adaptive Otsu thresholding + fallback
        consensus_mode: For consensus, 'and' or 'average' (default: DEFAULT_CONSENSUS_MODE)
        debug: If True, save detailed CAM debug artifacts (tensor preview, raw CAM,
               normalized CAM, overlay, thresholded mask, stats JSON)

    Returns dict with all results including:
        - explanation_text: Text explanation (always)
        - explanation_json: Parsed JSON dict (only if grounded + parse ok)
        - facts_context: Compact facts string (only if grounded)
        - model_info: Dict with model name, fallback status, etc.
        - cam_source: The CAM source used
        - consensus_mode: The consensus mode used (if consensus)
        - debug_artifacts: Dict with debug file paths (only if debug=True)
    """
    # Set defaults
    cam_source = cam_source or DEFAULT_CAM_SOURCE
    consensus_mode = consensus_mode or DEFAULT_CONSENSUS_MODE
    results = {
        'prediction': 'unknown',
        'confidence': 0.0,
        'probabilities': {},
        'gradcam_path': None,
        'explanation': '',
        'explanation_text': '',
        'explanation_json': None,
        'facts_context': None,
        'model_info': None,
        'motion_detected': False,
        'entropy': 0.0,
        'triage_level': 'unknown',
        # Backbone info for transparency
        'predict_backbone': PREDICT_BACKBONE,
        'explain_backbone': EXPLAIN_BACKBONE,
    }
    
    # Load image
    img_L_raw = Image.open(img_path).convert("L")
    
    # Motion detection
    img_for_model = img_L_raw
    if HAS_MOTION:
        try:
            is_motion, motion_score, img_L_corr = detect_and_correct_motion(img_L_raw)
            results['motion_detected'] = is_motion
            if is_motion:
                img_for_model = img_L_corr
                print(f"  Motion detected (score={motion_score:.3f}), using corrected image")
        except Exception as e:
            print(f"  Motion detection failed: {e}")
    
    # Preprocess
    x = preprocess(img_for_model).unsqueeze(0).to(DEVICE)
    
    # Ensemble prediction (YOUR EXISTING LOGIC)
    weights = torch.tensor([1.0, 1.0, 3.0], dtype=torch.float32, device=DEVICE)
    weights = weights / weights.sum()
    
    with torch.inference_mode():
        logits_list = []
        for m, T_model in [(model_mri, T_mri), (model_mix, T_mix), (model_maxwell, T_max)]:
            if m is None:
                continue
            logits = m(x)
            probs_model = torch.softmax(logits / T_model, dim=1)
            logits_list.append(probs_model)
        
        if len(logits_list) == 0:
            return results
        
        all_probs = torch.stack(logits_list, dim=0)
        w = weights[:len(logits_list)].view(-1, 1, 1)
        w = w / w.sum()
        ensemble_probs = (all_probs * w).sum(dim=0)[0]
    
    probs = ensemble_probs.cpu().numpy()
    pred_idx = int(probs.argmax())
    pred_name = CLASS_NAMES[pred_idx]
    conf = float(probs[pred_idx])
    
    results['prediction'] = pred_name
    results['confidence'] = conf
    results['probabilities'] = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

    # Non-diagnostic input detection
    if pred_name == "invalid":
        results['is_non_diagnostic'] = True
        results['non_diagnostic_message'] = "Non-diagnostic input detected: scan quality issue"

    # Conformal prediction
    if HAS_CONFORMAL and pred_name != "invalid":
        try:
            import numpy as _np
            real_probs = probs[:4]
            if conformal_predictor.posthoc_temperature is not None:
                # Re-derive logits from the ensemble probs for post-hoc scaling
                # Use log(probs) as pseudo-logits and apply posthoc temperature
                eps = 1e-12
                pseudo_logits = _np.log(real_probs + eps)
                real_probs = conformal_predictor.apply_posthoc_temperature(pseudo_logits)
            else:
                prob_sum = real_probs.sum()
                if prob_sum > 0:
                    real_probs = real_probs / prob_sum
            conf_result = conformal_predictor.predict(real_probs)
            results['conformal'] = conf_result.to_dict()
        except Exception as e:
            print(f"  Conformal prediction failed: {e}")

    print(f"  Prediction: {pred_name} ({conf:.2%})")
    
    # Uncertainty
    if HAS_UNCERTAINTY:
        try:
            probs_tensor = ensemble_probs.unsqueeze(0)
            entropy = float(predictive_entropy(probs_tensor))
            results['entropy'] = entropy
        except Exception as e:
            print(f"  Uncertainty calculation failed: {e}")

    # Enhanced uncertainty with reliability badges
    if HAS_UNCERTAINTY_ENHANCED:
        try:
            # Compute reliability badge based on confidence and entropy
            reliability = get_reliability_badge(conf, results.get('entropy', 0.0))
            results['reliability'] = {
                'badge': reliability['badge'],
                'color': reliability['color'],
                'label': reliability['label'],
                'is_inconclusive': reliability['is_inconclusive'],
                'guidance': reliability['guidance']
            }

            # Add warning if inconclusive
            if reliability['is_inconclusive']:
                print(f"  [WARNING] Prediction is INCONCLUSIVE - needs specialist review")
                results['needs_review'] = True
            else:
                results['needs_review'] = False

            print(f"  Reliability: {reliability['label']} (confidence={conf:.2f}, entropy={results.get('entropy', 0):.3f})")
        except Exception as e:
            print(f"  Reliability badge calculation failed: {e}")
            results['reliability'] = {
                'badge': 'unknown',
                'color': '#868e96',
                'label': 'Unknown',
                'is_inconclusive': False,
                'guidance': None
            }
            results['needs_review'] = False
    
    # GradCAM with selectable source
    # Store which CAM source was used
    results['cam_source'] = cam_source
    results['consensus_mode'] = consensus_mode if cam_source == 'consensus' else None

    if HAS_GRADCAM:
        try:
            stem = img_path.stem.replace(" ", "_")
            if output_dir is None:
                output_dir = Path(app.config['OUTPUT_FOLDER']) / stem
            output_dir.mkdir(exist_ok=True)

            grayscale_cam = None
            individual_cams = {}

            print(f"  Generating GradCAM (source={cam_source})")

            if cam_source == 'consensus':
                # Use consensus GradCAM from multiple models
                try:
                    consensus_cam = ConsensusGradCAM(device=str(DEVICE))
                    consensus_result = consensus_cam.generate_consensus_cam(
                        img_path, mode=consensus_mode, debug=False
                    )

                    # Check for consensus CAM generation status
                    consensus_status = consensus_result.get('consensus_cam_status', 'ok')
                    if consensus_status == 'failed':
                        # All models failed - fall back to single model
                        print(f"    Consensus CAM failed completely, falling back to default")
                        failed_models = consensus_result.get('failed_models', [])
                        if failed_models:
                            print(f"    Failed models: {failed_models}")
                        # Store failure info in results
                        results['consensus_cam_status'] = 'failed'
                        results['consensus_failed_models'] = failed_models
                        cam_source = DEFAULT_CAM_SOURCE
                    else:
                        grayscale_cam = consensus_result['heatmap']
                        individual_cams = consensus_result['individual_heatmaps']

                        # Store cam_status information
                        results['consensus_cam_status'] = consensus_status
                        if consensus_result.get('individual_cam_status'):
                            results['individual_cam_status'] = consensus_result['individual_cam_status']
                        if consensus_result.get('failed_models'):
                            results['consensus_failed_models'] = consensus_result['failed_models']
                            print(f"    Warning: Some models failed: {consensus_result['failed_models']}")

                        # Save individual CAMs
                        img_resized = img_for_model.resize((IMG_SIZE, IMG_SIZE))
                        base_rgb01 = pil_to_rgb01(img_resized)

                        for bb, hmap in individual_cams.items():
                            # Resize individual heatmap to match image
                            from skimage.transform import resize as sk_resize
                            hmap_resized = sk_resize(hmap, (IMG_SIZE, IMG_SIZE), order=1)
                            overlay_ind = show_cam_on_image(base_rgb01, hmap_resized, use_rgb=True)
                            ind_path = output_dir / f"{stem}_gradcam_{bb}.png"
                            Image.fromarray(overlay_ind).save(ind_path)
                            results[f'gradcam_path_{bb}'] = f"/static/outputs/{stem}/{stem}_gradcam_{bb}.png"

                        print(f"    Consensus ({consensus_mode}): combined {len(individual_cams)} models")

                except Exception as e:
                    print(f"    Consensus failed, falling back to default: {e}")
                    results['consensus_cam_error'] = str(e)
                    cam_source = DEFAULT_CAM_SOURCE

            elif cam_source == 'precision' and HAS_PRECISION_FUSION:
                # Use precision CAM fusion (consensus + adaptive thresholding)
                try:
                    precision_fusion = PrecisionCAMFusion(device=str(DEVICE))
                    fusion_result = precision_fusion.generate_mask(img_path)

                    if fusion_result.fusion_method != 'failed':
                        grayscale_cam = fusion_result.heatmap
                        individual_cams = fusion_result.individual_heatmaps

                        # Store fusion info in results
                        results['precision_fusion'] = {
                            'fusion_method': fusion_result.fusion_method,
                            'threshold_method': fusion_result.threshold_method,
                            'threshold_used': fusion_result.threshold_used,
                            'coverage_percent': fusion_result.coverage_percent,
                            'peakiness': fusion_result.peakiness,
                            'used_fallback': fusion_result.used_fallback,
                            'fallback_reason': fusion_result.fallback_reason,
                        }
                        results['precision_mask'] = fusion_result.mask

                        # Save individual CAMs
                        img_resized = img_for_model.resize((IMG_SIZE, IMG_SIZE))
                        base_rgb01 = pil_to_rgb01(img_resized)

                        for bb, hmap in individual_cams.items():
                            from skimage.transform import resize as sk_resize
                            hmap_resized = sk_resize(hmap, (IMG_SIZE, IMG_SIZE), order=1)
                            overlay_ind = show_cam_on_image(base_rgb01, hmap_resized, use_rgb=True)
                            ind_path = output_dir / f"{stem}_gradcam_{bb}.png"
                            Image.fromarray(overlay_ind).save(ind_path)
                            results[f'gradcam_path_{bb}'] = f"/static/outputs/{stem}/{stem}_gradcam_{bb}.png"

                        print(f"    Precision fusion: {fusion_result.fusion_method}, "
                              f"threshold={fusion_result.threshold_used:.3f} ({fusion_result.threshold_method})")
                        if fusion_result.used_fallback:
                            print(f"    → Fallback used: {fusion_result.fallback_reason}")
                    else:
                        print(f"    Precision fusion failed, falling back to default")
                        results['precision_fusion_error'] = fusion_result.fallback_reason
                        cam_source = DEFAULT_CAM_SOURCE

                except Exception as e:
                    print(f"    Precision fusion failed, falling back to default: {e}")
                    results['precision_fusion_error'] = str(e)
                    cam_source = DEFAULT_CAM_SOURCE

            if cam_source in ('resnet18', 'resnet50') and grayscale_cam is None:
                # Use single model GradCAM - prefer explainer checkpoint
                explainer_model_used = cam_source
                ckpt_path = CAM_CHECKPOINTS.get(cam_source)
                if ckpt_path and ckpt_path.exists():
                    cam_model, _, _ = load_model(ckpt_path, num_classes=4, device=str(DEVICE))
                elif CKPT_EXPLAINER.exists():
                    # Fallback to configured EXPLAIN_BACKBONE checkpoint
                    cam_model, _, _ = load_model(CKPT_EXPLAINER, num_classes=4, device=str(DEVICE))
                    explainer_model_used = EXPLAIN_BACKBONE
                    print(f"    Checkpoint for {cam_source} not found, using EXPLAIN_BACKBONE={EXPLAIN_BACKBONE}")
                else:
                    # Final fallback to prediction model
                    cam_model = model_maxwell
                    explainer_model_used = PREDICT_BACKBONE
                    print(f"    No explainer checkpoint found, using prediction model")

                if cam_model is not None:
                    # Enable gradients
                    for p in cam_model.parameters():
                        p.requires_grad_(True)

                    x_for_cam = x.detach().clone().requires_grad_(True)

                    # Get target layer using configurable CAM_TARGET_LAYER
                    target_layer, target_layer_name = get_cam_target_layer(
                        cam_model,
                        backbone=explainer_model_used,
                        use_block=True,
                    )
                    target_layers = [target_layer]
                    targets = [ClassifierOutputTarget(pred_idx)]

                    with GradCAM(model=cam_model, target_layers=target_layers) as cam:
                        grayscale_cam = cam(input_tensor=x_for_cam, targets=targets)[0]

                    # Store layer info in results
                    cam_layer_info = get_cam_layer_info(cam_model, target_layer_name)
                    results['explainer_model_used'] = explainer_model_used
                    results['cam_target_layer'] = target_layer_name
                    results['cam_layer_info'] = cam_layer_info
                    print(f"    Generated from {explainer_model_used}, layer={target_layer_name}")

            # Create and save overlay if we have a CAM
            if grayscale_cam is not None:
                img_resized = img_for_model.resize((IMG_SIZE, IMG_SIZE))
                base_rgb01 = pil_to_rgb01(img_resized)

                # Ensure grayscale_cam matches base_rgb01 size
                if grayscale_cam.shape[0] != IMG_SIZE or grayscale_cam.shape[1] != IMG_SIZE:
                    from scipy.ndimage import zoom as scipy_zoom
                    zoom_h = IMG_SIZE / grayscale_cam.shape[0]
                    zoom_w = IMG_SIZE / grayscale_cam.shape[1]
                    grayscale_cam = scipy_zoom(grayscale_cam, (zoom_h, zoom_w), order=1)
                    print(f"    Resized CAM to {grayscale_cam.shape}")

                overlay = show_cam_on_image(base_rgb01, grayscale_cam, use_rgb=True)

                # Save main GradCAM
                gradcam_suffix = f"_{cam_source}" if cam_source != 'resnet18' else ""
                if cam_source == 'consensus':
                    gradcam_suffix = f"_consensus_{consensus_mode}"
                gradcam_path = output_dir / f"{stem}_gradcam{gradcam_suffix}.png"
                Image.fromarray(overlay).save(gradcam_path)
                results['gradcam_path'] = f"/static/outputs/{stem}/{stem}_gradcam{gradcam_suffix}.png"

                # Store the raw GradCAM heatmap for 3D reconstruction
                results['gradcam_heatmap'] = grayscale_cam  # numpy array (H, W) values 0-1

                # === CAM QUALITY GATE ===
                # Evaluate quality gate to determine if CAM localization is reliable
                if HAS_CAM_QUALITY_GATE:
                    try:
                        quality_gate_result = evaluate_quality_gate(
                            cam=grayscale_cam,
                            confidence=conf,
                            threshold=0.3,
                        )
                        results['cam_quality_gate'] = quality_gate_result.to_dict()
                        results['localization_reliable'] = quality_gate_result.localization_reliable

                        if quality_gate_result.passed:
                            print(f"  CAM Quality Gate: PASSED ({quality_gate_result.classification})")
                        else:
                            print(f"  CAM Quality Gate: FAILED - {quality_gate_result.classification}")
                            for reason in quality_gate_result.reasons:
                                print(f"    - {reason}")
                            # Mark as low localization reliability
                            results['localization_reliable'] = False
                    except Exception as qg_e:
                        print(f"  Warning: Quality gate evaluation failed: {qg_e}")
                        results['localization_reliable'] = True  # Assume reliable on error
                else:
                    results['localization_reliable'] = True  # No gate = assume reliable

                # Extract detailed tumor metrics from GradCAM
                # Only extract if localization is reliable (quality gate passed)
                tumor_metrics = None
                if results.get('localization_reliable', True):
                    tumor_metrics = extract_tumor_metrics_from_gradcam(grayscale_cam, threshold=0.4)
                    if tumor_metrics:
                        results['tumor_metrics'] = tumor_metrics
                        print(f"  Tumor detected: {tumor_metrics['size_category']} in {tumor_metrics['location']}")
                        print(f"    Coverage: {tumor_metrics['coverage_percent']}%, Est. volume: {tumor_metrics['estimated_volume_cm3']} cm³")
                        print(f"    Dimensions: {tumor_metrics['width_mm']}x{tumor_metrics['height_mm']}x{tumor_metrics['depth_mm']} mm")
                else:
                    print(f"  Tumor metrics: SKIPPED (localization unreliable)")
                    results['tumor_metrics'] = None

                print(f"  GradCAM saved ({cam_source})")

                # Save debug artifacts if debug mode is enabled
                if debug:
                    try:
                        debug_dir = output_dir / "cam_debug"
                        debug_result = save_cam_debug(
                            output_dir=debug_dir,
                            raw_cam=grayscale_cam,
                            mri_image=np.array(img_resized),
                            preprocessed_tensor=x.detach().cpu().numpy(),
                            threshold=0.5,
                            colormap="jet",
                            prefix=stem,
                        )
                        results['debug_artifacts'] = {
                            'dir': str(debug_dir),
                            'preprocessed_preview': f"/static/outputs/{stem}/cam_debug/{stem}_preprocessed_tensor.png",
                            'raw_cam_npy': f"/static/outputs/{stem}/cam_debug/{stem}_raw_cam.npy",
                            'normalized_cam_png': f"/static/outputs/{stem}/cam_debug/{stem}_normalized_cam.png",
                            'overlay_png': f"/static/outputs/{stem}/cam_debug/{stem}_overlay.png",
                            'thresholded_mask_png': f"/static/outputs/{stem}/cam_debug/{stem}_thresholded_mask.png",
                            'stats_json': f"/static/outputs/{stem}/cam_debug/{stem}_stats.json",
                            'stats': debug_result.stats,
                        }
                        print(f"  Debug artifacts saved to {debug_dir}")
                    except Exception as debug_e:
                        print(f"  Warning: Failed to save debug artifacts: {debug_e}")
                        results['debug_artifacts'] = {'error': str(debug_e)}
            else:
                print(f"  GradCAM: no heatmap generated")

        except Exception as e:
            print(f"  GradCAM failed: {e}")
            import traceback
            traceback.print_exc()

    # Explanation - use facts-grounded LLM explanation when available
    raw_tumor_metrics = results.get('tumor_metrics', {})
    explanation_text = None
    explanation_json = None
    facts_context = None
    model_info = None

    # Build CaseFacts for grounded explanation
    case_facts = None
    if HAS_CASE_FACTS:
        try:
            case_facts = CaseFacts(
                predicted_class=pred_name,
                confidence=conf,
                # 2D metrics from GradCAM extraction
                area_px=raw_tumor_metrics.get('pixel_count', 0),
                area_ratio=raw_tumor_metrics.get('coverage_percent', 0) / 100.0 if raw_tumor_metrics.get('coverage_percent') else 0.0,
                centroid_2d=raw_tumor_metrics.get('centroid'),
                # Dimensions from GradCAM (convert to tuple if available)
                dimensions_mm=(
                    raw_tumor_metrics.get('width_mm', 0),
                    raw_tumor_metrics.get('height_mm', 0),
                    raw_tumor_metrics.get('depth_mm', 0)
                ) if raw_tumor_metrics.get('width_mm') else None,
                volume_mm3=raw_tumor_metrics.get('estimated_volume_cm3', 0) * 1000 if raw_tumor_metrics.get('estimated_volume_cm3') else 0.0,
                tumor_percentage=raw_tumor_metrics.get('coverage_percent', 0),
                # Quality flags
                motion_detected=results.get('motion_detected', False),
                noise_detected=False,
                # Session info
                output_dir=str(output_dir) if output_dir else None,
                tumor_type=pred_name,
            )
            facts_context = build_explanation_context(case_facts)
        except Exception as e:
            print(f"  Warning: Failed to build CaseFacts: {e}")
            case_facts = None

    # Build tumor_metrics dict for explainer (same keys as Streamlit)
    tumor_metrics_for_explainer = {}
    if case_facts:
        tumor_metrics_for_explainer = {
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
        # Fallback to raw tumor_metrics
        tumor_metrics_for_explainer = {
            'tumor_percentage': raw_tumor_metrics.get('coverage_percent', 0),
            'volume_mm3': raw_tumor_metrics.get('estimated_volume_cm3', 0) * 1000 if raw_tumor_metrics.get('estimated_volume_cm3') else 0,
            'dimensions_mm': (
                raw_tumor_metrics.get('width_mm', 0),
                raw_tumor_metrics.get('height_mm', 0),
                raw_tumor_metrics.get('depth_mm', 0)
            ),
        }

    # Generate explanation using advanced explainer if available
    if HAS_ADVANCED_EXPLAINER and grounded:
        try:
            medical_explainer = get_medical_llm_explainer()
            if medical_explainer is not None:
                output_format = "json" if grounded else "text"
                explanation_raw = medical_explainer.generate_explanation(
                    predicted_class=pred_name,
                    confidence=conf,
                    tumor_metrics=tumor_metrics_for_explainer,
                    tumor_percentage=tumor_metrics_for_explainer.get('tumor_percentage', 0),
                    motion_detected=results.get('motion_detected', False),
                    noise_detected=False,
                    output_dir=str(output_dir) if output_dir else None,
                    output_format=output_format,
                )

                # Get model info
                model_info_raw = medical_explainer.get_model_info()
                model_info = {
                    'model_name': model_info_raw.get('actual_model', 'Unknown'),
                    'is_fallback': model_info_raw.get('is_fallback', False),
                    'output_format': output_format,
                    'grounded': grounded,
                }

                # Parse JSON if grounded mode
                if grounded and output_format == "json":
                    try:
                        import json
                        explanation_json = json.loads(explanation_raw)
                        # Extract text summary from JSON
                        explanation_text = explanation_json.get('summary', explanation_raw)
                    except (json.JSONDecodeError, TypeError):
                        explanation_text = explanation_raw
                        explanation_json = None
                else:
                    explanation_text = explanation_raw

                print(f"  Generated {'grounded JSON' if grounded else 'text'} explanation via {model_info['model_name']}")
            else:
                raise Exception("MedicalLLMExplainer not available")
        except Exception as e:
            print(f"  Advanced explainer failed: {e}, falling back to basic")
            explanation_text = generate_basic_explanation(pred_name, conf, raw_tumor_metrics)
            model_info = {'model_name': 'basic_template', 'is_fallback': True, 'output_format': 'text', 'grounded': False}
    else:
        # Use basic template explanation
        explanation_text = generate_basic_explanation(pred_name, conf, raw_tumor_metrics)
        model_info = {'model_name': 'basic_template', 'is_fallback': True, 'output_format': 'text', 'grounded': False}
        print(f"  Generated basic template explanation")

    # Store results
    results['explanation'] = explanation_text  # Backward compatibility
    results['explanation_text'] = explanation_text
    results['explanation_json'] = explanation_json
    results['facts_context'] = facts_context if grounded else None
    results['model_info'] = model_info
    
    # Triage
    if HAS_REPORTING:
        try:
            triage_inp = TriageInput(
                tumor_type=pred_name,
                prob=conf,
                entropy=results['entropy'],
                motion_flag=results['motion_detected'],
                source="AutoScanAI-flask"
            )
            triage_level = compute_triage_level(triage_inp)
            report = build_structured_report(triage_inp, triage_level)
            results['triage_level'] = triage_level
            results['report'] = report
        except Exception as e:
            print(f"  Triage calculation failed: {e}")
    
    return results

def generate_basic_explanation(pred_name, confidence, tumor_metrics=None):
    """Generate clean, well-structured medical explanation with tumor metrics."""

    # Extract metrics
    if tumor_metrics and tumor_metrics.get('detected'):
        location = tumor_metrics.get('location', 'unspecified region')
        hemisphere = tumor_metrics.get('hemisphere', 'unspecified')
        size_cat = tumor_metrics.get('size_category', 'lesion')
        width = tumor_metrics.get('width_mm', 0)
        height = tumor_metrics.get('height_mm', 0)
        depth = tumor_metrics.get('depth_mm', 0)
        volume_cm3 = tumor_metrics.get('estimated_volume_cm3', 0)
    else:
        location = "unspecified region"
        hemisphere = ""
        size_cat = "lesion"
        width = height = depth = volume_cm3 = 0

    # Confidence level text
    if confidence >= 0.90:
        conf_level = "High"
    elif confidence >= 0.75:
        conf_level = "Moderate-High"
    elif confidence >= 0.60:
        conf_level = "Moderate"
    else:
        conf_level = "Low"

    explanations = {
        'glioma': f"""# Glioma Detected

## Quick Summary

| Field | Value |
|-------|-------|
| **Diagnosis** | Diffuse Glioma |
| **Location** | {location} ({hemisphere}) |
| **Size** | {width:.0f} x {height:.0f} x {depth:.0f} mm |
| **Volume** | {volume_cm3:.1f} cm³ ({size_cat}) |
| **AI Confidence** | {confidence*100:.0f}% ({conf_level}) |

---

## What is a Glioma?

Gliomas are **primary brain tumors** that arise from glial cells (the supportive cells of the brain). They are **intra-axial**, meaning they grow within the brain tissue itself.

### Key Characteristics Identified:
- **Infiltrative borders** - tumor cells spread into surrounding brain
- **Located in brain parenchyma** - not attached to the skull or membranes
- **Signal abnormalities** suggesting altered tissue composition

---

## WHO 2021 Classification

Modern glioma classification is based on **molecular markers**, not just appearance:

| Type | Key Markers | Typical Grade |
|------|-------------|---------------|
| **Astrocytoma** | IDH-mutant, ATRX loss | 2, 3, or 4 |
| **Oligodendroglioma** | IDH-mutant, 1p/19q codeletion | 2 or 3 |
| **Glioblastoma** | IDH-wildtype | 4 (always) |

### Important Tests Needed:
1. **IDH1/IDH2** - Most important prognostic marker
2. **1p/19q codeletion** - Defines oligodendrogliomas
3. **MGMT methylation** - Predicts chemotherapy response
4. **ATRX** - Distinguishes astrocytomas

---

## Imaging Features

| Sequence | Expected Finding |
|----------|------------------|
| T1 | Hypointense (dark) |
| T1 + Contrast | Variable enhancement |
| T2/FLAIR | Hyperintense (bright) |
| DWI | May show restriction in high-grade |

---

## Clinical Implications

### Possible Symptoms Based on Location ({location}):
- Headaches, especially morning
- Seizures (common presenting symptom)
- Neurological deficits depending on location
- Cognitive or personality changes

### Treatment Options:
1. **Surgery** - Maximum safe resection
2. **Radiation** - For higher grade tumors
3. **Chemotherapy** - Temozolomide, PCV regimen

---

## Prognosis Factors

| Factor | Better | Worse |
|--------|--------|-------|
| IDH status | Mutant | Wild-type |
| Grade | Lower (2) | Higher (4) |
| Resection | Complete | Partial |
| Age | Younger | Older |
| KPS | Higher | Lower |""",

        'meningioma': f"""# Meningioma Detected

## Quick Summary

| Field | Value |
|-------|-------|
| **Diagnosis** | Meningioma |
| **Location** | {location} ({hemisphere}) |
| **Size** | {width:.0f} x {height:.0f} x {depth:.0f} mm |
| **Volume** | {volume_cm3:.1f} cm³ ({size_cat}) |
| **AI Confidence** | {confidence*100:.0f}% ({conf_level}) |

---

## What is a Meningioma?

Meningiomas are **the most common primary brain tumors** (~37% of all). They arise from the **meninges** (brain coverings), NOT from brain tissue itself.

### Key Characteristics Identified:
- **Extra-axial location** - outside the brain, attached to dura
- **Well-defined margins** - clear boundary with brain
- **Dural attachment** - broad base against skull/membranes

**Good News**: ~85% of meningiomas are **benign (WHO Grade 1)** with excellent prognosis!

---

## WHO 2021 Grading

| Grade | Frequency | Behavior | Recurrence |
|-------|-----------|----------|------------|
| **1** | 80-85% | Benign | 10% at 10 years |
| **2** | 10-15% | Atypical | 30-40% at 5 years |
| **3** | 1-3% | Malignant | 50-80% at 5 years |

---

## Classic Imaging Signs

| Sign | Description |
|------|-------------|
| **Dural tail** | Enhancement extending along dura |
| **CSF cleft** | Fluid between tumor and brain |
| **Homogeneous enhancement** | Uniform contrast uptake |
| **Calcification** | Common (~25%) |

---

## Management Options

| Size | Typical Approach |
|------|------------------|
| < 2 cm | Observation (watch & wait) |
| 2-3 cm | Consider treatment if symptomatic |
| > 3 cm | Usually requires treatment |

### Treatment Options:
1. **Observation** - Serial MRI monitoring
2. **Surgery** - Primary treatment for symptomatic tumors
3. **Radiation** - SRS for small tumors, fractionated for larger

---

## Prognosis

Most meningiomas have **excellent prognosis**:
- Complete surgical removal: >90% cure rate
- 10-year survival for Grade 1: >90%
- Many small tumors never require treatment""",

        'pituitary': f"""# Pituitary Tumor Detected

## Quick Summary

| Field | Value |
|-------|-------|
| **Diagnosis** | Pituitary Adenoma |
| **Size Classification** | {"Microadenoma (<10mm)" if max(width, height) < 10 else "Macroadenoma (≥10mm)"} |
| **Dimensions** | {width:.0f} x {height:.0f} x {depth:.0f} mm |
| **Volume** | {volume_cm3:.1f} cm³ |
| **AI Confidence** | {confidence*100:.0f}% ({conf_level}) |

---

## What is a Pituitary Adenoma?

Pituitary adenomas are **benign tumors** of the pituitary gland, accounting for 10-15% of brain tumors. They are classified by size and hormone production.

### Size Classification:
| Type | Size | Characteristics |
|------|------|-----------------|
| **Microadenoma** | < 10mm | Often incidental finding |
| **Macroadenoma** | ≥ 10mm | May cause mass effects |
| **Giant** | ≥ 40mm | Significant compression |

---

## Hormone-Producing Types

| Type | Frequency | Symptoms |
|------|-----------|----------|
| **Prolactinoma** | 40% | Galactorrhea, menstrual issues |
| **Non-functioning** | 30% | Mass effect only |
| **GH-secreting** | 15% | Acromegaly |
| **ACTH-secreting** | 10% | Cushing's disease |

---

## Key Concerns

### Visual Symptoms (if large):
- **Bitemporal hemianopia** - loss of peripheral vision
- Caused by compression of optic chiasm

### Hormonal Effects:
- Excess or deficiency of pituitary hormones
- Requires complete endocrine evaluation

---

## Recommended Workup

| Test | Purpose |
|------|---------|
| Prolactin | Rule out prolactinoma |
| IGF-1 | Screen for acromegaly |
| Cortisol | Cushing's evaluation |
| TSH/T4 | Thyroid function |
| Visual fields | Assess chiasm compression |

---

## Treatment Options

| Type | First-Line Treatment |
|------|---------------------|
| **Prolactinoma** | Medication (cabergoline) |
| **Other functioning** | Surgery |
| **Non-functioning** | Surgery if symptomatic |
| **Small, asymptomatic** | Observation |

### Prognosis:
- **Excellent** for most pituitary adenomas
- Prolactinomas: 85-90% respond to medication
- Surgical cure rates: >80% for microadenomas""",

        'notumor': f"""# No Tumor Detected

## Summary

| Field | Value |
|-------|-------|
| **Finding** | No tumor identified |
| **AI Confidence** | {confidence*100:.0f}% |

---

## What This Means

The AI analysis did **not detect** imaging features consistent with:
- Glioma (brain tumor)
- Meningioma (meningeal tumor)
- Pituitary adenoma

---

## Important Notes

### This is Generally Reassuring, However:

1. **AI has limitations** - small or subtle lesions may not be detected
2. **Single image analysis** - full MRI review recommended
3. **Clinical correlation needed** - symptoms should guide further workup

### If Symptoms Persist:
- Consult with a neurologist
- Consider contrast-enhanced MRI
- Follow-up imaging may be warranted

---

## When to Seek Further Evaluation

- Persistent headaches
- New neurological symptoms
- Vision changes
- Seizures
- Unexplained hormonal changes"""
    }

    explanation = explanations.get(pred_name, explanations['glioma'])

    # Add disclaimer
    disclaimer = """

---

## Important Disclaimer

> **This AI analysis is for research and educational purposes only.**
>
> - NOT a clinical diagnosis
> - Must be verified by a qualified radiologist
> - Should be correlated with clinical history
> - Treatment decisions require tissue diagnosis

*Report generated by AutoScanAI*"""

    return explanation + disclaimer


# ============= 3D RECONSTRUCTION (NEW - STEP BY STEP) =============

# Step 1: Import 3D reconstruction module (only if available)
try:
    from atlas_brain_3d import AtlasBrain3D
    import nibabel as nib
    from skimage.measure import marching_cubes
    from scipy.ndimage import gaussian_filter
    from src.config import DEFAULT_SLICE_THICKNESS, DEFAULT_PIXEL_SPACING
    HAS_3D = ENABLE_3D  # Only enable if feature flag is on
    if HAS_3D:
        reconstructor = AtlasBrain3D()
        if DEFAULT_SLICE_THICKNESS > 0:
            print(f"✓ 3D reconstruction enabled (fallback spacing: {DEFAULT_PIXEL_SPACING}mm, thickness: {DEFAULT_SLICE_THICKNESS}mm)")
        else:
            print("✓ 3D reconstruction enabled (requires valid spatial metadata)")
    else:
        reconstructor = None
        print("✗ 3D reconstruction disabled (AUTOSCANAI_ENABLE_3D=0)")
        if DEFAULT_SLICE_THICKNESS > 0:
            print(f"  → Fallback spacing configured: {DEFAULT_PIXEL_SPACING}mm, thickness: {DEFAULT_SLICE_THICKNESS}mm")
            print("  → Set AUTOSCANAI_ENABLE_3D=1 to enable")
except ImportError as e:
    HAS_3D = False
    reconstructor = None
    print(f"✗ 3D reconstruction not available: {e}")


def compute_3d_reliability_badge(
    status_3d: dict,
    tumor_mask_2d: np.ndarray = None,
    tumor_volume: np.ndarray = None,
    brain_volume: np.ndarray = None,
    confidence: float = None,
) -> dict:
    """
    Compute reliability badge for 3D reconstruction based on 6 factors:
    1. Confidence (prediction confidence)
    2. Spacing known (from input type)
    3. CAM quality (from GradCAM heatmap)
    4. Component fragmentation (from mask postprocess info)
    5. Tumor/brain ratio sanity
    6. Extrusion flag (2D projection detection)

    Returns dict with badge info for frontend display.
    """
    # Use centralized reliability module if available
    if HAS_RELIABILITY_MODULE:
        # Extract parameters from status_3d
        input_type = status_3d.get('input_type_used', '2D_jpg')
        is_2d = input_type == '2D_jpg'
        spacing_known = input_type == 'nifti_volume' and status_3d.get('patient_volume_used', False)
        extrusion_blocked = status_3d.get('projection_extrusion_blocked', False)

        # Build CAM status
        cam_status = None
        if tumor_mask_2d is not None:
            max_val = float(np.max(tumor_mask_2d))
            coverage = float(np.sum(tumor_mask_2d > 0.1)) / tumor_mask_2d.size if tumor_mask_2d.size > 0 else 0
            cam_status = {
                'has_cam': True,
                'max_activation': max_val,
                'coverage': coverage,
            }

        # Build spacing info
        spacing = {'known': spacing_known}

        # Build mask stats
        mask_info = status_3d.get('mask_postprocess', {})
        num_components = mask_info.get('components_found', 1)

        # Compute tumor ratio
        tumor_ratio = None
        if tumor_volume is not None and brain_volume is not None:
            tumor_voxels = np.sum(tumor_volume > 0.3)
            brain_voxels = np.sum(brain_volume > 0.1)
            if brain_voxels > 0:
                tumor_ratio = tumor_voxels / brain_voxels

        mask_stats = {
            'component_count': num_components,
            'tumor_ratio': tumor_ratio,
        }

        # Call centralized evaluation
        result = evaluate_3d_reliability(
            input_mode='2D' if is_2d else '3D',
            confidence=confidence,
            cam_status=cam_status,
            spacing=spacing,
            mask_stats=mask_stats,
            extrusion_blocked=extrusion_blocked,
        )

        return result.to_dict()

    # Fallback: original implementation
    factors = []
    bullet_reasons = []

    # 1. Spacing check
    input_type = status_3d.get('input_type_used', '2D_jpg')
    spacing_known = input_type == 'nifti_volume' and status_3d.get('patient_volume_used', False)

    if spacing_known:
        factors.append({'name': 'spacing', 'status': 'pass'})
        bullet_reasons.append('✓ Voxel spacing known')
    else:
        factors.append({'name': 'spacing', 'status': 'fail'})
        bullet_reasons.insert(0, '❌ Voxel spacing unknown (2D input)')

    # 2. CAM quality check
    if tumor_mask_2d is not None:
        max_val = float(np.max(tumor_mask_2d))
        coverage = float(np.sum(tumor_mask_2d > 0.1)) / tumor_mask_2d.size if tumor_mask_2d.size > 0 else 0

        if max_val < 0.15:
            factors.append({'name': 'cam_quality', 'status': 'fail'})
            bullet_reasons.insert(0, f'❌ Very weak CAM activation (max={max_val:.2f})')
        elif max_val < 0.3:
            factors.append({'name': 'cam_quality', 'status': 'warning'})
            bullet_reasons.append(f'⚠️ Weak CAM activation (max={max_val:.2f})')
        elif coverage < 0.01:
            factors.append({'name': 'cam_quality', 'status': 'warning'})
            bullet_reasons.append(f'⚠️ Low CAM coverage ({coverage:.1%})')
        else:
            factors.append({'name': 'cam_quality', 'status': 'pass'})
            bullet_reasons.append('✓ Good CAM activation')
    else:
        factors.append({'name': 'cam_quality', 'status': 'warning'})
        bullet_reasons.append('⚠️ No CAM data available')

    # 3. Fragmentation check
    mask_info = status_3d.get('mask_postprocess', {})
    num_components = mask_info.get('components_found', 1)

    if num_components == 0:
        factors.append({'name': 'fragmentation', 'status': 'fail'})
        bullet_reasons.insert(0, '❌ No tumor detected')
    elif num_components >= 10:
        factors.append({'name': 'fragmentation', 'status': 'fail'})
        bullet_reasons.insert(0, f'❌ Highly fragmented ({num_components} regions)')
    elif num_components >= 5:
        factors.append({'name': 'fragmentation', 'status': 'warning'})
        bullet_reasons.append(f'⚠️ Fragmented segmentation ({num_components} regions)')
    else:
        factors.append({'name': 'fragmentation', 'status': 'pass'})
        if num_components > 1:
            bullet_reasons.append(f'✓ {num_components} tumor regions')
        else:
            bullet_reasons.append('✓ Single cohesive tumor')

    # 4. Tumor/brain ratio sanity
    if tumor_volume is not None and brain_volume is not None:
        tumor_voxels = np.sum(tumor_volume > 0.3)
        brain_voxels = np.sum(brain_volume > 0.1)
        ratio = tumor_voxels / brain_voxels if brain_voxels > 0 else 0

        if ratio > 0.50:
            factors.append({'name': 'ratio_sanity', 'status': 'fail'})
            bullet_reasons.insert(0, f'❌ Tumor ratio critically high ({ratio:.0%})')
        elif ratio > 0.30:
            factors.append({'name': 'ratio_sanity', 'status': 'fail'})
            bullet_reasons.insert(0, f'❌ Tumor ratio too high ({ratio:.0%})')
        elif ratio > 0.15:
            factors.append({'name': 'ratio_sanity', 'status': 'warning'})
            bullet_reasons.append(f'⚠️ Elevated tumor ratio ({ratio:.0%})')
        else:
            factors.append({'name': 'ratio_sanity', 'status': 'pass'})
            bullet_reasons.append(f'✓ Tumor ratio reasonable ({ratio:.1%})')
    else:
        factors.append({'name': 'ratio_sanity', 'status': 'warning'})
        bullet_reasons.append('⚠️ Ratio check not performed')

    # 5. Extrusion check (2D projection detection)
    is_2d_projection = input_type == '2D_jpg'

    if is_2d_projection:
        factors.append({'name': 'extrusion', 'status': 'fail'})
        bullet_reasons.insert(0, '❌ 2D projection (synthetic extrusion)')
    else:
        factors.append({'name': 'extrusion', 'status': 'pass'})
        bullet_reasons.append('✓ Real 3D volume')

    # Count statuses
    pass_count = sum(1 for f in factors if f['status'] == 'pass')
    warning_count = sum(1 for f in factors if f['status'] == 'warning')
    fail_count = sum(1 for f in factors if f['status'] == 'fail')

    # Compute score (weighted)
    weights = {'spacing': 1.0, 'cam_quality': 1.5, 'fragmentation': 2.0, 'ratio_sanity': 1.5, 'extrusion': 2.5}
    total_weight = sum(weights.get(f['name'], 1.0) for f in factors)
    score_sum = sum(
        weights.get(f['name'], 1.0) * (1.0 if f['status'] == 'pass' else 0.5 if f['status'] == 'warning' else 0.0)
        for f in factors
    )
    score = score_sum / total_weight if total_weight > 0 else 0.0

    # Determine badge color and label
    if fail_count > 0 or score < 0.5:
        color = 'red'
        label = 'Low Confidence'
        css_color = '#dc3545'
    elif warning_count > 1 or score < 0.75:
        color = 'yellow'
        label = 'Review Recommended'
        css_color = '#ffc107'
    else:
        color = 'green'
        label = 'High Confidence'
        css_color = '#28a745'

    return {
        'color': color,
        'css_color': css_color,
        'label': label,
        'score': round(score, 2),
        'pass_count': pass_count,
        'warning_count': warning_count,
        'fail_count': fail_count,
        'bullet_reasons': bullet_reasons,
        'factors': factors,
    }


# Step 2: 3D reconstruction function (only runs if HAS_3D is True)
def run_3d_reconstruction(img_path: Path, output_dir: Path,
                          tumor_mask_2d=None, tumor_type='glioma',
                          slice_index=None):
    """
    Run 3D brain reconstruction.
    Returns dict with 3D results (brain mesh + tumor mesh) or None if not available.

    Args:
        img_path: Path to the MRI image
        output_dir: Output directory for results
        tumor_mask_2d: GradCAM heatmap array (H, W) with values 0-1
        tumor_type: Predicted tumor class ('glioma', 'meningioma', 'pituitary', 'notumor')
        slice_index: Optional[int] - If provided (e.g., from NIfTI center slice),
                     tumor will be placed at this Z-index instead of default center.
    """
    if not HAS_3D or reconstructor is None:
        return None

    try:
        print("  Creating 3D reconstruction...")
        print(f"    Tumor type: {tumor_type}")
        if tumor_mask_2d is not None:
            print(f"    Tumor mask shape: {tumor_mask_2d.shape}, max: {tumor_mask_2d.max():.2f}")

        results = reconstructor.reconstruct_3d_brain(
            image_path=str(img_path),
            output_dir=output_dir,
            atlas_size=128,
            tumor_mask_2d=tumor_mask_2d,
            tumor_type=tumor_type,
            gradcam_threshold=0.4,  # Lower threshold to capture more tumor region
            slice_index=slice_index  # Pass through slice index if provided
        )

        print("  Extracting brain and tumor meshes...")
        brain_nifti = results.get('nifti_path')
        tumor_nifti = results.get('tumor_path')

        brain_mesh, tumor_mesh = extract_brain_and_tumor_meshes(brain_nifti, tumor_nifti)

        if brain_mesh is None:
            print("  Failed to extract brain mesh")
            return None

        # Get 3d_status from reconstruction results
        status_3d = results.get('3d_status', {
            'mode': 'atlas-only',
            'mode_description': 'Brain structure from MNI152 population atlas (reference anatomy)',
            'input_type_used': '2D_jpg',
            'patient_volume_used': False,
            'brain_source': 'MNI152_T1_1mm_brain',
            'tumor_source': 'gradcam_2d_projection'
        })

        result = {
            'mesh': brain_mesh,  # Brain mesh (for backward compatibility)
            'brain_mesh': brain_mesh,
            'tumor_mesh': tumor_mesh,  # May be None if no tumor
            'has_tumor': tumor_mesh is not None,
            'overview_image': f"/static/outputs/{output_dir.name}/reconstruction_overview.png",
            'nifti_file': f"/static/outputs/{output_dir.name}/brain_3d_atlas.nii.gz",
            # 3D status information
            '3d_status': status_3d,
            'mode': status_3d.get('mode', 'atlas-only'),
            '3d_badge': {
                'label': 'Atlas Reference' if status_3d.get('mode') == 'atlas-only' else 'Patient-Specific',
                'color': '#6c757d' if status_3d.get('mode') == 'atlas-only' else '#28a745',
                'description': status_3d.get('mode_description', ''),
                'brain_source': status_3d.get('brain_source', 'unknown'),
                'tumor_source': status_3d.get('tumor_source', 'unknown')
            }
        }

        # Compute reliability badge based on 5 factors
        tumor_vol = results.get('tumor_volume')
        brain_vol = results.get('brain_volume')
        reliability_badge = compute_3d_reliability_badge(
            status_3d=status_3d,
            tumor_mask_2d=tumor_mask_2d,
            tumor_volume=tumor_vol,
            brain_volume=brain_vol,
        )
        result['reliability_badge'] = reliability_badge
        print(f"  ℹ Reliability: {reliability_badge['label']} ({reliability_badge['score']:.0%})")

        if tumor_mesh:
            print(f"  ✓ Brain mesh: {brain_mesh['vertex_count']} vertices")
            print(f"  ✓ Tumor mesh: {tumor_mesh['vertex_count']} vertices (will render in RED)")
        else:
            print(f"  ✓ Brain mesh: {brain_mesh['vertex_count']} vertices")
            print("  ℹ No tumor detected in 3D volume")
        print(f"  ℹ Mode: {status_3d.get('mode', 'unknown')}")

        return result

    except Exception as e:
        print(f"  3D reconstruction failed: {e}")
        import traceback
        traceback.print_exc()
        return None

# Step 3: Mesh extraction (only used if HAS_3D is True)
def extract_mesh_data(nifti_path, threshold_percentile=35, max_vertices=50000):
    """Extract mesh from NIfTI for web visualization."""
    try:
        img = nib.load(str(nifti_path))
        volume = img.get_fdata()
        volume = gaussian_filter(volume, sigma=2)

        non_zero = volume[volume > 0]
        if len(non_zero) == 0:
            return None

        threshold = np.percentile(non_zero, threshold_percentile)

        verts, faces, normals, values = marching_cubes(
            volume, level=threshold, spacing=(1.0, 1.0, 1.0), step_size=2
        )

        if len(verts) == 0:
            return None

        # Reduce for web
        step = max(1, len(verts) // max_vertices)
        verts = verts[::step]

        # Normalize
        center = verts.mean(axis=0)
        verts = verts - center
        max_dist = np.abs(verts).max()
        if max_dist > 0:
            verts = verts / max_dist

        return {
            'vertices': verts.tolist(),
            'faces': faces.tolist(),
            'vertex_count': len(verts),
            'face_count': len(faces)
        }
    except Exception as e:
        print(f"  Mesh extraction failed: {e}")
        return None


def extract_tumor_mesh(tumor_nifti_path, brain_center=None, brain_scale=1.0, threshold=0.3):
    """Extract tumor mesh from tumor volume NIfTI."""
    try:
        img = nib.load(str(tumor_nifti_path))
        volume = img.get_fdata()

        # Check if tumor exists
        if volume.max() < threshold:
            print("  No significant tumor volume found")
            return None

        # Light smoothing for tumor
        volume = gaussian_filter(volume, sigma=1)

        verts, faces, normals, values = marching_cubes(
            volume, level=threshold, spacing=(1.0, 1.0, 1.0), step_size=1
        )

        if len(verts) == 0:
            return None

        # Apply same normalization as brain for alignment
        if brain_center is not None:
            verts = verts - brain_center
            if brain_scale > 0:
                verts = verts / brain_scale
        else:
            center = verts.mean(axis=0)
            verts = verts - center
            max_dist = np.abs(verts).max()
            if max_dist > 0:
                verts = verts / max_dist

        return {
            'vertices': verts.tolist(),
            'faces': faces.tolist(),
            'vertex_count': len(verts),
            'face_count': len(faces)
        }
    except Exception as e:
        print(f"  Tumor mesh extraction failed: {e}")
        return None


def extract_brain_and_tumor_meshes(brain_nifti_path, tumor_nifti_path):
    """
    Extract detailed brain and tumor meshes with anatomical features preserved.

    Uses the MNI152 brain atlas to create a surface with visible gyri and sulci,
    providing a more anatomically realistic 3D visualization.
    """
    try:
        brain_dir = Path(brain_nifti_path).parent
        brain_mask_path = brain_dir / "brain_mask.nii.gz"

        # ALWAYS use the brain atlas for detailed anatomical surface
        # The brain_mask.nii.gz is too smooth and loses cortical detail
        print("    Loading MNI152 brain atlas for detailed surface...")
        brain_img = nib.load(str(brain_nifti_path))
        brain_volume = brain_img.get_fdata().astype(np.float32)

        # Normalize to 0-1
        if brain_volume.max() > 0:
            brain_volume = brain_volume / brain_volume.max()

        # Calculate statistics for threshold determination
        non_zero = brain_volume[brain_volume > 0.05]
        if len(non_zero) == 0:
            print("    No brain tissue detected!")
            return None, None

        # Use a threshold that captures the cortical surface with detail
        # Higher percentile = more detail but potentially noisier surface
        # We want to see gyri and sulci, so use ~20-30 percentile
        threshold = np.percentile(non_zero, 20)
        print(f"    Brain surface threshold: {threshold:.3f}")

        # Very light smoothing to preserve cortical detail
        # sigma=0.8 keeps gyri/sulci visible while reducing noise
        brain_volume_smooth = gaussian_filter(brain_volume, sigma=0.8)

        # Extract surface with fine step size for detail
        brain_verts, brain_faces, brain_normals, _ = marching_cubes(
            brain_volume_smooth,
            level=threshold,
            spacing=(1.0, 1.0, 1.0),
            step_size=1  # Fine step for detail
        )

        if len(brain_verts) == 0:
            print("    No brain surface extracted!")
            return None, None

        print(f"    Brain mesh: {len(brain_verts)} vertices, {len(brain_faces)} faces")

        # Compute normalization parameters from brain
        brain_center = brain_verts.mean(axis=0)
        brain_verts_centered = brain_verts - brain_center
        brain_scale = np.abs(brain_verts_centered).max()

        # Normalize brain
        if brain_scale > 0:
            brain_verts_normalized = brain_verts_centered / brain_scale
        else:
            brain_verts_normalized = brain_verts_centered

        # Keep more vertices for better detail (increase limit)
        max_brain_verts = 120000  # Increased from 80000 for more detail
        if len(brain_verts_normalized) > max_brain_verts:
            # Use random sampling instead of step to preserve detail
            indices = np.random.choice(len(brain_verts_normalized), max_brain_verts, replace=False)
            indices = np.sort(indices)
            brain_verts_reduced = brain_verts_normalized[indices]
            print(f"    Reduced to {len(brain_verts_reduced)} vertices for web display")
        else:
            brain_verts_reduced = brain_verts_normalized

        brain_mesh = {
            'vertices': brain_verts_reduced.tolist(),
            'faces': brain_faces.tolist(),
            'vertex_count': len(brain_verts_reduced),
            'face_count': len(brain_faces),
            'has_normals': True
        }

        # Now extract tumor with same normalization
        tumor_mesh = None
        if tumor_nifti_path and Path(tumor_nifti_path).exists():
            tumor_img = nib.load(str(tumor_nifti_path))
            tumor_volume = tumor_img.get_fdata()

            print(f"    Tumor volume range: {tumor_volume.min():.3f} - {tumor_volume.max():.3f}")

            # Use lower threshold to capture the full tumor extent
            tumor_threshold = 0.15  # Lower for better tumor visibility
            if tumor_volume.max() > tumor_threshold:
                # Very light smoothing for tumor to preserve shape
                tumor_volume = gaussian_filter(tumor_volume, sigma=0.5)

                try:
                    tumor_verts, tumor_faces, _, _ = marching_cubes(
                        tumor_volume,
                        level=tumor_threshold,
                        spacing=(1.0, 1.0, 1.0),
                        step_size=1
                    )

                    if len(tumor_verts) > 0:
                        # Apply same normalization as brain
                        tumor_verts_normalized = (tumor_verts - brain_center) / brain_scale

                        tumor_mesh = {
                            'vertices': tumor_verts_normalized.tolist(),
                            'faces': tumor_faces.tolist(),
                            'vertex_count': len(tumor_verts_normalized),
                            'face_count': len(tumor_faces)
                        }
                        print(f"    ✓ Tumor mesh: {len(tumor_verts)} vertices")
                    else:
                        print(f"    No tumor vertices found at threshold {tumor_threshold}")
                except Exception as e:
                    print(f"    Tumor marching cubes failed: {e}")
            else:
                print(f"    Tumor volume below threshold ({tumor_volume.max():.3f} < {tumor_threshold})")

        return brain_mesh, tumor_mesh

    except Exception as e:
        print(f"  Brain/tumor mesh extraction failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None

# ============= FILE TYPE DETECTION =============

def allowed_file(filename):
    """Check if file extension is allowed."""
    if '.' not in filename:
        return False
    ext = filename.rsplit('.', 1)[1].lower()
    # Special handling for .nii.gz (double extension)
    if filename.lower().endswith('.nii.gz'):
        return True
    return ext in ALLOWED_EXTENSIONS


def get_file_type(filename: str) -> str:
    """
    Determine the type of uploaded file.

    Returns:
        '2d' for images (png, jpg, jpeg)
        'nifti' for NIfTI volumes (.nii, .nii.gz)
        'dicom_zip' for zipped DICOM series (.zip)
        'dicom' for single DICOM files (.dcm)
        'unknown' for unrecognized formats
    """
    filename_lower = filename.lower()

    # Check for NIfTI (including .nii.gz)
    if filename_lower.endswith('.nii.gz') or filename_lower.endswith('.nii'):
        return 'nifti'

    # Check for DICOM zip
    if filename_lower.endswith('.zip'):
        return 'dicom_zip'

    # Check for single DICOM file
    if filename_lower.endswith('.dcm'):
        return 'dicom'

    # Check extension for 2D images
    if '.' in filename:
        ext = filename.rsplit('.', 1)[1].lower()
        if ext in ALLOWED_2D_EXTENSIONS:
            return '2d'

    return 'unknown'


def is_dicom_file(filepath: Path) -> bool:
    """
    Check if a file is a valid DICOM file by reading magic bytes.

    DICOM files have 'DICM' at byte offset 128.
    """
    try:
        with open(filepath, 'rb') as f:
            f.seek(128)
            magic = f.read(4)
            return magic == b'DICM'
    except Exception:
        return False


def validate_file_size(file) -> tuple:
    """
    Validate file size is within limits.

    Returns:
        (is_valid, error_message)
    """
    # Get file size by seeking to end
    file.seek(0, 2)  # Seek to end
    size_bytes = file.tell()
    file.seek(0)  # Reset to beginning

    size_mb = size_bytes / (1024 * 1024)

    if size_mb > MAX_FILE_SIZE_MB:
        return False, f"File too large: {size_mb:.1f}MB (max {MAX_FILE_SIZE_MB}MB)"

    return True, None


# ============= 3D PROCESSING PIPELINE =============

def run_3d_nifti_pipeline(nifti_path: Path, output_dir: Path) -> dict:
    """
    Process a NIfTI volume through the 3D pipeline.

    Args:
        nifti_path: Path to NIfTI file
        output_dir: Directory to save outputs

    Returns:
        Dictionary with processing results including affine, spacing, volume
    """
    import numpy as np

    results = {
        'prediction': 'unknown',
        'confidence': 0.0,
        'probabilities': {},
        'gradcam_path': None,
        'explanation': '',
        'motion_detected': False,
        'entropy': 0.0,
        'triage_level': 'unknown',
        'is_3d': True,
        'affine': None,
        'voxel_spacing': None,
        'tumor_volume_mm3': 0.0,
        'nifti_path': str(nifti_path)
    }

    try:
        # Import nibabel for NIfTI loading
        try:
            import nibabel as nib
        except ImportError:
            results['explanation'] = 'NIfTI support requires nibabel. Install with: pip install nibabel'
            print("[3D Pipeline] ERROR: nibabel not installed")
            return results

        # Load NIfTI
        print(f"[3D Pipeline] Loading NIfTI: {nifti_path}")
        img = nib.load(str(nifti_path))
        volume = img.get_fdata().astype(np.float32)
        affine = img.affine
        header = img.header

        # Get voxel spacing
        spacing = header.get_zooms()[:3] if hasattr(header, 'get_zooms') else (1.0, 1.0, 1.0)

        results['affine'] = affine.tolist()
        results['voxel_spacing'] = list(spacing)

        print(f"[3D Pipeline] Volume shape: {volume.shape}, spacing: {spacing}")

        # Extract center slice for 2D classification
        center_idx = volume.shape[2] // 2
        center_slice = volume[:, :, center_idx]

        # Normalize slice
        if center_slice.max() > center_slice.min():
            center_slice = (center_slice - center_slice.min()) / (center_slice.max() - center_slice.min())
        center_slice = (center_slice * 255).astype(np.uint8)

        # Save center slice for 2D pipeline
        center_slice_path = output_dir / "center_slice.png"
        from PIL import Image
        Image.fromarray(center_slice).save(center_slice_path)

        # Run 2D prediction on center slice
        pred_results = run_prediction_pipeline(center_slice_path)
        results.update({
            'prediction': pred_results['prediction'],
            'confidence': pred_results['confidence'],
            'probabilities': pred_results['probabilities'],
            'gradcam_path': pred_results.get('gradcam_path'),
            'explanation': pred_results.get('explanation', ''),
            'entropy': pred_results.get('entropy', 0.0),
            'triage_level': pred_results.get('triage_level', 'unknown')
        })

        # Calculate tumor volume if gradcam available
        if pred_results.get('gradcam_heatmap') is not None:
            heatmap = pred_results['gradcam_heatmap']
            # Threshold heatmap to get tumor mask
            tumor_mask_2d = (heatmap > 0.4).astype(np.float32)

            # Estimate 3D volume from 2D mask (rough estimation)
            # Count pixels and scale by voxel volume
            pixel_area = tumor_mask_2d.sum()
            # Scale to original slice dimensions
            scale_factor = (volume.shape[0] / heatmap.shape[0]) * (volume.shape[1] / heatmap.shape[1])
            tumor_voxels_estimate = pixel_area * scale_factor * volume.shape[2] * 0.5  # rough 3D estimate

            # Calculate volume in mm^3
            voxel_volume_mm3 = float(spacing[0] * spacing[1] * spacing[2])
            tumor_volume_mm3 = tumor_voxels_estimate * voxel_volume_mm3

            results['tumor_volume_mm3'] = float(tumor_volume_mm3)
            print(f"[3D Pipeline] Estimated tumor volume: {tumor_volume_mm3:.2f} mm³")

        # Save NIfTI to output directory
        output_nifti_path = output_dir / f"{nifti_path.stem}_processed.nii.gz"
        nib.save(img, str(output_nifti_path))
        results['nifti_path'] = str(output_nifti_path)

        # Generate PATIENT-SPECIFIC brain mesh from the actual volume
        print(f"[3D Pipeline] Generating patient-specific brain mesh...")
        try:
            brain_mesh = extract_patient_brain_mesh(volume, spacing)
            if brain_mesh:
                results['brain_mesh'] = brain_mesh
                results['has_3d'] = True
                print(f"[3D Pipeline] ✓ Patient-specific mesh: {brain_mesh['vertex_count']} vertices")
        except Exception as mesh_err:
            print(f"[3D Pipeline] Mesh extraction warning: {mesh_err}")

        # Generate 3d_status.json for NIfTI input
        import json
        from datetime import datetime, timezone

        status_3d = {
            'mode': 'patient-specific',
            'mode_description': 'Brain structure derived from patient volumetric data',
            'input_type_used': 'nifti_volume',
            'patient_volume_used': True,
            'tumor_type': results.get('prediction', 'unknown'),
            'has_tumor': results.get('prediction', 'notumor') != 'notumor',
            'steps': [
                "1. Load patient NIfTI volume",
                "2. Extract center slice for classification",
                "3. Run tumor classification on 2D slice",
                "4. Create brain mask from patient volume",
                "5. Apply marching cubes for patient-specific mesh"
            ],
            'artifacts': {
                'processed_volume': f"{nifti_path.stem}_processed.nii.gz",
                'center_slice': 'center_slice.png'
            },
            'warnings': [],
            'brain_source': 'patient_volume',
            'tumor_source': 'gradcam_2d_estimation',
            'voxel_spacing_mm': list(spacing),
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'commit_hint': 'nifti_patient_specific_v1'
        }

        results['3d_status'] = status_3d
        results['mode'] = 'patient-specific'
        results['3d_badge'] = {
            'label': 'Patient-Specific',
            'color': '#28a745',
            'description': 'Brain mesh derived from patient volume',
            'brain_source': 'patient_volume',
            'tumor_source': 'gradcam_2d_estimation'
        }

        # Save 3d_status.json
        status_path = output_dir / "3d_status.json"
        with open(status_path, 'w') as f:
            json.dump(status_3d, f, indent=2)
        print(f"[3D Pipeline] ✓ Saved: {status_path}")

        print(f"[3D Pipeline] Processing complete (patient-specific mode)")

    except Exception as e:
        import traceback
        print(f"[3D Pipeline] ERROR: {e}")
        traceback.print_exc()
        results['explanation'] = f"3D processing failed: {str(e)}"

    return results


def extract_patient_brain_mesh(volume: np.ndarray, spacing: tuple, max_vertices: int = 50000) -> dict:
    """
    Extract patient-specific brain mesh from volumetric data.

    Args:
        volume: 3D numpy array of patient brain volume
        spacing: Voxel spacing in mm (x, y, z)
        max_vertices: Maximum vertices for web visualization

    Returns:
        Dictionary with vertices, faces, and metadata or None
    """
    from skimage.measure import marching_cubes
    from scipy.ndimage import gaussian_filter

    try:
        # Normalize volume
        vol = volume.astype(np.float32)
        if vol.max() > vol.min():
            vol = (vol - vol.min()) / (vol.max() - vol.min())

        # Light smoothing
        vol = gaussian_filter(vol, sigma=1)

        # Find brain threshold (Otsu-like)
        non_zero = vol[vol > 0.05]
        if len(non_zero) < 100:
            return None

        threshold = np.percentile(non_zero, 30)

        # Marching cubes
        verts, faces, normals, values = marching_cubes(
            vol, level=threshold, spacing=spacing, step_size=2
        )

        if len(verts) == 0:
            return None

        # Decimate if needed
        step = max(1, len(verts) // max_vertices)
        verts = verts[::step]

        # Center and normalize
        center = verts.mean(axis=0)
        verts = verts - center
        max_dist = np.abs(verts).max()
        if max_dist > 0:
            verts = verts / max_dist

        return {
            'vertices': verts.tolist(),
            'faces': faces.tolist(),
            'vertex_count': len(verts),
            'face_count': len(faces),
            'is_patient_specific': True,
            'spacing_mm': list(spacing)
        }

    except Exception as e:
        print(f"[Patient Mesh] Error: {e}")
        return None


def extract_and_process_dicom_zip(zip_path: Path, output_dir: Path) -> dict:
    """
    Extract DICOM series from zip and process as 3D volume.

    Args:
        zip_path: Path to zip file containing DICOM series
        output_dir: Directory to extract and save outputs

    Returns:
        Dictionary with processing results
    """
    import zipfile
    import tempfile
    import shutil

    results = {
        'prediction': 'unknown',
        'confidence': 0.0,
        'probabilities': {},
        'gradcam_path': None,
        'explanation': '',
        'is_3d': True,
        'affine': None,
        'voxel_spacing': None,
        'tumor_volume_mm3': 0.0
    }

    extract_dir = None
    try:
        # Extract zip to temp directory
        extract_dir = tempfile.mkdtemp(prefix="dicom_")
        print(f"[DICOM] Extracting {zip_path} to {extract_dir}")

        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(extract_dir)

        # Find DICOM files
        dicom_files = []
        for root, dirs, files in os.walk(extract_dir):
            for f in files:
                if f.lower().endswith('.dcm') or not '.' in f:
                    dicom_files.append(os.path.join(root, f))

        if not dicom_files:
            results['explanation'] = 'No DICOM files found in zip archive'
            print("[DICOM] ERROR: No DICOM files found")
            return results

        print(f"[DICOM] Found {len(dicom_files)} potential DICOM files")

        # Try to load DICOM series using multi_slice_loader
        try:
            import sys
            sys.path.insert(0, str(Path(__file__).parent / "src"))
            from multi_slice_loader import load_dicom_series
            import nibabel as nib
            import numpy as np

            # Find the directory with most DICOM files
            dicom_dir = Path(extract_dir)
            if not list(dicom_dir.glob('*.dcm')):
                # Look in subdirectories
                for subdir in dicom_dir.iterdir():
                    if subdir.is_dir() and list(subdir.glob('*.dcm')):
                        dicom_dir = subdir
                        break

            volume, metadata = load_dicom_series(dicom_dir)

            # Create NIfTI from DICOM
            spacing = metadata.get('spacing', (1.0, 1.0, 1.0))
            affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])

            # Save as NIfTI
            nifti_path = output_dir / "dicom_volume.nii.gz"
            nifti_img = nib.Nifti1Image(volume, affine)
            nib.save(nifti_img, str(nifti_path))

            print(f"[DICOM] Converted to NIfTI: {nifti_path}")

            # Process using NIfTI pipeline
            results = run_3d_nifti_pipeline(nifti_path, output_dir)
            results['modality'] = metadata.get('modality', 'unknown')

        except ImportError as e:
            results['explanation'] = f'DICOM loading requires pydicom. Install with: pip install pydicom. Error: {e}'
            print(f"[DICOM] Import error: {e}")

    except zipfile.BadZipFile:
        results['explanation'] = 'Invalid zip file'
        print("[DICOM] ERROR: Bad zip file")
    except Exception as e:
        import traceback
        print(f"[DICOM] ERROR: {e}")
        traceback.print_exc()
        results['explanation'] = f"DICOM processing failed: {str(e)}"
    finally:
        # Cleanup temp directory
        if extract_dir and os.path.exists(extract_dir):
            shutil.rmtree(extract_dir, ignore_errors=True)

    return results


def process_single_dicom(dicom_path: Path, output_dir: Path) -> dict:
    """
    Process a single DICOM file (.dcm) as a 2D slice.

    For single DICOM files, we extract the image and process it like a 2D image.
    For 3D volume support, use a DICOM series (folder or ZIP).

    Args:
        dicom_path: Path to single DICOM file
        output_dir: Directory to save outputs

    Returns:
        Dictionary with processing results
    """
    results = {
        'prediction': 'unknown',
        'confidence': 0.0,
        'probabilities': {},
        'gradcam_path': None,
        'explanation': '',
        'is_3d': False,
        'dicom_metadata': {},
    }

    try:
        import pydicom
        from PIL import Image
        import numpy as np

        print(f"[DICOM] Processing single DICOM file: {dicom_path}")

        # Load DICOM file
        ds = pydicom.dcmread(str(dicom_path))

        # Extract metadata
        dicom_meta = {
            'patient_id': str(getattr(ds, 'PatientID', 'unknown')),
            'modality': str(getattr(ds, 'Modality', 'unknown')),
            'study_description': str(getattr(ds, 'StudyDescription', '')),
            'series_description': str(getattr(ds, 'SeriesDescription', '')),
            'rows': int(getattr(ds, 'Rows', 0)),
            'columns': int(getattr(ds, 'Columns', 0)),
        }

        # Extract spatial metadata if available
        if hasattr(ds, 'PixelSpacing') and ds.PixelSpacing:
            dicom_meta['pixel_spacing'] = [float(x) for x in ds.PixelSpacing]
        if hasattr(ds, 'SliceThickness') and ds.SliceThickness:
            dicom_meta['slice_thickness'] = float(ds.SliceThickness)

        results['dicom_metadata'] = dicom_meta
        print(f"[DICOM] Metadata: {dicom_meta}")

        # Extract pixel data
        if not hasattr(ds, 'pixel_array'):
            results['explanation'] = 'DICOM file has no pixel data'
            return results

        pixel_array = ds.pixel_array

        # Handle window/level for better visualization
        if hasattr(ds, 'WindowCenter') and hasattr(ds, 'WindowWidth'):
            wc = float(ds.WindowCenter) if not isinstance(ds.WindowCenter, pydicom.multival.MultiValue) else float(ds.WindowCenter[0])
            ww = float(ds.WindowWidth) if not isinstance(ds.WindowWidth, pydicom.multival.MultiValue) else float(ds.WindowWidth[0])
            img_min = wc - ww / 2
            img_max = wc + ww / 2
            pixel_array = np.clip(pixel_array, img_min, img_max)

        # Normalize to 0-255
        if pixel_array.max() > pixel_array.min():
            pixel_array = ((pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min()) * 255).astype(np.uint8)
        else:
            pixel_array = np.zeros_like(pixel_array, dtype=np.uint8)

        # Convert to PIL Image
        if len(pixel_array.shape) == 2:
            img = Image.fromarray(pixel_array, mode='L')
        elif len(pixel_array.shape) == 3:
            # RGB or multi-frame - take first frame/channel
            if pixel_array.shape[2] <= 4:
                img = Image.fromarray(pixel_array[:, :, 0], mode='L')
            else:
                img = Image.fromarray(pixel_array[0], mode='L')
        else:
            results['explanation'] = f'Unexpected pixel array shape: {pixel_array.shape}'
            return results

        # Save as temporary PNG for processing
        temp_png = output_dir / "dicom_slice.png"
        img.save(temp_png)
        print(f"[DICOM] Saved as PNG: {temp_png} (size: {img.size})")

        # Process using standard 2D pipeline
        pipeline_results = predict_and_explain(
            temp_png,
            grounded=True,
            output_dir=output_dir,
            cam_source=DEFAULT_CAM_SOURCE,
        )

        # Merge results
        results.update(pipeline_results)
        results['dicom_metadata'] = dicom_meta
        results['source_format'] = 'dicom'
        results['modality'] = dicom_meta.get('modality', 'unknown')

        print(f"[DICOM] Processing complete: {results.get('prediction', 'unknown')}")

    except ImportError as e:
        results['explanation'] = f'DICOM processing requires pydicom. Install with: pip install pydicom. Error: {e}'
        print(f"[DICOM] Import error: {e}")
    except Exception as e:
        import traceback
        print(f"[DICOM] ERROR: {e}")
        traceback.print_exc()
        results['explanation'] = f"DICOM processing failed: {str(e)}"

    return results


def process_dicom_folder(folder_path: Path, output_dir: Path) -> dict:
    """
    Process a folder containing DICOM series as a 3D volume.

    Finds all DICOM files in the folder, loads them as a series,
    and processes as a 3D volume.

    Args:
        folder_path: Path to folder containing DICOM files
        output_dir: Directory to save outputs

    Returns:
        Dictionary with processing results
    """
    results = {
        'prediction': 'unknown',
        'confidence': 0.0,
        'probabilities': {},
        'gradcam_path': None,
        'explanation': '',
        'is_3d': True,
        'affine': None,
        'voxel_spacing': None,
        'tumor_volume_mm3': 0.0,
        'dicom_metadata': {},
    }

    try:
        from src.multi_slice_loader import load_dicom_series
        import nibabel as nib
        import numpy as np

        print(f"[DICOM] Processing DICOM folder: {folder_path}")

        # Find DICOM files
        dicom_files = list(folder_path.glob('*.dcm'))
        if not dicom_files:
            # Try without extension (some DICOM files have no extension)
            dicom_files = [f for f in folder_path.iterdir() if f.is_file() and is_dicom_file(f)]

        if not dicom_files:
            results['explanation'] = 'No DICOM files found in folder'
            print("[DICOM] ERROR: No DICOM files found")
            return results

        print(f"[DICOM] Found {len(dicom_files)} DICOM files")

        # Load DICOM series
        volume, metadata = load_dicom_series(folder_path)

        # Store metadata
        results['dicom_metadata'] = {
            'patient_id': metadata.get('patient_id', 'unknown'),
            'modality': metadata.get('modality', 'unknown'),
            'spacing': metadata.get('spacing'),
            'num_slices': volume.shape[2] if len(volume.shape) > 2 else 1,
        }

        # Create NIfTI from DICOM
        spacing = metadata.get('spacing', (1.0, 1.0, 1.0))
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])

        # Save as NIfTI
        nifti_path = output_dir / "dicom_volume.nii.gz"
        nifti_img = nib.Nifti1Image(volume, affine)
        nib.save(nifti_img, str(nifti_path))

        print(f"[DICOM] Converted to NIfTI: {nifti_path} (shape: {volume.shape})")

        # Process using NIfTI pipeline
        pipeline_results = run_3d_nifti_pipeline(nifti_path, output_dir)

        # Merge results
        results.update(pipeline_results)
        results['dicom_metadata'] = results.get('dicom_metadata', {})
        results['modality'] = metadata.get('modality', 'unknown')
        results['source_format'] = 'dicom_series'

        print(f"[DICOM] 3D processing complete: {results.get('prediction', 'unknown')}")

    except ImportError as e:
        results['explanation'] = f'DICOM processing requires pydicom. Install with: pip install pydicom. Error: {e}'
        print(f"[DICOM] Import error: {e}")
    except Exception as e:
        import traceback
        print(f"[DICOM] ERROR: {e}")
        traceback.print_exc()
        results['explanation'] = f"DICOM processing failed: {str(e)}"

    return results


# ============= FLASK ROUTES =============



# Enhanced model predictor
_global_predictor = None

def get_model_predictor():
    '''Get or create global ModelPredictor instance.'''
    global _global_predictor
    if _global_predictor is None and HAS_ENHANCED_PREDICTION:
        _global_predictor = ModelPredictor(device=str(DEVICE))

        # Add available models
        if 'model_maxwell' in globals() and model_maxwell is not None:
            _global_predictor.add_model('resnet18', model_maxwell,
                                       T_max if 'T_max' in globals() else 1.0)

        # Try to load resnet50 if checkpoint exists
        try:
            resnet50_ckpt = get_checkpoint_path(purpose='tumor_4class', backbone='resnet50')
            if resnet50_ckpt.exists():
                resnet50_model, T_resnet50, _ = load_model(
                    resnet50_ckpt, num_classes=4, device=str(DEVICE)
                )
                _global_predictor.add_model('resnet50', resnet50_model, T_resnet50)
                logger.info(f"✓ ResNet-50 model loaded")
        except Exception as e:
            logger.warning(f"Could not load ResNet-50: {e}")

    return _global_predictor

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'service': 'autoscanai'})


@app.route('/')
def index():
    """Main page"""
    return render_template('index_flask.html', has_3d=HAS_3D)


@app.route('/enhanced')
def index_enhanced():
    """Enhanced UI with model selection and visualization tabs."""
    return render_template('index_enhanced.html')


@app.route('/compare')
def compare_scans():
    """Longitudinal comparison page - side-by-side scan comparison with synchronized zoom/pan."""
    return render_template('compare.html')


@app.route('/longitudinal')
def longitudinal():
    """Alias for /compare - longitudinal scan comparison."""
    return render_template('compare.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle MRI upload and run complete pipeline.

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

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Use JPG or PNG'}), 400

    # Check for grounded explanation mode (query param OR header)
    # Default is text mode; only use grounded JSON when explicitly requested
    grounded_param = request.args.get('grounded', '').lower()
    grounded_header = request.headers.get('X-Grounded', '').lower()
    use_grounded = grounded_param in ('1', 'true', 'yes') or grounded_header in ('1', 'true', 'yes')

    # Check for debug mode (query param OR header)
    # When enabled, saves detailed CAM debug artifacts
    debug_param = request.args.get('debug', '').lower()
    debug_header = request.headers.get('X-Debug', '').lower()
    use_debug = debug_param in ('1', 'true', 'yes') or debug_header in ('1', 'true', 'yes')

    # CAM source selection (query param, form data, or header)
    cam_source = (
        request.form.get('cam_source') or
        request.args.get('cam_source') or
        request.headers.get('X-Cam-Source') or
        DEFAULT_CAM_SOURCE
    ).lower()
    if cam_source not in CAM_SOURCES:
        cam_source = DEFAULT_CAM_SOURCE

    consensus_mode = (
        request.form.get('consensus_mode') or
        request.args.get('consensus_mode') or
        request.headers.get('X-Consensus-Mode') or
        DEFAULT_CONSENSUS_MODE
    ).lower()
    if consensus_mode not in CONSENSUS_MODES:
        consensus_mode = DEFAULT_CONSENSUS_MODE

    try:
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        output_name = Path(filename).stem
        output_dir = Path(app.config['OUTPUT_FOLDER']) / output_name
        output_dir.mkdir(exist_ok=True)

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
                    logger.warning(f"  Warning: {w}")

        print(f"\nProcessing: {filename}")
        print(f"Input mode: {input_mode_str}")
        print(f"Grounded explanation: {use_grounded}")
        print(f"Debug mode: {use_debug}")
        print(f"CAM source: {cam_source}" + (f" ({consensus_mode})" if cam_source == 'consensus' else ""))
        print("="*60)

        # Step 1: Run predictions (with grounded explanation support)
        print("[1/2] Running tumor detection & classification...")
        prediction_results = run_prediction_pipeline(
            Path(filepath),
            grounded=use_grounded,
            output_dir=output_dir,
            cam_source=cam_source,
            consensus_mode=consensus_mode,
            debug=use_debug,
        )
        
        # Step 2: Run 3D reconstruction (NEW - OPTIONAL)
        # Guard: Skip tumor mesh generation for 2D inputs to avoid unreliable extrusion
        # UNLESS LEGACY_UI_MODE is True, in which case we allow atlas-based + projected tumor
        reconstruction_3d = None
        projection_extrusion_blocked = False
        legacy_3d_mode = False
        localization_gate_blocked = False

        # Check if CAM quality gate passed
        localization_reliable = prediction_results.get('localization_reliable', True)

        if HAS_3D:
            is_2d_input = input_mode == InputMode.TWO_D if HAS_PIPELINE_MODES and input_mode else input_mode_str == "2D"

            # Block 3D tumor mesh if localization is unreliable (quality gate failed)
            if not localization_reliable:
                print("[2/2] Skipping 3D tumor mesh (CAM quality gate failed - localization unreliable)")
                localization_gate_blocked = True
                # Still allow brain-only 3D if we have the data, just skip tumor
                gradcam_heatmap = None  # Don't use unreliable CAM for tumor mesh
            elif is_2d_input and not LEGACY_UI_MODE:
                # Strict mode: skip 3D for 2D inputs
                print("[2/2] Skipping 3D tumor mesh (2D input - extrusion would be unreliable)")
                projection_extrusion_blocked = True
                if reliability_flags:
                    reliability_flags.projection_extrusion_blocked = True
                # reconstruction_3d stays None, has_3d will be False
                gradcam_heatmap = None
            elif is_2d_input and LEGACY_UI_MODE:
                # LEGACY_UI_MODE: Allow 3D reconstruction for 2D inputs with warning
                print("[2/2] LEGACY MODE: Creating 3D brain reconstruction for 2D input (approximate)")
                legacy_3d_mode = True
                gradcam_heatmap = prediction_results.get('gradcam_heatmap')
            else:
                # 3D input: full reconstruction
                print("[2/2] Creating 3D brain reconstruction...")
                gradcam_heatmap = prediction_results.get('gradcam_heatmap')

            # Run 3D reconstruction if not blocked
            if not projection_extrusion_blocked:
                tumor_type = prediction_results.get('prediction', 'glioma')
                reconstruction_3d = run_3d_reconstruction(
                    Path(filepath),
                    output_dir,
                    tumor_mask_2d=gradcam_heatmap,  # Will be None if gate failed
                    tumor_type=tumor_type
                )
        else:
            print("[2/2] Skipping 3D reconstruction (not available)")
        
        print("="*60)
        print("✓ Processing complete\n")
        
        # Build response
        response = {
            'success': True,
            'filename': filename,
            # Input mode detection
            'input_mode': input_mode_str,
            'input_mode_details': reliability_flags.to_dict() if reliability_flags else None,
            # Prediction results
            'prediction': prediction_results['prediction'],
            'confidence': prediction_results['confidence'],
            'probabilities': prediction_results['probabilities'],
            'gradcam_image': prediction_results['gradcam_path'],
            'motion_detected': prediction_results['motion_detected'],
            'entropy': prediction_results['entropy'],
            'triage_level': prediction_results['triage_level'],
            # CAM source info
            'cam_source': prediction_results.get('cam_source', cam_source),
            'consensus_mode': prediction_results.get('consensus_mode'),
            # Individual CAM images (for consensus mode)
            'gradcam_resnet18': prediction_results.get('gradcam_path_resnet18'),
            'gradcam_resnet50': prediction_results.get('gradcam_path_resnet50'),
            # Explanation results (new structured format)
            'explanation': prediction_results.get('explanation', ''),  # Backward compatibility
            'explanation_text': prediction_results.get('explanation_text', prediction_results.get('explanation', '')),
            'explanation_json': prediction_results.get('explanation_json'),  # Only if grounded + parse ok
            'facts_context': prediction_results.get('facts_context'),  # Only if grounded
            'model_info': prediction_results.get('model_info'),
            # Reliability (uncertainty) info
            'reliability': prediction_results.get('reliability', {
                'badge': 'unknown',
                'label': 'Unknown',
                'color': '#868e96',
                'is_inconclusive': False,
                'guidance': None
            }),
            'needs_review': prediction_results.get('needs_review', False),
            # CAM Quality Gate results
            'cam_quality_gate': prediction_results.get('cam_quality_gate'),
            'localization_reliable': prediction_results.get('localization_reliable', True),
            'localization_gate_blocked': localization_gate_blocked,
            # 3D results (if available)
            'has_3d': reconstruction_3d is not None or (LEGACY_UI_MODE and HAS_3D),
            'projection_extrusion_blocked': projection_extrusion_blocked,
            'legacy_3d_mode': legacy_3d_mode,
            # UI mode flag
            'legacy_ui_mode': LEGACY_UI_MODE,
            # 3D badge with legacy mode warning
            '3d_badge': {
                'label': 'Legacy 2D→3D projection (approx)' if legacy_3d_mode else 'Atlas-Based 3D',
                'color': '#ffc107' if legacy_3d_mode else '#28a745',
                'description': 'Approximate 3D from 2D input (legacy mode)' if legacy_3d_mode else 'Brain reconstructed from MNI152 atlas',
            } if (reconstruction_3d is not None or (LEGACY_UI_MODE and HAS_3D)) else None,
            # Debug artifacts (only if debug=1)
            'debug_artifacts': prediction_results.get('debug_artifacts'),
        }

        # Add volume_metrics with proper null/N/A handling
        # Set to None if 2D input OR spacing unknown OR localization unreliable (unless LEGACY_UI_MODE)
        volume_metrics = {}
        if localization_gate_blocked:
            volume_metrics = {
                'tumor_volume_mm3': None,
                'tumor_dimensions_mm': None,
                'spacing_mm': None,
                'z_extent_slices': None,
                'unavailable_reason': 'CAM localization unreliable (quality gate failed)'
            }
        elif input_mode_str == "2D" or projection_extrusion_blocked:
            volume_metrics = {
                'tumor_volume_mm3': None,
                'tumor_dimensions_mm': None,
                'spacing_mm': None,
                'z_extent_slices': None,
                'unavailable_reason': '2D input (extruded volume metrics unreliable)'
            }
        elif reconstruction_3d:
            spacing_known = reconstruction_3d.get('spacing_known', False)
            if spacing_known:
                volume_metrics = {
                    'tumor_volume_mm3': reconstruction_3d.get('tumor_volume_mm3'),
                    'tumor_dimensions_mm': reconstruction_3d.get('tumor_dimensions_mm'),
                    'spacing_mm': reconstruction_3d.get('spacing_mm') or reconstruction_3d.get('voxel_spacing'),
                    'z_extent_slices': reconstruction_3d.get('z_extent_slices'),
                    'unavailable_reason': None
                }
            else:
                volume_metrics = {
                    'tumor_volume_mm3': None,
                    'tumor_dimensions_mm': None,
                    'spacing_mm': None,
                    'z_extent_slices': reconstruction_3d.get('z_extent_slices'),  # Slice count still valid
                    'unavailable_reason': 'Voxel spacing unknown'
                }
        else:
            volume_metrics = {
                'tumor_volume_mm3': None,
                'tumor_dimensions_mm': None,
                'spacing_mm': None,
                'z_extent_slices': None,
                'unavailable_reason': '3D reconstruction not available'
            }

        # === RELATIVE TUMOR BURDEN ===
        # Always compute if we have a CAM heatmap, even when absolute volume unavailable
        relative_burden_metrics = None
        if HAS_TUMOR_BURDEN:
            cam_heatmap = prediction_results.get('gradcam_heatmap')
            if cam_heatmap is not None:
                try:
                    # Get baseline burden from request if provided
                    baseline_burden = request.form.get('baseline_tumor_burden')
                    if baseline_burden:
                        baseline_burden = int(baseline_burden)
                    else:
                        baseline_burden = None

                    # Compute relative burden from CAM
                    burden = compute_burden_from_cam(
                        cam_volume=cam_heatmap if cam_heatmap.ndim == 3 else cam_heatmap[np.newaxis, :, :],
                        threshold=0.5,
                        baseline_burden=baseline_burden
                    )
                    relative_burden_metrics = burden.to_dict()
                except Exception as e:
                    print(f"Warning: Failed to compute relative tumor burden: {e}")

        # Add relative burden to volume_metrics
        volume_metrics['relative_tumor_burden'] = relative_burden_metrics

        response['volume_metrics'] = volume_metrics

        # === LEGACY display fields (always populated for UI rendering) ===
        # These ensure the UI can always render, even when strict values are None
        vol = volume_metrics.get('tumor_volume_mm3')
        dims = volume_metrics.get('tumor_dimensions_mm')
        z_ext = volume_metrics.get('z_extent_slices')

        if LEGACY_UI_MODE:
            response['display_volume'] = f"{vol:.1f} mm³" if vol else "N/A (2D input)"
            response['display_dimensions'] = f"{dims}" if dims else "N/A"
            response['display_z_extent'] = f"{z_ext} slices" if z_ext else "N/A"
        else:
            response['display_volume'] = f"{vol:.1f} mm³" if vol else None
            response['display_dimensions'] = f"{dims}" if dims else None
            response['display_z_extent'] = f"{z_ext} slices" if z_ext else None

        if reconstruction_3d:
            response.update(reconstruction_3d)

        # Add molecular markers prediction (only for glioma)
        molecular_markers = None
        if HAS_RADIOGENOMICS_MODEL:
            try:
                # Get image tensor from prediction results or load from file
                image_tensor = prediction_results.get('image_tensor')
                if image_tensor is None:
                    # Load and preprocess image
                    from PIL import Image
                    img = Image.open(filepath).convert('RGB')
                    transform = T.Compose([
                        T.Resize((224, 224)),
                        T.ToTensor(),
                        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    ])
                    image_tensor = transform(img).unsqueeze(0)

                molecular_markers = predict_molecular_markers(
                    image_tensor,
                    prediction_results['prediction']
                )
                if molecular_markers:
                    response['molecular_markers'] = molecular_markers
                    print(f"  Molecular markers: IDH={molecular_markers['idh']['probability']:.2f}, "
                          f"MGMT={molecular_markers['mgmt']['probability']:.2f}, "
                          f"1p/19q={molecular_markers['codel_1p19q']['probability']:.2f}")
            except Exception as e:
                logger.warning(f"Molecular marker prediction failed: {e}")

        # Add phenotype fusion and triage suggestions (radiogenomics integration)
        if HAS_RADIOGENOMICS_FUSION:
            try:
                # Convert probability dict to list format for fusion module
                # Order: [glioma, meningioma, pituitary, no_tumor]
                probs_dict = prediction_results.get('probabilities', {})
                tumor_probs = [
                    probs_dict.get('glioma', 0.25),
                    probs_dict.get('meningioma', 0.25),
                    probs_dict.get('pituitary', 0.25),
                    probs_dict.get('notumor', 0.25),
                ]

                fusion_result = compute_fusion_and_triage(
                    tumor_type=prediction_results['prediction'],
                    tumor_probs=tumor_probs,
                    molecular_markers=molecular_markers,
                    sample_id=filename,
                )

                if fusion_result:
                    response['phenotype_fusion'] = fusion_result.get('fusion')
                    response['fusion_reliability'] = fusion_result.get('reliability_score')

                    if fusion_result.get('triage_suggestion'):
                        response['triage_suggestion'] = fusion_result['triage_suggestion']
                        print(f"  Phenotype: {fusion_result['fusion'].get('phenotype_label')}")
                        print(f"  Triage: {len(fusion_result['triage_suggestion'].get('therapy_associations', []))} associations")

            except Exception as e:
                logger.warning(f"Fusion/triage computation failed: {e}")

        return jsonify(response)

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/download/<path:filename>')
def download_file(filename):
    """Download generated files"""
    filepath = Path(app.config['OUTPUT_FOLDER']) / filename
    if filepath.exists():
        return send_file(filepath, as_attachment=True)
    return jsonify({'error': 'File not found'}), 404


@app.route('/api/config')
def get_config():
    """Get application configuration including available CAM sources."""
    return jsonify({
        'cam_sources': list(CAM_SOURCES),
        'consensus_modes': list(CONSENSUS_MODES),
        'default_cam_source': DEFAULT_CAM_SOURCE,
        'default_consensus_mode': DEFAULT_CONSENSUS_MODE,
        'available_checkpoints': list(CAM_CHECKPOINTS.keys()),
        'backbone': BACKBONE,
        'predict_backbone': PREDICT_BACKBONE,
        'explain_backbone': EXPLAIN_BACKBONE,
        'cam_target_layer': CAM_TARGET_LAYER,
        'cam_target_layers': CAM_TARGET_LAYERS,
        'supported_backbones': list(SUPPORTED_BACKBONES),
        'has_3d': HAS_3D,
        'has_gradcam': HAS_GRADCAM,
        'has_radiogenomics': HAS_RADIOGENOMICS_MODEL,
        'has_radiogenomics_fusion': HAS_RADIOGENOMICS_FUSION,
        'has_triage_suggestion': HAS_TRIAGE_SUGGESTION,
    })


# ============= GENOMICS IMPORT API =============

@app.route('/api/genomics/parse', methods=['POST'])
def api_parse_genomics():
    """
    Parse uploaded genomics file (JSON or CSV) and return normalized marker values.

    Accepts:
    - JSON: {"idh_status": "Mutant", "mgmt_status": "Methylated", "codel_1p19q": "Codeleted"}
    - CSV: idh_status,mgmt_status,codel_1p19q\\nMutant,Methylated,Codeleted

    Returns normalized values:
    {
        "idh": "positive" | "negative" | null,
        "mgmt": "positive" | "negative" | null,
        "codel_1p19q": "positive" | "negative" | null,
        "raw_values": {...}  // Original parsed values
    }
    """
    import csv
    from io import StringIO

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    filename = file.filename.lower()
    content = file.read().decode('utf-8')

    try:
        raw_values = {}

        if filename.endswith('.json'):
            data = json.loads(content)
            raw_values = {
                'idh': data.get('idh_status') or data.get('idh') or data.get('IDH'),
                'mgmt': data.get('mgmt_status') or data.get('mgmt') or data.get('MGMT'),
                'codel_1p19q': data.get('codel_1p19q') or data.get('codel') or data.get('1p19q') or data.get('1p/19q'),
            }

        elif filename.endswith('.csv'):
            reader = csv.DictReader(StringIO(content))
            # Get first row
            row = next(reader, None)
            if not row:
                return jsonify({'error': 'CSV file is empty'}), 400

            # Normalize header keys
            row_lower = {k.lower(): v for k, v in row.items()}
            raw_values = {
                'idh': row_lower.get('idh_status') or row_lower.get('idh') or row_lower.get('idh_mutation'),
                'mgmt': row_lower.get('mgmt_status') or row_lower.get('mgmt') or row_lower.get('mgmt_methylation'),
                'codel_1p19q': row_lower.get('codel_1p19q') or row_lower.get('codel') or row_lower.get('1p19q'),
            }

        else:
            return jsonify({'error': 'Unsupported file format. Use JSON or CSV.'}), 400

        # Normalize marker values
        def normalize_marker(value):
            if value is None or value == '':
                return None
            v = str(value).lower().strip()

            # Positive indicators
            if any(p in v for p in ['mutant', 'mut', 'methylated', 'meth', 'codeleted', 'codel', 'deleted', 'positive', 'pos']):
                return 'positive'
            if v == '1':
                return 'positive'

            # Negative indicators
            if any(p in v for p in ['wildtype', 'wild', 'wt', 'unmethylated', 'unmeth', 'intact', 'non-codel', 'negative', 'neg']):
                return 'negative'
            if v == '0':
                return 'negative'

            return None

        normalized = {
            'idh': normalize_marker(raw_values.get('idh')),
            'mgmt': normalize_marker(raw_values.get('mgmt')),
            'codel_1p19q': normalize_marker(raw_values.get('codel_1p19q')),
            'raw_values': raw_values,
        }

        return jsonify(normalized)

    except json.JSONDecodeError as e:
        return jsonify({'error': f'Invalid JSON: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Parse error: {str(e)}'}), 500


@app.route('/api/genomics/agreement', methods=['POST'])
def api_compute_agreement():
    """
    Compute agreement statistics between predicted and actual markers.

    Request JSON:
    {
        "predicted": {"idh": 0.8, "mgmt": 0.3, "codel_1p19q": 0.1},
        "actual": {"idh": "positive", "mgmt": "negative", "codel_1p19q": "negative"}
    }

    Returns:
    {
        "agreement_rate": 0.67,
        "matches": 2,
        "total": 3,
        "details": [
            {"marker": "idh", "predicted": "positive", "actual": "positive", "match": true},
            ...
        ],
        "cohen_kappa": 0.5
    }
    """
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400

    predicted = data.get('predicted', {})
    actual = data.get('actual', {})

    details = []
    matches = 0
    total = 0

    for marker in ['idh', 'mgmt', 'codel_1p19q']:
        pred_prob = predicted.get(marker)
        actual_val = actual.get(marker)

        if pred_prob is None or actual_val is None:
            continue

        # Convert probability to binary
        if isinstance(pred_prob, dict):
            pred_prob = pred_prob.get('probability', 0.5)
        pred_binary = 'positive' if float(pred_prob) >= 0.5 else 'negative'

        # Normalize actual
        if actual_val in ['positive', 'negative']:
            actual_binary = actual_val
        else:
            actual_binary = 'positive' if str(actual_val).lower() in ['mutant', 'methylated', 'codeleted', '1', 'true'] else 'negative'

        is_match = pred_binary == actual_binary
        if is_match:
            matches += 1
        total += 1

        details.append({
            'marker': marker,
            'predicted': pred_binary,
            'actual': actual_binary,
            'match': is_match
        })

    if total == 0:
        return jsonify({'error': 'No markers to compare'}), 400

    # Compute Cohen's Kappa (simplified)
    po = matches / total  # Observed agreement
    pe = 0.5  # Expected agreement by chance (binary)
    if pe < 1:
        kappa = (po - pe) / (1 - pe)
    else:
        kappa = 1.0

    return jsonify({
        'agreement_rate': round(matches / total, 3),
        'matches': matches,
        'total': total,
        'details': details,
        'cohen_kappa': round(kappa, 3)
    })


# ============= RADIOGENOMICS FUSION & TRIAGE API =============

@app.route('/api/radiogenomics/fusion', methods=['POST'])
def api_compute_fusion():
    """
    Compute phenotype fusion from tumor type and molecular markers.

    Request JSON:
    {
        "tumor_type": "glioma",
        "tumor_probs": [0.85, 0.10, 0.03, 0.02],
        "idh_prob": 0.82,
        "mgmt_prob": 0.65,
        "codel_prob": 0.15,
        "sample_id": "optional_id"
    }

    Returns fusion result with phenotype label and reliability score.
    """
    if not HAS_RADIOGENOMICS_FUSION:
        return jsonify({'error': 'Radiogenomics fusion module not available'}), 501

    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400

    tumor_probs = data.get('tumor_probs', [0.25, 0.25, 0.25, 0.25])
    molecular_markers = {
        'idh': {'probability': data.get('idh_prob', 0.5)},
        'mgmt': {'probability': data.get('mgmt_prob', 0.5)},
        'codel_1p19q': {'probability': data.get('codel_prob', 0.5)},
    }

    result = compute_fusion_and_triage(
        tumor_type=data.get('tumor_type', 'unknown'),
        tumor_probs=tumor_probs,
        molecular_markers=molecular_markers,
        sample_id=data.get('sample_id'),
    )

    if result:
        return jsonify(result)
    else:
        return jsonify({'error': 'Fusion computation failed'}), 500


@app.route('/api/radiogenomics/triage', methods=['POST'])
def api_get_triage():
    """
    Get triage suggestions for given markers.

    Request JSON:
    {
        "phenotype": "IDH-mutant glioma phenotype",
        "idh_status": "IDH-mutant",
        "mgmt_status": "Methylated",
        "codel_status": "Non-codeleted",
        "sample_id": "optional_id"
    }

    Returns:
    {
        "triage_suggestion": {...},
        "disclaimer": "..."
    }

    NOTE: This is for RESEARCH USE ONLY. All suggestions require clinical confirmation.
    """
    if not HAS_TRIAGE_SUGGESTION:
        return jsonify({'error': 'Triage suggestion module not available'}), 501

    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400

    triage_engine = get_triage_engine()
    if not triage_engine:
        return jsonify({'error': 'Failed to initialize triage engine'}), 500

    try:
        suggestion = triage_engine.generate(
            phenotype=data.get('phenotype'),
            idh_status=data.get('idh_status'),
            mgmt_status=data.get('mgmt_status'),
            codel_status=data.get('codel_status'),
            sample_id=data.get('sample_id'),
        )

        # Validate safety
        violations = validate_suggestion_safety(suggestion)
        if violations:
            logger.warning(f"Triage safety violations: {violations}")

        return jsonify({
            'triage_suggestion': suggestion.to_dict(),
            'disclaimer': SHORT_DISCLAIMER,
        })

    except Exception as e:
        logger.error(f"Triage generation failed: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/radiogenomics/dashboard')
def api_fusion_dashboard():
    """
    Get confusion dashboard statistics from the fusion module.

    Returns aggregated statistics about phenotype distributions and discordance rates.
    Useful for monitoring model behavior over time.
    """
    if not HAS_RADIOGENOMICS_FUSION:
        return jsonify({'error': 'Radiogenomics fusion module not available'}), 501

    dashboard = get_confusion_dashboard()
    if not dashboard:
        return jsonify({'error': 'Dashboard not initialized'}), 500

    try:
        return jsonify({
            'summary': dashboard.get_summary(),
            'matrix': dashboard.to_dict().get('matrix', {}),
        })
    except Exception as e:
        logger.error(f"Dashboard stats failed: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/radiogenomics/dashboard/reset', methods=['POST'])
def api_reset_dashboard():
    """Reset confusion dashboard statistics."""
    if not HAS_RADIOGENOMICS_FUSION:
        return jsonify({'error': 'Radiogenomics fusion module not available'}), 501

    dashboard = get_confusion_dashboard()
    if dashboard:
        dashboard.clear()
        return jsonify({'success': True, 'message': 'Dashboard cleared'})
    return jsonify({'error': 'Dashboard not initialized'}), 500


# ============= SLICE MATCHING API =============

# Import slice matcher
try:
    from slice_matcher import match_slice_from_paths, load_volume, MatchResult
    HAS_SLICE_MATCHER = True
except ImportError:
    HAS_SLICE_MATCHER = False


@app.route('/api/match_slice', methods=['POST'])
def api_match_slice():
    """
    Find the best matching slice in a follow-up volume given a baseline slice and ROI.

    Request JSON:
    {
        "baseline_id": "path/to/baseline/volume.nii.gz" or result_id,
        "followup_id": "path/to/followup/volume.nii.gz" or result_id,
        "baseline_slice_idx": 50,
        "roi": {
            "x": 0.25,
            "y": 0.25,
            "width": 0.5,
            "height": 0.5
        },
        "metric": "ncc"  // optional, "ncc" or "ssim", default "ncc"
    }

    Returns JSON:
    {
        "matched_slice_index": 52,
        "similarity_score": 0.87,
        "metric_used": "ncc",
        "all_scores": [0.2, 0.3, ...],  // score for each slice
        "roi_used": {...}
    }
    """
    if not HAS_SLICE_MATCHER:
        return jsonify({
            'error': 'Slice matcher not available',
            'details': 'Required dependencies not installed'
        }), 503

    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400

    # Validate required fields
    required = ['baseline_id', 'followup_id', 'baseline_slice_idx', 'roi']
    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({'error': f'Missing required fields: {missing}'}), 400

    # Validate ROI
    roi = data['roi']
    roi_fields = ['x', 'y', 'width', 'height']
    missing_roi = [f for f in roi_fields if f not in roi]
    if missing_roi:
        return jsonify({'error': f'ROI missing fields: {missing_roi}'}), 400

    # Resolve volume paths
    baseline_path = resolve_volume_path(data['baseline_id'])
    followup_path = resolve_volume_path(data['followup_id'])

    if not baseline_path:
        return jsonify({'error': f'Baseline volume not found: {data["baseline_id"]}'}), 404
    if not followup_path:
        return jsonify({'error': f'Followup volume not found: {data["followup_id"]}'}), 404

    try:
        result = match_slice_from_paths(
            baseline_path=baseline_path,
            followup_path=followup_path,
            baseline_slice_idx=data['baseline_slice_idx'],
            roi=roi,
            metric=data.get('metric', 'ncc')
        )

        return jsonify({
            'matched_slice_index': result.matched_slice_index,
            'similarity_score': result.similarity_score,
            'metric_used': result.metric_used,
            'all_scores': result.all_scores,
            'roi_used': result.roi_used
        })

    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 404
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Matching failed: {str(e)}'}), 500


def resolve_volume_path(volume_id: str) -> str:
    """
    Resolve a volume ID to an actual file path.

    Supports:
    - Direct file paths (absolute or relative)
    - Result IDs (looks in static/results/{id}/)
    - Output IDs (looks in static/outputs/{id}/)
    """
    from pathlib import Path

    # If it's already an absolute path that exists
    if Path(volume_id).is_absolute() and Path(volume_id).exists():
        return volume_id

    # Check if it's a relative path from current dir
    if Path(volume_id).exists():
        return str(Path(volume_id).resolve())

    # Check static/results/{id}/
    results_dir = Path('static/results') / volume_id
    if results_dir.exists():
        # Look for NIfTI files
        nifti_files = list(results_dir.glob('*.nii.gz')) + list(results_dir.glob('*.nii'))
        if nifti_files:
            # Prefer brain volume
            for f in nifti_files:
                if 'brain' in f.name.lower():
                    return str(f)
            return str(nifti_files[0])
        # Look for npy files
        npy_files = list(results_dir.glob('*.npy'))
        if npy_files:
            return str(npy_files[0])

    # Check static/outputs/{id}/
    outputs_dir = Path('static/outputs') / volume_id
    if outputs_dir.exists():
        nifti_files = list(outputs_dir.glob('*.nii.gz')) + list(outputs_dir.glob('*.nii'))
        if nifti_files:
            for f in nifti_files:
                if 'brain' in f.name.lower():
                    return str(f)
            return str(nifti_files[0])

    # Check if it's a path within static/
    static_path = Path('static') / volume_id
    if static_path.exists():
        return str(static_path)

    return None


# Import ROI aligner
try:
    from roi_aligner import compute_alignment, AlignmentResult
    HAS_ROI_ALIGNER = True
except ImportError:
    HAS_ROI_ALIGNER = False


@app.route('/api/align_roi', methods=['POST'])
def api_align_roi():
    """
    Compute alignment transform to align followup ROI to baseline ROI.

    Uses phase correlation for fast translation estimation.

    Request JSON:
    {
        "baseline_id": "path/to/baseline/volume.nii.gz",
        "followup_id": "path/to/followup/volume.nii.gz",
        "baseline_slice_idx": 50,
        "followup_slice_idx": 52,
        "roi": {
            "x": 0.25,
            "y": 0.25,
            "width": 0.5,
            "height": 0.5
        },
        "method": "translation"  // optional, default "translation"
    }

    Returns JSON:
    {
        "translation_x": 3.5,      // pixels
        "translation_y": -2.1,     // pixels
        "rotation_deg": 0.0,       // degrees
        "scale": 1.0,              // scale factor
        "correlation_score": 0.87,
        "method": "phase_correlation"
    }
    """
    if not HAS_ROI_ALIGNER:
        return jsonify({
            'error': 'ROI aligner not available',
            'details': 'Required dependencies not installed (scipy)'
        }), 503

    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400

    # Validate required fields
    required = ['baseline_id', 'followup_id', 'baseline_slice_idx', 'followup_slice_idx', 'roi']
    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({'error': f'Missing required fields: {missing}'}), 400

    # Validate ROI
    roi = data['roi']
    roi_fields = ['x', 'y', 'width', 'height']
    missing_roi = [f for f in roi_fields if f not in roi]
    if missing_roi:
        return jsonify({'error': f'ROI missing fields: {missing_roi}'}), 400

    # Resolve volume paths
    baseline_path = resolve_volume_path(data['baseline_id'])
    followup_path = resolve_volume_path(data['followup_id'])

    if not baseline_path:
        return jsonify({'error': f'Baseline volume not found: {data["baseline_id"]}'}), 404
    if not followup_path:
        return jsonify({'error': f'Followup volume not found: {data["followup_id"]}'}), 404

    try:
        result = compute_alignment(
            baseline_path=baseline_path,
            followup_path=followup_path,
            baseline_slice_idx=data['baseline_slice_idx'],
            followup_slice_idx=data['followup_slice_idx'],
            roi=roi,
            method=data.get('method', 'translation')
        )

        return jsonify({
            'translation_x': result.translation_x,
            'translation_y': result.translation_y,
            'rotation_deg': result.rotation_deg,
            'scale': result.scale,
            'correlation_score': result.correlation_score,
            'method': result.method
        })

    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 404
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Alignment failed: {str(e)}'}), 500


@app.route('/api/compute_burden', methods=['POST'])
def api_compute_burden():
    """
    Compute relative tumor burden from a volume with optional quality gate check.

    Request JSON:
    {
        "volume_id": "path/to/volume.nii.gz",
        "threshold": 0.3,  // optional, default 0.3
        "baseline_burden": 12345  // optional, for comparison
    }

    Returns JSON:
    {
        "relative_tumor_burden": 12345,
        "relative_burden_normalized": 0.001234,
        "slices_with_tumor": 15,
        "total_slices": 100,
        "quality_gate_passed": true,
        "label": "relative (unitless)",
        "baseline_comparison": {...}  // if baseline_burden provided
    }
    """
    if not HAS_TUMOR_BURDEN:
        return jsonify({
            'error': 'Tumor burden module not available',
            'details': 'Required dependencies not installed'
        }), 503

    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400

    volume_id = data.get('volume_id')
    if not volume_id:
        return jsonify({'error': 'volume_id required'}), 400

    # Resolve volume path
    volume_path = resolve_volume_path(volume_id)
    if not volume_path:
        return jsonify({'error': f'Volume not found: {volume_id}'}), 404

    threshold = data.get('threshold', 0.3)
    baseline_burden = data.get('baseline_burden')

    try:
        # Load volume
        from slice_matcher import load_volume
        volume = load_volume(volume_path)

        # Check if this looks like a CAM/heatmap (values 0-1) or binary mask
        vol_max = volume.max()
        if vol_max <= 1.0:
            # Treat as CAM heatmap
            burden = compute_burden_from_cam(
                cam_volume=volume,
                threshold=threshold,
                baseline_burden=baseline_burden
            )
        else:
            # Treat as intensity volume - need to threshold
            # Normalize first
            vol_norm = (volume - volume.min()) / (volume.max() - volume.min() + 1e-10)
            burden = compute_burden_from_cam(
                cam_volume=vol_norm,
                threshold=threshold,
                baseline_burden=baseline_burden
            )

        # Simple quality gate: check if burden seems reasonable
        # (not too low or covering entire image)
        quality_gate_passed = True
        quality_gate_reason = None

        if burden.relative_burden_normalized < 0.0001:
            quality_gate_passed = False
            quality_gate_reason = 'No significant tumor detected'
        elif burden.relative_burden_normalized > 0.5:
            quality_gate_passed = False
            quality_gate_reason = 'Abnormally high coverage (possible artifact)'
        elif burden.slices_with_tumor < 1:
            quality_gate_passed = False
            quality_gate_reason = 'No tumor slices detected'

        result = burden.to_dict()
        result['quality_gate_passed'] = quality_gate_passed
        if quality_gate_reason:
            result['quality_gate_reason'] = quality_gate_reason

        return jsonify(result)

    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 404
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Burden computation failed: {str(e)}'}), 500


@app.route('/api/compare_burden', methods=['POST'])
def api_compare_burden():
    """
    Compare tumor burden between baseline and followup volumes.

    Request JSON:
    {
        "baseline_id": "path/to/baseline.nii.gz",
        "followup_id": "path/to/followup.nii.gz",
        "threshold": 0.3  // optional
    }

    Returns JSON:
    {
        "baseline": {...burden data...},
        "followup": {...burden data with comparison...},
        "delta_percent": 23.45,
        "change_direction": "increased"
    }
    """
    if not HAS_TUMOR_BURDEN:
        return jsonify({
            'error': 'Tumor burden module not available'
        }), 503

    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400

    baseline_id = data.get('baseline_id')
    followup_id = data.get('followup_id')

    if not baseline_id or not followup_id:
        return jsonify({'error': 'baseline_id and followup_id required'}), 400

    baseline_path = resolve_volume_path(baseline_id)
    followup_path = resolve_volume_path(followup_id)

    if not baseline_path:
        return jsonify({'error': f'Baseline volume not found: {baseline_id}'}), 404
    if not followup_path:
        return jsonify({'error': f'Followup volume not found: {followup_id}'}), 404

    threshold = data.get('threshold', 0.3)

    try:
        from slice_matcher import load_volume

        # Load volumes
        baseline_vol = load_volume(baseline_path)
        followup_vol = load_volume(followup_path)

        # Normalize if needed
        def normalize_vol(vol):
            if vol.max() <= 1.0:
                return vol
            return (vol - vol.min()) / (vol.max() - vol.min() + 1e-10)

        baseline_norm = normalize_vol(baseline_vol)
        followup_norm = normalize_vol(followup_vol)

        # Compute baseline burden
        baseline_burden = compute_burden_from_cam(baseline_norm, threshold)

        # Compute followup burden with baseline comparison
        followup_burden = compute_burden_from_cam(
            followup_norm,
            threshold,
            baseline_burden=baseline_burden.relative_tumor_burden
        )

        # Quality gate checks
        def check_quality(burden):
            if burden.relative_burden_normalized < 0.0001:
                return False, 'No significant tumor detected'
            if burden.relative_burden_normalized > 0.5:
                return False, 'Abnormally high coverage'
            if burden.slices_with_tumor < 1:
                return False, 'No tumor slices'
            return True, None

        baseline_qg, baseline_reason = check_quality(baseline_burden)
        followup_qg, followup_reason = check_quality(followup_burden)

        baseline_result = baseline_burden.to_dict()
        baseline_result['quality_gate_passed'] = baseline_qg
        if baseline_reason:
            baseline_result['quality_gate_reason'] = baseline_reason

        followup_result = followup_burden.to_dict()
        followup_result['quality_gate_passed'] = followup_qg
        if followup_reason:
            followup_result['quality_gate_reason'] = followup_reason

        return jsonify({
            'baseline': baseline_result,
            'followup': followup_result,
            'delta_percent': followup_burden.delta_percent,
            'change_direction': followup_burden._get_change_direction() if followup_burden.delta_percent else 'unknown',
            'both_quality_gates_passed': baseline_qg and followup_qg
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Comparison failed: {str(e)}'}), 500


@app.route('/api/save_mask_edit', methods=['POST'])
def api_save_mask_edit():
    """
    Save a user-edited mask to disk.

    Request JSON:
    {
        "mask_data": "<base64 encoded PNG>",
        "slice_index": 50,
        "source_volume": "path/to/volume.nii.gz",
        "width": 400,
        "height": 400
    }

    Saves to: static/demo_assets/user_edits/<timestamp>_slice<N>.png
    """
    import base64
    from datetime import datetime

    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400

    mask_data = data.get('mask_data')
    slice_index = data.get('slice_index', 0)
    source_volume = data.get('source_volume', 'unknown')

    if not mask_data:
        return jsonify({'error': 'mask_data required'}), 400

    # Create output directory
    output_dir = Path('static/demo_assets/user_edits')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    source_name = Path(source_volume).stem.replace('.nii', '')
    filename = f'{timestamp}_{source_name}_slice{slice_index}.png'
    output_path = output_dir / filename

    try:
        # Decode base64 and save PNG
        png_data = base64.b64decode(mask_data)
        with open(output_path, 'wb') as f:
            f.write(png_data)

        # Also save metadata JSON
        metadata = {
            'timestamp': timestamp,
            'slice_index': slice_index,
            'source_volume': source_volume,
            'width': data.get('width'),
            'height': data.get('height'),
            'mask_file': filename
        }

        metadata_path = output_dir / f'{timestamp}_{source_name}_slice{slice_index}_meta.json'
        import json
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        return jsonify({
            'success': True,
            'filename': filename,
            'path': str(output_path),
            'metadata_path': str(metadata_path)
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Failed to save mask: {str(e)}'}), 500


# ============= PATIENT TRACKING API ENDPOINTS =============

# Initialize patient tracking services
_patient_services = None

def get_patient_services():
    """Get or create patient tracking services."""
    global _patient_services
    if _patient_services is None and HAS_PATIENT_TRACKING:
        try:
            _patient_services = create_patient_tracking_services()
        except Exception as e:
            print(f"Warning: Failed to initialize patient tracking: {e}")
    return _patient_services


@app.route('/api/patient/register', methods=['POST'])
def patient_register():
    """
    Register a new patient.

    Request JSON:
    {
        "patient_id": "PAT-2024-001",
        "pin": "1234"
    }

    Response:
    {
        "success": true,
        "patient_id": "PAT-2024-001",
        "token": "..."
    }
    """
    if not HAS_PATIENT_TRACKING:
        return jsonify({'error': 'Patient tracking not available'}), 503

    services = get_patient_services()
    if not services:
        return jsonify({'error': 'Patient tracking services unavailable'}), 503

    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'JSON body required'}), 400

        patient_id = data.get('patient_id')
        pin = data.get('pin')

        if not patient_id or not pin:
            return jsonify({'error': 'patient_id and pin are required'}), 400

        patient, token = services['auth'].register_patient(patient_id, pin)

        return jsonify({
            'success': True,
            'patient_id': patient.patient_id,
            'patient_db_id': patient.id,
            'token': token.token,
            'expires_at': token.expires_at.isoformat()
        })

    except AuthenticationError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Registration failed: {str(e)}'}), 500


@app.route('/api/patient/login', methods=['POST'])
def patient_login():
    """
    Authenticate patient with ID and PIN.

    Request JSON:
    {
        "patient_id": "PAT-2024-001",
        "pin": "1234"
    }

    Response:
    {
        "success": true,
        "patient_id": "PAT-2024-001",
        "token": "..."
    }
    """
    if not HAS_PATIENT_TRACKING:
        return jsonify({'error': 'Patient tracking not available'}), 503

    services = get_patient_services()
    if not services:
        return jsonify({'error': 'Patient tracking services unavailable'}), 503

    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'JSON body required'}), 400

        patient_id = data.get('patient_id')
        pin = data.get('pin')

        if not patient_id or not pin:
            return jsonify({'error': 'patient_id and pin are required'}), 400

        patient, token = services['auth'].login(patient_id, pin)

        return jsonify({
            'success': True,
            'patient_id': patient.patient_id,
            'patient_db_id': patient.id,
            'token': token.token,
            'expires_at': token.expires_at.isoformat()
        })

    except AuthenticationError as e:
        return jsonify({'error': str(e)}), 401
    except Exception as e:
        return jsonify({'error': f'Login failed: {str(e)}'}), 500


def validate_patient_token(services):
    """Validate patient token from Authorization header."""
    auth_header = request.headers.get('Authorization')
    if not auth_header or not auth_header.startswith('Bearer '):
        return None, 'Authorization header required (Bearer token)'

    token = auth_header[7:]  # Remove 'Bearer ' prefix
    patient = services['auth'].validate_session(token)

    if patient is None:
        return None, 'Invalid or expired token'

    return patient, None


@app.route('/api/patient/<patient_id>/scans', methods=['GET'])
def patient_get_scans(patient_id):
    """
    Get all scans for a patient.

    Headers:
        Authorization: Bearer <token>

    Response:
    {
        "success": true,
        "scans": [...]
    }
    """
    if not HAS_PATIENT_TRACKING:
        return jsonify({'error': 'Patient tracking not available'}), 503

    services = get_patient_services()
    if not services:
        return jsonify({'error': 'Patient tracking services unavailable'}), 503

    # Validate token
    patient, error = validate_patient_token(services)
    if error:
        return jsonify({'error': error}), 401

    # Ensure patient can only access their own data
    if patient.patient_id != patient_id:
        return jsonify({'error': 'Access denied'}), 403

    try:
        scans = services['database'].get_patient_scans(
            patient.id,
            order_by='scan_date',
            ascending=False
        )

        return jsonify({
            'success': True,
            'patient_id': patient_id,
            'scan_count': len(scans),
            'scans': [s.to_dict() for s in scans]
        })

    except Exception as e:
        return jsonify({'error': f'Failed to get scans: {str(e)}'}), 500


@app.route('/api/patient/<patient_id>/upload', methods=['POST'])
def patient_upload_scan(patient_id):
    """
    Upload and process a new scan for a patient.

    Supports:
        - 2D images: JPG, PNG
        - 3D volumes: NIfTI (.nii, .nii.gz)
        - DICOM series: ZIP archive containing .dcm files

    Headers:
        Authorization: Bearer <token>

    Form Data:
        file: MRI image or volume file
        scan_date: Optional scan date (ISO format)
        modality: Optional modality (T1, T2, FLAIR, etc.)

    Response:
    {
        "success": true,
        "scan": {...},
        "prediction": {...},
        "is_3d": true/false
    }
    """
    if not HAS_PATIENT_TRACKING:
        return jsonify({'error': 'Patient tracking not available'}), 503

    services = get_patient_services()
    if not services:
        return jsonify({'error': 'Patient tracking services unavailable'}), 503

    # Validate token
    patient, error = validate_patient_token(services)
    if error:
        return jsonify({'error': error}), 401

    # Ensure patient can only upload to their own account
    if patient.patient_id != patient_id:
        return jsonify({'error': 'Access denied'}), 403

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Supported: JPG, PNG, NIfTI (.nii, .nii.gz), DICOM ZIP'}), 400

    # Validate file size
    is_valid, size_error = validate_file_size(file)
    if not is_valid:
        return jsonify({'error': size_error}), 400

    try:
        from datetime import datetime
        import uuid

        # Determine file type
        file_type = get_file_type(file.filename)
        print(f"[Upload] File: {file.filename}, Type: {file_type}")

        # Save file - handle .nii.gz extension specially
        original_filename = file.filename
        if original_filename.lower().endswith('.nii.gz'):
            # Keep the double extension
            safe_stem = secure_filename(original_filename[:-7])  # Remove .nii.gz
            filename = f"{safe_stem}.nii.gz"
        else:
            filename = secure_filename(original_filename)

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        output_name = Path(filename).stem.replace('.nii', '')  # Handle .nii.gz stem
        output_dir = Path(app.config['OUTPUT_FOLDER']) / f"{patient_id}_{output_name}"
        output_dir.mkdir(exist_ok=True)

        # Get scan date from form or use current time
        scan_date_str = request.form.get('scan_date')
        if scan_date_str:
            scan_date = datetime.fromisoformat(scan_date_str)
        else:
            scan_date = datetime.now()

        # Get optional modality
        modality = request.form.get('modality')

        # Route to appropriate pipeline based on file type
        if file_type == '2d':
            # Existing 2D pipeline
            print(f"[Upload] Processing as 2D image")
            prediction_results = run_prediction_pipeline(Path(filepath))
            prediction_results['is_3d'] = False

        elif file_type == 'nifti':
            # 3D NIfTI pipeline
            print(f"[Upload] Processing as 3D NIfTI volume")
            prediction_results = run_3d_nifti_pipeline(Path(filepath), output_dir)

        elif file_type == 'dicom_zip':
            # DICOM ZIP pipeline
            print(f"[Upload] Processing as DICOM ZIP archive")
            prediction_results = extract_and_process_dicom_zip(Path(filepath), output_dir)
            if modality is None:
                modality = prediction_results.get('modality')

        elif file_type == 'dicom':
            # Single DICOM file pipeline
            print(f"[Upload] Processing as single DICOM file")
            prediction_results = process_single_dicom(Path(filepath), output_dir)
            if modality is None:
                modality = prediction_results.get('modality')

        else:
            return jsonify({'error': f'Unsupported file type: {file_type}'}), 400

        # Sanitize prediction_results for JSON serialization
        def make_json_safe(obj):
            """Recursively convert numpy arrays and other non-serializable objects."""
            import numpy as np
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.floating, np.integer)):
                return float(obj) if isinstance(obj, np.floating) else int(obj)
            elif isinstance(obj, dict):
                return {k: make_json_safe(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [make_json_safe(item) for item in obj]
            return obj

        # Create a JSON-safe copy for database storage
        raw_result_safe = make_json_safe(prediction_results)
        # Remove large binary data that shouldn't be in DB
        raw_result_safe.pop('gradcam_heatmap', None)
        raw_result_safe.pop('affine', None)  # Store separately

        # Generate unique scan ID
        scan_id = f"SCAN-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"

        # Extract 3D-specific fields
        is_3d = prediction_results.get('is_3d', False)
        voxel_spacing = prediction_results.get('voxel_spacing')
        affine = prediction_results.get('affine')
        nifti_path = prediction_results.get('nifti_path')
        tumor_volume_mm3 = prediction_results.get('tumor_volume_mm3', 0.0) if is_3d else None

        # Create scan record with 3D fields
        db_scan = PatientScan(
            patient_db_id=patient.id,
            scan_id=scan_id,
            scan_date=scan_date,
            predicted_class=prediction_results['prediction'],
            prediction_confidence=prediction_results['confidence'],
            tumor_volume_mm3=tumor_volume_mm3 if tumor_volume_mm3 else 0.0,
            output_dir=str(output_dir),
            medical_explanation=prediction_results.get('explanation'),
            raw_result=raw_result_safe,
            # 3D fields
            is_3d=is_3d,
            modality=modality,
            voxel_spacing=voxel_spacing,
            affine=affine,
            nifti_path=nifti_path
        )

        # Save to database
        saved_scan = services['database'].create_scan(db_scan)

        response = {
            'success': True,
            'scan': saved_scan.to_dict(),
            'prediction': {
                'class': prediction_results['prediction'],
                'confidence': prediction_results['confidence'],
                'probabilities': prediction_results.get('probabilities', {}),
                'triage_level': prediction_results.get('triage_level', 'unknown'),
                'explanation': prediction_results.get('explanation', '')
            },
            'is_3d': is_3d,
            'gradcam_image': prediction_results.get('gradcam_path')
        }

        # Add 3D-specific fields to response
        if is_3d:
            response['volume_info'] = {
                'tumor_volume_mm3': tumor_volume_mm3,
                'voxel_spacing': voxel_spacing,
                'nifti_path': nifti_path
            }

        # Ensure response is JSON-safe (convert numpy types)
        response = make_json_safe(response)
        return jsonify(response)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500


@app.route('/api/patient/<patient_id>/compare', methods=['POST'])
def patient_compare_scans(patient_id):
    """
    Compare two scans and get progression analysis.

    Headers:
        Authorization: Bearer <token>

    Request JSON:
    {
        "baseline_scan_id": 1,
        "followup_scan_id": 2
    }

    Response:
    {
        "success": true,
        "comparison": {...}
    }
    """
    if not HAS_PATIENT_TRACKING:
        return jsonify({'error': 'Patient tracking not available'}), 503

    services = get_patient_services()
    if not services:
        return jsonify({'error': 'Patient tracking services unavailable'}), 503

    # Validate token
    patient, error = validate_patient_token(services)
    if error:
        return jsonify({'error': error}), 401

    if patient.patient_id != patient_id:
        return jsonify({'error': 'Access denied'}), 403

    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'JSON body required'}), 400

        baseline_id = data.get('baseline_scan_id')
        followup_id = data.get('followup_scan_id')

        if not baseline_id or not followup_id:
            return jsonify({'error': 'baseline_scan_id and followup_scan_id required'}), 400

        # Generate comparison
        comparison = services['analyzer'].compare_scans(baseline_id, followup_id)

        if comparison is None:
            return jsonify({'error': 'Could not generate comparison'}), 400

        # Get clinical significance
        significance = services['analyzer'].get_clinical_significance(
            comparison.progression_status
        )

        # Generate AI explanation
        explanation = None
        try:
            baseline = services['database'].get_scan_by_db_id(baseline_id)
            followup = services['database'].get_scan_by_db_id(followup_id)
            explanation = services['explainer'].explain_progression(
                baseline, followup, comparison
            )
        except Exception as e:
            print(f"Warning: Could not generate AI explanation: {e}")

        return jsonify({
            'success': True,
            'comparison': comparison.to_dict(),
            'clinical_significance': significance,
            'ai_explanation': explanation
        })

    except Exception as e:
        return jsonify({'error': f'Comparison failed: {str(e)}'}), 500


@app.route('/api/patient/<patient_id>/trajectory', methods=['GET'])
def patient_get_trajectory(patient_id):
    """
    Get full longitudinal trajectory analysis.

    Headers:
        Authorization: Bearer <token>

    Response:
    {
        "success": true,
        "trajectory": {...}
    }
    """
    if not HAS_PATIENT_TRACKING:
        return jsonify({'error': 'Patient tracking not available'}), 503

    services = get_patient_services()
    if not services:
        return jsonify({'error': 'Patient tracking services unavailable'}), 503

    # Validate token
    patient, error = validate_patient_token(services)
    if error:
        return jsonify({'error': error}), 401

    if patient.patient_id != patient_id:
        return jsonify({'error': 'Access denied'}), 403

    try:
        # Get trajectory analysis
        trajectory = services['analyzer'].analyze_trajectory(patient.id)

        return jsonify({
            'success': True,
            'trajectory': trajectory
        })

    except Exception as e:
        return jsonify({'error': f'Trajectory analysis failed: {str(e)}'}), 500


@app.route('/api/patient/status', methods=['GET'])
def patient_tracking_status():
    """
    Check if patient tracking is available.

    Response:
    {
        "available": true/false,
        "features": [...]
    }
    """
    return jsonify({
        'available': HAS_PATIENT_TRACKING,
        'features': [
            'Patient registration and authentication',
            'Scan history tracking',
            'Volume change analysis',
            'RANO-inspired progression classification',
            'AI-powered progression explanations'
        ] if HAS_PATIENT_TRACKING else []
    })



# ============= DEBUG DEMO ENDPOINTS =============
# These endpoints are for testing/demo purposes only
# They load pre-selected cases and can simulate various scenarios

# Load demo cases manifest
_demo_cases_cache = None

def _load_demo_cases():
    """Load demo cases from manifest file."""
    global _demo_cases_cache
    if _demo_cases_cache is None:
        cases_file = ROOT / 'demo_assets' / 'gradcam_cases' / 'cases.json'
        if cases_file.exists():
            with open(cases_file) as f:
                _demo_cases_cache = json.load(f)
        else:
            _demo_cases_cache = {'categories': {}}
    return _demo_cases_cache


def _find_demo_case(case_id: str):
    """Find a demo case by ID across all categories."""
    cases = _load_demo_cases()
    for category_name, category_data in cases.get('categories', {}).items():
        for sample in category_data.get('samples', []):
            if sample.get('id') == case_id:
                return {
                    'category': category_name,
                    'sample': sample,
                    'description': category_data.get('description', '')
                }
    return None


def _get_all_demo_case_ids():
    """Get list of all available demo case IDs."""
    cases = _load_demo_cases()
    all_ids = []
    for category_name, category_data in cases.get('categories', {}).items():
        for sample in category_data.get('samples', []):
            case_id = sample.get('id')
            if case_id and 'placeholder' not in case_id:
                all_ids.append({
                    'id': case_id,
                    'category': category_name,
                    'class_predicted': sample.get('class_predicted', 'unknown'),
                    'confidence': sample.get('confidence', 0),
                })
    return all_ids


@app.route('/debug/dicom-support')
def dicom_support_info():
    """
    Check DICOM support status and available features.

    Returns JSON with DICOM capabilities and configuration.
    """
    # Check pydicom availability
    pydicom_available = False
    pydicom_version = None
    try:
        import pydicom
        pydicom_available = True
        pydicom_version = pydicom.__version__
    except ImportError:
        pass

    # Check multi_slice_loader
    multi_slice_available = False
    try:
        from src.multi_slice_loader import load_dicom_series
        multi_slice_available = True
    except ImportError:
        pass

    # Check dicom_loader
    dicom_loader_available = False
    try:
        from src.dicom_loader import DICOMLoader
        dicom_loader_available = True
    except ImportError:
        pass

    return jsonify({
        'dicom_support': {
            'enabled': pydicom_available,
            'pydicom_version': pydicom_version,
            'multi_slice_loader': multi_slice_available,
            'dicom_loader': dicom_loader_available,
        },
        'supported_formats': {
            '2d_images': list(ALLOWED_2D_EXTENSIONS),
            '3d_volumes': list(ALLOWED_3D_EXTENSIONS),
            'dicom_single': ['.dcm'],
            'dicom_series': ['.zip (containing DICOM)', 'folder upload via /api/upload/dicom-folder'],
        },
        'endpoints': {
            '/api/patient/<id>/upload': 'Upload 2D/3D/DICOM files',
            '/api/upload/dicom-folder': 'Upload DICOM folder (multipart)',
            '/debug/dicom-support': 'This endpoint - check DICOM support',
        },
        'max_file_size_mb': MAX_FILE_SIZE_MB,
    })


@app.route('/api/upload/dicom-folder', methods=['POST'])
def upload_dicom_folder():
    """
    Upload multiple DICOM files as a folder/series.

    Expects multipart form data with multiple 'files' entries.
    All files are treated as belonging to the same DICOM series.

    Returns:
        JSON with prediction results for the 3D volume
    """
    import tempfile
    import shutil

    if 'files' not in request.files:
        return jsonify({'error': 'No files provided. Use "files" field for multipart upload.'}), 400

    files = request.files.getlist('files')
    if not files or len(files) == 0:
        return jsonify({'error': 'No DICOM files uploaded'}), 400

    print(f"[DICOM Folder] Received {len(files)} files")

    # Create temp directory for DICOM files
    temp_dir = None
    output_dir = None

    try:
        temp_dir = Path(tempfile.mkdtemp(prefix="dicom_folder_"))
        print(f"[DICOM Folder] Temp directory: {temp_dir}")

        # Save all uploaded files
        saved_files = []
        for f in files:
            if f.filename:
                # Skip obvious non-DICOM files
                if f.filename.lower().endswith(('.txt', '.json', '.xml', '.html')):
                    continue

                safe_name = secure_filename(f.filename)
                if not safe_name:
                    safe_name = f"dicom_{len(saved_files):04d}.dcm"

                file_path = temp_dir / safe_name
                f.save(str(file_path))
                saved_files.append(file_path)

        if not saved_files:
            return jsonify({'error': 'No valid DICOM files found in upload'}), 400

        print(f"[DICOM Folder] Saved {len(saved_files)} files")

        # Verify at least one is a valid DICOM
        valid_dicom_count = sum(1 for f in saved_files if is_dicom_file(f))
        if valid_dicom_count == 0:
            return jsonify({'error': 'No valid DICOM files found. Files must have DICM magic bytes.'}), 400

        print(f"[DICOM Folder] Verified {valid_dicom_count} valid DICOM files")

        # Create output directory
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = Path(app.config['OUTPUT_FOLDER']) / f"dicom_{timestamp}"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Process as DICOM folder
        results = process_dicom_folder(temp_dir, output_dir)

        # Add metadata
        results['upload_info'] = {
            'files_received': len(files),
            'files_saved': len(saved_files),
            'valid_dicom_files': valid_dicom_count,
        }

        return jsonify(results)

    except Exception as e:
        import traceback
        print(f"[DICOM Folder] ERROR: {e}")
        traceback.print_exc()
        return jsonify({'error': f'DICOM processing failed: {str(e)}'}), 500

    finally:
        # Cleanup temp directory
        if temp_dir and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


@app.route('/debug/viewer')
def debug_viewer():
    """
    Debug viewer page for displaying demo case results.

    Usage: /debug/viewer?case=CASE_ID&force_low_conf=1&...
    """
    return render_template('debug_viewer.html')


@app.route('/debug/demo_cases')
def list_demo_cases():
    """
    List all available demo cases.

    Returns JSON with available case IDs and their categories.
    """
    cases = _get_all_demo_case_ids()
    return jsonify({
        'success': True,
        'count': len(cases),
        'cases': cases,
        'usage': '/debug/demo_case/<case_id>',
        'query_params': {
            'force_low_conf': 'Simulate low confidence (0.35)',
            'force_medium_conf': 'Simulate medium confidence (0.72)',
            'force_high_entropy': 'Simulate high entropy (1.5)',
            'force_no_cam': 'Simulate CAM generation failure',
            'force_unreliable': 'Force UNRELIABLE badge',
            'force_review': 'Force REVIEW badge',
        }
    })


@app.route('/debug/demo_case/<case_id>')
def debug_demo_case(case_id: str):
    """
    Load a known demo sample, run pipeline, and return results.

    This endpoint is for testing/demo purposes. It loads a pre-selected
    case from demo_assets/gradcam_cases/ and runs the full pipeline.

    Query parameters to force scenarios:
        ?force_low_conf=1      - Simulate low confidence (0.35)
        ?force_medium_conf=1   - Simulate medium confidence (0.72)
        ?force_high_entropy=1  - Simulate high entropy (1.5)
        ?force_no_cam=1        - Simulate CAM generation failure
        ?force_unreliable=1    - Force UNRELIABLE badge
        ?force_review=1        - Force REVIEW badge
        ?grounded=1            - Use grounded explanation mode
        ?debug=1               - Enable debug artifacts

    Returns:
        JSON with prediction results, same format as /upload
    """
    # Find the demo case
    case_info = _find_demo_case(case_id)
    if case_info is None:
        available = _get_all_demo_case_ids()
        return jsonify({
            'error': f'Demo case not found: {case_id}',
            'available_cases': [c['id'] for c in available]
        }), 404

    sample = case_info['sample']
    category = case_info['category']
    description = case_info['description']

    # Get image path
    image_path = sample.get('image_path')
    if not image_path:
        return jsonify({'error': f'No image path for case: {case_id}'}), 400

    full_image_path = ROOT / image_path
    if not full_image_path.exists():
        return jsonify({'error': f'Image file not found: {image_path}'}), 404

    # Parse query params for forced scenarios
    force_low_conf = request.args.get('force_low_conf', '').lower() in ('1', 'true', 'yes')
    force_medium_conf = request.args.get('force_medium_conf', '').lower() in ('1', 'true', 'yes')
    force_high_entropy = request.args.get('force_high_entropy', '').lower() in ('1', 'true', 'yes')
    force_no_cam = request.args.get('force_no_cam', '').lower() in ('1', 'true', 'yes')
    force_unreliable = request.args.get('force_unreliable', '').lower() in ('1', 'true', 'yes')
    force_review = request.args.get('force_review', '').lower() in ('1', 'true', 'yes')

    # Standard query params
    use_grounded = request.args.get('grounded', '').lower() in ('1', 'true', 'yes')
    use_debug = request.args.get('debug', '').lower() in ('1', 'true', 'yes')
    cam_source = request.args.get('cam_source', DEFAULT_CAM_SOURCE).lower()
    if cam_source not in CAM_SOURCES:
        cam_source = DEFAULT_CAM_SOURCE

    logger.info(f"[DEBUG] Loading demo case: {case_id} (category: {category})")
    logger.info(f"[DEBUG] Force params: low_conf={force_low_conf}, medium_conf={force_medium_conf}, "
                f"high_entropy={force_high_entropy}, no_cam={force_no_cam}, "
                f"unreliable={force_unreliable}, review={force_review}")

    try:
        # Create output directory for this debug run
        output_name = f"debug_{case_id}"
        output_dir = Path(app.config['OUTPUT_FOLDER']) / output_name
        output_dir.mkdir(exist_ok=True)

        # Run prediction pipeline
        prediction_results = run_prediction_pipeline(
            full_image_path,
            grounded=use_grounded,
            output_dir=output_dir,
            cam_source=cam_source,
            debug=use_debug,
        )

        # Apply forced scenarios (override real results for testing)
        # Only allowed when DEMO_MODE is enabled
        forced_overrides = {}
        demo_simulation = None  # Will contain warning label if values are overridden
        overridden_values = []  # Track which values were overridden

        # Check if any force params were requested
        any_force_requested = any([
            force_low_conf, force_medium_conf, force_high_entropy,
            force_no_cam, force_unreliable, force_review
        ])

        if any_force_requested and not DEMO_MODE:
            # DEMO_MODE is disabled, ignore force params
            logger.warning(f"[DEBUG] Force params requested but DEMO_MODE is disabled. "
                          f"Set AUTOSCANAI_DEMO_MODE=1 to enable.")
            forced_overrides['demo_mode_disabled'] = True

        if force_low_conf and DEMO_MODE:
            forced_overrides['confidence'] = 0.35
            forced_overrides['original_confidence'] = prediction_results.get('confidence')
            overridden_values.append('confidence')
            prediction_results['confidence'] = 0.35
            # Adjust probabilities to match
            pred_class = prediction_results.get('prediction', 'glioma')
            prediction_results['probabilities'] = {
                'glioma': 0.35 if pred_class == 'glioma' else 0.22,
                'meningioma': 0.35 if pred_class == 'meningioma' else 0.21,
                'pituitary': 0.35 if pred_class == 'pituitary' else 0.15,
                'notumor': 0.35 if pred_class == 'notumor' else 0.07,
            }
            prediction_results['probabilities'][pred_class] = 0.35

        if force_medium_conf and DEMO_MODE:
            forced_overrides['confidence'] = 0.72
            forced_overrides['original_confidence'] = prediction_results.get('confidence')
            overridden_values.append('confidence')
            prediction_results['confidence'] = 0.72
            pred_class = prediction_results.get('prediction', 'glioma')
            prediction_results['probabilities'] = {
                'glioma': 0.72 if pred_class == 'glioma' else 0.12,
                'meningioma': 0.72 if pred_class == 'meningioma' else 0.08,
                'pituitary': 0.72 if pred_class == 'pituitary' else 0.05,
                'notumor': 0.72 if pred_class == 'notumor' else 0.03,
            }
            prediction_results['probabilities'][pred_class] = 0.72

        if force_high_entropy and DEMO_MODE:
            forced_overrides['entropy'] = 1.5
            forced_overrides['original_entropy'] = prediction_results.get('entropy')
            overridden_values.append('entropy')
            prediction_results['entropy'] = 1.5

        if force_no_cam and DEMO_MODE:
            forced_overrides['gradcam_blocked'] = True
            forced_overrides['original_gradcam_path'] = prediction_results.get('gradcam_path')
            overridden_values.append('gradcam')
            prediction_results['gradcam_path'] = None
            prediction_results['gradcam_heatmap'] = None

        # Recompute reliability badge if confidence or entropy was forced
        if DEMO_MODE and (force_low_conf or force_medium_conf or force_high_entropy or force_unreliable or force_review):
            conf = prediction_results.get('confidence', 0)
            entropy = prediction_results.get('entropy', 0)

            if force_unreliable:
                prediction_results['reliability'] = {
                    'badge': 'unreliable',
                    'color': '#dc3545',
                    'label': 'UNRELIABLE',
                    'is_inconclusive': True,
                    'guidance': 'This prediction should not be trusted. Seek specialist review.'
                }
                prediction_results['needs_review'] = True
                forced_overrides['reliability_forced'] = 'unreliable'
                overridden_values.append('reliability')
            elif force_review:
                prediction_results['reliability'] = {
                    'badge': 'review',
                    'color': '#ffc107',
                    'label': 'REVIEW NEEDED',
                    'is_inconclusive': True,
                    'guidance': 'Moderate confidence. Expert review recommended.'
                }
                prediction_results['needs_review'] = True
                forced_overrides['reliability_forced'] = 'review'
                overridden_values.append('reliability')
            elif HAS_UNCERTAINTY_ENHANCED:
                # Recompute based on forced values
                try:
                    reliability = get_reliability_badge(conf, entropy)
                    prediction_results['reliability'] = {
                        'badge': reliability['badge'],
                        'color': reliability['color'],
                        'label': reliability['label'],
                        'is_inconclusive': reliability['is_inconclusive'],
                        'guidance': reliability['guidance']
                    }
                    prediction_results['needs_review'] = reliability['is_inconclusive']
                except Exception:
                    pass

        # Build demo_simulation warning if values were overridden
        if any_force_requested and DEMO_MODE and overridden_values:
            demo_simulation = {
                'enabled': True,
                'label': f"Demo Simulation: {', '.join(overridden_values)} overridden",
                'overridden_values': overridden_values,
                'warning': 'These values have been artificially modified for demonstration purposes. '
                           'They do not reflect actual model predictions.'
            }

        # Build response
        response = {
            'success': True,
            'debug_mode': True,
            'demo_mode_enabled': DEMO_MODE,
            'demo_simulation': demo_simulation,  # Contains warning label if values overridden
            'demo_case': {
                'id': case_id,
                'category': category,
                'description': description,
                'original_metrics': sample.get('metrics', {}),
            },
            'forced_overrides': forced_overrides if forced_overrides else None,
            # Prediction results
            'filename': Path(image_path).name,
            'prediction': prediction_results.get('prediction'),
            'confidence': prediction_results.get('confidence'),
            'probabilities': prediction_results.get('probabilities'),
            'gradcam_image': prediction_results.get('gradcam_path'),
            'motion_detected': prediction_results.get('motion_detected', False),
            'entropy': prediction_results.get('entropy'),
            'triage_level': prediction_results.get('triage_level'),
            # CAM source info
            'cam_source': prediction_results.get('cam_source', cam_source),
            # Explanation
            'explanation_text': prediction_results.get('explanation_text', prediction_results.get('explanation', '')),
            'explanation_json': prediction_results.get('explanation_json'),
            'facts_context': prediction_results.get('facts_context'),
            'model_info': prediction_results.get('model_info'),
            # Reliability
            'reliability': prediction_results.get('reliability', {
                'badge': 'unknown',
                'label': 'Unknown',
                'color': '#868e96',
                'is_inconclusive': False,
                'guidance': None
            }),
            'needs_review': prediction_results.get('needs_review', False),
            # Debug artifacts
            'debug_artifacts': prediction_results.get('debug_artifacts'),
            # Input mode (always 2D for demo images)
            'input_mode': '2D',
            'has_3d': False,
        }

        return jsonify(response)

    except Exception as e:
        logger.exception(f"[DEBUG] Error processing demo case {case_id}: {e}")
        return jsonify({
            'error': str(e),
            'demo_case': case_id,
            'category': category,
        }), 500


# Register enhanced routes
if HAS_ENHANCED_PREDICTION:
    try:
        predictor = get_model_predictor()
        app = register_enhanced_routes(app, predictor)
        logger.info("✓ Enhanced routes registered")

        # Generate visualizations if needed
        viz_dir = Path('static/viz')
        if not (viz_dir / 'architecture_comparison.png').exists():
            logger.info("Generating visualizations...")
            viz_dir.mkdir(parents=True, exist_ok=True)
            viz_gen.generate_architecture_comparison(viz_dir / 'architecture_comparison.png')
            viz_gen.generate_training_metrics_comparison(viz_dir / 'training_metrics.png')
            viz_gen.generate_performance_summary(viz_dir / 'performance_summary.png')
            logger.info("✓ Visualizations generated")
    except Exception as e:
        logger.warning(f"Could not register enhanced routes: {e}")


if __name__ == '__main__':
    print("\n" + "="*80)
    print("🧠 AUTOSCANAI - COMPLETE SYSTEM")
    print("="*80)
    print("\nFeatures:")
    print("  ✓ Tumor Detection & Classification (Ensemble)")
    print("  ✓ GradCAM Heatmap Visualization")
    print("  ✓ AI-Generated Explanations")
    print("  ✓ Motion Detection & Correction")
    print("  ✓ Uncertainty Estimation")
    print("  ✓ Triage & Reporting")
    if HAS_3D:
        print("  ✓ 3D Brain Reconstruction")
    else:
        print("  ✗ 3D Brain Reconstruction (module not found)")
    if HAS_PATIENT_TRACKING:
        print("  ✓ Patient Tracking System (API endpoints available)")
    else:
        print("  ✗ Patient Tracking System (module not found)")
    print("\nPatient Tracking API Endpoints:" if HAS_PATIENT_TRACKING else "")
    if HAS_PATIENT_TRACKING:
        print("  POST /api/patient/register - Register new patient")
        print("  POST /api/patient/login - Authenticate patient")
        print("  GET  /api/patient/<id>/scans - Get scan history")
        print("  POST /api/patient/<id>/upload - Upload new scan")
        print("  POST /api/patient/<id>/compare - Compare scans")
        print("  GET  /api/patient/<id>/trajectory - Get trajectory analysis")
    # Warm up the LLM model at startup (optional but recommended)
    warmup_llm = os.environ.get('WARMUP_LLM', 'false').lower() == 'true'
    if warmup_llm and HAS_ADVANCED_EXPLAINER:
        print("\n[Warmup] Pre-loading Medical LLM (this may take 2-3 minutes)...")
        try:
            explainer = get_medical_llm_explainer()
            if explainer:
                print("[Warmup] ✓ Medical LLM loaded and ready!")
            else:
                print("[Warmup] ✗ Medical LLM failed to load, will use basic explanations")
        except Exception as e:
            print(f"[Warmup] ✗ Medical LLM warmup failed: {e}")

    print("\nStarting server...")
    print("Open your browser: http://localhost:5001")
    print("\nPress Ctrl+C to stop")
    print("="*80 + "\n")

    # Bind to 0.0.0.0 for network access (use FLASK_HOST env var to override)
    import os
    host = os.environ.get('FLASK_HOST', '0.0.0.0')
    port = int(os.environ.get('FLASK_PORT', '5001'))
    app.run(debug=False, host=host, port=port, use_reloader=False)
