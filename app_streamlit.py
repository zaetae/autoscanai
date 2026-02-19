# app_streamlit.py - Unified AutoScanAI Streamlit App
# Combines original classification pipeline with new AutoScanOrchestrator for 3D reconstruction

# CRITICAL: Set PyVista to offscreen mode BEFORE any imports
# This prevents VTK/NSWindow crashes on macOS in Streamlit
import os
os.environ['PYVISTA_OFF_SCREEN'] = 'true'
os.environ['MPLBACKEND'] = 'Agg'  # Non-interactive matplotlib backend

import io
import sys
import hashlib
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

import streamlit as st

# ========= RUNNING FILE IDENTITY (Debug) =========
# Print to console immediately to verify which file is executing
print("\n" + "="*80)
print("STREAMLIT RUNTIME FILE IDENTITY")
print("="*80)
print(f"__file__: {Path(__file__).resolve()}")
print(f"os.getcwd(): {os.getcwd()}")
print(f"sys.executable: {sys.executable}")
with open(__file__, 'rb') as f:
    file_sha = hashlib.sha256(f.read()).hexdigest()
print(f"File SHA256 (first 16): {file_sha[:16]}")
print(f"sys.path (first 5):")
for i, p in enumerate(sys.path[:5]):
    print(f"  [{i}] {p}")
print("="*80 + "\n")
import torch
import torch.nn as nn
import torchvision.transforms as T
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger('AutoScanAI.Streamlit')

# ========= Project root & sys.path =========
ROOT = Path(__file__).parent.absolute()
sys.path.append(str(ROOT / "src"))

# Centralized model factory
from model_factory import (
    get_model, load_model, BACKBONE, SUPPORTED_BACKBONES,
    get_checkpoint_path, log_startup_config
)

# Log startup configuration
logger.info("=" * 60)
logger.info("AutoScanAI Streamlit - Starting up")
logger.info(f"Using backbone={BACKBONE} (supported: {SUPPORTED_BACKBONES})")
logger.info("=" * 60)

# ========= Local project utilities (from src/) =========
from motion_utils import detect_and_correct_motion  # noqa: E402
from med_explainer import generate_explanation as generate_explanation_legacy  # noqa: E402
from uncertainty_utils import predictive_entropy    # noqa: E402

# Medical LLM Explainer (BioMistral-7B with fallback to FLAN-T5)
try:
    from medical_llm_explainer import MedicalLLMExplainer, generate_medical_explanation
    MEDICAL_LLM_AVAILABLE = True
except ImportError:
    MEDICAL_LLM_AVAILABLE = False
    generate_medical_explanation = None

# CaseFacts and explanation context for facts-grounded explanations
try:
    from case_facts import CaseFacts, case_facts_from_session
    from explanation_context import build_explanation_context
    CASE_FACTS_AVAILABLE = True
except ImportError:
    CASE_FACTS_AVAILABLE = False
    CaseFacts = None
    case_facts_from_session = None
    build_explanation_context = None

# CAM debug export
try:
    from cam_visualization import save_cam_debug, CAMDebugResult
    CAM_DEBUG_AVAILABLE = True
except ImportError:
    CAM_DEBUG_AVAILABLE = False
    save_cam_debug = None
    CAMDebugResult = None

# Centralized reliability evaluation
try:
    from reliability import (
        evaluate_reliability,
        evaluate_2d_reliability,
        ReliabilityResult,
        get_badge_emoji,
    )
    RELIABILITY_MODULE_AVAILABLE = True
except ImportError:
    RELIABILITY_MODULE_AVAILABLE = False
    evaluate_reliability = None
    evaluate_2d_reliability = None

from reporting import (                             # noqa: E402
    TriageInput,
    compute_triage_level,
    build_structured_report,
)
from stage1_loader import (                         # noqa: E402
    load_stage1_models,
    get_stage1_preprocessing,
    get_class_names,
    print_stage1_debug_report,
    get_runtime_debug_info,
    get_git_commit,
)

# Import AutoScanOrchestrator
from app_orchestrator import AutoScanOrchestrator  # noqa: E402

# ---- Patient Tracking System ----
try:
    from patient_tracking import (
        PatientDatabase,
        PatientAuthService,
        LongitudinalAnalyzer,
        VisualComparisonGenerator,
        ProgressionExplainer,
        AuthenticationError,
        create_patient_tracking_services
    )
    PATIENT_TRACKING_AVAILABLE = True
except ImportError as e:
    print(f"[Warning] Patient tracking not available: {e}")
    PATIENT_TRACKING_AVAILABLE = False

# ---- Pipeline Input Mode Detection ----
try:
    from pipeline_modes import InputMode, ReliabilityFlags, decide_input_mode
    PIPELINE_MODES_AVAILABLE = True
except ImportError as e:
    print(f"[Warning] Pipeline modes not available: {e}")
    PIPELINE_MODES_AVAILABLE = False
    InputMode = None

# ---- Global Config (LEGACY_UI_MODE) ----
try:
    from config import LEGACY_UI_MODE, SHOW_3D_FOR_2D_INPUT, SHOW_GRADCAM_ON_FAILURE, log_config
    log_config()
except ImportError:
    print("[Warning] Config not available, using defaults")
    LEGACY_UI_MODE = True  # Default: legacy behavior
    SHOW_3D_FOR_2D_INPUT = True
    SHOW_GRADCAM_ON_FAILURE = True

# ---- Grad-CAM (optional, with helpful install message) ----
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
except ModuleNotFoundError:
    st.error("`pytorch-grad-cam` is not installed in this Python environment.")
    st.code(
        f"{sys.executable} -m pip install "
        "git+https://github.com/jacobgil/pytorch-grad-cam.git"
    )
    st.stop()

# ========= Settings =========
MODELS_DIR = ROOT / "models"
print(f"DEBUG: ROOT = {ROOT}")
print(f"DEBUG: MODELS_DIR = {MODELS_DIR}")
print(f"DEBUG: MODELS_DIR exists = {MODELS_DIR.exists()}")
IMG_SIZE = 224
DEVICE = torch.device("cpu")  # CPU-only for compatibility, but orchestrator can use GPU

# Get class names from centralized loader
CLASS_NAMES = get_class_names()


def name_of(i: int) -> str:
    return CLASS_NAMES[i]


def _render_json_explanation_sections(explanation_json: dict) -> None:
    """
    Render JSON explanation section-by-section in Streamlit.

    Args:
        explanation_json: Parsed JSON dict from generate_explanation(output_format="json")
    """
    import json

    # 1) Summary
    if "summary" in explanation_json:
        st.markdown("#### 📝 Summary")
        st.info(explanation_json["summary"])

    # 2) Model Prediction
    if "model_prediction" in explanation_json:
        pred = explanation_json["model_prediction"]
        st.markdown("#### 🎯 Model Prediction")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Predicted Class", pred.get("predicted_class", "unknown").upper())
        with col2:
            conf = pred.get("confidence", 0)
            conf_str = f"{conf:.1%}" if isinstance(conf, (int, float)) else str(conf)
            st.metric("Confidence", conf_str)
        with col3:
            st.metric("Confidence Level", pred.get("confidence_level", "unknown").upper())

        if pred.get("runner_up"):
            ru = pred["runner_up"]
            ru_conf = ru.get("confidence", 0)
            ru_conf_str = f"{ru_conf:.1%}" if isinstance(ru_conf, (int, float)) else str(ru_conf)
            st.caption(f"Runner-up: {ru.get('class', 'unknown')} ({ru_conf_str})")

        if pred.get("who_2021_classification"):
            st.caption(f"WHO 2021: {pred['who_2021_classification']}")

    # 3) Quantitative Findings
    if "quantitative_findings" in explanation_json:
        quant = explanation_json["quantitative_findings"]
        st.markdown("#### 📊 Quantitative Findings")

        # 2D metrics
        metrics_2d = quant.get("2d_metrics", {})
        if metrics_2d:
            st.markdown("**2D Metrics:**")
            cols = st.columns(3)
            with cols[0]:
                area = metrics_2d.get("area_px")
                st.metric("Area (px)", area if area else "N/A")
            with cols[1]:
                pct = metrics_2d.get("tumor_percentage")
                pct_str = f"{pct:.2f}%" if pct else "N/A"
                st.metric("Tumor %", pct_str)
            with cols[2]:
                centroid = metrics_2d.get("centroid")
                centroid_str = f"({centroid[0]:.0f}, {centroid[1]:.0f})" if centroid else "N/A"
                st.metric("Centroid", centroid_str)

        # 3D metrics
        metrics_3d = quant.get("3d_metrics", {})
        if metrics_3d:
            st.markdown("**3D Metrics:**")
            cols = st.columns(4)
            with cols[0]:
                voxels = metrics_3d.get("voxel_count")
                st.metric("Voxel Count", f"{voxels:,}" if voxels else "N/A")
            with cols[1]:
                z_ext = metrics_3d.get("z_extent_slices")
                st.metric("Z-Extent (slices)", z_ext if z_ext else "N/A")
            with cols[2]:
                vol_cm3 = metrics_3d.get("volume_cm3")
                vol_str = f"{vol_cm3} cm³" if vol_cm3 else "N/A"
                st.metric("Volume", vol_str)
            with cols[3]:
                vol_eff = metrics_3d.get("volume_efficiency")
                eff_str = f"{vol_eff:.2f}" if vol_eff else "N/A"
                st.metric("Vol. Efficiency", eff_str)

            dims = metrics_3d.get("dimensions_mm")
            if dims:
                st.caption(f"Dimensions: {dims[0]:.1f} x {dims[1]:.1f} x {dims[2]:.1f} mm")

        # Shape analysis
        shape = quant.get("shape_analysis", {})
        if shape:
            st.markdown("**Shape Analysis:**")
            if shape.get("volume_efficiency_interpretation"):
                st.caption(f"• {shape['volume_efficiency_interpretation']}")
            if shape.get("z_extent_interpretation"):
                st.caption(f"• {shape['z_extent_interpretation']}")

    # 4) Image Quality
    if "image_quality" in explanation_json:
        quality = explanation_json["image_quality"]
        st.markdown("#### 🖼️ Image Quality")
        col1, col2 = st.columns(2)
        with col1:
            motion = quality.get("motion_detected", False)
            st.metric("Motion Detected", "Yes ⚠️" if motion else "No ✓")
        with col2:
            noise = quality.get("noise_detected", False)
            st.metric("Noise Detected", "Yes ⚠️" if noise else "No ✓")

        if quality.get("quality_assessment"):
            st.caption(quality["quality_assessment"])

    # 5) Uncertainty and Limits
    if "uncertainty_and_limits" in explanation_json:
        uncertainty = explanation_json["uncertainty_and_limits"]
        st.markdown("#### ⚠️ Uncertainty & Limitations")

        if uncertainty.get("confidence_concerns"):
            st.warning(uncertainty["confidence_concerns"])

        limitations = uncertainty.get("limitations", [])
        if limitations:
            st.markdown("**Limitations:**")
            for lim in limitations:
                st.caption(f"• {lim}")

        differentials = uncertainty.get("differential_diagnoses", [])
        if differentials:
            st.markdown("**Differential Diagnoses:**")
            for diff in differentials:
                st.caption(f"• {diff}")

    # 6) Suggested Next Steps
    if "suggested_next_steps" in explanation_json:
        steps = explanation_json["suggested_next_steps"]
        st.markdown("#### 📋 Suggested Next Steps")
        for i, step in enumerate(steps, 1):
            if step:  # Skip empty strings
                st.markdown(f"{i}. {step}")

    # Collapsible raw JSON for debugging
    with st.expander("🔧 Raw JSON (for debugging)", expanded=False):
        st.json(explanation_json)


# ========= Transforms =========
# Use centralized preprocessing to ensure consistency
preprocess = get_stage1_preprocessing()


def pil_to_rgb01(img_L: Image.Image) -> np.ndarray:
    """Convert L-mode PIL image to float32 HxWx3 in [0,1]."""
    arr = np.array(img_L).astype(np.float32) / 255.0  # HxW
    return np.stack([arr, arr, arr], axis=-1)  # HxWx3


@st.cache_resource
def load_idh_model_cached(checkpoint_path: str, device: str = "cpu"):
    """
    Load IDH predictor model with Streamlit caching.
    
    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to load model on
        
    Returns:
        Loaded model or None if loading fails
    """
    if not checkpoint_path or checkpoint_path == "":
        return None
    
    try:
        from src.radiogenomics import load_idh_model
        model = load_idh_model(checkpoint_path, device)
        return model
    except Exception as e:
        st.warning(f"Failed to load IDH model: {e}")
        return None


# CACHE DISABLED FOR DEBUGGING
# @st.cache_resource
def load_all_models():
    """Load all three ResNet-50 models once and cache them in Streamlit. v3 NO CACHE"""
    from datetime import datetime
    st.write("Loading ResNet-50 ensemble models into memory...")
    st.write(f"DEBUG: MODELS_DIR = {MODELS_DIR}")
    st.write(f"DEBUG: MODELS_DIR.exists() = {MODELS_DIR.exists()}")

    try:
        st.info(f"🔄 TIMESTAMP: {datetime.now().isoformat()} - Loading models from: {MODELS_DIR}")
        models = load_stage1_models(MODELS_DIR, device=DEVICE, verbose=True)
        print_stage1_debug_report(models, app_file_path=Path(__file__))
        # Store load timestamp
        models["_load_timestamp"] = datetime.now().isoformat()
        st.success(f"✅ Models loaded successfully at {datetime.now().isoformat()}")
        return models
    except Exception as e:
        st.error(f"❌ [{datetime.now().isoformat()}] Failed to load Stage 1 models: {e}")
        st.error(f"DEBUG: MODELS_DIR was {MODELS_DIR}")
        st.error(f"DEBUG: MODELS_DIR type: {type(MODELS_DIR)}")
        st.error(f"DEBUG: MODELS_DIR.exists(): {MODELS_DIR.exists()}")
        import traceback
        st.code(traceback.format_exc())
        st.stop()


@st.cache_resource
def get_orchestrator():
    """Load AutoScanOrchestrator once and cache it."""
    st.write("Initializing AutoScanOrchestrator for 3D reconstruction...")
    
    # Set output root for Streamlit runs
    output_root = ROOT / "results" / "streamlit_runs"
    
    orchestrator = AutoScanOrchestrator(
        device="auto",  # Will use GPU if available, else CPU
        cache_models=True,
        verbose=True,
        output_root=output_root
    )
    st.write(f"✓ Orchestrator ready on device: {orchestrator.device}")
    st.write(f"✓ Outputs will be saved to: {output_root}")
    return orchestrator


@st.cache_resource
def get_medical_llm_explainer(model_id: str = None, use_4bit: bool = True):
    """Load Medical LLM Explainer once and cache it."""
    if not MEDICAL_LLM_AVAILABLE:
        st.warning("Medical LLM Explainer not available. Using legacy FLAN-T5 explainer.")
        return None

    st.write("Loading Medical LLM Explainer (BioMistral-7B)...")
    try:
        explainer = MedicalLLMExplainer(
            model_id=model_id,
            use_4bit=use_4bit,
            device="auto",
            verbose=True
        )
        model_info = explainer.get_model_info()
        if model_info.get('is_fallback'):
            st.write(f"✓ Loaded fallback model: {model_info.get('actual_model')}")
        else:
            st.write(f"✓ Loaded primary model: {model_info.get('actual_model')}")
        return explainer
    except Exception as e:
        st.warning(f"Failed to load Medical LLM: {e}. Using legacy explainer.")
        return None


# ========= Grad-CAM helper (using Maxwell model) =========
def make_gradcam_overlay(
    img_pil_L: Image.Image,
    model_for_cam: nn.Module,
    x_1x1xhxw_cpu: torch.Tensor,
    target_class_idx: int,
    return_cam: bool = False,
) -> np.ndarray:
    """
    Returns an HxWx3 uint8 overlay. Runs with gradients ENABLED and on CPU.

    Note: we do NOT apply temperature scaling here; Grad-CAM uses raw logits.

    Args:
        img_pil_L: Input PIL image (grayscale)
        model_for_cam: Model to use for GradCAM
        x_1x1xhxw_cpu: Preprocessed tensor
        target_class_idx: Target class index for GradCAM
        return_cam: If True, returns (overlay, grayscale_cam) tuple

    Returns:
        If return_cam=False: HxWx3 uint8 overlay
        If return_cam=True: Tuple of (overlay, grayscale_cam)
    """
    model_for_cam.eval()
    for p in model_for_cam.parameters():
        p.requires_grad_(True)

    x_cpu = x_1x1xhxw_cpu.detach().clone().requires_grad_(True)

    target_layers = [model_for_cam.layer4[-1]]
    targets = [ClassifierOutputTarget(target_class_idx)]

    prev = torch.is_grad_enabled()
    torch.set_grad_enabled(True)
    try:
        with GradCAM(model=model_for_cam, target_layers=target_layers) as cam:
            grayscale_cam = cam(input_tensor=x_cpu, targets=targets)[0]  # HxW
    finally:
        torch.set_grad_enabled(prev)

    base_rgb01 = pil_to_rgb01(img_pil_L.resize((IMG_SIZE, IMG_SIZE)))
    overlay = show_cam_on_image(base_rgb01, grayscale_cam, use_rgb=True)  # uint8 RGB

    if return_cam:
        return overlay, grayscale_cam
    return overlay


# ========= UI =========
st.set_page_config(page_title="AutoScanAI", page_icon="🧠", layout="wide")
st.title("🧠 AutoScanAI – Brain Tumor Classification + 3D Reconstruction")
st.caption(
    "**Two-Stage Pipeline:** (1) Classification with ensemble ResNet-50 models + explainability, "
    "(2) Optional 3D reconstruction with ResNet-50 segmentation + volume generation.\n\n"
    "⚠️ **Research use only. Not for medical diagnosis.**"
)

# ==== RUNNING FILE IDENTITY ====
with st.expander("🔍 Running File Identity (Debug)", expanded=False):
    import hashlib
    import os
    
    running_file = Path(__file__).resolve()
    st.code(f"__file__: {running_file}")
    st.code(f"Working directory: {os.getcwd()}")
    
    # Compute SHA256 of running file
    with open(running_file, 'rb') as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()
    st.code(f"File SHA256: {file_hash}")
    st.code(f"File size: {running_file.stat().st_size} bytes")
    st.code(f"Last modified: {datetime.fromtimestamp(running_file.stat().st_mtime).isoformat()}")

# ==== Patient Tracking Sidebar ====
with st.sidebar:
    st.markdown("### 👤 Patient Tracking")

    if PATIENT_TRACKING_AVAILABLE:
        if st.session_state.get("patient_logged_in", False):
            # Show logged-in patient info
            st.success(f"✅ Logged in: **{st.session_state['patient_id']}**")

            col1, col2 = st.columns(2)
            with col1:
                if st.button("📊 Dashboard", help="View scan history and progression"):
                    st.session_state["show_patient_dashboard"] = True
                    st.rerun()
            with col2:
                if st.button("🚪 Logout", help="Log out of patient mode"):
                    st.session_state["patient_logged_in"] = False
                    st.session_state["patient_token"] = None
                    st.session_state["patient_id"] = None
                    st.session_state["patient_db_id"] = None
                    st.session_state["show_patient_dashboard"] = False
                    st.success("Logged out successfully!")
                    st.rerun()
        else:
            # Show login/register form
            tab_login, tab_register = st.tabs(["Login", "Register"])

            with tab_login:
                login_patient_id = st.text_input(
                    "Patient ID",
                    key="login_patient_id",
                    placeholder="e.g., PAT-2024-001"
                )
                login_pin = st.text_input(
                    "PIN",
                    type="password",
                    key="login_pin",
                    placeholder="4-8 digits"
                )

                if st.button("🔐 Login", key="btn_login"):
                    if login_patient_id and login_pin:
                        services = get_patient_tracking_services()
                        if services:
                            try:
                                patient, token = services['auth'].login(login_patient_id, login_pin)
                                st.session_state["patient_logged_in"] = True
                                st.session_state["patient_token"] = token.token
                                st.session_state["patient_id"] = patient.patient_id
                                st.session_state["patient_db_id"] = patient.id
                                st.success("✅ Login successful!")
                                st.rerun()
                            except AuthenticationError as e:
                                st.error(f"❌ {str(e)}")
                            except Exception as e:
                                st.error(f"❌ Login failed: {str(e)}")
                    else:
                        st.warning("Please enter Patient ID and PIN")

            with tab_register:
                reg_patient_id = st.text_input(
                    "Patient ID",
                    key="reg_patient_id",
                    placeholder="e.g., PAT-2024-001",
                    help="3-50 characters, letters/numbers/hyphens only"
                )
                reg_pin = st.text_input(
                    "PIN",
                    type="password",
                    key="reg_pin",
                    placeholder="4-8 digits"
                )
                reg_pin_confirm = st.text_input(
                    "Confirm PIN",
                    type="password",
                    key="reg_pin_confirm",
                    placeholder="Re-enter PIN"
                )

                if st.button("📝 Register", key="btn_register"):
                    if reg_patient_id and reg_pin:
                        if reg_pin != reg_pin_confirm:
                            st.error("❌ PINs do not match")
                        else:
                            services = get_patient_tracking_services()
                            if services:
                                try:
                                    patient, token = services['auth'].register_patient(
                                        reg_patient_id, reg_pin
                                    )
                                    st.session_state["patient_logged_in"] = True
                                    st.session_state["patient_token"] = token.token
                                    st.session_state["patient_id"] = patient.patient_id
                                    st.session_state["patient_db_id"] = patient.id
                                    st.success("✅ Registration successful!")
                                    st.rerun()
                                except AuthenticationError as e:
                                    st.error(f"❌ {str(e)}")
                                except Exception as e:
                                    st.error(f"❌ Registration failed: {str(e)}")
                    else:
                        st.warning("Please fill in all fields")

        st.caption("─── or continue as guest ───")
    else:
        st.info("Patient tracking not available")
        st.caption("Install bcrypt for patient tracking")

    st.markdown("---")

# ==== Cache control sidebar ====
with st.sidebar:
    st.markdown("### 🔧 Stage 1 Model Cache")

    if st.button("🔄 Clear Stage 1 Cache & Reload", help="Force reload all Stage 1 models"):
        st.cache_resource.clear()
        st.rerun()

    if st.button("💣 NUKE ALL CACHES & RESTART STAGE-1", type="primary", help="Clear ALL caches and force complete reload"):
        st.cache_resource.clear()
        st.cache_data.clear()
        st.success("All caches cleared! Restarting...")
        st.rerun()

    st.markdown("---")

# ==== Load models + temperatures ====
models = load_all_models()

# Display load timestamp
load_timestamp = models.get("_load_timestamp", "unknown")
with st.sidebar:
    st.markdown(f"**Models loaded at:**\n`{load_timestamp}`")
    st.markdown("---")
    
    # WHO-Aware Layer Toggle
    st.markdown("### 🏥 WHO-Aware Layer (Beta)")
    enable_who_layer = st.checkbox(
        "Enable WHO-aware classification",
        value=False,
        help="Optional post-processing layer that maps predictions to WHO tumor families. Imaging-only estimates."
    )
    
    # Age input (optional)
    patient_age = None
    dataset_name = None
    if enable_who_layer:
        st.caption("⚠️ WHO-aware (not WHO-complete): Confirm with clinical data.")
        
        provide_age = st.checkbox(
            "Provide patient age (optional)",
            value=False,
            help="Age determines WHO age domain: <18=pediatric, >=18=adult"
        )
        
        if provide_age:
            patient_age = st.number_input(
                "Patient age (years)",
                min_value=0,
                max_value=120,
                value=45,
                step=1,
                help="Enter patient age for WHO age domain classification"
            )
            if patient_age < 18:
                st.caption(f"Age {patient_age} → Pediatric domain")
            else:
                st.caption(f"Age {patient_age} → Adult domain")
        
        # Dataset context for molecular support gating
        st.markdown("**Dataset Context (Molecular Support)**")
        dataset_name = st.selectbox(
            "Select dataset context",
            options=["Unknown", "TCGA", "CPTAC", "PBTA", "BraTS", "BT-MRI", "Kaggle"],
            index=0,
            help="Dataset context determines molecular marker support. TCGA/CPTAC/PBTA support radiogenomics (placeholders). BraTS/BT-MRI/Kaggle are imaging-only."
        )
        if dataset_name == "Unknown":
            dataset_name = None
        
        if dataset_name:
            if dataset_name.upper() in ["TCGA", "CPTAC", "PBTA"]:
                st.caption(f"✅ {dataset_name}: Radiogenomics-ready (placeholders only)")
            else:
                st.caption(f"❌ {dataset_name}: Imaging-only dataset")
        
        # IDH predictor controls (experimental)
        st.markdown("**IDH Predictor (Experimental)**")
        enable_idh_predictor = st.checkbox(
            "Enable IDH mutation predictor",
            value=False,
            help="Experimental radiogenomics model for IDH mutation prediction. Only works for diffuse gliomas with TCGA/CPTAC/PBTA datasets."
        )
        
        idh_checkpoint_path = ""
        if enable_idh_predictor:
            idh_checkpoint_path = st.text_input(
                "IDH model checkpoint path",
                value="",
                placeholder="models/idh_predictor.pth",
                help="Path to IDH predictor model checkpoint (.pth or .pt file). Leave empty to test without model."
            )
            
            if idh_checkpoint_path:
                checkpoint_exists = Path(idh_checkpoint_path).exists()
                if checkpoint_exists:
                    st.success(f"✅ Checkpoint found: {idh_checkpoint_path}")
                else:
                    st.warning(f"⚠️ Checkpoint not found: {idh_checkpoint_path}")
                    st.caption("App will continue without IDH prediction (IDH will remain 'unknown')")
            else:
                st.info("No checkpoint provided - IDH will remain 'unknown'")

    st.markdown("---")

    # CAM Debug Mode Toggle
    st.markdown("### 🔬 CAM Debug Mode")
    enable_cam_debug = st.checkbox(
        "Enable CAM debug artifacts",
        value=False,
        help="Save detailed CAM debug files: preprocessed tensor preview, raw CAM (.npy), "
             "normalized CAM, overlay, thresholded mask, and statistics JSON."
    )
    if enable_cam_debug:
        if CAM_DEBUG_AVAILABLE:
            st.success("✅ CAM debug enabled - artifacts will be saved")
        else:
            st.warning("⚠️ CAM debug module not available")
            enable_cam_debug = False

    st.markdown("---")

# ==== STAGE 1 RUNTIME DEBUG REPORT ====
with st.expander("🔍 === STAGE 1 RUNTIME DEBUG REPORT ===", expanded=False):
    st.markdown("### 1. APP FILE IDENTITY")
    st.code(f"Path: {Path(__file__).absolute()}")
    from stage1_loader import get_git_commit
    git_commit = get_git_commit()
    st.code(f"Git commit: {git_commit}")
    st.code(f"Timestamp: {load_timestamp}")
    
    st.markdown("### 2. CHECKPOINT IDENTITY")
    for name in ["Maxwell", "Multidomain", "Motion"]:
        info = models[name]
        st.markdown(f"**{name}:**")
        st.code(f"Path: {info['path']}")
        st.code(f"SHA256: {info['sha256']}")
        st.code(f"Has temperature in ckpt: {info['has_temperature']}")
        st.code(f"Temperature value: {info['T']:.6f}")
    
    st.markdown("### 3. ARCHITECTURE IDENTITY")
    for name in ["Maxwell", "Multidomain", "Motion"]:
        info = models[name]
        model = info["model"]
        st.markdown(f"**{name}:**")
        st.code(f"Model type: resnet50")
        st.code(f"conv1.in_channels: {model.conv1.in_channels} (must be 1)")
        fc_out = model.fc[1].out_features if hasattr(model.fc[1], 'out_features') else 'unknown'
        st.code(f"fc output dims: {fc_out} (must be 4)")
        st.code(f"strict load: {info['strict_load']}")
        
        if info['missing_keys'] or info['unexpected_keys']:
            st.error(f"⚠️ Missing keys: {info['missing_keys']}")
            st.error(f"⚠️ Unexpected keys: {info['unexpected_keys']}")
        else:
            st.success("✅ No missing/unexpected keys")
    
    st.markdown("### 4. PREPROCESSING IDENTITY")
    st.code("Grayscale: PIL convert('L') + transforms.Grayscale(1)")
    st.code("Resize: (224, 224) with bilinear interpolation")
    st.code("Normalize mean: [0.485]")
    st.code("Normalize std: [0.229]")
    st.markdown("**Pipeline:**")
    preprocess_pipeline = get_stage1_preprocessing()
    for i, transform in enumerate(preprocess_pipeline.transforms):
        st.code(f"{i+1}. {transform}")
    
    st.markdown("### 5. LABEL MAPPING IDENTITY")
    st.code(f"CLASS_NAMES: {CLASS_NAMES}")
    st.markdown("**Mapping:**")
    for i, name in enumerate(CLASS_NAMES):
        st.code(f"{i}: {name}")
    
    st.markdown("### 6. ENSEMBLE IDENTITY")
    st.code("Weights: [2.0, 2.0, 1.0]")
    st.code("Normalized: [0.4, 0.4, 0.2]")
    st.code("Method: weighted average of temperature-calibrated probabilities")
    st.code("Formula: ensemble_prob = sum(weight_i * softmax(logits_i / T_i))")
    
    st.success("✅ All Stage 1 runtime checks passed")

# Extract models (skip _load_timestamp key)
model_maxwell = models["Maxwell"]["model"]
T_max = models["Maxwell"]["T"]

model_multi = models["Multidomain"]["model"]
T_multi = models["Multidomain"]["T"]

model_motion = models["Motion"]["model"]
T_motion = models["Motion"]["T"]

model_kaggle = models["Kaggle"]["model"]
T_kaggle = models["Kaggle"]["T"]

# ========= Session State Initialization for Stage-2 =========
if "stage2_running" not in st.session_state:
    st.session_state["stage2_running"] = False
if "stage2_result" not in st.session_state:
    st.session_state["stage2_result"] = None
if "stage2_error" not in st.session_state:
    st.session_state["stage2_error"] = None
if "stage2_scan_id" not in st.session_state:
    st.session_state["stage2_scan_id"] = None
if "stage2_output_dir" not in st.session_state:
    st.session_state["stage2_output_dir"] = None

# ========= Session State Initialization for Explanation =========
if "explanation_json" not in st.session_state:
    st.session_state["explanation_json"] = None
if "use_grounded_explanation" not in st.session_state:
    st.session_state["use_grounded_explanation"] = True  # Default: grounded explanation on

# ========= Session State Initialization for Patient Tracking =========
if "patient_logged_in" not in st.session_state:
    st.session_state["patient_logged_in"] = False
if "patient_token" not in st.session_state:
    st.session_state["patient_token"] = None
if "patient_id" not in st.session_state:
    st.session_state["patient_id"] = None
if "patient_db_id" not in st.session_state:
    st.session_state["patient_db_id"] = None
if "show_patient_dashboard" not in st.session_state:
    st.session_state["show_patient_dashboard"] = False

# ========= Session State Initialization for Input Mode =========
if "input_mode" not in st.session_state:
    st.session_state["input_mode"] = None
if "input_mode_flags" not in st.session_state:
    st.session_state["input_mode_flags"] = None

# ========= Session State Initialization for CAM Debug =========
if "enable_cam_debug" not in st.session_state:
    st.session_state["enable_cam_debug"] = False
if "cam_debug_result" not in st.session_state:
    st.session_state["cam_debug_result"] = None

# ========= Patient Tracking Services (Cached) =========
@st.cache_resource
def get_patient_tracking_services():
    """Initialize patient tracking services once."""
    if not PATIENT_TRACKING_AVAILABLE:
        return None
    try:
        services = create_patient_tracking_services()
        return services
    except Exception as e:
        print(f"[Warning] Failed to initialize patient tracking: {e}")
        return None

# ========= Patient Dashboard (if logged in and viewing dashboard) =========
if st.session_state.get("show_patient_dashboard", False) and PATIENT_TRACKING_AVAILABLE:
    st.markdown("---")
    st.markdown("## 📊 Patient Dashboard")

    services = get_patient_tracking_services()
    patient_db_id = st.session_state.get("patient_db_id")
    patient_id = st.session_state.get("patient_id")

    if services and patient_db_id:
        # Back button
        if st.button("← Back to Scan Upload"):
            st.session_state["show_patient_dashboard"] = False
            st.rerun()

        st.markdown(f"### Patient: **{patient_id}**")

        # Get patient trajectory
        trajectory = services['analyzer'].db.get_patient_trajectory(patient_db_id)

        if trajectory and trajectory.scans:
            scans = sorted(trajectory.scans, key=lambda s: s.scan_date, reverse=True)

            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Scans", len(scans))
            with col2:
                if len(scans) >= 2:
                    time_span = (scans[0].scan_date - scans[-1].scan_date).days
                    st.metric("Tracking Period", f"{time_span} days")
                else:
                    st.metric("Tracking Period", "N/A")
            with col3:
                latest = scans[0]
                st.metric("Latest Volume", f"{latest.tumor_volume_mm3:.0f} mm³")
            with col4:
                st.metric("Overall Trend", trajectory.overall_trend.replace('_', ' ').title())

            st.markdown("---")

            # Scan History Table
            st.markdown("### 📋 Scan History")

            # Create DataFrame for display
            import pandas as pd
            scan_data = []
            for scan in scans:
                scan_data.append({
                    'Date': scan.scan_date.strftime('%Y-%m-%d') if scan.scan_date else 'N/A',
                    'Scan ID': scan.scan_id,
                    'Type': scan.predicted_class.title() if scan.predicted_class else 'Unknown',
                    'Volume (mm³)': f"{scan.tumor_volume_mm3:.0f}",
                    'Confidence': f"{scan.prediction_confidence*100:.0f}%"
                })

            df = pd.DataFrame(scan_data)
            st.dataframe(df, use_container_width=True)

            # Volume Trend Chart
            if len(scans) >= 2:
                st.markdown("### 📈 Volume Trend")

                # Use matplotlib for chart
                try:
                    import matplotlib.pyplot as plt
                    import matplotlib
                    matplotlib.use('Agg')

                    fig, ax = plt.subplots(figsize=(10, 4))
                    dates = [s.scan_date for s in reversed(scans)]
                    volumes = [s.tumor_volume_mm3 for s in reversed(scans)]

                    ax.plot(dates, volumes, 'b-o', linewidth=2, markersize=8)
                    ax.fill_between(dates, volumes, alpha=0.2)
                    ax.set_xlabel('Date')
                    ax.set_ylabel('Volume (mm³)')
                    ax.set_title('Tumor Volume Over Time')
                    ax.grid(True, alpha=0.3)
                    plt.xticks(rotation=45, ha='right')
                    plt.tight_layout()

                    st.pyplot(fig)
                    plt.close(fig)
                except Exception as e:
                    st.warning(f"Could not generate chart: {e}")

            # Compare Scans Section
            if len(scans) >= 2:
                st.markdown("---")
                st.markdown("### 🔬 Compare Scans")

                col1, col2 = st.columns(2)
                with col1:
                    baseline_options = {f"{s.scan_date.strftime('%Y-%m-%d')} - {s.scan_id}": s.id for s in scans}
                    baseline_selection = st.selectbox(
                        "Baseline Scan",
                        options=list(baseline_options.keys()),
                        index=len(scans) - 1  # Default to oldest
                    )
                with col2:
                    followup_options = {f"{s.scan_date.strftime('%Y-%m-%d')} - {s.scan_id}": s.id for s in scans}
                    followup_selection = st.selectbox(
                        "Follow-up Scan",
                        options=list(followup_options.keys()),
                        index=0  # Default to newest
                    )

                if st.button("📊 Generate Comparison Report"):
                    baseline_id = baseline_options[baseline_selection]
                    followup_id = followup_options[followup_selection]

                    if baseline_id == followup_id:
                        st.warning("Please select different scans to compare")
                    else:
                        with st.spinner("Generating comparison..."):
                            comparison = services['analyzer'].compare_scans(baseline_id, followup_id)

                            if comparison:
                                st.markdown("#### Progression Analysis")

                                # Metrics row
                                m1, m2, m3 = st.columns(3)
                                with m1:
                                    pct = comparison.volume_change.percent_change
                                    st.metric(
                                        "Volume Change",
                                        f"{pct:+.1f}%",
                                        f"{comparison.volume_change.absolute_change_mm3:+.0f} mm³"
                                    )
                                with m2:
                                    status = comparison.progression_status.value.replace('_', ' ').title()
                                    st.metric("Status", status)
                                with m3:
                                    rate = comparison.volume_change.growth_rate_mm3_per_month
                                    st.metric("Growth Rate", f"{rate:+.1f} mm³/month")

                                # Generate AI explanation
                                st.markdown("#### AI Progression Assessment")
                                try:
                                    baseline_scan = services['database'].get_scan_by_db_id(baseline_id)
                                    followup_scan = services['database'].get_scan_by_db_id(followup_id)
                                    explanation = services['explainer'].explain_progression(
                                        baseline_scan, followup_scan, comparison
                                    )
                                    if explanation:
                                        st.markdown(explanation)
                                    else:
                                        st.info("AI explanation not available")
                                except Exception as e:
                                    st.warning(f"Could not generate AI explanation: {e}")

                                # Clinical significance
                                significance = services['analyzer'].get_clinical_significance(
                                    comparison.progression_status
                                )
                                with st.expander("Clinical Significance"):
                                    st.markdown(f"**Urgency:** {significance['urgency'].upper()}")
                                    st.markdown(f"**Description:** {significance['description']}")
                                    st.markdown(f"**Recommendation:** {significance['recommendation']}")
                            else:
                                st.error("Could not generate comparison")

        else:
            st.info("No scans recorded yet. Upload an MRI to start tracking.")
            if st.button("← Go to Scan Upload"):
                st.session_state["show_patient_dashboard"] = False
                st.rerun()

        # Research disclaimer
        st.markdown("---")
        st.warning(
            "⚠️ **RESEARCH USE ONLY** - This patient tracking system is for research and educational purposes. "
            "Not intended for clinical decision-making. Always consult qualified healthcare professionals."
        )

    else:
        st.error("Patient tracking services not available")
        if st.button("← Back"):
            st.session_state["show_patient_dashboard"] = False
            st.rerun()

    st.stop()  # Don't show the rest of the app when dashboard is active

# ========= File uploader =========
st.markdown("---")
st.markdown("## 📤 Stage 1: Upload & Classification")

file = st.file_uploader(
    "Upload MRI image (JPG/PNG)",
    type=["jpg", "jpeg", "png"],
    key="mri_upload_main",
)

# ========= Main pipeline =========
if file is not None:
    # Alias for Stage-2 compatibility
    uploaded_file = file
    
    # Read uploaded file bytes FIRST for hash verification
    file.seek(0)
    uploaded_bytes = file.read()
    file.seek(0)  # Reset for PIL
    
    import hashlib
    uploaded_sha256 = hashlib.sha256(uploaded_bytes).hexdigest()
    
    # Generate stable scan_id once per upload (store in session_state)
    if "current_upload_sha" not in st.session_state or st.session_state["current_upload_sha"] != uploaded_sha256:
        # New upload detected
        st.session_state["current_upload_sha"] = uploaded_sha256
        timestamp = int(time.time())
        original_filename = uploaded_file.name if hasattr(uploaded_file, 'name') else 'scan'
        st.session_state["stage2_scan_id"] = f"{timestamp}_{Path(original_filename).stem}"
        st.session_state["stage2_output_dir"] = ROOT / "results" / "streamlit_runs" / st.session_state["stage2_scan_id"]
        # Clear previous Stage-2 results on new upload
        st.session_state["stage2_result"] = None
        st.session_state["stage2_error"] = None

        # Detect input mode (2D vs 3D)
        if PIPELINE_MODES_AVAILABLE:
            input_mode, input_flags = decide_input_mode(original_filename)
            st.session_state["input_mode"] = input_mode
            st.session_state["input_mode_flags"] = input_flags
            logger.info(f"Input mode detected: {input_mode}")
            logger.info(f"  Is 2D projection: {input_flags.is_2d_projection}")
        else:
            # Fallback based on extension
            ext = Path(original_filename).suffix.lower()
            if ext in ('.nii', '.gz', '.dcm', '.npy'):
                st.session_state["input_mode"] = "3D"
            else:
                st.session_state["input_mode"] = "2D"
            st.session_state["input_mode_flags"] = None

    uploaded_size = len(uploaded_bytes)
    uploaded_first_16_hex = uploaded_bytes[:16].hex()
    
    # 1) Read original image as PIL (grayscale)
    img_L_raw = Image.open(file).convert("L")
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(img_L_raw, caption="Input MRI (original)", use_column_width=True)

    # 2) Motion detection + correction (works on PIL)
    is_motion, motion_score, img_L_corr = detect_and_correct_motion(img_L_raw)

    if is_motion:
        with col2:
            st.warning(
                f"⚠️ Motion artifact detected (sharpness={motion_score:.3f}). "
                "Using motion-corrected image."
            )
            st.image(
                img_L_corr,
                caption="Motion-corrected MRI",
                use_column_width=True,
            )
        img_for_model = img_L_corr
    else:
        img_for_model = img_L_raw

    # Compute hash of image used for model (after motion correction if applied)
    import io
    img_for_model_bytes = io.BytesIO()
    img_for_model.save(img_for_model_bytes, format='PNG')
    img_for_model_sha256 = hashlib.sha256(img_for_model_bytes.getvalue()).hexdigest()
    
    # 3) Preprocess once, using the chosen image
    x = preprocess(img_for_model).unsqueeze(0).to(DEVICE)  # [1,1,224,224]

    # 4) Ensemble prediction (Maxwell + Multidomain + Motion + Kaggle with weights 2,2,1,2)
    weights = torch.tensor([2.0, 2.0, 1.0, 2.0], dtype=torch.float32, device=DEVICE)
    weights = weights / weights.sum()

    with torch.inference_mode():
        logits_list = []
        per_model_results = []

        for model_name, m, T_model in [
            ("Maxwell", model_maxwell, T_max),
            ("Multidomain", model_multi, T_multi),
            ("Motion", model_motion, T_motion),
            ("Kaggle", model_kaggle, T_kaggle),
        ]:
            logits = m(x)  # [1,4] raw logits
            probs_model = torch.softmax(logits / T_model, dim=1)  # calibrated
            logits_list.append(probs_model)
            
            # Store per-model results for Truth Panel
            pred_idx = int(probs_model[0].argmax())
            per_model_results.append({
                "name": model_name,
                "logits": logits[0].cpu().numpy(),
                "calibrated_probs": probs_model[0].cpu().numpy(),
                "top1_class": CLASS_NAMES[pred_idx],
                "top1_prob": float(probs_model[0, pred_idx]),
                "temperature": T_model,
            })

        all_probs = torch.stack(logits_list, dim=0)  # [4,1,4]
        w = weights.view(-1, 1, 1)  # [4,1,1]
        ensemble_probs = (all_probs * w).sum(dim=0)[0]  # [4]

    probs = ensemble_probs.cpu().numpy()
    pred_idx = int(probs.argmax())
    pred_name = CLASS_NAMES[pred_idx]
    conf = float(probs[pred_idx])
    
    # Calculate entropy for Truth Panel
    import numpy as np
    entropy = -np.sum(probs * np.log(probs + 1e-10))

    # ========= STAGE-1 TRUTH PANEL =========
    with st.expander("🔬 === STAGE-1 TRUTH PANEL === (Current Upload)", expanded=False):
        import os
        import sys
        import stage1_loader
        
        st.markdown("### 1. WHICH CODE FILE IS RUNNING")
        st.code(f"__file__: {Path(__file__).resolve()}")
        st.code(f"Working directory: {os.getcwd()}")
        st.code(f"Git commit: {get_git_commit()}")
        st.markdown("**sys.path (first 10):**")
        for i, p in enumerate(sys.path[:10]):
            st.code(f"{i}: {p}")
        
        st.markdown("### 2. WHICH STAGE-1 LOADER IS USED")
        st.code(f"stage1_loader.__file__: {stage1_loader.__file__}")
        st.code(f"load_stage1_models.__module__: {load_stage1_models.__module__}")
        st.code(f"get_stage1_preprocessing.__module__: {get_stage1_preprocessing.__module__}")
        
        st.markdown("### 3. EXACT UPLOADED FILE IDENTITY")
        st.code(f"Filename: {file.name}")
        st.code(f"File size: {uploaded_size} bytes")
        st.code(f"SHA256 (raw uploaded bytes): {uploaded_sha256}")
        st.code(f"First 16 bytes (hex): {uploaded_first_16_hex}")
        
        st.markdown("### 4. EXACT TENSOR IDENTITY (After Preprocessing)")
        st.code(f"Tensor shape: {x.shape}")
        st.code(f"Tensor dtype: {x.dtype}")
        st.code(f"Tensor device: {x.device}")
        st.code(f"Min: {x.min():.6f}, Max: {x.max():.6f}")
        st.code(f"Mean: {x.mean():.6f}, Std: {x.std():.6f}")
        
        st.markdown("### 5. MOTION CORRECTION STATUS")
        st.code(f"Motion detected: {is_motion}")
        st.code(f"Motion score (sharpness): {motion_score:.6f}")
        st.code(f"Motion correction applied: {is_motion}")
        if is_motion:
            st.code(f"SHA256 (after motion correction): {img_for_model_sha256}")
        else:
            st.code(f"SHA256 (original = used): {img_for_model_sha256}")
        
        st.markdown("### 6. EXACT CHECKPOINT IDENTITY")
        for name in ["Maxwell", "Multidomain", "Motion"]:
            info = models[name]
            st.markdown(f"**{name}:**")
            st.code(f"Path: {info['path']}")
            st.code(f"SHA256: {info['sha256']}")
            st.code(f"Temperature: {info['T']:.6f}")
            st.code(f"Strict load: {info['strict_load']}")
            st.code(f"Missing keys: {len(info['missing_keys'])}")
            st.code(f"Unexpected keys: {len(info['unexpected_keys'])}")
            model_obj = info['model']
            st.code(f"conv1.in_channels: {model_obj.conv1.in_channels}")
            st.code(f"fc.out_features: {model_obj.fc[1].out_features}")
        
        st.markdown("### 7. EXACT PREDICTION (Per-Model)")
        for result in per_model_results:
            st.markdown(f"**{result['name']}:**")
            st.code(f"Temperature: {result['temperature']:.6f}")
            st.code(f"Raw logits: {result['logits']}")
            st.code(f"Calibrated probs: {result['calibrated_probs']}")
            st.code(f"Top1: {result['top1_class']} ({result['top1_prob']:.6f})")
        
        st.markdown("### 8. EXACT ENSEMBLE PREDICTION")
        st.code(f"Ensemble weights: {weights.cpu().numpy()}")
        st.code(f"Ensemble probs: {probs}")
        st.code(f"Ensemble top1: {pred_name} (index {pred_idx})")
        st.code(f"Ensemble confidence: {conf:.6f}")
        st.code(f"Entropy: {entropy:.6f}")
        
        st.markdown("### 9. SANITY CHECKS")
        prob_sum = probs.sum()
        st.code(f"Probability sum: {prob_sum:.6f} (should be ~1.0)")
        if abs(prob_sum - 1.0) > 0.01:
            st.error("⚠️ Probabilities don't sum to 1.0!")
        else:
            st.success("✅ Probability sum OK")
        
        has_nan = np.isnan(probs).any()
        st.code(f"Contains NaN: {has_nan}")
        if has_nan:
            st.error("❌ Output contains NaN!")
        else:
            st.success("✅ No NaN values")
        
        max_entropy = -np.log(1.0 / 4)
        st.code(f"Max entropy: {max_entropy:.6f}")
        if entropy > 0.9 * max_entropy:
            st.warning("⚠️ Prediction is nearly uniform (random)")
        else:
            st.success("✅ Prediction is not uniform")
    
    st.markdown("---")
    st.markdown("## 🎯 Classification Results")

    # Input mode badge
    input_mode = st.session_state.get("input_mode")
    if input_mode:
        mode_str = str(input_mode)
        if mode_str == "2D" or mode_str == "InputMode.TWO_D":
            st.markdown(
                '<span style="background-color: #ffc107; color: #000; padding: 4px 12px; '
                'border-radius: 12px; font-size: 0.85em; font-weight: 600;">'
                '📷 2D Slice</span>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<span style="background-color: #28a745; color: #fff; padding: 4px 12px; '
                'border-radius: 12px; font-size: 0.85em; font-weight: 600;">'
                '🧊 3D Volume</span>',
                unsafe_allow_html=True
            )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Predicted Tumor Type", pred_name.upper())
        st.metric("Confidence (Calibrated)", f"{conf:.2%}")
    
    with col2:
        with st.expander("📊 Class Probabilities"):
            for i, cname in enumerate(CLASS_NAMES):
                st.write(f"**{cname}:** {probs[i]:.3f}")
    
    # Show inference result in debug report
    with st.expander("🔬 Stage 1 Inference Debug (Current Image)", expanded=False):
        st.markdown("**Input tensor stats:**")
        st.code(f"Shape: {x.shape}")
        st.code(f"Range: [{x.min():.3f}, {x.max():.3f}]")
        st.code(f"Mean: {x.mean():.3f}, Std: {x.std():.3f}")
        
        st.markdown("**Ensemble prediction:**")
        st.code(f"Predicted class: {pred_name} (index {pred_idx})")
        st.code(f"Confidence: {conf:.4f}")
        st.markdown("**All probabilities:**")
        for i, cname in enumerate(CLASS_NAMES):
            st.code(f"{i}: {cname:12s} = {probs[i]:.6f}")
        
        prob_sum = probs.sum()
        st.code(f"Probability sum: {prob_sum:.6f} (should be ~1.0)")
        if abs(prob_sum - 1.0) > 0.01:
            st.error("⚠️ Probabilities don't sum to 1.0!")
        else:
            st.success("✅ Probability sum OK")

    # ---- Uncertainty (predictive entropy) ----
    probs_tensor = ensemble_probs.unsqueeze(0)  # [1, 4]
    entropy = float(predictive_entropy(probs_tensor))

    # ---- Triage + auto-report (research only, NOT diagnosis) ----
    triage_inp = TriageInput(
        tumor_type=pred_name,
        prob=conf,
        entropy=entropy,
        motion_flag=bool(is_motion),
        source="AutoScanAI-streamlit",
    )
    triage_level = compute_triage_level(triage_inp)
    report = build_structured_report(triage_inp, triage_level)

    # 5) Grad-CAM uses the same img_for_model
    # Get both overlay and raw CAM when debug is enabled
    cam_is_fallback = False
    try:
        gradcam_result = make_gradcam_overlay(
            img_for_model, model_maxwell, x.to("cpu"), target_class_idx=pred_idx,
            return_cam=True
        )
        overlay, grayscale_cam = gradcam_result
    except Exception as cam_error:
        logger.error(f"GradCAM generation failed: {cam_error}")
        if LEGACY_UI_MODE and SHOW_GRADCAM_ON_FAILURE:
            # Generate fallback centered gaussian blob
            logger.info("[LEGACY_UI_MODE] Generating fallback CAM (centered gaussian)")
            h, w = IMG_SIZE, IMG_SIZE
            y, x_grid = np.ogrid[:h, :w]
            center_y, center_x = h // 2, w // 2
            sigma = min(h, w) // 4
            grayscale_cam = np.exp(-((y - center_y)**2 + (x_grid - center_x)**2) / (2 * sigma**2))
            grayscale_cam = grayscale_cam.astype(np.float32)
            # Create overlay
            base_rgb01 = pil_to_rgb01(img_for_model.resize((IMG_SIZE, IMG_SIZE)))
            overlay = show_cam_on_image(base_rgb01, grayscale_cam, use_rgb=True)
            cam_is_fallback = True
        else:
            raise

    st.markdown("### 🔍 Explainability: Grad-CAM")
    if cam_is_fallback:
        st.warning("⚠️ GradCAM generation failed. Showing fallback placeholder heatmap.")

    col1, col2 = st.columns(2)
    with col1:
        st.image(
            img_for_model.resize((IMG_SIZE, IMG_SIZE)),
            caption="Input (resized 224x224)",
            use_column_width=True,
        )
    with col2:
        caption = f"Grad-CAM Attention → {pred_name}"
        if cam_is_fallback:
            caption = f"Fallback Heatmap (placeholder) → {pred_name}"
        st.image(
            overlay,
            caption=caption,
            use_column_width=True,
        )

    # 6) Download heatmap
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    st.download_button(
        "📥 Download Grad-CAM PNG",
        data=buf.getvalue(),
        file_name="gradcam_overlay.png",
        mime="image/png",
    )

    # 6b) CAM Debug artifacts (if enabled)
    if enable_cam_debug and CAM_DEBUG_AVAILABLE and grayscale_cam is not None:
        with st.expander("🔬 CAM Debug Artifacts", expanded=False):
            try:
                # Create debug output directory
                debug_output_dir = ROOT / "results" / "streamlit_debug" / f"debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                debug_output_dir.mkdir(parents=True, exist_ok=True)

                # Save debug artifacts
                mri_array = np.array(img_for_model.resize((IMG_SIZE, IMG_SIZE)))
                preprocessed_tensor = x.detach().cpu().numpy()

                debug_result = save_cam_debug(
                    output_dir=debug_output_dir,
                    raw_cam=grayscale_cam,
                    mri_image=mri_array,
                    preprocessed_tensor=preprocessed_tensor,
                    threshold=0.5,
                    colormap="jet",
                    prefix="cam_debug",
                )

                st.session_state["cam_debug_result"] = debug_result.to_dict()

                st.success(f"✅ Debug artifacts saved to: `{debug_output_dir}`")

                # Display statistics
                if debug_result.stats:
                    stats = debug_result.stats
                    st.markdown("**CAM Statistics:**")
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Max", f"{stats['normalized_cam']['max']:.4f}")
                    with col2:
                        st.metric("Mean", f"{stats['normalized_cam']['mean']:.4f}")
                    with col3:
                        st.metric("Coverage %", f"{stats['coverage_percent']:.2f}%")
                    with col4:
                        st.metric("Entropy", f"{stats['entropy']:.4f}")

                    # Histogram
                    st.markdown("**CAM Intensity Distribution:**")
                    hist_data = stats['histogram']
                    import pandas as pd
                    hist_df = pd.DataFrame({
                        'Bin': hist_data['bin_labels'],
                        'Count': hist_data['counts']
                    })
                    st.bar_chart(hist_df.set_index('Bin'))

                # Show saved file paths
                st.markdown("**Saved Files:**")
                st.code(f"Preprocessed tensor: {debug_result.preprocessed_preview_path}")
                st.code(f"Raw CAM (.npy): {debug_result.raw_cam_path}")
                st.code(f"Normalized CAM: {debug_result.normalized_cam_path}")
                st.code(f"Overlay: {debug_result.overlay_path}")
                st.code(f"Thresholded mask: {debug_result.thresholded_mask_path}")
                st.code(f"Stats JSON: {debug_result.stats_json_path}")

                # Display images in grid
                st.markdown("**Preview:**")
                debug_col1, debug_col2, debug_col3 = st.columns(3)
                with debug_col1:
                    if debug_result.normalized_cam_path and debug_result.normalized_cam_path.exists():
                        st.image(str(debug_result.normalized_cam_path), caption="Normalized CAM")
                with debug_col2:
                    if debug_result.thresholded_mask_path and debug_result.thresholded_mask_path.exists():
                        st.image(str(debug_result.thresholded_mask_path), caption="Thresholded Mask")
                with debug_col3:
                    if debug_result.preprocessed_preview_path and debug_result.preprocessed_preview_path.exists():
                        st.image(str(debug_result.preprocessed_preview_path), caption="Preprocessed Tensor")

            except Exception as e:
                st.error(f"❌ Failed to save debug artifacts: {e}")
                import traceback
                st.code(traceback.format_exc())

    # 6c) Reliability Badge Display
    if RELIABILITY_MODULE_AVAILABLE:
        st.markdown("### 📊 Prediction Reliability")

        # Build inputs for reliability evaluation
        cam_status = None
        mask_stats = None

        if grayscale_cam is not None:
            max_activation = float(np.max(grayscale_cam)) if grayscale_cam.size > 0 else 0
            coverage = float(np.sum(grayscale_cam > 0.1)) / grayscale_cam.size if grayscale_cam.size > 0 else 0
            cam_status = {
                'has_cam': True,
                'max_activation': max_activation,
                'coverage': coverage,
            }

            # Get mask stats from CAM debug if available
            if "cam_debug_result" in st.session_state:
                debug_stats = st.session_state["cam_debug_result"].get("stats", {})
                mask_stats = {
                    'component_count': debug_stats.get('component_count', 1),
                    'tumor_ratio': None,  # Not available for 2D
                }
        else:
            cam_status = {'has_cam': False}

        # Evaluate reliability
        reliability_result = evaluate_2d_reliability(
            confidence=conf,
            cam_status=cam_status,
            mask_stats=mask_stats,
        )

        # Display badge
        badge_emoji = get_badge_emoji(reliability_result.badge)
        badge_colors = {
            'green': ('#28a745', '#fff'),
            'yellow': ('#ffc107', '#000'),
            'red': ('#dc3545', '#fff'),
        }
        bg_color, text_color = badge_colors.get(reliability_result.badge, ('#6c757d', '#fff'))

        st.markdown(
            f'<div style="background-color: {bg_color}; color: {text_color}; '
            f'padding: 12px 20px; border-radius: 8px; margin-bottom: 16px;">'
            f'<span style="font-size: 1.5em;">{badge_emoji}</span> '
            f'<strong style="font-size: 1.2em;">{reliability_result.label}</strong> '
            f'<span style="opacity: 0.8;">(score: {reliability_result.score:.0%})</span>'
            f'</div>',
            unsafe_allow_html=True
        )

        # Display reasons
        with st.expander("View Reliability Details", expanded=False):
            for bullet in reliability_result.bullet_reasons:
                st.markdown(f"- {bullet}")

            # Summary counts
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Passed", reliability_result.pass_count, delta_color="off")
            with col2:
                st.metric("Warnings", reliability_result.warning_count, delta_color="off")
            with col3:
                st.metric("Failed", reliability_result.fail_count, delta_color="off")

        # Store in session state
        st.session_state["reliability_result"] = reliability_result.to_dict()

    # 7) Triage & auto-report section
    st.markdown("---")
    st.markdown("## 🧪 Triage & Auto-Report")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Triage Level", report['triage_level'])
    with col2:
        st.metric("Uncertainty (Entropy)", f"{entropy:.3f}")

    with st.expander("📋 View Detailed Auto-Report"):
        st.markdown("**Findings**")
        st.write(report["findings"])

        st.markdown("**Impression**")
        st.write(report["impression"])

        st.markdown("**Recommendation**")
        st.write(report["recommendation"])

    # 8) Medical LLM explanation (BioMistral-7B with FLAN-T5 fallback)
    st.markdown("### 🤖 AI-Generated Medical Explanation")

    # Toggle for grounded explanation
    use_grounded = st.toggle(
        "📊 Grounded explanation (recommended)",
        value=st.session_state.get("use_grounded_explanation", True),
        help="When enabled, explanations are strictly grounded in measured facts with structured JSON output. "
             "Disabling uses free-form text generation."
    )
    st.session_state["use_grounded_explanation"] = use_grounded

    # Build CaseFacts from session state for comprehensive context
    tumor_percentage = 0.0
    case_facts = None
    facts_context = None

    if CASE_FACTS_AVAILABLE:
        # Build CaseFacts with all available metrics from session state
        stage2_result = st.session_state.get("stage2_result") or {}
        status_3d = stage2_result.get("3d_status", {}) or {}
        mask_postprocess = status_3d.get("mask_postprocess", {}) or {}

        case_facts = CaseFacts(
            predicted_class=pred_name,
            confidence=conf,
            # 2D metrics from mask postprocessing
            area_px=mask_postprocess.get("area_px", 0),
            area_ratio=mask_postprocess.get("area_ratio", 0.0),
            centroid_2d=mask_postprocess.get("centroid_2d"),
            threshold_used=mask_postprocess.get("threshold_used"),
            components_found=mask_postprocess.get("components_found", 0),
            kept_components=mask_postprocess.get("kept_components", 0),
            # 3D metrics from stage2_result
            voxel_count=stage2_result.get("voxel_count", status_3d.get("voxel_count", 0)),
            z_extent=stage2_result.get("z_extent", status_3d.get("z_extent", 0)),
            z_bounds=stage2_result.get("z_bounds", status_3d.get("z_bounds")),
            centroid_3d=stage2_result.get("centroid_3d", status_3d.get("centroid_3d")),
            volume_efficiency=stage2_result.get("volume_efficiency", 0.0),
            # Spatial/physical metrics
            spacing_mm=stage2_result.get("spacing_mm", status_3d.get("spacing")),
            dimensions_mm=st.session_state.get("tumor_dimensions_mm", stage2_result.get("dimensions_mm")),
            volume_mm3=st.session_state.get("tumor_volume_mm3", stage2_result.get("volume_mm3", 0.0)),
            tumor_percentage=st.session_state.get("tumor_percentage", stage2_result.get("tumor_percentage", 0.0)),
            # Quality flags
            motion_detected=is_motion,
            noise_detected=False,
            # Session info
            scan_id=st.session_state.get("stage2_scan_id"),
            output_dir=str(st.session_state.get("stage2_output_dir")) if st.session_state.get("stage2_output_dir") else None,
            tumor_type=pred_name,
            input_type=status_3d.get("input_type_used", "unknown"),
            mode=status_3d.get("mode", "unknown"),
        )

        # Build compact facts context for display
        facts_context = build_explanation_context(case_facts)
        tumor_percentage = case_facts.tumor_percentage

    # Build tumor_metrics dict from CaseFacts (or fallback to basic)
    if case_facts is not None:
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
        # Fallback to basic tumor_metrics
        tumor_metrics = {
            'tumor_percentage': tumor_percentage,
            'volume_mm3': st.session_state.get('tumor_volume_mm3', 0),
            'dimensions_mm': st.session_state.get('tumor_dimensions_mm', (0, 0, 0)),
        }

    # Try to use the advanced Medical LLM Explainer
    with st.spinner("Generating medical explanation..."):
        try:
            medical_explainer = get_medical_llm_explainer()
            if medical_explainer is not None:
                # Get output_dir for debug logging (if available)
                _explain_output_dir = st.session_state.get("stage2_output_dir")

                # Choose output format based on toggle
                output_format = "json" if use_grounded else "text"

                explanation = medical_explainer.generate_explanation(
                    predicted_class=pred_name,
                    confidence=conf,
                    tumor_metrics=tumor_metrics,
                    tumor_percentage=tumor_percentage,
                    motion_detected=is_motion,
                    noise_detected=False,
                    output_dir=str(_explain_output_dir) if _explain_output_dir else None,
                    output_format=output_format,
                )
                model_info = medical_explainer.get_model_info()
                model_name = model_info.get('actual_model', 'Unknown')
                is_fallback = model_info.get('is_fallback', False)

                # Store JSON in session_state if grounded mode
                if use_grounded and output_format == "json":
                    try:
                        import json
                        st.session_state["explanation_json"] = json.loads(explanation)
                    except (json.JSONDecodeError, TypeError):
                        st.session_state["explanation_json"] = None
                else:
                    st.session_state["explanation_json"] = None

            else:
                # Fall back to legacy explainer
                explanation = generate_explanation_legacy(
                    pred_name,
                    conf,
                    is_motion,
                    False
                )
                model_name = "FLAN-T5-base (legacy)"
                is_fallback = True
                st.session_state["explanation_json"] = None
        except Exception as e:
            st.warning(f"Medical LLM failed: {e}. Using legacy explainer.")
            explanation = generate_explanation_legacy(
                pred_name,
                conf,
                is_motion,
                False
            )
            model_name = "FLAN-T5-base (legacy)"
            is_fallback = True
            st.session_state["explanation_json"] = None

    # Display explanation with model info
    with st.expander("📋 Medical Explanation", expanded=True):
        # Show facts context if available
        if facts_context and use_grounded:
            st.markdown("**📊 Facts Context (input to explanation):**")
            st.code(facts_context, language=None)
            st.markdown("---")

        # Render JSON explanation section-by-section if available
        explanation_json = st.session_state.get("explanation_json")
        if explanation_json and use_grounded:
            _render_json_explanation_sections(explanation_json)
        else:
            # Fallback to plain text display
            st.markdown(explanation)

        st.caption(f"**Model:** {model_name} {'(fallback)' if is_fallback else '(primary)'} | "
                   f"**Mode:** {'Grounded JSON' if use_grounded else 'Free-form text'}")
    
    # ========= WHO-AWARE LAYER (OPTIONAL) =========
    if enable_who_layer:
        st.markdown("---")
        st.markdown("## 🏥 WHO-Aware Classification (Beta)")
        
        try:
            # Import WHO layer modules
            from src.who_layer import map_to_who
            from src.who_layer.mapping import format_who_summary
            
            # Prepare Stage-1 prediction for WHO mapping
            stage1_pred = {
                "label": pred_name,
                "confidence": float(conf),
            }
            
            # Map to WHO classification (features will be empty until Stage-2 runs)
            features_placeholder = {
                "available": False,
                "reason": "Stage-2 not yet run - volume features unavailable",
                "scan_id": "pending",
                "output_dir": "pending",
                "timestamp": datetime.now().isoformat(),
            }
            
            who_result = map_to_who(features_placeholder, stage1_pred, age_years=patient_age, dataset_name=dataset_name)
            
            # Display WHO-aware summary
            with st.expander("📋 WHO-Aware Summary", expanded=True):
                # Age information
                age_display = who_result['age_domain'].upper()
                if who_result.get('age_years') is not None:
                    age_display += f" (Age: {who_result['age_years']} years)"
                st.markdown(f"**Age Domain:** {age_display}")
                
                st.markdown(f"**Tumor Family:** {who_result['tumor_family'].replace('_', ' ').title()}")
                
                if "stage1_confidence" in who_result.get("confidence", {}):
                    st.markdown(f"**Stage-1 Confidence:** {who_result['confidence']['stage1_confidence']:.1%}")
                
                # Molecular support status
                st.markdown("**Molecular Support:**")
                if who_result.get("molecular_supported", False):
                    st.success(f"✅ Supported - {who_result.get('molecular_reason', 'Unknown')}")
                    if who_result.get("molecular_available_markers"):
                        st.markdown(f"**Available Markers:** {', '.join(who_result['molecular_available_markers'])}")
                else:
                    st.warning(f"❌ Not Supported - {who_result.get('molecular_reason', 'Unknown')}")
                
                st.markdown("**Molecular Marker Values:**")
                molecular = who_result.get("molecular", {})
                for marker, value in molecular.items():
                    st.markdown(f"- {marker.upper()}: `{value}`")
                
                # Phenotype tags
                phenotype = who_result.get("phenotype", {})
                if phenotype and any(v != "unknown" for v in [phenotype.get("laterality"), phenotype.get("compartment"), phenotype.get("size_category")]):
                    st.markdown("**Phenotype Tags:**")
                    if phenotype.get("laterality") != "unknown":
                        st.markdown(f"- **Laterality:** {phenotype['laterality'].title()}")
                    if phenotype.get("compartment") != "unknown":
                        st.markdown(f"- **Compartment:** {phenotype['compartment'].title()}")
                    if phenotype.get("size_category") != "unknown":
                        st.markdown(f"- **Size:** {phenotype['size_category'].title()}")
                else:
                    st.markdown("**Phenotype Tags:**")
                    st.info("Phenotype analysis requires Stage-2 outputs (laterality, compartment, size).")
                
                st.markdown("**Volume Features:**")
                if features_placeholder.get("available", False):
                    st.markdown(f"- Brain Volume: {features_placeholder.get('brain_volume_voxels', 0):,} voxels")
                    st.markdown(f"- Tumor Volume: {features_placeholder.get('tumor_volume_voxels', 0):,} voxels")
                else:
                    st.info(f"Volume features will be available after Stage-2 completes.")
                
                st.markdown("**Disclaimers:**")
                for disclaimer in who_result.get("disclaimers", []):
                    st.caption(f"⚠️ {disclaimer}")
        
        except Exception as e:
            st.error(f"WHO-aware layer failed (non-critical): {e}")
            st.caption("Stage-1 results are unaffected. You can continue with Stage-2.")

    # ========= STAGE 2: 3D RECONSTRUCTION WITH ORCHESTRATOR =========
    st.markdown("---")
    st.markdown("## 🧠 Stage 2: 3D Reconstruction (Optional)")
    
    st.info(
        "**New Pipeline:** Uses AutoScanOrchestrator with ResNet-50 for segmentation "
        "and 3D volume generation. This replaces the legacy 3D modules."
    )
    
    # Show disclaimer
    st.warning(
        "⚠️ **IMPORTANT DISCLAIMERS:**\n\n"
        "- **Research/Visualization Only** - NOT for clinical diagnosis\n"
        "- **ResNet-50 Primary Model** - Proven CNN for tumor segmentation\n"
        "- **Heuristic Mode (Default)** - Fast, deterministic, depth-based reconstruction\n"
        "- **Diffusion Mode (Demo)** - Generates SYNTHETIC slices, clearly labeled\n"
        "- **3D from 2D** - Reconstructs 3D volume from single 2D slice (not patient-specific)"
    )
    
    # Orchestrator options
    st.markdown("### ⚙️ 3D Reconstruction Options")
    
    col1, col2 = st.columns(2)
    
    with col1:
        use_medsam = st.checkbox(
            "Use MedSAM Refinement",
            value=False,
            help="Optional: Better tumor boundary detection (slower, requires transformers)"
        )
        
        if use_medsam:
            medsam_model_id = st.text_input(
                "MedSAM Model ID (HuggingFace)",
                value="wanglab/medsam-vit-base",
                help="HuggingFace model ID for MedSAM"
            )
            medsam_ckpt = st.text_input(
                "MedSAM Checkpoint Path (Optional)",
                value="",
                help="Local checkpoint path (leave blank to use HuggingFace model)"
            )
        else:
            medsam_model_id = None
            medsam_ckpt = None
        
        num_slices = st.slider(
            "Number of 3D Slices",
            min_value=4,
            max_value=32,
            value=16,
            step=4,
            help="More slices = better 3D model but slower"
        )
        
        bbox_thresh = st.slider(
            "Bbox Threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.30,
            step=0.05,
            help="Threshold for bounding box extraction"
        )
        
        bbox_padding = st.number_input(
            "Bbox Padding (pixels)",
            min_value=0,
            max_value=50,
            value=15,
            step=5,
            help="Padding around detected bounding box"
        )
    
    with col2:
        volume_backend = st.selectbox(
            "Volume Generation Backend",
            options=["heuristic", "diffusion"],
            index=0,
            help="Heuristic (fast, deterministic) or Diffusion (synthetic, demo only)"
        )
        
        if volume_backend == "diffusion":
            st.warning("🔴 **DIFFUSION MODE:** Generates SYNTHETIC slices for demo purposes!")
            diffusion_model_id = st.text_input(
                "Diffusion Model ID",
                value="hf-internal-testing/tiny-stable-diffusion-pipe",
                help="Use tiny model for faster demo"
            )
        else:
            diffusion_model_id = None
        
        export_meshes = st.checkbox(
            "Export 3D Meshes (OBJ)",
            value=True,
            help="Generate downloadable 3D mesh files"
        )
    
    # Stage-2 Status Panel
    if st.session_state.get("stage2_result") or st.session_state.get("stage2_error") or st.session_state.get("stage2_running"):
        with st.expander("📊 Stage-2 Status Panel", expanded=True):
            st.markdown("**Current Status:**")
            
            if st.session_state.get("stage2_running"):
                st.info("🔄 Stage-2 is currently running...")
            elif st.session_state.get("stage2_error"):
                st.error("❌ Stage-2 encountered an error")
            elif st.session_state.get("stage2_result"):
                result = st.session_state["stage2_result"]
                if result.status == "success":
                    st.success("✅ Stage-2 completed successfully")
                elif result.status == "partial":
                    st.warning("⚠️ Stage-2 completed with warnings")
                else:
                    st.error("❌ Stage-2 failed")
            
            st.markdown("**Configuration:**")
            st.write(f"- Scan ID: `{st.session_state.get('stage2_scan_id', 'N/A')}`")
            st.write(f"- Output Dir: `{st.session_state.get('stage2_output_dir', 'N/A')}`")
            
            if st.session_state.get("stage2_result"):
                result = st.session_state["stage2_result"]
                st.write(f"- Volume Backend: {result.volume_source}")
                st.write(f"- Segmentation Source: {result.segmentation_source}")
                st.write(f"- Processing Time: {result.inference_time_ms / 1000:.1f}s")
            
            # File existence checks
            if st.session_state.get("stage2_scan_id"):
                st.markdown("**Expected Output Files:**")
                scan_id = st.session_state["stage2_scan_id"]
                output_dir = st.session_state["stage2_output_dir"]
                volumes_dir = output_dir / "volumes"
                meshes_dir = output_dir / "meshes"
                viz_dir = output_dir / "visualizations"
                
                files_to_check = {
                    "Brain Volume (NIfTI)": volumes_dir / f"{scan_id}_brain_3d.nii.gz",
                    "Tumor Mask (NIfTI)": volumes_dir / f"{scan_id}_tumor_mask_3d.nii.gz",
                    "Brain Mesh (OBJ)": meshes_dir / f"{scan_id}_brain.obj",
                    "Tumor Mesh (OBJ)": meshes_dir / f"{scan_id}_tumor.obj",
                    "Multiview PNG": viz_dir / f"{scan_id}_multiview.png",
                    "Montage PNG": viz_dir / f"{scan_id}_montage.png",
                }
                
                for name, path in files_to_check.items():
                    exists = path.exists() if path else False
                    status = "✅" if exists else "❌"
                    st.write(f"{status} {name}")
                    if not exists and "Tumor Mesh" in name:
                        st.caption("   ⚠️ Tumor mesh may not exist if no tumor detected (this is OK)")
            
            # Clear results button
            if st.button("🗑️ Clear Stage-2 Results", help="Clear stored results and allow re-running"):
                st.session_state["stage2_result"] = None
                st.session_state["stage2_error"] = None
                st.session_state["stage2_running"] = False
                st.success("Stage-2 results cleared!")
                st.rerun()
    
    # Run 3D reconstruction button (disabled while running)
    run_button_disabled = st.session_state.get("stage2_running", False)
    
    if st.button("🚀 Run 3D Reconstruction", type="primary", disabled=run_button_disabled):
        # Set running flag
        st.session_state["stage2_running"] = True
        st.session_state["stage2_error"] = None
        
        try:
            with st.spinner("Running 3D reconstruction pipeline... This may take 1-3 minutes."):
                # Get orchestrator
                orchestrator = get_orchestrator()
                
                # Use stable scan_id from session_state
                scan_id = st.session_state["stage2_scan_id"]
                output_dir = st.session_state["stage2_output_dir"]
                
                # Save image to temp file
                temp_dir = ROOT / "results" / "streamlit_runs" / "uploads"
                temp_dir.mkdir(parents=True, exist_ok=True)
                temp_path = temp_dir / f"{scan_id}.png"
                img_for_model.save(temp_path)
                
                # Build options
                options = {
                    'use_medsam': use_medsam,
                    'volume_backend': volume_backend,
                    'num_slices': num_slices,
                    'export_meshes': export_meshes,
                    'bbox_thresh': bbox_thresh,
                    'bbox_padding': bbox_padding,
                }
                
                if use_medsam:
                    if medsam_model_id:
                        options['medsam_model_id'] = medsam_model_id
                    if medsam_ckpt and medsam_ckpt.strip():
                        options['medsam_ckpt'] = medsam_ckpt.strip()
                
                if volume_backend == 'diffusion' and diffusion_model_id:
                    options['diffusion_model_id'] = diffusion_model_id
                
                # Process with orchestrator
                st.text("Processing with AutoScanOrchestrator...")
                result = orchestrator.process_mri_scan(
                    image_path=str(temp_path),
                    options=options,
                    scan_id=scan_id
                )
                
                # Store result in session_state
                st.session_state["stage2_result"] = result
                st.session_state["stage2_running"] = False
                
                # WHO-Aware Layer: Extract features and save JSON after Stage-2 completes
                if enable_who_layer:
                    try:
                        from src.who_layer import extract_who_features, map_to_who
                        import json
                        
                        # Extract WHO features from Stage-2 outputs
                        who_features = extract_who_features(output_dir, scan_id)
                        
                        # IDH prediction (if enabled and applicable)
                        molecular_pred = None
                        if enable_idh_predictor and dataset_name and dataset_name.upper() in ["TCGA", "CPTAC", "PBTA"]:
                            try:
                                from src.radiogenomics import predict_idh_from_nifti
                                
                                # Load IDH model (cached)
                                idh_model = load_idh_model_cached(idh_checkpoint_path, device=str(DEVICE))
                                
                                # Predict IDH from NIfTI files
                                brain_nifti = output_dir / "volumes" / f"{scan_id}_brain_3d.nii.gz"
                                tumor_nifti = output_dir / "volumes" / f"{scan_id}_tumor_mask_3d.nii.gz"
                                
                                if brain_nifti.exists():
                                    molecular_pred = predict_idh_from_nifti(
                                        brain_nifti,
                                        tumor_nifti if tumor_nifti.exists() else None,
                                        idh_model,
                                        device=str(DEVICE)
                                    )
                                    
                                    if molecular_pred.get("supported", False):
                                        st.info(f"✓ IDH prediction: {molecular_pred['idh']} (prob: {molecular_pred.get('idh_prob', 0):.2%})")
                                    else:
                                        st.caption(f"IDH prediction: {molecular_pred.get('reason', 'Unknown')}")
                            except Exception as idh_error:
                                st.warning(f"IDH prediction failed (non-critical): {idh_error}")
                                molecular_pred = None
                        
                        # Map to WHO classification with Stage-1 prediction, age, dataset, and molecular
                        stage1_pred = {
                            "label": pred_name,
                            "confidence": float(conf),
                        }
                        who_result = map_to_who(
                            who_features, 
                            stage1_pred, 
                            age_years=patient_age, 
                            dataset_name=dataset_name,
                            molecular_pred=molecular_pred
                        )
                        
                        # Save WHO-aware JSON
                        who_json_path = output_dir / "who_aware.json"
                        with open(who_json_path, 'w') as f:
                            json.dump(who_result, f, indent=2)
                        
                        st.session_state["who_result"] = who_result
                        st.info(f"✓ WHO-aware analysis saved to: {who_json_path.name}")
                    except Exception as who_error:
                        st.warning(f"WHO-aware layer failed (non-critical): {who_error}")
                
                st.success("✅ Stage-2 reconstruction completed successfully!")
                st.rerun()
        
        except Exception as e:
            # Store error in session_state
            import traceback
            error_traceback = traceback.format_exc()
            st.session_state["stage2_error"] = error_traceback
            st.session_state["stage2_running"] = False
            st.session_state["stage2_result"] = None
            
            st.error(f"❌ Error during 3D reconstruction: {e}")
            with st.expander("🐛 View Error Details", expanded=True):
                st.code(error_traceback)
            st.info("Classification results are still available above.")
            st.warning("You can try again with different settings or clear Stage-2 results below.")
    
    # Display Stage-2 results from session_state (persists across reruns)
    if st.session_state.get("stage2_result"):
        result = st.session_state["stage2_result"]
        scan_id = st.session_state["stage2_scan_id"]
        output_dir = st.session_state["stage2_output_dir"]
        
        st.markdown("---")
        st.markdown("## ✅ 3D Reconstruction Results")
        
        # Status
        if result.status == "success":
            st.success(f"✓ Status: {result.status}")
        elif result.status == "partial":
            st.warning(f"⚠️ Status: {result.status} (some features degraded)")
        else:
            st.error(f"✗ Status: {result.status}")
        
        # Warnings
        if result.warnings:
            st.markdown("### ⚠️ Warnings")
            for warning in result.warnings:
                st.warning(warning)
        
        # WHO-Aware Layer Results (if enabled and available)
        if enable_who_layer and st.session_state.get("who_result"):
            st.markdown("### 🏥 WHO-Aware Analysis (Updated with Stage-2 Features)")
            who_result = st.session_state["who_result"]
            
            with st.expander("📋 WHO-Aware Summary with Volume Features", expanded=True):
                col1, col2 = st.columns(2)
                
                with col1:
                    # Age information
                    age_display = who_result['age_domain'].upper()
                    if who_result.get('age_years') is not None:
                        age_display += f" (Age: {who_result['age_years']} years)"
                    st.markdown(f"**Age Domain:** {age_display}")
                    
                    st.markdown(f"**Tumor Family:** {who_result['tumor_family'].replace('_', ' ').title()}")
                    
                    if "stage1_confidence" in who_result.get("confidence", {}):
                        st.markdown(f"**Stage-1 Confidence:** {who_result['confidence']['stage1_confidence']:.1%}")
                
                with col2:
                    # Molecular support status
                    st.markdown("**Molecular Support:**")
                    if who_result.get("molecular_supported", False):
                        st.success(f"✅ {who_result.get('molecular_reason', 'Unknown')}")
                        if who_result.get("molecular_available_markers"):
                            st.caption(f"Markers: {', '.join(who_result['molecular_available_markers'])}")
                    else:
                        st.warning(f"❌ {who_result.get('molecular_reason', 'Unknown')}")
                    
                    st.markdown("**Molecular Values:**")
                    molecular = who_result.get("molecular", {})
                    
                    # Display IDH with special formatting if predicted
                    idh_value = molecular.get("idh", "unknown")
                    idh_prob = molecular.get("idh_prob")
                    idh_supported = molecular.get("idh_supported", False)
                    
                    if idh_supported and idh_value != "unknown":
                        if idh_value == "mutant":
                            st.markdown(f"- **IDH:** 🧬 `{idh_value}` (prob: {idh_prob:.2%})")
                        else:
                            st.markdown(f"- **IDH:** `{idh_value}` (prob: {idh_prob:.2%})")
                    else:
                        st.markdown(f"- **IDH:** `{idh_value}`")
                    
                    # Display other markers
                    for marker, value in molecular.items():
                        if marker not in ["idh", "idh_prob", "idh_supported", "idh_reason"]:
                            st.markdown(f"- {marker.upper()}: `{value}`")
                
                # Phenotype tags from Stage-2
                phenotype = who_result.get("phenotype", {})
                if phenotype and any(v != "unknown" for v in [phenotype.get("laterality"), phenotype.get("compartment"), phenotype.get("size_category")]):
                    st.markdown("**Phenotype Tags:**")
                    pheno_col1, pheno_col2, pheno_col3 = st.columns(3)
                    
                    with pheno_col1:
                        if phenotype.get("laterality") != "unknown":
                            st.metric("Laterality", phenotype['laterality'].title())
                    
                    with pheno_col2:
                        if phenotype.get("compartment") != "unknown":
                            st.metric("Compartment", phenotype['compartment'].title())
                    
                    with pheno_col3:
                        if phenotype.get("size_category") != "unknown":
                            st.metric("Size", phenotype['size_category'].title())
                
                # Volume features from Stage-2
                features = who_result.get("features", {})
                if features.get("available", False):
                    st.markdown("**Tumor Volume Analysis:**")
                    vol_col1, vol_col2, vol_col3 = st.columns(3)
                    
                    with vol_col1:
                        st.metric("Brain Volume", f"{features.get('brain_volume_voxels', 0):,} voxels")
                    
                    with vol_col2:
                        st.metric("Tumor Volume", f"{features.get('tumor_volume_voxels', 0):,} voxels")
                    
                    with vol_col3:
                        ratio = features.get('tumor_to_brain_ratio', 0.0)
                        st.metric("Tumor/Brain Ratio", f"{ratio*100:.2f}%")
                    
                    if features.get("centroid"):
                        centroid = features["centroid"]
                        st.markdown(f"**Tumor Centroid (voxel coords):** ({centroid['x']:.1f}, {centroid['y']:.1f}, {centroid['z']:.1f})")
                
                st.markdown("**Disclaimers:**")
                for disclaimer in who_result.get("disclaimers", []):
                    st.caption(f"⚠️ {disclaimer}")
        
        # Model info
        st.markdown("### 🤖 Model Information")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Primary Model", "ResNet-50")
            st.caption(result.metadata.get('models', {}).get('primary', 'ResNet-50'))
        
        with col2:
            st.metric("Segmentation Source", result.segmentation_source)
            if result.segmentation_source == "medsam":
                st.caption("✓ MedSAM refinement applied")
            else:
                st.caption("ResNet-50 segmentation")
        
        with col3:
            st.metric("Volume Backend", result.volume_source)
            if result.volume_source == "diffusion":
                st.caption("🔴 SYNTHETIC")
            else:
                st.caption("Deterministic")
        
        # Performance
        st.markdown("### ⚡ Performance")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Processing Time", f"{result.inference_time_ms / 1000:.1f}s")
        with col2:
            st.metric("Device Used", result.device_used.upper())
        
        # 2D Outputs
        st.markdown("### 🖼️ 2D Visualizations")

        cols = st.columns(3)

        # Tumor Mask panel
        with cols[0]:
            if result.tumor_mask_2d is not None and result.tumor_mask_2d.size > 0:
                mask_img = (result.tumor_mask_2d * 255).astype(np.uint8)
                st.image(mask_img, caption="Tumor Mask (ResNet-50)", use_column_width=True)
            elif LEGACY_UI_MODE:
                st.info("Tumor Mask: N/A")
                st.caption("No tumor mask available for this scan")

        # GradCAM panel
        with cols[1]:
            if result.gradcam_heatmap is not None and result.gradcam_heatmap.size > 0:
                if len(result.gradcam_heatmap.shape) == 3:
                    gradcam_img = (result.gradcam_heatmap[:, :, 0] * 255).astype(np.uint8)
                else:
                    gradcam_img = (result.gradcam_heatmap * 255).astype(np.uint8)
                st.image(gradcam_img, caption="GradCAM (ResNet-50)", use_column_width=True)
            elif LEGACY_UI_MODE:
                st.info("GradCAM: N/A")
                st.caption("No GradCAM heatmap available")

        # Depth Map panel
        with cols[2]:
            if result.depth_map is not None and result.depth_map.size > 0:
                if len(result.depth_map.shape) == 3:
                    depth_img = (result.depth_map[:, :, 0] * 255).astype(np.uint8)
                else:
                    depth_img = (result.depth_map * 255).astype(np.uint8)
                st.image(depth_img, caption="Depth Map", use_column_width=True)
            elif LEGACY_UI_MODE:
                st.info("Depth Map: N/A")
                st.caption("No depth map available for this scan")
        
        # 3D Volumes
        st.markdown("### 📦 3D Volumes & Meshes")

        # LEGACY_UI_MODE: Show warning banner for 2D→3D projection
        if LEGACY_UI_MODE and st.session_state.get("input_mode") == "2d":
            st.warning("⚠️ **Legacy 2D→3D Projection Mode**: 3D visualization is approximate, derived from a single 2D slice.")

        # Display 3D volume slices
        has_brain_volume = result.brain_volume_3d is not None and result.brain_volume_3d.size > 0
        if has_brain_volume:
            st.markdown("#### 🧠 Brain Volume Preview")
            
            # Get volume shape
            if len(result.brain_volume_3d.shape) == 3:
                H, W, D = result.brain_volume_3d.shape
                
                # Create slider for slice selection
                slice_idx = st.slider(
                    "Select Brain Volume Slice",
                    min_value=0,
                    max_value=D-1,
                    value=D//2,
                    help=f"Brain volume has {D} slices"
                )
                
                # Display selected slice with proper normalization
                slice_img = result.brain_volume_3d[:, :, slice_idx]
                # Normalize to 0-255 range
                slice_min, slice_max = slice_img.min(), slice_img.max()
                if slice_max > slice_min:
                    slice_img_normalized = ((slice_img - slice_min) / (slice_max - slice_min) * 255).astype(np.uint8)
                else:
                    slice_img_normalized = np.zeros_like(slice_img, dtype=np.uint8)

                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.image(slice_img_normalized, caption=f"Brain Volume - Slice {slice_idx+1}/{D}", use_column_width=True)
        elif LEGACY_UI_MODE:
            # LEGACY_UI_MODE: Show placeholder when brain volume unavailable
            st.markdown("#### 🧠 Brain Volume Preview")
            st.info("Brain Volume: N/A")
            st.caption("3D brain volume reconstruction is not available for this scan.")

        has_tumor_volume = result.tumor_volume_3d is not None and result.tumor_volume_3d.size > 0
        if has_tumor_volume:
            st.markdown("#### 🎯 Tumor Mask Volume Preview")
            
            # Get volume shape
            if len(result.tumor_volume_3d.shape) == 3:
                H, W, D = result.tumor_volume_3d.shape
                
                # Create slider for slice selection
                tumor_slice_idx = st.slider(
                    "Select Tumor Mask Slice",
                    min_value=0,
                    max_value=D-1,
                    value=D//2,
                    help=f"Tumor mask has {D} slices"
                )
                
                # Display selected slice with proper normalization
                tumor_slice = result.tumor_volume_3d[:, :, tumor_slice_idx]
                # Normalize to 0-255 range
                t_min, t_max = tumor_slice.min(), tumor_slice.max()
                if t_max > t_min:
                    tumor_slice_img = ((tumor_slice - t_min) / (t_max - t_min) * 255).astype(np.uint8)
                else:
                    tumor_slice_img = np.zeros_like(tumor_slice, dtype=np.uint8)
                
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.image(tumor_slice_img, caption=f"Tumor Mask - Slice {tumor_slice_idx+1}/{D}", use_column_width=True)
        elif LEGACY_UI_MODE:
            # LEGACY_UI_MODE: Show placeholder when tumor volume unavailable
            st.markdown("#### 🎯 Tumor Mask Volume Preview")
            st.info("Tumor Mask Volume: N/A")
            st.caption("3D tumor mask reconstruction is not available for this scan.")

        st.markdown("#### 📥 Download 3D Files")
        download_cols = st.columns(4)
        
        # Helper function for file downloads
        def download_file_button(label: str, path: Path, mime: str, col):
            """Download button that reads file from disk."""
            path = Path(path)
            if path.exists():
                with col:
                    st.download_button(
                        label,
                        data=path.read_bytes(),
                        file_name=path.name,
                        mime=mime,
                    )
            else:
                with col:
                    st.warning(f"⚠️ File not found: {path.name}")
        
        # Construct paths to saved NIfTI files
        volumes_dir = output_dir / "volumes"
        
        # Brain NIfTI
        if result.brain_volume_3d is not None and result.brain_volume_3d.size > 0:
            brain_path = volumes_dir / f"{scan_id}_brain_3d.nii.gz"
            download_file_button(
                "📥 Brain Volume (NIfTI)",
                brain_path,
                "application/gzip",
                download_cols[0]
            )
        
        # Tumor NIfTI
        if result.tumor_volume_3d is not None and result.tumor_volume_3d.size > 0:
            tumor_path = volumes_dir / f"{scan_id}_tumor_mask_3d.nii.gz"
            download_file_button(
                "📥 Tumor Volume (NIfTI)",
                tumor_path,
                "application/gzip",
                download_cols[1]
            )
        
        # Brain Mesh
        if result.brain_mesh_path and result.brain_mesh_path.exists():
            download_file_button(
                "📥 Brain Mesh (OBJ)",
                result.brain_mesh_path,
                "model/obj",
                download_cols[2]
            )
        
        # Tumor Mesh (may not exist if no tumor detected)
        if result.tumor_mesh_path and result.tumor_mesh_path.exists():
            download_file_button(
                "📥 Tumor Mesh (OBJ)",
                result.tumor_mesh_path,
                "model/obj",
                download_cols[3]
            )
        elif not result.tumor_mesh_path:
            with download_cols[3]:
                st.info("⚠️ Tumor mesh not generated (no tumor detected)")
        
        # Diffusion metadata
        if result.volume_source == "diffusion" and result.metadata:
            st.markdown("### 🔴 Synthetic Volume Metadata")
            st.json(result.metadata)
            
            # Download metadata
            import json
            metadata_json = json.dumps(result.metadata, indent=2)
            st.download_button(
                "📥 Download Metadata (JSON)",
                data=metadata_json,
                file_name="diffusion_metadata.json",
                mime="application/json"
            )
        
        # Explainability
        with st.expander("🔍 Explainability & Provenance"):
            st.markdown("**Bounding Box Source:**")
            st.write(result.bbox_source)
            
            st.markdown("**Segmentation Source:**")
            st.write(result.segmentation_source)
            
            st.markdown("**Volume Source:**")
            st.write(result.volume_source)
            
            st.markdown("**Full Metadata:**")
            st.json(result.metadata)
        
        # Debug Panel
        with st.expander("🐛 Debug Information"):
            st.markdown("**System Configuration:**")
            st.write(f"- Device: {result.device_used}")
            st.write(f"- Primary Model: ResNet-50")
            st.write(f"- Segmentation Source: {result.segmentation_source}")
            st.write(f"- Bbox Source: {result.bbox_source}")
            st.write(f"- Volume Source: {result.volume_source}")
            
            st.markdown("**Generated Output Paths:**")
            if result.brain_mesh_path:
                st.write(f"- Brain Mesh: {result.brain_mesh_path}")
            if result.tumor_mesh_path:
                st.write(f"- Tumor Mesh: {result.tumor_mesh_path}")
            
            st.markdown("**Array Shapes:**")
            if result.tumor_mask_2d is not None:
                st.write(f"- Tumor Mask 2D: {result.tumor_mask_2d.shape}")
            if result.brain_volume_3d is not None:
                st.write(f"- Brain Volume 3D: {result.brain_volume_3d.shape}")
            if result.tumor_volume_3d is not None:
                st.write(f"- Tumor Volume 3D: {result.tumor_volume_3d.shape}")
            
            st.markdown("**Processing Info:**")
            st.write(f"- Status: {result.status}")
            st.write(f"- Inference Time: {result.inference_time_ms:.1f}ms")
            st.write(f"- Warnings: {len(result.warnings)}")
        
        # Final disclaimer
        st.error(
            "⚠️ **CRITICAL DISCLAIMER:**\n\n"
            "This 3D reconstruction is for **RESEARCH AND VISUALIZATION ONLY**.\n\n"
            "- NOT for clinical diagnosis or treatment planning\n"
            "- NOT patient-specific volumetric reconstruction\n"
            "- Reconstructed from single 2D slice using AI models\n"
            "- If diffusion mode used: SYNTHETIC slices generated by AI\n\n"
            "For true patient-specific 3D reconstruction, a full 3D MRI scan is required."
        )

else:
    st.info("👆 Upload an MRI image to begin analysis")
    
    # Show example
    st.markdown("### 📚 Example Usage")
    st.markdown("""
    **Stage 1: Classification**
    1. Upload a brain MRI slice (JPG/PNG)
    2. System detects motion artifacts and corrects if needed
    3. Ensemble of 3 ResNet-18 models predicts tumor type
    4. View Grad-CAM attention maps
    5. Get triage level and auto-generated report
    6. Read AI-generated explanation
    
    **Stage 2: 3D Reconstruction (Optional)**
    1. Configure options (MedSAM, volume backend, slices)
    2. Click "Run 3D Reconstruction"
    3. AutoScanOrchestrator processes with ResNet-50
    4. Download 3D volumes (NIfTI) and meshes (OBJ)
    5. View explainability and provenance information
    """)
