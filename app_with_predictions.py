# app.py

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet18

# ========= Project root & sys.path =========
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
sys.path.append(str(ROOT / "src"))

# ========= Local project utilities (from src/) =========
from motion_utils import detect_and_correct_motion  # noqa: E402
from uncertainty_utils import predictive_entropy    # noqa: E402

# Try advanced WHO 2021 compliant explainer first, fallback to legacy
try:
    from medical_llm_explainer import generate_medical_explanation
    HAS_ADVANCED_EXPLAINER = True
except ImportError:
    HAS_ADVANCED_EXPLAINER = False

try:
    from med_explainer import generate_explanation as generate_explanation_legacy
    HAS_LEGACY_EXPLAINER = True
except ImportError:
    HAS_LEGACY_EXPLAINER = False
from reporting import (                             # noqa: E402
    TriageInput,
    compute_triage_level,
    build_structured_report,
)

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
CKPT_MRI = MODELS_DIR / "autoscanai_resnet18_best.pth"
CKPT_MIXED = MODELS_DIR / "autoscanai_mixed_resnet18_best.pth"
# Calibrated robustness-augmented Maxwell model (with 'temperature' key)
CKPT_MAXWELL_CAL = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"

IMG_SIZE = 224
DEVICE = torch.device("cpu")  # keep app CPU-only for simplicity / compatibility

# ---- Fixed class order ----
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


def name_of(i: int) -> str:
    return CLASS_NAMES[i]


# ========= Transforms =========
preprocess = T.Compose(
    [
        T.Grayscale(1),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ]
)


def pil_to_rgb01(img_L: Image.Image) -> np.ndarray:
    """Convert L-mode PIL image to float32 HxWx3 in [0,1]."""
    arr = np.array(img_L).astype(np.float32) / 255.0  # HxW
    return np.stack([arr, arr, arr], axis=-1)  # HxWx3


# ========= Model helpers =========
def build_resnet18_gray4() -> nn.Module:
    """ResNet-18 modified for 1-channel input and 4-class output."""
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_model_with_temperature(ckpt_path: Path, label: str):
    """
    Load a ResNet-18 grayscale model and an optional temperature for calibration.

    Returns:
        model (nn.Module): loaded on DEVICE, in eval mode
        T (float): temperature scalar (1.0 if not present in checkpoint)
    """
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    state = ckpt["state_dict"]

    # Handle checkpoints that use "model." prefix (e.g. Mixed model)
    if any(k.startswith("model.") for k in state.keys()):
        stripped = {}
        for k, v in state.items():
            new_k = k[len("model.") :] if k.startswith("model.") else k
            stripped[new_k] = v
        state = stripped

    m = build_resnet18_gray4()
    m.load_state_dict(state, strict=True)
    m.to(DEVICE).eval()

    T = float(ckpt.get("temperature", 1.0))
    print(f"Loaded {label} model from {ckpt_path} (T={T:.4f})")
    return m, T


@st.cache_resource
def load_all_models():
    """Load all three models once and cache them in Streamlit."""
    st.write("Loading ensemble models into memory...")
    m_mri, T_mri = load_model_with_temperature(CKPT_MRI, "MRI")
    m_mix, T_mix = load_model_with_temperature(CKPT_MIXED, "Mixed")
    m_max, T_max = load_model_with_temperature(CKPT_MAXWELL_CAL, "MaxwellAugCal")

    return {
        "MRI": {"model": m_mri, "T": T_mri},
        "Mixed": {"model": m_mix, "T": T_mix},
        "Maxwell": {"model": m_max, "T": T_max},
    }


# ========= Grad-CAM helper (using Maxwell model) =========
def make_gradcam_overlay(
    img_pil_L: Image.Image,
    model_for_cam: nn.Module,
    x_1x1xhxw_cpu: torch.Tensor,
    target_class_idx: int,
) -> np.ndarray:
    """
    Returns an HxWx3 uint8 overlay. Runs with gradients ENABLED and on CPU.

    Note: we do NOT apply temperature scaling here; Grad-CAM uses raw logits.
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
    return overlay


# ========= UI =========
st.set_page_config(page_title="AutoScanAI", page_icon="🧠", layout="centered")
st.title("🧠 AutoScanAI – Brain Tumor Classification (Ensemble + Calibration)")
st.caption(
    "Upload one axial MRI slice (JPG/PNG). "
    "We detect motion, apply correction if needed, then predict tumor type using "
    "an ensemble of three models (MRI, Mixed, Maxwell-robust) with calibrated confidence. "
    "Grad-CAM highlights the regions driving the decision. "
    "This tool is for research use only and does not provide a medical diagnosis."
)

# ==== Load models + temperatures ====
models = load_all_models()

model_mri = models["MRI"]["model"]
T_mri = models["MRI"]["T"]

model_mix = models["Mixed"]["model"]
T_mix = models["Mixed"]["T"]

model_maxwell = models["Maxwell"]["model"]
T_max = models["Maxwell"]["T"]

# ========= File uploader =========
file = st.file_uploader(
    "Upload MRI image",
    type=["jpg", "jpeg", "png"],
    key="mri_upload_main",
)

# ========= Main pipeline =========
if file is not None:
    # 1) Read original image as PIL (grayscale)
    img_L_raw = Image.open(file).convert("L")
    st.image(img_L_raw, caption="Input MRI (original)", width="stretch")

    # 2) Motion detection + correction (works on PIL)
    is_motion, motion_score, img_L_corr = detect_and_correct_motion(img_L_raw)

    if is_motion:
        st.warning(
            f"Possible motion artifact detected "
            f"(sharpness score={motion_score:.3f}). "
            "Using motion-corrected image for prediction."
        )
        st.image(
            img_L_corr,
            caption="Motion-corrected MRI used for inference",
            width="stretch",
        )
        img_for_model = img_L_corr
    else:
        img_for_model = img_L_raw

    # 3) Preprocess once, using the chosen image
    x = preprocess(img_for_model).unsqueeze(0).to(DEVICE)  # [1,1,224,224]

    # 4) Ensemble prediction (MRI + Mixed + MaxwellAugCal with weights 1,1,3)
    weights = torch.tensor([1.0, 1.0, 3.0], dtype=torch.float32, device=DEVICE)
    weights = weights / weights.sum()

    with torch.inference_mode():
        logits_list = []
        for m, T_model in [
            (model_mri, T_mri),
            (model_mix, T_mix),
            (model_maxwell, T_max),
        ]:
            logits = m(x)  # [1,4] raw logits
            probs_model = torch.softmax(logits / T_model, dim=1)  # calibrated
            logits_list.append(probs_model)

        all_probs = torch.stack(logits_list, dim=0)  # [3,1,4]
        w = weights.view(-1, 1, 1)  # [3,1,1]
        ensemble_probs = (all_probs * w).sum(dim=0)[0]  # [4]

    probs = ensemble_probs.cpu().numpy()
    pred_idx = int(probs.argmax())
    pred_name = CLASS_NAMES[pred_idx]
    conf = float(probs[pred_idx])

    st.subheader(f"Ensemble prediction: {pred_name}")
    st.write(f"Confidence (calibrated): **{conf:.2f}**")

    with st.expander("Class probabilities (ensemble, calibrated)"):
        for i, cname in enumerate(CLASS_NAMES):
            st.write(f"{cname}: {probs[i]:.3f}")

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
    overlay = make_gradcam_overlay(
        img_for_model, model_maxwell, x.to("cpu"), target_class_idx=pred_idx
    )

    col1, col2 = st.columns(2)
    with col1:
        st.image(
            img_for_model.resize((IMG_SIZE, IMG_SIZE)),
            caption="Input used for inference (resized)",
            width="stretch",
        )
    with col2:
        st.image(
            overlay,
            caption=f"Grad-CAM (MaxwellAugCal) → {pred_name}",
            width="stretch",
        )

    # 6) Download heatmap
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    st.download_button(
        "Download Grad-CAM PNG",
        data=buf.getvalue(),
        file_name="gradcam_overlay.png",
        mime="image/png",
    )

    # 7) Triage & auto-report section
    st.markdown("### 🧪 Triage & auto-report (research only)")
    st.write(f"**Triage level:** {report['triage_level']}")
    st.write(f"**Predictive entropy (uncertainty):** {entropy:.3f}")

    with st.expander("View detailed auto-report"):
        st.markdown("**Findings**")
        st.write(report["findings"])

        st.markdown("**Impression**")
        st.write(report["impression"])

        st.markdown("**Recommendation**")
        st.write(report["recommendation"])

    # 8) Optional: LLM technical explanation (Hugging Face) - WHO 2021 compliant
    if HAS_ADVANCED_EXPLAINER:
        try:
            tumor_metrics = {
                'tumor_percentage': st.session_state.get('tumor_percentage', 0),
                'volume_mm3': st.session_state.get('tumor_volume_mm3', 0),
                'dimensions_mm': st.session_state.get('tumor_dimensions_mm', (0, 0, 0)),
            }
            explanation = generate_medical_explanation(
                predicted_class=pred_name,
                confidence=conf,
                tumor_metrics=tumor_metrics,
                motion_detected=is_motion,
                noise_detected=False
            )
        except Exception as e:
            st.warning(f"Advanced explainer failed: {e}")
            if HAS_LEGACY_EXPLAINER:
                explanation = generate_explanation_legacy(pred_name, conf, is_motion, False)
            else:
                explanation = f"Prediction: {pred_name} with {conf:.1%} confidence."
    elif HAS_LEGACY_EXPLAINER:
        explanation = generate_explanation_legacy(pred_name, conf, is_motion, False)
    else:
        explanation = f"Prediction: {pred_name} with {conf:.1%} confidence."

    st.markdown("#### AI-generated technical explanation (WHO 2021 compliant)")
    st.write(explanation)

else:
    st.info("Please upload a single axial MRI slice (JPG/PNG) to start.")