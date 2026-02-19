#!/usr/bin/env python3
"""
Final Inference Policy for AutoScanAI
======================================

Single source of truth for prediction gating logic.

Policy:
  - Primary prediction = single-pass on the original image (best accuracy).
  - 4-view agreement check (orig, histeq, clahe, blur0.5) — probs are
    NOT averaged; only per-view argmax class labels are compared.
  - Domain-adaptive temperature scaling applied to primary logits
    before computing primary_conf.

Reliability badges:
  HIGH   — all 4 views unanimous
  MEDIUM — 3 of 4 views agree AND primary_conf >= 0.7
  LOW    — anything else

When badge == LOW:
  • UI must show a warning banner
  • 3-D mesh output is suppressed
  • ``needs_review`` flag is stored in the result dict

Usage:
    from inference_policy import InferencePolicy, InferencePolicyResult

    policy = InferencePolicy(model, device)
    result = policy.run(image_np)

    print(result.primary_pred)      # int class index
    print(result.reliability_badge) # "HIGH" | "MEDIUM" | "LOW"
    print(result.needs_review)      # True / False

Author: AutoScanAI Team
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary", "invalid"]
INVALID_CLASS_INDEX = 4

BADGE_HIGH = "HIGH"
BADGE_MEDIUM = "MEDIUM"
BADGE_LOW = "LOW"

MEDIUM_CONF_THRESHOLD = 0.7

# Safe-override thresholds
OVERRIDE_CONF_THRESHOLD = 0.6
OVERRIDE_MARGIN_THRESHOLD = 0.08


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class InferencePolicyResult:
    """Immutable result of the inference policy."""

    # Primary single-pass prediction (best accuracy)
    primary_pred: int
    primary_pred_name: str
    primary_conf: float               # after domain temperature scaling
    primary_margin: float             # top1 - top2 probability gap

    # 4-view agreement
    view_preds: List[int]             # [orig, histeq, clahe, blur] class indices
    view_pred_names: List[str]
    agreement_count: int              # how many views == majority class
    agreement_pred: Optional[int]     # class index if unanimous, else None
    agreement_pred_name: Optional[str]

    # Safe override
    final_pred: int                   # after override logic
    final_pred_name: str
    was_overridden: bool
    override_reason: Optional[str]    # human-readable reason, or None

    # Reliability
    reliability_badge: str            # HIGH | MEDIUM | LOW
    needs_review: bool
    suppress_3d: bool
    show_warning: bool

    # Domain info
    domain_temperature: float

    # Unified reliability score (optional — populated when full signals available)
    reliability_score: Optional[int] = None          # 0–100
    reliability_breakdown: Optional[Dict] = None     # component-level detail

    # Non-diagnostic input detection
    is_non_diagnostic: bool = False
    non_diagnostic_message: Optional[str] = None

    # Conformal prediction
    conformal_result: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "primary_pred": self.primary_pred,
            "primary_pred_name": self.primary_pred_name,
            "primary_conf": round(self.primary_conf, 4),
            "primary_margin": round(self.primary_margin, 4),
            "view_preds": self.view_preds,
            "view_pred_names": self.view_pred_names,
            "agreement_count": self.agreement_count,
            "agreement_pred": self.agreement_pred,
            "agreement_pred_name": self.agreement_pred_name,
            "final_pred": self.final_pred,
            "final_pred_name": self.final_pred_name,
            "was_overridden": self.was_overridden,
            "override_reason": self.override_reason,
            "reliability_badge": self.reliability_badge,
            "needs_review": self.needs_review,
            "suppress_3d": self.suppress_3d,
            "show_warning": self.show_warning,
            "domain_temperature": round(self.domain_temperature, 4),
        }
        if self.reliability_score is not None:
            d["reliability_score"] = self.reliability_score
        if self.reliability_breakdown is not None:
            d["reliability_breakdown"] = self.reliability_breakdown
        if self.is_non_diagnostic:
            d["is_non_diagnostic"] = True
            d["non_diagnostic_message"] = self.non_diagnostic_message
        if self.conformal_result is not None:
            d["conformal"] = self.conformal_result.to_dict()
        return d


# ---------------------------------------------------------------------------
# Pure-logic helpers (no model, no torch — easy to unit-test)
# ---------------------------------------------------------------------------

def compute_agreement(view_preds: List[int]) -> tuple[int, Optional[int]]:
    """Return (agreement_count, agreement_pred).

    agreement_pred is the class index when *all* views agree, else None.
    agreement_count is how many views match the mode (most common class).
    """
    if not view_preds:
        return 0, None

    from collections import Counter
    counts = Counter(view_preds)
    mode_class, mode_count = counts.most_common(1)[0]

    if mode_count == len(view_preds):
        return mode_count, mode_class          # unanimous
    return mode_count, None                    # not unanimous


def determine_badge(
    agreement_count: int,
    total_views: int,
    primary_conf: float,
) -> str:
    """Determine reliability badge from agreement + confidence.

    Rules (in order):
      1. All views unanimous           → HIGH
      2. 3/4 agree AND conf >= 0.7     → MEDIUM
      3. Everything else               → LOW
    """
    if agreement_count == total_views:
        return BADGE_HIGH
    if agreement_count >= (total_views - 1) and primary_conf >= MEDIUM_CONF_THRESHOLD:
        return BADGE_MEDIUM
    return BADGE_LOW


def derive_flags(badge: str) -> tuple[bool, bool, bool]:
    """Return (needs_review, suppress_3d, show_warning) for a given badge."""
    if badge == BADGE_LOW:
        return True, True, True
    return False, False, False


def should_override(
    primary_pred: int,
    primary_conf: float,
    primary_margin: float,
    agreement_pred: Optional[int],
    conf_threshold: float = OVERRIDE_CONF_THRESHOLD,
    margin_threshold: float = OVERRIDE_MARGIN_THRESHOLD,
) -> tuple[bool, Optional[int], Optional[str]]:
    """Decide whether the unanimous 4-view consensus should override primary.

    Rules (all must hold for an override):
      1. All 4 views agree on class C  (agreement_pred is not None)
      2. primary_pred != C
      3. primary_conf < conf_threshold  OR  primary_margin < margin_threshold

    Returns:
        (do_override, override_class, reason_string)
        If do_override is False, override_class and reason_string are None.
    """
    # Gate 1: views must be unanimous
    if agreement_pred is None:
        return False, None, None

    # Gate 2: primary already matches consensus — nothing to override
    if primary_pred == agreement_pred:
        return False, None, None

    # Gate 3: primary must be "shaky" (low conf OR thin margin)
    low_conf = primary_conf < conf_threshold
    thin_margin = primary_margin < margin_threshold

    if not (low_conf or thin_margin):
        return False, None, None

    # Build human-readable reason
    parts: list[str] = []
    if low_conf:
        parts.append(f"conf {primary_conf:.3f} < {conf_threshold}")
    if thin_margin:
        parts.append(f"margin {primary_margin:.3f} < {margin_threshold}")

    reason = (
        f"4-view unanimous on {CLASS_NAMES[agreement_pred]}, "
        f"primary was {CLASS_NAMES[primary_pred]} "
        f"({', '.join(parts)})"
    )
    return True, agreement_pred, reason


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------

_PREPROCESS_REGISTRY = {
    "original":  lambda img: img,
    "histeq":    lambda img: cv2.equalizeHist(img.astype(np.uint8)),
    "clahe":     lambda img: cv2.createCLAHE(
                     clipLimit=2.0, tileGridSize=(8, 8)
                 ).apply(img.astype(np.uint8)),
    "blur0.5":   lambda img: cv2.GaussianBlur(
                     img.astype(np.uint8), (3, 3), 0.5
                 ),
}


def get_view_images(image_np: np.ndarray) -> Dict[str, np.ndarray]:
    """Apply the four preprocessing views to *image_np* (H, W, uint8)."""
    return {name: fn(image_np) for name, fn in _PREPROCESS_REGISTRY.items()}


# ---------------------------------------------------------------------------
# Domain-adaptive temperature (light-weight re-implementation)
# ---------------------------------------------------------------------------

class DomainTemperatureScaler:
    """Apply domain-aware temperature to raw logits.

    Parameters are the two temperatures learned by
    ``scripts/domain_adaptive_temperature.py``.
    """

    def __init__(
        self,
        temp_training: float = 0.2852,
        temp_dicom: float = 0.2980,
        edge_threshold: float = 35.0,
        contrast_threshold: float = 55.0,
    ):
        self.temp_training = temp_training
        self.temp_dicom = temp_dicom
        self.edge_threshold = edge_threshold
        self.contrast_threshold = contrast_threshold

    def _domain_weight(self, image_np: np.ndarray) -> float:
        """Return a soft weight in [0, 1] (1 = training-like)."""
        img = image_np.astype(np.uint8) if image_np.dtype != np.uint8 else image_np
        sx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        edge = np.sqrt(sx ** 2 + sy ** 2).mean()
        contrast = float(img.std())
        lap = cv2.Laplacian(img, cv2.CV_64F).var()

        w = (
            0.40 * np.clip(edge / 50.0, 0, 1)
            + 0.35 * np.clip(contrast / 70.0, 0, 1)
            + 0.25 * np.clip(lap / 1000.0, 0, 1)
        )
        return float(w)

    def get_temperature(self, image_np: np.ndarray) -> float:
        w = self._domain_weight(image_np)
        return w * self.temp_training + (1 - w) * self.temp_dicom

    def scale_logits(self, logits: np.ndarray, image_np: np.ndarray) -> np.ndarray:
        """Divide raw logits by the domain-adaptive temperature."""
        T = self.get_temperature(image_np)
        return logits / T


# ---------------------------------------------------------------------------
# InferencePolicy — the full pipeline
# ---------------------------------------------------------------------------

class InferencePolicy:
    """End-to-end inference policy.

    Owns:
      • a model (torch)
      • a domain-temperature scaler
      • the 4-view preprocessing registry
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        transform=None,
        temp_training: float = 0.2852,
        temp_dicom: float = 0.2980,
        preprocess_selector=None,
        conformal_predictor=None,
    ):
        self.model = model
        self.device = device
        self.temp_scaler = DomainTemperatureScaler(temp_training, temp_dicom)
        self.preprocess_selector = preprocess_selector
        self.conformal_predictor = conformal_predictor

        if transform is None:
            from torchvision import transforms
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.Grayscale(num_output_channels=1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ])
        else:
            self.transform = transform

    # -- internal helpers --------------------------------------------------

    def _to_tensor(self, img_np: np.ndarray) -> torch.Tensor:
        from PIL import Image as PILImage
        rgb = np.stack([img_np] * 3, axis=-1).astype(np.uint8)
        pil = PILImage.fromarray(rgb)
        return self.transform(pil).unsqueeze(0).to(self.device)

    def _predict_single(self, img_np: np.ndarray):
        """Return (logits_np, pred, conf) on a single image."""
        tensor = self._to_tensor(img_np)
        with torch.no_grad():
            logits = self.model(tensor)
        logits_np = logits.cpu().numpy()[0]
        return logits_np

    # -- public API --------------------------------------------------------

    def run(self, image_np: np.ndarray) -> InferencePolicyResult:
        """Execute the full inference policy on a single grayscale image.

        Args:
            image_np: (H, W) uint8 grayscale image, already resized to 224×224.

        Returns:
            InferencePolicyResult with all fields populated.
        """
        self.model.eval()

        # 0. Optional preprocessing selection (best representation BEFORE classification)
        preprocess_method = None
        if self.preprocess_selector is not None:
            pp_result = self.preprocess_selector.select(image_np)
            image_np = pp_result.selected_image
            preprocess_method = pp_result.selected_method

        # 1. Primary single-pass prediction with domain temperature scaling
        logits_orig = self._predict_single(image_np)
        T = self.temp_scaler.get_temperature(image_np)
        scaled_logits = logits_orig / T
        probs = _softmax(scaled_logits)
        primary_pred = int(probs.argmax())
        primary_conf = float(probs.max())

        # Compute margin (top1 − top2)
        sorted_probs = np.sort(probs)[::-1]
        primary_margin = float(sorted_probs[0] - sorted_probs[1])

        # Early return for non-diagnostic input (class 4 = invalid)
        if primary_pred == INVALID_CLASS_INDEX:
            return InferencePolicyResult(
                primary_pred=primary_pred,
                primary_pred_name="invalid",
                primary_conf=primary_conf,
                primary_margin=primary_margin,
                view_preds=[primary_pred],
                view_pred_names=["invalid"],
                agreement_count=1,
                agreement_pred=primary_pred,
                agreement_pred_name="invalid",
                final_pred=primary_pred,
                final_pred_name="invalid",
                was_overridden=False,
                override_reason=None,
                reliability_badge=BADGE_LOW,
                needs_review=True,
                suppress_3d=True,
                show_warning=True,
                domain_temperature=T,
                is_non_diagnostic=True,
                non_diagnostic_message="Non-diagnostic input detected: scan quality issue",
            )

        # 1b. Conformal prediction (if calibrated)
        conformal_result = None
        if self.conformal_predictor is not None:
            real_probs = probs[:4]
            prob_sum = real_probs.sum()
            if prob_sum > 0:
                real_probs = real_probs / prob_sum
            if self.conformal_predictor.posthoc_temperature is not None:
                # Apply post-hoc temperature to logits (before domain temp)
                real_logits = logits_orig[:4]
                real_probs = self.conformal_predictor.apply_posthoc_temperature(real_logits)
            conformal_result = self.conformal_predictor.predict(real_probs)

        # 2. Four-view agreement (do NOT average probs)
        views = get_view_images(image_np)
        view_preds: List[int] = []
        for name in ["original", "histeq", "clahe", "blur0.5"]:
            view_img = views[name]
            vlogits = self._predict_single(view_img)
            vpred = int(vlogits.argmax())
            view_preds.append(vpred)

        agreement_count, agreement_pred = compute_agreement(view_preds)

        # 3. Safe override check
        do_override, override_class, override_reason = should_override(
            primary_pred, primary_conf, primary_margin, agreement_pred,
        )

        if do_override:
            final_pred = override_class
        else:
            final_pred = primary_pred

        # 4. Badge + flags (use final_pred's conf for badge)
        badge = determine_badge(agreement_count, len(view_preds), primary_conf)
        needs_review, suppress_3d, show_warning = derive_flags(badge)

        return InferencePolicyResult(
            primary_pred=primary_pred,
            primary_pred_name=CLASS_NAMES[primary_pred],
            primary_conf=primary_conf,
            primary_margin=primary_margin,
            view_preds=view_preds,
            view_pred_names=[CLASS_NAMES[p] for p in view_preds],
            agreement_count=agreement_count,
            agreement_pred=agreement_pred,
            agreement_pred_name=CLASS_NAMES[agreement_pred] if agreement_pred is not None else None,
            final_pred=final_pred,
            final_pred_name=CLASS_NAMES[final_pred],
            was_overridden=do_override,
            override_reason=override_reason,
            reliability_badge=badge,
            needs_review=needs_review,
            suppress_3d=suppress_3d,
            show_warning=show_warning,
            domain_temperature=T,
            conformal_result=conformal_result,
        )


# ---------------------------------------------------------------------------
# numpy softmax (no torch dependency for pure-logic callers)
# ---------------------------------------------------------------------------

def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()
