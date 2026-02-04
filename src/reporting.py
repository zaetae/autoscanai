# src/reporting.py
"""
Reporting + triage utilities for AutoScanAI.

- compute_triage_level: map probability + entropy + tumor type to low/medium/high
- build_structured_report: build findings/impression/recommendation dictionary
"""

from dataclasses import dataclass
from typing import Dict


TUMOR_LABELS = ["glioma", "meningioma", "notumor", "pituitary"]


@dataclass
class TriageInput:
    tumor_type: str          # e.g. "glioma"
    prob: float              # calibrated probability for predicted class
    entropy: float           # predictive entropy
    motion_flag: bool = False
    source: str = "auto"     # e.g., "BT-MRI", "Maxwell", "Abouali", "unknown"


def compute_triage_level(info: TriageInput) -> str:
    """
    Very simple heuristic triage:

    - High risk:
        * tumor_type in {glioma, meningioma, pituitary} AND prob >= 0.9
        * OR entropy <= 0.15 (very low uncertainty) with tumor present
    - Medium risk:
        * tumor_type != "notumor" and prob between 0.7 and 0.9
        * OR notumor with high entropy (model uncertain about 'no tumor')
    - Low risk:
        * everything else (esp. notumor with high confidence + low entropy)
    """

    t = info.tumor_type.lower()
    p = info.prob
    H = info.entropy

    has_tumor = t in {"glioma", "meningioma", "pituitary"}

    # Motion penalty: if heavy motion + model is uncertain → bump triage up
    motion_penalty = info.motion_flag and H > 0.5

    # HIGH
    if has_tumor and (p >= 0.9 or (p >= 0.8 and H <= 0.15)):
        return "high"

    # MEDIUM
    if has_tumor and 0.7 <= p < 0.9:
        return "medium"

    if t == "notumor" and H > 0.7:
        # Model is not very sure there really is no tumor
        return "medium"

    # Motion-based upgrade from low → medium
    if motion_penalty:
        return "medium"

    # LOW (confident, no-tumor, or low probability with high uncertainty)
    return "low"


def build_structured_report(
    info: TriageInput,
    triage_level: str,
) -> Dict[str, str]:
    """
    Build a simple, structured radiology-style report.

    Returns a dict with:
      - findings
      - impression
      - recommendation
      - triage_level
    """
    t = info.tumor_type.lower()
    p = info.prob
    H = info.entropy

    # -------------- Findings --------------
    if t == "notumor":
        findings = (
            f"The automated system did not detect a brain tumor. "
            f"The predicted class is 'no tumor' with probability {p:.3f}. "
        )
        if H > 0.7:
            findings += (
                "However, the predictive uncertainty is relatively high, "
                "suggesting some ambiguity in the image features."
            )
        else:
            findings += "Predictive uncertainty is low, and the features are consistent with normal-appearing parenchyma."
    else:
        # brief tumor-specific snippet
        if t == "glioma":
            tumor_desc = (
                "Gliomas are primary intra-axial brain tumors arising from glial cells, "
                "often involving the cerebral hemispheres with infiltrative growth."
            )
        elif t == "meningioma":
            tumor_desc = (
                "Meningiomas are extra-axial tumors arising from the meninges, "
                "typically well-circumscribed and dural-based, often causing mass effect on adjacent brain tissue."
            )
        elif t == "pituitary":
            tumor_desc = (
                "Pituitary tumors are usually adenomas arising from the pituitary gland, "
                "commonly centered in the sellar/suprasellar region and potentially affecting optic pathways."
            )
        else:
            tumor_desc = "The predicted tumor subtype is not recognized in the standard 4-class scheme."

        findings = (
            f"The automated model detected findings most compatible with a {t} tumor. "
            f"The predicted probability for {t} is {p:.3f}. "
            f"Predictive uncertainty (entropy) is {H:.3f}. "
            f"{tumor_desc} "
        )

        if info.motion_flag:
            findings += (
                "Motion artefacts are suspected in this MRI slice, which may partially degrade fine structural details. "
            )

    # -------------- Impression --------------
    if triage_level == "high":
        impression = (
            f"High-priority case. Automated analysis strongly suggests {t} "
            f"with high confidence and relatively low predictive uncertainty."
        )
    elif triage_level == "medium":
        impression = (
            f"Intermediate-priority case. Automated analysis suggests {t}, "
            f"but there is moderate uncertainty and/or image quality limitations."
        )
    else:
        impression = (
            "Low-priority case from the model's perspective. "
            f"The prediction ({t}) is relatively confident and uncertainty is low."
        )

    # -------------- Recommendation --------------
    if t == "notumor":
        if triage_level == "low":
            recommendation = (
                "Recommend correlation with clinical history and routine follow-up as indicated. "
                "If new neurological symptoms arise, further imaging should be considered."
            )
        else:
            recommendation = (
                "Despite a 'no tumor' prediction, uncertainty or artefacts are present. "
                "Recommend radiologist review and consideration of additional MRI sequences or follow-up imaging."
            )
    else:
        recommendation = (
            "This report is generated by an automated research model and is NOT a final diagnosis. "
            "Recommend formal review by a neuroradiologist. "
            "Further imaging, contrast-enhanced sequences, and multidisciplinary discussion may be appropriate "
            "depending on clinical context."
        )

    return {
        "findings": findings,
        "impression": impression,
        "recommendation": recommendation,
        "triage_level": triage_level,
    }