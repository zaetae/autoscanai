# src/med_explainer.py
"""
Medical-style explanation generator for AutoScanAI.

Currently uses a general HF model (google/flan-t5-base) but with a very
strong, neuroradiology-focused prompt to get more technical language.

This is for RESEARCH ONLY – not clinical use.
"""

from typing import Tuple

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# You can swap this later to a medical LLM when environment allows.
MODEL_NAME = "google/flan-t5-base"

# Force CPU for explanation model to avoid GPU memory issues
# (Main classification models already use GPU)
_device = "cpu"
_tokenizer = None
_model = None


def _load_model() -> Tuple[AutoTokenizer, AutoModelForSeq2SeqLM]:
    """Lazy-load the HF model once."""
    global _tokenizer, _model
    if _model is not None:
        return _tokenizer, _model

    print(f"[med_explainer] Loading HF model: {MODEL_NAME} on '{_device}'")
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(_device)
    _model.eval()
    return _tokenizer, _model


def _build_prompt(
    predicted_class: str,
    confidence: float,
    motion_detected: bool,
    noisy_detected: bool,
) -> str:
    """
    Build a neuroradiology-style prompt.

    We force:
    - technical vocabulary
    - typical locations / imaging patterns
    - differential diagnoses
    - strong disclaimer
    """

    quality_bits = []
    if motion_detected:
        quality_bits.append(
            "There is evidence of motion artefact which may slightly degrade edge sharpness."
        )
    if noisy_detected:
        quality_bits.append(
            "The image shows increased noise level, which may obscure subtle signal changes."
        )
    if not quality_bits:
        quality_bits.append(
            "Overall image quality is adequate for interpretation, with preserved grey–white differentiation."
        )

    quality_text = " ".join(quality_bits)

    # Small helper so FLAN behaves more like a specialist.
    system_instruction = """
You are a board-certified neuroradiologist writing for another physician.
You describe brain MRI findings in a structured, formal, and technical style using WHO 2021 CNS tumor classification.
Use terms such as: intra-axial, extra-axial, vasogenic oedema, mass effect,
contrast-enhancing ring, diffusion restriction, T1 hypointense, T2/FLAIR hyperintense, etc.
Use Arabic numerals for tumor grades (1, 2, 3, 4) NOT Roman numerals. Do NOT use the term 'anaplastic'.
Do not give treatment advice. Always remind that this is an AI research output, not a diagnosis.
""".strip()

    prompt = f"""
{system_instruction}

Task:
Write a detailed explanatory paragraph about the output of an AI model
that classifies brain MRI into tumor subtypes using WHO 2021 CNS classification.

Input:
- Predicted tumor subtype: {predicted_class}
- Model confidence (0–1): {confidence:.3f}
- Image quality comment: {quality_text}

Requirements:
1. Start with 1–2 sentences summarising what lesion the AI believes is present
   and how confident it is, using WHO 2021 nomenclature.
2. Then add 4–6 sentences describing:
   - Whether this entity is typically intra-axial or extra-axial.
   - Its usual location in the brain and growth pattern.
   - Typical MRI signal characteristics (T1, T2/FLAIR, contrast enhancement,
     oedema, and mass effect) associated with this tumor type.
   - Key molecular markers required for WHO 2021 classification (if applicable).
3. Mention at least two important differential diagnoses and briefly state
   how the imaging pattern usually differs from them.
4. End with 1 sentence clearly stating that this explanation is generated
   by an automated research model and must not be used as a stand-alone
   clinical diagnosis. Molecular testing is required for complete WHO 2021 classification.

Write everything as a coherent paragraph or two, no bullet points, no headings.
Explanation:
""".strip()

    return prompt


def generate_explanation(
    predicted_class: str,
    confidence: float,
    motion_detected: bool = False,
    noisy_detected: bool = False,
    max_new_tokens: int = 260,
) -> str:
    """
    Main API used by the Streamlit app.

    Returns a technical neuroradiology-flavoured explanation string.
    """
    tokenizer, model = _load_model()
    prompt = _build_prompt(
        predicted_class=predicted_class,
        confidence=confidence,
        motion_detected=motion_detected,
        noisy_detected=noisy_detected,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(_device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            num_beams=1,
            repetition_penalty=1.5,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # If still getting repetitive output, use a knowledge-based fallback
    if text.count(text[:50]) > 2 or len(text) < 100:
        text = _generate_knowledge_based_explanation(predicted_class, confidence)

    return text.strip()


def _generate_knowledge_based_explanation(predicted_class: str, confidence: float) -> str:
    """Generate explanation using tumor-specific medical knowledge per WHO 2021 CNS classification."""
    tumor_info = {
        "glioma": {
            "full_name": "Adult-Type Diffuse Glioma (WHO CNS5 2021)",
            "location": "intra-axial",
            "who_2021_note": "Per WHO 2021, diffuse gliomas are classified as: Astrocytoma, IDH-mutant (grades 2-4); Oligodendroglioma, IDH-mutant, 1p/19q-codeleted (grades 2-3); or Glioblastoma, IDH-wildtype (grade 4 only). Molecular markers (IDH, 1p/19q, ATRX) are required for definitive classification.",
            "characteristics": "typically presents as a T2/FLAIR hyperintense mass with variable contrast enhancement. Glioblastoma (IDH-wildtype, grade 4) often shows ring enhancement with central necrosis and surrounding vasogenic edema.",
            "differentials": "primary CNS lymphoma (which typically shows homogeneous enhancement and periventricular location) and metastatic disease (which tends to be more circumscribed at the gray-white junction)"
        },
        "meningioma": {
            "full_name": "Meningioma (WHO CNS5 2021)",
            "location": "extra-axial",
            "who_2021_note": "Per WHO 2021, meningioma is a single tumor type with 15 histological subtypes graded 1-3. Grade 3 can be indicated by TERT promoter mutation or CDKN2A/B homozygous deletion. Arabic numerals (1, 2, 3) are used instead of Roman numerals.",
            "characteristics": "demonstrates intense, homogeneous contrast enhancement with a characteristic dural tail sign. The lesion is typically T1 isointense and T2 iso-to-hyperintense.",
            "differentials": "dural metastasis and solitary fibrous tumor/hemangiopericytoma, both of which may show more aggressive features or bone destruction"
        },
        "pituitary": {
            "full_name": "Pituitary Neuroendocrine Tumor (PitNET) / Pituitary Adenoma (WHO CNS5 2021)",
            "location": "sellar/suprasellar region",
            "who_2021_note": "Per WHO 2021, the term 'PitNET' (Pituitary Neuroendocrine Tumor) is preferred. Classification is now based on transcription factor lineage (PIT1, TPIT, SF1) rather than just hormone production.",
            "characteristics": "appears as a sellar mass that may extend into the suprasellar cistern. Macroadenomas typically show less enhancement than normal pituitary tissue on dynamic imaging.",
            "differentials": "craniopharyngioma (which often shows calcification and cystic components) and Rathke cleft cyst (which is typically non-enhancing)"
        },
        "notumor": {
            "full_name": "No Tumor Detected",
            "location": "N/A",
            "who_2021_note": "",
            "characteristics": "The brain parenchyma shows normal gray-white matter differentiation without focal mass lesion, abnormal enhancement, or significant mass effect.",
            "differentials": "subtle low-grade lesions or non-neoplastic pathology that may require additional imaging sequences"
        }
    }

    pred_lower = predicted_class.lower().replace(" ", "").replace("_", "")
    if pred_lower in ["notumor", "no_tumor", "normal"]:
        pred_lower = "notumor"

    info = tumor_info.get(pred_lower, tumor_info["glioma"])
    conf_text = "high" if confidence >= 0.85 else "moderate" if confidence >= 0.65 else "lower"

    who_note = f" {info['who_2021_note']}" if info.get('who_2021_note') else ""

    return f"""The AI model has identified findings most consistent with {info['full_name']} with {conf_text} confidence ({confidence:.1%}). This lesion is characteristically {info['location']} and {info['characteristics']}{who_note} Key differential diagnoses to consider include {info['differentials']}.

**Important Disclaimer**: This analysis is generated by an AI research system and must not be used as a standalone clinical diagnosis. Findings require verification by a qualified radiologist, molecular testing for complete WHO 2021 classification, and correlation with clinical history, physical examination, and additional diagnostic studies as appropriate."""
