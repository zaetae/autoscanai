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

_device = "cuda" if torch.cuda.is_available() else "cpu"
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
You describe brain MRI findings in a structured, formal, and technical style.
Use terms such as: intra-axial, extra-axial, vasogenic oedema, mass effect,
contrast-enhancing ring, diffusion restriction, T1 hypointense, T2/FLAIR hyperintense, etc.
Do not give treatment advice. Always remind that this is an AI research output, not a diagnosis.
""".strip()

    prompt = f"""
{system_instruction}

Task:
Write a detailed explanatory paragraph about the output of an AI model
that classifies brain MRI into tumor subtypes.

Input:
- Predicted tumor subtype: {predicted_class}
- Model confidence (0–1): {confidence:.3f}
- Image quality comment: {quality_text}

Requirements:
1. Start with 1–2 sentences summarising what lesion the AI believes is present
   and how confident it is.
2. Then add 4–6 sentences describing:
   - Whether this entity is typically intra-axial or extra-axial.
   - Its usual location in the brain and growth pattern.
   - Typical MRI signal characteristics (T1, T2/FLAIR, contrast enhancement,
     oedema, and mass effect) associated with this tumor type.
3. Mention at least two important differential diagnoses and briefly state
   how the imaging pattern usually differs from them.
4. End with 1 sentence clearly stating that this explanation is generated
   by an automated research model and must not be used as a stand-alone
   clinical diagnosis.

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
            do_sample=False,          
            num_beams=4,              
            early_stopping=True,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text.strip()
