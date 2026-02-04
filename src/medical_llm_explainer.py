#!/usr/bin/env python3
"""
Advanced Medical LLM Explainer for AutoScanAI

Uses state-of-the-art medical LLMs from HuggingFace to generate thorough,
professional neuroradiology explanations after tumor classification,
heatmap generation, and 3D reconstruction.

Supported Models (in priority order):
1. OpenBioLLM-8B (aaditya/Llama3-OpenBioLLM-8B) - Best biomedical performance
2. Meditron3-8B (OpenMeditron/Meditron3-8B) - Clinical medicine specialist
3. BioMistral-7B (BioMistral/BioMistral-7B) - Medical domain fine-tuned
4. FLAN-T5-base (google/flan-t5-base) - Fallback

Includes 3D volume metrics integration for enhanced explanations:
- ABC/2 clinical volume estimation
- Tumor dimensions (A, B, C diameters)
- Volume classification (micro/small/medium/large)
- Spatial location analysis

Author: AutoScanAI Team
"""

import json
import os
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import torch

warnings.filterwarnings('ignore')

# Debug flag: set DEBUG_EXPLAIN=true to log explanation debug info
DEBUG_EXPLAIN = os.environ.get("DEBUG_EXPLAIN", "").lower() in ("true", "1", "yes")

# Prompt version: "v1" (original) or "v2_facts_grounded" (new facts-grounded prompt)
# Set via environment variable or change default here
PROMPT_VERSION = os.environ.get("PROMPT_VERSION", "v2_facts_grounded")

# Required keys for JSON output format
JSON_OUTPUT_REQUIRED_KEYS = [
    "summary",
    "model_prediction",
    "quantitative_findings",
    "image_quality",
    "uncertainty_and_limits",
    "suggested_next_steps",
]

# Global model cache
_explainer_instance: Optional['MedicalLLMExplainer'] = None


def _save_explanation_debug(
    output_dir: str,
    model_id: str,
    is_fallback: bool,
    prompt: str,
    inputs_dict: Dict[str, Any],
    raw_output: str,
    final_output: str
) -> str:
    """
    Save explanation debug info to output_dir/explanation_debug.json.

    Args:
        output_dir: Directory to save debug file
        model_id: The actual model ID used (primary or fallback)
        is_fallback: Whether fallback model was used
        prompt: Full prompt text sent to the model
        inputs_dict: Dict of inputs (predicted_class, confidence, tumor_metrics, etc.)
        raw_output: Raw model output before cleanup
        final_output: Final processed output

    Returns:
        Path to the saved debug file
    """
    debug_info = {
        "timestamp": datetime.now().isoformat(),
        "model_id": model_id,
        "is_fallback": is_fallback,
        "inputs": inputs_dict,
        "prompt": prompt,
        "raw_output": raw_output,
        "final_output": final_output,
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    debug_file = output_path / "explanation_debug.json"

    with open(debug_file, "w") as f:
        json.dump(debug_info, f, indent=2, default=str)

    print(f"[MedicalLLMExplainer] Debug info saved to: {debug_file}")
    return str(debug_file)


# ============================================================================
# TUMOR-SPECIFIC MEDICAL KNOWLEDGE DATABASE
# ============================================================================

TUMOR_KNOWLEDGE = {
    "glioma": {
        "full_name": "Adult-Type Diffuse Glioma (WHO CNS5 2021)",
        "who_grades": "CNS WHO grade 2, 3, or 4 (Arabic numerals per WHO 2021)",
        "who_2021_classification": {
            "astrocytoma_idh_mutant": "Astrocytoma, IDH-mutant (grades 2, 3, or 4)",
            "oligodendroglioma": "Oligodendroglioma, IDH-mutant and 1p/19q-codeleted (grades 2 or 3)",
            "glioblastoma": "Glioblastoma, IDH-wildtype (grade 4 only)"
        },
        "location": "intra-axial (within brain parenchyma)",
        "common_sites": "cerebral hemispheres, particularly frontal and temporal lobes, corpus callosum (butterfly glioma)",
        "imaging_characteristics": [
            "T1-weighted: typically hypointense to isointense",
            "T2/FLAIR: hyperintense with infiltrative margins, may cross corpus callosum",
            "Contrast enhancement: variable (ring-enhancing in glioblastoma, minimal in lower grades)",
            "Vasogenic edema: present, often extensive in high-grade tumors",
            "Mass effect: variable depending on size and grade",
            "Diffusion: restricted diffusion in hypercellular high-grade components",
            "Perfusion: elevated rCBV in high-grade tumors",
            "Spectroscopy: elevated Cho/NAA ratio, lipid/lactate peak in necrosis"
        ],
        "molecular_markers_who2021": {
            "required_for_classification": [
                "IDH1/IDH2 mutation status (defines tumor type)",
                "1p/19q codeletion status (required for oligodendroglioma diagnosis)",
                "ATRX loss (supports astrocytic lineage in IDH-mutant tumors)"
            ],
            "glioblastoma_defining_features": [
                "TERT promoter mutation (can define glioblastoma even without necrosis/MVP)",
                "EGFR amplification (can define glioblastoma even without necrosis/MVP)",
                "+7/-10 (chromosome 7 gain/chromosome 10 loss - defines glioblastoma)"
            ],
            "prognostic_markers": [
                "MGMT promoter methylation (predicts temozolomide response)",
                "CDKN2A/B homozygous deletion (indicates grade 4 in IDH-mutant astrocytoma)",
                "H3 K27M mutation (defines diffuse midline glioma)"
            ]
        },
        "who_2021_key_changes": [
            "Glioblastoma now defined as IDH-wildtype ONLY",
            "IDH-mutant grade 4 astrocytomas are NOT called glioblastoma",
            "Molecular features can define glioblastoma even without histologic necrosis/MVP",
            "Arabic numerals (2, 3, 4) replace Roman numerals (II, III, IV)",
            "Term 'anaplastic' no longer used - replaced by grade number only"
        ],
        "differentials": [
            "Metastasis (typically more well-circumscribed, often multiple, at gray-white junction)",
            "Primary CNS lymphoma (often periventricular, homogeneous enhancement, immunocompromised)",
            "Demyelinating lesion (incomplete ring enhancement, less mass effect, younger patients)",
            "Abscess (smooth thin-walled ring enhancement, restricted diffusion centrally)",
            "Radiation necrosis (in previously treated patients)"
        ],
        "size_categories": {
            "small": (0, 20),      # mm diameter
            "medium": (20, 40),
            "large": (40, 60),
            "giant": (60, 999)
        },
        "clinical_context": "Most common primary brain tumor in adults. Per WHO 2021, molecular profiling is essential: IDH-wildtype glioblastoma has median survival 14-16 months; IDH-mutant astrocytoma grade 4 has better prognosis (~31 months). Integrated diagnosis combining histology and molecular markers is now standard."
    },
    "meningioma": {
        "full_name": "Meningioma (WHO CNS5 2021)",
        "who_grades": "CNS WHO grade 1, 2, or 3 (single tumor type with 15 histological subtypes)",
        "who_2021_classification": {
            "grade_1": "Grade 1 (80%) - includes meningothelial, fibrous, transitional, psammomatous, angiomatous, microcystic, secretory, lymphoplasmacyte-rich, metaplastic subtypes",
            "grade_2": "Grade 2 (15-20%) - includes atypical, chordoid, clear cell subtypes; or meets criteria: 4-19 mitoses/10 HPF, brain invasion, or ≥3 of 5 histologic features",
            "grade_3": "Grade 3 (1-3%) - includes papillary, rhabdoid subtypes; or ≥20 mitoses/10 HPF, or frank anaplasia"
        },
        "location": "extra-axial (arising from arachnoid cap cells of meningeal coverings)",
        "common_sites": "parasagittal/falcine (25%), convexity (20%), sphenoid wing (20%), olfactory groove, tuberculum sellae, cerebellopontine angle, foramen magnum",
        "imaging_characteristics": [
            "T1-weighted: isointense to slightly hypointense relative to gray matter",
            "T2-weighted: isointense to slightly hyperintense, may show central flow voids",
            "Contrast enhancement: intense, homogeneous enhancement (hallmark finding)",
            "Dural tail sign: characteristic enhancing dural thickening adjacent to mass (60-70%)",
            "CSF cleft: often visible between tumor and brain parenchyma (extra-axial sign)",
            "Calcifications: common (20-25%), punctate or dense, seen as signal voids",
            "Hyperostosis: thickening of adjacent calvarium (20-40%)",
            "Peritumoral edema: variable, more common in grade 2/3"
        ],
        "molecular_markers_who2021": {
            "subtype_defining": [
                "SMARCE1 mutation (clear cell meningioma)",
                "BAP1 mutation (rhabdoid and papillary subtypes, aggressive behavior)",
                "KLF4/TRAF7 mutations (secretory meningioma)"
            ],
            "grade_3_indicators": [
                "TERT promoter mutation (indicates CNS WHO grade 3)",
                "CDKN2A/B homozygous deletion (indicates CNS WHO grade 3)"
            ],
            "prognostic": [
                "H3K27me3 loss of nuclear expression (potentially worse prognosis)",
                "NF2 mutation (associated with multiple meningiomas in NF2 syndrome)"
            ]
        },
        "who_2021_key_changes": [
            "Meningioma is now a SINGLE tumor type (not separate grade 1, 2, 3 types)",
            "15 histological subtypes with grades assigned within the single type",
            "Brain invasion alone now sufficient for grade 2",
            "TERT promoter mutation or CDKN2A/B deletion indicates grade 3",
            "Term 'anaplastic meningioma' replaced by 'meningioma, CNS WHO grade 3'"
        ],
        "differentials": [
            "Dural metastasis (often associated with known primary malignancy, breast/prostate/lung)",
            "Solitary fibrous tumor/hemangiopericytoma (narrow dural base, 'mushroom' shape)",
            "Schwannoma (if in CPA, centered on IAC, associated with NF2)",
            "En plaque meningioma vs dural lymphoma",
            "Plasmacytoma (lytic bone involvement)"
        ],
        "size_categories": {
            "small": (0, 20),
            "medium": (20, 40),
            "large": (40, 60),
            "giant": (60, 999)
        },
        "clinical_context": "Most common extra-axial tumor. Per WHO 2021, meningioma is a single tumor type with grades 1-3 assigned based on histology and molecular features. Grade 1 has excellent prognosis; molecular markers (TERT, CDKN2A/B) now important for grade 3 designation."
    },
    "pituitary": {
        "full_name": "Pituitary Adenoma / Pituitary Neuroendocrine Tumor (PitNET) (WHO CNS5 2021)",
        "who_grades": "Pituitary adenomas are not formally graded; PitNET terminology now preferred",
        "who_2021_classification": {
            "nomenclature": "WHO 2021 prefers 'Pituitary Neuroendocrine Tumor (PitNET)' over 'adenoma'",
            "classification_basis": "Now classified by transcription factor lineage and hormone production",
            "pit1_lineage": "PIT1-lineage: somatotroph, lactotroph, thyrotroph, mammosomatotroph, mixed",
            "tpit_lineage": "TPIT-lineage: corticotroph adenomas",
            "sf1_lineage": "SF1-lineage: gonadotroph adenomas",
            "null_cell": "Null cell adenoma (no specific lineage markers)"
        },
        "location": "sellar/suprasellar region (sella turcica)",
        "common_sites": "pituitary fossa, with potential suprasellar extension toward optic chiasm, lateral extension into cavernous sinus",
        "imaging_characteristics": [
            "T1-weighted: isointense to hypointense relative to normal pituitary",
            "T2-weighted: variable signal intensity",
            "Dynamic contrast: enhances less avidly and later than normal pituitary",
            "Microadenoma (<10mm): focal hypointensity within gland, may deviate stalk",
            "Macroadenoma (>=10mm): 'snowman' or 'figure-8' configuration with suprasellar extension",
            "Cavernous sinus invasion: encasement of internal carotid artery (Knosp grade)",
            "Hemorrhage/apoplexy: heterogeneous signal with blood products if acute",
            "Cystic changes: common in larger adenomas"
        ],
        "functional_types": [
            "Prolactinoma/Lactotroph PitNET (most common, elevated prolactin)",
            "Somatotroph PitNET (growth hormone-secreting, acromegaly)",
            "Corticotroph PitNET (ACTH-secreting, Cushing's disease)",
            "Thyrotroph PitNET (TSH-secreting, rare)",
            "Non-functioning/Gonadotroph PitNET (visual symptoms, hypopituitarism)"
        ],
        "molecular_markers_who2021": {
            "transcription_factors": [
                "PIT1 (somatotroph, lactotroph, thyrotroph lineage)",
                "TPIT (corticotroph lineage)",
                "SF1 (gonadotroph lineage)",
                "GATA3 (gonadotroph and thyrotroph)"
            ],
            "aggressive_behavior_markers": [
                "High Ki-67 proliferation index (>3%)",
                "p53 overexpression",
                "Elevated mitotic count"
            ]
        },
        "who_2021_key_changes": [
            "Terminology shift from 'adenoma' to 'PitNET' (Pituitary Neuroendocrine Tumor)",
            "Classification now based on transcription factor lineage, not just hormone",
            "Removes 'atypical adenoma' category",
            "High-risk adenomas identified by invasion, Ki-67, mitoses"
        ],
        "differentials": [
            "Craniopharyngioma (calcification, cystic, suprasellar predominant, bimodal age)",
            "Rathke cleft cyst (non-enhancing, T1 hyperintense, midline)",
            "Meningioma (dural-based, separate from pituitary gland, intense enhancement)",
            "Hypophysitis (diffuse enlargement, thickened stalk)",
            "Metastasis to pituitary (diabetes insipidus common)"
        ],
        "size_categories": {
            "micro": (0, 10),       # Microadenoma
            "macro_small": (10, 20),
            "macro_medium": (20, 40),
            "macro_large": (40, 999)  # Giant adenoma
        },
        "clinical_context": "Most common sellar mass. WHO 2021 prefers 'PitNET' terminology and classifies by transcription factor lineage. Can be functioning (hormone-secreting) or non-functioning. Prolactinomas often medically managed with dopamine agonists."
    },
    "notumor": {
        "full_name": "No Tumor Detected",
        "who_grades": "N/A",
        "location": "N/A",
        "common_sites": "N/A",
        "imaging_characteristics": [
            "Normal brain parenchyma with preserved gray-white matter differentiation",
            "No focal mass lesion identified",
            "No abnormal contrast enhancement pattern",
            "No significant mass effect or midline shift",
            "Ventricles and sulci appear normal for patient's age",
            "No restricted diffusion to suggest acute pathology",
            "Normal vascular flow voids"
        ],
        "differentials": [
            "Small lesion below detection threshold of current imaging",
            "Non-neoplastic pathology (infection, inflammation, demyelination, vascular)",
            "Motion artifact potentially obscuring subtle findings",
            "Suboptimal imaging technique limiting evaluation"
        ],
        "size_categories": {},
        "clinical_context": "AI model detected no evidence of brain tumor in this image. If clinical symptoms persist, recommend correlation with clinical history, additional imaging sequences (contrast, DWI, perfusion), or follow-up imaging as clinically indicated."
    }
}

# Volume size interpretation thresholds
VOLUME_THRESHOLDS = {
    "glioma": {
        "small": 5000,      # mm³
        "medium": 20000,
        "large": 50000,
        "very_large": 100000
    },
    "meningioma": {
        "small": 3000,
        "medium": 15000,
        "large": 40000,
        "very_large": 80000
    },
    "pituitary": {
        "micro": 500,       # <10mm = microadenoma
        "small": 2000,
        "medium": 8000,
        "large": 20000
    }
}


# ============================================================================
# MEDICAL LLM EXPLAINER CLASS
# ============================================================================

class MedicalLLMExplainer:
    """
    Advanced medical explanation generator using state-of-the-art HuggingFace LLMs.

    Model Priority:
    1. OpenBioLLM-8B - Best biomedical benchmark performance (72.5% avg)
    2. Meditron3-8B - Clinical medicine specialist
    3. BioMistral-7B - Medical domain fine-tuned
    4. FLAN-T5-base - Lightweight fallback

    Features:
    - 4-bit quantization for memory efficiency
    - 3D volume metrics integration
    - Tumor-type specific medical knowledge
    - Clinical grading information
    - Comprehensive differential diagnoses

    Usage:
        explainer = MedicalLLMExplainer()
        explanation = explainer.generate_explanation(
            predicted_class="glioma",
            confidence=0.92,
            tumor_metrics={
                'volume_mm3': 15000,
                'dimensions_mm': (35, 28, 30),
                'tumor_percentage': 3.5
            }
        )
    """

    # Model options in priority order
    AVAILABLE_MODELS = {
        "openbiollm": "aaditya/Llama3-OpenBioLLM-8B",
        "meditron3": "OpenMeditron/Meditron3-8B",
        "biomistral": "BioMistral/BioMistral-7B",
        "flan-t5": "google/flan-t5-base"
    }

    PRIMARY_MODEL = "aaditya/Llama3-OpenBioLLM-8B"  # OpenBioLLM as primary
    SECONDARY_MODEL = "BioMistral/BioMistral-7B"    # BioMistral as backup
    FALLBACK_MODEL = "google/flan-t5-base"          # FLAN-T5 as final fallback

    def __init__(
        self,
        model_id: Optional[str] = None,
        use_4bit: bool = True,
        device: str = "auto",
        max_new_tokens: int = 768,
        verbose: bool = True
    ):
        """
        Initialize the medical LLM explainer.

        Args:
            model_id: HuggingFace model ID. Defaults to OpenBioLLM-8B.
            use_4bit: Enable 4-bit quantization (reduces VRAM from ~16GB to ~5GB).
            device: 'auto', 'cuda', or 'cpu'.
            max_new_tokens: Maximum tokens in generated explanation.
            verbose: Print loading status messages.
        """
        self.model_id = model_id or self.PRIMARY_MODEL
        self.use_4bit = use_4bit
        self.max_new_tokens = max_new_tokens
        self.verbose = verbose

        # Determine device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Model components (lazy loaded)
        self._model = None
        self._tokenizer = None
        self._is_fallback = False
        self._model_type = None  # 'causal' or 'seq2seq'
        self._actual_model_id = None

        if self.verbose:
            print(f"[MedicalLLMExplainer] Initialized with model: {self.model_id}")
            print(f"[MedicalLLMExplainer] Device: {self.device}, 4-bit: {self.use_4bit}")

    def _load_model(self) -> Tuple[Any, Any]:
        """
        Lazy-load the model with cascading fallback logic.

        Returns:
            Tuple of (tokenizer, model)
        """
        if self._model is not None:
            return self._tokenizer, self._model

        # Try models in priority order
        models_to_try = [self.model_id]
        if self.model_id != self.SECONDARY_MODEL:
            models_to_try.append(self.SECONDARY_MODEL)

        for model_id in models_to_try:
            try:
                if self.verbose:
                    print(f"[MedicalLLMExplainer] Attempting to load {model_id}...")

                from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

                # Configure 4-bit quantization
                quantization_config = None
                if self.use_4bit and self.device == "cuda":
                    try:
                        import bitsandbytes
                        quantization_config = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_compute_dtype=torch.float16,
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_quant_type="nf4"
                        )
                        if self.verbose:
                            print("[MedicalLLMExplainer] 4-bit quantization enabled")
                    except ImportError:
                        if self.verbose:
                            print("[MedicalLLMExplainer] bitsandbytes not available, using full precision")

                # Load tokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(
                    model_id,
                    trust_remote_code=True
                )

                # Ensure pad token is set
                if self._tokenizer.pad_token is None:
                    self._tokenizer.pad_token = self._tokenizer.eos_token

                # Load model
                if quantization_config:
                    self._model = AutoModelForCausalLM.from_pretrained(
                        model_id,
                        quantization_config=quantization_config,
                        device_map="auto",
                        trust_remote_code=True
                    )
                else:
                    self._model = AutoModelForCausalLM.from_pretrained(
                        model_id,
                        torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                        device_map="auto" if self.device == "cuda" else None,
                        trust_remote_code=True
                    )
                    if self.device == "cpu":
                        self._model = self._model.to(self.device)

                self._model.eval()
                self._is_fallback = False
                self._model_type = "causal"
                self._actual_model_id = model_id

                if self.verbose:
                    print(f"[MedicalLLMExplainer] Successfully loaded {model_id}")

                return self._tokenizer, self._model

            except Exception as e:
                if self.verbose:
                    print(f"[MedicalLLMExplainer] Failed to load {model_id}: {e}")
                continue

        # All causal models failed, fall back to FLAN-T5
        if self.verbose:
            print(f"[MedicalLLMExplainer] Falling back to {self.FALLBACK_MODEL}...")
        return self._load_fallback_model()

    def _load_fallback_model(self) -> Tuple[Any, Any]:
        """Load FLAN-T5 as final fallback."""
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        self._tokenizer = AutoTokenizer.from_pretrained(self.FALLBACK_MODEL)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.FALLBACK_MODEL)
        self._model = self._model.to(self.device)
        self._model.eval()
        self._is_fallback = True
        self._model_type = "seq2seq"
        self._actual_model_id = self.FALLBACK_MODEL

        if self.verbose:
            print(f"[MedicalLLMExplainer] Loaded fallback model: {self.FALLBACK_MODEL}")

        return self._tokenizer, self._model

    def _interpret_volume(self, tumor_type: str, volume_mm3: float) -> str:
        """Interpret tumor volume in clinical context."""
        if volume_mm3 <= 0:
            return "no measurable volume"

        # Convert to cm³ for clinical reporting
        volume_cm3 = volume_mm3 / 1000.0

        thresholds = VOLUME_THRESHOLDS.get(tumor_type.lower(), VOLUME_THRESHOLDS["glioma"])

        if tumor_type.lower() == "pituitary":
            if volume_mm3 < thresholds.get("micro", 500):
                return f"microadenoma ({volume_cm3:.2f} cm³)"
            elif volume_mm3 < thresholds.get("small", 2000):
                return f"small macroadenoma ({volume_cm3:.2f} cm³)"
            elif volume_mm3 < thresholds.get("medium", 8000):
                return f"medium macroadenoma ({volume_cm3:.2f} cm³)"
            else:
                return f"giant adenoma ({volume_cm3:.2f} cm³)"
        else:
            if volume_mm3 < thresholds.get("small", 5000):
                return f"small tumor volume ({volume_cm3:.2f} cm³)"
            elif volume_mm3 < thresholds.get("medium", 20000):
                return f"moderate tumor volume ({volume_cm3:.2f} cm³)"
            elif volume_mm3 < thresholds.get("large", 50000):
                return f"large tumor volume ({volume_cm3:.2f} cm³)"
            else:
                return f"very large tumor volume ({volume_cm3:.2f} cm³)"

    def _interpret_dimensions(self, tumor_type: str, dimensions_mm: Tuple[float, float, float]) -> str:
        """Interpret tumor dimensions clinically."""
        if not dimensions_mm or all(d <= 0 for d in dimensions_mm):
            return "dimensions not measurable"

        A, B, C = dimensions_mm
        max_diameter = max(A, B, C)

        knowledge = TUMOR_KNOWLEDGE.get(tumor_type.lower(), TUMOR_KNOWLEDGE["glioma"])
        size_cats = knowledge.get("size_categories", {})

        # Determine size category
        size_label = "indeterminate"
        for cat, (low, high) in size_cats.items():
            if low <= max_diameter < high:
                size_label = cat
                break

        return f"measuring approximately {A:.1f} x {B:.1f} x {C:.1f} mm (max diameter {max_diameter:.1f} mm, {size_label})"

    def _interpret_volume_efficiency(self, volume_efficiency: float) -> str:
        """
        Interpret volume efficiency (ratio of actual voxels to bounding box volume).

        Volume efficiency indicates tumor shape:
        - High (>0.7): More uniform/spherical shape, densely packed
        - Medium (0.4-0.7): Moderate irregularity
        - Low (<0.4): Highly irregular/tapered shape, infiltrative pattern

        Args:
            volume_efficiency: Ratio between 0 and 1

        Returns:
            Clinical interpretation string
        """
        if volume_efficiency <= 0:
            return "volume efficiency not available"

        if volume_efficiency >= 0.7:
            return f"volume efficiency {volume_efficiency:.2f} (uniform/spherical shape, suggests well-circumscribed lesion)"
        elif volume_efficiency >= 0.4:
            return f"volume efficiency {volume_efficiency:.2f} (moderately irregular shape)"
        else:
            return f"volume efficiency {volume_efficiency:.2f} (highly irregular/tapered shape, may suggest infiltrative growth pattern)"

    def _interpret_z_extent(self, z_extent: int, z_bounds: Optional[Tuple[int, int]] = None) -> str:
        """
        Interpret z-extent (number of slices the tumor spans).

        Z-extent indicates depth spread through the brain:
        - Small (<10 slices): Superficial or localized lesion
        - Medium (10-30 slices): Moderate depth involvement
        - Large (>30 slices): Extensive craniocaudal spread

        Args:
            z_extent: Number of slices
            z_bounds: Optional (z_min, z_max) slice indices

        Returns:
            Clinical interpretation string
        """
        if z_extent <= 0:
            return "z-extent not available (depth spread unknown)"

        bounds_str = ""
        if z_bounds and len(z_bounds) >= 2:
            bounds_str = f" (slices {z_bounds[0]} to {z_bounds[1]})"

        if z_extent < 10:
            return f"z-extent {z_extent} slices{bounds_str} (superficial/localized, limited craniocaudal spread)"
        elif z_extent < 30:
            return f"z-extent {z_extent} slices{bounds_str} (moderate depth involvement)"
        else:
            return f"z-extent {z_extent} slices{bounds_str} (extensive craniocaudal spread, deep involvement)"

    def _get_uncertainty_language(
        self,
        predicted_class: str,
        confidence: float,
        low_confidence_flag: bool
    ) -> Tuple[str, str]:
        """
        Get appropriate uncertainty language based on confidence and prediction.

        Returns cautious language for:
        - Low confidence predictions (<60%)
        - "notumor" predictions (requires careful exclusion)

        Args:
            predicted_class: The predicted tumor class
            confidence: Model confidence (0-1)
            low_confidence_flag: Whether confidence is below threshold

        Returns:
            Tuple of (uncertainty_prefix, uncertainty_suffix)
        """
        pred_lower = predicted_class.lower().replace(" ", "").replace("_", "")
        is_notumor = pred_lower in ["notumor", "no_tumor", "normal"]

        if low_confidence_flag or confidence < 0.6:
            prefix = "**CAUTION: LOW CONFIDENCE PREDICTION** - "
            suffix = (
                "\n\n**UNCERTAINTY NOTE**: This prediction has LOW confidence ({:.1%}). "
                "The AI model is uncertain about this classification. "
                "Clinical correlation is ESSENTIAL. Consider additional imaging sequences, "
                "contrast administration, or follow-up imaging. "
                "Differential diagnoses should be carefully evaluated."
            ).format(confidence)
        elif is_notumor:
            prefix = "**NOTE: No tumor detected by AI** - "
            suffix = (
                "\n\n**IMPORTANT CAVEAT**: The AI model did not detect a tumor in this image. "
                "However, this does NOT exclude the presence of pathology. "
                "Small lesions, subtle findings, or artifacts may affect AI detection. "
                "If clinical symptoms persist, correlation with clinical history and "
                "additional imaging (contrast, DWI, perfusion) is recommended."
            )
        else:
            prefix = ""
            suffix = ""

        return prefix, suffix

    def _build_advanced_prompt_v1(
        self,
        predicted_class: str,
        confidence: float,
        tumor_metrics: Optional[Dict[str, Any]] = None,
        motion_detected: bool = False,
        noise_detected: bool = False
    ) -> str:
        """
        Build comprehensive neuroradiology prompt with 3D metrics and WHO 2021 classification.

        PROMPT_VERSION="v1" - Original prompt format.

        Args:
            predicted_class: Tumor type
            confidence: Model confidence (0-1)
            tumor_metrics: Dict with volume_mm3, dimensions_mm, tumor_percentage, etc.
            motion_detected: Whether motion artifact was detected
            noise_detected: Whether noise was detected
        """
        # Normalize class name
        pred_lower = predicted_class.lower().replace(" ", "").replace("_", "")
        if pred_lower in ["notumor", "no_tumor", "normal"]:
            pred_lower = "notumor"

        # Get tumor knowledge
        knowledge = TUMOR_KNOWLEDGE.get(pred_lower, TUMOR_KNOWLEDGE["glioma"])

        # Parse tumor metrics
        tumor_metrics = tumor_metrics or {}
        volume_mm3 = tumor_metrics.get('volume_mm3', 0)
        dimensions_mm = tumor_metrics.get('dimensions_mm', (0, 0, 0))
        tumor_percentage = tumor_metrics.get('tumor_percentage', 0)

        # Build volume interpretation
        volume_interpretation = self._interpret_volume(pred_lower, volume_mm3)
        dimension_interpretation = self._interpret_dimensions(pred_lower, dimensions_mm)

        # Build quality assessment
        quality_notes = []
        if motion_detected:
            quality_notes.append("Motion artifact detected, potentially affecting edge definition and small lesion detection.")
        if noise_detected:
            quality_notes.append("Elevated noise level may obscure subtle signal changes.")
        if not quality_notes:
            quality_notes.append("Image quality is adequate for diagnostic interpretation.")
        quality_text = " ".join(quality_notes)

        # Confidence interpretation
        if confidence >= 0.90:
            conf_level = "high"
            conf_interpretation = "The AI model demonstrates high certainty in this classification, though clinical correlation remains essential."
        elif confidence >= 0.75:
            conf_level = "moderate-to-high"
            conf_interpretation = "The model shows good confidence. Differential diagnoses should still be considered based on clinical context."
        elif confidence >= 0.60:
            conf_level = "moderate"
            conf_interpretation = "The model shows moderate confidence. Additional imaging or clinical correlation is recommended."
        else:
            conf_level = "low"
            conf_interpretation = "The model shows uncertainty. This finding requires careful clinical correlation and potentially additional imaging."

        # Build imaging characteristics string
        imaging_chars = "\n".join(f"  - {char}" for char in knowledge["imaging_characteristics"][:6])

        # Build differentials string
        differentials = "\n".join(f"  - {diff}" for diff in knowledge["differentials"][:4])

        # Build WHO 2021 classification info
        who_2021_info = ""
        if "who_2021_classification" in knowledge:
            who_class = knowledge["who_2021_classification"]
            who_2021_info = "\n### WHO 2021 Classification (CNS5)\n"
            for key, value in who_class.items():
                who_2021_info += f"  - **{key.replace('_', ' ').title()}**: {value}\n"

        # Build molecular markers section (WHO 2021)
        molecular_info = ""
        if "molecular_markers_who2021" in knowledge:
            markers = knowledge["molecular_markers_who2021"]
            molecular_info = "\n### Key Molecular Markers (WHO 2021)\n"
            for category, marker_list in markers.items():
                molecular_info += f"**{category.replace('_', ' ').title()}**:\n"
                for marker in marker_list[:3]:  # Limit to 3 per category
                    molecular_info += f"  - {marker}\n"

        # Build WHO 2021 key changes section
        who_changes = ""
        if "who_2021_key_changes" in knowledge:
            changes = knowledge["who_2021_key_changes"][:3]  # Limit to 3
            who_changes = "\n### Important WHO 2021 Updates\n"
            for change in changes:
                who_changes += f"  - {change}\n"

        # System instruction for medical LLM
        system_instruction = """You are a board-certified neuroradiologist with fellowship training in neuro-oncology imaging.
You are writing a detailed radiological interpretation for a referring physician about an AI-assisted brain MRI analysis.
Use formal medical terminology including: intra-axial, extra-axial, mass effect, vasogenic edema, contrast enhancement patterns,
T1/T2 signal characteristics, diffusion restriction, perfusion characteristics, and differential diagnosis.
Structure your response as a professional neuroradiology consultation report following WHO 2021 CNS tumor classification.
Use Arabic numerals for grades (1, 2, 3, 4) NOT Roman numerals. Do NOT use the term 'anaplastic' - use grade numbers instead.
Do NOT provide treatment recommendations. Emphasize that this is an AI research tool requiring clinical correlation."""

        # Main prompt with comprehensive information
        prompt = f"""{system_instruction}

## AI-ASSISTED MRI ANALYSIS RESULTS (WHO CNS5 2021 Classification)

**Primary AI Classification**: {knowledge['full_name']}
**WHO 2021 Grading**: {knowledge.get('who_grades', 'N/A')}
**AI Confidence Level**: {confidence:.1%} ({conf_level})
**Lesion Location**: {knowledge['location']}
{who_2021_info}
### Volumetric Analysis (3D Reconstruction)
- **Estimated Volume**: {volume_interpretation}
- **Lesion Dimensions**: {dimension_interpretation}
- **2D Cross-sectional Coverage**: {tumor_percentage:.1f}% of analyzed slice

### Image Quality Assessment
{quality_text}

### Expected Imaging Characteristics for {predicted_class.title()}
{imaging_chars}
{molecular_info}
### Key Differential Diagnoses
{differentials}
{who_changes}
### Clinical Context
{knowledge['clinical_context']}

---

## TASK
Write a comprehensive neuroradiology consultation report (8-12 sentences) that:

1. **States the AI classification** using WHO 2021 nomenclature with confidence interpretation: {conf_interpretation}

2. **Describes the volumetric findings** including the {volume_interpretation} and dimensions.

3. **Discusses typical imaging features** of {predicted_class} that would support this diagnosis on MRI.

4. **References relevant WHO 2021 molecular markers** that would be important for definitive classification (note that molecular testing is required for complete WHO 2021 classification).

5. **Addresses key differential diagnoses** and distinguishing imaging features.

6. **Provides clinical correlation guidance** specific to this tumor type per WHO 2021 guidelines.

7. **Concludes with a clear disclaimer** that this is an AI research output requiring verification by a qualified radiologist, molecular testing for complete WHO 2021 classification, and clinical correlation.

Write as a cohesive professional paragraph suitable for a radiology consultation report:
"""
        return prompt

    def _build_advanced_prompt_v2_facts_grounded(
        self,
        predicted_class: str,
        confidence: float,
        tumor_metrics: Optional[Dict[str, Any]] = None,
        motion_detected: bool = False,
        noise_detected: bool = False,
        runner_up: Optional[Tuple[str, float]] = None,
    ) -> str:
        """
        Build facts-grounded neuroradiology prompt with explicit metrics.

        PROMPT_VERSION="v2_facts_grounded" - New facts-grounded prompt format.

        Key differences from v1:
        - Prepends compact facts_context block from CaseFacts
        - Enforces: "Use ONLY provided facts; if not provided, say 'unknown'"
        - Requires explicit mention of: predicted_class+confidence, tumor_percentage/volume_mm3, 2D/3D metrics

        Args:
            predicted_class: Tumor type
            confidence: Model confidence (0-1)
            tumor_metrics: Dict with volume_mm3, dimensions_mm, tumor_percentage, etc.
            motion_detected: Whether motion artifact was detected
            noise_detected: Whether noise was detected
            runner_up: Optional (class, confidence) for second-best prediction
        """
        # Import here to avoid circular imports
        from src.case_facts import CaseFacts
        from src.explanation_context import build_explanation_context

        # Normalize class name
        pred_lower = predicted_class.lower().replace(" ", "").replace("_", "")
        if pred_lower in ["notumor", "no_tumor", "normal"]:
            pred_lower = "notumor"

        # Get tumor knowledge
        knowledge = TUMOR_KNOWLEDGE.get(pred_lower, TUMOR_KNOWLEDGE["glioma"])

        # Parse tumor metrics
        tumor_metrics = tumor_metrics or {}
        volume_mm3 = tumor_metrics.get('volume_mm3', 0)
        dimensions_mm = tumor_metrics.get('dimensions_mm', (0, 0, 0))
        tumor_percentage = tumor_metrics.get('tumor_percentage', 0)

        # Build CaseFacts for context generation
        facts = CaseFacts(
            predicted_class=predicted_class,
            confidence=confidence,
            area_px=tumor_metrics.get('area_px', 0),
            area_ratio=tumor_metrics.get('area_ratio', 0.0),
            centroid_2d=tumor_metrics.get('centroid_2d'),
            threshold_used=tumor_metrics.get('threshold_used'),
            components_found=tumor_metrics.get('components_found', 0),
            kept_components=tumor_metrics.get('kept_components', 0),
            voxel_count=tumor_metrics.get('voxel_count', 0),
            z_extent=tumor_metrics.get('z_extent', 0),
            z_bounds=tumor_metrics.get('z_bounds'),
            centroid_3d=tumor_metrics.get('centroid_3d'),
            volume_efficiency=tumor_metrics.get('volume_efficiency', 0.0),
            spacing_mm=tumor_metrics.get('spacing_mm'),
            dimensions_mm=dimensions_mm if any(d > 0 for d in dimensions_mm) else None,
            volume_mm3=volume_mm3,
            tumor_percentage=tumor_percentage,
            motion_detected=motion_detected,
            noise_detected=noise_detected,
            tumor_type=predicted_class,
        )

        # Build facts context block
        facts_context = build_explanation_context(facts, runner_up=runner_up)

        # Build interpretations
        volume_interpretation = self._interpret_volume(pred_lower, volume_mm3)
        dimension_interpretation = self._interpret_dimensions(pred_lower, dimensions_mm)
        volume_efficiency = tumor_metrics.get('volume_efficiency', 0.0)
        volume_eff_interpretation = self._interpret_volume_efficiency(volume_efficiency)
        z_extent = tumor_metrics.get('z_extent', 0)
        z_bounds = tumor_metrics.get('z_bounds')
        z_extent_interpretation = self._interpret_z_extent(z_extent, z_bounds)

        # Get uncertainty language for low confidence or notumor
        low_confidence_flag = confidence < 0.6
        uncertainty_prefix, uncertainty_suffix = self._get_uncertainty_language(
            predicted_class, confidence, low_confidence_flag
        )

        # Confidence interpretation
        if confidence >= 0.90:
            conf_level = "high"
        elif confidence >= 0.75:
            conf_level = "moderate-to-high"
        elif confidence >= 0.60:
            conf_level = "moderate"
        else:
            conf_level = "low"

        # Build imaging characteristics string
        imaging_chars = "\n".join(f"  - {char}" for char in knowledge["imaging_characteristics"][:4])

        # Build differentials string
        differentials = "\n".join(f"  - {diff}" for diff in knowledge["differentials"][:3])

        # Determine if cautious language needed
        is_notumor = pred_lower == "notumor"
        needs_caution = low_confidence_flag or is_notumor

        # System instruction with facts-grounding enforcement
        caution_instruction = ""
        if needs_caution:
            caution_instruction = """
8. **USE CAUTIOUS LANGUAGE**: This is a {'LOW CONFIDENCE' if low_confidence_flag else 'NO TUMOR DETECTED'} result.
   - Emphasize UNCERTAINTY throughout the report
   - Recommend additional imaging or clinical correlation
   - Do NOT make definitive statements about the diagnosis"""

        system_instruction = f"""You are a board-certified neuroradiologist writing a consultation report.

CRITICAL INSTRUCTIONS:
1. Use ONLY the facts provided below. Do NOT invent or assume any values.
2. If a metric is not provided or shows "unknown", explicitly state "unknown" or "not available" in your report.
3. You MUST explicitly mention in your report:
   - The predicted tumor class AND confidence value (e.g., "glioma with 85% confidence")
   - Tumor percentage OR volume_mm3 (state actual value or "unknown" if not provided)
   - Any 2D metrics (area, centroid) if provided, otherwise state "2D metrics not available"
   - Any 3D metrics (voxel_count, z_extent, volume_efficiency) if provided, otherwise state "not available"
4. Use WHO 2021 CNS tumor classification with Arabic numerals for grades (1, 2, 3, 4).
5. Do NOT use the term 'anaplastic' - use grade numbers instead.
6. Do NOT provide treatment recommendations.
7. Conclude with a disclaimer that this is an AI research tool.{caution_instruction}"""

        # Main prompt with facts-grounded structure
        prompt = f"""{uncertainty_prefix}{system_instruction}

## PROVIDED FACTS (use ONLY these values)
{facts_context}

## 3D SHAPE ANALYSIS (interpret these metrics)
- **Volume Efficiency**: {volume_eff_interpretation}
  (Volume efficiency = ratio of tumor voxels to bounding box volume; high values suggest uniform/spherical shape, low values suggest irregular/tapered/infiltrative shape)
- **Z-Extent (Depth Spread)**: {z_extent_interpretation}
  (Z-extent = number of axial slices the tumor spans; indicates craniocaudal spread through the brain)

## TUMOR REFERENCE INFORMATION
**Tumor Type**: {knowledge['full_name']}
**WHO 2021 Grading**: {knowledge.get('who_grades', 'N/A')}
**Typical Location**: {knowledge['location']}

### Key Imaging Characteristics
{imaging_chars}

### Differential Diagnoses
{differentials}

---

## TASK
Write a professional neuroradiology consultation report (8-12 sentences) that:

1. **States the AI classification with exact confidence**: "{predicted_class}" with {confidence:.1%} confidence ({conf_level}).
   {"- **EMPHASIZE THIS IS LOW CONFIDENCE** - use cautious, uncertain language throughout." if low_confidence_flag else ""}
   {"- **NOTE: No tumor detected** - emphasize this does NOT exclude pathology." if is_notumor else ""}

2. **Reports volumetric findings using PROVIDED values only**:
   - Volume: {f"{volume_mm3:.0f} mm³ ({volume_mm3/1000:.2f} cm³)" if volume_mm3 > 0 else "unknown/not measured"}
   - Tumor percentage: {f"{tumor_percentage:.1f}%" if tumor_percentage > 0 else "unknown"}
   - Dimensions: {dimension_interpretation}

3. **Reports 2D/3D metrics if available**:
   - 2D area: {f"{facts.area_px} px" if facts.area_px > 0 else "not available"}
   - 3D voxel count: {f"{facts.voxel_count}" if facts.voxel_count > 0 else "not available"}
   - Z-extent: {z_extent_interpretation}
   - Volume efficiency: {volume_eff_interpretation}

4. **Interprets shape characteristics**:
   - If volume_efficiency available: describe what the shape suggests (uniform vs infiltrative)
   - If z_extent available: describe the depth spread (superficial vs deep involvement)

5. **Notes image quality issues** if motion_detected={motion_detected} or noise_detected={noise_detected}.

6. **Discusses typical imaging features** of {predicted_class} that would support this diagnosis.

7. **Lists key differential diagnoses** to consider.

8. **Concludes with disclaimer**: This is an AI research output requiring verification by a qualified radiologist and clinical correlation.
{uncertainty_suffix}
Write as a cohesive professional paragraph:
"""
        return prompt

    def _build_advanced_prompt(
        self,
        predicted_class: str,
        confidence: float,
        tumor_metrics: Optional[Dict[str, Any]] = None,
        motion_detected: bool = False,
        noise_detected: bool = False,
        runner_up: Optional[Tuple[str, float]] = None,
    ) -> str:
        """
        Dispatcher that calls the appropriate prompt builder based on PROMPT_VERSION.

        Args:
            predicted_class: Tumor type
            confidence: Model confidence (0-1)
            tumor_metrics: Dict with volume_mm3, dimensions_mm, tumor_percentage, etc.
            motion_detected: Whether motion artifact was detected
            noise_detected: Whether noise was detected
            runner_up: Optional (class, confidence) for second-best prediction
        """
        if PROMPT_VERSION == "v1":
            return self._build_advanced_prompt_v1(
                predicted_class=predicted_class,
                confidence=confidence,
                tumor_metrics=tumor_metrics,
                motion_detected=motion_detected,
                noise_detected=noise_detected,
            )
        else:  # v2_facts_grounded or any other value defaults to v2
            return self._build_advanced_prompt_v2_facts_grounded(
                predicted_class=predicted_class,
                confidence=confidence,
                tumor_metrics=tumor_metrics,
                motion_detected=motion_detected,
                noise_detected=noise_detected,
                runner_up=runner_up,
            )

    def _build_fallback_prompt(
        self,
        predicted_class: str,
        confidence: float,
        tumor_metrics: Optional[Dict[str, Any]] = None,
        motion_detected: bool = False,
        noise_detected: bool = False
    ) -> str:
        """Build simpler prompt for FLAN-T5 fallback with WHO 2021 classification."""
        pred_lower = predicted_class.lower().replace(" ", "").replace("_", "")
        if pred_lower in ["notumor", "no_tumor", "normal"]:
            pred_lower = "notumor"

        knowledge = TUMOR_KNOWLEDGE.get(pred_lower, TUMOR_KNOWLEDGE["glioma"])
        tumor_metrics = tumor_metrics or {}
        volume_mm3 = tumor_metrics.get('volume_mm3', 0)

        quality_text = "Image quality adequate." if not (motion_detected or noise_detected) else "Image quality suboptimal."

        # Get WHO 2021 specific info if available
        who_grading = knowledge.get('who_grades', 'N/A')

        prompt = f"""You are a neuroradiologist explaining an AI brain tumor classification result using WHO 2021 CNS tumor classification.

Tumor type: {knowledge['full_name']}
WHO 2021 Grading: {who_grading}
Confidence: {confidence:.1%}
Volume: {volume_mm3/1000:.2f} cm³
Location: {knowledge['location']}
{quality_text}

Write a 6-8 sentence medical explanation covering:
1. The AI prediction using WHO 2021 nomenclature (use Arabic numerals for grades, not Roman numerals)
2. Typical imaging features of {predicted_class}
3. Main differential diagnoses: {', '.join(knowledge['differentials'][:2])}
4. Note that molecular testing is required for complete WHO 2021 classification
5. Disclaimer that this is AI research output requiring clinical correlation

Explanation:"""

        return prompt

    def _build_json_prompt(
        self,
        predicted_class: str,
        confidence: float,
        tumor_metrics: Optional[Dict[str, Any]] = None,
        motion_detected: bool = False,
        noise_detected: bool = False,
        runner_up: Optional[Tuple[str, float]] = None,
    ) -> str:
        """
        Build a prompt that forces the model to output valid JSON.

        Args:
            predicted_class: Tumor type
            confidence: Model confidence (0-1)
            tumor_metrics: Dict with volume_mm3, dimensions_mm, tumor_percentage, etc.
            motion_detected: Whether motion artifact was detected
            noise_detected: Whether noise was detected
            runner_up: Optional (class, confidence) for second-best prediction

        Returns:
            Prompt string that instructs the model to output JSON
        """
        # Import here to avoid circular imports
        from src.case_facts import CaseFacts
        from src.explanation_context import build_explanation_context

        # Normalize class name
        pred_lower = predicted_class.lower().replace(" ", "").replace("_", "")
        if pred_lower in ["notumor", "no_tumor", "normal"]:
            pred_lower = "notumor"

        # Get tumor knowledge
        knowledge = TUMOR_KNOWLEDGE.get(pred_lower, TUMOR_KNOWLEDGE["glioma"])

        # Parse tumor metrics
        tumor_metrics = tumor_metrics or {}
        volume_mm3 = tumor_metrics.get('volume_mm3', 0)
        dimensions_mm = tumor_metrics.get('dimensions_mm', (0, 0, 0))
        tumor_percentage = tumor_metrics.get('tumor_percentage', 0)
        volume_efficiency = tumor_metrics.get('volume_efficiency', 0.0)
        z_extent = tumor_metrics.get('z_extent', 0)
        z_bounds = tumor_metrics.get('z_bounds')

        # Build CaseFacts for context
        facts = CaseFacts(
            predicted_class=predicted_class,
            confidence=confidence,
            area_px=tumor_metrics.get('area_px', 0),
            area_ratio=tumor_metrics.get('area_ratio', 0.0),
            centroid_2d=tumor_metrics.get('centroid_2d'),
            voxel_count=tumor_metrics.get('voxel_count', 0),
            z_extent=z_extent,
            z_bounds=z_bounds,
            volume_efficiency=volume_efficiency,
            dimensions_mm=dimensions_mm if any(d > 0 for d in dimensions_mm) else None,
            volume_mm3=volume_mm3,
            tumor_percentage=tumor_percentage,
            motion_detected=motion_detected,
            noise_detected=noise_detected,
        )

        # Build facts context
        facts_context = build_explanation_context(facts, runner_up=runner_up)

        # Build interpretations for volume efficiency and z-extent
        volume_eff_interpretation = self._interpret_volume_efficiency(volume_efficiency)
        z_extent_interpretation = self._interpret_z_extent(z_extent, z_bounds)

        # Get uncertainty language for low confidence or notumor
        low_confidence_flag = confidence < 0.6
        is_notumor = pred_lower == "notumor"
        uncertainty_prefix, uncertainty_suffix = self._get_uncertainty_language(
            predicted_class, confidence, low_confidence_flag
        )

        # Confidence level
        if confidence >= 0.90:
            conf_level = "high"
        elif confidence >= 0.75:
            conf_level = "moderate-to-high"
        elif confidence >= 0.60:
            conf_level = "moderate"
        else:
            conf_level = "low"

        # Build differentials list
        differentials = knowledge.get("differentials", [])[:3]

        # Build caution instruction for low confidence or notumor
        caution_instruction = ""
        if low_confidence_flag:
            caution_instruction = """
CAUTION: This is a LOW CONFIDENCE prediction. The JSON output MUST:
- Include "LOW CONFIDENCE" in the summary
- Emphasize uncertainty in confidence_concerns
- Recommend additional imaging in suggested_next_steps
"""
        elif is_notumor:
            caution_instruction = """
NOTE: No tumor was detected. The JSON output MUST:
- Clearly state this does NOT exclude pathology in the summary
- Include caveat about small lesions and detection limits in confidence_concerns
- Recommend clinical correlation in suggested_next_steps
"""

        prompt = f"""You are a medical AI assistant. Output ONLY valid JSON with no additional text.
{caution_instruction}
## PROVIDED FACTS
{facts_context}

## 3D SHAPE ANALYSIS
- Volume Efficiency: {volume_eff_interpretation}
- Z-Extent (Depth): {z_extent_interpretation}

## TUMOR REFERENCE
Type: {knowledge['full_name']}
WHO 2021 Grading: {knowledge.get('who_grades', 'N/A')}
Location: {knowledge['location']}

## TASK
Generate a JSON object with EXACTLY these keys (no extra keys, no missing keys):

{{
  "summary": "2-3 sentence overview of the AI finding{' - MUST mention LOW CONFIDENCE and uncertainty' if low_confidence_flag else ''}{' - MUST note no tumor detected does NOT exclude pathology' if is_notumor else ''}",
  "model_prediction": {{
    "predicted_class": "{predicted_class}",
    "confidence": {confidence},
    "confidence_level": "{conf_level}",
    "runner_up": {f'{{"class": "{runner_up[0]}", "confidence": {runner_up[1]}}}' if runner_up else 'null'},
    "who_2021_classification": "{knowledge['full_name']}"
  }},
  "quantitative_findings": {{
    "2d_metrics": {{
      "area_px": {facts.area_px if facts.area_px > 0 else 'null'},
      "tumor_percentage": {f'{tumor_percentage:.2f}' if tumor_percentage > 0 else 'null'},
      "centroid": {f'[{facts.centroid_2d[0]:.1f}, {facts.centroid_2d[1]:.1f}]' if facts.centroid_2d else 'null'}
    }},
    "3d_metrics": {{
      "voxel_count": {facts.voxel_count if facts.voxel_count > 0 else 'null'},
      "z_extent_slices": {facts.z_extent if facts.z_extent > 0 else 'null'},
      "volume_efficiency": {f'{volume_efficiency:.2f}' if volume_efficiency > 0 else 'null'},
      "volume_mm3": {f'{volume_mm3:.1f}' if volume_mm3 > 0 else 'null'},
      "volume_cm3": {f'{volume_mm3/1000:.2f}' if volume_mm3 > 0 else 'null'},
      "dimensions_mm": {f'[{dimensions_mm[0]:.1f}, {dimensions_mm[1]:.1f}, {dimensions_mm[2]:.1f}]' if any(d > 0 for d in dimensions_mm) else 'null'}
    }},
    "shape_analysis": {{
      "volume_efficiency_interpretation": "{volume_eff_interpretation}",
      "z_extent_interpretation": "{z_extent_interpretation}"
    }}
  }},
  "image_quality": {{
    "motion_detected": {str(motion_detected).lower()},
    "noise_detected": {str(noise_detected).lower()},
    "quality_assessment": "description of image quality impact on findings"
  }},
  "uncertainty_and_limits": {{
    "confidence_concerns": "{'LOW CONFIDENCE - model uncertain, clinical correlation essential' if low_confidence_flag else 'No tumor detected does NOT exclude pathology' if is_notumor else 'describe any uncertainty based on confidence level'}",
    "limitations": ["AI research tool only", "requires radiologist verification", "molecular testing needed for WHO 2021"],
    "differential_diagnoses": {json.dumps(differentials)}
  }},
  "suggested_next_steps": [
    "Correlation with clinical history recommended",
    "Radiologist review required for clinical use",
    {"'Additional imaging recommended due to low confidence'," if low_confidence_flag else ""}{"'Clinical correlation essential - negative AI result does not exclude pathology'," if is_notumor else ""}
    "Consider molecular testing for complete WHO 2021 classification"
  ]
}}

IMPORTANT:
1. Output ONLY the JSON object, no markdown code blocks, no explanation before or after
2. All string values must be properly quoted
3. Use null (not "null" or "unknown") for missing numeric values
4. This is for informational purposes only, NOT clinical diagnosis
{uncertainty_suffix}
JSON output:"""

        return prompt

    def _parse_json_output(self, raw_output: str) -> Tuple[Optional[Dict[str, Any]], bool]:
        """
        Parse and validate JSON output from the model.

        Args:
            raw_output: Raw text output from the model

        Returns:
            Tuple of (parsed_json_or_none, success_bool)
        """
        # Try to extract JSON from the output
        text = raw_output.strip()

        # Remove markdown code blocks if present
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        # Try to find JSON object boundaries
        start_idx = text.find("{")
        end_idx = text.rfind("}")

        if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
            return None, False

        json_str = text[start_idx:end_idx + 1]

        try:
            parsed = json.loads(json_str)

            # Validate required keys
            missing_keys = [k for k in JSON_OUTPUT_REQUIRED_KEYS if k not in parsed]
            if missing_keys:
                print(f"[MedicalLLMExplainer] JSON missing required keys: {missing_keys}")
                return None, False

            return parsed, True

        except json.JSONDecodeError as e:
            print(f"[MedicalLLMExplainer] JSON parse error: {e}")
            return None, False

    def _json_to_text_fallback(self, parsed_json: Dict[str, Any]) -> str:
        """
        Convert parsed JSON to text format as fallback.

        Args:
            parsed_json: Successfully parsed JSON dict

        Returns:
            Text explanation derived from JSON
        """
        parts = []

        # Summary
        if "summary" in parsed_json:
            parts.append(parsed_json["summary"])

        # Model prediction
        pred = parsed_json.get("model_prediction", {})
        if pred:
            pred_class = pred.get("predicted_class", "unknown")
            conf = pred.get("confidence", 0)
            who_class = pred.get("who_2021_classification", "")
            parts.append(f"The AI model classified this as {pred_class} with {conf:.1%} confidence ({who_class}).")

        # Quantitative findings
        quant = parsed_json.get("quantitative_findings", {})
        metrics_3d = quant.get("3d_metrics", {})
        if metrics_3d.get("volume_cm3"):
            parts.append(f"Volumetric analysis shows approximately {metrics_3d['volume_cm3']} cm³.")

        # Image quality
        quality = parsed_json.get("image_quality", {})
        if quality.get("quality_assessment"):
            parts.append(quality["quality_assessment"])

        # Uncertainty
        uncertainty = parsed_json.get("uncertainty_and_limits", {})
        if uncertainty.get("confidence_concerns"):
            parts.append(uncertainty["confidence_concerns"])

        # Disclaimer
        parts.append("\n\n**Important Disclaimer**: This analysis is generated by an AI research system and must not be used as a standalone clinical diagnosis. Findings require verification by a qualified radiologist and correlation with clinical history.")

        return " ".join(parts)

    def generate_explanation(
        self,
        predicted_class: str,
        confidence: float,
        tumor_metrics: Optional[Dict[str, Any]] = None,
        tumor_percentage: float = 0.0,
        gradcam_regions: Optional[Dict] = None,
        motion_detected: bool = False,
        noise_detected: bool = False,
        output_dir: Optional[str] = None,
        runner_up: Optional[Tuple[str, float]] = None,
        output_format: str = "text"
    ) -> str:
        """
        Generate a comprehensive medical explanation for the prediction.

        Args:
            predicted_class: Tumor type (glioma, meningioma, pituitary, notumor)
            confidence: Model confidence (0-1)
            tumor_metrics: Dict with 3D volume metrics:
                - volume_mm3: Estimated tumor volume in mm³
                - dimensions_mm: (A, B, C) tumor dimensions in mm
                - tumor_percentage: Percentage of image showing tumor
            tumor_percentage: (deprecated) Use tumor_metrics instead
            gradcam_regions: Optional attention region information
            motion_detected: Whether motion artifact was detected
            noise_detected: Whether noise was detected
            output_dir: Optional directory to save debug info (when DEBUG_EXPLAIN=true)
            runner_up: Optional (class, confidence) tuple for second-best prediction
            output_format: "text" (default) or "json" for structured JSON output

        Returns:
            Medical explanation string (text) or JSON string (if output_format="json")
        """
        # Validate output_format
        if output_format not in ("text", "json"):
            raise ValueError(f"output_format must be 'text' or 'json', got: {output_format}")

        # Handle backward compatibility
        if tumor_metrics is None:
            tumor_metrics = {'tumor_percentage': tumor_percentage}
        elif 'tumor_percentage' not in tumor_metrics:
            tumor_metrics['tumor_percentage'] = tumor_percentage

        # Capture inputs for debug logging
        inputs_dict = {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "tumor_metrics": tumor_metrics,
            "motion_detected": motion_detected,
            "noise_detected": noise_detected,
            "output_format": output_format,
        }

        # Track JSON parsing status for debug
        json_parse_failed = False

        # Load model if needed
        tokenizer, model = self._load_model()

        # Build appropriate prompt based on output_format
        if output_format == "json":
            prompt = self._build_json_prompt(
                predicted_class, confidence, tumor_metrics,
                motion_detected, noise_detected, runner_up
            )
        elif self._is_fallback:
            prompt = self._build_fallback_prompt(
                predicted_class, confidence, tumor_metrics,
                motion_detected, noise_detected
            )
        else:
            prompt = self._build_advanced_prompt(
                predicted_class, confidence, tumor_metrics,
                motion_detected, noise_detected, runner_up
            )

        # Tokenize
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048 if not self._is_fallback else 512
        )

        # Move to device
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        # Generate - use lower temperature for JSON output
        with torch.no_grad():
            if self._model_type == "causal":
                gen_kwargs = {
                    "max_new_tokens": self.max_new_tokens,
                    "do_sample": True,
                    "temperature": 0.3 if output_format == "json" else 0.7,
                    "top_p": 0.9,
                    "repetition_penalty": 1.15,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
                }
                outputs = model.generate(**inputs, **gen_kwargs)
                # Decode only new tokens
                generated_text = tokenizer.decode(
                    outputs[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                )
            else:
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    num_beams=4,
                    early_stopping=True
                )
                generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Capture raw output for debug
        raw_output = generated_text

        # Process output based on format
        if output_format == "json":
            parsed_json, success = self._parse_json_output(generated_text)

            if success and parsed_json:
                # Return formatted JSON string
                explanation = json.dumps(parsed_json, indent=2)
            else:
                # JSON parsing failed - fall back to text
                json_parse_failed = True
                print("[MedicalLLMExplainer] JSON parsing failed, falling back to text output")

                # Try to extract any useful text from the output
                explanation = generated_text.strip()

                # If we got partial JSON, try to convert it to readable text
                if parsed_json:
                    explanation = self._json_to_text_fallback(parsed_json)

                # Ensure disclaimer is present
                if "research" not in explanation.lower() and "clinical correlation" not in explanation.lower():
                    explanation += "\n\n**Important Disclaimer**: This analysis is generated by an AI research system and must not be used as a standalone clinical diagnosis."
        else:
            # Text format - clean up the output
            explanation = generated_text.strip()

            # Ensure disclaimer is present
            if "research" not in explanation.lower() and "clinical correlation" not in explanation.lower():
                explanation += "\n\n**Important Disclaimer**: This analysis is generated by an AI research system and must not be used as a standalone clinical diagnosis. Findings require verification by a qualified radiologist and correlation with clinical history, physical examination, and additional diagnostic studies as appropriate."

        # Save debug info if DEBUG_EXPLAIN is enabled and output_dir is provided
        if DEBUG_EXPLAIN and output_dir:
            debug_extra = {
                "output_format": output_format,
                "json_parse_failed": json_parse_failed,
            }
            _save_explanation_debug(
                output_dir=output_dir,
                model_id=self._actual_model_id or self.model_id,
                is_fallback=self._is_fallback,
                prompt=prompt,
                inputs_dict={**inputs_dict, **debug_extra},
                raw_output=raw_output,
                final_output=explanation
            )

        return explanation

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            "model_id": self.model_id,
            "actual_model": self._actual_model_id or self.model_id,
            "is_fallback": self._is_fallback,
            "model_type": self._model_type,
            "device": self.device,
            "use_4bit": self.use_4bit and not self._is_fallback,
            "is_loaded": self._model is not None,
            "available_models": list(self.AVAILABLE_MODELS.keys())
        }


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def get_explainer(
    model_id: Optional[str] = None,
    use_4bit: bool = True,
    device: str = "auto",
    force_reload: bool = False
) -> MedicalLLMExplainer:
    """
    Get or create a cached MedicalLLMExplainer instance.

    Args:
        model_id: HuggingFace model ID (default: OpenBioLLM-8B)
        use_4bit: Enable 4-bit quantization
        device: 'auto', 'cuda', or 'cpu'
        force_reload: Force creating a new instance

    Returns:
        MedicalLLMExplainer instance
    """
    global _explainer_instance

    if _explainer_instance is None or force_reload:
        _explainer_instance = MedicalLLMExplainer(
            model_id=model_id,
            use_4bit=use_4bit,
            device=device
        )

    return _explainer_instance


def generate_medical_explanation(
    predicted_class: str,
    confidence: float,
    tumor_metrics: Optional[Dict[str, Any]] = None,
    tumor_percentage: float = 0.0,
    gradcam_regions: Optional[Dict] = None,
    motion_detected: bool = False,
    noise_detected: bool = False,
    model_id: Optional[str] = None,
    use_4bit: bool = True,
    output_dir: Optional[str] = None,
    runner_up: Optional[Tuple[str, float]] = None,
    output_format: str = "text"
) -> str:
    """
    Convenience function to generate a medical explanation.

    This is the main entry point for external code.

    Args:
        predicted_class: Tumor type (glioma, meningioma, pituitary, notumor)
        confidence: Model confidence (0-1)
        tumor_metrics: Dict with 3D metrics (volume_mm3, dimensions_mm, etc.)
        tumor_percentage: Percentage of image showing tumor
        gradcam_regions: Optional attention region information
        motion_detected: Whether motion artifact was detected
        noise_detected: Whether noise was detected
        model_id: Optional model ID override
        use_4bit: Enable 4-bit quantization
        output_dir: Optional directory to save debug info (when DEBUG_EXPLAIN=true)
        runner_up: Optional (class, confidence) tuple for second-best prediction
        output_format: "text" (default) or "json" for structured JSON output

    Returns:
        Medical explanation string (text) or JSON string (if output_format="json")
    """
    explainer = get_explainer(model_id=model_id, use_4bit=use_4bit)
    return explainer.generate_explanation(
        predicted_class=predicted_class,
        confidence=confidence,
        tumor_metrics=tumor_metrics,
        tumor_percentage=tumor_percentage,
        gradcam_regions=gradcam_regions,
        motion_detected=motion_detected,
        noise_detected=noise_detected,
        output_dir=output_dir,
        runner_up=runner_up,
        output_format=output_format
    )


# ============================================================================
# EXAMPLE USAGE AND TESTING
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("Advanced Medical LLM Explainer - Test Suite")
    print("=" * 80)

    # Test cases with 3D metrics
    test_cases = [
        {
            "tumor_type": "glioma",
            "confidence": 0.92,
            "tumor_metrics": {
                "volume_mm3": 25000,
                "dimensions_mm": (42, 35, 38),
                "tumor_percentage": 4.2
            },
            "motion": False,
            "noise": False
        },
        {
            "tumor_type": "meningioma",
            "confidence": 0.88,
            "tumor_metrics": {
                "volume_mm3": 12000,
                "dimensions_mm": (28, 25, 22),
                "tumor_percentage": 2.8
            },
            "motion": False,
            "noise": False
        },
        {
            "tumor_type": "pituitary",
            "confidence": 0.76,
            "tumor_metrics": {
                "volume_mm3": 450,
                "dimensions_mm": (8, 7, 6),
                "tumor_percentage": 0.8
            },
            "motion": True,
            "noise": False
        },
        {
            "tumor_type": "notumor",
            "confidence": 0.95,
            "tumor_metrics": {
                "volume_mm3": 0,
                "dimensions_mm": (0, 0, 0),
                "tumor_percentage": 0.0
            },
            "motion": False,
            "noise": False
        },
    ]

    explainer = MedicalLLMExplainer(verbose=True)

    for case in test_cases:
        print(f"\n{'='*80}")
        print(f"Test Case: {case['tumor_type'].upper()}")
        print(f"Confidence: {case['confidence']:.1%}")
        print(f"Volume: {case['tumor_metrics']['volume_mm3']/1000:.2f} cm³")
        print("=" * 80)

        explanation = explainer.generate_explanation(
            predicted_class=case["tumor_type"],
            confidence=case["confidence"],
            tumor_metrics=case["tumor_metrics"],
            motion_detected=case["motion"],
            noise_detected=case["noise"]
        )

        print(f"\nExplanation:\n{explanation}")
        print()

    # Print model info
    print("\n" + "=" * 80)
    print("Model Information:")
    print("=" * 80)
    info = explainer.get_model_info()
    for key, value in info.items():
        print(f"  {key}: {value}")
