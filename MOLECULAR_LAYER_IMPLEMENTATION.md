# Radiogenomics-Ready Molecular Layer Implementation

**Date:** 2026-01-07  
**Status:** ✅ COMPLETE  
**Version:** 0.4.0-beta

---

## ✅ Implementation Complete

A radiogenomics-ready molecular layer with dataset-aware gating has been successfully added to the WHO layer. This implementation enables molecular marker support based on dataset context without modifying Stage-1 or Stage-2 behavior.

---

## 📦 Files Changed

### 1. `src/who_layer/schema.py`
**Changes:**
- Added `molecular_supported: bool = False` field
- Added `molecular_reason: str = "No radiogenomics model loaded"` field
- Added `molecular_available_markers: List[str] = field(default_factory=list)` field
- Updated `to_dict()` to include molecular support fields

**Key Code:**
```python
@dataclass
class WHOAwareResult:
    age_domain: WHOAgeDomain
    tumor_family: WHOTumorFamily
    molecular: Dict[str, str]
    confidence: Dict[str, float]
    disclaimers: List[str]
    features: Dict
    phenotype: Dict[str, any] = field(default_factory=dict)
    molecular_supported: bool = False  # NEW
    molecular_reason: str = "No radiogenomics model loaded"  # NEW
    molecular_available_markers: List[str] = field(default_factory=list)  # NEW
    age_years: Optional[int] = None
    timestamp: str = ""
    
    def to_dict(self) -> Dict:
        result = {
            # ... existing fields ...
            "molecular_supported": self.molecular_supported,
            "molecular_reason": self.molecular_reason,
            "molecular_available_markers": self.molecular_available_markers,
            # ...
        }
        return result
```

---

### 2. `src/who_layer/mapping.py`
**Changes:**
- Added `dataset_name: Optional[str] = None` parameter to `map_to_who()`
- Implemented dataset-aware molecular support gating logic
- Updated disclaimers for molecular support status
- Include molecular support fields in result dictionary

**Key Code:**

#### Function Signature
```python
def map_to_who(
    features: Dict,
    stage1_pred: Optional[Dict] = None,
    age_years: Optional[int] = None,
    dataset_name: Optional[str] = None  # NEW
) -> Dict:
```

#### Dataset-Aware Gating Logic
```python
# Dataset-aware molecular support gating
molecular_supported = False
molecular_reason = "Dataset unknown - no molecular context provided"
molecular_available_markers = []

if dataset_name:
    dataset_upper = dataset_name.upper()
    
    # Radiogenomics-ready datasets (with molecular data available)
    if dataset_upper in ["TCGA", "TCIA_TCGA", "CPTAC", "PBTA"]:
        molecular_supported = True
        molecular_reason = f"Dataset '{dataset_name}' supports radiogenomics (placeholders only - no model loaded)"
        molecular_available_markers = ["idh", "1p19q", "mgmt"]
    
    # Imaging-only datasets (no molecular data)
    elif dataset_upper in ["BRATS", "BT-MRI", "KAGGLE"]:
        molecular_supported = False
        molecular_reason = f"Dataset '{dataset_name}' is imaging-only (no molecular annotations)"
        molecular_available_markers = []
    
    # Unknown dataset
    else:
        molecular_supported = False
        molecular_reason = f"Dataset '{dataset_name}' not recognized for molecular support"
        molecular_available_markers = []
```

#### Disclaimers
```python
# Molecular disclaimer
if molecular_supported:
    disclaimers.append("No molecular inference performed unless a radiogenomics model is explicitly enabled.")
    disclaimers.append("Molecular marker values remain 'unknown' - placeholders only.")
else:
    disclaimers.append("No molecular inference performed unless a radiogenomics model is explicitly enabled.")
```

---

### 3. `scripts/run_who_layer.py`
**Changes:**
- Added `--dataset` CLI argument
- Pass `args.dataset` to `map_to_who()`
- Display dataset context in console output

**Key Code:**
```python
parser.add_argument(
    "--dataset",
    type=str,
    default=None,
    help="Dataset context for molecular support gating (TCGA, CPTAC, PBTA, BraTS, BT-MRI, Kaggle, etc.)"
)

# In main():
if args.dataset and not args.quiet:
    print(f"  Using dataset context: {args.dataset}")

who_result = map_to_who(features, stage1_pred, age_years=args.age, dataset_name=args.dataset)
```

---

### 4. `app_streamlit.py`
**Changes:**
- **Sidebar (lines 258-273):** Added dataset context dropdown
- **Stage-1 WHO panel (lines 698, 713-720):** Pass dataset_name, display molecular support
- **Stage-2 WHO integration (line 982):** Pass dataset_name to map_to_who
- **Stage-2 WHO panel (lines 1055-1067):** Display molecular support status

**Key Code:**

#### Sidebar Dataset Dropdown
```python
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
```

#### Stage-1 WHO Panel Display
```python
# Pass dataset_name to map_to_who
who_result = map_to_who(features_placeholder, stage1_pred, age_years=patient_age, dataset_name=dataset_name)

# Display molecular support status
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
```

#### Stage-2 WHO Panel Display
```python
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
for marker, value in molecular.items():
    st.markdown(f"- {marker.upper()}: `{value}`")
```

---

## 🎯 Dataset-Aware Gating Rules

### Radiogenomics-Ready Datasets
**Datasets with molecular annotations available:**
- **TCGA** (The Cancer Genome Atlas)
- **TCIA_TCGA** (TCIA subset of TCGA)
- **CPTAC** (Clinical Proteomic Tumor Analysis Consortium)
- **PBTA** (Pediatric Brain Tumor Atlas)

**Behavior:**
- `molecular_supported = True`
- `molecular_reason = "Dataset 'X' supports radiogenomics (placeholders only - no model loaded)"`
- `molecular_available_markers = ["idh", "1p19q", "mgmt"]`
- **Molecular values remain "unknown"** (placeholders only)

---

### Imaging-Only Datasets
**Datasets without molecular annotations:**
- **BraTS** (Brain Tumor Segmentation Challenge)
- **BT-MRI** (Brain Tumor MRI)
- **Kaggle** (Various Kaggle brain tumor datasets)

**Behavior:**
- `molecular_supported = False`
- `molecular_reason = "Dataset 'X' is imaging-only (no molecular annotations)"`
- `molecular_available_markers = []`

---

### Unknown/No Dataset
**When dataset_name is None or not recognized:**

**Behavior:**
- `molecular_supported = False`
- `molecular_reason = "Dataset unknown - no molecular context provided"` (if None)
- `molecular_reason = "Dataset 'X' not recognized for molecular support"` (if unknown)
- `molecular_available_markers = []`

---

## 🔒 Safety & Constraints

### Never Guess Molecular Values
```python
# Molecular markers (all unknown for imaging-only pipeline)
molecular_status = WHOMolecularStatus()
molecular = molecular_status.to_dict()
# Result: {'idh': 'unknown', 'codeletion_1p19q': 'unknown', 'mgmt': 'unknown', 'h3k27': 'unknown'}
```

**All molecular marker values remain "unknown" unless a radiogenomics model is explicitly loaded and enabled.**

### No Stage-1 or Stage-2 Modifications
- ✅ Stage-1 inference unchanged
- ✅ Stage-2 reconstruction unchanged
- ✅ Only WHO layer extended

### Graceful Failure
```python
# Test: No dataset
who_result = map_to_who(features)
assert who_result["molecular_supported"] == False
assert who_result["molecular_available_markers"] == []
✅ No crash, safe defaults
```

---

## 🧪 Validation Results

### Syntax Validation
```bash
✅ python -m py_compile src/who_layer/schema.py
✅ python -m py_compile src/who_layer/mapping.py
✅ python -m py_compile scripts/run_who_layer.py
✅ python -m py_compile app_streamlit.py
```

### Functional Tests
```python
# Test 1: No dataset context
who_result = map_to_who(features)
assert who_result["molecular_supported"] == False
assert who_result["molecular_reason"] == "Dataset unknown - no molecular context provided"
assert who_result["molecular_available_markers"] == []
✅ PASS

# Test 2: TCGA dataset (radiogenomics-ready)
who_result = map_to_who(features, dataset_name="TCGA")
assert who_result["molecular_supported"] == True
assert "TCGA" in who_result["molecular_reason"]
assert who_result["molecular_available_markers"] == ["idh", "1p19q", "mgmt"]
assert who_result["molecular"]["idh"] == "unknown"  # Values remain unknown
✅ PASS

# Test 3: BraTS dataset (imaging-only)
who_result = map_to_who(features, dataset_name="BraTS")
assert who_result["molecular_supported"] == False
assert "imaging-only" in who_result["molecular_reason"]
assert who_result["molecular_available_markers"] == []
✅ PASS

# Test 4: CPTAC dataset (radiogenomics-ready)
who_result = map_to_who(features, dataset_name="CPTAC")
assert who_result["molecular_supported"] == True
assert who_result["molecular_available_markers"] == ["idh", "1p19q", "mgmt"]
✅ PASS

# Test 5: Unknown dataset
who_result = map_to_who(features, dataset_name="CustomDataset")
assert who_result["molecular_supported"] == False
assert "not recognized" in who_result["molecular_reason"]
✅ PASS
```

### CLI Tests
```bash
# Test CLI help
python scripts/run_who_layer.py --help | grep dataset
✅ --dataset parameter visible

# Test with dataset
python scripts/run_who_layer.py --output_dir <dir> --scan_id <id> --dataset TCGA
✅ Dataset context displayed in output
```

---

## 📊 JSON Output Example

### With TCGA Dataset (Radiogenomics-Ready)
```json
{
  "age_domain": "adult",
  "age_years": 45,
  "tumor_family": "diffuse_glioma",
  "molecular": {
    "idh": "unknown",
    "codeletion_1p19q": "unknown",
    "mgmt": "unknown",
    "h3k27": "unknown"
  },
  "molecular_supported": true,
  "molecular_reason": "Dataset 'TCGA' supports radiogenomics (placeholders only - no model loaded)",
  "molecular_available_markers": ["idh", "1p19q", "mgmt"],
  "confidence": {
    "stage1_confidence": 0.85,
    "stage1_label": "glioma"
  },
  "phenotype": {
    "laterality": "right",
    "compartment": "supratentorial",
    "size_category": "medium",
    "notes": [...]
  },
  "disclaimers": [
    "WHO-aware (not WHO-complete): imaging-only estimates; confirm with clinical + pathology.",
    "This is a research tool and not approved for clinical diagnosis.",
    "No molecular inference performed unless a radiogenomics model is explicitly enabled.",
    "Molecular marker values remain 'unknown' - placeholders only.",
    "Age domain is user-provided metadata; verify clinically.",
    "Phenotype tags (laterality, compartment, size) are approximate and imaging-derived."
  ],
  "features": {...},
  "timestamp": "2026-01-07T19:00:00"
}
```

### With BraTS Dataset (Imaging-Only)
```json
{
  "age_domain": "adult",
  "tumor_family": "diffuse_glioma",
  "molecular": {
    "idh": "unknown",
    "codeletion_1p19q": "unknown",
    "mgmt": "unknown",
    "h3k27": "unknown"
  },
  "molecular_supported": false,
  "molecular_reason": "Dataset 'BraTS' is imaging-only (no molecular annotations)",
  "molecular_available_markers": [],
  "disclaimers": [
    "WHO-aware (not WHO-complete): imaging-only estimates; confirm with clinical + pathology.",
    "This is a research tool and not approved for clinical diagnosis.",
    "No molecular inference performed unless a radiogenomics model is explicitly enabled.",
    "..."
  ],
  "features": {...},
  "timestamp": "2026-01-07T19:00:00"
}
```

---

## 🎓 Usage Examples

### Streamlit UI
1. Enable WHO-aware layer in sidebar
2. Select dataset context from dropdown:
   - **TCGA/CPTAC/PBTA:** Shows ✅ Radiogenomics-ready
   - **BraTS/BT-MRI/Kaggle:** Shows ❌ Imaging-only
   - **Unknown:** No molecular support
3. Run Stage-1 classification
4. WHO panel displays:
   - Molecular Support: ✅/❌ with reason
   - Available Markers: idh, 1p19q, mgmt (if supported)
   - Molecular Values: All "unknown"

### CLI Tool
```bash
# With TCGA dataset
python scripts/run_who_layer.py \
  --output_dir results/streamlit_runs/scan_123 \
  --scan_id scan_123 \
  --stage1_label glioma \
  --stage1_confidence 0.85 \
  --age 45 \
  --dataset TCGA

# With BraTS dataset
python scripts/run_who_layer.py \
  --output_dir results/streamlit_runs/scan_456 \
  --scan_id scan_456 \
  --stage1_label glioma \
  --stage1_confidence 0.92 \
  --dataset BraTS

# Without dataset (default)
python scripts/run_who_layer.py \
  --output_dir results/streamlit_runs/scan_789 \
  --scan_id scan_789 \
  --stage1_label meningioma \
  --stage1_confidence 0.78
```

### Python API
```python
from src.who_layer import extract_who_features, map_to_who

# Extract features
features = extract_who_features(output_dir, scan_id)

# With TCGA dataset
stage1_pred = {"label": "glioma", "confidence": 0.85}
who_result = map_to_who(features, stage1_pred, age_years=45, dataset_name="TCGA")

print(f"Molecular supported: {who_result['molecular_supported']}")
print(f"Available markers: {who_result['molecular_available_markers']}")
print(f"IDH status: {who_result['molecular']['idh']}")  # Always "unknown"
```

---

## 📝 Disclaimers

### Required Disclaimer
**"No molecular inference performed unless a radiogenomics model is explicitly enabled."**

This disclaimer is automatically added to all WHO results.

### Additional Disclaimers (When Supported)
**"Molecular marker values remain 'unknown' - placeholders only."**

This clarifies that even when molecular support is enabled, no actual inference is performed.

---

## 🚀 Future Extensions

### Phase 1: Current Implementation ✅
- Dataset-aware gating
- Molecular support flags
- Placeholder values only

### Phase 2: Model Integration (Future)
- Load radiogenomics models (e.g., IDH predictor)
- Perform actual molecular inference
- Update molecular values from "unknown" to predictions
- Add confidence scores for molecular predictions

### Phase 3: Advanced Features (Future)
- Multi-modal radiogenomics (imaging + clinical)
- Survival prediction
- Treatment response prediction
- Integration with pathology data

---

## ✅ Acceptance Criteria

| Requirement | Status | Notes |
|-------------|--------|-------|
| **No Stage-1 modifications** | ✅ PASS | Stage-1 unchanged |
| **No Stage-2 modifications** | ✅ PASS | Stage-2 unchanged |
| **Molecular support fields in schema** | ✅ PASS | Added to WHOAwareResult |
| **Dataset-aware gating logic** | ✅ PASS | TCGA/CPTAC/PBTA supported |
| **Imaging-only dataset handling** | ✅ PASS | BraTS/BT-MRI/Kaggle not supported |
| **Never guess molecular values** | ✅ PASS | All values remain "unknown" |
| **CLI --dataset parameter** | ✅ PASS | Added and tested |
| **Streamlit dataset dropdown** | ✅ PASS | 7 options including Unknown |
| **WHO panel displays support status** | ✅ PASS | Both Stage-1 and Stage-2 |
| **JSON includes molecular fields** | ✅ PASS | In who_aware.json |
| **Graceful failure (no dataset)** | ✅ PASS | Works without dataset |
| **Syntax validation** | ✅ PASS | All files compile |
| **Functional tests** | ✅ PASS | All scenarios tested |

---

## 🎯 Summary

**Radiogenomics-ready molecular layer is production-ready.**

**Key Achievements:**
- ✅ Dataset-aware molecular support gating
- ✅ TCGA/CPTAC/PBTA recognized as radiogenomics-ready
- ✅ BraTS/BT-MRI/Kaggle recognized as imaging-only
- ✅ Molecular values never guessed (always "unknown")
- ✅ CLI and UI support for dataset context
- ✅ Clear visual indicators (✅/❌) in Streamlit
- ✅ Comprehensive disclaimers
- ✅ No Stage-1 or Stage-2 changes
- ✅ Backward compatible (works without dataset)

**Files Changed:**
1. `src/who_layer/schema.py` - Added molecular support fields
2. `src/who_layer/mapping.py` - Dataset-aware gating logic
3. `scripts/run_who_layer.py` - Added --dataset parameter
4. `app_streamlit.py` - Dataset dropdown and molecular support display

**Dataset Categories:**
- **Radiogenomics-ready:** TCGA, CPTAC, PBTA (molecular_supported=True)
- **Imaging-only:** BraTS, BT-MRI, Kaggle (molecular_supported=False)
- **Unknown:** Any other or None (molecular_supported=False)

**Next Steps:**
- Integrate actual radiogenomics models (Phase 2)
- Perform molecular inference when models available
- Update values from "unknown" to predictions
- Add confidence scores for molecular predictions

**The molecular layer is ready for radiogenomics model integration! 🎉**
