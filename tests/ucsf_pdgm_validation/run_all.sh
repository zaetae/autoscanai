#!/bin/bash
# =============================================================================
# UCSF-PDGM Validation Suite Runner
# =============================================================================
# Runs both validation tests and writes logs.
# Fails fast if either test fails (returns non-zero exit code).
#
# PREREQUISITES:
#   - Python 3.8+ environment with: torch, torchvision, numpy, nibabel,
#     Pillow, scikit-image, scipy, matplotlib, pyvista, transformers
#   - Either activate your conda environment first, or set PYTHON_BIN
#
# Usage:
#   cd /data/users/zaineb/projects/AutoScanAI2/AutoScanAI
#
#   # Option 1: Use system python (must have deps installed)
#   bash tests/ucsf_pdgm_validation/run_all.sh
#
#   # Option 2: Use specific python
#   PYTHON_BIN=/path/to/python bash tests/ucsf_pdgm_validation/run_all.sh
#
#   # Option 3: Activate conda first
#   conda activate autoscanai
#   bash tests/ucsf_pdgm_validation/run_all.sh
# =============================================================================

set -e  # Exit on first error

# Get script directory and repo root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Configuration
LOG_DIR="$REPO_ROOT/outputs/test_ucsf_pdgm_logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Find Python - prefer PYTHON_BIN env var, then python3, then python
if [ -n "$PYTHON_BIN" ]; then
    PYTHON="$PYTHON_BIN"
elif command -v python3 &> /dev/null; then
    PYTHON="python3"
elif command -v python &> /dev/null; then
    PYTHON="python"
else
    echo "ERROR: No Python found. Please install Python 3.8+ or set PYTHON_BIN"
    exit 1
fi

# Verify Python has required packages
echo "Checking Python environment..."
$PYTHON -c "import torch, numpy, nibabel, PIL, transformers" 2>/dev/null || {
    echo "ERROR: Missing required packages. Please install:"
    echo "  pip install torch torchvision numpy nibabel Pillow scikit-image scipy matplotlib pyvista transformers"
    echo ""
    echo "Or activate a conda environment with these packages:"
    echo "  conda activate autoscanai  # or your environment name"
    exit 1
}
echo "✓ Python environment OK: $PYTHON"

# Create log directory
mkdir -p "$LOG_DIR"

echo "============================================================================="
echo "UCSF-PDGM VALIDATION SUITE"
echo "============================================================================="
echo "Timestamp: $TIMESTAMP"
echo "Repo root: $REPO_ROOT"
echo "Log directory: $LOG_DIR"
echo "============================================================================="
echo ""

# Track overall status
OVERALL_STATUS="PASS"

# -----------------------------------------------------------------------------
# TEST 1: 3D Pipeline Test
# -----------------------------------------------------------------------------
echo "[TEST 1/2] Running 3D pipeline test..."
TEST1_LOG="$LOG_DIR/test_3d_ucsf_pdgm_${TIMESTAMP}.log"

cd "$REPO_ROOT"
if $PYTHON tests/ucsf_pdgm_validation/test_3d_ucsf_pdgm.py 2>&1 | tee "$TEST1_LOG"; then
    TEST1_STATUS="PASS"
    echo ""
    echo "[TEST 1/2] ✓ 3D pipeline test PASSED"
else
    TEST1_STATUS="FAIL"
    OVERALL_STATUS="FAIL"
    echo ""
    echo "[TEST 1/2] ✗ 3D pipeline test FAILED (see log: $TEST1_LOG)"
fi
echo ""

# Check if we should continue after failure
if [ "$TEST1_STATUS" = "FAIL" ]; then
    echo "WARNING: Test 1 failed. Continuing to Test 2..."
fi

# -----------------------------------------------------------------------------
# TEST 2: LLM Explainer Test
# -----------------------------------------------------------------------------
echo "[TEST 2/2] Running LLM explainer test..."
TEST2_LOG="$LOG_DIR/test_llm_explainer_${TIMESTAMP}.log"

cd "$REPO_ROOT"
if $PYTHON tests/ucsf_pdgm_validation/test_llm_explainer.py 2>&1 | tee "$TEST2_LOG"; then
    TEST2_STATUS="PASS"
    echo ""
    echo "[TEST 2/2] ✓ LLM explainer test PASSED"
else
    TEST2_STATUS="FAIL"
    OVERALL_STATUS="FAIL"
    echo ""
    echo "[TEST 2/2] ✗ LLM explainer test FAILED (see log: $TEST2_LOG)"
fi
echo ""

# -----------------------------------------------------------------------------
# SUMMARY
# -----------------------------------------------------------------------------
echo "============================================================================="
echo "VALIDATION SUITE SUMMARY"
echo "============================================================================="
echo ""
echo "Test Results:"
echo "  [1] 3D Pipeline Test:    $TEST1_STATUS"
echo "  [2] LLM Explainer Test:  $TEST2_STATUS"
echo ""
echo "Logs:"
echo "  $TEST1_LOG"
echo "  $TEST2_LOG"
echo ""
echo "Output directories:"
echo "  $REPO_ROOT/outputs/test_3d_ucsf_pdgm/"
echo "  $REPO_ROOT/outputs/test_llm_explanation/"
echo ""
echo "============================================================================="
echo "OVERALL STATUS: $OVERALL_STATUS"
echo "============================================================================="

# Exit with appropriate code
if [ "$OVERALL_STATUS" = "FAIL" ]; then
    exit 1
else
    exit 0
fi
