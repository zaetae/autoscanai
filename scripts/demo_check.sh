#!/bin/bash
# Demo Verification Script for AutoScanAI
# Verifies that all demo components are working correctly

set -e

echo "=========================================="
echo "AutoScanAI Demo Verification"
echo "=========================================="
echo ""

# Colors for output
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

PASS=0
FAIL=0

# Function to check result
check_result() {
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✅ PASS${NC}: $1"
        ((PASS++))
    else
        echo -e "${RED}❌ FAIL${NC}: $1"
        ((FAIL++))
    fi
}

# Change to project root
cd "$(dirname "$0")/.."

echo "1. Checking Python imports..."
python scripts/test_streamlit_imports.py > /dev/null 2>&1
check_result "Import test"

echo ""
echo "2. Running Stage 2 smoke test..."
python scripts/smoke_stage2.py > /tmp/smoke_output.txt 2>&1
if grep -q "✅ SMOKE TEST PASSED" /tmp/smoke_output.txt; then
    echo -e "${GREEN}✅ PASS${NC}: Smoke test"
    ((PASS++))
else
    echo -e "${RED}❌ FAIL${NC}: Smoke test"
    ((FAIL++))
    echo "Output:"
    tail -20 /tmp/smoke_output.txt
fi

echo ""
echo "3. Verifying output directories..."

# Check CLI output
if [ -d "results/app_outputs" ]; then
    echo -e "${GREEN}✅ PASS${NC}: CLI output directory exists"
    ((PASS++))
else
    echo -e "${RED}❌ FAIL${NC}: CLI output directory missing"
    ((FAIL++))
fi

# Check Streamlit output directory structure
if [ -d "results/streamlit_runs" ]; then
    echo -e "${GREEN}✅ PASS${NC}: Streamlit output directory exists"
    ((PASS++))
else
    echo -e "${YELLOW}⚠️  WARN${NC}: Streamlit output directory not created yet (will be created on first run)"
fi

# Check Flask output directory structure
if [ -d "static/results" ]; then
    echo -e "${GREEN}✅ PASS${NC}: Flask output directory exists"
    ((PASS++))
else
    echo -e "${YELLOW}⚠️  WARN${NC}: Flask output directory not created yet (will be created on first run)"
fi

echo ""
echo "4. Checking model files..."

# Check Stage 1 models (ResNet-18 ensemble)
MODELS_FOUND=0
if [ -f "models/autoscanai_resnet18_best.pth" ]; then
    ((MODELS_FOUND++))
fi
if [ -f "models/autoscanai_mixed_resnet18_best.pth" ]; then
    ((MODELS_FOUND++))
fi
if [ -f "models/autoscanai_resnet18_maxwell_aug_ft_calibrated.pth" ]; then
    ((MODELS_FOUND++))
fi

if [ $MODELS_FOUND -eq 3 ]; then
    echo -e "${GREEN}✅ PASS${NC}: All Stage 1 models found (ResNet-18 ensemble)"
    ((PASS++))
else
    echo -e "${RED}❌ FAIL${NC}: Missing Stage 1 models ($MODELS_FOUND/3 found)"
    ((FAIL++))
fi

echo ""
echo "5. Verifying Stage 2 model reporting..."
if grep -q "Primary.*ResNet-50" /tmp/smoke_output.txt || grep -q "primary.*ResNet-50" /tmp/smoke_output.txt; then
    echo -e "${GREEN}✅ PASS${NC}: Stage 2 reports ResNet-50 as primary model"
    ((PASS++))
else
    echo -e "${YELLOW}⚠️  WARN${NC}: Could not verify ResNet-50 reporting"
fi

if grep -q "Segmentation Source: resnet50" /tmp/smoke_output.txt; then
    echo -e "${GREEN}✅ PASS${NC}: Segmentation source correctly reported"
    ((PASS++))
else
    echo -e "${RED}❌ FAIL${NC}: Segmentation source not correctly reported"
    ((FAIL++))
fi

echo ""
echo "6. Checking for double-nested directories..."
# Look for pattern like results/app_outputs/scan/scan/
DOUBLE_NESTED=$(find results/app_outputs -type d -name "*" 2>/dev/null | grep -E "([^/]+)/\1$" || true)
if [ -z "$DOUBLE_NESTED" ]; then
    echo -e "${GREEN}✅ PASS${NC}: No double-nested directories found"
    ((PASS++))
else
    echo -e "${RED}❌ FAIL${NC}: Double-nested directories detected:"
    echo "$DOUBLE_NESTED"
    ((FAIL++))
fi

echo ""
echo "7. Checking entrypoint files..."
if [ -f "app_streamlit.py" ]; then
    echo -e "${GREEN}✅ PASS${NC}: Streamlit entrypoint exists"
    ((PASS++))
else
    echo -e "${RED}❌ FAIL${NC}: Streamlit entrypoint missing"
    ((FAIL++))
fi

if [ -f "app.py" ]; then
    echo -e "${GREEN}✅ PASS${NC}: Flask entrypoint exists"
    ((PASS++))
else
    echo -e "${RED}❌ FAIL${NC}: Flask entrypoint missing"
    ((FAIL++))
fi

if [ -f "src/reconstruct_3d_pipeline.py" ]; then
    echo -e "${GREEN}✅ PASS${NC}: CLI entrypoint exists"
    ((PASS++))
else
    echo -e "${RED}❌ FAIL${NC}: CLI entrypoint missing"
    ((FAIL++))
fi

echo ""
echo "=========================================="
echo "Demo Verification Summary"
echo "=========================================="
echo -e "Passed: ${GREEN}$PASS${NC}"
echo -e "Failed: ${RED}$FAIL${NC}"
echo ""

if [ $FAIL -eq 0 ]; then
    echo -e "${GREEN}✅ ALL CHECKS PASSED - DEMO READY!${NC}"
    exit 0
else
    echo -e "${RED}❌ SOME CHECKS FAILED - REVIEW ABOVE${NC}"
    exit 1
fi
