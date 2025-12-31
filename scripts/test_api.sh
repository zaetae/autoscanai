#!/bin/bash
# API Test Script for AutoScanAI
# Tests the /api/analyze endpoint with different configurations

echo "======================================================================"
echo "AutoScanAI API Test Script"
echo "======================================================================"
echo ""

# Check if test image exists
if [ ! -f "uploads/BT-MRI_Test_GL_2.jpg" ]; then
    echo "Error: Test image not found at uploads/BT-MRI_Test_GL_2.jpg"
    echo "Please ensure you have a test MRI image in the uploads/ directory"
    exit 1
fi

PORT=${1:-5001}
BASE_URL="http://localhost:$PORT"

echo "Testing API endpoint: $BASE_URL/api/analyze"
echo ""

# Ensure test image exists
if [ ! -f "uploads/BT-MRI_Test_GL_2.jpg" ]; then
    echo "Creating uploads directory and copying test image..."
    mkdir -p uploads
    # Try to find test image in common locations
    if [ -f "data/test_images/BT-MRI_Test_GL_2.jpg" ]; then
        cp data/test_images/BT-MRI_Test_GL_2.jpg uploads/
    else
        echo "Note: Using any available test image or create a placeholder"
    fi
fi

# Test 1: Basic analysis (ResNet-50 only, heuristic backend)
echo "Test 1: Basic Analysis (ResNet-50 + Heuristic)"
echo "----------------------------------------------------------------------"
curl -X POST "$BASE_URL/api/analyze" \
  -F "file=@uploads/BT-MRI_Test_GL_2.jpg" \
  -F "use_medsam=false" \
  -F "volume_backend=heuristic" \
  -F "num_slices=8" \
  -F "export_meshes=true" \
  | python3 -m json.tool

echo ""
echo ""

# Test 2: Advanced analysis (ResNet-50 + MedSAM + Heuristic)
echo "Test 2: Advanced Analysis (ResNet-50 + MedSAM + Heuristic)"
echo "----------------------------------------------------------------------"
curl -X POST "$BASE_URL/api/analyze" \
  -F "file=@uploads/BT-MRI_Test_GL_2.jpg" \
  -F "use_medsam=true" \
  -F "medsam_model_id=wanglab/medsam-vit-base" \
  -F "volume_backend=heuristic" \
  -F "num_slices=16" \
  -F "export_meshes=true" \
  | python3 -m json.tool

echo ""
echo ""

# Test 3: Diffusion demo (ResNet-50 + Diffusion - SYNTHETIC)
echo "Test 3: Diffusion Demo (ResNet-50 + Diffusion - SYNTHETIC VOLUME)"
echo "----------------------------------------------------------------------"
echo "WARNING: This test uses diffusion backend and will take longer"
echo "The generated volume is SYNTHETIC and for demo purposes only"
echo ""
curl -X POST "$BASE_URL/api/analyze" \
  -F "file=@uploads/BT-MRI_Test_GL_2.jpg" \
  -F "use_medsam=false" \
  -F "volume_backend=diffusion" \
  -F "diffusion_model_id=hf-internal-testing/tiny-stable-diffusion-pipe" \
  -F "num_slices=4" \
  -F "export_meshes=true" \
  | python3 -m json.tool

echo ""
echo ""
echo "======================================================================"
echo "API Tests Complete"
echo "======================================================================"
echo ""
echo "Check the following:"
echo "  1. All responses include 'primary_model': 'ResNet-50'"
echo "  2. Warnings are displayed for degraded modes"
echo "  3. Diffusion test includes 'synthetic_volume': true"
echo "  4. Output files are accessible in static/outputs/"
echo ""
