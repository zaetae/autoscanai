#!/bin/bash
# Simple script to create and view 3D brain from 2D MRI

if [ "$#" -lt 1 ]; then
    echo "Usage: ./create_3d_brain.sh <path_to_mri_image>"
    echo ""
    echo "Example:"
    echo "  ./create_3d_brain.sh data/Testing/meningioma/Te-me_0304.jpg"
    exit 1
fi

IMAGE_PATH="$1"
OUTPUT_DIR="results/3d_brain_$(date +%Y%m%d_%H%M%S)"

echo "=========================================="
echo "3D BRAIN RECONSTRUCTION"
echo "=========================================="
echo "Input: $IMAGE_PATH"
echo "Output: $OUTPUT_DIR"
echo ""

# Step 1: Create 3D brain
echo "[1/2] Creating 3D brain model..."
python src/advanced_brain_reconstructor.py "$IMAGE_PATH" \
    --output "$OUTPUT_DIR" \
    --slices 64 \
    --method ellipsoid

if [ $? -ne 0 ]; then
    echo "Error: Failed to create 3D brain"
    exit 1
fi

echo ""
echo "[2/2] Launching 3D viewer..."
echo ""
echo "Controls:"
echo "  • Left Click + Drag: Rotate brain 360°"
echo "  • Scroll Wheel: Zoom in/out"
echo "  • Right Click + Drag: Pan"
echo "  • Press 's': Save screenshot"
echo "  • Press 'q': Quit"
echo ""

# Step 2: View in 3D
python view_brain_3d.py "$OUTPUT_DIR/brain_3d_realistic.nii.gz" \
    --threshold 25 \
    --brain-color beige

echo ""
echo "=========================================="
echo "Complete!"
echo "=========================================="
echo "3D brain saved to: $OUTPUT_DIR"
