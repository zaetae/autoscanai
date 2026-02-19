#!/bin/bash
# Simple script to create and view 3D brain from 2D MRI

if [ "$#" -lt 1 ]; then
    echo "=========================================="
    echo "3D BRAIN FROM 2D MRI"
    echo "=========================================="
    echo ""
    echo "Usage: ./make_3d_brain.sh <path_to_mri_image>"
    echo ""
    echo "Examples:"
    echo "  ./make_3d_brain.sh data/Testing/meningioma/Te-me_0304.jpg"
    echo "  ./make_3d_brain.sh data/Testing/meningioma/Te-me_0106.jpg"
    echo ""
    exit 1
fi

IMAGE_PATH="$1"
OUTPUT_DIR="results/atlas_brain_$(date +%Y%m%d_%H%M%S)"

echo "=========================================="
echo "🧠 3D BRAIN RECONSTRUCTION"
echo "=========================================="
echo "Input: $IMAGE_PATH"
echo "Output: $OUTPUT_DIR"
echo ""

# Step 1: Create 3D brain using atlas
echo "[1/2] Creating 3D brain from 2D MRI..."
echo ""
python src/atlas_brain_3d.py "$IMAGE_PATH" \
    --output "$OUTPUT_DIR" \
    --atlas-size 256

if [ $? -ne 0 ]; then
    echo "❌ Error: Failed to create 3D brain"
    exit 1
fi

echo ""
echo "[2/2] Launching 3D volume viewer..."
echo ""
echo "🖱️  Controls:"
echo "   • LEFT CLICK + DRAG → Rotate brain 360°"
echo "   • SCROLL WHEEL → Zoom in/out"
echo "   • RIGHT CLICK + DRAG → Pan"
echo "   • Press 's' → Save screenshot"
echo "   • Press 'q' → Quit"
echo ""

# Step 2: View in 3D with surface rendering (shows real brain structure)
python view_mri_3d_proper.py "$OUTPUT_DIR/brain_3d_atlas.nii.gz" \
    --threshold 35 \
    --smoothing 3 \
    --color beige

echo ""
echo "=========================================="
echo "✅ Complete!"
echo "=========================================="
echo "3D brain saved to: $OUTPUT_DIR"
echo ""
echo "Files created:"
echo "  • brain_3d_atlas.nii.gz - 3D brain volume"
echo "  • reconstruction_overview.png - Visualization"
echo ""
echo "To view again:"
echo "  python view_brain_volume.py $OUTPUT_DIR/brain_3d_atlas.nii.gz"
echo ""
