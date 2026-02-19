#!/bin/bash
# Quick launcher for interactive 3D viewer

echo "=========================================="
echo "Interactive 3D Brain Viewer"
echo "=========================================="
echo ""
echo "Available reconstructions:"
echo ""

# Find all brain reconstructions
count=1
declare -a brain_files
declare -a tumor_files

for brain in results/demo_test/*/\*_brain_3d.nii.gz; do
    if [ -f "$brain" ]; then
        tumor="${brain/_brain_3d/_tumor_mask_3d}"
        name=$(basename $(dirname "$brain"))
        
        echo "[$count] $name"
        brain_files[$count]="$brain"
        tumor_files[$count]="$tumor"
        ((count++))
    fi
done

echo ""
echo "Enter number to view (or 'q' to quit): "
read choice

if [ "$choice" = "q" ]; then
    exit 0
fi

if [ "$choice" -ge 1 ] && [ "$choice" -lt "$count" ]; then
    brain="${brain_files[$choice]}"
    tumor="${tumor_files[$choice]}"
    
    echo ""
    echo "Launching 3D viewer for: $(basename $(dirname "$brain"))"
    echo ""
    echo "Controls:"
    echo "  • Left Click + Drag: Rotate"
    echo "  • Right Click + Drag: Pan"
    echo "  • Scroll Wheel: Zoom"
    echo "  • Press 'r': Reset view"
    echo "  • Press 's': Screenshot"
    echo "  • Press 'q': Quit"
    echo ""
    
    python view_3d_interactive.py \
        --brain "$brain" \
        --tumor "$tumor" \
        --brain-opacity 0.2
else
    echo "Invalid choice!"
    exit 1
fi
