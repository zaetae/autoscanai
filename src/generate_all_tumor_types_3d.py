#!/usr/bin/env python3
"""
Generate photorealistic 3D brain visualizations for all tumor types.
"""

from photorealistic_brain_3d import create_photorealistic_brain
from pathlib import Path


def generate_all_tumor_types():
    """Generate 3D visualizations for all tumor types."""
    
    tumor_configs = [
        {
            'type': 'glioma',
            'size': 40,
            'description': 'Infiltrative glioma with irregular borders'
        },
        {
            'type': 'meningioma',
            'size': 35,
            'description': 'Well-defined meningioma with sharp borders'
        },
        {
            'type': 'pituitary',
            'size': 25,
            'description': 'Compact pituitary adenoma'
        },
        {
            'type': 'notumor',
            'size': 0,
            'description': 'Healthy brain (no tumor)'
        },
    ]
    
    print("="*70)
    print("GENERATING 3D VISUALIZATIONS FOR ALL TUMOR TYPES")
    print("="*70)
    
    results = {}
    
    for config in tumor_configs:
        tumor_type = config['type']
        tumor_size = config['size']
        description = config['description']
        
        print(f"\n{'='*70}")
        print(f"Processing: {tumor_type.upper()}")
        print(f"Description: {description}")
        print(f"{'='*70}\n")
        
        output_dir = f'results/3d_brain_{tumor_type}'
        
        result = create_photorealistic_brain(
            tumor_type=tumor_type,
            tumor_size_mm=tumor_size,
            output_dir=output_dir,
            resolution=(160, 160, 160),
            create_animation=True
        )
        
        results[tumor_type] = result
        
        print(f"\n✓ Completed {tumor_type}")
        print(f"  Static: {result['static_path']}")
        print(f"  GIF: {result['gif_path']}")
    
    print("\n" + "="*70)
    print("✓ ALL TUMOR TYPES GENERATED")
    print("="*70)
    
    # Create summary
    summary_file = Path('results/3D_VISUALIZATION_SUMMARY.md')
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(summary_file, 'w') as f:
        f.write("# 3D Brain Visualization Summary\n\n")
        f.write("**Generated:** Photorealistic 3D brain reconstructions\n\n")
        f.write("---\n\n")
        
        for config in tumor_configs:
            tumor_type = config['type']
            description = config['description']
            
            f.write(f"## {tumor_type.capitalize()}\n\n")
            f.write(f"**Description:** {description}\n\n")
            f.write(f"**Files:**\n")
            f.write(f"- Static renders: `results/3d_brain_{tumor_type}/brain_tumor_photorealistic.png`\n")
            f.write(f"- Rotating GIF: `results/3d_brain_{tumor_type}/brain_tumor_rotating.gif`\n\n")
            f.write("---\n\n")
        
        f.write("## Features\n\n")
        f.write("- ✅ Anatomically accurate brain shape (cerebrum, cerebellum, brainstem)\n")
        f.write("- ✅ Realistic cortical folds (sulci and gyri)\n")
        f.write("- ✅ Proper tissue colors and lighting\n")
        f.write("- ✅ Tumor-specific characteristics (shape, size, edges)\n")
        f.write("- ✅ Multiple viewing angles\n")
        f.write("- ✅ Smooth 360° rotation animation\n\n")
        
        f.write("## Usage\n\n")
        f.write("```python\n")
        f.write("from photorealistic_brain_3d import create_photorealistic_brain\n\n")
        f.write("# Generate visualization\n")
        f.write("results = create_photorealistic_brain(\n")
        f.write("    tumor_type='glioma',  # or 'meningioma', 'pituitary', 'notumor'\n")
        f.write("    tumor_size_mm=40,\n")
        f.write("    output_dir='results/my_3d_brain',\n")
        f.write("    resolution=(160, 160, 160),\n")
        f.write("    create_animation=True\n")
        f.write(")\n")
        f.write("```\n")
    
    print(f"\n✓ Summary saved: {summary_file}")
    
    return results


if __name__ == '__main__':
    results = generate_all_tumor_types()
