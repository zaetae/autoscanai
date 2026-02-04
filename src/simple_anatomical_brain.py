#!/usr/bin/env python3
"""
Simple Anatomical Brain Visualization

Creates a simple but effective anatomical brain reference image.
Memory-efficient version.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def create_simple_brain_reference(output_dir):
    """Create a simple anatomical brain reference diagram."""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\nCreating anatomical brain reference...")
    
    # Create figure with brain diagram
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), facecolor='white')
    fig.suptitle('Anatomical Brain Reference - Standard Views', 
                fontsize=20, fontweight='bold')
    
    views = [
        ('Lateral (Side) View', 'Shows cerebral hemispheres,\ncerebellum, and brain stem'),
        ('Superior (Top) View', 'Shows left and right\ncerebral hemispheres'),
        ('Anterior (Front) View', 'Shows frontal lobes and\nfacial structures'),
        ('Sagittal (Midline) View', 'Shows internal structures\nand brain regions'),
        ('Coronal (Front Cut) View', 'Shows cross-section\nthrough brain'),
        ('Inferior (Bottom) View', 'Shows base of brain and\ncerebellum'),
    ]
    
    for idx, (ax, (title, desc)) in enumerate(zip(axes.flat, views)):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis('off')
        
        # Draw simple brain outline
        if 'Lateral' in title:
            # Side view - oval with cerebellum
            from matplotlib.patches import Ellipse, Circle
            brain = Ellipse((5, 5.5), 6, 5, fill=True, facecolor='#D4B5A8', 
                          edgecolor='#8B7355', linewidth=2)
            cerebellum = Circle((2.5, 3), 1.2, fill=True, facecolor='#C8A696',
                              edgecolor='#8B7355', linewidth=2)
            ax.add_patch(brain)
            ax.add_patch(cerebellum)
            ax.text(5, 8.5, 'Cerebrum', ha='center', fontsize=10, fontweight='bold')
            ax.text(2.5, 2, 'Cerebellum', ha='center', fontsize=9)
            
        elif 'Superior' in title:
            # Top view - two hemispheres
            left_hem = Ellipse((3.5, 5), 3, 6, fill=True, facecolor='#D4B5A8',
                             edgecolor='#8B7355', linewidth=2)
            right_hem = Ellipse((6.5, 5), 3, 6, fill=True, facecolor='#C8A696',
                              edgecolor='#8B7355', linewidth=2)
            ax.add_patch(left_hem)
            ax.add_patch(right_hem)
            ax.plot([5, 5], [2, 8], 'k--', linewidth=1, alpha=0.5)
            ax.text(3.5, 8.5, 'Left', ha='center', fontsize=10, fontweight='bold')
            ax.text(6.5, 8.5, 'Right', ha='center', fontsize=10, fontweight='bold')
            
        elif 'Anterior' in title:
            # Front view
            brain = Ellipse((5, 5.5), 5.5, 5, fill=True, facecolor='#D4B5A8',
                          edgecolor='#8B7355', linewidth=2)
            ax.add_patch(brain)
            ax.text(5, 8.5, 'Frontal Lobes', ha='center', fontsize=10, fontweight='bold')
            
        elif 'Sagittal' in title:
            # Midline cut
            brain = Ellipse((5, 5.5), 6, 5, fill=True, facecolor='#D4B5A8',
                          edgecolor='#8B7355', linewidth=2)
            cerebellum = Circle((2.5, 3), 1.2, fill=True, facecolor='#C8A696',
                              edgecolor='#8B7355', linewidth=2)
            ax.add_patch(brain)
            ax.add_patch(cerebellum)
            # Add internal structures
            ax.plot([5, 5], [3, 7], 'k-', linewidth=2, alpha=0.3)
            ax.text(5, 7.5, 'Corpus Callosum', ha='center', fontsize=8)
            
        elif 'Coronal' in title:
            # Front cut
            brain = Ellipse((5, 5.5), 5.5, 5, fill=True, facecolor='#D4B5A8',
                          edgecolor='#8B7355', linewidth=2)
            ax.add_patch(brain)
            ax.plot([5, 5], [3, 8], 'k--', linewidth=1, alpha=0.5)
            
        else:  # Inferior
            # Bottom view
            brain = Ellipse((5, 5), 5.5, 6, fill=True, facecolor='#D4B5A8',
                          edgecolor='#8B7355', linewidth=2)
            cerebellum = Ellipse((5, 2.5), 3, 2, fill=True, facecolor='#C8A696',
                               edgecolor='#8B7355', linewidth=2)
            ax.add_patch(brain)
            ax.add_patch(cerebellum)
            ax.text(5, 1.5, 'Cerebellum', ha='center', fontsize=9)
        
        # Add title and description
        ax.text(5, 9.5, title, ha='center', fontsize=12, fontweight='bold')
        ax.text(5, 0.5, desc, ha='center', fontsize=9, style='italic',
               verticalalignment='top')
    
    plt.tight_layout()
    
    output_path = output_dir / "anatomical_brain_reference.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"✓ Saved: {output_path}")
    
    return output_path


if __name__ == "__main__":
    output_dir = Path("test_simple_brain")
    result = create_simple_brain_reference(output_dir)
    print(f"\n✓ Done! Check: {result}")
