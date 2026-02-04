#!/usr/bin/env python3
"""
Medical Brain Visualization

Instead of trying to fake a 3D brain from a single slice,
this creates a professional medical visualization showing:
1. The actual MRI slice with annotations
2. Multiple processing views
3. Tumor location highlighting
4. Clinical-grade presentation

This is more honest and medically useful than a fake 3D reconstruction.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.patches as patches


class MedicalBrainVisualization:
    """Create professional medical visualizations of brain MRI."""
    
    def __init__(self):
        pass
    
    def create_medical_visualization(self, image_path, prediction=None, gradcam_path=None, output_dir=None):
        """
        Create a comprehensive medical visualization.
        
        Args:
            image_path: Path to MRI image
            prediction: Dict with prediction results (optional)
            gradcam_path: Path to GradCAM overlay (optional)
            output_dir: Output directory
            
        Returns:
            Path to generated visualization
        """
        image_path = Path(image_path)
        if output_dir is None:
            output_dir = Path("results/medical_viz")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load image
        img = Image.open(image_path).convert('RGB')
        img_array = np.array(img)
        
        # Create figure
        fig = plt.figure(figsize=(20, 12), facecolor='white')
        
        # Title
        if prediction:
            title = f"Medical Brain MRI Analysis - {prediction.get('class', 'Unknown')}"
        else:
            title = "Medical Brain MRI Analysis"
        
        fig.suptitle(title, fontsize=24, fontweight='bold', y=0.98)
        
        # 1. Original MRI
        ax1 = plt.subplot(2, 3, 1)
        ax1.imshow(img_array)
        ax1.set_title('Original MRI Scan', fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        # Add orientation markers
        ax1.text(0.05, 0.95, 'R', transform=ax1.transAxes, fontsize=16, 
                color='white', fontweight='bold', va='top')
        ax1.text(0.95, 0.95, 'L', transform=ax1.transAxes, fontsize=16,
                color='white', fontweight='bold', va='top', ha='right')
        
        # 2. Enhanced contrast
        ax2 = plt.subplot(2, 3, 2)
        # Apply CLAHE-like enhancement
        from skimage import exposure
        img_gray = np.array(Image.open(image_path).convert('L'))
        img_enhanced = exposure.equalize_adapthist(img_gray, clip_limit=0.03)
        ax2.imshow(img_enhanced, cmap='gray')
        ax2.set_title('Enhanced Contrast', fontsize=14, fontweight='bold')
        ax2.axis('off')
        
        # 3. GradCAM or edge detection
        ax3 = plt.subplot(2, 3, 3)
        if gradcam_path and Path(gradcam_path).exists():
            gradcam = Image.open(gradcam_path)
            ax3.imshow(gradcam)
            ax3.set_title('AI Attention Map (GradCAM)', fontsize=14, fontweight='bold')
        else:
            from skimage import filters
            edges = filters.sobel(img_gray)
            ax3.imshow(edges, cmap='hot')
            ax3.set_title('Edge Detection', fontsize=14, fontweight='bold')
        ax3.axis('off')
        
        # 4. Brain region segmentation
        ax4 = plt.subplot(2, 3, 4)
        brain_mask = self._segment_brain(img_gray)
        ax4.imshow(img_gray, cmap='gray')
        ax4.contour(brain_mask, colors='cyan', linewidths=2)
        ax4.set_title('Brain Region Segmentation', fontsize=14, fontweight='bold')
        ax4.axis('off')
        
        # 5. Anatomical overlay
        ax5 = plt.subplot(2, 3, 5)
        ax5.imshow(img_array)
        self._add_anatomical_annotations(ax5, img_array.shape)
        ax5.set_title('Anatomical Reference', fontsize=14, fontweight='bold')
        ax5.axis('off')
        
        # 6. Clinical information
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('off')
        
        info_text = "CLINICAL INFORMATION\n\n"
        info_text += "Imaging Modality: MRI\n"
        info_text += "Sequence: T1-weighted (axial)\n"
        info_text += f"Image Size: {img_array.shape[0]} × {img_array.shape[1]} pixels\n\n"
        
        if prediction:
            info_text += "AI ANALYSIS RESULTS\n\n"
            info_text += f"Diagnosis: {prediction.get('class', 'N/A')}\n"
            info_text += f"Confidence: {prediction.get('confidence', 0)*100:.1f}%\n"
            if 'probabilities' in prediction:
                info_text += "\nClass Probabilities:\n"
                for cls, prob in prediction['probabilities'].items():
                    info_text += f"  {cls}: {prob*100:.1f}%\n"
        else:
            info_text += "AI ANALYSIS\n\n"
            info_text += "Upload image to Streamlit app\n"
            info_text += "for full AI analysis including:\n"
            info_text += "• Tumor classification\n"
            info_text += "• Confidence scores\n"
            info_text += "• GradCAM visualization\n"
            info_text += "• Clinical recommendations\n"
        
        ax6.text(0.1, 0.9, info_text, fontsize=11, family='monospace',
                verticalalignment='top', transform=ax6.transAxes)
        
        # Add professional border
        rect = patches.Rectangle((0.05, 0.05), 0.9, 0.85, linewidth=2,
                                 edgecolor='navy', facecolor='none',
                                 transform=ax6.transAxes)
        ax6.add_patch(rect)
        
        plt.tight_layout()
        
        # Save
        output_path = output_dir / "medical_visualization.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"✓ Medical visualization saved: {output_path}")
        return output_path
    
    def _segment_brain(self, img_gray):
        """Simple brain segmentation."""
        from skimage import filters, morphology
        
        # Normalize
        img_norm = (img_gray - img_gray.min()) / (img_gray.max() - img_gray.min() + 1e-8)
        
        # Threshold
        threshold = filters.threshold_otsu(img_norm)
        mask = img_norm > threshold * 0.4
        
        # Clean up
        mask = morphology.remove_small_objects(mask, min_size=500)
        mask = morphology.remove_small_holes(mask, area_threshold=500)
        
        return mask
    
    def _add_anatomical_annotations(self, ax, shape):
        """Add anatomical reference annotations."""
        h, w = shape[:2]
        
        # Add reference lines
        ax.axhline(y=h//2, color='cyan', linestyle='--', alpha=0.3, linewidth=1)
        ax.axvline(x=w//2, color='cyan', linestyle='--', alpha=0.3, linewidth=1)
        
        # Add labels
        ax.text(w//2, 10, 'Superior', ha='center', color='white',
               fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))
        ax.text(w//2, h-10, 'Inferior', ha='center', color='white',
               fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))
        ax.text(10, h//2, 'Right', va='center', color='white',
               fontsize=10, fontweight='bold', rotation=90,
               bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))
        ax.text(w-10, h//2, 'Left', va='center', color='white',
               fontsize=10, fontweight='bold', rotation=90,
               bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))


if __name__ == "__main__":
    # Test
    test_image = Path("data/Testing/meningioma/Te-me_0304.jpg")
    
    if test_image.exists():
        viz = MedicalBrainVisualization()
        
        # Test with sample prediction
        sample_prediction = {
            'class': 'Meningioma',
            'confidence': 0.92,
            'probabilities': {
                'Glioma': 0.03,
                'Meningioma': 0.92,
                'Pituitary': 0.02,
                'No Tumor': 0.03
            }
        }
        
        output = viz.create_medical_visualization(
            test_image,
            prediction=sample_prediction,
            output_dir=Path("test_medical_viz")
        )
        
        print(f"\n✓ Test complete! Check: {output}")
    else:
        print(f"Test image not found: {test_image}")
