#!/usr/bin/env python3
"""
3D Slicer Automated Visualization Generator

Uses 3D Slicer's command-line interface to generate high-quality 3D brain renders.
"""

import subprocess
from pathlib import Path
import sys
import os

class Slicer3DGenerator:
    """Generate 3D visualizations using 3D Slicer CLI."""
    
    def __init__(self, slicer_path=None):
        """
        Initialize with path to Slicer executable.
        
        Args:
            slicer_path: Path to Slicer executable. If None, will try to find it.
        """
        self.slicer_path = slicer_path or self._find_slicer()
        
        if not self.slicer_path:
            raise FileNotFoundError(
                "3D Slicer not found. Please install from https://www.slicer.org/ "
                "or provide path to Slicer executable."
            )
        
        print(f"Using 3D Slicer: {self.slicer_path}")
    
    def _find_slicer(self):
        """Try to find 3D Slicer installation."""
        possible_paths = [
            # macOS
            "/Applications/Slicer.app/Contents/MacOS/Slicer",
            "/Applications/Slicer-5.6.app/Contents/MacOS/Slicer",
            "/Applications/Slicer-5.4.app/Contents/MacOS/Slicer",
            # Linux
            "/usr/local/bin/Slicer",
            "/opt/Slicer/Slicer",
            # Windows
            "C:/Program Files/Slicer/Slicer.exe",
            "C:/Program Files/Slicer 5.6/Slicer.exe",
        ]
        
        for path in possible_paths:
            if Path(path).exists():
                return path
        
        return None
    
    def generate_3d_renders(self, nifti_path, output_dir, num_views=4):
        """
        Generate 3D renders from NIfTI file using Slicer.
        
        Args:
            nifti_path: Path to input NIfTI file
            output_dir: Directory to save renders
            num_views: Number of different viewing angles (default: 4)
        
        Returns:
            dict with paths to generated images
        """
        nifti_path = Path(nifti_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if not nifti_path.exists():
            raise FileNotFoundError(f"NIfTI file not found: {nifti_path}")
        
        print(f"\n{'='*60}")
        print("3D SLICER VISUALIZATION GENERATOR")
        print(f"{'='*60}")
        print(f"Input: {nifti_path}")
        print(f"Output: {output_dir}")
        print(f"Views: {num_views}")
        
        # Create Slicer Python script
        script_path = output_dir / "slicer_script.py"
        self._create_slicer_script(script_path, nifti_path, output_dir, num_views)
        
        # Run Slicer with script
        print("\nRunning 3D Slicer...")
        try:
            result = subprocess.run(
                [self.slicer_path, "--python-script", str(script_path), "--no-splash", "--no-main-window"],
                capture_output=True,
                text=True,
                timeout=60
            )
            
            if result.returncode != 0:
                print(f"Slicer error: {result.stderr}")
                raise RuntimeError(f"Slicer failed with code {result.returncode}")
            
            print("✓ 3D renders generated successfully!")
            
        except subprocess.TimeoutExpired:
            raise RuntimeError("Slicer processing timed out (>60 seconds)")
        
        # Collect generated files
        renders = {
            'view_front': output_dir / "brain_3d_front.png",
            'view_side': output_dir / "brain_3d_side.png",
            'view_top': output_dir / "brain_3d_top.png",
            'view_angle': output_dir / "brain_3d_angle.png",
        }
        
        # Verify files exist
        for name, path in renders.items():
            if not path.exists():
                print(f"Warning: {name} not generated")
        
        print(f"\n{'='*60}")
        print("✓ VISUALIZATION COMPLETE")
        print(f"{'='*60}\n")
        
        return renders
    
    def _create_slicer_script(self, script_path, nifti_path, output_dir, num_views):
        """Create Python script for Slicer to execute."""
        
        script_content = f'''
import slicer
import os

# Load volume
volumeNode = slicer.util.loadVolume(r"{nifti_path}")

# Set up volume rendering
volRenLogic = slicer.modules.volumerendering.logic()
displayNode = volRenLogic.CreateDefaultVolumeRenderingNodes(volumeNode)
displayNode.SetVisibility(True)

# Use MR-Default preset
presetName = "MR-Default"
try:
    volRenLogic.GetPresetByName(presetName).ApplyToVolumeRenderingDisplayNode(displayNode)
except Exception:
    print("Using default rendering settings")

# Get 3D view
layoutManager = slicer.app.layoutManager()
threeDWidget = layoutManager.threeDWidget(0)
threeDView = threeDWidget.threeDView()
threeDView.resetFocalPoint()

# Camera settings
camera = threeDView.camera()

# Capture different views
views = [
    ("brain_3d_front.png", 0, 0, 0),      # Front view
    ("brain_3d_side.png", 0, 90, 0),      # Side view
    ("brain_3d_top.png", 90, 0, 0),       # Top view
    ("brain_3d_angle.png", 45, 45, 0),    # Angled view
]

for filename, elevation, azimuth, roll in views:
    # Reset camera
    threeDView.resetFocalPoint()
    
    # Set camera angles
    camera.Elevation(elevation)
    camera.Azimuth(azimuth)
    camera.Roll(roll)
    
    # Render
    threeDView.forceRender()
    
    # Capture screenshot
    output_path = os.path.join(r"{output_dir}", filename)
    
    # Take screenshot
    import qt
    pixmap = qt.QPixmap.grabWidget(threeDWidget)
    pixmap.save(output_path)
    
    print(f"Saved: {{filename}}")

print("All views captured!")

# Exit Slicer
slicer.app.quit()
'''
        
        with open(script_path, 'w') as f:
            f.write(script_content)
        
        print(f"Created Slicer script: {script_path}")


def test_slicer_generator():
    """Test the Slicer 3D generator."""
    
    # Find test NIfTI file
    test_nifti = Path("test_3d_output/brain_3d_atlas.nii.gz")
    
    if not test_nifti.exists():
        print(f"Test file not found: {test_nifti}")
        print("Run test_3d_standalone.py first to generate test data.")
        return
    
    # Create generator
    try:
        generator = Slicer3DGenerator()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("\nPlease install 3D Slicer from: https://www.slicer.org/")
        return
    
    # Generate renders
    output_dir = Path("test_slicer_output")
    
    try:
        renders = generator.generate_3d_renders(
            nifti_path=test_nifti,
            output_dir=output_dir,
            num_views=4
        )
        
        print("\nGenerated files:")
        for name, path in renders.items():
            if path.exists():
                print(f"  ✓ {name}: {path}")
            else:
                print(f"  ✗ {name}: Not generated")
        
        print("\n✓ Test complete! Check test_slicer_output/ for results.")
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("\n" + "="*60)
    print("3D SLICER AUTOMATED GENERATOR - TEST")
    print("="*60 + "\n")
    
    test_slicer_generator()
