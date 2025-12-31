#!/usr/bin/env python3
"""
Flask Web App for 3D Brain Reconstruction

Upload MRI image → Get interactive 3D brain visualization in browser
"""

from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import os
from pathlib import Path
import numpy as np
import nibabel as nib
from PIL import Image
import json
import base64
from io import BytesIO

# Import our reconstruction module
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))
from app_orchestrator import AutoScanOrchestrator

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULTS_FOLDER'] = 'static/results'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create folders
Path(app.config['UPLOAD_FOLDER']).mkdir(parents=True, exist_ok=True)
Path(app.config['RESULTS_FOLDER']).mkdir(parents=True, exist_ok=True)

# Initialize orchestrator (singleton pattern)
orchestrator = None

def get_orchestrator():
    """Get or create orchestrator instance."""
    global orchestrator
    if orchestrator is None:
        print("[App] Initializing AutoScanOrchestrator...")
        orchestrator = AutoScanOrchestrator(
            device='auto',
            cache_models=True,
            verbose=True
        )
        print(f"[App] Orchestrator ready on device: {orchestrator.device}")
    return orchestrator

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_mesh_data(nifti_path, threshold_percentile=35):
    """
    Extract mesh data from NIfTI volume for web visualization.
    Returns vertices and faces as JSON-serializable data.
    """
    from skimage.measure import marching_cubes
    from scipy.ndimage import gaussian_filter
    
    # Load volume
    img = nib.load(str(nifti_path))
    volume = img.get_fdata()
    
    # Smooth
    volume = gaussian_filter(volume, sigma=3)
    
    # Threshold
    non_zero = volume[volume > 0]
    if len(non_zero) == 0:
        return None
    
    threshold = np.percentile(non_zero, threshold_percentile)
    
    # Extract surface
    try:
        verts, faces, normals, values = marching_cubes(
            volume,
            level=threshold,
            spacing=(1.0, 1.0, 1.0),
            step_size=2  # Reduce resolution for web
        )
        
        # Decimate for web (reduce vertices)
        # Take every Nth vertex to reduce size
        step = max(1, len(verts) // 50000)  # Max 50k vertices for web
        verts = verts[::step]
        
        # Normalize to -1 to 1 range
        center = verts.mean(axis=0)
        verts = verts - center
        max_dist = np.abs(verts).max()
        verts = verts / max_dist
        
        return {
            'vertices': verts.tolist(),
            'faces': faces.tolist(),
            'vertex_count': len(verts),
            'face_count': len(faces)
        }
    except Exception as e:
        print(f"Error extracting mesh: {e}")
        return None

@app.route('/')
def index():
    """Main page - redirect to analyze page"""
    return render_template('analyze.html')

@app.route('/legacy')
def legacy():
    """Legacy 3D viewer page"""
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze_mri():
    """Analyze MRI scan using AutoScanOrchestrator."""
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Use JPG or PNG'}), 400
    
    try:
        # Save uploaded file with unique name
        import time
        filename = secure_filename(file.filename)
        timestamp = int(time.time())
        base_name = Path(filename).stem
        ext = Path(filename).suffix
        unique_filename = f"{base_name}_{timestamp}{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        # Parse options from form data
        use_medsam = request.form.get('use_medsam', 'false').lower() == 'true'
        medsam_model_id = request.form.get('medsam_model_id', 'wanglab/medsam-vit-base')
        volume_backend = request.form.get('volume_backend', 'heuristic')
        diffusion_model_id = request.form.get('diffusion_model_id', 'hf-internal-testing/tiny-stable-diffusion-pipe')
        num_slices = int(request.form.get('num_slices', '16'))
        export_meshes = request.form.get('export_meshes', 'true').lower() == 'true'
        
        # Create unique output directory under static/results
        scan_id = f"{base_name}_{timestamp}"
        output_dir = Path(app.config['RESULTS_FOLDER']) / scan_id
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Build options - don't pass output_dir, let orchestrator use its default
        options = {
            'use_medsam': use_medsam,
            'volume_backend': volume_backend,
            'num_slices': num_slices,
            'export_meshes': export_meshes
        }
        
        if use_medsam:
            options['medsam_model_id'] = medsam_model_id
        
        if volume_backend == 'diffusion':
            options['diffusion_model_id'] = diffusion_model_id
        
        # Get orchestrator and process
        orch = get_orchestrator()
        result = orch.process_mri_scan(
            image_path=filepath,
            options=options
        )
        
        # Save outputs to our static directory for web serving
        output_files = {}
        
        # Save uploaded image reference
        output_files['uploaded_image'] = f'/static/uploads/{unique_filename}'
        
        # Save 2D outputs as images
        if result.tumor_mask_2d is not None and result.tumor_mask_2d.size > 0:
            mask_path = output_dir / 'tumor_mask_2d.png'
            mask_img = (result.tumor_mask_2d * 255).astype(np.uint8)
            Image.fromarray(mask_img).save(mask_path)
            output_files['tumor_mask_2d'] = f'/static/results/{scan_id}/tumor_mask_2d.png'
        
        if result.gradcam_heatmap is not None and result.gradcam_heatmap.size > 0:
            gradcam_path = output_dir / 'gradcam_heatmap.png'
            # Handle 2D or 3D gradcam
            if len(result.gradcam_heatmap.shape) == 3:
                gradcam_img = (result.gradcam_heatmap[:, :, 0] * 255).astype(np.uint8)
            else:
                gradcam_img = (result.gradcam_heatmap * 255).astype(np.uint8)
            Image.fromarray(gradcam_img).save(gradcam_path)
            output_files['gradcam_heatmap'] = f'/static/results/{scan_id}/gradcam_heatmap.png'
        
        if result.depth_map is not None and result.depth_map.size > 0:
            depth_path = output_dir / 'depth_map.png'
            # Handle 2D or 3D depth map
            if len(result.depth_map.shape) == 3:
                depth_img = (result.depth_map[:, :, 0] * 255).astype(np.uint8)
            else:
                depth_img = (result.depth_map * 255).astype(np.uint8)
            Image.fromarray(depth_img).save(depth_path)
            output_files['depth_map'] = f'/static/results/{scan_id}/depth_map.png'
        
        # Save 3D volumes as NIfTI
        if result.brain_volume_3d is not None and result.brain_volume_3d.size > 0:
            brain_nii_path = output_dir / f'{base_name}_brain_3d.nii.gz'
            brain_nii = nib.Nifti1Image(result.brain_volume_3d, affine=np.eye(4))
            nib.save(brain_nii, brain_nii_path)
            output_files['brain_nii'] = f'/static/results/{scan_id}/{base_name}_brain_3d.nii.gz'
        
        if result.tumor_volume_3d is not None and result.tumor_volume_3d.size > 0:
            tumor_nii_path = output_dir / f'{base_name}_tumor_3d.nii.gz'
            tumor_nii = nib.Nifti1Image(result.tumor_volume_3d.astype(np.float32), affine=np.eye(4))
            nib.save(tumor_nii, tumor_nii_path)
            output_files['tumor_nii'] = f'/static/results/{scan_id}/{base_name}_tumor_3d.nii.gz'
        
        # Copy mesh files if they exist
        if result.brain_mesh_path and result.brain_mesh_path.exists():
            import shutil
            dest_mesh = output_dir / result.brain_mesh_path.name
            shutil.copy2(result.brain_mesh_path, dest_mesh)
            output_files['brain_mesh'] = f'/static/results/{scan_id}/{result.brain_mesh_path.name}'
        
        if result.tumor_mesh_path and result.tumor_mesh_path.exists():
            import shutil
            dest_mesh = output_dir / result.tumor_mesh_path.name
            shutil.copy2(result.tumor_mesh_path, dest_mesh)
            output_files['tumor_mesh'] = f'/static/results/{scan_id}/{result.tumor_mesh_path.name}'
        
        # Save diffusion metadata if present
        if result.volume_source == 'diffusion' and result.metadata:
            metadata_path = output_dir / f'{base_name}_diffusion_metadata.json'
            with open(metadata_path, 'w') as f:
                json.dump(result.metadata, f, indent=2)
            output_files['diffusion_metadata'] = f'/static/results/{scan_id}/{base_name}_diffusion_metadata.json'
        
        # Build response
        response = {
            'status': result.status,
            'warnings': result.warnings,
            'disclaimer': '⚠️ RESEARCH/VISUALIZATION ONLY - NOT FOR CLINICAL DIAGNOSIS',
            'model_info': {
                'primary_model': 'ResNet-50',
                'primary_checkpoint': result.metadata.get('models', {}).get('primary', 'ResNet-50'),
                'medsam_used': use_medsam and result.segmentation_source == 'medsam',
                'diffusion_used': result.volume_source == 'diffusion',
                'refinement': result.metadata.get('models', {}).get('refinement'),
                'volume_backend': result.metadata.get('models', {}).get('volume_backend')
            },
            'explainability': {
                'bbox_source': result.bbox_source,
                'segmentation_source': result.segmentation_source,
                'volume_source': result.volume_source
            },
            'performance': {
                'inference_time_ms': result.inference_time_ms,
                'device_used': result.device_used
            },
            'outputs': output_files,
            'scan_id': scan_id
        }
        
        # Add synthetic volume warning if diffusion was used
        if result.volume_source == 'diffusion':
            response['synthetic_volume'] = True
            response['warnings'].insert(0, 
                '🔴 SYNTHETIC VOLUME: Generated by AI for demo purposes. NOT real MRI data. DO NOT use for medical decisions.'
            )
        
        return jsonify(response)
    
    except Exception as e:
        print(f"Error processing file: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'status': 'failed',
            'error': str(e),
            'disclaimer': '⚠️ RESEARCH/VISUALIZATION ONLY - NOT FOR CLINICAL DIAGNOSIS'
        }), 500

@app.route('/upload', methods=['POST'])
def upload_file():
    """Legacy endpoint - redirects to /api/analyze."""
    return analyze_mri()

@app.route('/download/<path:filename>')
def download_file(filename):
    """Download generated files"""
    # Try results folder first
    filepath = Path(app.config['RESULTS_FOLDER']) / filename
    if filepath.exists():
        return send_file(filepath, as_attachment=True)
    # Try uploads folder
    filepath = Path(app.config['UPLOAD_FOLDER']) / filename
    if filepath.exists():
        return send_file(filepath, as_attachment=True)
    return jsonify({'error': 'File not found'}), 404

if __name__ == '__main__':
    print("\n" + "="*80)
    print("🧠 3D BRAIN RECONSTRUCTION WEB APP")
    print("="*80)
    print("\nStarting server...")
    print("Open your browser and go to: http://localhost:5001")
    print("\nPress Ctrl+C to stop the server")
    print("="*80 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=5001)
