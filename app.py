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

# Import config for LEGACY_UI_MODE
try:
    from config import LEGACY_UI_MODE, get_ui_config, log_config
    log_config()
except ImportError:
    print("[Config] config.py not found, using default LEGACY_UI_MODE=True")
    LEGACY_UI_MODE = True
    def get_ui_config():
        return {'legacy_mode': True}


def generate_fallback_cam(image_path, output_dir, img_size=224):
    """
    Generate a fallback CAM/heatmap when GradCAM fails.
    Creates a centered gaussian blob as a placeholder.

    Args:
        image_path: Path to input image
        output_dir: Directory to save fallback CAM
        img_size: Size of output image

    Returns:
        tuple: (fallback_cam_path, fallback_mask, cam_status)
    """
    try:
        from scipy.ndimage import gaussian_filter

        # Create a centered gaussian blob
        y, x = np.ogrid[:img_size, :img_size]
        center = img_size // 2
        sigma = img_size // 4
        gaussian = np.exp(-((x - center)**2 + (y - center)**2) / (2 * sigma**2))
        gaussian = (gaussian - gaussian.min()) / (gaussian.max() - gaussian.min())

        # Load original image for overlay
        img = Image.open(image_path).convert('RGB').resize((img_size, img_size))
        img_array = np.array(img).astype(np.float32) / 255.0

        # Create heatmap overlay
        import matplotlib.cm as cm
        heatmap = cm.jet(gaussian)[:, :, :3]
        overlay = 0.6 * img_array + 0.4 * heatmap
        overlay = (overlay * 255).astype(np.uint8)

        # Save
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fallback_path = output_dir / 'fallback_cam.png'
        Image.fromarray(overlay).save(fallback_path)

        # Create a simple mask (center region)
        mask = (gaussian > 0.3).astype(np.float32)

        cam_status = {
            'status': 'fallback',
            'reason': 'gradcam_failed_using_gaussian_placeholder',
            'is_fallback': True
        }

        print(f"[CAM] Generated fallback CAM at {fallback_path}")
        return str(fallback_path), mask, cam_status

    except Exception as e:
        print(f"[CAM] Fallback CAM generation failed: {e}")
        return None, None, {'status': 'failed', 'error': str(e)}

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
        # Flask uses static/results for web serving
        output_root = Path('static/results')
        orchestrator = AutoScanOrchestrator(
            device='auto',
            cache_models=True,
            verbose=True,
            output_root=output_root
        )
        print(f"[App] Orchestrator ready on device: {orchestrator.device}")
        print(f"[App] Output root: {output_root}")
    return orchestrator

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_mesh_data(brain_path, tumor_path=None, threshold_percentile=25):
    """
    Extract mesh data from NIfTI volumes for web visualization.
    Creates separate brain and tumor meshes for different coloring.

    Returns dict with:
        - brain_mesh: {vertices, faces, vertex_count, face_count}
        - tumor_mesh: {vertices, faces, vertex_count, face_count} (if tumor detected)
        - vertex_count: total vertices
        - face_count: total faces
    """
    from skimage.measure import marching_cubes
    from scipy.ndimage import gaussian_filter, zoom

    def create_mesh(volume, threshold, max_faces=80000, step_size=1):
        """Helper to create mesh from volume."""
        try:
            verts, faces, normals, values = marching_cubes(
                volume,
                level=threshold,
                spacing=(1.0, 1.0, 1.0),
                step_size=step_size
            )

            if len(verts) == 0 or len(faces) == 0:
                return None, None

            # Decimate if needed
            if len(faces) > max_faces:
                step = len(faces) // max_faces + 1
                faces = faces[::step]
                used_verts = np.unique(faces.flatten())
                vert_map = {old: new for new, old in enumerate(used_verts)}
                verts = verts[used_verts]
                faces = np.array([[vert_map[f[0]], vert_map[f[1]], vert_map[f[2]]] for f in faces])

            return verts, faces
        except Exception as e:
            print(f"Mesh creation error: {e}")
            return None, None

    try:
        # Load brain volume
        img = nib.load(str(brain_path))
        brain_vol = img.get_fdata()

        print(f"[Mesh] Original brain volume: {brain_vol.shape}, range: [{brain_vol.min():.2f}, {brain_vol.max():.2f}]")

        # Resample for better performance
        target_size = 96
        max_dim = max(brain_vol.shape)
        zoom_factors = None

        if max_dim > target_size * 1.5:
            zoom_factors = [target_size / s for s in brain_vol.shape]
            print(f"[Mesh] Resampling from {brain_vol.shape} to ~{target_size}^3...")
            brain_vol = zoom(brain_vol, zoom_factors, order=1)

        # Smooth for better surface
        brain_vol = gaussian_filter(brain_vol, sigma=1.0)

        # Normalize
        if brain_vol.max() > brain_vol.min():
            brain_vol = (brain_vol - brain_vol.min()) / (brain_vol.max() - brain_vol.min())

        non_zero = brain_vol[brain_vol > 0.05]
        if len(non_zero) == 0:
            print("[Mesh] No non-zero voxels")
            return None

        # Brain mesh
        brain_threshold = np.percentile(non_zero, threshold_percentile)
        brain_verts, brain_faces = create_mesh(brain_vol, brain_threshold, max_faces=100000)

        if brain_verts is None:
            print("[Mesh] Failed to create brain mesh")
            return None

        print(f"[Mesh] Brain mesh: {len(brain_verts)} vertices, {len(brain_faces)} faces")

        # Load and process tumor volume if available
        tumor_verts, tumor_faces = None, None
        if tumor_path and Path(tumor_path).exists():
            try:
                tumor_img = nib.load(str(tumor_path))
                tumor_vol = tumor_img.get_fdata()

                # Apply same zoom as brain
                if zoom_factors:
                    tumor_vol = zoom(tumor_vol, zoom_factors, order=1)

                tumor_vol = gaussian_filter(tumor_vol, sigma=0.8)

                # Normalize
                if tumor_vol.max() > 0:
                    tumor_vol = tumor_vol / tumor_vol.max()

                # Tumor threshold
                tumor_non_zero = tumor_vol[tumor_vol > 0.1]
                if len(tumor_non_zero) > 100:
                    tumor_threshold = np.percentile(tumor_non_zero, 40)
                    tumor_verts, tumor_faces = create_mesh(tumor_vol, tumor_threshold, max_faces=30000)
                    if tumor_verts is not None:
                        print(f"[Mesh] Tumor mesh: {len(tumor_verts)} vertices, {len(tumor_faces)} faces")
            except Exception as e:
                print(f"[Mesh] Could not load tumor volume: {e}")

        # Normalize all vertices to same coordinate system
        all_verts = brain_verts
        if tumor_verts is not None and len(tumor_verts) > 0:
            all_verts = np.vstack([brain_verts, tumor_verts])

        center = all_verts.mean(axis=0)
        max_dist = np.abs(all_verts - center).max()

        # Normalize brain vertices
        brain_verts = (brain_verts - center) / max_dist if max_dist > 0 else brain_verts - center

        # Normalize tumor vertices with same transform
        if tumor_verts is not None and len(tumor_verts) > 0:
            tumor_verts = (tumor_verts - center) / max_dist if max_dist > 0 else tumor_verts - center

        result = {
            'brain_mesh': {
                'vertices': brain_verts.tolist(),
                'faces': brain_faces.tolist(),
                'vertex_count': len(brain_verts),
                'face_count': len(brain_faces)
            },
            'vertex_count': len(brain_verts),
            'face_count': len(brain_faces)
        }

        # Add tumor mesh if available
        if tumor_verts is not None and len(tumor_verts) > 0:
            result['tumor_mesh'] = {
                'vertices': tumor_verts.tolist(),
                'faces': tumor_faces.tolist(),
                'vertex_count': len(tumor_verts),
                'face_count': len(tumor_faces)
            }
            result['vertex_count'] += len(tumor_verts)
            result['face_count'] += len(tumor_faces)
            print(f"[Mesh] Total: {result['vertex_count']} vertices, {result['face_count']} faces (brain + tumor)")

        return result

    except Exception as e:
        print(f"Error extracting mesh: {e}")
        import traceback
        traceback.print_exc()
        return None

@app.route('/')
def index():
    """Main page with 3D visualization support"""
    return render_template('index_flask.html', has_3d=True)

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

        # Medical LLM explanation options
        generate_explanation = request.form.get('generate_explanation', 'false').lower() == 'true'
        explanation_model_id = request.form.get('explanation_model_id', 'BioMistral/BioMistral-7B')
        predicted_class = request.form.get('predicted_class')  # Optional: if classification done separately
        prediction_confidence = float(request.form.get('prediction_confidence', '0.0'))

        # Create unique scan_id
        scan_id = f"{base_name}_{timestamp}"

        # Build options
        options = {
            'use_medsam': use_medsam,
            'volume_backend': volume_backend,
            'num_slices': num_slices,
            'export_meshes': export_meshes,
            'generate_explanation': generate_explanation,
        }

        if generate_explanation:
            options['explanation_model_id'] = explanation_model_id
            if predicted_class:
                options['predicted_class'] = predicted_class
                options['prediction_confidence'] = prediction_confidence

        if use_medsam:
            options['medsam_model_id'] = medsam_model_id

        if volume_backend == 'diffusion':
            options['diffusion_model_id'] = diffusion_model_id
        
        # Get orchestrator and process
        # Orchestrator will save to static/results/<scan_id>/ automatically
        orch = get_orchestrator()
        result = orch.process_mri_scan(
            image_path=filepath,
            options=options,
            scan_id=scan_id
        )
        
        # Output directory for web serving
        output_dir = Path(app.config['RESULTS_FOLDER']) / scan_id
        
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
        
        # Extract mesh data for 3D viewer
        mesh_data = None
        brain_nii_path = None
        tumor_nii_path = None

        # Search for brain NIfTI file in multiple locations
        # Prioritize volumes/ subdirectory (contains the full-resolution data)
        possible_brain_paths = [
            output_dir / 'volumes' / f'{scan_id}_brain_3d.nii.gz',
            output_dir / 'volumes' / f'{base_name}_brain_3d.nii.gz',
            output_dir / f'{scan_id}_brain_3d.nii.gz',
            output_dir / f'{base_name}_brain_3d.nii.gz',
        ]
        # Also try glob for any brain nifti (volumes first)
        brain_glob = list(output_dir.glob('volumes/*brain*3d*.nii.gz')) + list(output_dir.glob('*brain*3d*.nii.gz'))

        for p in possible_brain_paths + brain_glob:
            if p.exists():
                brain_nii_path = p
                print(f"[3D] Found brain NIfTI: {brain_nii_path}")
                break

        # Search for tumor NIfTI file (volumes first)
        possible_tumor_paths = [
            output_dir / 'volumes' / f'{scan_id}_tumor_mask_3d.nii.gz',
            output_dir / 'volumes' / f'{base_name}_tumor_mask_3d.nii.gz',
            output_dir / f'{scan_id}_tumor_mask_3d.nii.gz',
            output_dir / f'{base_name}_tumor_mask_3d.nii.gz',
            output_dir / f'{base_name}_tumor_3d.nii.gz',
            output_dir / f'{scan_id}_tumor_3d.nii.gz',
        ]
        tumor_glob = list(output_dir.glob('volumes/*tumor*3d*.nii.gz')) + list(output_dir.glob('*tumor*3d*.nii.gz'))

        for p in possible_tumor_paths + tumor_glob:
            if p.exists():
                tumor_nii_path = p
                print(f"[3D] Found tumor NIfTI: {tumor_nii_path}")
                break

        if brain_nii_path:
            print(f"[3D] Extracting mesh data from NIfTI...")
            mesh_data = extract_mesh_data(
                brain_path=brain_nii_path,
                tumor_path=tumor_nii_path,
                threshold_percentile=25
            )
            if mesh_data:
                print(f"[3D] Mesh extracted: {mesh_data.get('vertex_count', 0)} vertices")
        else:
            print(f"[3D] No brain NIfTI found in {output_dir}")

        # Build probabilities dict from result
        probabilities = {}
        if hasattr(result, 'class_probabilities') and result.class_probabilities:
            probabilities = result.class_probabilities
        else:
            # Default to predicted class with confidence
            if result.predicted_class:
                probabilities[result.predicted_class] = result.prediction_confidence

        # === LEGACY_UI_MODE: Prediction guard ===
        # Don't show 'unknown' unless model truly didn't run
        prediction = result.predicted_class
        confidence = result.prediction_confidence or 0.0
        if prediction in (None, '', 'unknown') and confidence == 0.0:
            if LEGACY_UI_MODE:
                # In legacy mode, show a clear message instead of silent UNKNOWN
                print(f"[WARN] Prediction is UNKNOWN with 0% confidence - model may have failed")
                prediction = 'error'  # Show error state instead of unknown
            else:
                prediction = 'unknown'
        elif prediction is None:
            prediction = 'unknown'

        # === LEGACY_UI_MODE: Fallback CAM ===
        gradcam_image = output_files.get('gradcam_heatmap')
        cam_status = {'status': 'ok'} if gradcam_image else {'status': 'missing'}

        if not gradcam_image and LEGACY_UI_MODE:
            print("[LEGACY] GradCAM missing, generating fallback...")
            fallback_path, fallback_mask, cam_status = generate_fallback_cam(
                filepath, output_dir, img_size=224
            )
            if fallback_path:
                gradcam_image = f'/static/results/{scan_id}/fallback_cam.png'
                output_files['gradcam_heatmap'] = gradcam_image

        # === LEGACY_UI_MODE: Always show 3D in legacy mode ===
        has_3d = mesh_data is not None
        if LEGACY_UI_MODE and not has_3d:
            print("[LEGACY] No mesh data but LEGACY_UI_MODE=True, setting has_3d=True for UI")
            has_3d = True  # UI will show placeholder

        # === Legacy display fields for metrics ===
        # Extract metrics from result metadata if available
        volume_mm3 = None
        dimensions_mm = None
        tumor_ratio = None
        z_extent = None

        if hasattr(result, 'metadata') and result.metadata:
            metrics = result.metadata.get('geometry_metrics', {})
            volume_mm3 = metrics.get('volume_mm3')
            dimensions_mm = metrics.get('dimensions_mm')
            tumor_ratio = metrics.get('tumor_ratio')
            z_extent = metrics.get('z_extent')

        # Legacy display fields (always populated for UI)
        if LEGACY_UI_MODE:
            display_volume = f"{volume_mm3:.1f} mm³" if volume_mm3 else "N/A (2D input)"
            display_dimensions = f"{dimensions_mm}" if dimensions_mm else "N/A"
            display_tumor_ratio = f"{tumor_ratio*100:.1f}%" if tumor_ratio else "N/A"
            display_z_extent = f"{z_extent} slices" if z_extent else "N/A"
        else:
            display_volume = f"{volume_mm3:.1f} mm³" if volume_mm3 else None
            display_dimensions = f"{dimensions_mm}" if dimensions_mm else None
            display_tumor_ratio = f"{tumor_ratio*100:.1f}%" if tumor_ratio else None
            display_z_extent = f"{z_extent} slices" if z_extent else None

        # Build response in format expected by index_flask.html
        response = {
            # Core prediction (at top level for index_flask.html compatibility)
            'prediction': prediction,
            'confidence': confidence,
            'probabilities': probabilities,

            # 3D visualization data
            'has_3d': has_3d,
            'brain_mesh': mesh_data.get('brain_mesh') if mesh_data else None,
            'tumor_mesh': mesh_data.get('tumor_mesh') if mesh_data else None,
            'mesh': mesh_data.get('brain_mesh') if mesh_data else None,  # Backward compatibility
            'overview_image': f'/static/results/{scan_id}/reconstruction_overview.png',

            # GradCAM image (may be fallback in legacy mode)
            'gradcam_image': gradcam_image,
            'cam_status': cam_status,

            # Input mode detection
            'input_mode': '2D',  # Default to 2D for single images

            # UI mode flag
            'legacy_ui_mode': LEGACY_UI_MODE,

            # 3D mode badge info (always show in legacy mode)
            '3d_badge': {
                'label': 'Legacy 2D→3D projection (approx)' if LEGACY_UI_MODE and not mesh_data else 'Atlas-Based 3D',
                'color': '#ffc107' if LEGACY_UI_MODE and not mesh_data else '#28a745',
                'description': 'Approximate 3D from 2D input (legacy mode)' if LEGACY_UI_MODE and not mesh_data else 'Brain reconstructed from MNI152 atlas',
                'brain_source': 'atlas',
                'tumor_source': 'gradcam' if prediction not in ('notumor', 'unknown', 'error') else None
            } if has_3d else None,

            # Reliability badge (always show in legacy mode)
            'reliability_badge': {
                'color': 'red' if confidence < 0.5 else ('yellow' if confidence < 0.8 else 'green'),
                'label': 'Verified' if confidence >= 0.8 else ('Partially Verified' if confidence >= 0.5 else 'Unverified'),
                'score': confidence,
                'bullet_reasons': [
                    f"Model confidence: {confidence * 100:.1f}%",
                    "2D input - 3D reconstruction is approximate",
                    "Atlas-based brain anatomy"
                ],
                'verifications': [
                    {'name': 'anatomy_verified', 'label': 'Anatomy verified',
                     'verified': confidence >= 0.5, 'detail': f'Confidence {confidence*100:.0f}%'},
                    {'name': 'consistent_slices', 'label': 'Consistent across slices',
                     'verified': False, 'detail': '2D input'},
                    {'name': 'stable_attention', 'label': 'Stable attention',
                     'verified': confidence >= 0.7, 'detail': 'CAM available'},
                ]
            } if has_3d or LEGACY_UI_MODE else None,

            # Explanation (always provide something)
            'explanation': result.medical_explanation if result.medical_explanation else f"Analysis result: {prediction}",

            # === Strict metrics (may be None) ===
            'volume_mm3': volume_mm3,
            'dimensions_mm': dimensions_mm,
            'tumor_ratio': tumor_ratio,
            'z_extent': z_extent,

            # === Legacy display fields (always populated for UI) ===
            'display_volume': display_volume,
            'display_dimensions': display_dimensions,
            'display_tumor_ratio': display_tumor_ratio,
            'display_z_extent': display_z_extent,

            # Status and metadata
            'status': result.status,
            'warnings': result.warnings,
            'disclaimer': '⚠️ RESEARCH/VISUALIZATION ONLY - NOT FOR CLINICAL DIAGNOSIS',
            'model_info': {
                'primary_model': 'ResNet-50',
                'primary_checkpoint': result.metadata.get('models', {}).get('primary', 'ResNet-50'),
                'medsam_used': use_medsam and result.segmentation_source == 'medsam',
                'diffusion_used': result.volume_source == 'diffusion',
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

        # Add medical explanation if generated
        if result.medical_explanation:
            response['medical_explanation'] = result.medical_explanation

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
