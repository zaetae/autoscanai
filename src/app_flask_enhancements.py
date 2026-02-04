"""
Enhancements to add to app_flask.py for per-model predictions.

This module provides the modifications needed to support:
1. Per-model prediction selection (ResNet-18, ResNet-50, Ensemble)
2. Enhanced UI with model architecture visualization
3. Debug panel with tensor statistics
4. Confidence and reliability display

To integrate, add these imports and modifications to app_flask.py
"""

# =============================================================================
# ADDITION 1: Import enhanced modules
# =============================================================================
# Add these imports at the top of app_flask.py after existing imports:

"""
from src.model_prediction import ModelPredictor
from src.enhanced_routes import register_enhanced_routes
import src.model_viz_generator as viz_gen
"""

# =============================================================================
# ADDITION 2: Initialize model predictor (after model loading section)
# =============================================================================

ENHANCED_PREDICTION_CODE = """
# Enhanced prediction with per-model selection
global_model_predictor = None

def get_model_predictor():
    '''Get or create global ModelPredictor instance.'''
    global global_model_predictor
    if global_model_predictor is None:
        global_model_predictor = ModelPredictor(device=str(DEVICE))

        # Add available models
        if model_maxwell is not None:
            global_model_predictor.add_model('resnet18', model_maxwell, T_max)
            logger.info(f"Added resnet18 model (T={T_max:.4f})")

        # Try to load resnet50 if available
        try:
            from src.model_factory import get_checkpoint_path, load_model
            resnet50_ckpt = get_checkpoint_path(purpose='tumor_4class', backbone='resnet50')
            if resnet50_ckpt.exists():
                resnet50_model, T_resnet50, _ = load_model(
                    resnet50_ckpt, num_classes=4, device=str(DEVICE)
                )
                global_model_predictor.add_model('resnet50', resnet50_model, T_resnet50)
                logger.info(f"Added resnet50 model (T={T_resnet50:.4f})")
        except Exception as e:
            logger.warning(f"Could not load resnet50 model: {e}")

    return global_model_predictor
"""

# =============================================================================
# ADDITION 3: Modified upload route handler
# =============================================================================

MODIFIED_UPLOAD_HANDLER = """
@app.route('/upload', methods=['POST'])
def upload_file_enhanced():
    '''Handle MRI upload with model selection support.'''

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    # Get model selection from request
    model_choice = request.form.get('model', 'ensemble').lower()
    cam_source = request.form.get('cam_source', model_choice).lower()

    # Supported choices: 'resnet18', 'resnet50', 'ensemble'
    if model_choice not in ['resnet18', 'resnet50', 'ensemble']:
        model_choice = 'ensemble'

    logger.info(f"Processing with model: {model_choice}, CAM source: {cam_source}")

    try:
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        output_name = Path(filename).stem
        output_dir = Path(app.config['OUTPUT_FOLDER']) / output_name
        output_dir.mkdir(exist_ok=True)

        # Get model predictor
        predictor = get_model_predictor()

        # Load and preprocess image
        img_L = Image.open(filepath).convert("L")
        x = preprocess(img_L).unsqueeze(0).to(DEVICE)

        # Run prediction based on model choice
        if model_choice == 'ensemble':
            # Use existing ensemble logic
            prediction_results = run_prediction_pipeline(
                Path(filepath),
                grounded=False,
                output_dir=output_dir,
                cam_source=cam_source,
                consensus_mode='and',
                debug=True,  # Always include debug info
            )
        else:
            # Use single model prediction
            pred_result = predictor.predict_single(
                model_choice, x, CLASS_NAMES
            )

            # Run GradCAM with selected model
            prediction_results = {
                'prediction': pred_result['prediction'],
                'confidence': pred_result['confidence'],
                'probabilities': pred_result['probabilities'],
                'entropy': pred_result['entropy'],
                'model_used': pred_result['model'],
                'temperature': pred_result['temperature'],
                'gradcam_path': None,  # Will be generated below
            }

            # Generate GradCAM for this specific model
            if HAS_GRADCAM:
                try:
                    cam_model, _ = predictor.get_model_for_cam(model_choice)
                    pred_idx = CLASS_NAMES.index(pred_result['prediction'])

                    # Enable gradients for CAM
                    for p in cam_model.parameters():
                        p.requires_grad_(True)

                    x_for_cam = x.detach().clone().requires_grad_(True)

                    # Get target layer
                    from src.cam_layer_utils import get_cam_target_layer
                    target_layer, target_layer_name = get_cam_target_layer(
                        cam_model, backbone=model_choice, use_block=True
                    )

                    # Generate CAM
                    from pytorch_grad_cam import GradCAM
                    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

                    targets = [ClassifierOutputTarget(pred_idx)]
                    with GradCAM(model=cam_model, target_layers=[target_layer]) as cam:
                        grayscale_cam = cam(input_tensor=x_for_cam, targets=targets)[0]

                    # Save CAM overlay
                    from pytorch_grad_cam.utils.image import show_cam_on_image
                    img_resized = img_L.resize((IMG_SIZE, IMG_SIZE))
                    base_rgb01 = pil_to_rgb01(img_resized)

                    cam_overlay = show_cam_on_image(base_rgb01, grayscale_cam, use_rgb=True)
                    cam_filename = f"{output_name}_gradcam_{model_choice}.png"
                    cam_path = output_dir / cam_filename
                    Image.fromarray(cam_overlay).save(cam_path)

                    prediction_results['gradcam_path'] = f"/static/outputs/{output_name}/{cam_filename}"
                    prediction_results['cam_target_layer'] = target_layer_name

                    logger.info(f"GradCAM generated for {model_choice}")

                except Exception as e:
                    logger.error(f"GradCAM generation failed: {e}")

        # Add model info to response
        response = {
            'success': True,
            'filename': filename,
            'model_choice': model_choice,
            'prediction': prediction_results['prediction'],
            'confidence': prediction_results['confidence'],
            'probabilities': prediction_results['probabilities'],
            'entropy': prediction_results.get('entropy', 0),
            'gradcam_image': prediction_results.get('gradcam_path'),
            'model_used': model_choice,
            'cam_source': cam_source,
            # Enhanced metrics
            'reliability': calculate_reliability(
                prediction_results['confidence'],
                prediction_results.get('entropy', 0)
            ),
            'debug_info': {
                'temperature': prediction_results.get('temperature', 1.0),
                'cam_layer': prediction_results.get('cam_target_layer', 'unknown'),
                'model_parameters': '11.2M' if model_choice == 'resnet18' else '23.5M' if model_choice == 'resnet50' else 'Multiple'
            }
        }

        return jsonify(response)

    except Exception as e:
        logger.error(f"Upload processing error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


def calculate_reliability(confidence, entropy):
    '''Calculate reliability badge based on confidence and entropy.'''
    if confidence > 0.85 and entropy < 0.5:
        return {
            'badge': 'HIGH',
            'color': '#28a745',
            'label': 'High Confidence',
            'warnings': []
        }
    elif confidence > 0.60 and entropy < 1.2:
        return {
            'badge': 'MEDIUM',
            'color': '#ffc107',
            'label': 'Medium Confidence',
            'warnings': ['Review recommended']
        }
    else:
        return {
            'badge': 'LOW',
            'color': '#dc3545',
            'label': 'Low Confidence',
            'warnings': ['Specialist review required', 'Do not rely on prediction alone']
        }
"""

# =============================================================================
# ADDITION 4: Register enhanced routes (add before if __name__ == '__main__')
# =============================================================================

REGISTER_ROUTES = """
# Register enhanced routes
try:
    app = register_enhanced_routes(app, get_model_predictor())
    logger.info("✓ Enhanced routes registered successfully")
except Exception as e:
    logger.warning(f"Could not register enhanced routes: {e}")

# Generate visualizations if they don't exist
viz_dir = Path('static/viz')
if not viz_dir.exists() or not (viz_dir / 'architecture_comparison.png').exists():
    try:
        logger.info("Generating model visualizations...")
        viz_gen.generate_architecture_comparison(viz_dir / 'architecture_comparison.png')
        viz_gen.generate_training_metrics_comparison(viz_dir / 'training_metrics.png')
        viz_gen.generate_performance_summary(viz_dir / 'performance_summary.png')
        logger.info("✓ Visualizations generated")
    except Exception as e:
        logger.warning(f"Could not generate visualizations: {e}")
"""

# =============================================================================
# Instructions for integration
# =============================================================================

INTEGRATION_INSTRUCTIONS = """
INTEGRATION STEPS:
==================

1. Add imports at top of app_flask.py (after existing imports)
2. Add get_model_predictor() function after model loading section (~line 300)
3. Replace or modify the /upload route to add model selection support
4. Add calculate_reliability() helper function
5. Add enhanced routes registration before if __name__ == '__main__'
6. Update index_flask.html template to include model selector UI

See the corresponding files:
- src/model_prediction.py - ModelPredictor class
- src/enhanced_routes.py - Additional API routes
- src/model_viz_generator.py - Visualization generation

The key change is adding a 'model' parameter to the upload form that can be:
- 'resnet18' - Use only ResNet-18
- 'resnet50' - Use only ResNet-50
- 'ensemble' - Use ensemble (default)
"""

if __name__ == '__main__':
    print(INTEGRATION_INSTRUCTIONS)
