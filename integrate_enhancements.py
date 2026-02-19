#!/usr/bin/env python3
"""
Integration script to add enhanced features to app_flask.py

This script modifies app_flask.py to:
1. Add per-model prediction support (ResNet-18, ResNet-50, Ensemble)
2. Serve enhanced UI with visualization
3. Add API routes for model info and debug stats
"""

import sys
from pathlib import Path


def integrate_enhancements():
    """Apply enhancements to app_flask.py"""

    app_file = Path('app_flask.py')
    if not app_file.exists():
        print(f"Error: {app_file} not found!")
        return False

    print("Reading app_flask.py...")
    with open(app_file, 'r') as f:
        content = f.read()

    # Check if already integrated
    if 'ModelPredictor' in content:
        print("⚠ Enhancements already integrated!")
        return True

    print("Applying enhancements...")

    # 1. Add imports after existing imports (after line ~200)
    import_section = """
# Enhanced prediction support
try:
    from src.model_prediction import ModelPredictor
    from src.enhanced_routes import register_enhanced_routes
    import src.model_viz_generator as viz_gen
    HAS_ENHANCED_PREDICTION = True
except ImportError:
    HAS_ENHANCED_PREDICTION = False
    print("Warning: Enhanced prediction modules not found")
"""

    # Find a good place to insert (after other imports)
    insertion_point = content.find('# Flask app\napp = Flask(__name__)')
    if insertion_point == -1:
        insertion_point = content.find('app = Flask(__name__)')

    if insertion_point > 0:
        content = content[:insertion_point] + import_section + '\n\n' + content[insertion_point:]
        print("✓ Added imports")

    # 2. Add model predictor initialization (after model loading)
    predictor_code = """

# Enhanced model predictor
_global_predictor = None

def get_model_predictor():
    '''Get or create global ModelPredictor instance.'''
    global _global_predictor
    if _global_predictor is None and HAS_ENHANCED_PREDICTION:
        _global_predictor = ModelPredictor(device=str(DEVICE))

        # Add available models
        if 'model_maxwell' in globals() and model_maxwell is not None:
            _global_predictor.add_model('resnet18', model_maxwell,
                                       T_max if 'T_max' in globals() else 1.0)

        # Try to load resnet50 if checkpoint exists
        try:
            resnet50_ckpt = get_checkpoint_path(purpose='tumor_4class', backbone='resnet50')
            if resnet50_ckpt.exists():
                resnet50_model, T_resnet50, _ = load_model(
                    resnet50_ckpt, num_classes=4, device=str(DEVICE)
                )
                _global_predictor.add_model('resnet50', resnet50_model, T_resnet50)
                logger.info(f"✓ ResNet-50 model loaded")
        except Exception as e:
            logger.warning(f"Could not load ResNet-50: {e}")

    return _global_predictor
"""

    # Find model loading section
    model_section = content.find('# ============= MODEL CODE')
    if model_section > 0:
        # Find end of model loading (before routes)
        route_section = content.find('@app.route(\'/health\')')
        if route_section > 0:
            content = content[:route_section] + predictor_code + '\n' + content[route_section:]
            print("✓ Added model predictor")

    # 3. Modify index route to use enhanced template
    index_route_old = """@app.route('/')
def index():
    return render_template('index_flask.html', has_3d=HAS_3D)"""

    index_route_new = """@app.route('/')
def index():
    # Try enhanced template first, fallback to original
    template_name = 'index_enhanced.html' if Path('templates/index_enhanced.html').exists() else 'index_flask.html'
    return render_template(template_name, has_3d=HAS_3D)

@app.route('/classic')
def index_classic():
    '''Classic UI'''
    return render_template('index_flask.html', has_3d=HAS_3D)"""

    content = content.replace(index_route_old, index_route_new)
    print("✓ Updated index route")

    # 4. Add enhanced routes registration (before if __name__)
    enhanced_routes_code = """
# Register enhanced routes
if HAS_ENHANCED_PREDICTION:
    try:
        predictor = get_model_predictor()
        app = register_enhanced_routes(app, predictor)
        logger.info("✓ Enhanced routes registered")

        # Generate visualizations if needed
        viz_dir = Path('static/viz')
        if not (viz_dir / 'architecture_comparison.png').exists():
            logger.info("Generating visualizations...")
            viz_dir.mkdir(parents=True, exist_ok=True)
            viz_gen.generate_architecture_comparison(viz_dir / 'architecture_comparison.png')
            viz_gen.generate_training_metrics_comparison(viz_dir / 'training_metrics.png')
            viz_gen.generate_performance_summary(viz_dir / 'performance_summary.png')
            logger.info("✓ Visualizations generated")
    except Exception as e:
        logger.warning(f"Could not register enhanced routes: {e}")

"""

    main_section = content.find('if __name__ == \'__main__\':')
    if main_section > 0:
        content = content[:main_section] + enhanced_routes_code + '\n' + content[main_section:]
        print("✓ Added enhanced routes registration")

    # Write modified file
    backup_file = Path('app_flask_backup.py')
    print(f"Creating backup: {backup_file}")
    with open(backup_file, 'w') as f:
        f.write(open(app_file).read())

    print(f"Writing enhanced {app_file}...")
    with open(app_file, 'w') as f:
        f.write(content)

    print("\n" + "="*60)
    print("✓ Integration complete!")
    print("="*60)
    print("\nChanges made:")
    print("  1. Added ModelPredictor and enhanced routes")
    print("  2. Index route now uses index_enhanced.html")
    print("  3. Added /classic route for original UI")
    print("  4. Added API routes: /api/model/info, /api/gradcam/examples")
    print(f"\nBackup saved to: {backup_file}")
    print("\nNext steps:")
    print("  1. Restart the Flask server")
    print("  2. Visit http://localhost:5001 for enhanced UI")
    print("  3. Visit http://localhost:5001/classic for original UI")
    print("="*60)

    return True


if __name__ == '__main__':
    success = integrate_enhancements()
    sys.exit(0 if success else 1)
