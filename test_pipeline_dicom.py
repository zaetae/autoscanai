#!/usr/bin/env python3
"""
Test AutoScanAI Pipeline with DICOM Samples

Runs brain MRI DICOM samples through the tumor detection pipeline.
"""

import sys
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

DICOM_DIR = Path(__file__).parent / 'sample_data' / 'dicom_samples'
OUTPUT_DIR = Path(__file__).parent / 'sample_data' / 'pipeline_output'


def test_pipeline_with_dicoms(num_samples=5):
    """Test the pipeline with DICOM samples."""
    print("\n" + "#"*60)
    print("# AutoScanAI Pipeline Test with DICOM Samples")
    print("#"*60)

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Import required modules
    try:
        import pydicom
        import cv2
        import torch
        from dicom_loader import DICOMLoader
        print(f"\n✓ All imports successful")
        print(f"  PyTorch: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return 1

    # Find MR brain scans
    loader = DICOMLoader(verbose=False)

    def is_dicom_file(filepath):
        try:
            with open(filepath, 'rb') as f:
                f.seek(128)
                return f.read(4) == b'DICM'
        except:
            return False

    # Get all DICOM files recursively
    all_dicoms = []
    for f in DICOM_DIR.rglob('*'):
        if f.is_file() and is_dicom_file(f):
            all_dicoms.append(f)

    # Filter for MR modality
    mr_files = []
    for dcm_path in all_dicoms:
        try:
            ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)
            if getattr(ds, 'Modality', '') == 'MR':
                mr_files.append(dcm_path)
        except:
            pass

    print(f"\nFound {len(mr_files)} MR DICOM files")

    # Select diverse samples
    samples_to_test = []

    # Priority: MRBRAIN.DCM (known brain scan)
    mrbrain = DICOM_DIR / 'MRBRAIN.DCM'
    if mrbrain.exists():
        samples_to_test.append(mrbrain)

    # Add samples from different series
    series_samples = {}
    for f in mr_files:
        series_key = f.parent.name
        if series_key not in series_samples:
            series_samples[series_key] = f

    for key, f in list(series_samples.items())[:num_samples - len(samples_to_test)]:
        if f not in samples_to_test:
            samples_to_test.append(f)

    print(f"Testing {len(samples_to_test)} samples:\n")

    # Try to import the orchestrator or classifier
    classifier = None
    try:
        from app_orchestrator import AutoScanOrchestrator
        orchestrator = AutoScanOrchestrator()
        print("✓ AutoScanOrchestrator loaded")
        use_orchestrator = True
    except Exception as e:
        print(f"⚠ Could not load orchestrator: {e}")
        use_orchestrator = False

        # Try loading just the classifier
        try:
            from classifier import BrainTumorClassifier
            classifier = BrainTumorClassifier()
            print("✓ BrainTumorClassifier loaded")
        except Exception as e2:
            print(f"⚠ Could not load classifier: {e2}")

    # Process each sample
    results = []
    for i, dcm_path in enumerate(samples_to_test, 1):
        print(f"\n{'='*60}")
        print(f"Sample {i}/{len(samples_to_test)}: {dcm_path.name}")
        print(f"  Path: {dcm_path.relative_to(DICOM_DIR)}")
        print('='*60)

        try:
            # Load and convert DICOM
            image, metadata = loader.load_file(dcm_path)
            print(f"  Loaded: {image.shape}, range [{image.min():.3f}, {image.max():.3f}]")
            print(f"  Modality: {metadata.modality}")
            print(f"  Pixel Spacing: {metadata.pixel_spacing}")

            # Convert to pipeline format
            pipeline_img = loader.to_pipeline_format(image, target_size=(224, 224))
            print(f"  Pipeline format: {pipeline_img.shape}")

            # Save as PNG for pipeline input
            png_path = OUTPUT_DIR / f"sample_{i}_{dcm_path.stem}.png"
            img_uint8 = (pipeline_img * 255).astype(np.uint8)
            cv2.imwrite(str(png_path), img_uint8)
            print(f"  Saved: {png_path.name}")

            # Run through orchestrator pipeline
            if use_orchestrator:
                try:
                    print(f"\n  Running full pipeline...")
                    scan_result = orchestrator.process_mri_scan(
                        str(png_path),
                        options={
                            'export_meshes': False,  # Skip mesh for speed
                            'generate_explanation': False,  # Skip LLM
                        }
                    )

                    print(f"  Classification Result:")
                    print(f"    Prediction: {scan_result.predicted_class or 'N/A'}")
                    print(f"    Confidence: {scan_result.prediction_confidence:.1%}")
                    print(f"    Status: {scan_result.status}")
                    print(f"    Inference time: {scan_result.inference_time_ms:.0f}ms")

                    if scan_result.gradcam_heatmap is not None:
                        print(f"    GradCAM: generated ({scan_result.gradcam_heatmap.shape})")

                    if scan_result.warnings:
                        print(f"    Warnings: {'; '.join(scan_result.warnings[:3])}")

                    results.append({
                        'file': dcm_path.name,
                        'prediction': scan_result.predicted_class or 'N/A',
                        'confidence': scan_result.prediction_confidence,
                        'status': scan_result.status,
                        'inference_ms': scan_result.inference_time_ms
                    })
                except Exception as e:
                    print(f"  ⚠ Pipeline failed: {e}")
                    import traceback
                    traceback.print_exc()
                    results.append({
                        'file': dcm_path.name,
                        'status': 'pipeline_error',
                        'error': str(e)
                    })
            else:
                results.append({
                    'file': dcm_path.name,
                    'status': 'converted',
                    'output': str(png_path)
                })

        except Exception as e:
            print(f"  ✗ Error: {e}")
            results.append({
                'file': dcm_path.name,
                'status': 'error',
                'error': str(e)
            })

    # Summary
    print("\n" + "#"*60)
    print("# PIPELINE TEST SUMMARY")
    print("#"*60)

    success = sum(1 for r in results if r['status'] in ('success', 'converted', 'partial'))
    print(f"\nProcessed: {success}/{len(results)} samples successfully")

    predictions = [r for r in results if r.get('prediction') and r['prediction'] != 'N/A']
    if predictions:
        print("\nClassification Results:")
        for r in predictions:
            conf = r.get('confidence', 0)
            time_ms = r.get('inference_ms', 0)
            print(f"  {r['file']}: {r['prediction']} ({conf:.1%}) [{time_ms:.0f}ms]")

    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"PNG files ready for web UI testing")

    return 0 if success > 0 else 1


if __name__ == '__main__':
    sys.exit(test_pipeline_with_dicoms(num_samples=5))
