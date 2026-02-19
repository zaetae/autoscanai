#!/usr/bin/env python3
"""
Demo: Volume Slice Validator
============================

Demonstrates z-slice extraction, similarity detection, and
extrusion artifact flagging for tumor volumes.

Run:
    python scripts/demo_slice_validator.py

Author: AutoScanAI Team
Date: January 2025
"""

import sys
from pathlib import Path
import numpy as np

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volume_slice_validator import (
    VolumeSliceValidator,
    MeshGenerationGate,
    HardGate,
    TumorDisplayConfig,
    validate_volume_slices,
    check_extrusion_artifact,
    get_tumor_display_config,
    apply_display_config_to_metadata,
    ArtifactSeverity,
    DEFAULT_DIAGNOSTIC_OPACITY,
    REDUCED_OPACITY_2D_PROJECTION,
)
from volume_io import load_tumor_volume, save_tumor_volume, TumorSource


def create_demo_volumes():
    """Create demo volumes for testing."""
    print("\n" + "=" * 60)
    print("CREATING DEMO VOLUMES")
    print("=" * 60)

    volumes = {}

    # 1. Real 3D spherical tumor
    print("\n1. Creating REAL 3D volume (spherical tumor)...")
    real_3d = np.zeros((64, 64, 32), dtype=np.float32)
    z, y, x = np.ogrid[:64, :64, :32]
    sphere = ((x - 16) ** 2 + (y - 32) ** 2 + (z - 32) ** 2) < 200
    real_3d[sphere] = 1.0
    volumes['real_3d'] = real_3d
    print(f"   Shape: {real_3d.shape}, Nonzero: {np.count_nonzero(real_3d)}")

    # 2. Extruded 2D volume (simulating single 2D CAM projection)
    print("\n2. Creating EXTRUDED 2D volume (simulating CAM projection)...")
    slice_2d = np.zeros((64, 64), dtype=np.float32)
    y, x = np.ogrid[:64, :64]
    circle = ((x - 32) ** 2 + (y - 32) ** 2) < 200
    slice_2d[circle] = 1.0
    extruded = np.stack([slice_2d] * 32, axis=-1)
    volumes['extruded'] = extruded
    print(f"   Shape: {extruded.shape}, Nonzero: {np.count_nonzero(extruded)}")

    # 3. Partially varying (SDF-like extrusion with falloff)
    print("\n3. Creating PARTIAL EXTRUSION (SDF-like with falloff)...")
    partial = np.zeros((64, 64, 32), dtype=np.float32)
    for z_idx in range(32):
        # Radius decreases away from center
        scale = 1.0 - abs(z_idx - 16) / 20
        scale = max(0.3, scale)
        y, x = np.ogrid[:64, :64]
        radius = 200 * scale
        circle = ((x - 32) ** 2 + (y - 32) ** 2) < radius
        partial[:, :, z_idx][circle] = scale
    volumes['partial'] = partial
    print(f"   Shape: {partial.shape}, Nonzero: {np.count_nonzero(partial)}")

    # 4. Noisy real 3D (with random variations per slice)
    print("\n4. Creating NOISY 3D volume (sphere with noise)...")
    np.random.seed(42)
    noisy = real_3d.copy()
    noisy += np.random.rand(*noisy.shape).astype(np.float32) * 0.1
    noisy = np.clip(noisy, 0, 1)
    volumes['noisy'] = noisy
    print(f"   Shape: {noisy.shape}, Range: [{noisy.min():.2f}, {noisy.max():.2f}]")

    return volumes


def demo_basic_validation(volumes, output_dir):
    """Demo basic validation on each volume."""
    print("\n" + "=" * 60)
    print("BASIC VALIDATION DEMO")
    print("=" * 60)

    results = {}
    for name, volume in volumes.items():
        print(f"\n--- Validating: {name} ---")
        result = validate_volume_slices(
            volume,
            output_dir=output_dir / name,
            prefix=name,
            num_slices=10,
            print_output=True,
        )
        results[name] = result

    return results


def demo_quick_check(volumes):
    """Demo quick artifact check."""
    print("\n" + "=" * 60)
    print("QUICK ARTIFACT CHECK")
    print("=" * 60)

    for name, volume in volumes.items():
        should_disable, severity = check_extrusion_artifact(volume)
        status = "❌ DISABLED" if should_disable else "✅ ENABLED"
        print(f"  {name:15s} -> {severity.value:8s} -> Mesh: {status}")


def demo_mesh_gating(volumes, output_dir):
    """Demo mesh generation gating."""
    print("\n" + "=" * 60)
    print("MESH GENERATION GATING DEMO")
    print("=" * 60)

    # Simulated mesh generation function
    def mock_mesh_generator(volume, method="marching_cubes"):
        return {
            "method": method,
            "vertices": 1000,
            "faces": 2000,
            "volume_shape": volume.shape,
        }

    gate = MeshGenerationGate(print_warnings=True)

    for name, volume in volumes.items():
        print(f"\n--- Processing: {name} ---")
        result = gate.validate_and_gate(
            volume,
            mock_mesh_generator,
            method="flying_edges",
            output_dir=output_dir / f"{name}_gated",
        )

        if result is not None:
            print(f"✅ Mesh generated: {result}")
        else:
            print(f"🚫 Mesh generation blocked")


def demo_hard_gate(volumes):
    """Demo hard gate functionality."""
    print("\n" + "=" * 60)
    print("HARD GATE DEMO - 2D PROJECTION DETECTION")
    print("=" * 60)

    gate = HardGate(print_warnings=False)

    for name, volume in volumes.items():
        print(f"\n--- {name} ---")
        config = gate.check(volume)

        print(f"  Label: {config.get_display_label()}")
        print(f"  Is diagnostic: {config.is_diagnostic}")
        print(f"  Is 2D projection: {config.is_2d_projection}")
        print(f"  Opacity: {config.opacity:.2f}")
        print(f"  Show z-extent: {config.show_z_extent}")
        print(f"  Show volume mm³: {config.show_volume_mm3}")
        print(f"  Show mesh: {config.show_mesh}")

        if config.reliability_warning:
            print(f"  Warning level: {config.warning_level.upper()}")
            print(f"  Warning: {config.reliability_warning[:80]}...")

        # Demo format_volume_info
        info = config.format_volume_info(volume_mm3=5000.0, z_extent_mm=30.0)
        print(f"  Volume display: {info['volume_mm3']}")
        print(f"  Z-extent display: {info['z_extent_mm']}")


def demo_metadata_transformation(volumes):
    """Demo metadata transformation with display config."""
    print("\n" + "=" * 60)
    print("METADATA TRANSFORMATION DEMO")
    print("=" * 60)

    for name, volume in volumes.items():
        print(f"\n--- {name} ---")

        # Simulate original metadata
        original_metadata = {
            "volume_mm3": 5000.0,
            "z_extent_mm": 30.0,
            "shape": list(volume.shape),
            "source": "cam_projection",
        }

        # Get display config and transform
        config = get_tumor_display_config(volume, print_output=False)
        transformed = apply_display_config_to_metadata(original_metadata, config)

        print(f"  Original volume_mm3: {original_metadata['volume_mm3']}")
        print(f"  Transformed volume_mm3: {transformed['volume_mm3']}")
        print(f"  Display label: {transformed['display_label']}")
        print(f"  Is diagnostic: {transformed['is_diagnostic']}")
        print(f"  Recommended opacity: {transformed['recommended_opacity']}")

        if transformed.get('reliability_warning'):
            print(f"  Has warning: Yes ({transformed['warning_level']})")
        else:
            print(f"  Has warning: No")


def demo_load_existing_volume(output_dir):
    """Demo loading and validating existing tumor volume."""
    print("\n" + "=" * 60)
    print("LOADING EXISTING TUMOR VOLUME")
    print("=" * 60)

    # Check if demo volume exists
    demo_volume_path = ROOT / "reports" / "volume_io_demo" / "demo_tumor.npy"

    if demo_volume_path.exists():
        print(f"\nLoading: {demo_volume_path}")
        volume, metadata = load_tumor_volume(demo_volume_path)

        print(f"  Shape: {volume.shape}")
        print(f"  Source: {metadata.source if metadata else 'Unknown'}")

        # Validate
        result = validate_volume_slices(
            volume,
            output_dir=output_dir / "existing_volume",
            prefix="existing",
            print_output=True,
        )

        return volume, result
    else:
        print(f"\nNo existing volume at {demo_volume_path}")
        print("Creating synthetic volume instead...")

        # Create a volume similar to what sdf_tumor_extruder would produce
        volume = np.zeros((64, 64, 32), dtype=np.float32)
        z, y, x = np.ogrid[:64, :64, :32]
        # SDF-like: extrusion from center slice
        for z_idx in range(32):
            dist_from_center = abs(z_idx - 16)
            scale = max(0, 1.0 - dist_from_center / 12)
            if scale > 0:
                y_v, x_v = np.ogrid[:64, :64]
                radius = 200 * scale
                circle = ((x_v - 32) ** 2 + (y_v - 32) ** 2) < radius
                volume[:, :, z_idx][circle] = scale

        # Save it
        saved = save_tumor_volume(
            volume,
            output_dir / "synthetic_volume",
            prefix="synthetic",
            source=TumorSource.SINGLE_2D_CAM,
            spacing=(1.0, 1.0, 2.0),
            log_output=True,
        )

        # Validate
        result = validate_volume_slices(
            volume,
            output_dir=output_dir / "synthetic_volume",
            prefix="synthetic",
            print_output=True,
        )

        return volume, result


def main():
    """Run all demos."""
    print("\n" + "=" * 70)
    print("VOLUME SLICE VALIDATOR DEMO")
    print("=" * 70)

    # Create output directory
    output_dir = ROOT / "reports" / "slice_validator_demo"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")

    # Create demo volumes
    volumes = create_demo_volumes()

    # Run demos
    demo_basic_validation(volumes, output_dir)
    demo_quick_check(volumes)
    demo_hard_gate(volumes)
    demo_metadata_transformation(volumes)
    demo_mesh_gating(volumes, output_dir)
    demo_load_existing_volume(output_dir)

    # Summary
    print("\n" + "=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)
    print(f"\nOutputs saved to: {output_dir}")
    print("\nGenerated files:")
    for f in sorted(output_dir.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(output_dir)}")


if __name__ == "__main__":
    main()
