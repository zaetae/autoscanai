# System Architecture - 3D Brain Reconstruction

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│                         USER INPUT                                      │
│                    (Single 2D MRI Image)                                │
│                                                                         │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│                    PREPROCESSING MODULE                                 │
│                                                                         │
│  • Load image (JPG/PNG)                                                 │
│  • Convert to grayscale                                                 │
│  • Normalize to [0, 1]                                                  │
│  • Resize to 256×256                                                    │
│  • Convert to PyTorch tensor                                            │
│                                                                         │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│                    NEURAL NETWORK INFERENCE                             │
│                                                                         │
│  ┌──────────────────────────┐      ┌──────────────────────────┐        │
│  │                          │      │                          │        │
│  │  Depth Estimation Net    │      │  Tumor Segmentation Net  │        │
│  │  (U-Net Architecture)    │      │  (Attention U-Net)       │        │
│  │                          │      │                          │        │
│  │  Input:  1×256×256       │      │  Input:  1×256×256       │        │
│  │  Output: 1×256×256       │      │  Output: 1×256×256       │        │
│  │  (Depth Map)             │      │  (Tumor Probability)     │        │
│  │                          │      │                          │        │
│  └──────────────────────────┘      └──────────────────────────┘        │
│                                                                         │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│                    POST-PROCESSING                                      │
│                                                                         │
│  Depth Map:                      Tumor Mask:                            │
│  • Gaussian smoothing            • Threshold at 0.5                     │
│  • Normalize                     • Remove small objects                 │
│                                  • Fill holes                           │
│                                  • Morphological cleanup                │
│                                                                         │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│                    3D RECONSTRUCTION ENGINE                             │
│                                                                         │
│  Brain Volume:                   Tumor Mask 3D:                         │
│  • Depth-aware slice generation  • Depth-based extrusion               │
│  • Intensity modulation          • Gaussian falloff                    │
│  • Gaussian envelope             • 3D morphology                       │
│  • 3D smoothing                  • Boundary smoothing                  │
│                                                                         │
│  Output: H×W×D volume            Output: H×W×D boolean mask            │
│                                                                         │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│                    MESH GENERATION                                      │
│                                                                         │
│  • Marching cubes (isosurface extraction)                               │
│  • Laplacian smoothing (10 iterations)                                  │
│  • Normal computation                                                   │
│  • Vertex optimization                                                  │
│                                                                         │
│  Output: Vertices (N×3) + Faces (M×3)                                   │
│                                                                         │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│                    VISUALIZATION & EXPORT                               │
│                                                                         │
│  Visualizations:                 Exports:                               │
│  • Multi-view slices             • NIfTI (.nii.gz)                      │
│  • Slice montage                 • OBJ mesh                             │
│  • Pipeline overview             • STL mesh                             │
│  • 3D mesh rendering             • PLY mesh                             │
│  • Rotating GIF                  • PNG images                           │
│  • Comparison views              • GIF animations                       │
│                                                                         │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│                         OUTPUT FILES                                    │
│                                                                         │
│  results/3d_reconstruction/<image_name>/                                │
│  ├── volumes/                                                           │
│  │   ├── brain_3d.nii.gz                                                │
│  │   ├── tumor_mask_3d.nii.gz                                           │
│  │   ├── depth_map.png                                                  │
│  │   └── tumor_mask_2d.png                                              │
│  ├── visualizations/                                                    │
│  │   ├── multiview.png                                                  │
│  │   ├── montage.png                                                    │
│  │   ├── pipeline.png                                                   │
│  │   └── tumor_3d.png                                                   │
│  ├── animations/                                                        │
│  │   └── tumor_rotation.gif                                             │
│  └── meshes/                                                            │
│      └── tumor.obj                                                      │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Neural Network Architectures

### Depth Estimation Network (U-Net)

```
Input: 1×256×256

Encoder:
┌─────────────────┐
│ Conv 3×3, 64    │ ──────────────┐
│ Conv 3×3, 64    │               │
│ BatchNorm, ReLU │               │
└────────┬────────┘               │
         │ MaxPool 2×2            │
         ▼                        │ Skip Connection
┌─────────────────┐               │
│ Conv 3×3, 128   │ ──────────────┤
│ Conv 3×3, 128   │               │
│ BatchNorm, ReLU │               │
└────────┬────────┘               │
         │ MaxPool 2×2            │
         ▼                        │
┌─────────────────┐               │
│ Conv 3×3, 256   │ ──────────────┤
│ Conv 3×3, 256   │               │
│ BatchNorm, ReLU │               │
└────────┬────────┘               │
         │ MaxPool 2×2            │
         ▼                        │
┌─────────────────┐               │
│ Conv 3×3, 512   │ ──────────────┤
│ Conv 3×3, 512   │               │
│ BatchNorm, ReLU │               │
└────────┬────────┘               │
         │ MaxPool 2×2            │
         ▼                        │
                                  │
Bottleneck:                       │
┌─────────────────┐               │
│ Conv 3×3, 1024  │               │
│ Conv 3×3, 1024  │               │
│ BatchNorm, ReLU │               │
└────────┬────────┘               │
         │                        │
         ▼                        │
                                  │
Decoder:                          │
┌─────────────────┐               │
│ UpConv 2×2, 512 │ ◄─────────────┘
│ + Skip          │
│ Conv 3×3, 512   │
│ BatchNorm, ReLU │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ UpConv 2×2, 256 │ ◄─────────────┐
│ + Skip          │               │
│ Conv 3×3, 256   │               │
│ BatchNorm, ReLU │               │
└────────┬────────┘               │
         │                        │
         ▼                        │
┌─────────────────┐               │
│ UpConv 2×2, 128 │ ◄─────────────┤
│ + Skip          │               │
│ Conv 3×3, 128   │               │
│ BatchNorm, ReLU │               │
└────────┬────────┘               │
         │                        │
         ▼                        │
┌─────────────────┐               │
│ UpConv 2×2, 64  │ ◄─────────────┘
│ + Skip          │
│ Conv 3×3, 64    │
│ BatchNorm, ReLU │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Conv 1×1, 1     │
│ Sigmoid         │
└─────────────────┘

Output: 1×256×256 (Depth Map)

Total Parameters: ~31 million
```

### Tumor Segmentation Network (Attention U-Net)

```
Input: 1×256×256

Encoder with Attention:
┌─────────────────┐
│ Conv 3×3, 64    │ ──┐
│ Conv 3×3, 64    │   │
│ BatchNorm, ReLU │   │
└────────┬────────┘   │
         │            │
         ▼            │
┌─────────────────┐   │
│ Attention Block │   │ Skip + Attention
│ • Conv 1×1, 8   │   │
│ • ReLU          │   │
│ • Conv 1×1, 64  │   │
│ • Sigmoid       │   │
│ • Multiply      │   │
└────────┬────────┘   │
         │ MaxPool    │
         ▼            │
                      │
[Similar structure     │
 for 128, 256, 512    │
 feature levels]       │
                      │
Bottleneck:           │
┌─────────────────┐   │
│ Conv 3×3, 1024  │   │
│ Conv 3×3, 1024  │   │
└────────┬────────┘   │
         │            │
         ▼            │
                      │
Decoder:              │
[UpConv blocks with   │
 skip connections] ◄──┘
         │
         ▼
┌─────────────────┐
│ Conv 1×1, 1     │
│ Sigmoid         │
└─────────────────┘

Output: 1×256×256 (Tumor Probability)

Total Parameters: ~34 million
```

---

## Data Flow Diagram

```
┌──────────────┐
│  MRI Image   │
│  (JPG/PNG)   │
└──────┬───────┘
       │
       ▼
┌──────────────────────────────────────────┐
│  Load & Preprocess                       │
│  • PIL.Image.open()                      │
│  • Convert to grayscale                  │
│  • Normalize to [0, 1]                   │
│  • Resize to 256×256                     │
│  • torch.from_numpy()                    │
└──────┬───────────────────────────────────┘
       │
       ├─────────────────────┬─────────────────────┐
       │                     │                     │
       ▼                     ▼                     ▼
┌──────────────┐      ┌──────────────┐     ┌──────────────┐
│ Original     │      │ Depth Net    │     │ Segment Net  │
│ Array        │      │ Forward      │     │ Forward      │
│ (256×256)    │      │              │     │              │
└──────┬───────┘      └──────┬───────┘     └──────┬───────┘
       │                     │                     │
       │                     ▼                     ▼
       │              ┌──────────────┐      ┌──────────────┐
       │              │ Depth Map    │      │ Tumor Prob   │
       │              │ (256×256)    │      │ (256×256)    │
       │              └──────┬───────┘      └──────┬───────┘
       │                     │                     │
       │                     │                     ▼
       │                     │              ┌──────────────┐
       │                     │              │ Threshold    │
       │                     │              │ & Cleanup    │
       │                     │              └──────┬───────┘
       │                     │                     │
       │                     │                     ▼
       │                     │              ┌──────────────┐
       │                     │              │ Tumor Mask   │
       │                     │              │ (256×256)    │
       │                     │              └──────┬───────┘
       │                     │                     │
       ├─────────────────────┴─────────────────────┤
       │                                           │
       ▼                                           ▼
┌──────────────────────────────────────────────────────┐
│  3D Reconstruction                                   │
│  • reconstruct_3d_volume(slice, depth, num_slices)   │
│  • extrude_tumor_mask_3d(mask, depth, num_slices)    │
└──────┬───────────────────────────────────────────────┘
       │
       ├─────────────────────┬─────────────────────┐
       │                     │                     │
       ▼                     ▼                     ▼
┌──────────────┐      ┌──────────────┐     ┌──────────────┐
│ Brain Volume │      │ Tumor Mask   │     │ Apply Tumor  │
│ (H×W×D)      │      │ 3D (H×W×D)   │     │ to Volume    │
└──────┬───────┘      └──────┬───────┘     └──────┬───────┘
       │                     │                     │
       │                     │                     ▼
       │                     │              ┌──────────────┐
       │                     │              │ Final Volume │
       │                     │              │ (H×W×D)      │
       │                     │              └──────┬───────┘
       │                     │                     │
       ├─────────────────────┴─────────────────────┤
       │                                           │
       ▼                                           ▼
┌──────────────────────────────────────────────────────┐
│  Mesh Generation                                     │
│  • marching_cubes(mask_3d, level=0.5)                │
│  • laplacian_smooth(vertices, faces, iter=10)        │
└──────┬───────────────────────────────────────────────┘
       │
       ├─────────────────────┬─────────────────────┐
       │                     │                     │
       ▼                     ▼                     ▼
┌──────────────┐      ┌──────────────┐     ┌──────────────┐
│ Vertices     │      │ Faces        │     │ Normals      │
│ (N×3)        │      │ (M×3)        │     │ (N×3)        │
└──────┬───────┘      └──────┬───────┘     └──────┬───────┘
       │                     │                     │
       └─────────────────────┴─────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────┐
│  Visualization & Export                              │
│  • create_multi_view_slices()                        │
│  • create_slice_montage()                            │
│  • render_3d_mesh()                                  │
│  • create_rotating_gif()                             │
│  • export_mesh()                                     │
│  • save_nifti()                                      │
└──────┬───────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────┐
│  Output Files                                        │
│  • NIfTI volumes                                     │
│  • PNG visualizations                                │
│  • GIF animations                                    │
│  • OBJ/STL meshes                                    │
└──────────────────────────────────────────────────────┘
```

---

## Module Dependencies

```
reconstruct_3d_pipeline.py
    │
    ├─► brain_3d_reconstructor.py
    │       │
    │       ├─► torch (PyTorch)
    │       ├─► numpy
    │       ├─► PIL (Pillow)
    │       ├─► nibabel
    │       ├─► scipy.ndimage
    │       └─► skimage.measure
    │
    └─► advanced_3d_visualizer.py
            │
            ├─► numpy
            ├─► matplotlib
            ├─► nibabel
            ├─► skimage.measure
            └─► pyvista (optional)
```

---

## Class Hierarchy

```
Brain3DReconstructor
    │
    ├─► DepthEstimationNetwork (nn.Module)
    │       └─► Methods:
    │           ├─► __init__()
    │           ├─► _conv_block()
    │           ├─► _upconv_block()
    │           └─► forward()
    │
    ├─► TumorSegmentationNetwork (nn.Module)
    │       └─► Methods:
    │           ├─► __init__()
    │           ├─► _conv_block()
    │           ├─► _upconv_block()
    │           ├─► _attention_block()
    │           └─► forward()
    │
    └─► Methods:
        ├─► load_and_preprocess_image()
        ├─► estimate_depth_map()
        ├─► segment_tumor()
        ├─► reconstruct_3d_volume()
        ├─► extrude_tumor_mask_3d()
        ├─► apply_tumor_to_volume()
        ├─► generate_high_quality_mesh()
        ├─► _laplacian_smooth()
        ├─► save_nifti()
        └─► reconstruct_from_mri()


Advanced3DVisualizer
    │
    └─► Methods:
        ├─► load_nifti()
        ├─► create_multi_view_slices()
        ├─► create_slice_montage()
        ├─► render_3d_mesh()
        ├─► create_rotating_gif()
        ├─► export_mesh()
        ├─► _export_obj()
        ├─► create_comparison_view()
        └─► visualize_reconstruction_pipeline()


ReconstructionPipeline
    │
    ├─► Brain3DReconstructor
    ├─► Advanced3DVisualizer
    │
    └─► Methods:
        ├─► run_full_pipeline()
        └─► run_quick_reconstruction()
```

---

## Processing Pipeline Timing

```
Total Time: ~30 seconds (CPU) / ~10 seconds (GPU)

┌─────────────────────────────────────────────────────┐
│ Preprocessing                    │ 0.1s │ ▓         │
├─────────────────────────────────────────────────────┤
│ Depth Estimation (Neural Net)    │ 2.5s │ ▓▓▓▓▓▓▓▓  │
├─────────────────────────────────────────────────────┤
│ Tumor Segmentation (Neural Net)  │ 2.5s │ ▓▓▓▓▓▓▓▓  │
├─────────────────────────────────────────────────────┤
│ 3D Volume Reconstruction         │ 5.0s │ ▓▓▓▓▓▓▓▓▓▓│
├─────────────────────────────────────────────────────┤
│ 3D Tumor Mask Creation           │ 3.0s │ ▓▓▓▓▓▓▓▓▓ │
├─────────────────────────────────────────────────────┤
│ Mesh Generation                  │ 2.0s │ ▓▓▓▓▓▓    │
├─────────────────────────────────────────────────────┤
│ Visualization Creation           │ 10s  │ ▓▓▓▓▓▓▓▓▓▓│
├─────────────────────────────────────────────────────┤
│ File I/O & Export                │ 5.0s │ ▓▓▓▓▓▓▓▓▓ │
└─────────────────────────────────────────────────────┘

Note: Times are approximate for 64-slice reconstruction on CPU
```

---

## Memory Usage Profile

```
Peak Memory: ~1.5 GB

┌─────────────────────────────────────────────────────┐
│ Neural Network Models            │ 500MB │ ▓▓▓▓▓▓▓▓ │
├─────────────────────────────────────────────────────┤
│ Input/Output Tensors             │ 200MB │ ▓▓▓      │
├─────────────────────────────────────────────────────┤
│ 3D Volumes (64 slices)           │ 300MB │ ▓▓▓▓▓    │
├─────────────────────────────────────────────────────┤
│ Mesh Data (vertices/faces)       │ 100MB │ ▓▓       │
├─────────────────────────────────────────────────────┤
│ Visualization Buffers            │ 200MB │ ▓▓▓      │
├─────────────────────────────────────────────────────┤
│ Temporary Arrays                 │ 200MB │ ▓▓▓      │
└─────────────────────────────────────────────────────┘
```

---

## File Size Distribution

```
Output Size: ~200 MB per reconstruction

┌─────────────────────────────────────────────────────┐
│ brain_3d.nii.gz                  │ 50MB  │ ▓▓▓▓▓▓▓▓ │
├─────────────────────────────────────────────────────┤
│ tumor_mask_3d.nii.gz             │ 10MB  │ ▓▓       │
├─────────────────────────────────────────────────────┤
│ Visualizations (PNG)             │ 30MB  │ ▓▓▓▓▓    │
├─────────────────────────────────────────────────────┤
│ Animations (GIF)                 │ 50MB  │ ▓▓▓▓▓▓▓▓ │
├─────────────────────────────────────────────────────┤
│ Meshes (OBJ)                     │ 20MB  │ ▓▓▓      │
├─────────────────────────────────────────────────────┤
│ Intermediate Files               │ 40MB  │ ▓▓▓▓▓▓   │
└─────────────────────────────────────────────────────┘
```

---

This architecture provides a complete, modular, and scalable system for 3D brain and tumor reconstruction from single MRI images.
