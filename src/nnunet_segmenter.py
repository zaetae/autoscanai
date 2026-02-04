"""
nnU-Net Segmenter - SOTA brain tumor segmentation backend

This module provides integration with nnU-Net, the winning method of BraTS 2020
challenge, achieving Dice scores of:
- 88.95% (Whole Tumor)
- 85.06% (Tumor Core)
- 82.03% (Enhancing Tumor)

Usage:
    segmenter = NNUNetSegmenter(model_folder='models/nnunet_brats')
    tumor_mask = segmenter.segment_volume(volume_4d)

Pretrained models available at:
    - BraTS 2020: https://zenodo.org/records/4003545
    - BraTS 2021: https://github.com/MIC-DKFZ/nnUNet
"""

import os
import numpy as np
import torch
from pathlib import Path
from typing import Optional, Tuple, Union, List
import tempfile
import nibabel as nib


class NNUNetSegmenter:
    """
    nnU-Net wrapper for brain tumor segmentation.

    nnU-Net automatically configures itself based on dataset properties and
    uses a cascade of 3D U-Nets for optimal segmentation quality.

    Attributes:
        model_folder: Path to trained nnU-Net model
        folds: Which cross-validation folds to use for inference
        device: torch device for inference
    """

    # BraTS segmentation labels
    LABELS = {
        0: 'background',
        1: 'NCR/NET',  # Necrotic and Non-Enhancing Tumor
        2: 'ED',       # Peritumoral Edema
        4: 'ET'        # Enhancing Tumor (note: label 3 is not used in BraTS)
    }

    # Tumor regions for evaluation
    REGIONS = {
        'WT': [1, 2, 4],  # Whole Tumor = NCR/NET + ED + ET
        'TC': [1, 4],      # Tumor Core = NCR/NET + ET
        'ET': [4]          # Enhancing Tumor only
    }

    def __init__(
        self,
        model_folder: str,
        folds: Tuple[int, ...] = (0,),
        use_mirroring: bool = True,
        use_gaussian: bool = True,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        verbose: bool = True
    ):
        """
        Initialize nnU-Net segmenter.

        Args:
            model_folder: Path to trained nnU-Net model folder
            folds: Tuple of fold indices to use (0-4 for 5-fold CV)
            use_mirroring: Use test-time augmentation with mirroring
            use_gaussian: Use Gaussian importance weighting for predictions
            device: 'cuda' or 'cpu'
            verbose: Print progress messages
        """
        self.model_folder = Path(model_folder)
        self.folds = folds
        self.use_mirroring = use_mirroring
        self.use_gaussian = use_gaussian
        self.device = torch.device(device)
        self.verbose = verbose
        self.predictor = None

        # Check if nnunetv2 is installed
        self._check_nnunet_installation()

    def _check_nnunet_installation(self):
        """Check if nnU-Net is installed and provide instructions if not."""
        try:
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
            self._nnunet_available = True
        except ImportError:
            self._nnunet_available = False
            if self.verbose:
                print("=" * 60)
                print("nnU-Net not installed. To install:")
                print("  pip install nnunetv2")
                print("")
                print("For pretrained BraTS models, download from:")
                print("  https://zenodo.org/records/4003545")
                print("=" * 60)

    def initialize(self) -> bool:
        """
        Initialize the nnU-Net predictor.

        Returns:
            True if initialization successful, False otherwise
        """
        if not self._nnunet_available:
            print("Error: nnU-Net is not installed")
            return False

        if not self.model_folder.exists():
            print(f"Error: Model folder not found: {self.model_folder}")
            print("Download pretrained models from:")
            print("  https://zenodo.org/records/4003545")
            return False

        try:
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

            self.predictor = nnUNetPredictor(
                tile_step_size=0.5,
                use_gaussian=self.use_gaussian,
                use_mirroring=self.use_mirroring,
                perform_everything_on_device=True,
                device=self.device,
                verbose=self.verbose,
                verbose_preprocessing=False,
                allow_tqdm=self.verbose
            )

            # Initialize from trained model
            self.predictor.initialize_from_trained_model_folder(
                str(self.model_folder),
                use_folds=self.folds,
                checkpoint_name='checkpoint_final.pth'
            )

            if self.verbose:
                print(f"nnU-Net initialized successfully from {self.model_folder}")
            return True

        except Exception as e:
            print(f"Error initializing nnU-Net: {e}")
            return False

    def segment_volume(
        self,
        volume: np.ndarray,
        modality_order: List[str] = ['t1', 't1ce', 't2', 'flair'],
        voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        affine: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Segment a 3D/4D brain MRI volume.

        Args:
            volume: Input volume with shape:
                    - (H, W, D) for single modality
                    - (C, H, W, D) or (H, W, D, C) for multi-modal
                    where C=4 for BraTS (T1, T1ce, T2, FLAIR)
            modality_order: Order of modalities in the input
            voxel_spacing: Voxel spacing in mm (x, y, z). Used only if affine is None.
            affine: Original 4x4 affine matrix from NIfTI. If provided, preserves both
                   spacing AND orientation, which is critical for nnU-Net preprocessing.
                   If None, a diagonal affine is built from voxel_spacing.

        Returns:
            Segmentation mask with shape (H, W, D) containing labels:
            - 0: Background
            - 1: NCR/NET (Necrotic and Non-Enhancing Tumor)
            - 2: ED (Peritumoral Edema)
            - 4: ET (Enhancing Tumor)

        Note:
            nnU-Net resamples data based on the affine matrix. Providing the correct
            affine (not just spacing) ensures proper orientation handling, especially
            for non-axis-aligned acquisitions.
        """
        if self.predictor is None:
            if not self.initialize():
                raise RuntimeError("Failed to initialize nnU-Net predictor")

        # Ensure volume is in correct format (C, D, H, W) for nnU-Net
        volume = self._prepare_volume(volume)

        # Create temporary directory for nnU-Net I/O
        with tempfile.TemporaryDirectory() as tmpdir:
            input_dir = Path(tmpdir) / 'input'
            output_dir = Path(tmpdir) / 'output'
            input_dir.mkdir()
            output_dir.mkdir()

            # Save volume as NIfTI files with correct geometry
            self._save_as_nnunet_input(volume, input_dir, modality_order, voxel_spacing, affine)

            # Run prediction
            self.predictor.predict_from_files(
                list_of_lists_or_source_folder=str(input_dir),
                output_folder_or_list_of_truncated_output_files=str(output_dir),
                save_probabilities=False,
                overwrite=True,
                num_processes_preprocessing=1,
                num_processes_segmentation_export=1
            )

            # Load segmentation - use deterministic file selection
            seg_files = sorted(output_dir.glob('*.nii.gz'))
            if len(seg_files) == 0:
                raise RuntimeError(f"nnU-Net produced no output files in {output_dir}")
            if len(seg_files) > 1:
                # Select file matching our case ID for determinism
                expected_name = 'case_0000.nii.gz'
                matching = [f for f in seg_files if f.name == expected_name]
                if matching:
                    seg_file = matching[0]
                else:
                    seg_file = seg_files[0]  # Fallback to first sorted file
                    if self.verbose:
                        print(f"[nnU-Net] Warning: Multiple outputs found, using {seg_file.name}")
            else:
                seg_file = seg_files[0]

            segmentation = nib.load(str(seg_file)).get_fdata().astype(np.int32)

        return segmentation

    def segment_from_nifti(
        self,
        nifti_paths: Union[str, List[str]],
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Segment directly from NIfTI file(s).

        Args:
            nifti_paths: Single path or list of 4 paths for each modality
                        Order should be: T1, T1ce, T2, FLAIR
            output_path: Optional path to save segmentation

        Returns:
            Segmentation mask as numpy array
        """
        if self.predictor is None:
            if not self.initialize():
                raise RuntimeError("Failed to initialize nnU-Net predictor")

        if isinstance(nifti_paths, str):
            nifti_paths = [nifti_paths]

        # Load all modalities and extract geometry from first file
        volumes = []
        ref_img = nib.load(nifti_paths[0])
        ref_affine = ref_img.affine  # Preserve full affine (spacing + orientation)
        voxel_spacing = ref_img.header.get_zooms()[:3] if hasattr(ref_img.header, 'get_zooms') else (1.0, 1.0, 1.0)

        # Warn if spacing seems invalid
        if any(s <= 0 or s > 100 for s in voxel_spacing):
            print(f"[nnU-Net] Warning: Unusual voxel spacing detected: {voxel_spacing}")

        for path in nifti_paths:
            img = nib.load(path)
            volumes.append(img.get_fdata())

        # Stack modalities
        if len(volumes) == 1:
            # Single modality - replicate to 4 channels
            volume = np.stack([volumes[0]] * 4, axis=0)
        else:
            volume = np.stack(volumes, axis=0)

        # Run segmentation with full affine (preserves orientation, not just spacing)
        segmentation = self.segment_volume(volume, voxel_spacing=voxel_spacing, affine=ref_affine)

        # Save if output path provided
        if output_path:
            seg_img = nib.Nifti1Image(segmentation, ref_img.affine, ref_img.header)
            nib.save(seg_img, output_path)
            if self.verbose:
                print(f"Segmentation saved to {output_path}")

        return segmentation

    def _prepare_volume(self, volume: np.ndarray) -> np.ndarray:
        """Prepare volume for nnU-Net input format."""
        # Handle different input shapes
        if volume.ndim == 3:
            # Single modality (H, W, D) -> replicate to (4, H, W, D)
            volume = np.stack([volume] * 4, axis=0)
        elif volume.ndim == 4:
            if volume.shape[-1] == 4:
                # (H, W, D, C) -> (C, H, W, D)
                volume = np.transpose(volume, (3, 0, 1, 2))
            elif volume.shape[0] != 4:
                raise ValueError(f"Expected 4 modalities, got {volume.shape[0]}")
        else:
            raise ValueError(f"Invalid volume shape: {volume.shape}")

        # Ensure float32
        volume = volume.astype(np.float32)

        # Z-score normalization per modality (standard BraTS preprocessing)
        for i in range(volume.shape[0]):
            mask = volume[i] > 0
            if mask.sum() > 0:
                mean = volume[i][mask].mean()
                std = volume[i][mask].std()
                volume[i] = (volume[i] - mean) / (std + 1e-8)
                volume[i][~mask] = 0

        return volume

    def _save_as_nnunet_input(
        self,
        volume: np.ndarray,
        input_dir: Path,
        modality_order: List[str],
        voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        affine: Optional[np.ndarray] = None
    ):
        """Save volume in nnU-Net expected format with correct geometry.

        Args:
            volume: 4D array (C, H, W, D) with modalities
            input_dir: Directory to save NIfTI files
            modality_order: List of modality names
            voxel_spacing: Voxel spacing in mm (x, y, z). Used only if affine is None.
            affine: Original 4x4 affine matrix. If provided, preserves full geometry
                   including orientation. If None, builds diagonal matrix from spacing.

        Note:
            Preserving the original affine (not just spacing) is critical because:
            1. nnU-Net uses affine for resampling during preprocessing
            2. Non-axis-aligned scans need orientation info for correct resampling
            3. Using np.eye(4) or spacing-only affines can cause incorrect results
        """
        case_id = 'case_0000'

        # Use provided affine or build from spacing
        if affine is not None:
            # Validate affine shape
            if affine.shape != (4, 4):
                raise ValueError(f"Affine must be 4x4, got {affine.shape}")
            output_affine = affine
        else:
            # Build diagonal affine from spacing (assumes axis-aligned acquisition)
            output_affine = np.diag([voxel_spacing[0], voxel_spacing[1], voxel_spacing[2], 1.0])
            if self.verbose:
                print("[nnU-Net] No affine provided, using diagonal matrix from spacing")

        for i, modality in enumerate(modality_order):
            filepath = input_dir / f'{case_id}_{i:04d}.nii.gz'
            img = nib.Nifti1Image(volume[i], output_affine)
            nib.save(img, str(filepath))

    def get_tumor_regions(self, segmentation: np.ndarray) -> dict:
        """
        Extract individual tumor regions from segmentation.

        Args:
            segmentation: Segmentation mask from segment_volume()

        Returns:
            Dictionary with binary masks for each region:
            - 'WT': Whole Tumor (labels 1, 2, 4)
            - 'TC': Tumor Core (labels 1, 4)
            - 'ET': Enhancing Tumor (label 4)
        """
        regions = {}
        for region_name, labels in self.REGIONS.items():
            regions[region_name] = np.isin(segmentation, labels).astype(np.uint8)
        return regions

    def compute_volume_stats(self, segmentation: np.ndarray,
                            voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> dict:
        """
        Compute volume statistics for each tumor region.

        Args:
            segmentation: Segmentation mask
            voxel_spacing: Voxel dimensions in mm (default 1mm isotropic)

        Returns:
            Dictionary with volume in mm³ for each region
        """
        voxel_volume = np.prod(voxel_spacing)

        stats = {}
        for region_name, labels in self.REGIONS.items():
            mask = np.isin(segmentation, labels)
            voxel_count = mask.sum()
            volume_mm3 = voxel_count * voxel_volume
            volume_cm3 = volume_mm3 / 1000

            stats[region_name] = {
                'voxel_count': int(voxel_count),
                'volume_mm3': float(volume_mm3),
                'volume_cm3': float(volume_cm3)
            }

        return stats


class NNUNetLiteSegmenter:
    """
    Lightweight nnU-Net alternative when full nnU-Net is not available.
    Uses a simplified 3D U-Net architecture trained on BraTS data.

    This is a fallback option with lower accuracy but easier setup.
    """

    def __init__(self, model_path: Optional[str] = None, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.model_path = model_path

    def _build_model(self):
        """Build simplified 3D U-Net."""
        import torch.nn as nn

        class ConvBlock3D(nn.Module):
            def __init__(self, in_ch, out_ch):
                super().__init__()
                self.conv = nn.Sequential(
                    nn.Conv3d(in_ch, out_ch, 3, padding=1),
                    nn.InstanceNorm3d(out_ch),
                    nn.LeakyReLU(0.01, inplace=True),
                    nn.Conv3d(out_ch, out_ch, 3, padding=1),
                    nn.InstanceNorm3d(out_ch),
                    nn.LeakyReLU(0.01, inplace=True)
                )
            def forward(self, x):
                return self.conv(x)

        class UNet3D(nn.Module):
            def __init__(self, in_channels=4, out_channels=4, features=[32, 64, 128, 256]):
                super().__init__()
                self.downs = nn.ModuleList()
                self.ups = nn.ModuleList()
                self.pool = nn.MaxPool3d(2, 2)

                # Encoder
                for feature in features:
                    self.downs.append(ConvBlock3D(in_channels, feature))
                    in_channels = feature

                # Bottleneck
                self.bottleneck = ConvBlock3D(features[-1], features[-1] * 2)

                # Decoder
                for feature in reversed(features):
                    self.ups.append(nn.ConvTranspose3d(feature * 2, feature, 2, 2))
                    self.ups.append(ConvBlock3D(feature * 2, feature))

                self.final = nn.Conv3d(features[0], out_channels, 1)

            def forward(self, x):
                skip_connections = []
                for down in self.downs:
                    x = down(x)
                    skip_connections.append(x)
                    x = self.pool(x)

                x = self.bottleneck(x)
                skip_connections = skip_connections[::-1]

                for idx in range(0, len(self.ups), 2):
                    x = self.ups[idx](x)
                    skip = skip_connections[idx // 2]
                    if x.shape != skip.shape:
                        x = nn.functional.interpolate(x, size=skip.shape[2:])
                    x = torch.cat([skip, x], dim=1)
                    x = self.ups[idx + 1](x)

                return self.final(x)

        return UNet3D()

    def initialize(self) -> bool:
        """Initialize the lite model."""
        self.model = self._build_model().to(self.device)

        if self.model_path and os.path.exists(self.model_path):
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            print(f"Loaded model from {self.model_path}")
        else:
            print("Warning: No pretrained weights loaded. Model will produce random outputs.")
            print("Train the model first using train_nnunet_lite.py")

        self.model.eval()
        return True

    def segment_volume(self, volume: np.ndarray) -> np.ndarray:
        """Segment volume using lite 3D U-Net."""
        if self.model is None:
            self.initialize()

        # Prepare input
        if volume.ndim == 3:
            volume = np.stack([volume] * 4, axis=0)
        elif volume.ndim == 4 and volume.shape[-1] == 4:
            volume = np.transpose(volume, (3, 0, 1, 2))

        # Normalize
        volume = volume.astype(np.float32)
        for i in range(4):
            mask = volume[i] > 0
            if mask.sum() > 0:
                volume[i] = (volume[i] - volume[i][mask].mean()) / (volume[i][mask].std() + 1e-8)

        # Convert to tensor
        x = torch.from_numpy(volume).unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
            logits = self.model(x)
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

        # Map class indices to BraTS labels (0, 1, 2, 4)
        label_map = {0: 0, 1: 1, 2: 2, 3: 4}
        segmentation = np.vectorize(label_map.get)(pred)

        return segmentation.astype(np.int32)


def download_pretrained_model(output_dir: str = 'models/nnunet_brats'):
    """
    Provide instructions for downloading pretrained nnU-Net model.

    Note: Automatic download requires authentication for some models.
    """
    print("=" * 70)
    print("PRETRAINED nnU-Net MODELS FOR BRAIN TUMOR SEGMENTATION")
    print("=" * 70)
    print("")
    print("Option 1: BraTS 2020 Challenge Winner (Recommended)")
    print("-" * 50)
    print("Download from: https://zenodo.org/records/4003545")
    print(f"Extract to: {output_dir}")
    print("")
    print("Option 2: nnU-Net Model Zoo")
    print("-" * 50)
    print("Visit: https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/model_zoo.md")
    print("")
    print("Option 3: Train Your Own")
    print("-" * 50)
    print("1. Download BraTS dataset from https://www.synapse.org")
    print("2. Run: nnUNetv2_plan_and_preprocess -d DATASET_ID")
    print("3. Run: nnUNetv2_train DATASET_ID 3d_fullres FOLD")
    print("")
    print("After downloading, initialize with:")
    print(f"  segmenter = NNUNetSegmenter('{output_dir}')")
    print("=" * 70)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='nnU-Net Brain Tumor Segmentation')
    parser.add_argument('--input', '-i', type=str, help='Input NIfTI file or folder')
    parser.add_argument('--output', '-o', type=str, help='Output segmentation path')
    parser.add_argument('--model', '-m', type=str, default='models/nnunet_brats',
                        help='Path to nnU-Net model folder')
    parser.add_argument('--download-info', action='store_true',
                        help='Show download instructions for pretrained models')
    parser.add_argument('--use-lite', action='store_true',
                        help='Use lightweight fallback model')

    args = parser.parse_args()

    if args.download_info:
        download_pretrained_model()
    elif args.input:
        if args.use_lite:
            segmenter = NNUNetLiteSegmenter()
        else:
            segmenter = NNUNetSegmenter(args.model)

        segmentation = segmenter.segment_from_nifti(args.input, args.output)

        # Print statistics
        stats = segmenter.compute_volume_stats(segmentation) if hasattr(segmenter, 'compute_volume_stats') else {}
        print("\nTumor Volume Statistics:")
        for region, values in stats.items():
            print(f"  {region}: {values['volume_cm3']:.2f} cm³")
    else:
        parser.print_help()
