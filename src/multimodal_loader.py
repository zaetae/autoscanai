"""
Multi-Modal MRI Loader - Support for loading and fusing multiple MRI modalities

This module provides support for loading multiple MRI modalities (T1, T1ce, T2, FLAIR)
as used in the BraTS challenge for improved brain tumor segmentation.

Features:
- Load BraTS-style multi-modal cases
- Handle missing modalities
- Normalize and stack modalities
- Multi-modal fusion strategies

Standard BraTS Modalities:
- T1: T1-weighted (anatomy)
- T1ce/T1Gd: T1 with gadolinium contrast (enhancing tumor)
- T2: T2-weighted (edema visibility)
- FLAIR: Fluid-attenuated inversion recovery (lesion visibility)

Usage:
    loader = MultiModalLoader()
    volumes = loader.load_brats_case('path/to/case/')
    fused = loader.normalize_and_stack(volumes)
"""

import os
import re
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import warnings

try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False


class MultiModalLoader:
    """
    Loader for multi-modal MRI data following BraTS conventions.

    Supports:
    - BraTS 2020/2021/2023 directory structure
    - Individual NIfTI files
    - Missing modality handling
    """

    # Standard BraTS modalities in order
    MODALITIES = ['t1', 't1ce', 't2', 'flair']

    # Common naming patterns for each modality
    MODALITY_PATTERNS = {
        't1': ['t1', 't1n', 't1w', 'T1', 'T1w', 'T1n'],
        't1ce': ['t1ce', 't1c', 't1gd', 't1Gd', 'T1ce', 'T1c', 'T1Gd', 'T1CE'],
        't2': ['t2', 't2w', 'T2', 'T2w'],
        'flair': ['flair', 'fl', 'FLAIR', 'Flair', 't2f', 'T2f']
    }

    def __init__(self, verbose: bool = True):
        """
        Initialize the multi-modal loader.

        Args:
            verbose: Print progress messages
        """
        self.verbose = verbose

        if not NIBABEL_AVAILABLE:
            warnings.warn("nibabel not installed. NIfTI loading will not work.")

    def load_brats_case(
        self,
        case_folder: Union[str, Path],
        required_modalities: Optional[List[str]] = None
    ) -> Dict[str, np.ndarray]:
        """
        Load all modalities from a BraTS-style case folder.

        Expected folder structure:
        case_folder/
            ├── {case_id}_t1.nii.gz
            ├── {case_id}_t1ce.nii.gz
            ├── {case_id}_t2.nii.gz
            ├── {case_id}_flair.nii.gz
            └── {case_id}_seg.nii.gz (optional ground truth)

        Args:
            case_folder: Path to case folder
            required_modalities: List of required modalities (default: all)

        Returns:
            Dictionary mapping modality names to numpy arrays
        """
        if not NIBABEL_AVAILABLE:
            raise ImportError("nibabel required. Install with: pip install nibabel")

        case_folder = Path(case_folder)
        if not case_folder.exists():
            raise FileNotFoundError(f"Case folder not found: {case_folder}")

        required_modalities = required_modalities or self.MODALITIES.copy()

        volumes = {}

        # Find NIfTI files
        nifti_files = list(case_folder.glob('*.nii.gz')) + list(case_folder.glob('*.nii'))

        if self.verbose:
            print(f"[MultiModal] Found {len(nifti_files)} NIfTI files in {case_folder}")

        # Track which files have been assigned to avoid double-matching
        assigned_files = set()

        # IMPORTANT: Process t1ce BEFORE t1 to prevent 't1' pattern from matching 't1ce' files.
        # Combined with word-boundary regex, this ensures correct modality assignment.
        modality_order = ['t1ce', 't1', 't2', 'flair']

        for modality in modality_order:
            found = False
            candidates = []  # Track all matches for ambiguity warning

            for nifti_path in nifti_files:
                if nifti_path in assigned_files:
                    continue

                filename = nifti_path.stem.lower().replace('.nii', '')

                # Skip segmentation files
                if 'seg' in filename:
                    continue

                # Check if this file matches the modality using word-boundary regex.
                # Pattern: (start OR separator) + modality + (separator OR end-of-string)
                # The '$' is the regex end-of-string anchor (not a literal dollar sign).
                # This prevents 't1' from matching 't1ce' since 'c' is not a valid boundary.
                for pattern in self.MODALITY_PATTERNS[modality]:
                    pattern_lower = pattern.lower()
                    if re.search(r'(^|[_\-])' + re.escape(pattern_lower) + r'([_\-\.]|$)', filename):
                        candidates.append(nifti_path)
                        break

            # Warn if multiple files match the same modality
            if len(candidates) > 1 and self.verbose:
                print(f"[MultiModal] Warning: {len(candidates)} files match '{modality}': "
                      f"{[c.name for c in candidates]}. Using first match.")

            if candidates:
                volumes[modality] = self._load_nifti(candidates[0])
                assigned_files.add(candidates[0])
                found = True
                if self.verbose:
                    print(f"[MultiModal] Loaded {modality}: {candidates[0].name}")

            if not found and modality in required_modalities:
                if self.verbose:
                    print(f"[MultiModal] Warning: {modality} not found")

        # Check for segmentation (ground truth)
        for nifti_path in nifti_files:
            if 'seg' in nifti_path.stem.lower():
                volumes['seg'] = self._load_nifti(nifti_path).astype(np.int32)
                if self.verbose:
                    print(f"[MultiModal] Loaded segmentation: {nifti_path.name}")
                break

        return volumes

    def load_modalities_from_files(
        self,
        file_paths: Dict[str, Union[str, Path]]
    ) -> Dict[str, np.ndarray]:
        """
        Load modalities from explicit file paths.

        Args:
            file_paths: Dictionary mapping modality names to file paths
                       e.g., {'t1': 'path/to/t1.nii.gz', 't2': 'path/to/t2.nii.gz'}

        Returns:
            Dictionary mapping modality names to numpy arrays
        """
        volumes = {}

        for modality, path in file_paths.items():
            path = Path(path)
            if path.exists():
                volumes[modality] = self._load_nifti(path)
                if self.verbose:
                    print(f"[MultiModal] Loaded {modality}: {path.name}")
            else:
                if self.verbose:
                    print(f"[MultiModal] Warning: {modality} file not found: {path}")

        return volumes

    def normalize_modalities(
        self,
        volumes: Dict[str, np.ndarray],
        method: str = 'zscore'
    ) -> Dict[str, np.ndarray]:
        """
        Normalize each modality independently.

        Args:
            volumes: Dictionary of modality volumes
            method: Normalization method ('zscore', 'minmax', 'percentile')

        Returns:
            Dictionary of normalized volumes
        """
        normalized = {}

        for name, volume in volumes.items():
            if name == 'seg':  # Don't normalize segmentation
                normalized[name] = volume
                continue

            volume = volume.astype(np.float32)

            if method == 'zscore':
                # Z-score normalization within brain mask
                mask = volume > 0
                if mask.sum() > 0:
                    mean = volume[mask].mean()
                    std = volume[mask].std()
                    volume = (volume - mean) / (std + 1e-8)
                    volume[~mask] = 0

            elif method == 'minmax':
                # Min-max normalization
                mask = volume > 0
                if mask.sum() > 0:
                    vmin = volume[mask].min()
                    vmax = volume[mask].max()
                    volume = (volume - vmin) / (vmax - vmin + 1e-8)
                    volume[~mask] = 0

            elif method == 'percentile':
                # Percentile normalization (robust to outliers)
                mask = volume > 0
                if mask.sum() > 0:
                    p1, p99 = np.percentile(volume[mask], [1, 99])
                    volume = np.clip(volume, p1, p99)
                    volume = (volume - p1) / (p99 - p1 + 1e-8)
                    volume[~mask] = 0

            else:
                raise ValueError(f"Unknown normalization method: {method}")

            normalized[name] = volume

        return normalized

    def stack_modalities(
        self,
        volumes: Dict[str, np.ndarray],
        modality_order: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        Stack modalities into a single 4D array.

        Args:
            volumes: Dictionary of modality volumes
            modality_order: Order of modalities (default: t1, t1ce, t2, flair)

        Returns:
            4D array with shape (C, H, W, D) where C = number of modalities
        """
        modality_order = modality_order or self.MODALITIES

        # Get reference shape from first available modality
        ref_shape = None
        for mod in modality_order:
            if mod in volumes:
                ref_shape = volumes[mod].shape
                break

        if ref_shape is None:
            raise ValueError("No modalities found to stack")

        # Stack modalities
        stacked = []
        for mod in modality_order:
            if mod in volumes:
                vol = volumes[mod]
                # Ensure shape matches
                if vol.shape != ref_shape:
                    vol = self._resize_volume(vol, ref_shape)
                stacked.append(vol)
            else:
                # Use zeros for missing modalities
                if self.verbose:
                    print(f"[MultiModal] Warning: Using zeros for missing {mod}")
                stacked.append(np.zeros(ref_shape, dtype=np.float32))

        return np.stack(stacked, axis=0)

    def normalize_and_stack(
        self,
        volumes: Dict[str, np.ndarray],
        normalization: str = 'zscore'
    ) -> np.ndarray:
        """
        Convenience method to normalize and stack modalities.

        Args:
            volumes: Dictionary of modality volumes
            normalization: Normalization method

        Returns:
            4D array (C, H, W, D)
        """
        normalized = self.normalize_modalities(volumes, method=normalization)
        return self.stack_modalities(normalized)

    def handle_missing_modality(
        self,
        volumes: Dict[str, np.ndarray],
        missing_modality: str,
        method: str = 'zero_fill'
    ) -> np.ndarray:
        """
        Handle missing modalities with various strategies.

        Args:
            volumes: Dictionary of available modality volumes
            missing_modality: Name of missing modality
            method: How to handle missing ('zero_fill', 'copy_t1', 'average', 'learned')

        Returns:
            Synthesized volume for missing modality
        """
        # Get reference shape
        ref_vol = list(volumes.values())[0]
        ref_shape = ref_vol.shape

        if method == 'zero_fill':
            return np.zeros(ref_shape, dtype=np.float32)

        elif method == 'copy_t1':
            # Use T1 as substitute (common fallback)
            if 't1' in volumes:
                return volumes['t1'].copy()
            return np.zeros(ref_shape, dtype=np.float32)

        elif method == 'average':
            # Average of available modalities
            available = [v for k, v in volumes.items() if k != 'seg']
            if available:
                return np.mean(available, axis=0).astype(np.float32)
            return np.zeros(ref_shape, dtype=np.float32)

        elif method == 'learned':
            # Placeholder for learned imputation
            # This would use a trained model to synthesize missing modalities
            warnings.warn("Learned imputation not implemented, using zero_fill")
            return np.zeros(ref_shape, dtype=np.float32)

        else:
            raise ValueError(f"Unknown method: {method}")

    def get_brain_mask(
        self,
        volumes: Dict[str, np.ndarray],
        threshold: float = 0.0
    ) -> np.ndarray:
        """
        Generate brain mask from available modalities.

        Args:
            volumes: Dictionary of modality volumes
            threshold: Intensity threshold for brain mask

        Returns:
            Binary brain mask
        """
        # Combine all modalities
        masks = []
        for name, vol in volumes.items():
            if name != 'seg':
                masks.append(vol > threshold)

        if not masks:
            raise ValueError("No modalities available for brain mask")

        # Union of all masks
        brain_mask = np.any(masks, axis=0)

        return brain_mask.astype(np.uint8)

    def _load_nifti(self, path: Path) -> np.ndarray:
        """Load a NIfTI file."""
        img = nib.load(str(path))
        return img.get_fdata().astype(np.float32)

    def _resize_volume(
        self,
        volume: np.ndarray,
        target_shape: Tuple[int, ...]
    ) -> np.ndarray:
        """Resize a 3D volume to target shape."""
        from scipy.ndimage import zoom

        factors = [t / s for t, s in zip(target_shape, volume.shape)]
        return zoom(volume, factors, order=1)


class ModalityFusion:
    """
    Strategies for fusing multiple MRI modalities.
    """

    def __init__(self, device: str = 'cpu'):
        """
        Initialize fusion module.

        Args:
            device: 'cpu' or 'cuda'
        """
        self.device = device

    def early_fusion(
        self,
        modalities: np.ndarray
    ) -> np.ndarray:
        """
        Early fusion: concatenate modalities as channels.

        Args:
            modalities: 4D array (C, H, W, D)

        Returns:
            Same array (fusion happens in the network's first layer)
        """
        return modalities

    def late_fusion(
        self,
        features: List[np.ndarray],
        method: str = 'concat'
    ) -> np.ndarray:
        """
        Late fusion: combine features from separate encoders.

        Args:
            features: List of feature maps from each modality encoder
            method: 'concat', 'sum', 'max', 'attention'

        Returns:
            Fused features
        """
        if method == 'concat':
            return np.concatenate(features, axis=0)
        elif method == 'sum':
            return np.sum(features, axis=0)
        elif method == 'max':
            return np.max(features, axis=0)
        elif method == 'attention':
            # Simple attention-weighted fusion
            weights = self._compute_attention_weights(features)
            return np.sum([w * f for w, f in zip(weights, features)], axis=0)
        else:
            raise ValueError(f"Unknown fusion method: {method}")

    def modality_dropout(
        self,
        modalities: np.ndarray,
        dropout_prob: float = 0.2
    ) -> np.ndarray:
        """
        Randomly drop modalities during training for robustness.

        Args:
            modalities: 4D array (C, H, W, D)
            dropout_prob: Probability of dropping each modality

        Returns:
            Array with some modalities zeroed out
        """
        result = modalities.copy()
        n_modalities = modalities.shape[0]

        for i in range(n_modalities):
            if np.random.random() < dropout_prob:
                result[i] = 0

        # Ensure at least one modality remains
        if np.all(result == 0):
            keep_idx = np.random.randint(n_modalities)
            result[keep_idx] = modalities[keep_idx]

        return result

    def _compute_attention_weights(
        self,
        features: List[np.ndarray]
    ) -> List[float]:
        """Compute attention weights based on feature statistics."""
        # Simple variance-based attention
        variances = [f.var() for f in features]
        total = sum(variances) + 1e-8
        return [v / total for v in variances]


def create_brats_dataset_info(data_root: Union[str, Path]) -> Dict:
    """
    Scan a BraTS-style dataset directory and return information about available cases.

    Args:
        data_root: Root directory of BraTS dataset

    Returns:
        Dictionary with dataset statistics and case information
    """
    data_root = Path(data_root)

    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    cases = []
    for case_dir in sorted(data_root.iterdir()):
        if case_dir.is_dir():
            nifti_files = list(case_dir.glob('*.nii.gz'))
            modalities_found = []

            for f in nifti_files:
                name = f.stem.lower().replace('.nii', '')
                if 't1ce' in name or 't1c' in name or 't1gd' in name:
                    modalities_found.append('t1ce')
                elif 't1' in name and 'seg' not in name:
                    modalities_found.append('t1')
                elif 't2f' in name or 'flair' in name:
                    modalities_found.append('flair')
                elif 't2' in name:
                    modalities_found.append('t2')
                elif 'seg' in name:
                    modalities_found.append('seg')

            cases.append({
                'id': case_dir.name,
                'path': str(case_dir),
                'modalities': list(set(modalities_found)),
                'has_seg': 'seg' in modalities_found
            })

    # Compute statistics
    n_complete = sum(1 for c in cases if set(['t1', 't1ce', 't2', 'flair']).issubset(set(c['modalities'])))
    n_with_seg = sum(1 for c in cases if c['has_seg'])

    return {
        'total_cases': len(cases),
        'complete_cases': n_complete,
        'cases_with_segmentation': n_with_seg,
        'cases': cases
    }


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Multi-Modal MRI Loader Demo')
    parser.add_argument('input', type=str, help='BraTS case folder or dataset root')
    parser.add_argument('--scan-dataset', action='store_true',
                        help='Scan entire dataset directory')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for stacked volume')

    args = parser.parse_args()

    if args.scan_dataset:
        # Scan dataset
        info = create_brats_dataset_info(args.input)
        print(f"\nDataset: {args.input}")
        print(f"Total cases: {info['total_cases']}")
        print(f"Complete cases (all 4 modalities): {info['complete_cases']}")
        print(f"Cases with segmentation: {info['cases_with_segmentation']}")
    else:
        # Load single case
        loader = MultiModalLoader(verbose=True)
        volumes = loader.load_brats_case(args.input)

        print(f"\nLoaded modalities: {list(volumes.keys())}")
        for name, vol in volumes.items():
            print(f"  {name}: shape={vol.shape}, dtype={vol.dtype}")

        # Stack and normalize
        stacked = loader.normalize_and_stack(volumes)
        print(f"\nStacked volume shape: {stacked.shape}")

        if args.output:
            # Save as NIfTI - preserve spacing from first loaded modality
            # Load reference image to get affine
            nifti_files = list(Path(args.input).glob('*.nii.gz')) + list(Path(args.input).glob('*.nii'))
            if nifti_files:
                ref_img = nib.load(str(nifti_files[0]))
                affine = ref_img.affine
            else:
                affine = np.eye(4)
                print("Warning: No reference NIfTI found, using identity affine")
            img = nib.Nifti1Image(stacked.transpose(1, 2, 3, 0), affine)
            nib.save(img, args.output)
            print(f"Saved to {args.output}")
