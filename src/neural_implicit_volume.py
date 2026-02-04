"""
Neural Implicit Volume Reconstruction - NeSVoR-inspired slice-to-volume reconstruction

This module implements implicit neural representations for reconstructing 3D volumes
from sparse 2D slices, inspired by NeSVoR and NeRF-based medical imaging approaches.

Key Features:
- Resolution-agnostic reconstruction
- Continuous volume representation
- Works with sparse/irregular slice sampling
- No explicit interpolation artifacts

Reference:
- NeSVoR: https://pmc.ncbi.nlm.nih.gov/articles/PMC10287191/
- NeRP: https://med.stanford.edu/content/dam/sm/dbds/XingSR1.pdf
- INR in Medical Imaging: https://github.com/xmindflow/Awesome-Implicit-Neural-Representations-in-Medical-imaging

Usage:
    reconstructor = ImplicitVolumeReconstructor()
    reconstructor.fit_to_slices(slices, z_positions, iterations=1000)
    volume = reconstructor.render_volume(resolution=(256, 256, 64))
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Union
from pathlib import Path
import time

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.optim import Adam
    from torch.optim.lr_scheduler import CosineAnnealingLR
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class PositionalEncoding:
    """
    Positional encoding for implicit neural representations.

    Maps 3D coordinates to higher-dimensional space using sinusoidal functions,
    enabling the network to learn high-frequency details.
    """

    def __init__(self, L: int = 10, include_input: bool = True):
        """
        Args:
            L: Number of frequency bands
            include_input: Include original coordinates in output
        """
        self.L = L
        self.include_input = include_input

        # Compute output dimension
        self.out_dim = 3 * 2 * L  # sin and cos for each frequency
        if include_input:
            self.out_dim += 3

    def encode(self, coords: np.ndarray) -> np.ndarray:
        """
        Encode 3D coordinates.

        Args:
            coords: (N, 3) array of xyz coordinates in [-1, 1]

        Returns:
            (N, out_dim) encoded coordinates
        """
        encoded = []

        if self.include_input:
            encoded.append(coords)

        for i in range(self.L):
            freq = 2.0 ** i * np.pi
            encoded.append(np.sin(freq * coords))
            encoded.append(np.cos(freq * coords))

        return np.concatenate(encoded, axis=-1)

    def encode_torch(self, coords: 'torch.Tensor') -> 'torch.Tensor':
        """PyTorch version of encoding."""
        encoded = []

        if self.include_input:
            encoded.append(coords)

        for i in range(self.L):
            freq = 2.0 ** i * np.pi
            encoded.append(torch.sin(freq * coords))
            encoded.append(torch.cos(freq * coords))

        return torch.cat(encoded, dim=-1)


if TORCH_AVAILABLE:
    class ImplicitVolumeNetwork(nn.Module):
        """
        MLP that maps 3D coordinates to intensity values.

        Architecture inspired by NeRF but simplified for medical imaging.
        """

        def __init__(
            self,
            input_dim: int = 63,  # 3 + 3*2*10 for L=10
            hidden_dim: int = 256,
            num_layers: int = 8,
            skip_connections: List[int] = [4]
        ):
            """
            Args:
                input_dim: Dimension of positional encoding
                hidden_dim: Hidden layer dimension
                num_layers: Number of hidden layers
                skip_connections: Layers with skip connections to input
            """
            super().__init__()

            self.skip_connections = skip_connections
            self.num_layers = num_layers

            # Build layers
            self.layers = nn.ModuleList()

            # First layer
            self.layers.append(nn.Linear(input_dim, hidden_dim))

            # Hidden layers
            for i in range(1, num_layers):
                if i in skip_connections:
                    self.layers.append(nn.Linear(hidden_dim + input_dim, hidden_dim))
                else:
                    self.layers.append(nn.Linear(hidden_dim, hidden_dim))

            # Output layer
            self.output_layer = nn.Linear(hidden_dim, 1)

            # Activation
            self.activation = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Forward pass.

            Args:
                x: (N, input_dim) encoded coordinates

            Returns:
                (N, 1) intensity values
            """
            input_x = x
            h = x

            for i, layer in enumerate(self.layers):
                if i in self.skip_connections:
                    h = torch.cat([h, input_x], dim=-1)
                h = self.activation(layer(h))

            output = torch.sigmoid(self.output_layer(h))
            return output


    class ImplicitVolumeReconstructor:
        """
        Slice-to-volume reconstruction using implicit neural representations.

        Fits a neural network to sparse 2D slices, then samples the continuous
        representation at arbitrary resolutions.
        """

        def __init__(
            self,
            L: int = 10,
            hidden_dim: int = 256,
            num_layers: int = 8,
            device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
            verbose: bool = True
        ):
            """
            Initialize the reconstructor.

            Args:
                L: Positional encoding frequency bands
                hidden_dim: Network hidden dimension
                num_layers: Number of network layers
                device: 'cuda' or 'cpu'
                verbose: Print progress
            """
            self.device = torch.device(device)
            self.verbose = verbose

            # Positional encoding
            self.pos_encoder = PositionalEncoding(L=L)

            # Network
            self.network = ImplicitVolumeNetwork(
                input_dim=self.pos_encoder.out_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers
            ).to(self.device)

            self.fitted = False

        def fit_to_slices(
            self,
            slices: List[np.ndarray],
            z_positions: List[float],
            num_iterations: int = 1000,
            batch_size: int = 4096,
            learning_rate: float = 1e-4,
            tv_weight: float = 0.01
        ) -> Dict:
            """
            Fit the implicit representation to sparse slices.

            Args:
                slices: List of 2D slice arrays (H, W)
                z_positions: Normalized z-positions [0, 1] for each slice
                num_iterations: Training iterations
                batch_size: Points per batch
                learning_rate: Optimizer learning rate
                tv_weight: Total variation regularization weight

            Returns:
                Training history dictionary
            """
            if len(slices) < 1:
                raise ValueError("Need at least one slice")

            # Prepare training data
            all_coords = []
            all_intensities = []

            h, w = slices[0].shape

            for slice_img, z in zip(slices, z_positions):
                # Create coordinate grid for this slice
                y_coords = np.linspace(-1, 1, h)
                x_coords = np.linspace(-1, 1, w)
                yy, xx = np.meshgrid(y_coords, x_coords, indexing='ij')

                # Flatten
                coords = np.stack([
                    xx.ravel(),
                    yy.ravel(),
                    np.full(h * w, 2 * z - 1)  # Map [0,1] to [-1,1]
                ], axis=-1)

                all_coords.append(coords)
                all_intensities.append(slice_img.ravel())

            # Concatenate all slices
            all_coords = np.concatenate(all_coords, axis=0).astype(np.float32)
            all_intensities = np.concatenate(all_intensities, axis=0).astype(np.float32)

            # Convert to tensors
            coords_tensor = torch.from_numpy(all_coords).to(self.device)
            intensities_tensor = torch.from_numpy(all_intensities).unsqueeze(-1).to(self.device)

            n_points = len(all_coords)

            if self.verbose:
                print(f"[INR] Fitting to {len(slices)} slices, {n_points} points")

            # Optimizer
            optimizer = Adam(self.network.parameters(), lr=learning_rate)
            scheduler = CosineAnnealingLR(optimizer, T_max=num_iterations)

            # Training loop
            history = {'loss': [], 'mse': [], 'tv': []}
            start_time = time.time()

            self.network.train()

            for iteration in range(num_iterations):
                # Sample batch
                indices = torch.randint(0, n_points, (batch_size,), device=self.device)
                batch_coords = coords_tensor[indices]
                batch_intensities = intensities_tensor[indices]

                # Encode coordinates
                encoded = self.pos_encoder.encode_torch(batch_coords)

                # Forward pass
                pred = self.network(encoded)

                # MSE loss
                mse_loss = F.mse_loss(pred, batch_intensities)

                # Total variation regularization
                if tv_weight > 0:
                    tv_loss = self._compute_tv_loss(batch_coords, encoded)
                else:
                    tv_loss = torch.tensor(0.0, device=self.device)

                # Total loss
                loss = mse_loss + tv_weight * tv_loss

                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

                # Record history
                history['loss'].append(loss.item())
                history['mse'].append(mse_loss.item())
                history['tv'].append(tv_loss.item())

                # Progress
                if self.verbose and (iteration + 1) % 100 == 0:
                    elapsed = time.time() - start_time
                    print(f"[INR] Iter {iteration+1}/{num_iterations}, "
                          f"Loss: {loss.item():.6f}, MSE: {mse_loss.item():.6f}, "
                          f"Time: {elapsed:.1f}s")

            self.fitted = True

            if self.verbose:
                total_time = time.time() - start_time
                print(f"[INR] Fitting complete in {total_time:.1f}s")

            return history

        def render_volume(
            self,
            resolution: Tuple[int, int, int] = (256, 256, 64),
            batch_size: int = 8192
        ) -> np.ndarray:
            """
            Render the full volume at specified resolution.

            Args:
                resolution: Output volume shape (H, W, D)
                batch_size: Points per batch for inference

            Returns:
                3D numpy array
            """
            if not self.fitted:
                raise RuntimeError("Must call fit_to_slices() first")

            h, w, d = resolution

            # Create coordinate grid
            y_coords = np.linspace(-1, 1, h)
            x_coords = np.linspace(-1, 1, w)
            z_coords = np.linspace(-1, 1, d)

            # All coordinates
            zz, yy, xx = np.meshgrid(z_coords, y_coords, x_coords, indexing='ij')
            coords = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1).astype(np.float32)

            n_points = len(coords)

            if self.verbose:
                print(f"[INR] Rendering {n_points} points at resolution {resolution}")

            # Inference
            self.network.eval()
            intensities = []

            with torch.no_grad():
                for i in range(0, n_points, batch_size):
                    batch_coords = coords[i:i + batch_size]
                    batch_tensor = torch.from_numpy(batch_coords).to(self.device)
                    encoded = self.pos_encoder.encode_torch(batch_tensor)
                    pred = self.network(encoded)
                    intensities.append(pred.cpu().numpy())

            intensities = np.concatenate(intensities, axis=0).squeeze()

            # Reshape to volume (D, H, W) -> (H, W, D)
            volume = intensities.reshape(d, h, w).transpose(1, 2, 0)

            if self.verbose:
                print(f"[INR] Rendered volume shape: {volume.shape}")

            return volume

        def _compute_tv_loss(
            self,
            coords: torch.Tensor,
            encoded: torch.Tensor,
            delta: float = 0.01
        ) -> torch.Tensor:
            """Compute total variation loss for smoothness."""
            # Sample nearby points
            noise = torch.randn_like(coords) * delta
            nearby_coords = coords + noise
            nearby_encoded = self.pos_encoder.encode_torch(nearby_coords)

            pred_original = self.network(encoded)
            pred_nearby = self.network(nearby_encoded)

            return F.mse_loss(pred_original, pred_nearby)

        def save(self, path: Union[str, Path]):
            """Save model weights."""
            torch.save({
                'network': self.network.state_dict(),
                'pos_encoder_L': self.pos_encoder.L,
                'fitted': self.fitted
            }, path)

            if self.verbose:
                print(f"[INR] Model saved to {path}")

        def load(self, path: Union[str, Path]):
            """Load model weights."""
            checkpoint = torch.load(path, map_location=self.device)
            self.network.load_state_dict(checkpoint['network'])
            self.fitted = checkpoint.get('fitted', True)

            if self.verbose:
                print(f"[INR] Model loaded from {path}")


class SliceToVolumeINR:
    """
    High-level interface for slice-to-volume reconstruction.

    Combines the implicit neural representation with preprocessing
    and postprocessing steps.
    """

    def __init__(self, device: str = 'auto', verbose: bool = True):
        """
        Initialize the reconstructor.

        Args:
            device: 'cuda', 'cpu', or 'auto'
            verbose: Print progress
        """
        if device == 'auto':
            device = 'cuda' if TORCH_AVAILABLE and torch.cuda.is_available() else 'cpu'

        self.device = device
        self.verbose = verbose
        self.reconstructor = None

    def reconstruct(
        self,
        slices: List[np.ndarray],
        z_positions: List[float],
        output_resolution: Tuple[int, int, int] = (256, 256, 64),
        num_iterations: int = 1000,
        **kwargs
    ) -> np.ndarray:
        """
        Reconstruct 3D volume from sparse slices.

        Args:
            slices: List of 2D slice arrays
            z_positions: Normalized z-positions [0, 1]
            output_resolution: Target volume resolution
            num_iterations: Training iterations
            **kwargs: Additional arguments for fit_to_slices

        Returns:
            Reconstructed 3D volume
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required for neural implicit reconstruction")

        # Normalize slices
        normalized_slices = []
        for s in slices:
            s = s.astype(np.float32)
            s = (s - s.min()) / (s.max() - s.min() + 1e-8)
            normalized_slices.append(s)

        # Create reconstructor
        self.reconstructor = ImplicitVolumeReconstructor(
            device=self.device,
            verbose=self.verbose
        )

        # Fit to slices
        self.reconstructor.fit_to_slices(
            normalized_slices,
            z_positions,
            num_iterations=num_iterations,
            **kwargs
        )

        # Render volume
        volume = self.reconstructor.render_volume(output_resolution)

        return volume


# Fallback for when PyTorch is not available
if not TORCH_AVAILABLE:
    class ImplicitVolumeReconstructor:
        """Placeholder when PyTorch not available."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "PyTorch required for neural implicit reconstruction. "
                "Install with: pip install torch"
            )

    class SliceToVolumeINR:
        """Placeholder when PyTorch not available."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "PyTorch required for neural implicit reconstruction. "
                "Install with: pip install torch"
            )


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Neural Implicit Volume Reconstruction')
    parser.add_argument('--input', type=str, help='Input NIfTI file to extract slices from')
    parser.add_argument('--output', '-o', type=str, default='reconstructed.nii.gz',
                        help='Output NIfTI file')
    parser.add_argument('--n-slices', type=int, default=5,
                        help='Number of slices to use for reconstruction')
    parser.add_argument('--iterations', type=int, default=1000,
                        help='Training iterations')
    parser.add_argument('--resolution', type=int, nargs=3, default=[128, 128, 64],
                        help='Output resolution (H W D)')

    args = parser.parse_args()

    if args.input:
        # Load and extract slices
        try:
            import nibabel as nib
            img = nib.load(args.input)
            volume = img.get_fdata()

            # Extract sparse slices
            d = volume.shape[2]
            indices = np.linspace(0, d - 1, args.n_slices, dtype=int)
            slices = [volume[:, :, i] for i in indices]
            z_positions = [i / (d - 1) for i in indices]

            print(f"Extracted {len(slices)} slices at positions: {indices}")

        except ImportError:
            print("nibabel required for NIfTI loading")
            exit(1)
    else:
        # Demo with synthetic data
        print("No input provided, using synthetic demo data")
        h, w = 64, 64
        slices = []
        z_positions = []

        for z in [0.0, 0.25, 0.5, 0.75, 1.0]:
            # Create simple pattern
            y, x = np.ogrid[:h, :w]
            pattern = np.sin(x * 0.2) * np.cos(y * 0.2) * (1 - abs(z - 0.5))
            pattern = (pattern - pattern.min()) / (pattern.max() - pattern.min())
            slices.append(pattern.astype(np.float32))
            z_positions.append(z)

    # Reconstruct
    reconstructor = SliceToVolumeINR(verbose=True)
    volume = reconstructor.reconstruct(
        slices,
        z_positions,
        output_resolution=tuple(args.resolution),
        num_iterations=args.iterations
    )

    print(f"Reconstructed volume shape: {volume.shape}")
    print(f"Value range: [{volume.min():.3f}, {volume.max():.3f}]")

    # Save
    try:
        import nibabel as nib
        nib.save(nib.Nifti1Image(volume, np.eye(4)), args.output)
        print(f"Saved to {args.output}")
    except ImportError:
        print("nibabel not available, skipping save")
