#!/usr/bin/env python3
"""
MedSAM Segmentation Wrapper

Provides integration with MedSAM (Medical Segment Anything Model) for 
improved tumor segmentation using bounding box prompts.

Target checkpoint: medsam_vit_b.pth (ViT-B backbone)

References:
- MedSAM: https://github.com/bowang-lab/MedSAM
- Paper: "Segment Anything in Medical Images"

Author: AutoScanAI Team
"""

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Tuple, Optional, Union
from PIL import Image


class MedSAMSegmenter:
    """
    MedSAM wrapper for medical image segmentation with bbox prompts.
    
    Requires:
    - MedSAM checkpoint: medsam_vit_b.pth
    - Dependencies: segment-anything-med (or segment-anything)
    """
    
    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: str = "cpu"
    ):
        """
        Initialize MedSAM segmenter.
        
        Args:
            checkpoint_path: Path to medsam_vit_b.pth checkpoint
            device: Device for inference ('cpu' or 'cuda')
            
        Raises:
            RuntimeError: If checkpoint or dependencies are missing
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device
        self.model = None
        
        # Validate checkpoint exists
        if not self.checkpoint_path.exists():
            raise RuntimeError(
                f"MedSAM checkpoint not found: {self.checkpoint_path}\n"
                "\n"
                "To use MedSAM segmentation:\n"
                "1. Download medsam_vit_b.pth from:\n"
                "   https://github.com/bowang-lab/MedSAM/releases\n"
                "2. Place it in a known location (e.g., ./checkpoints/)\n"
                "3. Run with: --use_medsam --medsam_ckpt /path/to/medsam_vit_b.pth\n"
                "\n"
                "Alternatively, use the default segmentation (no --use_medsam flag)."
            )
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """
        Load MedSAM model from checkpoint.
        
        Raises:
            RuntimeError: If dependencies are missing or model loading fails
        """
        try:
            # Try importing segment_anything
            from segment_anything import sam_model_registry
        except ImportError:
            raise RuntimeError(
                "MedSAM requires 'segment-anything' package.\n"
                "\n"
                "Install with:\n"
                "  pip install git+https://github.com/facebookresearch/segment-anything.git\n"
                "\n"
                "Or for medical-specific version:\n"
                "  pip install git+https://github.com/bowang-lab/MedSAM.git\n"
                "\n"
                "Alternatively, use default segmentation (no --use_medsam flag)."
            )
        
        try:
            # Load MedSAM model (ViT-B backbone)
            print(f"[MedSAM] Loading checkpoint: {self.checkpoint_path}")
            
            # MedSAM uses SAM ViT-B architecture
            self.model = sam_model_registry["vit_b"](checkpoint=str(self.checkpoint_path))
            self.model.to(self.device)
            self.model.eval()
            
            print(f"[MedSAM] Model loaded successfully on {self.device}")
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to load MedSAM checkpoint: {e}\n"
                "\n"
                "Possible issues:\n"
                "1. Checkpoint file is corrupted - try re-downloading\n"
                "2. Checkpoint format mismatch - ensure you have medsam_vit_b.pth\n"
                "3. Insufficient memory - try using CPU (--device cpu)\n"
                "\n"
                "Use default segmentation if MedSAM is not available (no --use_medsam flag)."
            )
    
    def segment_with_bbox(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        return_logits: bool = False
    ) -> np.ndarray:
        """
        Segment image using bounding box prompt.
        
        Args:
            image: Input image (H, W) or (H, W, 3), values in [0, 1] or [0, 255]
            bbox: Bounding box (x0, y0, x1, y1) in pixel coordinates
            return_logits: Return raw logits instead of binary mask
            
        Returns:
            mask: Binary segmentation mask (H, W) or logits if return_logits=True
        """
        from segment_anything.utils.transforms import ResizeLongestSide
        
        # Prepare image
        if image.ndim == 2:
            # Convert grayscale to RGB
            image_rgb = np.stack([image] * 3, axis=-1)
        else:
            image_rgb = image
        
        # Ensure uint8 [0, 255]
        if image_rgb.dtype == np.float32 or image_rgb.dtype == np.float64:
            if image_rgb.max() <= 1.0:
                image_rgb = (image_rgb * 255).astype(np.uint8)
            else:
                image_rgb = image_rgb.astype(np.uint8)
        
        H, W = image_rgb.shape[:2]
        
        # Prepare bbox prompt (MedSAM expects [x0, y0, x1, y1])
        bbox_np = np.array(bbox, dtype=np.float32)
        
        # Resize image to model input size (1024x1024 for SAM)
        transform = ResizeLongestSide(self.model.image_encoder.img_size)
        image_transformed = transform.apply_image(image_rgb)
        image_tensor = torch.as_tensor(image_transformed, device=self.device)
        image_tensor = image_tensor.permute(2, 0, 1).contiguous()[None, :, :, :]
        
        # Encode image
        with torch.no_grad():
            image_embedding = self.model.image_encoder(image_tensor)
            
            # Transform bbox to model input space
            bbox_transformed = transform.apply_boxes(bbox_np[None, :], (H, W))
            bbox_tensor = torch.as_tensor(bbox_transformed, dtype=torch.float, device=self.device)
            
            # Generate mask
            sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
                points=None,
                boxes=bbox_tensor,
                masks=None,
            )
            
            low_res_masks, iou_predictions = self.model.mask_decoder(
                image_embeddings=image_embedding,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )
        
        # Upscale mask to original resolution
        masks = self.model.postprocess_masks(
            low_res_masks,
            input_size=(image_transformed.shape[0], image_transformed.shape[1]),
            original_size=(H, W)
        )
        
        # Extract mask
        mask = masks[0, 0].cpu().numpy()
        
        if return_logits:
            return mask
        else:
            return mask > 0.0
    
    def segment_with_point(
        self,
        image: np.ndarray,
        point: Tuple[int, int],
        label: int = 1,
        return_logits: bool = False
    ) -> np.ndarray:
        """
        Segment image using point prompt.
        
        Args:
            image: Input image (H, W) or (H, W, 3)
            point: Point coordinates (x, y) in pixel coordinates
            label: Point label (1=foreground, 0=background)
            return_logits: Return raw logits instead of binary mask
            
        Returns:
            mask: Binary segmentation mask (H, W) or logits if return_logits=True
        """
        # Point prompting implementation (similar to bbox)
        # For now, this is a placeholder - bbox-only is the priority
        raise NotImplementedError(
            "Point prompting not yet implemented. Use bbox prompting instead."
        )


def create_medsam_segmenter(
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: str = "cpu"
) -> Optional[MedSAMSegmenter]:
    """
    Factory function to create MedSAM segmenter.
    
    Args:
        checkpoint_path: Path to medsam_vit_b.pth (None to skip)
        device: Device for inference
        
    Returns:
        MedSAM segmenter instance or None if checkpoint not provided
        
    Raises:
        RuntimeError: If checkpoint path provided but loading fails
    """
    if checkpoint_path is None:
        return None
    
    return MedSAMSegmenter(checkpoint_path=checkpoint_path, device=device)
