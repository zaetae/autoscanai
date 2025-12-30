#!/usr/bin/env python3
"""
MedSAM Segmentation Wrapper

Provides integration with MedSAM (Medical Segment Anything Model) for 
improved tumor segmentation using bounding box prompts.

Supports two loading modes:
1. Local checkpoint: medsam_vit_b.pth (ViT-B backbone)
2. Hugging Face: wanglab/medsam-vit-base

References:
- MedSAM: https://github.com/bowang-lab/MedSAM
- Paper: "Segment Anything in Medical Images"
- HF Model: https://huggingface.co/wanglab/medsam-vit-base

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
    
    Supports two loading modes:
    1. Local checkpoint: --medsam-ckpt /path/to/medsam_vit_b.pth
    2. Hugging Face: --medsam-model-id wanglab/medsam-vit-base
    """
    
    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        model_id: Optional[str] = None,
        device: str = "cpu"
    ):
        """
        Initialize MedSAM segmenter.
        
        Args:
            checkpoint_path: Path to local medsam_vit_b.pth checkpoint (mode A)
            model_id: Hugging Face model ID (mode B), e.g., 'wanglab/medsam-vit-base'
            device: Device for inference ('cpu' or 'cuda')
            
        Raises:
            RuntimeError: If neither mode is specified or dependencies are missing
        """
        if checkpoint_path is None and model_id is None:
            raise RuntimeError(
                "MedSAM requires either checkpoint_path or model_id.\n"
                "\n"
                "Option A - Local checkpoint:\n"
                "  --use-medsam --medsam-ckpt /path/to/medsam_vit_b.pth\n"
                "\n"
                "Option B - Hugging Face (recommended):\n"
                "  --use-medsam --medsam-model-id wanglab/medsam-vit-base\n"
            )
        
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.model_id = model_id
        self.device = device
        self.model = None
        self.mode = "hf" if model_id else "local"
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """
        Load MedSAM model from either local checkpoint or Hugging Face.
        
        Raises:
            RuntimeError: If dependencies are missing or model loading fails
        """
        if self.mode == "hf":
            self._load_from_huggingface()
        else:
            self._load_from_checkpoint()
    
    def _load_from_huggingface(self):
        """
        Load MedSAM model from Hugging Face.
        """
        try:
            from transformers import SamModel, SamProcessor
        except ImportError:
            raise RuntimeError(
                "Hugging Face mode requires 'transformers' package.\n"
                "\n"
                "Install with:\n"
                "  pip install transformers\n"
                "\n"
                "Or use local checkpoint mode:\n"
                "  --use-medsam --medsam-ckpt /path/to/medsam_vit_b.pth\n"
            )
        
        try:
            print(f"[MedSAM] Loading from Hugging Face: {self.model_id}")
            
            # Load model and processor
            self.model = SamModel.from_pretrained(self.model_id)
            self.processor = SamProcessor.from_pretrained(self.model_id)
            self.model.to(self.device)
            self.model.eval()
            
            print(f"[MedSAM] Model loaded successfully on {self.device}")
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to load MedSAM from Hugging Face: {e}\n"
                "\n"
                "Possible issues:\n"
                "1. Model ID not found - check https://huggingface.co/{self.model_id}\n"
                "2. Network connection issue - check internet connectivity\n"
                "3. Insufficient memory - try using CPU (--device cpu)\n"
                "\n"
                "Alternatively, use local checkpoint mode or default segmentation.\n"
            )
    
    def _load_from_checkpoint(self):
        """
        Load MedSAM model from local checkpoint.
        """
        # Validate checkpoint exists
        if not self.checkpoint_path.exists():
            raise RuntimeError(
                f"MedSAM checkpoint not found: {self.checkpoint_path}\n"
                "\n"
                "To use local checkpoint mode:\n"
                "1. Download medsam_vit_b.pth from:\n"
                "   https://github.com/bowang-lab/MedSAM/releases\n"
                "2. Place it in a known location (e.g., ./checkpoints/)\n"
                "3. Run with: --use-medsam --medsam-ckpt /path/to/medsam_vit_b.pth\n"
                "\n"
                "Or use Hugging Face mode (recommended):\n"
                "  --use-medsam --medsam-model-id wanglab/medsam-vit-base\n"
            )
        
        try:
            # Try importing segment_anything
            from segment_anything import sam_model_registry
        except ImportError:
            raise RuntimeError(
                "Local checkpoint mode requires 'segment-anything' package.\n"
                "\n"
                "Install with:\n"
                "  pip install git+https://github.com/facebookresearch/segment-anything.git\n"
                "\n"
                "Or use Hugging Face mode (recommended):\n"
                "  pip install transformers\n"
                "  --use-medsam --medsam-model-id wanglab/medsam-vit-base\n"
            )
        
        try:
            print(f"[MedSAM] Loading checkpoint: {self.checkpoint_path}")
            
            # MedSAM uses SAM ViT-B architecture
            self.model = sam_model_registry["vit_b"](checkpoint=str(self.checkpoint_path))
            self.model.to(self.device)
            self.model.eval()
            self.processor = None  # Not used in local mode
            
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
                "Or use Hugging Face mode (recommended):\n"
                "  --use-medsam --medsam-model-id wanglab/medsam-vit-base\n"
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
        if self.mode == "hf":
            return self._segment_with_bbox_hf(image, bbox, return_logits)
        else:
            return self._segment_with_bbox_local(image, bbox, return_logits)
    
    def _segment_with_bbox_hf(self, image, bbox, return_logits):
        """
        Segment using Hugging Face transformers API.
        """
        # Prepare image
        if image.ndim == 2:
            image_rgb = np.stack([image] * 3, axis=-1)
        else:
            image_rgb = image
        
        # Ensure uint8 [0, 255]
        if image_rgb.dtype == np.float32 or image_rgb.dtype == np.float64:
            if image_rgb.max() <= 1.0:
                image_rgb = (image_rgb * 255).astype(np.uint8)
            else:
                image_rgb = image_rgb.astype(np.uint8)
        
        # Convert to PIL Image for processor
        from PIL import Image as PILImage
        pil_image = PILImage.fromarray(image_rgb)
        
        # Prepare inputs with bbox prompt
        # HF format: [[x0, y0, x1, y1]]
        input_boxes = [[[bbox[0], bbox[1], bbox[2], bbox[3]]]]
        
        inputs = self.processor(
            pil_image,
            input_boxes=input_boxes,
            return_tensors="pt"
        ).to(self.device)
        
        # Generate mask
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Get mask from outputs
        masks = self.processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu()
        )
        
        # Extract first mask
        mask = masks[0][0, 0].numpy()
        
        if return_logits:
            return mask
        else:
            # Return boolean mask
            binary_mask = mask > 0.0
            return binary_mask.astype(bool)
    
    def _segment_with_bbox_local(self, image, bbox, return_logits):
        """
        Segment using local checkpoint with segment_anything.
        """
        from segment_anything.utils.transforms import ResizeLongestSide
        
        # Prepare image
        if image.ndim == 2:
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
        
        # Prepare bbox prompt
        bbox_np = np.array(bbox, dtype=np.float32)
        
        # Resize image to model input size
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
    model_id: Optional[str] = None,
    device: str = "cpu"
) -> Optional[MedSAMSegmenter]:
    """
    Factory function to create MedSAM segmenter.
    
    Args:
        checkpoint_path: Path to local medsam_vit_b.pth (mode A)
        model_id: Hugging Face model ID (mode B)
        device: Device for inference
        
    Returns:
        MedSAM segmenter instance or None if neither mode specified
        
    Raises:
        RuntimeError: If loading fails
    """
    if checkpoint_path is None and model_id is None:
        return None
    
    return MedSAMSegmenter(
        checkpoint_path=checkpoint_path,
        model_id=model_id,
        device=device
    )
