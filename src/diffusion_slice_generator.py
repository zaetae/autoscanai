#!/usr/bin/env python3
"""
Diffusion-Based Slice Generator

Uses diffusion models (e.g., Stable Diffusion) to synthesize adjacent MRI slices
from a single input slice for 3D volume reconstruction.

This is a DEMO-QUALITY implementation for research purposes.
Generated slices are synthetic and should not be used for clinical decisions.

Author: AutoScanAI Team
"""

import numpy as np
import torch
from PIL import Image
from typing import List, Optional
import warnings

warnings.filterwarnings('ignore')


class DiffusionSliceGenerator:
    """
    Generate synthetic MRI slices using diffusion models.
    
    Uses image-to-image diffusion to synthesize adjacent slices from a single input,
    with increasing strength as distance from the original slice increases.
    """
    
    def __init__(self, model_id: str, device: str = "cpu"):
        """
        Initialize diffusion slice generator.
        
        Args:
            model_id: Hugging Face model ID (e.g., "stabilityai/stable-diffusion-2-1")
            device: Device for inference ("cpu" or "cuda")
        """
        self.model_id = model_id
        self.device = device
        self.pipeline = None
        
        # Check dependencies
        try:
            from diffusers import StableDiffusionImg2ImgPipeline
        except ImportError:
            raise RuntimeError(
                "Diffusion backend requires 'diffusers' package.\n"
                "Install with:\n"
                "  pip install diffusers>=0.25.0\n"
                "\n"
                "Also ensure you have transformers and accelerate:\n"
                "  pip install transformers>=4.35.0 accelerate>=0.25.0"
            )
        
        print(f"[Diffusion] Loading model: {model_id}")
        print(f"[Diffusion] Device: {device}")
        
        try:
            # Load Stable Diffusion img2img pipeline
            self.pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                safety_checker=None,  # Disable for medical images
                requires_safety_checker=False
            )
            self.pipeline = self.pipeline.to(device)
            
            # Enable memory optimizations
            if device == "cpu":
                self.pipeline.enable_attention_slicing()
            else:
                self.pipeline.enable_model_cpu_offload()
            
            print(f"[Diffusion] Model loaded successfully")
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to load diffusion model '{model_id}'.\n"
                f"Error: {e}\n"
                f"\n"
                f"Try a different model ID or check your internet connection.\n"
                f"Recommended models:\n"
                f"  - stabilityai/stable-diffusion-2-1\n"
                f"  - runwayml/stable-diffusion-v1-5"
            )
    
    def generate_slices(
        self,
        slice_2d: np.ndarray,
        num_slices: int,
        strength_schedule: Optional[List[float]] = None,
        guidance_scale: float = 4.0,
        num_inference_steps: int = 20,
        seed: int = 0
    ) -> List[np.ndarray]:
        """
        Generate a stack of synthetic slices from a single input slice.
        
        The input slice is placed at the center, and adjacent slices are synthesized
        with increasing strength (more variation) as distance increases.
        
        Args:
            slice_2d: Input 2D slice (H, W) normalized to [0, 1]
            num_slices: Total number of slices to generate
            strength_schedule: Strength values for each slice (0=identical, 1=completely new)
                              If None, uses linear schedule from 0.15 to 0.65
            guidance_scale: Classifier-free guidance scale (higher = more prompt adherence)
            num_inference_steps: Number of denoising steps
            seed: Random seed for reproducibility
            
        Returns:
            List of 2D numpy arrays (H, W) in [0, 1] range
        """
        print(f"\n[Diffusion] Generating {num_slices} slices...")
        print(f"[Diffusion] Parameters: guidance={guidance_scale}, steps={num_inference_steps}, seed={seed}")
        
        # Set random seed
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        # Prepare input image
        H, W = slice_2d.shape
        
        # Convert to RGB PIL Image (diffusion models expect RGB)
        slice_rgb = np.stack([slice_2d] * 3, axis=-1)
        slice_pil = Image.fromarray((slice_rgb * 255).astype(np.uint8))
        
        # Resize to model's expected size (512x512 for most SD models)
        model_size = 512
        slice_pil_resized = slice_pil.resize((model_size, model_size), Image.BILINEAR)
        
        # Create strength schedule if not provided
        if strength_schedule is None:
            center_idx = num_slices // 2
            strength_schedule = []
            for i in range(num_slices):
                distance = abs(i - center_idx)
                max_distance = max(center_idx, num_slices - center_idx - 1)
                # Linear interpolation from 0.15 (center) to 0.65 (edges)
                strength = 0.15 + (0.65 - 0.15) * (distance / max(max_distance, 1))
                strength_schedule.append(strength)
        
        # Generic medical imaging prompt
        prompt = "medical brain MRI scan, grayscale, high quality, detailed anatomy"
        negative_prompt = "color, cartoon, drawing, painting, text, watermark, low quality, blurry"
        
        # Generate slices
        slices = []
        center_idx = num_slices // 2
        
        for i in range(num_slices):
            strength = strength_schedule[i]
            
            if i == center_idx:
                # Use original slice at center
                print(f"  [Diffusion] Slice {i+1}/{num_slices}: Original (center)")
                slices.append(slice_2d)
            else:
                # Generate synthetic slice
                print(f"  [Diffusion] Slice {i+1}/{num_slices}: Synthesizing (strength={strength:.2f})...")
                
                try:
                    # Run img2img diffusion
                    with torch.no_grad():
                        result = self.pipeline(
                            prompt=prompt,
                            negative_prompt=negative_prompt,
                            image=slice_pil_resized,
                            strength=strength,
                            guidance_scale=guidance_scale,
                            num_inference_steps=num_inference_steps,
                            generator=generator
                        )
                    
                    # Extract generated image
                    generated_pil = result.images[0]
                    
                    # Convert back to grayscale and resize to original size
                    generated_gray = generated_pil.convert('L')
                    generated_gray = generated_gray.resize((W, H), Image.BILINEAR)
                    generated_array = np.array(generated_gray).astype(np.float32) / 255.0
                    
                    slices.append(generated_array)
                    
                except Exception as e:
                    print(f"  [Diffusion] Warning: Failed to generate slice {i+1}, using original: {e}")
                    slices.append(slice_2d)
        
        print(f"[Diffusion] ✓ Generated {len(slices)} slices")
        return slices
    
    def __del__(self):
        """Cleanup GPU memory"""
        if self.pipeline is not None:
            del self.pipeline
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
