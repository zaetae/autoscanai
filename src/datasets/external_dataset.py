#!/usr/bin/env python3
"""
External Brain MRI Dataset Loader

Supports multiple dataset formats:
1. Folder per class: root/<class_name>/*.jpg
2. CSV format: root/images/... + labels.csv with filename + label

Maps external labels to our 4 classes: glioma, meningioma, pituitary, notumor
"""

import pandas as pd
from pathlib import Path
from typing import Dict, Optional, Tuple, List
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


class ExternalBrainMRIDataset(Dataset):
    """
    Flexible dataset loader for external brain MRI datasets.
    
    Supports:
    - Folder-based structure (ImageFolder style)
    - CSV-based structure with image paths and labels
    - Automatic format detection
    - Label mapping to standardized 4 classes
    - Grayscale conversion + normalization
    """
    
    # Standard 4 classes
    STANDARD_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
    
    def __init__(
        self,
        data_root: str,
        format: str = "auto",  # "folders", "csv", or "auto"
        csv_path: Optional[str] = None,
        image_col: str = "filename",
        label_col: str = "label",
        label_map: Optional[Dict[str, str]] = None,
        transform: Optional[T.Compose] = None,
    ):
        """
        Args:
            data_root: Root directory of the dataset
            format: Dataset format - "folders", "csv", or "auto"
            csv_path: Path to CSV file (for CSV format)
            image_col: Column name for image filenames in CSV
            label_col: Column name for labels in CSV
            label_map: Dict mapping external labels to our 4 classes
                      e.g., {"Glioma": "glioma", "No Tumor": "notumor"}
            transform: Optional transforms (if None, uses default grayscale + normalize)
        """
        self.data_root = Path(data_root)
        self.format = format
        self.label_map = label_map or {}
        
        # Default transform: grayscale + resize + normalize
        if transform is None:
            self.transform = T.Compose([
                T.Grayscale(num_output_channels=1),
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.485], std=[0.229]),
            ])
        else:
            self.transform = transform
        
        # Auto-detect format if needed
        if self.format == "auto":
            self.format = self._detect_format(csv_path)
        
        # Load samples based on format
        if self.format == "folders":
            self.samples, self.skipped = self._load_from_folders()
        elif self.format == "csv":
            if csv_path is None:
                raise ValueError("csv_path must be provided for CSV format")
            self.samples, self.skipped = self._load_from_csv(
                csv_path, image_col, label_col
            )
        else:
            raise ValueError(f"Unknown format: {self.format}")
        
        # Create class_to_idx mapping
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.STANDARD_CLASSES)}
        
        print(f"\n[ExternalBrainMRIDataset]")
        print(f"  Format: {self.format}")
        print(f"  Root: {self.data_root}")
        print(f"  Total samples: {len(self.samples)}")
        print(f"  Skipped samples: {self.skipped}")
        print(f"  Label mapping: {self.label_map}")
        print(f"  Class distribution:")
        self._print_class_distribution()
    
    def _detect_format(self, csv_path: Optional[str]) -> str:
        """Auto-detect dataset format"""
        if csv_path and Path(csv_path).exists():
            return "csv"
        
        # Check if folder structure exists
        subdirs = [d for d in self.data_root.iterdir() if d.is_dir()]
        if len(subdirs) > 0:
            # Check if subdirs contain images
            for subdir in subdirs[:3]:  # Check first 3 subdirs
                images = list(subdir.glob("*.jpg")) + list(subdir.glob("*.png"))
                if len(images) > 0:
                    return "folders"
        
        # Default to folders
        return "folders"
    
    def _load_from_folders(self) -> Tuple[List[Tuple[Path, int]], int]:
        """Load samples from folder-based structure"""
        samples = []
        skipped = 0
        
        # Iterate through subdirectories (each is a class)
        for class_dir in sorted(self.data_root.iterdir()):
            if not class_dir.is_dir():
                continue
            
            raw_label = class_dir.name
            
            # Map to standard class
            mapped_label = self._map_label(raw_label)
            if mapped_label is None:
                # Skip this entire class
                n_images = len(list(class_dir.glob("*.jpg"))) + len(list(class_dir.glob("*.png")))
                skipped += n_images
                print(f"  Skipping unmapped class: {raw_label} ({n_images} images)")
                continue
            
            label_idx = self.class_to_idx[mapped_label]
            
            # Load all images in this class
            for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
                for img_path in class_dir.glob(ext):
                    samples.append((img_path, label_idx))
        
        return samples, skipped
    
    def _load_from_csv(
        self, csv_path: str, image_col: str, label_col: str
    ) -> Tuple[List[Tuple[Path, int]], int]:
        """Load samples from CSV file"""
        samples = []
        skipped = 0
        
        df = pd.read_csv(csv_path)
        
        for _, row in df.iterrows():
            filename = row[image_col]
            raw_label = str(row[label_col])
            
            # Map to standard class
            mapped_label = self._map_label(raw_label)
            if mapped_label is None:
                skipped += 1
                continue
            
            label_idx = self.class_to_idx[mapped_label]
            
            # Construct full path
            img_path = self.data_root / filename
            if not img_path.exists():
                # Try alternative paths
                img_path = self.data_root / "images" / filename
                if not img_path.exists():
                    skipped += 1
                    continue
            
            samples.append((img_path, label_idx))
        
        return samples, skipped
    
    def _map_label(self, raw_label: str) -> Optional[str]:
        """
        Map external label to one of our 4 standard classes.
        Returns None if label cannot be mapped (will be skipped).
        """
        # Normalize raw label
        raw_label_lower = raw_label.lower().strip()
        
        # Check if in label_map
        if raw_label in self.label_map:
            return self.label_map[raw_label]
        if raw_label_lower in self.label_map:
            return self.label_map[raw_label_lower]
        
        # Try direct matching (case-insensitive)
        for std_class in self.STANDARD_CLASSES:
            if raw_label_lower == std_class:
                return std_class
            # Handle common variations
            if std_class == "notumor" and raw_label_lower in ["no_tumor", "no tumor", "normal", "healthy"]:
                return "notumor"
        
        # No mapping found
        return None
    
    def _print_class_distribution(self):
        """Print distribution of samples across classes"""
        class_counts = {cls: 0 for cls in self.STANDARD_CLASSES}
        for _, label_idx in self.samples:
            class_name = self.STANDARD_CLASSES[label_idx]
            class_counts[class_name] += 1
        
        for cls in self.STANDARD_CLASSES:
            print(f"    {cls:12s}: {class_counts[cls]:5d}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        """
        Returns:
            image: Transformed tensor [1, 224, 224]
            label: Class index (0-3)
            filepath: String path for debugging
        """
        img_path, label_idx = self.samples[idx]
        
        # Load image
        try:
            img = Image.open(img_path).convert("RGB")  # Load as RGB first
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a black image as fallback
            img = Image.new("RGB", (224, 224), color=0)
        
        # Apply transforms (includes grayscale conversion)
        if self.transform:
            img = self.transform(img)
        
        return img, label_idx, str(img_path)


def create_default_label_map(dataset_name: str) -> Dict[str, str]:
    """
    Create default label mappings for common Kaggle datasets.
    
    Args:
        dataset_name: Name of the dataset (e.g., "kaggle_brain_tumor_1")
    
    Returns:
        Dictionary mapping external labels to standard classes
    """
    # Common mappings
    common_maps = {
        # Standard mapping (already matches)
        "standard": {
            "glioma": "glioma",
            "meningioma": "meningioma",
            "pituitary": "pituitary",
            "notumor": "notumor",
            "no_tumor": "notumor",
        },
        # Capitalized versions
        "capitalized": {
            "Glioma": "glioma",
            "Meningioma": "meningioma",
            "Pituitary": "pituitary",
            "No Tumor": "notumor",
            "Normal": "notumor",
        },
        # Underscore versions
        "underscore": {
            "glioma_tumor": "glioma",
            "meningioma_tumor": "meningioma",
            "pituitary_tumor": "pituitary",
            "no_tumor": "notumor",
        },
    }
    
    # Combine all common mappings
    combined_map = {}
    for mapping in common_maps.values():
        combined_map.update(mapping)
    
    return combined_map
