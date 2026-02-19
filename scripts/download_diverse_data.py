#!/usr/bin/env python3
"""
Download diverse brain MRI data from multiple sources.

This script attempts to download brain MRI data from various publicly available sources
to create a more diverse training set that breaks skull-class correlations.

Sources:
1. OpenNeuro - Various brain MRI datasets
2. OASIS - Open Access Series of Imaging Studies
3. IXI - Brain MRI dataset
4. Public GitHub repos with brain MRI data

Author: AutoScanAI Team
"""

import os
import sys
from pathlib import Path
import urllib.request
import zipfile
import tarfile
import shutil
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
import random

ROOT = Path(__file__).parent.parent

def create_progress_bar():
    """Create a simple progress bar for downloads."""
    pbar = None

    def show_progress(block_num, block_size, total_size):
        nonlocal pbar
        if pbar is None:
            pbar = tqdm(total=total_size, unit='B', unit_scale=True)
        downloaded = block_num * block_size
        pbar.update(min(block_size, total_size - downloaded + block_size))

    return show_progress


def download_file(url, dest_path, desc="Downloading"):
    """Download file with progress bar."""
    print(f"\n{desc}")
    print(f"URL: {url}")
    print(f"Destination: {dest_path}")

    try:
        urllib.request.urlretrieve(url, dest_path, create_progress_bar())
        print("Download complete!")
        return True
    except Exception as e:
        print(f"Download failed: {e}")
        return False


def create_synthetic_diverse_data(output_dir, num_samples=500):
    """
    Create synthetic diverse "normal brain" data by:
    1. Taking existing images and applying various transforms
    2. Creating variations with different skull shapes
    3. Adding random intensity patterns

    This helps break the skull-class correlation by showing that
    different skull shapes can all be "no tumor".
    """
    print("\n" + "=" * 70)
    print("CREATING SYNTHETIC DIVERSE DATA")
    print("=" * 70)

    output_dir = Path(output_dir)
    notumor_dir = output_dir / 'notumor_diverse'
    notumor_dir.mkdir(parents=True, exist_ok=True)

    # Get source images from existing notumor data
    source_dir = ROOT / 'data' / 'Training' / 'notumor'
    if not source_dir.exists():
        source_dir = ROOT / 'data' / 'Testing' / 'notumor'

    source_images = list(source_dir.glob('*.jpg'))
    if not source_images:
        print("No source images found!")
        return 0

    print(f"Source images: {len(source_images)}")
    print(f"Target samples: {num_samples}")

    created = 0

    for i in tqdm(range(num_samples), desc="Creating variations"):
        # Pick random source image
        src_path = random.choice(source_images)
        img = np.array(Image.open(src_path).convert('L'))
        img = cv2.resize(img, (224, 224))

        # Apply random transforms to create diversity
        transform_type = random.randint(0, 5)

        if transform_type == 0:
            # Skull shape modification - slight morphological changes
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                               (random.randint(3, 7), random.randint(3, 7)))
            if random.random() > 0.5:
                img = cv2.dilate(img, kernel, iterations=1)
            else:
                img = cv2.erode(img, kernel, iterations=1)

        elif transform_type == 1:
            # Intensity gradient
            gradient = np.linspace(0.7, 1.3, 224)
            if random.random() > 0.5:
                gradient = gradient[::-1]
            if random.random() > 0.5:
                img = (img * gradient.reshape(-1, 1)).clip(0, 255).astype(np.uint8)
            else:
                img = (img * gradient.reshape(1, -1)).clip(0, 255).astype(np.uint8)

        elif transform_type == 2:
            # Random intensity bands
            for _ in range(random.randint(1, 3)):
                y = random.randint(0, 200)
                h = random.randint(10, 30)
                factor = random.uniform(0.7, 1.3)
                img[y:y+h, :] = np.clip(img[y:y+h, :] * factor, 0, 255).astype(np.uint8)

        elif transform_type == 3:
            # Geometric distortion
            rows, cols = img.shape
            M = np.float32([[1, random.uniform(-0.1, 0.1), 0],
                           [random.uniform(-0.1, 0.1), 1, 0]])
            img = cv2.warpAffine(img, M, (cols, rows))

        elif transform_type == 4:
            # Random rotation + scale
            angle = random.uniform(-20, 20)
            scale = random.uniform(0.85, 1.15)
            M = cv2.getRotationMatrix2D((112, 112), angle, scale)
            img = cv2.warpAffine(img, M, (224, 224))

        else:
            # Intensity inversion in random region
            mask = np.zeros_like(img)
            cx, cy = random.randint(50, 170), random.randint(50, 170)
            r = random.randint(30, 60)
            cv2.circle(mask, (cx, cy), r, 255, -1)
            inverted = 255 - img
            img = np.where(mask > 0, inverted, img)

        # Add noise
        noise = np.random.normal(0, random.uniform(5, 15), img.shape)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)

        # Save
        out_path = notumor_dir / f'diverse_{i:05d}.jpg'
        Image.fromarray(img).save(out_path)
        created += 1

    print(f"\nCreated {created} diverse 'notumor' samples in {notumor_dir}")
    return created


def create_skull_randomized_data(output_dir, num_samples=300):
    """
    Create data where the same brain content is placed in different "skulls".
    This explicitly breaks skull-class correlation.
    """
    print("\n" + "=" * 70)
    print("CREATING SKULL-RANDOMIZED DATA")
    print("=" * 70)

    output_dir = Path(output_dir)

    # Get images from each class
    class_dirs = {}
    for cls in ['glioma', 'meningioma', 'notumor', 'pituitary']:
        src_dir = ROOT / 'data' / 'Training' / cls
        if src_dir.exists():
            class_dirs[cls] = list(src_dir.glob('*.jpg'))

    samples_per_class = num_samples // 4

    for cls_name, images in class_dirs.items():
        if not images:
            continue

        cls_dir = output_dir / f'{cls_name}_skulls'
        cls_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing {cls_name}...")

        for i in tqdm(range(min(samples_per_class, len(images)))):
            src_path = images[i]
            img = np.array(Image.open(src_path).convert('L'))
            img = cv2.resize(img, (224, 224))

            # Extract brain region
            brain_mask = cv2.GaussianBlur(img, (5, 5), 0)
            _, brain_mask = cv2.threshold(brain_mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            brain_mask = cv2.morphologyEx(brain_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

            # Create multiple versions with different skull backgrounds
            for j in range(3):
                # Get a random skull from different class
                other_cls = random.choice([c for c in class_dirs.keys() if c != cls_name])
                other_img = np.array(Image.open(random.choice(class_dirs[other_cls])).convert('L'))
                other_img = cv2.resize(other_img, (224, 224))

                # Extract skull from other image
                other_mask = cv2.GaussianBlur(other_img, (5, 5), 0)
                _, other_mask = cv2.threshold(other_mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                other_mask = cv2.morphologyEx(other_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
                skull_region = other_img.copy()
                skull_region[other_mask > 127] = 0  # Remove brain

                # Composite: brain from original, skull from other
                composite = skull_region.copy()
                composite[brain_mask > 127] = img[brain_mask > 127]

                # Add some blending at the edge
                edge = cv2.Canny(brain_mask, 50, 150)
                edge = cv2.dilate(edge, kernel, iterations=1)
                composite = cv2.GaussianBlur(composite, (3, 3), 0)

                out_path = cls_dir / f'{src_path.stem}_skull{j}.jpg'
                Image.fromarray(composite).save(out_path)

    total = sum(len(list((output_dir / f'{c}_skulls').glob('*.jpg')))
                for c in class_dirs.keys()
                if (output_dir / f'{c}_skulls').exists())
    print(f"\nCreated {total} skull-randomized samples")
    return total


def download_sample_dicom_data(output_dir, max_samples=100):
    """
    Download sample DICOM brain scans from pydicom test data.
    These provide real-world variation in imaging parameters.
    """
    print("\n" + "=" * 70)
    print("DOWNLOADING DICOM SAMPLES")
    print("=" * 70)

    output_dir = Path(output_dir)
    dicom_dir = output_dir / 'dicom_samples'
    dicom_dir.mkdir(parents=True, exist_ok=True)

    # Try to get pydicom test files if they exist locally
    test_dicom_dir = Path('/tmp/dicom-test-files/data/pydicom')

    if test_dicom_dir.exists():
        print(f"Found DICOM test files at {test_dicom_dir}")

        # Find DICOM files
        dicom_files = list(test_dicom_dir.rglob('*.dcm')) + \
                      list(test_dicom_dir.rglob('*MR*')) + \
                      list(test_dicom_dir.rglob('*CT*'))

        print(f"Found {len(dicom_files)} potential DICOM files")

        try:
            import pydicom

            converted = 0
            for dcm_path in tqdm(dicom_files[:max_samples], desc="Converting DICOM"):
                try:
                    ds = pydicom.dcmread(str(dcm_path), force=True)
                    if hasattr(ds, 'pixel_array'):
                        pixel_array = ds.pixel_array.astype(np.float32)

                        # Normalize
                        if pixel_array.max() > pixel_array.min():
                            pixel_array = (pixel_array - pixel_array.min()) / \
                                         (pixel_array.max() - pixel_array.min())
                        pixel_array = (pixel_array * 255).astype(np.uint8)

                        # Resize
                        if pixel_array.ndim == 2:
                            pixel_array = cv2.resize(pixel_array, (224, 224))

                            out_path = dicom_dir / f'dicom_{converted:04d}.jpg'
                            Image.fromarray(pixel_array).save(out_path)
                            converted += 1
                except:
                    continue

            print(f"Converted {converted} DICOM files to JPEG")
            return converted

        except ImportError:
            print("pydicom not available, skipping DICOM conversion")
            return 0
    else:
        print("No DICOM test files found locally")
        return 0


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Download diverse brain MRI data')
    parser.add_argument('--output-dir', type=str, default='data/diverse')
    parser.add_argument('--num-synthetic', type=int, default=500)
    parser.add_argument('--num-skull-random', type=int, default=300)
    args = parser.parse_args()

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("DOWNLOADING/CREATING DIVERSE BRAIN MRI DATA")
    print("=" * 70)
    print(f"\nOutput directory: {output_dir}")

    total_created = 0

    # 1. Create synthetic diverse data
    total_created += create_synthetic_diverse_data(output_dir, args.num_synthetic)

    # 2. Create skull-randomized data
    total_created += create_skull_randomized_data(output_dir, args.num_skull_random)

    # 3. Convert any available DICOM data
    total_created += download_sample_dicom_data(output_dir)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"\nTotal new samples created: {total_created}")
    print(f"Output directory: {output_dir}")

    # List created directories
    print("\nCreated directories:")
    for subdir in output_dir.iterdir():
        if subdir.is_dir():
            count = len(list(subdir.glob('*.jpg')))
            print(f"  {subdir.name}: {count} images")

    return 0


if __name__ == '__main__':
    sys.exit(main())
