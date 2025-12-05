from pathlib import Path
import os

import torch
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from PIL import Image

from transforms_extra import RandomGaussianNoise  # the one you already wrote

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "data" / "Testing"
OUT_DIR = ROOT / "data" / "Testing_noisy"

IMG_SIZE = 224

tfm = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    RandomGaussianNoise(p=1.0, std=0.05),  # always add noise
])

# we invert Normalize here by NOT normalizing and saving back to [0,255]
ds = ImageFolder(str(SRC_DIR))

print("Saving noisy images to:", OUT_DIR)

for img, label in ds:
    # img here is a PIL image (no transform applied yet)
    x = tfm(img)                      # tensor in [0,1] + noise
    x = torch.clamp(x, 0.0, 1.0)
    x = (x * 255).byte().squeeze(0)   # [H,W] uint8
    noisy_img = Image.fromarray(x.numpy(), mode="L")

    # build output path mirroring class folder structure
    class_name = ds.classes[label]
    class_out = OUT_DIR / class_name
    class_out.mkdir(parents=True, exist_ok=True)

    # original filename
    # ds.samples has (path, label)
    # we use same filename but in noisy folder
    # careful: we need the matching path from ds.samples
for (path, label) in ds.samples:
    img = Image.open(path).convert("L")
    x = tfm(img)
    x = torch.clamp(x, 0.0, 1.0)
    x = (x * 255).byte().squeeze(0)
    noisy_img = Image.fromarray(x.numpy(), mode="L")

    rel = Path(path).relative_to(SRC_DIR)
    out_path = OUT_DIR / rel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    noisy_img.save(out_path)

print("Done.")
