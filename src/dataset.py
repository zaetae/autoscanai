# src/dataset.py
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
import torchvision.transforms as T

class BrainTumorJPEGRaw(Dataset):
    """JPEG classification dataset: glioma / meningioma / notumor / pituitary."""
    def __init__(self, root_dir, transform=None, valid_exts=(".jpg", ".jpeg", ".png")):
        self.root = Path(root_dir)
        self.transform = transform
        self.valid_exts = valid_exts

        self.class_to_idx = {
            "glioma": 0,
            "meningioma": 1,
            "notumor": 2,
            "pituitary": 3,
        }

        self.samples = []
        for cls_name, idx in self.class_to_idx.items():
            cls_dir = self.root / cls_name
            if not cls_dir.exists():
                continue
            for p in cls_dir.rglob("*"):
                if p.suffix.lower() in self.valid_exts:
                    self.samples.append((p, idx))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No images found under {root_dir}. "
                f"Expect subfolders: {list(self.class_to_idx.keys())}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        try:
            img = Image.open(path).convert("L")  # grayscale
        except UnidentifiedImageError:
            return self.__getitem__((i + 1) % len(self.samples))

        if self.transform:
            img = self.transform(img)

        return img, label