import os
from glob import glob
from PIL import Image
from torch.utils.data import Dataset

class MixedBrainTumorDataset(Dataset):
    def __init__(self, root_dir, transform=None, use_masks=False):
        """
        Mixed dataset with class folders: 0,1,2,3
        We remap them to MRI-style labels:
            0 → notumor      → 2
            1 → glioma       → 0
            2 → meningioma   → 1
            3 → pituitary    → 3
        """
        self.root_dir  = root_dir
        self.transform = transform
        self.use_masks = use_masks

        # ----- detect image directory -----
        maybe_img_dirs = [
            os.path.join(root_dir, "images"),
            os.path.join(root_dir, "image"),
        ]
        self.img_dir = None
        for d in maybe_img_dirs:
            if os.path.isdir(d):
                self.img_dir = d
                break
        if self.img_dir is None:
            self.img_dir = root_dir

        print(f"[MixedBrainTumorDataset] Using img_dir = {self.img_dir}")

        # ----- class folders -----
        all_subdirs = [
            d for d in os.listdir(self.img_dir)
            if os.path.isdir(os.path.join(self.img_dir, d))
            and not d.startswith(".")
            and d.lower() not in ["masks", "mask", "annotations"]
        ]

        print(f"[MixedBrainTumorDataset] Found class folders: {all_subdirs}")

        self.class_names = sorted(all_subdirs)  # ['0','1','2','3']

        # ----- semantic mapping -----
        folder_semantic = {
            "0": "notumor",
            "1": "glioma",
            "2": "meningioma",
            "3": "pituitary",
        }

        target_index = {
            "glioma": 0,
            "meningioma": 1,
            "notumor": 2,
            "pituitary": 3,
        }

        # ----- final unified mapping -----
        self.class_to_idx = {}
        for folder in self.class_names:
            sem = folder_semantic[folder]      # e.g. "notumor"
            idx = target_index[sem]            # e.g. 2
            self.class_to_idx[folder] = idx

        print(f"[MixedBrainTumorDataset] class_to_idx (MRI-style): {self.class_to_idx}")

        # ----- gather image paths -----
        self.samples = []
        for cls_name in self.class_names:
            class_dir = os.path.join(self.img_dir, cls_name)

            img_paths = glob(os.path.join(class_dir, "**", "*.jpg"), recursive=True)
            img_paths += glob(os.path.join(class_dir, "**", "*.jpeg"), recursive=True)
            img_paths += glob(os.path.join(class_dir, "**", "*.png"), recursive=True)

            label = self.class_to_idx[cls_name]

            for p in img_paths:
                self.samples.append((p, label))

        print(f"[MixedBrainTumorDataset] Found {len(self.samples)} images under {self.img_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("L")

        if self.transform is not None:
            img = self.transform(img)

        return img, label
