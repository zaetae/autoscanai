#!/usr/bin/env python3
"""Verify the diverse-trained model's brain masking test performance."""

import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


def create_brain_mask(image):
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, [largest], -1, 255, -1)
    return mask


class TestDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.transform = transform
        self.samples = []
        data_dir = Path(data_dir)
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = data_dir / cls_name
            if cls_dir.exists():
                for img_path in cls_dir.glob('*.jpg'):
                    self.samples.append((img_path, cls_idx))
        print(f"Loaded {len(self.samples)} test samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = np.array(Image.open(img_path).convert('L'))
        img = cv2.resize(img, (224, 224))
        brain_mask = create_brain_mask(img)
        skull_only = img.copy()
        skull_only[brain_mask > 127] = 0
        img = cv2.equalizeHist(img)
        skull_only = cv2.equalizeHist(skull_only)

        def to_tensor(arr):
            arr_rgb = np.stack([arr] * 3, axis=-1)
            pil = Image.fromarray(arr_rgb)
            if self.transform:
                return self.transform(pil)
            return transforms.ToTensor()(pil)

        return {
            'image': to_tensor(img),
            'label': label,
            'skull_only': to_tensor(skull_only),
            'name': img_path.name,
        }


class DiverseModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    model_path = ROOT / 'models' / 'autoscanai_diverse_trained.pth'
    print(f"\nLoading: {model_path.name}")

    model = DiverseModel(num_classes=4)
    checkpoint = torch.load(str(model_path), map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"Saved at epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"Saved val acc: {checkpoint.get('val_acc', 'N/A'):.1%}")
    print(f"Saved mask test: {checkpoint.get('mask_test', {})}")

    # Test
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    test_dataset = TestDataset(ROOT / 'data' / 'Testing', val_transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)

    # Classification accuracy
    correct = 0
    total = 0

    # Brain masking test
    passed = 0
    results = []

    print("\nRunning evaluation...")
    with torch.no_grad():
        for batch in tqdm(test_loader):
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            skull_only = batch['skull_only'].to(device)

            # Classification
            logits = model(images)
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

            # Brain masking
            probs_orig = F.softmax(logits, dim=1)
            conf_orig = probs_orig.max(dim=1)[0]

            logits_skull = model(skull_only)
            probs_skull = F.softmax(logits_skull, dim=1)
            conf_skull = probs_skull.max(dim=1)[0]

            for i in range(len(labels)):
                passed_this = conf_skull[i].item() < 0.4
                if passed_this:
                    passed += 1
                results.append({
                    'orig_conf': conf_orig[i].item(),
                    'skull_conf': conf_skull[i].item(),
                    'passed': passed_this
                })

    print("\n" + "=" * 60)
    print("VERIFICATION RESULTS")
    print("=" * 60)
    print(f"\nClassification Accuracy: {correct/total:.1%}")
    print(f"\nBrain Masking Test:")
    print(f"  Pass rate: {passed/len(results):.1%} ({passed}/{len(results)})")
    print(f"  Avg original confidence: {np.mean([r['orig_conf'] for r in results]):.3f}")
    print(f"  Avg skull-only confidence: {np.mean([r['skull_conf'] for r in results]):.3f}")

    # Show distribution
    skull_confs = [r['skull_conf'] for r in results]
    print(f"\nSkull confidence distribution:")
    print(f"  Min: {min(skull_confs):.3f}")
    print(f"  25th percentile: {np.percentile(skull_confs, 25):.3f}")
    print(f"  Median: {np.median(skull_confs):.3f}")
    print(f"  75th percentile: {np.percentile(skull_confs, 75):.3f}")
    print(f"  Max: {max(skull_confs):.3f}")

    # Success threshold check
    if passed/len(results) >= 0.4:
        print("\n✓ SUCCESS: Brain masking test pass rate >= 40%")
    else:
        print("\n✗ Model still relies too much on skull features")

    return 0


if __name__ == '__main__':
    sys.exit(main())
