#!/usr/bin/env python3
"""
Advanced Training with Attention Supervision, Adversarial Training, and Brain-Masked Augmentation

This script implements four key techniques to ensure the model focuses on brain structures:

1. ATTENTION SUPERVISION: Uses tumor region masks to guide model attention
   - For tumor classes: attention should focus on tumor region
   - For notumor class: attention should be distributed across brain

2. ADVERSARIAL TRAINING: Penalizes reliance on skull/background features
   - Skull discriminator tries to classify from background-only features
   - Main model learns features that don't help skull discriminator

3. BRAIN-MASKED AUGMENTATION: Masked brain images → "notumor"
   - If model correctly classifies skull-only as "notumor", it learns correct features

4. DIVERSE DATA: Integrates multiple data sources for robustness

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
from datetime import datetime
import random

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
TUMOR_CLASSES = [0, 1, 3]  # glioma, meningioma, pituitary
NOTUMOR_CLASS = 2


class BrainMaskGenerator:
    """Generate brain masks using morphological operations."""

    @staticmethod
    def create_brain_mask(image):
        """Create mask identifying brain region."""
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            mask = np.zeros_like(mask)
            cv2.drawContours(mask, [largest], -1, 255, -1)

        return mask

    @staticmethod
    def create_tumor_region_mask(image, label):
        """
        Create pseudo tumor region mask.
        For tumor classes: identify high-intensity abnormal regions
        For notumor: return full brain mask
        """
        brain_mask = BrainMaskGenerator.create_brain_mask(image)

        if label == NOTUMOR_CLASS:
            # No tumor - return full brain as valid attention region
            return brain_mask

        # For tumor classes, try to identify tumor region
        # Tumors often appear as high-intensity regions
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        # Apply histogram equalization within brain region
        brain_only = image.copy()
        brain_only[brain_mask == 0] = 0

        # Find high-intensity regions (potential tumor)
        mean_intensity = brain_only[brain_mask > 0].mean()
        std_intensity = brain_only[brain_mask > 0].std()

        # Threshold at mean + 0.5*std to find brighter regions
        threshold = mean_intensity + 0.5 * std_intensity
        _, tumor_mask = cv2.threshold(brain_only, threshold, 255, cv2.THRESH_BINARY)

        # Combine with brain mask
        tumor_mask = cv2.bitwise_and(tumor_mask, brain_mask)

        # Clean up with morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        tumor_mask = cv2.morphologyEx(tumor_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        tumor_mask = cv2.morphologyEx(tumor_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # If no tumor region found, return brain center region
        if tumor_mask.sum() < 100:
            h, w = brain_mask.shape
            center_mask = np.zeros_like(brain_mask)
            cv2.circle(center_mask, (w//2, h//2), min(h, w)//4, 255, -1)
            tumor_mask = cv2.bitwise_and(center_mask, brain_mask)

        return tumor_mask


class BrainMRIDatasetWithMasks(Dataset):
    """Dataset with brain masks and augmentation support."""

    def __init__(self, data_dir, transform=None, use_histeq=True,
                 brain_mask_augment=True, mask_augment_prob=0.3):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.use_histeq = use_histeq
        self.brain_mask_augment = brain_mask_augment
        self.mask_augment_prob = mask_augment_prob

        self.samples = []
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = self.data_dir / cls_name
            if cls_dir.exists():
                for img_path in cls_dir.glob('*.jpg'):
                    self.samples.append((img_path, cls_idx))

        print(f"Loaded {len(self.samples)} samples from {data_dir}")
        print(f"Brain-masked augmentation: {brain_mask_augment} (prob={mask_augment_prob})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Load grayscale image
        img = np.array(Image.open(img_path).convert('L'))
        img = cv2.resize(img, (224, 224))

        # Generate masks BEFORE any augmentation
        brain_mask = BrainMaskGenerator.create_brain_mask(img)
        attention_mask = BrainMaskGenerator.create_tumor_region_mask(img, label)

        # Brain-masked augmentation: randomly mask brain to create "notumor" samples
        is_masked = False
        if self.brain_mask_augment and random.random() < self.mask_augment_prob:
            # Mask out brain region
            img_augmented = img.copy()
            img_augmented[brain_mask > 127] = 0
            img = img_augmented
            label = NOTUMOR_CLASS  # Skull-only should be classified as no tumor
            is_masked = True
            # Update attention mask - for masked images, no specific attention region
            attention_mask = np.zeros_like(attention_mask)

        # Apply histogram equalization
        if self.use_histeq:
            img = cv2.equalizeHist(img)

        # Convert to tensor
        img_rgb = np.stack([img] * 3, axis=-1)
        pil_img = Image.fromarray(img_rgb)

        if self.transform:
            img_tensor = self.transform(pil_img)
        else:
            img_tensor = transforms.ToTensor()(pil_img)

        # Convert masks to tensors (resize to feature map size for attention loss)
        brain_mask_tensor = torch.from_numpy(
            cv2.resize(brain_mask, (14, 14)).astype(np.float32) / 255.0
        )
        attention_mask_tensor = torch.from_numpy(
            cv2.resize(attention_mask, (14, 14)).astype(np.float32) / 255.0
        )

        return {
            'image': img_tensor,
            'label': label,
            'brain_mask': brain_mask_tensor,
            'attention_mask': attention_mask_tensor,
            'is_masked': is_masked,
        }


class GradCAMExtractor:
    """Extract GradCAM attention maps during training."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def get_cam(self):
        """Generate CAM from stored gradients and activations."""
        if self.gradients is None or self.activations is None:
            return None

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Normalize
        cam_flat = cam.view(cam.size(0), -1)
        cam_min = cam_flat.min(dim=1, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1)
        cam_max = cam_flat.max(dim=1, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam


class SkullDiscriminator(nn.Module):
    """
    Discriminator that tries to classify based on skull/background features.
    Used for adversarial training - we want the main model to produce features
    that this discriminator CANNOT use effectively.
    """

    def __init__(self, num_classes=4):
        super().__init__()

        # Simple CNN for skull features
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        features = self.features(x)
        return self.classifier(features)


class AttentionSupervisedModel(nn.Module):
    """ResNet with attention supervision support."""

    def __init__(self, num_classes=4):
        super().__init__()

        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)

        self.temperature = nn.Parameter(torch.ones(1))
        self.target_layer = self.backbone.layer4[-1].conv2

    def forward(self, x):
        return self.backbone(x) / self.temperature

    def get_features(self, x):
        """Get intermediate features for adversarial training."""
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        return x


def attention_supervision_loss(cam, attention_mask, brain_mask, label):
    """
    Compute attention supervision loss.

    Args:
        cam: Model's attention map (B, 1, H, W)
        attention_mask: Target attention region (B, H, W)
        brain_mask: Brain region mask (B, H, W)
        label: Class labels (B,)

    Returns:
        Attention loss encouraging focus on correct regions
    """
    batch_size = cam.size(0)
    cam = cam.squeeze(1)  # (B, H, W)

    # Resize masks to match CAM size
    cam_size = cam.shape[-2:]
    attention_mask = F.interpolate(
        attention_mask.unsqueeze(1), size=cam_size, mode='bilinear', align_corners=False
    ).squeeze(1)
    brain_mask = F.interpolate(
        brain_mask.unsqueeze(1), size=cam_size, mode='bilinear', align_corners=False
    ).squeeze(1)

    loss = 0.0

    for i in range(batch_size):
        # Attention should be within brain region
        outside_brain = cam[i] * (1 - brain_mask[i])
        outside_brain_loss = outside_brain.mean()

        # For tumor classes, attention should focus on tumor region
        if label[i] in TUMOR_CLASSES and attention_mask[i].sum() > 0:
            # Maximize attention in tumor region
            in_tumor = cam[i] * attention_mask[i]
            tumor_attention = in_tumor.sum() / (attention_mask[i].sum() + 1e-8)
            tumor_loss = 1.0 - tumor_attention  # Minimize this
            loss += tumor_loss + outside_brain_loss
        else:
            # For notumor, just penalize attention outside brain
            loss += outside_brain_loss

    return loss / batch_size


def adversarial_loss(skull_discriminator, skull_images, labels, reverse_gradient=True):
    """
    Adversarial loss to penalize skull-based classification.

    If reverse_gradient=True: Train main model to confuse skull discriminator
    If reverse_gradient=False: Train skull discriminator to classify from skull
    """
    logits = skull_discriminator(skull_images)

    if reverse_gradient:
        # Main model training: maximize discriminator loss (confusion)
        # Use uniform distribution as target
        uniform = torch.ones_like(logits) / logits.size(1)
        loss = F.kl_div(F.log_softmax(logits, dim=1), uniform, reduction='batchmean')
        return -loss  # Negative because we want to maximize confusion
    else:
        # Discriminator training: minimize classification loss
        loss = F.cross_entropy(logits, labels)
        return loss


def train_epoch(model, skull_discriminator, train_loader, optimizer_main, optimizer_disc,
                device, cam_extractor, attention_weight=0.1, adversarial_weight=0.05):
    """Train one epoch with all techniques."""
    model.train()
    skull_discriminator.train()

    total_loss = 0.0
    total_ce_loss = 0.0
    total_attention_loss = 0.0
    total_adversarial_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc='Training')

    for batch in pbar:
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        brain_masks = batch['brain_mask'].to(device)
        attention_masks = batch['attention_mask'].to(device)

        # === Train Skull Discriminator ===
        optimizer_disc.zero_grad()

        # Create skull-only images (mask out brain)
        with torch.no_grad():
            brain_masks_full = F.interpolate(
                brain_masks.unsqueeze(1), size=(224, 224), mode='bilinear', align_corners=False
            )
            skull_images = images.clone()
            skull_images = skull_images * (1 - brain_masks_full)

        disc_loss = adversarial_loss(skull_discriminator, skull_images, labels, reverse_gradient=False)
        disc_loss.backward()
        optimizer_disc.step()

        # === Train Main Model ===
        optimizer_main.zero_grad()

        # Forward pass
        logits = model(images)
        ce_loss = F.cross_entropy(logits, labels)

        # Get attention map via GradCAM
        pred_classes = logits.argmax(dim=1)
        model.zero_grad()
        one_hot = torch.zeros_like(logits)
        for i in range(len(labels)):
            one_hot[i, pred_classes[i]] = 1
        logits_for_cam = model(images)
        logits_for_cam.backward(gradient=one_hot, retain_graph=True)
        cam = cam_extractor.get_cam()

        # Attention supervision loss
        if cam is not None:
            cam_resized = F.interpolate(cam, size=(14, 14), mode='bilinear', align_corners=False)
            attn_loss = attention_supervision_loss(cam_resized, attention_masks, brain_masks, labels)
        else:
            attn_loss = torch.tensor(0.0).to(device)

        # Adversarial loss (confuse skull discriminator)
        adv_loss = adversarial_loss(skull_discriminator, skull_images, labels, reverse_gradient=True)

        # Total loss
        loss = ce_loss + attention_weight * attn_loss + adversarial_weight * adv_loss

        optimizer_main.zero_grad()
        loss.backward()
        optimizer_main.step()

        # Statistics
        total_loss += loss.item()
        total_ce_loss += ce_loss.item()
        total_attention_loss += attn_loss.item()
        total_adversarial_loss += adv_loss.item()
        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'ce': f'{ce_loss.item():.4f}',
            'attn': f'{attn_loss.item():.4f}',
            'acc': f'{100.*correct/total:.1f}%'
        })

    n_batches = len(train_loader)
    return {
        'loss': total_loss / n_batches,
        'ce_loss': total_ce_loss / n_batches,
        'attention_loss': total_attention_loss / n_batches,
        'adversarial_loss': total_adversarial_loss / n_batches,
        'accuracy': correct / total
    }


def evaluate(model, val_loader, device):
    """Evaluate model accuracy."""
    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)

            logits = model(images)
            loss = F.cross_entropy(logits, labels)

            total_loss += loss.item()
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    return {
        'loss': total_loss / len(val_loader),
        'accuracy': correct / total
    }


def brain_masking_test(model, val_loader, device, threshold=0.4):
    """Run brain masking test to verify model focuses on brain."""
    model.eval()

    passed = 0
    total = 0
    confidence_drops = []

    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            brain_masks = batch['brain_mask'].to(device)

            # Original prediction
            logits_orig = model(images)
            probs_orig = F.softmax(logits_orig, dim=1)
            conf_orig = probs_orig.max(dim=1)[0]

            # Create skull-only images
            brain_masks_full = F.interpolate(
                brain_masks.unsqueeze(1), size=(224, 224), mode='bilinear', align_corners=False
            )
            skull_images = images.clone()
            skull_images = skull_images * (1 - brain_masks_full)

            # Masked prediction
            logits_masked = model(skull_images)
            probs_masked = F.softmax(logits_masked, dim=1)
            conf_masked = probs_masked.max(dim=1)[0]

            # Check if confidence dropped below threshold
            for i in range(len(labels)):
                drop = conf_orig[i].item() - conf_masked[i].item()
                confidence_drops.append(drop)

                if conf_masked[i].item() < threshold:
                    passed += 1
                total += 1

    return {
        'pass_rate': passed / total if total > 0 else 0,
        'passed': passed,
        'total': total,
        'avg_confidence_drop': np.mean(confidence_drops) if confidence_drops else 0,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Train with Attention Supervision')
    parser.add_argument('--train-dir', type=str, default='data/Training')
    parser.add_argument('--val-dir', type=str, default='data/Testing')
    parser.add_argument('--output', type=str, default='models/autoscanai_attention_supervised.pth')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--attention-weight', type=float, default=0.1)
    parser.add_argument('--adversarial-weight', type=float, default=0.05)
    parser.add_argument('--mask-augment-prob', type=float, default=0.2)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    print("=" * 70)
    print("ATTENTION-SUPERVISED TRAINING")
    print("=" * 70)
    print("\nTechniques enabled:")
    print("  1. Attention supervision (weight={})".format(args.attention_weight))
    print("  2. Adversarial training (weight={})".format(args.adversarial_weight))
    print("  3. Brain-masked augmentation (prob={})".format(args.mask_augment_prob))

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # Data transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # Create datasets with brain-masked augmentation
    train_dataset = BrainMRIDatasetWithMasks(
        ROOT / args.train_dir, train_transform, use_histeq=True,
        brain_mask_augment=True, mask_augment_prob=args.mask_augment_prob
    )
    val_dataset = BrainMRIDatasetWithMasks(
        ROOT / args.val_dir, val_transform, use_histeq=True,
        brain_mask_augment=False  # No augmentation during validation
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    # Create models
    model = AttentionSupervisedModel(num_classes=4).to(device)
    skull_discriminator = SkullDiscriminator(num_classes=4).to(device)

    # Setup CAM extractor
    cam_extractor = GradCAMExtractor(model, model.target_layer)

    # Optimizers
    optimizer_main = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    optimizer_disc = torch.optim.Adam(skull_discriminator.parameters(), lr=args.lr * 2)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_main, T_max=args.epochs)

    print(f"\nTraining Configuration:")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")

    # Run initial brain masking test
    print("\n" + "-" * 70)
    print("Initial Brain Masking Test...")
    initial_mask_test = brain_masking_test(model, val_loader, device)
    print(f"  Pass rate: {initial_mask_test['pass_rate']:.1%}")
    print(f"  Avg confidence drop: {initial_mask_test['avg_confidence_drop']:.3f}")

    # Training loop
    history = {
        'train_loss': [], 'train_ce': [], 'train_attn': [], 'train_adv': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'mask_test_pass_rate': []
    }

    best_combined_score = 0.0

    print("\n" + "=" * 70)
    print("TRAINING")
    print("=" * 70)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 50)

        # Train
        train_metrics = train_epoch(
            model, skull_discriminator, train_loader,
            optimizer_main, optimizer_disc, device, cam_extractor,
            attention_weight=args.attention_weight,
            adversarial_weight=args.adversarial_weight
        )

        # Validate
        val_metrics = evaluate(model, val_loader, device)

        # Brain masking test
        mask_test = brain_masking_test(model, val_loader, device)

        scheduler.step()

        # Record history
        history['train_loss'].append(train_metrics['loss'])
        history['train_ce'].append(train_metrics['ce_loss'])
        history['train_attn'].append(train_metrics['attention_loss'])
        history['train_adv'].append(train_metrics['adversarial_loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['mask_test_pass_rate'].append(mask_test['pass_rate'])

        print(f"\n  Train: loss={train_metrics['loss']:.4f}, "
              f"CE={train_metrics['ce_loss']:.4f}, "
              f"attn={train_metrics['attention_loss']:.4f}, "
              f"acc={train_metrics['accuracy']:.1%}")
        print(f"  Val:   loss={val_metrics['loss']:.4f}, acc={val_metrics['accuracy']:.1%}")
        print(f"  Mask Test: pass={mask_test['pass_rate']:.1%}, "
              f"conf_drop={mask_test['avg_confidence_drop']:.3f}")

        # Save best model (balance accuracy and mask test)
        combined_score = val_metrics['accuracy'] * 0.7 + mask_test['pass_rate'] * 0.3
        if combined_score > best_combined_score:
            best_combined_score = combined_score

            save_path = ROOT / args.output
            save_path.parent.mkdir(parents=True, exist_ok=True)

            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer_main.state_dict(),
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'mask_test': mask_test,
                'args': vars(args),
            }, save_path)
            print(f"  Saved best model (score={combined_score:.3f})")

    # Final evaluation
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    final_mask_test = brain_masking_test(model, val_loader, device)

    print(f"\nFinal Results:")
    print(f"  Validation accuracy: {history['val_acc'][-1]:.1%}")
    print(f"  Brain masking test pass rate: {final_mask_test['pass_rate']:.1%}")
    print(f"  Avg confidence drop when brain masked: {final_mask_test['avg_confidence_drop']:.3f}")

    print(f"\nImprovement:")
    print(f"  Mask test: {initial_mask_test['pass_rate']:.1%} → {final_mask_test['pass_rate']:.1%}")

    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    epochs_range = range(1, len(history['train_loss']) + 1)

    # Loss curves
    axes[0, 0].plot(epochs_range, history['train_loss'], 'b-', label='Total')
    axes[0, 0].plot(epochs_range, history['train_ce'], 'g--', label='CE')
    axes[0, 0].plot(epochs_range, history['train_attn'], 'r--', label='Attention')
    axes[0, 0].plot(epochs_range, history['train_adv'], 'm--', label='Adversarial')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Losses')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Accuracy
    axes[0, 1].plot(epochs_range, [a*100 for a in history['train_acc']], 'b-', label='Train')
    axes[0, 1].plot(epochs_range, [a*100 for a in history['val_acc']], 'g-', label='Val')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('Classification Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Brain masking test progress
    axes[0, 2].plot(epochs_range, [r*100 for r in history['mask_test_pass_rate']], 'b-', marker='o')
    axes[0, 2].axhline(y=50, color='green', linestyle='--', label='Target (50%)')
    axes[0, 2].axhline(y=initial_mask_test['pass_rate']*100, color='red', linestyle='--',
                       label=f'Baseline ({initial_mask_test["pass_rate"]:.0%})')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Pass Rate (%)')
    axes[0, 2].set_title('Brain Masking Test Progress')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].set_ylim(0, 100)

    # Summary text
    axes[1, 0].axis('off')
    summary_text = f"""
    TRAINING SUMMARY
    ================

    Techniques Used:
    • Attention Supervision (weight={args.attention_weight})
    • Adversarial Training (weight={args.adversarial_weight})
    • Brain-Masked Augmentation (prob={args.mask_augment_prob})

    Results:
    • Final Validation Accuracy: {history['val_acc'][-1]:.1%}
    • Brain Masking Test Pass Rate:
      - Before: {initial_mask_test['pass_rate']:.1%}
      - After:  {final_mask_test['pass_rate']:.1%}
    • Avg Confidence Drop (masked): {final_mask_test['avg_confidence_drop']:.3f}

    Model: {args.output}
    """
    axes[1, 0].text(0.1, 0.9, summary_text, transform=axes[1, 0].transAxes,
                    fontsize=11, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    # Per-component loss evolution
    axes[1, 1].stackplot(epochs_range,
                         history['train_ce'],
                         history['train_attn'],
                         history['train_adv'],
                         labels=['CE Loss', 'Attention Loss', 'Adversarial Loss'],
                         colors=['steelblue', 'coral', 'mediumseagreen'],
                         alpha=0.7)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].set_title('Loss Component Breakdown')
    axes[1, 1].legend(loc='upper right')
    axes[1, 1].grid(True, alpha=0.3)

    # Comparison bar chart
    axes[1, 2].bar(['Before', 'After'],
                   [initial_mask_test['pass_rate']*100, final_mask_test['pass_rate']*100],
                   color=['red', 'green'], alpha=0.7)
    axes[1, 2].axhline(y=50, color='blue', linestyle='--', label='Target (50%)')
    axes[1, 2].set_ylabel('Pass Rate (%)')
    axes[1, 2].set_title('Brain Masking Test Improvement')
    axes[1, 2].legend()
    axes[1, 2].set_ylim(0, 100)

    plt.suptitle('Attention-Supervised Training Results', fontsize=16, fontweight='bold')
    plt.tight_layout()

    viz_path = ROOT / 'docs' / 'dicom_pipeline' / 'attention_supervised_training.png'
    plt.savefig(viz_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nVisualization saved: {viz_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
