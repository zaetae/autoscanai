from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
DATA_MRI_TEST = ROOT / "data" / "Testing"
CKPT = ROOT / "models" / "autoscanai_resnet18_maxwell_ft.pth"

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
IMG_SIZE = 224

test_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

ds = ImageFolder(str(DATA_MRI_TEST), transform=test_tfms)
loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
print("MRI test samples:", len(ds), "classes:", ds.class_to_idx)

ckpt = torch.load(CKPT, map_location=DEVICE)
state = ckpt["state_dict"]

model = resnet18(weights=None)
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
in_feats = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(in_feats, 4),
)
model.load_state_dict(state)
model.to(DEVICE).eval()

criterion = nn.CrossEntropyLoss()

@torch.no_grad()
def evaluate():
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += x.size(0)
    print(f"Maxwell-ft model → MRI_Test: loss={loss_sum/total:.4f}, acc={correct/total*100:.2f}% ({correct}/{total})")

evaluate()
