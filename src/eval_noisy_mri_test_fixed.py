from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "Testing"
NOISY_DIR = ROOT / "data" / "Testing_noisy"
CKPT = ROOT / "models" / "autoscanai_resnet18_best.pth"

IMG_SIZE = 224

test_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

clean_ds = ImageFolder(str(CLEAN_DIR), transform=test_tfms)
noisy_ds = ImageFolder(str(NOISY_DIR), transform=test_tfms)

clean_loader = DataLoader(clean_ds, batch_size=64, shuffle=False)
noisy_loader = DataLoader(noisy_ds, batch_size=64, shuffle=False)

def load_model():
    ckpt = torch.load(CKPT, map_location=DEVICE)
    state_dict = ckpt["state_dict"]

    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    return model

criterion = nn.CrossEntropyLoss()

@torch.no_grad()
def evaluate(model, loader, desc):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        loss_sum += loss.item() * x.size(0)
        total += x.size(0)
    print(f"[{desc}] loss={loss_sum/total:.4f}, acc={correct/total*100:.2f}% ({correct}/{total})")

model = load_model()

print("\n=== MRIModel fixed-dataset noise evaluation ===")
evaluate(model, clean_loader, "MRIModel → Testing (clean)")
evaluate(model, noisy_loader, "MRIModel → Testing_noisy (saved noisy dataset)")
