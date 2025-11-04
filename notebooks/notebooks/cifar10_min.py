
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def main():
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616))
    ])

    train = datasets.CIFAR10(root="./data", train=True, download=True, transform=tfm)
    test  = datasets.CIFAR10(root="./data", train=False, download=True, transform=tfm)

    # macOS-safe: num_workers=0 avoids multiprocessing spawn issues
    train_loader = DataLoader(train, batch_size=128, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test,  batch_size=256, shuffle=False, num_workers=0)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
            self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
            self.pool  = nn.MaxPool2d(2,2)
            self.fc1   = nn.Linear(64*8*8, 256)
            self.fc2   = nn.Linear(256, 10)
        def forward(self,x):
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = x.view(x.size(0), -1)
            x = F.relu(self.fc1(x))
            return self.fc2(x)

    model = Net().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    def evaluate():
        model.eval(); correct=0; total=0
        with torch.no_grad():
            for xb,yb in test_loader:
                xb,yb = xb.to(device), yb.to(device)
                preds = model(xb).argmax(1)
                correct += (preds==yb).sum().item()
                total   += yb.numel()
        print(f"Test accuracy: {correct/total:.3f}")
        model.train()

    for epoch in range(2):
        t0=time.time(); running=0.0; n=0
        for xb,yb in train_loader:
            xb,yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward(); optimizer.step()
            running += loss.item(); n += 1
        print(f"Epoch {epoch+1}: loss={running/n:.4f} time={time.time()-t0:.1f}s")
        evaluate()

    print("✅ Training complete.")

if __name__ == "__main__":
    main()
