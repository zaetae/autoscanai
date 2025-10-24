import torch, yaml
from torch.utils.data import DataLoader, Dataset
from monai.networks.nets import UNet
from monai.losses import DiceCELoss

class DummySeg(Dataset):
    def __init__(self, n=64, H=128, W=128):
        self.n, self.H, self.W = n, H, W
    def __len__(self): return self.n
    def __getitem__(self, i):
        x = torch.randn(1, self.H, self.W)
        y = torch.zeros(1, self.H, self.W, dtype=torch.long)
        y[:, self.H//4:3*self.H//4, self.W//4:3*self.W//4] = 1
        return x, y

cfg = yaml.safe_load(open("configs/baseline.yaml"))
H, W = cfg["img_size"]

model = UNet(spatial_dims=2, in_channels=1, out_channels=2,
             channels=(16,32,64,128,256), strides=(2,2,2,2))
ds = DummySeg(n=128, H=H, W=W)
dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True)
loss_fn = DiceCELoss(softmax=True, to_onehot_y=True)
opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

for epoch in range(cfg["epochs"]):
    model.train()
    running = 0.0
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        yhat = model(x)
        loss = loss_fn(yhat, y)
        loss.backward(); opt.step()
        running += loss.item()
    print(f"epoch {epoch+1}: loss={running/len(dl):.4f}")

import os
os.makedirs("outputs", exist_ok=True)
torch.save(model.state_dict(), "outputs/model.pt")
print("✅ Training finished! Model saved to outputs/model.pt")
