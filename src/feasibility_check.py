"""
Feasibility check for the diffusion phase-transitions project.

What it does:
  1. Checks whether PyTorch can use the M1 GPU (MPS backend).
  2. Downloads MNIST into ./data (one time, ~10 MB).
  3. Builds a small U-Net diffusion model (DDPM-style, predicts noise).
  4. Trains for ONE epoch and reports how long it took.

Paste the printed summary at the end back into the chat.
"""

import math
import platform
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ---------------------------------------------------------------- device
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(device):
    # GPU work is asynchronous; wait for it so timings are honest.
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------- model
class TimeEmbedding(nn.Module):
    """Turns the diffusion step t into a vector the network can use."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        return self.mlp(emb)


class Block(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, cout)
        self.norm2 = nn.GroupNorm(8, cout)
        self.time = nn.Linear(tdim, cout)

    def forward(self, x, temb):
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.time(temb)[:, :, None, None]
        return F.silu(self.norm2(self.conv2(h)))


class SmallUNet(nn.Module):
    """28x28 -> 14x14 -> 7x7 -> back up, with skip connections."""

    def __init__(self, tdim=64):
        super().__init__()
        self.temb = TimeEmbedding(tdim)
        self.inc = Block(1, 32, tdim)
        self.down1 = Block(32, 64, tdim)
        self.down2 = Block(64, 128, tdim)
        self.up1 = Block(128 + 64, 64, tdim)
        self.up2 = Block(64 + 32, 32, tdim)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x, t):
        e = self.temb(t)
        x1 = self.inc(x, e)                                  # 28x28
        x2 = self.down1(F.avg_pool2d(x1, 2), e)              # 14x14
        x3 = self.down2(F.avg_pool2d(x2, 2), e)              # 7x7
        u = F.interpolate(x3, scale_factor=2, mode="nearest")
        u = self.up1(torch.cat([u, x2], dim=1), e)           # 14x14
        u = F.interpolate(u, scale_factor=2, mode="nearest")
        u = self.up2(torch.cat([u, x1], dim=1), e)           # 28x28
        return self.out(u)


# ---------------------------------------------------------------- main
def main():
    device = get_device()
    print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | device: {device}")
    if device.type != "mps":
        print("WARNING: M1 GPU (MPS) not detected; running on CPU will be much slower.")

    # Data: MNIST scaled to [-1, 1]
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train = datasets.MNIST("./data", train=True, download=True, transform=tfm)
    loader = DataLoader(train, batch_size=128, shuffle=True, num_workers=0, drop_last=True)
    print(f"MNIST loaded: {len(train)} training images")

    # Standard DDPM noise schedule
    T = 1000
    betas = torch.linspace(1e-4, 0.02, T, device=device)
    alpha_bar = torch.cumprod(1.0 - betas, dim=0)

    model = SmallUNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    print(f"Model parameters: {n_params:,}")

    model.train()
    sync(device)
    start = time.perf_counter()
    for step, (x0, _) in enumerate(loader):
        x0 = x0.to(device)
        t = torch.randint(0, T, (x0.shape[0],), device=device)
        noise = torch.randn_like(x0)
        ab = alpha_bar[t][:, None, None, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * noise      # add noise
        loss = F.mse_loss(model(xt, t), noise)              # learn to predict it
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"  step {step:4d}/{len(loader)}  loss {loss.item():.4f}")
    sync(device)
    epoch_sec = time.perf_counter() - start

    print("\n================ SUMMARY (paste this back) ================")
    print(f"device:            {device}")
    print(f"params:            {n_params:,}")
    print(f"one epoch:         {epoch_sec:.1f} s ({epoch_sec / 60:.1f} min)")
    print(f"final loss:        {loss.item():.4f}")
    print(f"est. 20 epochs:    {20 * epoch_sec / 60:.0f} min")
    print("===========================================================")


if __name__ == "__main__":
    main()
    