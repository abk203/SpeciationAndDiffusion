"""
Shared pieces for E2 (speciation on MNIST).

Data  : two MNIST digits, zero-padded to 32x32, pixels in [0, 1], then CENTERED (mean image subtracted).
        With the pair (1, 8) this gave Lambda = 7.62, t_S = 1.02, matching the paper's Table 1.
Noise : DDPM, L = 1000 steps, linear beta from 1e-4 to 0.02 (SI D.2).  OU time: t = -0.5 * log(abar).
Net   : small U-Net (about 0.5M parameters), no attention.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

L_STEPS = 1000


# ------------------------------------------------------------------ schedule
def make_schedule(device):
    betas = torch.linspace(1e-4, 0.02, L_STEPS, device=device)
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, dim=0)       # abar[i] = alpha(t'=i+1) of SI Eq. 58
    return betas, alphas, abar


def ou_time(abar):
    """t = -1/2 log(abar): the time of the paper's Ornstein-Uhlenbeck process."""
    return -0.5 * torch.log(abar)


# ---------------------------------------------------------------------- data
def load_pair_data(root, pair=(1, 8), n_per_class=5000, seed=0, mean=None, train=True):
    """Returns (x, y, mean): x (N,1,32,32) centered float32, y in {0,1}, mean (32,32).

    n_per_class=None keeps every training image of the two digits (use for the classifier).
    Pass `mean` (from the DDPM data) to center with the same mean image.
    """
    from torchvision.datasets import MNIST
    ds = MNIST(root=root, train=train, download=False)
    imgs, labels = ds.data.numpy(), ds.targets.numpy()
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for k, c in enumerate(pair):
        idx = np.flatnonzero(labels == c)
        if n_per_class is not None:
            idx = rng.choice(idx, size=n_per_class, replace=False)
        xs.append(imgs[idx])
        ys.append(np.full(len(idx), k))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    x = np.pad(x, ((0, 0), (2, 2), (2, 2))).astype(np.float32) / 255.0
    if mean is None:
        mean_np = x.mean(axis=0)
    else:
        mean_np = mean.cpu().numpy() if torch.is_tensor(mean) else mean
    x = x - mean_np
    return torch.from_numpy(x[:, None]), torch.from_numpy(y).long(), torch.from_numpy(mean_np)


# --------------------------------------------------------------------- U-Net
def sinusoidal(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class Res(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, te):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(te)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """Predicts the noise eps from (x_t, step index). Widths ch, 2ch, 2ch at 32, 16, 8 pixels."""

    def __init__(self, ch=32, tdim=128):
        super().__init__()
        self.ch = ch
        self.temb = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inc = nn.Conv2d(1, ch, 3, padding=1)
        self.enc1 = Res(ch, ch, tdim)
        self.dn1 = nn.Conv2d(ch, ch, 3, stride=2, padding=1)
        self.enc2 = Res(ch, 2 * ch, tdim)
        self.dn2 = nn.Conv2d(2 * ch, 2 * ch, 3, stride=2, padding=1)
        self.mid1 = Res(2 * ch, 2 * ch, tdim)
        self.mid2 = Res(2 * ch, 2 * ch, tdim)
        self.dec2 = Res(4 * ch, 2 * ch, tdim)      # upsampled mid (2ch) + skip e2 (2ch)
        self.dec1 = Res(3 * ch, ch, tdim)          # upsampled d2 (2ch) + skip e1 (ch)
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 1, 3, padding=1))

    def forward(self, x, t):
        te = self.temb(sinusoidal(t, self.ch))
        h = self.inc(x)
        e1 = self.enc1(h, te)                                   # 32x32, ch
        e2 = self.enc2(self.dn1(e1), te)                        # 16x16, 2ch
        m = self.mid2(self.mid1(self.dn2(e2), te), te)          # 8x8,   2ch
        d2 = self.dec2(torch.cat([F.interpolate(m, scale_factor=2.0), e2], dim=1), te)    # 16x16
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2.0), e1], dim=1), te)   # 32x32
        return self.out(d1)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- classifier
class SmallCNN(nn.Module):
    """Labels generated samples (class 0 = first digit of the pair, class 1 = second)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, x):
        return self.head(self.features(x))
