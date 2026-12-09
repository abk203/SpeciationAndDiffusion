"""
E2: speciation on MNIST via the cloning protocol, with a TRAINED score (small DDPM).

phi(t) = probability that two clones, split from the same backward state at OU time t and run
with independent noise, end in the same class according to the classifier.  Compared with the
paper's Fig. 4: phi falls from 1 to 0.5 as t grows, crossing about 0.775 near t = t_S = 0.5 log(Lambda).

Backward step = SI Eq. 61 (ancestral DDPM sampling, noise variance beta, no noise on the last step).
State x(t') for t' = L..0 ; the step applied to x(t') uses schedule index i = t' - 1.
OU time of the state about to receive step i:  t = -0.5 * log(abar[i]).

Run the sanity check FIRST (looks at generated samples and class balance):
  python3 e2_cloning.py --sanity
Then a small cloning run, and a bigger one if the time allows:
  python3 e2_cloning.py --n-traj 200 --n-points 13
"""
import argparse
import time
import numpy as np
import torch
from e2_common import L_STEPS, SmallCNN, UNet, make_schedule, ou_time


def load_models(args, dev):
    ck = torch.load(args.ddpm, map_location=dev)
    unet = UNet(ch=ck["ch"]).to(dev)
    unet.load_state_dict(ck["model"])
    unet.eval()
    cl = torch.load(args.classifier, map_location=dev)
    clf = SmallCNN().to(dev)
    clf.load_state_dict(cl["model"])
    clf.eval()
    return unet, clf, ck


@torch.no_grad()
def step_back(model, x, i, betas, alphas, abar):
    """Apply backward step i (SI Eq. 61): x(i+1) -> x(i), in 0-based schedule indexing."""
    t = torch.full((x.size(0),), i, device=x.device, dtype=torch.long)
    eps = model(x, t)
    x = (x - betas[i] / (1.0 - abar[i]).sqrt() * eps) / alphas[i].sqrt()
    if i > 0:
        x = x + betas[i].sqrt() * torch.randn_like(x)
    return x


@torch.no_grad()
def run_down(model, x, i_from, sched):
    betas, alphas, abar = sched
    for i in range(i_from, -1, -1):
        x = step_back(model, x, i, betas, alphas, abar)
    return x


def sanity(args, dev, unet, clf, sched):
    n = 64
    t0 = time.time()
    x = torch.randn(n, 1, 32, 32, device=dev)
    x = run_down(unet, x, L_STEPS - 1, sched)
    with torch.no_grad():
        prob = torch.softmax(clf(x), dim=1)
    cls = prob.argmax(1)
    print(f"generated {n} samples in {time.time() - t0:.0f} s")
    print(f"fraction classified as class 0 (digit {args.pair[0]}): {(cls == 0).float().mean().item():.2f}")
    print(f"mean classifier confidence: {prob.max(1).values.mean().item():.3f}")
    print(f"pixel range of samples (centered space): {x.min().item():.2f} to {x.max().item():.2f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        img = (x.cpu().squeeze(1) + MEAN.cpu()).clamp(0, 1)          # undo centering for display
        fig, axs = plt.subplots(8, 8, figsize=(8, 8))
        for k, ax in enumerate(axs.flat):
            ax.imshow(img[k], cmap="gray", vmin=0, vmax=1)
            ax.set_title(str(cls[k].item()), fontsize=7)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig("e2_samples.png", dpi=120)
        print("saved e2_samples.png (title = classifier label: 0 = digit %d, 1 = digit %d)" % tuple(args.pair))
    except ImportError:
        print("matplotlib not installed; skipped image grid")


def cloning(args, dev, unet, clf, sched):
    betas, alphas, abar = sched
    t_all = ou_time(abar).cpu().numpy()                              # OU time of state before step i
    tS = 0.5 * np.log(args.lam)
    targets = np.linspace(args.t_lo, args.t_hi, args.n_points) * tS
    idx = sorted(set(int(np.abs(t_all - t).argmin()) for t in targets), reverse=True)
    print(f"t_S = {tS:.3f}; {len(idx)} cloning times, {args.n_traj} trajectories each")

    x = torch.randn(args.n_traj, 1, 32, 32, device=dev)             # x(T) ~ N(0, I)
    cur = L_STEPS - 1                                               # next step to apply on the main path
    out = []
    t0 = time.time()
    for done, j in enumerate(idx):
        while cur > j:
            x = step_back(unet, x, cur, betas, alphas, abar)
            cur -= 1
        x1 = run_down(unet, x.clone(), j, sched)
        x2 = run_down(unet, x.clone(), j, sched)
        with torch.no_grad():
            same = (clf(x1).argmax(1) == clf(x2).argmax(1)).float()
        phi = same.mean().item()
        se = (same.std(unbiased=True) / np.sqrt(len(same))).item()
        out.append((t_all[j], t_all[j] / tS, phi, se))
        el = time.time() - t0
        print(f"  t/t_S = {t_all[j] / tS:5.2f}  phi = {phi:.3f} +/- {se:.3f}   [{done + 1}/{len(idx)}, {el / 60:.1f} min elapsed]")

    out = np.array(out)
    np.savez(args.save, t=out[:, 0], t_over_tS=out[:, 1], phi=out[:, 2], se=out[:, 3], n_traj=args.n_traj)
    order = np.argsort(out[:, 2])
    cross = float(np.interp(0.775, out[order, 2], out[order, 1]))
    print(f"phi crosses 0.775 at t/t_S = {cross:.2f}  (paper's MNIST curve crosses near 1)")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.errorbar(out[:, 1], out[:, 2], yerr=3 * out[:, 3], fmt="o-", ms=3, label="trained 0.5M U-Net")
        ax.axvline(1.0, color="gray", ls="--", lw=0.8)
        ax.axhline(0.775, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("t / t_S")
        ax.set_ylabel("phi(t) = P(two clones end in same class)")
        ax.set_title("MNIST speciation, cloning (errorbars: 3 s.e.)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print("saved", args.plot, "and", args.save)
    except ImportError:
        print("matplotlib not installed; skipped plot, data saved to", args.save)


def main():
    global MEAN
    ap = argparse.ArgumentParser()
    ap.add_argument("--ddpm", default="ddpm_1_8.pt")
    ap.add_argument("--classifier", default="classifier_1_8.pt")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--n-traj", type=int, default=200)
    ap.add_argument("--n-points", type=int, default=13)
    ap.add_argument("--t-lo", type=float, default=0.1, help="smallest cloning time, in units of t_S")
    ap.add_argument("--t-hi", type=float, default=2.0, help="largest cloning time, in units of t_S")
    ap.add_argument("--lam", type=float, default=7.62, help="Lambda of the pair (from e2_lambda_check.py)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", default="e2_cloning.png")
    ap.add_argument("--save", default="e2_cloning.npz")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    unet, clf, ck = load_models(args, dev)
    args.pair = tuple(ck["pair"])
    MEAN = ck["mean"]
    sched = make_schedule(dev)
    print(f"device {dev}; DDPM trained for {ck['step']} steps on pair {args.pair}")
    if args.sanity:
        sanity(args, dev, unet, clf, sched)
    else:
        cloning(args, dev, unet, clf, sched)


if __name__ == "__main__":
    main()
