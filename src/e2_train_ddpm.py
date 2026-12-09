"""
E2: train a small DDPM on two MNIST digits (default pair (1, 8), n = 10000, centered, [0,1] scale).

Training is counted in STEPS, not epochs: with n = 10000 and batch 128 one epoch is only 78 steps.

Smoke test (about 10 s, checks that everything runs and prints the parameter count):
  python3 e2_train_ddpm.py --steps 50 --ckpt smoke.pt

Real run (leave it running; checkpoints every 2000 steps, resume with --resume):
  python3 e2_train_ddpm.py --steps 20000 --ckpt ddpm_1_8.pt
"""
import argparse
import os
import time
import torch
import torch.nn.functional as F
from e2_common import UNet, count_params, load_pair_data, make_schedule, L_STEPS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./data")
    ap.add_argument("--pair", type=int, nargs=2, default=[1, 8])
    ap.add_argument("--n-per-class", type=int, default=5000)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4, help="paper used 1e-4 with a 25.7M-parameter net")
    ap.add_argument("--ch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="ddpm_1_8.pt")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=2000)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", dev)

    x, y, mean = load_pair_data(args.root, tuple(args.pair), args.n_per_class, args.seed)
    x = x.to(dev)
    n = len(x)
    print(f"data: n={n}, shape={tuple(x.shape)}, pair={tuple(args.pair)}")

    model = UNet(ch=args.ch).to(dev)
    print(f"U-Net parameters: {count_params(model):,}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    _, _, abar = make_schedule(dev)

    step = 0
    if args.resume and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from {args.ckpt} at step {step}")

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                    "mean": mean, "pair": tuple(args.pair), "ch": args.ch, "args": vars(args)}, args.ckpt)

    g = torch.Generator().manual_seed(args.seed + step)
    t0 = time.time()
    t_log, run = time.time(), torch.zeros((), device=dev)
    model.train()
    while step < args.steps:
        perm = torch.randperm(n, generator=g)
        for i in range(0, n - args.batch + 1, args.batch):
            if step >= args.steps:
                break
            x0 = x[perm[i:i + args.batch].to(dev)]
            t = torch.randint(0, L_STEPS, (x0.size(0),), device=dev)
            eps = torch.randn_like(x0)
            ab = abar[t][:, None, None, None]
            xt = ab.sqrt() * x0 + (1.0 - ab).sqrt() * eps
            loss = F.mse_loss(model(xt, t), eps)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            run += loss.detach()
            if step % args.log_every == 0 or step == args.steps:
                k = args.log_every if step % args.log_every == 0 else step % args.log_every
                dt = time.time() - t_log
                eta = (args.steps - step) / (k / dt) / 60
                print(f"step {step:>6}  loss {run.item() / k:.4f}  {k / dt:.1f} steps/s  ETA {eta:.0f} min")
                run.zero_()
                t_log = time.time()
            if step % args.save_every == 0:
                save()
    save()
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min, saved {args.ckpt}")


if __name__ == "__main__":
    main()
