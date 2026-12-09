"""
E2: train the classifier that labels the two clones (class 0 = first digit of the pair, class 1 = second).

It uses the SAME centering (mean image) as the DDPM, read from the DDPM checkpoint, so it sees
generated samples in the space they are produced in.  Reports accuracy on the MNIST TEST split.

  python3 e2_train_classifier.py --ddpm ddpm_1_8.pt --out classifier_1_8.pt
"""
import argparse
import torch
import torch.nn.functional as F
from e2_common import SmallCNN, load_pair_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./data")
    ap.add_argument("--ddpm", default="ddpm_1_8.pt")
    ap.add_argument("--out", default="classifier_1_8.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.ddpm, map_location="cpu")
    pair, mean = tuple(ck["pair"]), ck["mean"]

    xtr, ytr, _ = load_pair_data(args.root, pair, n_per_class=None, mean=mean, train=True)
    xte, yte, _ = load_pair_data(args.root, pair, n_per_class=None, mean=mean, train=False)
    xtr, ytr, xte, yte = xtr.to(dev), ytr.to(dev), xte.to(dev), yte.to(dev)
    print(f"pair {pair}: train {len(xtr)}, test {len(xte)}, device {dev}")

    model = SmallCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(xtr), args.batch):
            idx = perm[i:i + args.batch]
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(xte).argmax(1) == yte).float().mean().item()
        print(f"epoch {ep + 1}: last-batch loss {loss.item():.4f}, test accuracy {acc:.4f}")

    torch.save({"model": model.state_dict(), "pair": pair}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
