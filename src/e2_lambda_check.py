"""
E2, step 1: reproduce the paper's Table 1 entry for MNIST (n = 10000, d = 1024, Lambda = 7.66, t_S = 1.02).

Lambda = largest eigenvalue of the data covariance, t_S = 0.5 * log(Lambda).
The paper's text is inconsistent about which two digits it used (SI D.2 says zero and seven,
the Fig. 6 caption says one and eight), and Lambda depends on pixel scaling, so this script
scans ALL 45 digit pairs under two scalings and prints the closest matches to 7.66.

Preprocessing (SI D.2): zero-pad 28x28 -> 32x32 (d = 1024), center the data.
Scalings tried:  '01'  = pixels in [0, 1]      'pm1' = pixels in [-1, 1]

Usage:
  python3 e2_lambda_check.py --root ./data      # folder that already holds the MNIST download
"""
import argparse
import itertools
import numpy as np

TARGET_LAMBDA = 7.66   # paper, Table 1
TARGET_TS = 1.02


def load_mnist(root):
    from torchvision.datasets import MNIST
    ds = MNIST(root=root, train=True, download=False)
    return ds.data.numpy(), ds.targets.numpy()


def top_eigenvalue(images, labels, pair, scale):
    """images: (N, 28, 28) uint8; returns (n_used, Lambda) for the two-digit subset."""
    x = images[np.isin(labels, pair)]
    x = np.pad(x, ((0, 0), (2, 2), (2, 2)))            # zero-pad raw pixels to 32x32
    x = x.astype(np.float64) / 255.0
    if scale == "pm1":
        x = 2.0 * x - 1.0
    n = len(x)
    x = x.reshape(n, -1)
    x = x - x.mean(axis=0)                              # center
    cov = x.T @ x / n
    return n, float(np.linalg.eigvalsh(cov)[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./data", help="folder holding the MNIST download")
    ap.add_argument("--top", type=int, default=5, help="how many closest pairs to list per scaling")
    args = ap.parse_args()

    images, labels = load_mnist(args.root)
    print(f"loaded {len(images)} training images; target Lambda = {TARGET_LAMBDA}, t_S = {TARGET_TS}\n")

    for scale in ("01", "pm1"):
        rows = []
        for pair in itertools.combinations(range(10), 2):
            n, lam = top_eigenvalue(images, labels, pair, scale)
            rows.append((abs(lam - TARGET_LAMBDA), pair, n, lam))
        rows.sort()
        print(f"scaling = {scale}: pairs closest to Lambda = {TARGET_LAMBDA}")
        print(f"  {'pair':>8} {'n':>7} {'Lambda':>8} {'t_S':>6}")
        for _, pair, n, lam in rows[: args.top]:
            print(f"  {str(pair):>8} {n:>7} {lam:>8.2f} {0.5 * np.log(lam):>6.2f}")
        for pair in ((0, 7), (1, 8)):
            n, lam = top_eigenvalue(images, labels, pair, scale)
            print(f"  (the paper's two candidate pairs)  {pair}: n={n}, Lambda={lam:.2f}, t_S={0.5 * np.log(lam):.2f}")
        print()


if __name__ == "__main__":
    main()
