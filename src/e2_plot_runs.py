"""
Overlay several e2_cloning runs (.npz files) in one figure and print each run's 0.775 crossing.

  python3 e2_plot_runs.py e2_cloning.npz e2_cloning_seed1.npz --out e2_runs.png
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="e2_runs.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for f in args.files:
        r = np.load(f)
        x, phi, se = r["t_over_tS"], r["phi"], r["se"]
        order = np.argsort(x)
        x, phi, se = x[order], phi[order], se[order]
        o2 = np.argsort(phi)
        cross = float(np.interp(0.775, phi[o2], x[o2]))
        ax.errorbar(x, phi, yerr=3 * se, fmt="o-", ms=3, lw=1, label=f"{f} (n={int(r['n_traj'])}, crossing {cross:.2f})")
        print(f"{f}: n_traj={int(r['n_traj'])}, phi = 0.775 at t/t_S = {cross:.2f}")
    ax.axvline(1.0, color="gray", ls="--", lw=0.8)
    ax.axhline(0.775, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("t / t_S")
    ax.set_ylabel("phi(t)")
    ax.set_title("MNIST (1, 8) speciation, trained 0.5M U-Net (errorbars: 3 s.e.)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("saved", args.out)


if __name__ == "__main__":
    main()
