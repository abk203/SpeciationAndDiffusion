import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = {}
for f in ["e3a_scaled.npz", "d128.npz", "d256.npz"]:
    z = np.load(f)
    for d in np.unique(z["d"]):
        m = z["d"] == d
        rows[int(d)] = (z["n"][m], z["eq10"][m], z["nn"][m], z["nn_se"][m], z["fe"][m])

fig, axes = plt.subplots(1, 5, figsize=(12, 2.6))
for ax, d in zip(axes, sorted(rows)):
    n, eq, nn, se, fe = rows[d]
    ax.plot(n, eq, "k-", lw=1.2, label="Eq. 10")
    ax.errorbar(n, nn, yerr=3 * se, fmt="o", ms=3, capsize=2, label="nn (scaled)")
    ax.plot(n, fe, "x", ms=5, label=r"$f^e$")
    ax.set_xscale("log")
    ax.set_title(f"d = {d}")
    ax.set_xlabel("n")
axes[0].set_ylabel(r"collapse time $\hat t_C$")
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig("e3a_all_d.png", dpi=200)
print("saved e3a_all_d.png")