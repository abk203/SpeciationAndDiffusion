"""
Speciation via the CLONING protocol of Biroli, Bonnaire, de Bortoli & Mezard (2024),
checked against their analytic phi(t) (Eq. 6 / SI Eq. 27).  Population (exact) score only.

Protocol: run one backward trajectory from T down to time t, split it into two clones with
independent noise, run both to t=0, and record whether they end in the same class
(sign of m . x(0)).  phi(t) = P(same class).  phi: 1/2 (t large) -> 1 (t -> 0).

Setup follows SI D.1: m = (1,...,1) up to rotation (|m|^2 = d, i.e. mu_tilde = 1), sigma = 1,
T = 10, L = 1000 Euler-Maruyama steps.

Requires diffusion_pilot.py in the same folder (reuses make_mean / population_score).

Usage:
  python speciation_cloning.py                        # d = 16 32 64 128 256
  python speciation_cloning.py --dims 64 256 --n-traj 4000
  python speciation_cloning.py --tc                   # Eq. 10 collapse-time table (no simulation)
"""
import argparse
import time
import numpy as np
from diffusion_pilot import make_mean, population_score

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


# ------------------------------------------------------------- theory
def phi_analytic(t, d, sigma=1.0, mu_tilde=1.0, ny=20001):
    """Eq. (6): phi(t) = 1/2 * int dy [G+^2 + G-^2] / [G+ + G-]."""
    m = mu_tilde * np.sqrt(d)
    a = np.exp(-t)
    gam = (1.0 - a**2) + sigma**2 * a**2          # Gamma_t = Delta_t + sigma^2 e^{-2t}
    c, s = m * a, np.sqrt(gam)
    y = np.linspace(-c - 12 * s, c + 12 * s, ny)
    gp = np.exp(-(y - c) ** 2 / (2 * gam)) / np.sqrt(2 * np.pi * gam)
    gm = np.exp(-(y + c) ** 2 / (2 * gam)) / np.sqrt(2 * np.pi * gam)
    return 0.5 * _trapz((gp**2 + gm**2) / (gp + gm), y)


def collapse_time_theory(n, d, sigma=1.0):
    """Eq. (10): t_C = 1/2 log(1 + sigma^2 / (n^{2/d} - 1))."""
    return 0.5 * np.log(1.0 + sigma**2 / (n ** (2.0 / d) - 1.0))


def crossing(t, phi, level):
    """t at which a decreasing-in-t phi curve crosses `level` (linear interpolation)."""
    order = np.argsort(phi)
    return float(np.interp(level, phi[order], t[order]))


# ------------------------------------------------------------ simulation
def advance(x, ts, k_from, k_to, score_fn, rng):
    for k in range(k_from, k_to):
        h = ts[k] - ts[k + 1]
        x = x + h * (x + 2.0 * score_fn(x, ts[k])) + np.sqrt(2.0 * h) * rng.standard_normal(x.shape)
    return x


def cloning_phi(d, sigma, T, n_steps, n_traj, check_times, rng, m_scale=1.0):
    m = make_mean(d, m_scale)
    mhat = m / np.linalg.norm(m)
    score_fn = lambda x, t: population_score(x, t, m, sigma)
    ts = np.linspace(T, 0.0, n_steps + 1)          # score is never evaluated at t = 0
    idx = np.unique(np.abs(ts[None, :] - np.asarray(check_times)[:, None]).argmin(1))
    x = rng.standard_normal((n_traj, d))
    k, phis = 0, []
    for kk in idx:
        x = advance(x, ts, k, kk, score_fn, rng)
        k = kk
        x1 = advance(x.copy(), ts, kk, n_steps, score_fn, rng)
        x2 = advance(x.copy(), ts, kk, n_steps, score_fn, rng)
        phis.append(np.mean(np.sign(x1 @ mhat) == np.sign(x2 @ mhat)))
    phis = np.array(phis)
    return ts[idx], phis, np.sqrt(phis * (1 - phis) / n_traj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    ap.add_argument("--n-traj", type=int, default=2000)
    ap.add_argument("--n-steps", type=int, default=1000)
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--n-checks", type=int, default=17)
    ap.add_argument("--level", type=float, default=0.775)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", default="speciation_cloning.png")
    ap.add_argument("--tc", action="store_true", help="print Eq.10 collapse times and exit")
    args = ap.parse_args()

    if args.tc:
        ns = [200, 2000, 20000, 200000]
        ds = [16, 64, 256, 1024, 4096]
        print("Eq. (10) collapse time t_C (sigma = %.1f)" % args.sigma)
        print("n \\ d " + "".join(f"{d:>8}" for d in ds))
        for n in ns:
            print(f"{n:>6}" + "".join(f"{collapse_time_theory(n, d, args.sigma):>8.2f}" for d in ds))
        return

    rng = np.random.default_rng(args.seed)
    results = []
    print(f"{'d':>5} {'0.5log d':>9} | crossing of phi at level {args.level}: {'analytic':>9} {'sampled':>9} | "
          f"max|MC-analytic|/stderr  time")
    for d in args.dims:
        t0 = time.time()
        tS = 0.5 * np.log(d)
        checks = tS * np.linspace(0.4, 1.6, args.n_checks)
        t, phi, err = cloning_phi(d, args.sigma, args.T, args.n_steps, args.n_traj, checks, rng)
        phi_th = np.array([phi_analytic(tt, d, args.sigma) for tt in t])
        tt_fine = np.linspace(t.min(), t.max(), 400)
        phi_fine = np.array([phi_analytic(tt, d, args.sigma) for tt in tt_fine])
        c_an = crossing(tt_fine, phi_fine, args.level)
        c_mc = crossing(t, phi, args.level)
        z = np.max(np.abs(phi - phi_th) / np.maximum(err, 1e-3))
        print(f"{d:>5} {tS:>9.3f} | {'':>33}{c_an:>9.3f} {c_mc:>9.3f} | {z:>8.1f}             {time.time()-t0:5.1f}s")
        results.append((d, tS, t, phi, err, tt_fine, phi_fine))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for d, tS, t, phi, err, tt_fine, phi_fine in results:
            ln, = ax.plot(tt_fine / tS, phi_fine, lw=1.2)
            ax.errorbar(t / tS, phi, yerr=3 * err, fmt="o", ms=3, color=ln.get_color(), label=f"d={d}")
        ax.axvline(1.0, color="gray", ls="--", lw=0.8)
        ax.axhline(args.level, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("t / t_S,  t_S = 0.5 log d")
        ax.set_ylabel("phi(t) = P(two clones end in same class)")
        ax.set_title("Speciation, cloning protocol, exact population score\n(lines: Eq. 6; dots: sampled, 3 s.e.)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print("saved", args.plot)
    except ImportError:
        print("matplotlib not installed; skipped plot")


if __name__ == "__main__":
    main()
