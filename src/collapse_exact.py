"""
E3(a): collapse time vs training-set size n, with the EXACT EMPIRICAL score (closed form, memorizes by construction).

Gaussian mixture as in E1 (means +-m, |m|^2 = d, sigma = 1); n training points Y drawn from it.
Backward process: Euler-Maruyama with T = 10, 1000 steps, score = score of the noised training set.

Three estimators of the collapse time t_C, compared with the paper's Eq. 10:
  nn   : t_hat_C = last time along a backward trajectory at which the index of the nearest training
         point changes, averaged over trajectories.  "Nearest" = argmax of the posterior weight,
         i.e. nearest to e^{-t} a_mu (my reading of the paper, which does not say whether x(t) is
         compared with a_mu or e^{-t} a_mu).
  fe   : largest t at which the empirical excess entropy density f^e(t)/alpha leaves ~0,
         f^e = s_sep - s_e (paper Eq. 5 and SI Eq. 56).  Needs a Monte Carlo entropy estimate with
         n' samples.  "Leaves 0" is implemented as crossing a small level (--fe-level), so the
         result depends on that level and on noise.
  phiC : t at which the probability that two clones collapse onto the same training point equals 0.6
         (the value the paper observes at its t_hat_C; this is an empirical observation, not theory).
Also printed: median distance of final samples to their nearest training point, relative to the
typical spacing between training points.  Much smaller than 1 means the samples are memorized.

Usage:
  python3 collapse_exact.py --dims 16 --ns 50 200            # quick test
  python3 collapse_exact.py                                   # d = 16 32 64, n = 50 ... 2000
  python3 collapse_exact.py --phi-c                           # also the clone estimator (slower)
Requires diffusion_pilot.py and speciation_cloning.py in the same folder.
"""
import argparse
import time
import numpy as np
from diffusion_pilot import make_mean, sample_data
from speciation_cloning import advance, collapse_time_theory


# ----------------------------------------------------------- exact empirical score
def score_and_idx(x, t, Y):
    """Empirical score at time t and, for each row of x, the index of the nearest e^{-t} y_mu."""
    a = np.exp(-t)
    delta = 1.0 - a * a
    d2 = (x**2).sum(1)[:, None] - 2.0 * a * (x @ Y.T) + a * a * (Y**2).sum(1)[None, :]
    logw = -d2 / (2.0 * delta)
    idx = logw.argmax(1)
    logw -= logw.max(1, keepdims=True)
    w = np.exp(logw)
    w /= w.sum(1, keepdims=True)
    return -(x - a * (w @ Y)) / delta, idx


def final_nn(x, Y):
    d2 = (x**2).sum(1)[:, None] - 2.0 * (x @ Y.T) + (Y**2).sum(1)[None, :]
    i = d2.argmin(1)
    return i, np.sqrt(np.maximum(d2[np.arange(len(x)), i], 0.0))


# ------------------------------------------------------------ estimator 1: nn index
def run_with_index(Y, n_traj, T, n_steps, rng, raw=False):
    d = Y.shape[1]
    ts = np.linspace(T, 0.0, n_steps + 1)
    x = rng.standard_normal((n_traj, d))
    idx = np.empty((n_steps + 1, n_traj), dtype=np.int64)
    for k in range(n_steps):
        h = ts[k] - ts[k + 1]
        s, idx[k] = score_and_idx(x, ts[k], Y)
        if raw:   # nearest raw training point a_mu instead of e^{-t} a_mu
            idx[k] = ((x**2).sum(1)[:, None] - 2.0 * (x @ Y.T) + (Y**2).sum(1)[None, :]).argmin(1)
        x = x + h * (x + 2.0 * s) + np.sqrt(2.0 * h) * rng.standard_normal(x.shape)
    idx[n_steps], dist = final_nn(x, Y)
    return ts, idx, x, dist


def last_change_times(ts, idx):
    changes = idx[:-1] != idx[1:]
    anyc = changes.any(axis=0)
    last = changes.shape[0] - 1 - np.argmax(changes[::-1], axis=0)
    t_hat = 0.5 * (ts[last] + ts[last + 1])
    return np.where(anyc, t_hat, np.nan), (~anyc).mean()


# ------------------------------------------------------ estimator 2: excess entropy
def fe_curve(Y, t_eval, n_prime, rng):
    n, d = Y.shape
    out = []
    for t in t_eval:
        a = np.exp(-t)
        delta = 1.0 - a * a
        mu = rng.integers(0, n, n_prime)
        xs = a * Y[mu] + np.sqrt(delta) * rng.standard_normal((n_prime, d))
        d2 = (xs**2).sum(1)[:, None] - 2.0 * a * (xs @ Y.T) + a * a * (Y**2).sum(1)[None, :]
        z = -d2 / (2.0 * delta)
        zm = z.max(1)
        lse = zm + np.log(np.exp(z - zm[:, None]).sum(1))
        logp = -np.log(n) + lse - 0.5 * d * np.log(2 * np.pi * delta)
        s_e = -logp.mean() / d
        s_sep = np.log(n) / d + 0.5 + 0.5 * np.log(2 * np.pi * delta)
        out.append(s_sep - s_e)
    return np.array(out)


def fe_crossing(t_eval, fe_over_alpha, level):
    """Largest t at which f^e/alpha is at or below `level` (scanning down from large t)."""
    below = np.flatnonzero(fe_over_alpha <= level)
    if len(below) == 0:
        return np.nan
    k = below.max()
    if k == len(t_eval) - 1:
        return np.nan
    t0, t1, f0, f1 = t_eval[k], t_eval[k + 1], fe_over_alpha[k], fe_over_alpha[k + 1]
    return t0 + (level - f0) * (t1 - t0) / (f1 - f0)


# ------------------------------------------------------ estimator 3: clone collapse
def phi_c_curve(Y, T, n_steps, n_traj, check_times, rng):
    d = Y.shape[1]
    score_fn = lambda x, t: score_and_idx(x, t, Y)[0]
    ts = np.linspace(T, 0.0, n_steps + 1)
    idx = np.unique(np.abs(ts[None, :] - np.asarray(check_times)[:, None]).argmin(1))
    x = rng.standard_normal((n_traj, d))
    k, phis = 0, []
    for kk in idx:
        x = advance(x, ts, k, kk, score_fn, rng)
        k = kk
        i1, _ = final_nn(advance(x.copy(), ts, kk, n_steps, score_fn, rng), Y)
        i2, _ = final_nn(advance(x.copy(), ts, kk, n_steps, score_fn, rng), Y)
        phis.append(np.mean(i1 == i2))
    return ts[idx], np.array(phis)

import warnings
def agg(k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(R[k]), np.nanstd(R[k], ddof=1) / np.sqrt(args.reps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--ns", type=int, nargs="+", default=[50, 100, 200, 500, 1000, 2000])
    ap.add_argument("--n-traj", type=int, default=200)
    ap.add_argument("--n-steps", type=int, default=1000)
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--n-prime", type=int, default=2000, help="Monte Carlo samples for the entropy estimate")
    ap.add_argument("--fe-level", type=float, default=0.05)
    ap.add_argument("--phi-c", action="store_true")
    ap.add_argument("--nn-raw", action="store_true", help="nn estimator: compare x(t) with a_mu, not e^{-t} a_mu")
    ap.add_argument("--n-traj-clone", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--plot", default="collapse_exact.png")
    ap.add_argument("--save", default="collapse_exact.npz")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    hdr = f"{'d':>4} {'n':>5} | {'Eq.10':>6} {'nn: t_hat_C':>16} {'fe':>6}"
    hdr += f" {'phiC':>6}" if args.phi_c else ""
    hdr += f" | {'final dist / spacing':>20}  time"
    print(hdr)
    rows = []
    for d in args.dims:
        m = make_mean(d, 1.0)
        for n in args.ns:
            t0 = time.time()
            tc_th = collapse_time_theory(n, d, args.sigma)
            R = {"nn": [], "never": [], "fe": [], "phic": [], "ratio": []}
            for rep in range(args.reps):
                rng = np.random.default_rng([args.seed, d, n, rep])
                Y = sample_data(n, m, args.sigma, rng)
                ts, idx, xfin, dist = run_with_index(Y, args.n_traj, args.T, args.n_steps, rng, raw=args.nn_raw)
                th, never = last_change_times(ts, idx)
                R["nn"].append(np.nanmean(th)); R["never"].append(never)
                pair = np.sqrt(np.maximum((Y**2).sum(1)[:, None] - 2 * Y @ Y.T + (Y**2).sum(1)[None, :], 0))
                np.fill_diagonal(pair, np.inf)
                R["ratio"].append(np.median(dist) / np.median(pair.min(1)))
                t_eval = np.linspace(0.05, 3.5, 70)
                fe = fe_curve(Y, t_eval, args.n_prime, rng) / (np.log(n) / d)
                R["fe"].append(fe_crossing(t_eval, fe, args.fe_level))
                ph_c = np.nan
                if args.phi_c:
                    checks = tc_th * np.linspace(0.4, 2.0, 9)
                    tt, ph = phi_c_curve(Y, args.T, args.n_steps, args.n_traj_clone, checks, rng)
                    order = np.argsort(ph)
                    ph_c = float(np.interp(0.6, ph[order], tt[order])) if ph.min() <= 0.6 <= ph.max() else np.nan
                R["phic"].append(ph_c)
            agg = lambda k: (np.nanmean(R[k]), np.nanstd(R[k], ddof=1) / np.sqrt(args.reps))
            nn_mean, nn_se = agg("nn"); fe_c, fe_se = agg("fe"); phic, _ = agg("phic"); ratio, _ = agg("ratio")
            never_frac = np.mean(R["never"])
            line = f"{d:>4} {n:>5} | {tc_th:>6.2f} {nn_mean:>9.2f} +/-{nn_se:4.2f} {fe_c:>6.2f} +/-{fe_se:4.2f}"
            line += f" {phic:>6.2f}" if args.phi_c else ""
            line += f" | {ratio:>20.3f} never={never_frac:.3f} {time.time() - t0:4.0f}s"
            print(line)
            rows.append((d, n, tc_th, nn_mean, nn_se, fe_c, phic, ratio))

    rows = np.array(rows)
    np.savez(args.save, d=rows[:, 0], n=rows[:, 1], eq10=rows[:, 2], nn=rows[:, 3], nn_se=rows[:, 4],
             fe=rows[:, 5], phic=rows[:, 6], ratio=rows[:, 7])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for i, d in enumerate(args.dims):
            r = rows[rows[:, 0] == d]
            c = f"C{i}"
            nn_grid = np.logspace(np.log10(min(args.ns)), np.log10(max(args.ns)), 100)
            ax.plot(nn_grid, collapse_time_theory(nn_grid, d, args.sigma), color=c, lw=1.2)
            ax.errorbar(r[:, 1], r[:, 3], yerr=3 * r[:, 4], fmt="o", ms=4, color=c, label=f"d={d}: nn index")
            ax.plot(r[:, 1], r[:, 5], "x", color=c, ms=6, label=f"d={d}: f^e")
            if args.phi_c:
                ax.plot(r[:, 1], r[:, 6], "+", color=c, ms=7, label=f"d={d}: phi_C")
        ax.set_xscale("log")
        ax.set_xlabel("training set size n")
        ax.set_ylabel("collapse time t_C")
        ax.set_title("Exact empirical score; lines: Eq. 10")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print("saved", args.plot, "and", args.save)
    except ImportError:
        print("matplotlib not installed; skipped plot, data saved to", args.save)


if __name__ == "__main__":
    main()
