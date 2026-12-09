"""
Pilot: speciation in a symmetric two-component Gaussian mixture with EXACT scores.

Data:      x0 ~ 0.5 N(+m, sigma^2 I) + 0.5 N(-m, sigma^2 I),  m = m_scale*sqrt(d) * e_1
Forward:   Ornstein-Uhlenbeck, x_t = e^{-t} x0 + sqrt(1 - e^{-2t}) * xi
Reverse:   dx = [x + 2 * score(x, t)] dt' + sqrt(2) dW   (t' runs backward), Euler-Maruyama

Two DIFFERENT scores (keep them separate everywhere in the report):
  population_score : score of the noised TRUE mixture   (closed form)
  empirical_score  : score of the noised FINITE training set Y (n points)

Usage:
  python diffusion_pilot.py --check          # gradient checks of both scores
  python diffusion_pilot.py                  # speciation pilot (population score)
  python diffusion_pilot.py --dims 16 32 64 128 --n-traj 4000 --n-steps 400
"""
import argparse
import numpy as np


# ---------------------------------------------------------------- data model
def make_mean(d, m_scale):
    m = np.zeros(d)
    m[0] = m_scale * np.sqrt(d)
    return m


def sample_data(n, m, sigma, rng):
    signs = rng.choice([-1.0, 1.0], size=n)
    return signs[:, None] * m[None, :] + sigma * rng.standard_normal((n, m.size))


def top_eigenvalue(m, sigma):
    # Cov = sigma^2 I + m m^T  ->  largest eigenvalue = sigma^2 + |m|^2
    return sigma**2 + float(m @ m)


# -------------------------------------------------------------------- scores
def population_score(x, t, m, sigma):
    a = np.exp(-t)
    var = a**2 * sigma**2 + (1.0 - a**2)
    mu = a * m
    return -x / var + (mu / var) * np.tanh(x @ mu / var)[:, None]


def empirical_score(x, t, Y):
    a = np.exp(-t)
    delta = 1.0 - a**2
    d2 = (x**2).sum(1)[:, None] - 2.0 * a * (x @ Y.T) + a**2 * (Y**2).sum(1)[None, :]
    logw = -d2 / (2.0 * delta)
    logw -= logw.max(1, keepdims=True)
    w = np.exp(logw)
    w /= w.sum(1, keepdims=True)
    return -(x - a * (w @ Y)) / delta


# ------------------------------------------------- log-densities (for checks)
def log_p_population(x, t, m, sigma):
    a = np.exp(-t)
    var = a**2 * sigma**2 + (1.0 - a**2)
    mu = a * m
    lp = -((x - mu) ** 2).sum(1) / (2 * var)
    lm = -((x + mu) ** 2).sum(1) / (2 * var)
    return np.logaddexp(lp, lm)  # constants dropped (do not affect the gradient)


def log_p_empirical(x, t, Y):
    a = np.exp(-t)
    delta = 1.0 - a**2
    d2 = (x**2).sum(1)[:, None] - 2.0 * a * (x @ Y.T) + a**2 * (Y**2).sum(1)[None, :]
    z = -d2 / (2.0 * delta)
    zmax = z.max(1, keepdims=True)
    return (zmax[:, 0] + np.log(np.exp(z - zmax).sum(1)))


def grad_check(logp, score, x, eps=1e-5):
    g = np.zeros_like(x)
    for j in range(x.shape[1]):
        e = np.zeros(x.shape[1]); e[j] = eps
        g[:, j] = (logp(x + e) - logp(x - e)) / (2 * eps)
    s = score(x)
    return np.max(np.abs(g - s)) / (np.max(np.abs(s)) + 1e-12)


def run_checks(rng):
    d, sigma, n = 8, 1.0, 20
    m = make_mean(d, 1.0)
    Y = sample_data(n, m, sigma, rng)
    x = rng.standard_normal((5, d)) * 2
    for t in (0.3, 1.0, 2.0):
        e_pop = grad_check(lambda z: log_p_population(z, t, m, sigma),
                           lambda z: population_score(z, t, m, sigma), x)
        e_emp = grad_check(lambda z: log_p_empirical(z, t, Y),
                           lambda z: empirical_score(z, t, Y), x)
        print(f"t={t:.1f}  rel. error  population: {e_pop:.2e}   empirical: {e_emp:.2e}")


# ------------------------------------------------------------ reverse sampler
def reverse_sample(score_fn, n_traj, d, T, t_min, n_steps, rng, proj_dir):
    """Returns time grid and projection of every trajectory on proj_dir at every step."""
    ts = np.linspace(T, t_min, n_steps + 1)
    x = rng.standard_normal((n_traj, d))
    proj = np.empty((n_steps + 1, n_traj))
    proj[0] = x @ proj_dir
    for k in range(n_steps):
        h = ts[k] - ts[k + 1]
        s = score_fn(x, ts[k])
        x = x + h * (x + 2.0 * s) + np.sqrt(2.0 * h) * rng.standard_normal(x.shape)
        proj[k + 1] = x @ proj_dir
    return ts, proj, x


# ---------------------------------------------------- speciation estimator
def commitment_curve(proj):
    """P(t) = fraction of trajectories whose sign along m-hat at time t equals their final sign."""
    final = np.sign(proj[-1])
    return (np.sign(proj) == final[None, :]).mean(axis=1)


def crossing_time(ts, P, level=0.75):
    """First time (going backward from T) at which P reaches `level`, linearly interpolated."""
    idx = np.argmax(P >= level)
    if P[idx] < level:
        return np.nan
    if idx == 0:
        return ts[0]
    t0, t1, p0, p1 = ts[idx - 1], ts[idx], P[idx - 1], P[idx]
    return t0 + (level - p0) * (t1 - t0) / (p1 - p0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="run score gradient checks and exit")
    ap.add_argument("--dims", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--m-scale", type=float, default=1.0, help="|m| = m_scale * sqrt(d)")
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--n-traj", type=int, default=2000)
    ap.add_argument("--n-steps", type=int, default=400)
    ap.add_argument("--T", type=float, default=5.0)
    ap.add_argument("--t-min", type=float, default=1e-3)
    ap.add_argument("--level", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", default="speciation_pilot.png")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    if args.check:
        run_checks(rng)
        return

    curves = []
    print(f"{'d':>5} {'Lambda':>9} {'t_S theory':>11} {'t_cross':>9}  (level={args.level})")
    for d in args.dims:
        m = make_mean(d, args.m_scale)
        proj_dir = m / np.linalg.norm(m)
        score_fn = lambda x, t: population_score(x, t, m, args.sigma)
        ts, proj, xfin = reverse_sample(score_fn, args.n_traj, d, args.T, args.t_min,
                                        args.n_steps, rng, proj_dir)
        P = commitment_curve(proj)
        lam = top_eigenvalue(m, args.sigma)
        t_s = 0.5 * np.log(lam)
        t_c = crossing_time(ts, P, args.level)
        print(f"{d:>5} {lam:>9.2f} {t_s:>11.3f} {t_c:>9.3f}")
        curves.append((d, ts, P, t_s))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, (d, ts, P, t_s) in enumerate(curves):
            line, = ax.plot(ts, P, label=f"d={d}")
            ax.axvline(t_s, color=line.get_color(), ls="--", lw=0.8)
        ax.invert_xaxis()
        ax.set_xlabel("diffusion time t (reverse process runs right to left)")
        ax.set_ylabel("P(sign at t = final sign)")
        ax.set_title("Speciation pilot, population score\n(dashed: theory 0.5 log Lambda)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"saved {args.plot}")
    except ImportError:
        print("matplotlib not installed; skipped plot")


if __name__ == "__main__":
    main()
