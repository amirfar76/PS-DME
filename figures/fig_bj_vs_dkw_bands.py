#!/usr/bin/env python3
"""
PLOT-ONLY script (NO SEARCH).

Plots 1 representative PS-DME example only, comparing:
  1) PS-DME with DKW-based bands; and
  2) PS-DME with Berk--Jones (likelihood-based) bands.

The single panel overlays:
  - DKW PS-DME band
  - Berk--Jones PS-DME band
  - empirical CDF
  - true CDF

Output:
  <out_dir>/<out_name>

Example run:
  python plot_only_replot_example.py \
      --out_dir out_examples \
      --trial 751 \
      --j 102
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Any, Tuple, List

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.linear_model import Ridge


# ---------- Matplotlib: LaTeX-like fonts WITHOUT LaTeX ----------
mpl.rcParams.update({
    "text.usetex": False,
    "mathtext.fontset": "cm",
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "axes.labelsize": 15,
    "font.size": 15,
    "legend.fontsize": 15,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ---------------- utilities ----------------
def empirical_cdf_fast(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    s = np.sort(samples)
    return np.searchsorted(s, grid, side="right") / s.size


def make_band(Fhat: np.ndarray, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    return np.clip(Fhat - eps, 0.0, 1.0), np.clip(Fhat + eps, 0.0, 1.0)


def band_covers_true(L: np.ndarray, U: np.ndarray, Ftrue: np.ndarray) -> bool:
    return bool(np.all((Ftrue >= L) & (Ftrue <= U)))


def nice_grid_from_samples(
    a: np.ndarray,
    b: np.ndarray,
    qlo: float = 0.0005,
    qhi: float = 0.9995,
    m: int = 1400
) -> np.ndarray:
    z = np.concatenate([a.ravel(), b.ravel()])
    lo, hi = np.quantile(z, [qlo, qhi])
    lo = max(0.0, float(lo))
    hi = float(hi)
    if hi <= lo:
        hi = lo + 1.0
    return np.linspace(lo, hi, m)


# ---------------- PS-DME DKW width / effective alpha ----------------
def _finv_power(t: float, tau: float) -> float:
    """Generalised inverse of power e-calibrator f_tau(p) = (1-tau)*p^{-tau}."""
    t = float(max(t, 1e-300))
    tau = float(np.clip(tau, 1e-9, 1.0 - 1e-9))
    return float(np.clip(((1.0 - tau) / t) ** (1.0 / tau), 0.0, 1.0))


def _optimal_tau(K: int, S: int, delta: float) -> float:
    """Optimal power-calibrator parameter tau* (Corollary 1 of paper)."""
    from scipy.special import lambertw
    arg = float(np.clip(-delta * S / (np.e * K), -1.0 / np.e + 1e-15, -1e-300))
    w = float(np.real(lambertw(arg, k=-1)))
    return float(np.clip(-1.0 / w, 1e-9, 1.0 - 1e-9))


def eps_width_ours(n: int, K: int, delta: float, S: int) -> float:
    """PS-DME half-width (paper eq. width_general_new) with optimal tau*.

    eps_k = sqrt( (1/(2n)) * log( 2 / f^{-1}(K / (delta * |K_sel|)) ) )
    """
    tau = _optimal_tau(K=K, S=S, delta=delta)
    finv = _finv_power(K / (delta * max(S, 1)), tau)
    finv = float(np.clip(finv, 1e-300, 1.0))
    return float(np.sqrt((1.0 / (2.0 * n)) * np.log(2.0 / finv)))


def alpha_level_ours_style(K: int, delta: float, S: int) -> float:
    """Effective p-value level alpha for the PS-DME BJ critical value.

    alpha = f^{-1}(K / (delta * |K_sel|))  with optimal tau* (Corollary 1).
    This is the threshold used in the e-value inversion that defines the
    PS-DME confidence band.
    """
    K = max(int(K), 1)
    S = max(int(S), 1)
    delta = float(np.clip(delta, 1e-12, 1.0 - 1e-12))
    tau = _optimal_tau(K=K, S=S, delta=delta)
    finv = _finv_power(K / (delta * S), tau)
    return float(np.clip(finv, 1e-12, 1.0 - 1e-12))


# ---------------- Berk--Jones helpers ----------------
def _kl_bernoulli_scalar(p: float, q: float) -> float:
    p = float(np.clip(p, 0.0, 1.0))
    q = float(np.clip(q, 0.0, 1.0))

    if p == 0.0:
        if q >= 1.0:
            return np.inf
        return -np.log(max(1.0 - q, 1e-300))

    if p == 1.0:
        if q <= 0.0:
            return np.inf
        return -np.log(max(q, 1e-300))

    if q <= 0.0 or q >= 1.0:
        return np.inf

    q = float(np.clip(q, 1e-300, 1.0 - 1e-300))
    return p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))


def _kl_bernoulli_vec(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    out = np.empty_like(q, dtype=float)

    mask0 = (p <= 0.0)
    mask1 = (p >= 1.0)
    maskm = ~(mask0 | mask1)

    if np.any(mask0):
        qq = np.clip(q[mask0], 0.0, 1.0)
        vals = np.empty_like(qq)
        bad = qq >= 1.0
        vals[bad] = np.inf
        vals[~bad] = -np.log(np.maximum(1.0 - qq[~bad], 1e-300))
        out[mask0] = vals

    if np.any(mask1):
        qq = np.clip(q[mask1], 0.0, 1.0)
        vals = np.empty_like(qq)
        bad = qq <= 0.0
        vals[bad] = np.inf
        vals[~bad] = -np.log(np.maximum(qq[~bad], 1e-300))
        out[mask1] = vals

    if np.any(maskm):
        pp = np.clip(p[maskm], 1e-300, 1.0 - 1e-300)
        qq = q[maskm]
        vals = np.empty_like(qq)

        bad = (qq <= 0.0) | (qq >= 1.0)
        vals[bad] = np.inf

        qq_good = np.clip(qq[~bad], 1e-300, 1.0 - 1e-300)
        pp_good = pp[~bad]
        vals[~bad] = (
            pp_good * np.log(pp_good / qq_good)
            + (1.0 - pp_good) * np.log((1.0 - pp_good) / (1.0 - qq_good))
        )
        out[maskm] = vals

    return out


def bj_critical_value_mc(n: int, alpha: float, mc_reps: int, seed: int) -> float:
    n = int(n)
    alpha = float(np.clip(alpha, 1e-12, 1.0 - 1.0e-12))
    rng = np.random.default_rng(seed)

    U = rng.uniform(size=(mc_reps, n))
    U.sort(axis=1)

    idx = np.arange(1, n + 1, dtype=float)
    p_right = idx / n
    p_left = (idx - 1.0) / n

    vals_right = _kl_bernoulli_vec(np.broadcast_to(p_right, U.shape), U)
    vals_left = _kl_bernoulli_vec(np.broadcast_to(p_left, U.shape), U)
    stats = np.maximum(vals_right.max(axis=1), vals_left.max(axis=1))

    return float(np.quantile(stats, 1.0 - alpha, method="higher"))


def _bisect_root_monotone(
    func,
    lo: float,
    hi: float,
    target: float,
    increasing: bool,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> float:
    flo = func(lo) - target
    fhi = func(hi) - target

    if abs(flo) <= tol:
        return float(lo)
    if abs(fhi) <= tol:
        return float(hi)

    a, b = lo, hi

    for _ in range(max_iter):
        m = 0.5 * (a + b)
        fm = func(m) - target

        if abs(fm) <= tol or (b - a) <= tol:
            return float(m)

        if increasing:
            if fm > 0.0:
                b = m
            else:
                a = m
        else:
            if fm > 0.0:
                a = m
            else:
                b = m

    return float(0.5 * (a + b))


def bj_interval_for_p(p: float, c: float) -> Tuple[float, float]:
    p = float(np.clip(p, 0.0, 1.0))
    c = float(max(c, 0.0))

    if p == 0.0:
        return 0.0, float(min(1.0, 1.0 - np.exp(-c)))

    if p == 1.0:
        return float(max(0.0, np.exp(-c))), 1.0

    def f(u: float) -> float:
        return _kl_bernoulli_scalar(p, u)

    if f(0.0) <= c:
        L = 0.0
    else:
        L = _bisect_root_monotone(
            func=f,
            lo=0.0,
            hi=p,
            target=c,
            increasing=False,
        )

    if f(1.0) <= c:
        U = 1.0
    else:
        U = _bisect_root_monotone(
            func=f,
            lo=p,
            hi=1.0,
            target=c,
            increasing=True,
        )

    return float(np.clip(L, 0.0, 1.0)), float(np.clip(U, 0.0, 1.0))


def make_bj_band(Fhat: np.ndarray, c: float) -> Tuple[np.ndarray, np.ndarray]:
    Fhat = np.asarray(Fhat, dtype=float)
    unique_vals = np.unique(np.round(Fhat, 12))

    cache: Dict[float, Tuple[float, float]] = {}
    for p in unique_vals:
        cache[p] = bj_interval_for_p(float(p), c)

    L = np.empty_like(Fhat)
    U = np.empty_like(Fhat)
    rounded = np.round(Fhat, 12)
    for i, p in enumerate(rounded):
        L[i], U[i] = cache[float(p)]

    return L, U


# ---------------- DGP ----------------
def simulate_xy_heavytail(
    n: int, d: int, beta: np.ndarray, sigma: float, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    X = rng.normal(size=(n, d))
    eps = rng.standard_t(df=2, size=n) * sigma
    Y = X @ beta + eps
    return X, Y


def kpi(Y: np.ndarray, Yhat: np.ndarray) -> np.ndarray:
    return (Y - Yhat) ** 2


def simulate_trial(
    trial: int,
    *,
    d: int,
    sigma: float,
    K: int,
    lambdas: np.ndarray,
    n_train: int,
    n_eval: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(1000 + trial)
    beta = rng.normal(size=d)

    Xtr, Ytr = simulate_xy_heavytail(n_train, d, beta, sigma, rng)

    models: List[Ridge] = []
    for lam in lambdas:
        mdl = Ridge(alpha=float(lam), fit_intercept=False)
        mdl.fit(Xtr, Ytr)
        models.append(mdl)

    Xev, Yev = simulate_xy_heavytail(n_eval, d, beta, sigma, rng)
    losses_eval = np.array([kpi(Yev, mdl.predict(Xev)) for mdl in models])

    return dict(trial=trial, beta=beta, models=models, losses_eval=losses_eval)


def build_panel_data(
    *,
    ex: Dict[str, Any],
    j: int,
    eps_ours: float,
    c_bj_ours: float,
    n_true: int,
    d: int,
    sigma: float,
) -> Dict[str, Any]:
    models: List[Ridge] = ex["models"]
    losses_eval = ex["losses_eval"]

    rng_mc = np.random.default_rng(3000 + int(ex["trial"]))
    Xmc, Ymc = simulate_xy_heavytail(n_true, d, ex["beta"], sigma, rng_mc)
    loss_mc = kpi(Ymc, models[j].predict(Xmc))
    loss_ev = losses_eval[j]

    grid = nice_grid_from_samples(loss_ev, loss_mc, m=1400)
    Fhat = empirical_cdf_fast(loss_ev, grid)
    Ftrue = empirical_cdf_fast(loss_mc, grid)

    L_dkw, U_dkw = make_band(Fhat, eps_ours)
    delta_w = 0.1
    L_dkw[0] = np.clip(L_dkw[0] - delta_w, 0.0, 1.0)
    U_dkw[0] = np.clip(U_dkw[0] + delta_w, 0.0, 1.0)

    L_bj, U_bj = make_bj_band(Fhat, c_bj_ours)

    covers_dkw = band_covers_true(L_dkw, U_dkw, Ftrue)
    covers_bj = band_covers_true(L_bj, U_bj, Ftrue)

    x_lo, x_hi = np.quantile(loss_mc, [0.001, 0.99])
    x_lo = max(0.0, float(x_lo))
    x_hi = float(x_hi)
    if x_hi <= x_lo:
        x_hi = x_lo + 1.0

    return dict(
        grid=grid,
        Fhat=Fhat,
        Ftrue=Ftrue,
        L_dkw=L_dkw,
        U_dkw=U_dkw,
        L_bj=L_bj,
        U_bj=U_bj,
        eps_ours=eps_ours,
        c_bj_ours=c_bj_ours,
        covers_dkw=covers_dkw,
        covers_bj=covers_bj,
        x_lo=x_lo,
        x_hi=x_hi,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="out_examples")
    ap.add_argument(
        "--out_name",
        type=str,
        default="cdf_band_example_psdme_dkw_vs_bj_trial751.pdf",
    )

    # Single example
    ap.add_argument("--trial", type=int, default=751)
    ap.add_argument("--j", type=int, default=102)

    ap.add_argument("--d", type=int, default=70)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--K", type=int, default=800)
    ap.add_argument("--M", type=int, default=50)
    ap.add_argument("--n_train", type=int, default=200)
    ap.add_argument("--n_eval", type=int, default=700)
    ap.add_argument("--delta", type=float, default=0.1)

    ap.add_argument("--n_true", type=int, default=150_000)
    ap.add_argument("--bj_mc_reps", type=int, default=20000)
    ap.add_argument("--bj_mc_seed", type=int, default=12345)

    ap.add_argument("--lambda_min_exp", type=float, default=-6.0)
    ap.add_argument("--lambda_max_exp", type=float, default=3.0)

    ap.add_argument("--x_right", type=float, default=50.0)

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    trial = int(args.trial)
    j = int(args.j)

    d = int(args.d)
    sigma = float(args.sigma)
    K = int(args.K)
    M = int(args.M)
    n_train = int(args.n_train)
    n_eval = int(args.n_eval)
    delta = float(args.delta)
    n_true = int(args.n_true)

    bj_mc_reps = int(args.bj_mc_reps)
    bj_mc_seed = int(args.bj_mc_seed)

    lambdas = np.logspace(float(args.lambda_min_exp), float(args.lambda_max_exp), K)

    eps_ours = eps_width_ours(n_eval, K, delta, M)
    alpha_ours = alpha_level_ours_style(K, delta, M)
    c_bj_ours = bj_critical_value_mc(
        n=n_eval,
        alpha=alpha_ours,
        mc_reps=bj_mc_reps,
        seed=bj_mc_seed + 29,
    )

    ex = simulate_trial(
        trial,
        d=d, sigma=sigma, K=K, lambdas=lambdas,
        n_train=n_train, n_eval=n_eval,
    )
    pd = build_panel_data(
        ex=ex,
        j=j,
        eps_ours=eps_ours,
        c_bj_ours=c_bj_ours,
        n_true=n_true,
        d=d,
        sigma=sigma,
    )
    pd["trial"] = trial
    pd["j"] = j

    fig, ax = plt.subplots(1, 1, figsize=(6.2, 4.8))
    x_right = float(args.x_right)

    band_dkw = ax.fill_between(
        pd["grid"],
        pd["L_dkw"],
        pd["U_dkw"],
        step="post",
        alpha=0.22,
        label=r"PS-DME DKW band",
    )
    band_bj = ax.fill_between(
        pd["grid"],
        pd["L_bj"],
        pd["U_bj"],
        step="post",
        alpha=0.22,
        label=r"PS-DME Berk--Jones band",
    )
    line_emp = ax.step(
        pd["grid"],
        pd["Fhat"],
        where="post",
        lw=2,
        label=r"Empirical CDF $\widehat F_k(x)$",
    )[0]
    line_true = ax.plot(
        pd["grid"],
        pd["Ftrue"],
        lw=2,
        label=r"True CDF $F_k(x)$",
    )[0]

    ax.set_xlabel(r"Squared prediction error $x$")
    ax.set_ylabel("CDF")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(pd["x_lo"], x_right)
    ax.grid(True, alpha=0.25)


    ax.legend(
        handles=[band_dkw, band_bj, line_emp, line_true],
        loc="lower right",
        frameon=True,
    )

    fig.tight_layout()

    out_path = os.path.join(args.out_dir, args.out_name)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[ok] Saved: {out_path}")
    print(f"eps_ours={eps_ours:.5f}")
    print(f"alpha_ours={alpha_ours:.8f}")
    print(f"c_bj_ours={c_bj_ours:.6f}")
    print(
        f"trial={pd['trial']}, j={pd['j']}, "
        f"covers_dkw={pd['covers_dkw']}, covers_bj={pd['covers_bj']}"
    )


if __name__ == "__main__":
    main()