#!/usr/bin/env python3
"""
Synthetic experiment: compare only

  1) PS-DME via DKW   (current method)
  2) PS-DME via BJ    (new Berk--Jones / likelihood-based method)

by plotting the best optimistic and pessimistic quantile bounds among the
selected configurations.

Run example:
python synthetic.py \
  --out_dir out_synth \
  --seed 0 \
  --d 10 \
  --sigma 1.0 \
  --n_train 300 \
  --n_eval 20 \
  --replications 200 \
  --delta 0.1 \
  --p_grid 101 \
  --lambda_min_exp -4 \
  --lambda_max_exp 3 \
  --K 2000 \
  --M 1000

KPI is LOSS (squared error), so LOWER IS BETTER.

For each selected config j and each p:
  optimistic (lower) quantile bound:
      Q_L^j(p) = inf{t : U_j(t) >= p}

  pessimistic (upper) quantile bound:
      Q_U^j(p) = inf{t : L_j(t) >= p}

We aggregate across selected configs using MIN (best) because loss is lower-is-better:
  best_optimistic(p)  = min_{j in S} Q_L^j(p)
  best_pessimistic(p) = min_{j in S} Q_U^j(p)

Outputs:
  out_dir/
    best_lower_quantile_bounds.pdf
    best_upper_quantile_bounds.pdf
    selection_summaries.json
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Tuple, List

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 15,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 15,
    "mathtext.fontset": "cm",
})


# ----------------------------
# DGP + Ridge (fast, exact)
# ----------------------------

def simulate_xy(n: int, d: int, beta: np.ndarray, sigma: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    X = rng.normal(size=(n, d))
    Y = X @ beta + rng.normal(scale=sigma, size=n)
    return X, Y


def ridge_solutions_fast(X: np.ndarray, y: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    """
    Compute ridge coefficients for all lambdas without fitting K sklearn models.
      beta_hat(λ) = (X^T X + λ I)^{-1} X^T y
    Returns beta_hats: (K, d)
    """
    XtX = X.T @ X
    Xty = X.T @ y
    s, V = np.linalg.eigh(XtX)
    VtXty = V.T @ Xty
    inv = 1.0 / (s[None, :] + lambdas[:, None])   # (K, d)
    tmp = inv * VtXty[None, :]                    # (K, d)
    beta_hats = tmp @ V.T                         # (K, d)
    return beta_hats


# ----------------------------
# PS-DME width / effective alpha (matching paper equations)
# ----------------------------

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


def eps_ps_dme(n: int, K: int, S: int, delta: float, tau: float = None) -> float:
    """PS-DME half-width (paper eq. width_general_new).
    eps_k = sqrt( (1/(2n_k)) * log( 2 / f^{-1}(K / (delta * |K_sel|)) ) )
    """
    S = max(int(S), 1)
    n = max(int(n), 1)
    K = max(int(K), 1)
    delta = float(np.clip(delta, 1e-12, 1.0 - 1e-12))
    if tau is None:
        tau = _optimal_tau(K=K, S=S, delta=delta)
    finv = _finv_power(K / (delta * S), tau)
    finv = float(np.clip(finv, 1e-300, 1.0))
    return float(np.sqrt((1.0 / (2.0 * n)) * np.log(2.0 / finv)))


def alpha_ps_dme(K: int, S: int, delta: float, tau: float = None) -> float:
    """Effective alpha level for PS-DME BJ critical value.
    alpha = f^{-1}(K / (delta * |K_sel|)).
    """
    K = max(int(K), 1)
    S = max(int(S), 1)
    delta = float(np.clip(delta, 1e-12, 1.0 - 1e-12))
    if tau is None:
        tau = _optimal_tau(K=K, S=S, delta=delta)
    finv = _finv_power(K / (delta * S), tau)
    return float(np.clip(finv, 1e-12, 1.0 - 1e-12))


# ----------------------------
# BJ helpers
# ----------------------------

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
    """
    Monte Carlo estimate of c_n(1-alpha) under Unif[0,1].
    """
    n = int(n)
    alpha = float(np.clip(alpha, 1e-12, 1.0 - 1e-12))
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
    """
    Compute [L(p), U(p)] = {u in [0,1] : KL(p,u) <= c}.
    """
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


def make_bj_lookup(n: int, c: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    For empirical CDF values k/n, k=0,...,n, compute the BJ lower/upper envelopes.
    Returns arrays L_vals[k], U_vals[k].
    """
    L_vals = np.empty(n + 1, dtype=float)
    U_vals = np.empty(n + 1, dtype=float)
    for k in range(n + 1):
        p = k / n
        L_vals[k], U_vals[k] = bj_interval_for_p(p, c)
    return L_vals, U_vals


# ----------------------------
# Selection + quantile bounds
# ----------------------------

def select_topM_lower_is_better(losses: np.ndarray, M: int) -> np.ndarray:
    means = losses.mean(axis=0)
    M = min(int(M), losses.shape[1])
    return np.argsort(means)[:M]


def empirical_quantile_higher_from_sorted(sorted_samples: np.ndarray, p: float, support_min: float = 0.0) -> float:
    """
    Right-continuous quantile with "higher" rule:
      Q(p) = inf{t: Fhat(t) >= p}
    For sorted samples s[0] <= ... <= s[n-1]:
      if p <= 0 -> support_min
      if p >= 1 -> s[-1]
      else return s[ceil(n*p)-1]
    """
    n = int(sorted_samples.size)
    if p <= 0.0:
        return float(support_min)
    if p >= 1.0:
        return float(sorted_samples[-1])
    k = int(np.ceil(n * p))
    k = min(max(k, 1), n)
    return float(sorted_samples[k - 1])


def quantile_bounds_from_sorted_dkw(
    sorted_samples: np.ndarray,
    eps: float,
    p_grid: np.ndarray,
    support_min: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    DKW band inversion:
      optimistic  = Q(max(p - eps, 0))
      pessimistic = Q(min(p + eps, 1))
    """
    p_lo = np.maximum(p_grid - eps, 0.0)
    p_hi = np.minimum(p_grid + eps, 1.0)

    q_lo = np.array(
        [empirical_quantile_higher_from_sorted(sorted_samples, float(p), support_min=support_min) for p in p_lo],
        dtype=float,
    )
    q_hi = np.array(
        [empirical_quantile_higher_from_sorted(sorted_samples, float(p), support_min=support_min) for p in p_hi],
        dtype=float,
    )
    return q_lo, q_hi


def quantile_bounds_from_sorted_bj(
    sorted_samples: np.ndarray,
    c_bj: float,
    p_grid: np.ndarray,
    support_min: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Invert the BJ band:
      optimistic  = inf{t : U(t) >= p}
      pessimistic = inf{t : L(t) >= p}

    We evaluate the band on the step-function grid induced by the order statistics.
    Before the first sample, Fhat=0, so we also use the k=0 band value.
    """
    n = int(sorted_samples.size)
    L_vals, U_vals = make_bj_lookup(n, c_bj)

    q_lo = np.empty_like(p_grid, dtype=float)
    q_hi = np.empty_like(p_grid, dtype=float)

    U0 = float(U_vals[0])

    for idx_p, p in enumerate(p_grid):
        p = float(p)

        # optimistic bound via upper envelope U
        if p <= U0:
            q_lo[idx_p] = float(support_min)
        else:
            hits_u = np.flatnonzero(U_vals[1:] >= p)
            if hits_u.size == 0:
                q_lo[idx_p] = float(sorted_samples[-1])
            else:
                q_lo[idx_p] = float(sorted_samples[int(hits_u[0])])

        # pessimistic bound via lower envelope L
        hits_l = np.flatnonzero(L_vals[1:] >= p)
        if hits_l.size == 0:
            q_hi[idx_p] = float(sorted_samples[-1])
        else:
            q_hi[idx_p] = float(sorted_samples[int(hits_l[0])])

    return q_lo, q_hi


def best_quantile_curves_among_selected_lower_is_better_dkw(
    losses_band: np.ndarray,     # (n_band, K)
    selected: np.ndarray,        # (S,)
    eps: float,
    p_grid: np.ndarray,
    support_min: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      best_optimistic[p]  = min_j Q_L^j(p)
      best_pessimistic[p] = min_j Q_U^j(p)
    """
    best_lower = np.full_like(p_grid, np.inf, dtype=float)
    best_upper = np.full_like(p_grid, np.inf, dtype=float)

    for j in selected:
        s = np.sort(np.maximum(losses_band[:, int(j)].astype(float), support_min))
        q_lo, q_hi = quantile_bounds_from_sorted_dkw(s, eps=eps, p_grid=p_grid, support_min=support_min)
        best_lower = np.minimum(best_lower, q_lo)
        best_upper = np.minimum(best_upper, q_hi)

    return best_lower, best_upper


def best_quantile_curves_among_selected_lower_is_better_bj(
    losses_band: np.ndarray,     # (n_band, K)
    selected: np.ndarray,        # (S,)
    c_bj: float,
    p_grid: np.ndarray,
    support_min: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      best_optimistic[p]  = min_j Q_L^j(p)
      best_pessimistic[p] = min_j Q_U^j(p)
    """
    best_lower = np.full_like(p_grid, np.inf, dtype=float)
    best_upper = np.full_like(p_grid, np.inf, dtype=float)

    for j in selected:
        s = np.sort(np.maximum(losses_band[:, int(j)].astype(float), support_min))
        q_lo, q_hi = quantile_bounds_from_sorted_bj(s, c_bj=c_bj, p_grid=p_grid, support_min=support_min)
        best_lower = np.minimum(best_lower, q_lo)
        best_upper = np.minimum(best_upper, q_hi)

    return best_lower, best_upper


# ----------------------------
# Helpers
# ----------------------------

def assert_monotone_nondec(arr: np.ndarray, name: str, tol: float = 1e-12) -> None:
    if np.any(np.diff(arr) < -tol):
        raise RuntimeError(f"[sanity] {name} is not nondecreasing. min diff = {np.min(np.diff(arr))}")


# ----------------------------
# Main
# ----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)

    # DGP sizes
    ap.add_argument("--d", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--n_eval", type=int, default=1000)

    # hyperparams
    ap.add_argument("--K", type=int, default=200)
    ap.add_argument("--M", type=int, default=5)

    # experiment
    ap.add_argument("--replications", type=int, default=200)
    ap.add_argument("--delta", type=float, default=0.1)

    # plotting grid
    ap.add_argument("--p_grid", type=int, default=101, help="number of p points INCLUDING p=1")
    ap.add_argument("--lambda_min_exp", type=float, default=-4.0)
    ap.add_argument("--lambda_max_exp", type=float, default=3.0)

    # BJ critical value approximation
    ap.add_argument("--bj_mc_reps", type=int, default=20000)
    ap.add_argument("--bj_mc_seed", type=int, default=12345)

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    method_names = ["ps_dme_dkw", "ps_dme_bj"]

    if int(args.p_grid) < 2:
        raise ValueError("--p_grid must be >= 2")
    p_grid = np.linspace(0.0, 1.0, int(args.p_grid), endpoint=True)

    lambdas = np.logspace(args.lambda_min_exp, args.lambda_max_exp, int(args.K))

    curves_lower: Dict[str, np.ndarray] = {mn: np.zeros_like(p_grid, dtype=float) for mn in method_names}
    curves_upper: Dict[str, np.ndarray] = {mn: np.zeros_like(p_grid, dtype=float) for mn in method_names}
    curves_lower_sq: Dict[str, np.ndarray] = {mn: np.zeros_like(p_grid, dtype=float) for mn in method_names}
    curves_upper_sq: Dict[str, np.ndarray] = {mn: np.zeros_like(p_grid, dtype=float) for mn in method_names}

    rng_master = np.random.default_rng(args.seed)

    # common alpha / BJ critical value for PS-DME
    alpha_ps = alpha_ps_dme(K=int(args.K), S=int(args.M), delta=float(args.delta))
    c_bj_ps = bj_critical_value_mc(
        n=int(args.n_eval),
        alpha=alpha_ps,
        mc_reps=int(args.bj_mc_reps),
        seed=int(args.bj_mc_seed),
    )

    for rep in range(int(args.replications)):
        rng = np.random.default_rng(int(rng_master.integers(1, 10**9)))

        beta = rng.normal(size=int(args.d))

        # Train once; compute all K ridge solutions fast
        Xtr, Ytr = simulate_xy(int(args.n_train), int(args.d), beta, float(args.sigma), rng)
        beta_hats = ridge_solutions_fast(Xtr, Ytr, lambdas)  # (K, d)

        # Eval set -> loss samples per config
        n_eval = int(args.n_eval)
        Xev, Yev = simulate_xy(n_eval, int(args.d), beta, float(args.sigma), rng)
        preds = Xev @ beta_hats.T
        losses = (Yev[:, None] - preds) ** 2  # (n_eval, K)
        n, K = losses.shape

        # Common selection
        sel_common = select_topM_lower_is_better(losses, args.M)
        S = int(sel_common.size)

        # PS-DME via DKW
        eps_full = eps_ps_dme(n=n, K=K, S=S, delta=args.delta)
        bl_dkw, bu_dkw = best_quantile_curves_among_selected_lower_is_better_dkw(
            losses_band=losses,
            selected=sel_common,
            eps=eps_full,
            p_grid=p_grid,
            support_min=0.0,
        )

        if np.any(bl_dkw > bu_dkw + 1e-12):
            raise RuntimeError("[sanity] ps_dme_dkw optimistic > pessimistic somewhere.")
        assert_monotone_nondec(bl_dkw, "ps_dme_dkw optimistic")
        assert_monotone_nondec(bu_dkw, "ps_dme_dkw pessimistic")

        curves_lower["ps_dme_dkw"] += bl_dkw
        curves_upper["ps_dme_dkw"] += bu_dkw
        curves_lower_sq["ps_dme_dkw"] += bl_dkw ** 2
        curves_upper_sq["ps_dme_dkw"] += bu_dkw ** 2

        # PS-DME via BJ
        bl_bj, bu_bj = best_quantile_curves_among_selected_lower_is_better_bj(
            losses_band=losses,
            selected=sel_common,
            c_bj=c_bj_ps,
            p_grid=p_grid,
            support_min=0.0,
        )

        if np.any(bl_bj > bu_bj + 1e-12):
            raise RuntimeError("[sanity] ps_dme_bj optimistic > pessimistic somewhere.")
        assert_monotone_nondec(bl_bj, "ps_dme_bj optimistic")
        assert_monotone_nondec(bu_bj, "ps_dme_bj pessimistic")

        curves_lower["ps_dme_bj"] += bl_bj
        curves_upper["ps_dme_bj"] += bu_bj
        curves_lower_sq["ps_dme_bj"] += bl_bj ** 2
        curves_upper_sq["ps_dme_bj"] += bu_bj ** 2

    # average
    R = max(int(args.replications), 1)
    curves_lower_se: Dict[str, np.ndarray] = {}
    curves_upper_se: Dict[str, np.ndarray] = {}

    for mn in method_names:
        curves_lower[mn] /= R
        curves_upper[mn] /= R

        var_lower = curves_lower_sq[mn] / R - curves_lower[mn] ** 2
        var_upper = curves_upper_sq[mn] / R - curves_upper[mn] ** 2
        var_lower = np.maximum(var_lower, 0.0)
        var_upper = np.maximum(var_upper, 0.0)

        curves_lower_se[mn] = np.sqrt(var_lower / R)
        curves_upper_se[mn] = np.sqrt(var_upper / R)

    # final sanity
    for mn in method_names:
        if np.any(curves_lower[mn] > curves_upper[mn] + 1e-12):
            raise RuntimeError(f"[sanity] averaged {mn} violated optimistic<=pessimistic.")

    # Plotting
    pretty = {
        "ps_dme_dkw": "PS-DME (DKW)",
        "ps_dme_bj": "PS-DME (BJ)",
    }

    # Pessimistic (upper)
    plt.figure(figsize=(6.2, 4.8))
    for mn in method_names:
        plt.errorbar(
            p_grid,
            curves_upper[mn],
            yerr=curves_upper_se[mn],
            label=pretty[mn],
        )
    plt.xlabel(r"Target probability $1-\gamma$")
    plt.ylabel("Best guaranteed error")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "best_upper_quantile_bounds.pdf"))
    plt.close()

    # Optimistic (lower)
    plt.figure(figsize=(6.2, 4.8))
    for mn in method_names:
        plt.errorbar(
            p_grid,
            curves_lower[mn],
            yerr=curves_lower_se[mn],
            label=pretty[mn],
        )
    plt.xlabel(r"Target probability $1-\gamma$")
    plt.ylabel("Best optimistic bound on error")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "best_lower_quantile_bounds.pdf"))
    plt.close()

    summaries = {
        "setting": "synthetic_ridge_squared_error",
        "lower_is_better": True,
        "d": int(args.d),
        "sigma": float(args.sigma),
        "n_train": int(args.n_train),
        "n_eval": int(args.n_eval),
        "K": int(args.K),
        "M": int(args.M),
        "delta": float(args.delta),
        "replications": int(args.replications),
        "p_grid_points": int(args.p_grid),
        "p_grid_includes_1": True,
        "selection_common_across_methods": True,
        "methods_compared": ["PS-DME (DKW)", "PS-DME (BJ)"],
        "bj_mc_reps": int(args.bj_mc_reps),
        "bj_mc_seed": int(args.bj_mc_seed),
        "alpha_ps_dme": float(alpha_ps),
        "c_bj_ps_dme": float(c_bj_ps),
        "notes": [
            "Both methods use the same common full-data selection set.",
            "PS-DME (DKW) uses the current closed-form post-selection width.",
            "PS-DME (BJ) uses Monte Carlo approximation of the Berk--Jones critical value under Uniform[0,1].",
            "BJ quantile bounds are obtained by inverting the pointwise KL-feasible CDF band on the empirical step grid.",
        ],
    }
    with open(os.path.join(args.out_dir, "selection_summaries.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    print("[ok] wrote:")
    print("  ", os.path.join(args.out_dir, "best_lower_quantile_bounds.pdf"))
    print("  ", os.path.join(args.out_dir, "best_upper_quantile_bounds.pdf"))
    print("  ", os.path.join(args.out_dir, "selection_summaries.json"))
    print(f"[info] alpha_ps_dme = {alpha_ps:.8e}")
    print(f"[info] c_bj_ps_dme = {c_bj_ps:.8e}")


if __name__ == "__main__":
    main()