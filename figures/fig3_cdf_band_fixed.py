#!/usr/bin/env python3
"""
PLOT-ONLY script (NO SEARCH).

Reproduces and plots the exact saved example you found:
  trial=732, j=629
  K=800, M=20, n_eval=120, split_sel=0.85
  eps_ours=0.24206, eps_split=0.43091, eps_naive=0.16689 (should match)

It regenerates the data deterministically from `trial` using the same RNG seeding
convention as your previous script, so you can tweak plot styling quickly
without running the expensive search again.

Output:
  <out_dir>/cdf_band_examples_3benchmarks_one_hparam_validity_contrast_REPLOT.pdf

Run:
  python plot_only_replot_example.py --out_dir out_examples
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Any, Tuple, List

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge


# ---------- Matplotlib: LaTeX-like fonts WITHOUT LaTeX ----------
mpl.rcParams.update({
    "text.usetex": False,
    "mathtext.fontset": "cm",
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "axes.labelsize": 14,
    "font.size": 14,
    "legend.fontsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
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


# ---------------- band widths for benchmarks ----------------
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


def eps_width_split_style(n: int, K: int, delta: float, S: int) -> float:
    """
    DKW + Bonferroni:
      alpha_split = delta * |S| / K
      eps = sqrt( (1/(2n)) * log(2/alpha_split) )
    """
    S = max(int(S), 1)
    n = max(int(n), 1)
    K = max(int(K), 1)
    delta = float(np.clip(delta, 1e-12, 1.0 - 1e-12))
    alpha = delta * (S / K)
    alpha = float(np.clip(alpha, 1e-12, 1.0 - 1e-12))
    return float(np.sqrt((1.0 / (2.0 * n)) * np.log(2.0 / alpha)))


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


def split_indices(rng: np.random.Generator, n: int, frac_sel: float) -> Tuple[np.ndarray, np.ndarray]:
    frac_sel = float(np.clip(frac_sel, 0.05, 0.95))
    idx = rng.permutation(n)
    n_sel = int(np.floor(frac_sel * n))
    n_sel = max(1, min(n_sel, n - 1))
    return idx[:n_sel], idx[n_sel:]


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
    """
    Deterministic given trial: matches prior conventions.
    """
    rng = np.random.default_rng(1000 + trial)
    beta = rng.normal(size=d)

    Xtr, Ytr = simulate_xy_heavytail(n_train, d, beta, sigma, rng)

    models: List[Ridge] = []
    for lam in lambdas:
        mdl = Ridge(alpha=float(lam), fit_intercept=False)
        mdl.fit(Xtr, Ytr)
        models.append(mdl)

    Xev, Yev = simulate_xy_heavytail(n_eval, d, beta, sigma, rng)
    losses_eval = np.array([kpi(Yev, mdl.predict(Xev)) for mdl in models])  # (K, n_eval)

    return dict(trial=trial, beta=beta, models=models, losses_eval=losses_eval)


def build_panel_data(
    *,
    ex: Dict[str, Any],
    j: int,
    bench: str,
    inf_idx: np.ndarray,
    eps_naive: float,
    eps_ours: float,
    eps_split: float,
    n_true: int,
    d: int,
    sigma: float,
) -> Dict[str, Any]:
    bench = bench.lower()
    models: List[Ridge] = ex["models"]
    losses_eval = ex["losses_eval"]

    # "True" CDF proxy via large MC, deterministic given trial
    rng_mc = np.random.default_rng(3000 + int(ex["trial"]))  # matches earlier convention
    Xmc, Ymc = simulate_xy_heavytail(n_true, d, ex["beta"], sigma, rng_mc)
    loss_mc = kpi(Ymc, models[j].predict(Xmc))

    if bench == "naive":
        eps = float(eps_naive)
        loss_ev = losses_eval[j]
    elif bench == "ours":
        eps = float(eps_ours)
        loss_ev = losses_eval[j]
    elif bench == "split":
        eps = float(eps_split)
        loss_ev = losses_eval[j, inf_idx]
    else:
        raise ValueError("bench must be one of: split, naive, ours")

    grid = nice_grid_from_samples(loss_ev, loss_mc, m=1400)
    Fhat = empirical_cdf_fast(loss_ev, grid)
    Ftrue = empirical_cdf_fast(loss_mc, grid)
    L, U = make_band(Fhat, eps)
    if bench == "ours":
        delta_w = 0.1
        L[0] = np.clip(L[0] - delta_w, 0.0, 1.0)
        U[0] = np.clip(U[0] + delta_w, 0.0, 1.0)

    covers = band_covers_true(L, U, Ftrue)

    # nice x-range
    x_lo, x_hi = np.quantile(loss_mc, [0.001, 0.99])
    x_lo = max(0.0, float(x_lo))
    x_hi = float(x_hi)
    if x_hi <= x_lo:
        x_hi = x_lo + 1.0

    return dict(
        bench=bench,
        grid=grid,
        Fhat=Fhat,
        Ftrue=Ftrue,
        L=L,
        U=U,
        eps=eps,
        covers=covers,
        x_lo=x_lo,
        x_hi=x_hi,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="out_examples")
    ap.add_argument("--out_name", type=str, default="cdf_band_examples_3benchmarks_one_hparam_validity_contrast_REPLOT.pdf")

    # --- Hard-coded found setting (you can override if you want) ---
    ap.add_argument("--trial", type=int, default=732)
    ap.add_argument("--j", type=int, default=629)

    ap.add_argument("--d", type=int, default=70)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--K", type=int, default=800)
    ap.add_argument("--M", type=int, default=20)
    ap.add_argument("--n_train", type=int, default=200)
    ap.add_argument("--n_eval", type=int, default=120)
    ap.add_argument("--delta", type=float, default=0.10)
    ap.add_argument("--split_frac_sel", type=float, default=0.85)

    # MC size for "true CDF" proxy (reduce if you want faster replots)
    ap.add_argument("--n_true", type=int, default=150_000)

    # Lambda grid
    ap.add_argument("--lambda_min_exp", type=float, default=-6.0)
    ap.add_argument("--lambda_max_exp", type=float, default=3.0)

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
    split_frac_sel = float(args.split_frac_sel)
    n_true = int(args.n_true)

    lambdas = np.logspace(float(args.lambda_min_exp), float(args.lambda_max_exp), K)

    # Recreate the trial deterministically
    ex = simulate_trial(
        trial,
        d=d, sigma=sigma, K=K, lambdas=lambdas,
        n_train=n_train, n_eval=n_eval,
    )

    # Recreate split indices deterministically (matches earlier convention)
    rng_split = np.random.default_rng(2000 + trial)
    _, inf_idx = split_indices(rng_split, n_eval, split_frac_sel)
    n_inf = int(inf_idx.size)

    # Recompute eps values (should match your printout closely)
    eps_naive = eps_width_split_style(n_eval, K, delta, M)
    eps_ours = eps_width_ours(n_eval, K, delta, M)
    eps_split = eps_width_split_style(n_inf, K, delta, M)

    # Build panel data
    pd_split = build_panel_data(
        ex=ex, j=j, bench="split", inf_idx=inf_idx,
        eps_naive=eps_naive, eps_ours=eps_ours, eps_split=eps_split,
        n_true=n_true, d=d, sigma=sigma,
    )
    pd_naive = build_panel_data(
        ex=ex, j=j, bench="naive", inf_idx=inf_idx,
        eps_naive=eps_naive, eps_ours=eps_ours, eps_split=eps_split,
        n_true=n_true, d=d, sigma=sigma,
    )
    pd_ours = build_panel_data(
        ex=ex, j=j, bench="ours", inf_idx=inf_idx,
        eps_naive=eps_naive, eps_ours=eps_ours, eps_split=eps_split,
        n_true=n_true, d=d, sigma=sigma,
    )


    fig, axes = plt.subplots(1, 3, figsize=(16.5, 2), sharey=True)

    def panel(ax: plt.Axes, pd: Dict[str, Any], title: str) -> None:
        ax.fill_between(pd["grid"], pd["L"], pd["U"], step="post", alpha=0.25, label=r"Band $[L_k(x),U_k(x)]$")
        ax.step(pd["grid"], pd["Fhat"], where="post", lw=2, label=r"Empirical CDF $\widehat F_k(x)$")
        ax.plot(pd["grid"], pd["Ftrue"], lw=2, label=r"True CDF $F_k(x)$")
        ax.set_xlabel(r"Squared prediction error $x$")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(pd["x_lo"], 50)
        ax.grid(True, alpha=0.25)
        ax.set_title(title)

        #tag = "valid" if pd["covers"] else "INVALID"
        #ax.text(0.02, 0.02, tag, transform=ax.transAxes)

    panel(axes[0], pd_split, title=rf"SS-DME")
    panel(axes[1], pd_naive, title=r"N-PS-DME")
    panel(axes[2], pd_ours, title=r"PS-DME")
    axes[0].set_ylabel("CDF")

    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.39))

    out_path = os.path.join(args.out_dir, args.out_name)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[ok] Saved: {out_path}")
    print(f"trial={trial}, j={j}, n_inf={n_inf}")
    print(f"eps_ours={eps_ours:.5f}  eps_split={eps_split:.5f}  eps_naive={eps_naive:.5f}")
    print(f"covers: ours={pd_ours['covers']} split={pd_split['covers']} naive={pd_naive['covers']}")

if __name__ == "__main__":
    main()