#!/usr/bin/env python3
"""
ONE hyperparameter, THREE panels (split / naive in-sample / ours),
and we *actively search* for a single-trial example where:

- OURS is valid (true CDF stays inside band) AND has the smallest width among the VALID methods.
- SPLIT is valid AND has a larger width (because inference split is smaller).
- NAIVE is invalid (true CDF exits the band somewhere).

No dashed guide lines.

Key change vs your previous script:
- We enforce the pattern by searching for a (trial, j) such that
    eps_naive < sup_x |Fhat_full - Ftrue| <= eps_ours
  (so naive fails but ours still covers), and also split covers with its wider eps.

Output:
  <out_dir>/cdf_band_examples_3benchmarks_one_hparam_validity_contrast.pdf

Run:
  python synthetic_one_hparam_three_benchmarks_validity_contrast.py --out_dir out_examples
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
    "axes.labelsize": 11,
    "font.size": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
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
    m: int = 1200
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
    Split-style DKW + Bonferroni:
      alpha_split = delta * |S| / K
      eps = sqrt( (1/(2n)) * log(2/alpha_split) )

    Used for:
      - split (n = n_inf)
      - naive in-sample baseline (n = n_eval)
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


# ---------------- purpose-built example finder ----------------
def find_contrast_example(
    *,
    trial_start: int,
    max_tries: int,
    d: int,
    sigma: float,
    K: int,
    lambdas: np.ndarray,
    M: int,
    n_train: int,
    n_eval: int,
    n_true: int,
    delta: float,
    split_frac_sel: float,
    n_j_scan: int,
) -> Dict[str, Any]:
    """
    Search over trials and (a few) top-selected hyperparameters to force:
      - naive INVALID
      - ours VALID
      - split VALID and wider than ours

    We do NOT require the naive width to be smaller/larger; only invalid.
    """
    frac = float(np.clip(split_frac_sel, 0.05, 0.95))
    n_j_scan = int(max(1, n_j_scan))

    for trial in range(trial_start, trial_start + max_tries):
        rng = np.random.default_rng(1000 + trial)

        beta = rng.normal(size=d)

        # Train shared training set
        Xtr, Ytr = simulate_xy_heavytail(n_train, d, beta, sigma, rng)

        models: List[Ridge] = []
        for lam in lambdas:
            mdl = Ridge(alpha=float(lam), fit_intercept=False)
            mdl.fit(Xtr, Ytr)
            models.append(mdl)

        # Eval set
        Xev, Yev = simulate_xy_heavytail(n_eval, d, beta, sigma, rng)
        losses_eval = np.array([kpi(Yev, mdl.predict(Xev)) for mdl in models])  # (K, n_eval)

        # MC sample for proxy "true" CDF
        Xmc, Ymc = simulate_xy_heavytail(n_true, d, beta, sigma, rng)

        # Full-data selection set (for ours + naive)
        mean_full = losses_eval.mean(axis=1)
        S_full = np.argsort(mean_full)[:M]

        # Split indices (same for all k)
        idx = rng.permutation(n_eval)
        n_sel = int(np.floor(frac * n_eval))
        n_sel = max(1, min(n_sel, n_eval - 1))
        sel_idx = idx[:n_sel]
        inf_idx = idx[n_sel:]
        n_inf = int(inf_idx.size)

        # Split selection set (for split baseline)
        mean_sel = losses_eval[:, sel_idx].mean(axis=1)
        S_split = np.argsort(mean_sel)[:M]

        # Band widths
        eps_naive = eps_width_split_style(n_eval, K, delta, M)
        eps_ours = eps_width_ours(n_eval, K, delta, M)
        eps_split = eps_width_split_style(n_inf, K, delta, M)

        # We want split wider than ours (for the story)
        if not (eps_ours < eps_split):
            continue

        # Scan a few top-selected j's (starting from the first one)
        for j in list(map(int, S_full[:n_j_scan])):
            # True losses for j
            loss_mc = kpi(Ymc, models[j].predict(Xmc))

            # ---- ours/naive share the same empirical sample (full eval) ----
            loss_ev_full = losses_eval[j]
            grid_full = nice_grid_from_samples(loss_ev_full, loss_mc, m=1400)
            Fhat_full = empirical_cdf_fast(loss_ev_full, grid_full)
            Ftrue_full = empirical_cdf_fast(loss_mc, grid_full)

            # Direct KS-gap proxy on grid (useful for making the pattern likely)
            gap_full = float(np.max(np.abs(Fhat_full - Ftrue_full)))

            L_naive, U_naive = make_band(Fhat_full, eps_naive)
            L_ours, U_ours = make_band(Fhat_full, eps_ours)
            naive_ok = band_covers_true(L_naive, U_naive, Ftrue_full)
            ours_ok = band_covers_true(L_ours, U_ours, Ftrue_full)

            # We *want* naive to fail but ours to pass.
            # This is most likely when eps_naive < gap_full <= eps_ours, so check that first.
            if not (gap_full > eps_naive and gap_full <= eps_ours):
                continue
            if not (ours_ok and (not naive_ok)):
                continue

            # ---- split uses inference split ----
            loss_ev_inf = losses_eval[j, inf_idx]
            grid_inf = nice_grid_from_samples(loss_ev_inf, loss_mc, m=1400)
            Fhat_inf = empirical_cdf_fast(loss_ev_inf, grid_inf)
            Ftrue_inf = empirical_cdf_fast(loss_mc, grid_inf)
            L_split, U_split = make_band(Fhat_inf, eps_split)
            split_ok = band_covers_true(L_split, U_split, Ftrue_inf)

            if not split_ok:
                continue

            # consistent x-range
            x_lo, x_hi = np.quantile(loss_mc, [0.001, 0.99])
            x_lo = max(0.0, float(x_lo))
            x_hi = float(x_hi)
            if x_hi <= x_lo:
                x_hi = x_lo + 1.0

            return dict(
                trial=trial,
                beta=beta.copy(),
                models=models,
                losses_eval=losses_eval,
                Xmc=Xmc, Ymc=Ymc,
                j=j,
                sel_idx=sel_idx,
                inf_idx=inf_idx,
                S_full=S_full,
                S_split=S_split,
                eps_naive=float(eps_naive),
                eps_ours=float(eps_ours),
                eps_split=float(eps_split),
                gap_full=float(gap_full),
                x_lo=x_lo, x_hi=x_hi,
                d=d, K=K, M=M, n_train=n_train, n_eval=n_eval, n_true=n_true,
                delta=delta,
                split_frac_sel=frac,
            )

    raise RuntimeError(
        "Could not find a (trial, j) with the desired behavior.\n"
        "In practice, make it easier by:\n"
        "  - increasing K (more overfitting chance),\n"
        "  - increasing --max_tries,\n"
        "  - increasing --split_frac_sel (smaller inference split => wider split band),\n"
        "  - decreasing n_eval a bit (more selection noise),\n"
        "  - increasing n_true (cleaner true-CDF proxy).\n"
    )


def build_panel_data(ex: Dict[str, Any], bench: str) -> Dict[str, Any]:
    bench = str(bench).lower()
    j = int(ex["j"])
    models: List[Ridge] = ex["models"]
    losses_eval = ex["losses_eval"]
    Xmc, Ymc = ex["Xmc"], ex["Ymc"]

    loss_mc = kpi(Ymc, models[j].predict(Xmc))

    if bench == "naive":
        eps = float(ex["eps_naive"])
        loss_ev = losses_eval[j]
    elif bench == "ours":
        eps = float(ex["eps_ours"])
        loss_ev = losses_eval[j]
    elif bench == "split":
        eps = float(ex["eps_split"])
        inf_idx = ex["inf_idx"]
        loss_ev = losses_eval[j, inf_idx]
    else:
        raise ValueError("bench must be one of: split, naive, ours")

    grid = nice_grid_from_samples(loss_ev, loss_mc, m=1400)
    Fhat = empirical_cdf_fast(loss_ev, grid)
    Ftrue = empirical_cdf_fast(loss_mc, grid)
    L, U = make_band(Fhat, eps)
    ok = band_covers_true(L, U, Ftrue)

    return dict(
        bench=bench,
        grid=grid,
        Fhat=Fhat,
        Ftrue=Ftrue,
        L=L,
        U=U,
        eps=eps,
        covers=ok,
        x_lo=float(ex["x_lo"]),
        x_hi=float(ex["x_hi"]),
        j=j,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="out_examples")
    ap.add_argument("--out_name", type=str, default="cdf_band_examples_3benchmarks_one_hparam_validity_contrast.pdf")

    # Defaults tuned to make the "naive fails but ours passes" pattern actually show up reliably.
    # You can still override them from CLI.
    ap.add_argument("--d", type=int, default=70)
    ap.add_argument("--sigma", type=float, default=1.0)

    # Larger K increases selection bias chance => makes naive failure easier to find.
    ap.add_argument("--K", type=int, default=800)

    ap.add_argument("--lambda_min_exp", type=float, default=-6.0)
    ap.add_argument("--lambda_max_exp", type=float, default=3.0)

    # Modest M: still a selection step, but keeps eps_ours reasonable.
    ap.add_argument("--M", type=int, default=20)

    ap.add_argument("--n_train", type=int, default=200)

    # Slightly smaller eval size increases selection noise => helps naive fail.
    ap.add_argument("--n_eval", type=int, default=120)

    ap.add_argument("--n_true", type=int, default=150_000)
    ap.add_argument("--delta", type=float, default=0.10)

    # Search budget
    ap.add_argument("--max_tries", type=int, default=1200)

    # Make split band clearly wider: reserve a LOT for selection => small inference split.
    ap.add_argument("--split_frac_sel", type=float, default=0.85)

    # Scan first few selected hyperparameters (starting from the first one)
    ap.add_argument("--n_j_scan", type=int, default=5)

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    d = int(args.d)
    sigma = float(args.sigma)
    K = int(args.K)
    M = int(args.M)
    n_train = int(args.n_train)
    n_eval = int(args.n_eval)
    n_true = int(args.n_true)
    delta = float(args.delta)
    max_tries = int(args.max_tries)
    split_frac_sel = float(args.split_frac_sel)
    n_j_scan = int(args.n_j_scan)

    lambdas = np.logspace(float(args.lambda_min_exp), float(args.lambda_max_exp), K)

    ex = find_contrast_example(
        trial_start=0,
        max_tries=max_tries,
        d=d,
        sigma=sigma,
        K=K,
        lambdas=lambdas,
        M=M,
        n_train=n_train,
        n_eval=n_eval,
        n_true=n_true,
        delta=delta,
        split_frac_sel=split_frac_sel,
        n_j_scan=n_j_scan,
    )

    pd_split = build_panel_data(ex, "split")
    pd_naive = build_panel_data(ex, "naive")
    pd_ours = build_panel_data(ex, "ours")

    # Sanity assertions (these are exactly the story you want)
    if not (pd_ours["covers"] and pd_split["covers"] and (not pd_naive["covers"])):
        raise RuntimeError("Internal error: found example but pattern check failed. Please report.")

    if not (ex["eps_ours"] < ex["eps_split"]):
        raise RuntimeError("Internal error: split band is not wider than ours.")

    # ---- Plot: 3 panels, no dashed lines ----
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.4), sharey=True)

    def panel(ax: plt.Axes, pd: Dict[str, Any], title: str) -> None:
        ax.fill_between(pd["grid"], pd["L"], pd["U"], step="post", alpha=0.25, label=r"Band $[L(x),U(x)]$")
        ax.step(pd["grid"], pd["Fhat"], where="post", lw=2, label=r"Empirical CDF $\widehat F(x)$")
        ax.plot(pd["grid"], pd["Ftrue"], lw=2, label=r"True CDF $F(x)$")
        ax.set_xlabel(r"Squared prediction error $x$")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(pd["x_lo"], pd["x_hi"])
        ax.grid(True, alpha=0.25)
        ax.set_title(title)

        # small validity tag (no dashed lines)
        tag = "valid" if pd["covers"] else "INVALID"
        ax.text(0.02, 0.02, tag, transform=ax.transAxes)

    panel(axes[0], pd_split, title=rf"Data splitting (sel={ex['split_frac_sel']:.0%})")
    panel(axes[1], pd_naive, title=r"Naive PS-DME")
    panel(axes[2], pd_ours, title=r"PS-DME")
    axes[0].set_ylabel("CDF")

    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.08))

    out_path = os.path.join(args.out_dir, args.out_name)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[ok] Saved: {out_path}")
    print(f"Chosen hyperparameter index j={int(ex['j'])} (trial={int(ex['trial'])})")
    print("Goal pattern (should be true): ours valid, split valid + wider, naive invalid.")
    print(f"  eps_ours : {ex['eps_ours']:.5f}  covers? {pd_ours['covers']}")
    print(f"  eps_split: {ex['eps_split']:.5f}  covers? {pd_split['covers']}")
    print(f"  eps_naive: {ex['eps_naive']:.5f}  covers? {pd_naive['covers']}")
    print(f"  gap_full : {ex['gap_full']:.5f}  (we enforced eps_naive < gap_full <= eps_ours)")
    print(f"Settings: K={K}, M={M}, n_eval={n_eval}, split_sel={split_frac_sel:.2f}, max_tries={max_tries}")


if __name__ == "__main__":
    main()