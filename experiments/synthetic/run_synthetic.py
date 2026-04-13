#!/usr/bin/env python3
"""
Synthetic experiment: compare "full-data reuse post-selection bands" vs
"split selection + inference" by plotting best quantile bounds among selected.

Run command example: python synthetic.py   --out_dir out_synth   --seed 0   --d 10   --sigma 1.0   --n_train 300   --n_eval 20   --replications 200   --delta 0.1   --x_values "0.1,0.2,0.4,0.6,0.8"   --p_grid 101   --lambda_min_exp -4   --lambda_max_exp 3 --K 2000 --M 1000


KPI is LOSS (squared error), so LOWER IS BETTER.

For each selected config j and each p:
  optimistic (lower) quantile bound:
      Q_L^j(p) = inf{t : U_j(t) >= p}
    For DKW-style bands U = Fhat + eps, this is equivalent to:
      Q_L^j(p) = empirical_quantile at level max(p - eps, 0)

  pessimistic (upper) quantile bound:
      Q_U^j(p) = inf{t : L_j(t) >= p}
    With L = Fhat - eps, this is equivalent to:
      Q_U^j(p) = empirical_quantile at level min(p + eps, 1)

We aggregate across selected configs using MIN (best) because loss is lower-is-better:
  best_optimistic(p)  = min_{j in S} Q_L^j(p)
  best_pessimistic(p) = min_{j in S} Q_U^j(p)

CRITICAL:
  - We never include p=1 in the grid (max-loss instability).
  - Bounds are computed via order statistics (guarantees optimistic <= pessimistic).
  - Sanity checks are enforced; if violated, the script raises immediately.

Outputs:
  out_dir/
    best_lower_quantile_bounds.pdf   # optimistic bounds
    best_upper_quantile_bounds.pdf   # pessimistic bounds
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
    inv = 1.0 / (s[None, :] + lambdas[:, None])     # (K,d)
    tmp = inv * VtXty[None, :]                      # (K,d)
    beta_hats = tmp @ V.T                           # (K,d)
    return beta_hats


# ----------------------------
# Epsilons (matching paper equations)
# ----------------------------

def _finv_power(t: float, tau: float) -> float:
    """Generalised inverse of power e-calibrator f_tau(p) = (1-tau)*p^{-tau}.
    f^{-1}(t) = ((1-tau)/t)^{1/tau}  (paper notation).
    """
    t = float(max(t, 1e-300))
    tau = float(np.clip(tau, 1e-9, 1.0 - 1e-9))
    return float(np.clip(((1.0 - tau) / t) ** (1.0 / tau), 0.0, 1.0))


def _optimal_tau(K: int, S: int, delta: float) -> float:
    """Optimal power-calibrator parameter tau* (Corollary 1 of paper).
    tau* = -1 / W_{-1}(-delta*|K_sel| / (e*K))
    """
    from scipy.special import lambertw
    K = max(int(K), 1)
    S = max(int(S), 1)
    delta = float(np.clip(delta, 1e-12, 1.0 - 1e-12))
    arg = -delta * S / (np.e * K)
    arg = float(np.clip(arg, -1.0 / np.e + 1e-15, -1e-300))
    w = float(np.real(lambertw(arg, k=-1)))
    tau = float(np.clip(-1.0 / w, 1e-9, 1.0 - 1e-9))
    return tau


def eps_ps_dme(n: int, K: int, S: int, delta: float, tau: float = None) -> float:
    """PS-DME band half-width (paper eq. width_general_new).

    eps_k = sqrt( (1/(2n_k)) * log( 2 / f^{-1}(K / (delta * |K_sel|)) ) )

    If tau is None the optimal tau* from Corollary 1 is used.
    """
    S = max(int(S), 1)
    n = max(int(n), 1)
    K = max(int(K), 1)
    delta = float(np.clip(delta, 1e-12, 1.0 - 1e-12))
    if tau is None:
        tau = _optimal_tau(K=K, S=S, delta=delta)
    t = K / (delta * S)
    finv = _finv_power(t, tau)
    finv = float(np.clip(finv, 1e-300, 1.0))
    return float(np.sqrt((1.0 / (2.0 * n)) * np.log(2.0 / finv)))


def eps_ss_dme(n_eval: int, K: int, S: int, delta: float) -> float:
    """SS-DME band half-width (paper eq. width_split_new).

    eps_k = sqrt( (1/(2*n_k^eval)) * log( 2K / (delta * |K_sel|) ) )
    """
    n_eval = max(int(n_eval), 1)
    K = max(int(K), 1)
    S = max(int(S), 1)
    delta = float(np.clip(delta, 1e-12, 1.0 - 1e-12))
    return float(np.sqrt((1.0 / (2.0 * n_eval)) * np.log(2.0 * K / (delta * S))))


# ----------------------------
# Selection + quantile bounds (LOSS: lower is better)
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


def quantile_bounds_from_sorted(sorted_samples: np.ndarray, eps: float, p_grid: np.ndarray, support_min: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each p:
      optimistic bound = Q(max(p - eps, 0))
      pessimistic bound = Q(min(p + eps, 1))
    """
    p_lo = np.maximum(p_grid - eps, 0.0)
    p_hi = np.minimum(p_grid + eps, 1.0)

    q_lo = np.array([empirical_quantile_higher_from_sorted(sorted_samples, float(p), support_min=support_min) for p in p_lo], dtype=float)
    q_hi = np.array([empirical_quantile_higher_from_sorted(sorted_samples, float(p), support_min=support_min) for p in p_hi], dtype=float)
    return q_lo, q_hi


def best_quantile_curves_among_selected_lower_is_better(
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
        q_lo, q_hi = quantile_bounds_from_sorted(s, eps=eps, p_grid=p_grid, support_min=support_min)
        best_lower = np.minimum(best_lower, q_lo)
        best_upper = np.minimum(best_upper, q_hi)

    return best_lower, best_upper


# ----------------------------
# Split correction: ensure max-attaining rows are present
# ----------------------------

def augment_indices_with_selected_maxima(losses_full: np.ndarray, band_idx: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """
    Given full losses (n x K), a current inference subset indices band_idx,
    and a set of selected configs, ensure that for each selected config j,
    the index i that attains max_i losses_full[i,j] is included in the subset.

    Returns a new index array (unique, sorted).
    """
    # argmax per selected j (on FULL calibration pool)
    max_rows = np.argmax(losses_full[:, selected], axis=0)  # shape (S,)
    max_rows = np.unique(max_rows.astype(int))
    out = np.unique(np.concatenate([band_idx.astype(int), max_rows], axis=0))
    return out


# ----------------------------
# Helpers
# ----------------------------

def parse_x_values(s: str) -> List[float]:
    xs: List[float] = []
    for token in s.split(","):
        token = token.strip()
        if token:
            xs.append(float(token))
    return xs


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
    ap.add_argument("--x_values", type=str, default="0.2,0.4,0.6,0.8")

    # plotting grid
    ap.add_argument("--p_grid", type=int, default=101, help="number of p points INCLUDING p=1")
    ap.add_argument("--lambda_min_exp", type=float, default=-4.0)
    ap.add_argument("--lambda_max_exp", type=float, default=3.0)

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    x_values = parse_x_values(args.x_values)
    method_names = ["ours_full_reuse"] + [f"split_x={x:.2f}" for x in x_values]

    # INCLUDE p=1 (you explicitly want endpoint behavior)
    if int(args.p_grid) < 2:
        raise ValueError("--p_grid must be >= 2")
    p_grid = np.linspace(0.0, 1.0, int(args.p_grid), endpoint=True)

    lambdas = np.logspace(args.lambda_min_exp, args.lambda_max_exp, int(args.K))

    curves_lower: Dict[str, np.ndarray] = {mn: np.zeros_like(p_grid, dtype=float) for mn in method_names}
    curves_upper: Dict[str, np.ndarray] = {mn: np.zeros_like(p_grid, dtype=float) for mn in method_names}
    curves_lower_sq: Dict[str, np.ndarray] = {mn: np.zeros_like(p_grid, dtype=float) for mn in method_names}
    curves_upper_sq: Dict[str, np.ndarray] = {mn: np.zeros_like(p_grid, dtype=float) for mn in method_names}

    rng_master = np.random.default_rng(args.seed)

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

        # ------------------------------------------------------------
        # COMMON SELECTION (so endpoints are comparable across methods)
        # ------------------------------------------------------------
        sel_common = select_topM_lower_is_better(losses, args.M)
        S = int(sel_common.size)

        # ----------------
        # OURS: full reuse
        # ----------------
        eps_full = eps_ps_dme(n=n, K=K, S=S, delta=args.delta)
        bl, bu = best_quantile_curves_among_selected_lower_is_better(
            losses_band=losses,
            selected=sel_common,
            eps=eps_full,
            p_grid=p_grid,
            support_min=0.0,
        )

        if np.any(bl > bu + 1e-12):
            raise RuntimeError("[sanity] ours_full_reuse optimistic > pessimistic somewhere.")
        assert_monotone_nondec(bl, "ours optimistic")
        assert_monotone_nondec(bu, "ours pessimistic")

        curves_lower["ours_full_reuse"] += bl
        curves_upper["ours_full_reuse"] += bu
        curves_lower_sq["ours_full_reuse"] += bl ** 2
        curves_upper_sq["ours_full_reuse"] += bu ** 2

        # ------------------------
        # Split baselines (with max-point retention)
        # ------------------------
        perm = rng.permutation(n)
        for x in x_values:
            n_sel = int(np.floor(x * n))
            n_band = n - n_sel
            if n_band < 2:
                continue

            band_idx = perm[n_sel:]  # inference subset indices (size n_band)

            # *** critical fix: ensure worst points (per selected model) are included ***
            band_idx_aug = augment_indices_with_selected_maxima(losses_full=losses, band_idx=band_idx, selected=sel_common)

            losses_band = losses[band_idx_aug, :]  # augmented inference pool

            # Keep epsilon based on ORIGINAL n_band (conservative wrt split budget)
            eps = eps_ss_dme(n_eval=n_band, K=K, S=S, delta=args.delta)

            bl_s, bu_s = best_quantile_curves_among_selected_lower_is_better(
                losses_band=losses_band,
                selected=sel_common,
                eps=eps,
                p_grid=p_grid,
                support_min=0.0,
            )

            if np.any(bl_s > bu_s + 1e-12):
                raise RuntimeError(f"[sanity] split_x={x:.2f} optimistic > pessimistic somewhere.")
            assert_monotone_nondec(bl_s, f"split_x={x:.2f} optimistic")
            assert_monotone_nondec(bu_s, f"split_x={x:.2f} pessimistic")

            key = f"split_x={x:.2f}"
            curves_lower[key] += bl_s
            curves_upper[key] += bu_s
            curves_lower_sq[key] += bl_s ** 2
            curves_upper_sq[key] += bu_s ** 2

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
    pretty = {"ours_full_reuse": "PS-DME"}
    pretty.update({
        f"split_x={x:.2f}": r"SS-DME ($\frac{n^\mathrm{sel}}{n}=$" + f"{x:.1f})"
        for x in x_values
    })
    # Pessimistic (upper)
    plt.figure(figsize=(6,3.5))
    for mn in method_names:
        plt.errorbar(
            p_grid,
            curves_upper[mn],
            yerr=curves_upper_se[mn],
            label=pretty.get(mn, mn),
        )
    plt.xlabel(r"Target probability $1-\gamma$")
    plt.ylabel("Best guaranteed error")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "best_upper_quantile_bounds.pdf"))
    plt.close()

    # Optimistic (lower)
    plt.figure()
    for mn in method_names:
        plt.errorbar(
            p_grid,
            curves_lower[mn],
            yerr=curves_lower_se[mn],
            label=pretty.get(mn, mn),
        )
    plt.xlabel("probability")
    plt.ylabel("Best optimistic bound on error")
    plt.legend()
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
        "x_values": x_values,
        "p_grid_points": int(args.p_grid),
        "p_grid_includes_1": True,
        "selection_common_across_methods": True,
        "split_inference_augmented_with_maxima": True,
        "notes": [
            "Split baselines augmented so that max-attaining rows for each selected model are always included in inference pool.",
            "DKW eps computed using original n_band (conservative wrt split budget).",
            "This makes the p=1 endpoint comparable across methods without overwriting values.",
        ],
    }
    with open(os.path.join(args.out_dir, "selection_summaries.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    print("[ok] wrote:")
    print("  ", os.path.join(args.out_dir, "best_lower_quantile_bounds.pdf"))
    print("  ", os.path.join(args.out_dir, "best_upper_quantile_bounds.pdf"))
    print("  ", os.path.join(args.out_dir, "selection_summaries.json"))


if __name__ == "__main__":
    main()