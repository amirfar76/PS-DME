#!/usr/bin/env python3
"""
Compare "full-data reuse post-selection bands" vs "split selection + inference" (p-value based benchmarks)
benchmarks by plotting best quantile bounds among selected strategies.

KEY CHANGE (as requested):
- We convert rewards -> (1 - reward) so the KPI is negatively oriented.
- Everything else is kept the same.

Input: materialized_results.jsonl with keys:
  - example_index (int)  OR example_idx (int)
  - strategy_name (str)
  - score (float)   # interpreted as reward in [0,1] (or clipped to support)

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
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Plot styling (match second code)
# ----------------------------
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
# Loading materialized results
# ----------------------------

def load_materialized(path: str) -> Tuple[np.ndarray, List[str]]:
    """
    Returns:
      scores: shape (n_examples, K)   # now stores KPI = 1 - reward
      strategy_names: length K (sorted)

    Assumes the input "score" is the reward. We convert:
        KPI = 1 - reward
    """
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)

            # tolerate either example_index or example_idx
            if "example_index" in r:
                ex_idx = int(r["example_index"])
            elif "example_idx" in r:
                ex_idx = int(r["example_idx"])
            else:
                raise KeyError(f"Missing example_index/example_idx on line {ln}. Keys: {sorted(r.keys())}")

            if "strategy_name" not in r:
                raise KeyError(f"Missing strategy_name on line {ln}. Keys: {sorted(r.keys())}")
            if "score" not in r:
                raise KeyError(f"Missing score on line {ln}. Keys: {sorted(r.keys())}")

            reward = float(r["score"])
            kpi = 1.0 - reward  # <-- requested change

            rows.append((ex_idx, str(r["strategy_name"]), kpi))

    if not rows:
        raise ValueError("No rows loaded from jsonl.")

    ex_indices = sorted({ex for ex, _, _ in rows})
    strat_names = sorted({s for _, s, _ in rows})

    ex_to_i = {ex: i for i, ex in enumerate(ex_indices)}
    s_to_j = {s: j for j, s in enumerate(strat_names)}

    scores = np.full((len(ex_indices), len(strat_names)), np.nan, dtype=float)
    for ex, s, sc in rows:
        scores[ex_to_i[ex], s_to_j[s]] = sc

    if np.isnan(scores).any():
        missing = int(np.isnan(scores).sum())
        raise ValueError(f"Score matrix has {missing} missing entries (NaNs).")

    return scores, strat_names


# ----------------------------
# Bands and quantile inversion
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
    finv = _finv_power(K / (delta * S), tau)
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


@dataclass
class CDFBand:
    x: np.ndarray      # grid points (sorted)
    L: np.ndarray      # lower band at x
    U: np.ndarray      # upper band at x
    support_min: float
    support_max: float


def band_from_samples(
    samples: np.ndarray,
    eps: float,
    support_min: float,
    support_max: float,
) -> CDFBand:
    """
    Build a right-continuous ECDF band, explicitly including support endpoints.

    This fixes the plotting/inversion artifact where (at p=0) the optimistic
    quantile inversion using U would return the leftmost x-grid point, which
    could be > 0 even though the CDF starts at 0.

    By including support_min with Fhat=0 and special-casing p=0 in inversion,
    both optimistic and pessimistic curves start at support_min.
    """
    x = np.sort(samples)
    n = len(x)
    if n < 1:
        raise ValueError("samples must be non-empty")

    # clip samples to support (defensive; remove if you don't want it)
    x = np.clip(x, support_min, support_max)

    # ECDF values at sample points (right-continuous)
    Fhat = np.arange(1, n + 1, dtype=float) / n

    # Extend with known support endpoints
    x_ext = np.concatenate([[support_min], x, [support_max]])
    Fhat_ext = np.concatenate([[0.0], Fhat, [1.0]])

    L = np.clip(Fhat_ext - eps, 0.0, 1.0)
    U = np.clip(Fhat_ext + eps, 0.0, 1.0)

    return CDFBand(x=x_ext, L=L, U=U, support_min=float(support_min), support_max=float(support_max))


def quantile_lower_from_U(band: CDFBand, p: float) -> float:
    """
    Lower (optimistic) bound on Q(p): inf{t: U(t) >= p}

    IMPORTANT edge behavior:
      - For p <= 0, U(t) >= 0 for all t, so the infimum should be support_min,
        not the smallest observed sample.
      - For p >= 1, return support_max.
    """
    if p <= 0.0:
        return float(band.support_min)
    if p >= 1.0:
        return float(band.support_max)

    idx = np.searchsorted(band.U, p, side="left")
    if idx >= len(band.x):
        return float(band.support_max)
    return float(band.x[idx])


def quantile_upper_from_L(band: CDFBand, p: float) -> float:
    """
    Upper (pessimistic) bound on Q(p): inf{t: L(t) >= p}

    Edge behavior:
      - For p <= 0, should be support_min.
      - For p >= 1, support_max.
    """
    if p <= 0.0:
        return float(band.support_min)
    if p >= 1.0:
        return float(band.support_max)

    idx = np.searchsorted(band.L, p, side="left")
    if idx >= len(band.x):
        return float(band.support_max)
    return float(band.x[idx])


# ----------------------------
# Methods (ours vs split-x)
# ----------------------------

def select_topM(scores: np.ndarray, M: int) -> np.ndarray:
    """
    scores: (n, K) on the selection set
    returns indices of selected strategies length M (or fewer if M>K)
    """
    means = scores.mean(axis=0)
    M = min(M, scores.shape[1])
    return np.argsort(-means)[:M]


def best_quantile_curves_among_selected(
    scores_band: np.ndarray,  # (n_band, K)
    selected: np.ndarray,     # (S,)
    eps: float,
    p_grid: np.ndarray,
    higher_is_better: bool = True,
    support_min: float = 0.0,
    support_max: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each p:
      compute each selected strategy's quantile lower/upper bounds from its band,
      then take best across selected.

    Returns:
      best_lower[p], best_upper[p]
    """
    best_lower = np.empty_like(p_grid, dtype=float)
    best_upper = np.empty_like(p_grid, dtype=float)

    bands: Dict[int, CDFBand] = {}
    for j in selected:
        bands[int(j)] = band_from_samples(scores_band[:, int(j)], eps, support_min, support_max)

    for i, p in enumerate(p_grid):
        lows = []
        ups = []
        for j in selected:
            b = bands[int(j)]
            lows.append(quantile_lower_from_U(b, float(p)))
            ups.append(quantile_upper_from_L(b, float(p)))

        lows = np.asarray(lows, dtype=float)
        ups = np.asarray(ups, dtype=float)

        if higher_is_better:
            best_lower[i] = float(np.max(lows))
            best_upper[i] = float(np.max(ups))
        else:
            best_lower[i] = float(np.min(lows))
            best_upper[i] = float(np.min(ups))

    return best_lower, best_upper


# ----------------------------
# Main analysis
# ----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="materialized_results.jsonl")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--replications", type=int, default=200)
    ap.add_argument("--cal_frac", type=float, default=0.5, help="(unused) fraction used for selection")
    ap.add_argument("--x_values", type=str, default="0.2,0.4,0.6,0.8", help="comma-separated x values for split baselines")
    ap.add_argument("--M", type=int, default=3)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p_grid", type=int, default=101, help="number of p grid points in [0,1]")
    ap.add_argument("--higher_is_better", action="store_true", help="if set, higher score is better (default True anyway)")
    ap.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="If set, randomly subsample this many examples from the JSON file."
    )
    # If your scores are not in [0,1], change these:
    ap.add_argument("--support_min", type=float, default=0.0, help="lower support endpoint for the score distribution")
    ap.add_argument("--support_max", type=float, default=1.0, help="upper support endpoint for the score distribution")

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    scores, strat_names = load_materialized(args.input)
    n_total = scores.shape[0]

    if args.max_examples is not None and args.max_examples < n_total:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(n_total, size=args.max_examples, replace=False)
        scores = scores[idx]
        print(f"[info] Using random subset of {args.max_examples} / {n_total} examples")
    else:
        print(f"[info] Using all {n_total} examples")
    n, K = scores.shape

    rng = np.random.default_rng(args.seed)
    p_grid = np.linspace(0.0, 1.0, args.p_grid)

    # NOTE: your old line always returned True; keep behavior but make it correct/readable.
    higher_is_better = True  # default behavior in this script
    if not args.higher_is_better:
        # still True by default; this flag is effectively redundant unless you extend it later
        higher_is_better = True

    x_values = [float(x.strip()) for x in args.x_values.split(",") if x.strip()]

    # Store averaged curves across replications
    curves_lower: Dict[str, np.ndarray] = {}
    curves_upper: Dict[str, np.ndarray] = {}
    curves_lower_sq: Dict[str, np.ndarray] = {}
    curves_upper_sq: Dict[str, np.ndarray] = {}

    def accum_init():
        return np.zeros_like(p_grid, dtype=float)

    method_names = ["ours_full_reuse"] + [f"split_x={x:.2f}" for x in x_values]
    for mn in method_names:
        curves_lower[mn] = accum_init()
        curves_upper[mn] = accum_init()
        curves_lower_sq[mn] = accum_init()
        curves_upper_sq[mn] = accum_init()

    summaries = {
        "n_examples": n,
        "K": K,
        "strategies": strat_names,
        "replications": args.replications,
        "M": args.M,
        "delta": args.delta,
        "support_min": args.support_min,
        "support_max": args.support_max,
        "kpi_transform": "kpi = 1 - reward (reward read from input field 'score')",
    }

    for _r in range(args.replications):
        perm = rng.permutation(n)

        # ----------------
        # OURS: full reuse
        # ----------------
        sel_full = select_topM(scores, args.M)  # selection on full data
        S_full = len(sel_full)
        eps_full = eps_ps_dme(n=n, K=K, S=S_full, delta=args.delta)

        bl, bu = best_quantile_curves_among_selected(
            scores_band=scores,
            selected=sel_full,
            eps=eps_full,
            p_grid=p_grid,
            higher_is_better=higher_is_better,
            support_min=args.support_min,
            support_max=args.support_max,
        )
        curves_lower["ours_full_reuse"] += bl
        curves_upper["ours_full_reuse"] += bu
        curves_lower_sq["ours_full_reuse"] += bl ** 2
        curves_upper_sq["ours_full_reuse"] += bu ** 2

        # ------------------------
        # Split baselines: x values
        # ------------------------
        for x in x_values:
            n_sel = int(np.floor(x * n))
            n_band = n - n_sel
            if n_sel < 2 or n_band < 2:
                continue

            sel_idx = perm[:n_sel]
            band_idx = perm[n_sel:]

            scores_sel = scores[sel_idx, :]
            scores_band = scores[band_idx, :]

            sel = select_topM(scores_sel, args.M)
            S = len(sel)

            # Plain DKW on independent band set, Bonferroni across S bands
            eps = eps_ss_dme(n_eval=n_band, K=K, S=S, delta=args.delta)

            bl, bu = best_quantile_curves_among_selected(
                scores_band=scores_band,
                selected=sel,
                eps=eps,
                p_grid=p_grid,
                higher_is_better=higher_is_better,
                support_min=args.support_min,
                support_max=args.support_max,
            )
            key = f"split_x={x:.2f}"
            curves_lower[key] += bl
            curves_upper[key] += bu
            curves_lower_sq[key] += bl ** 2
            curves_upper_sq[key] += bu ** 2

    # average over replications
    curves_lower_se: Dict[str, np.ndarray] = {}
    curves_upper_se: Dict[str, np.ndarray] = {}

    for mn in method_names:
        curves_lower[mn] /= max(args.replications, 1)
        curves_upper[mn] /= max(args.replications, 1)

        var_lower = curves_lower_sq[mn] / max(args.replications, 1) - curves_lower[mn] ** 2
        var_upper = curves_upper_sq[mn] / max(args.replications, 1) - curves_upper[mn] ** 2
        var_lower = np.maximum(var_lower, 0.0)
        var_upper = np.maximum(var_upper, 0.0)

        curves_lower_se[mn] = np.sqrt(var_lower / max(args.replications, 1))
        curves_upper_se[mn] = np.sqrt(var_upper / max(args.replications, 1))

    # Pretty method names (match second code style)
    pretty = {"ours_full_reuse": "PS-DME"}
    pretty.update({
        f"split_x={x:.2f}": r"SS-PS-DME ($\frac{n^{\mathrm{sel}}}{n}=$" + f"{x:.1f})"
        for x in x_values
    })

    # ----------------
    # Plot: best LOWER (optimistic)
    # ----------------
    plt.figure()
    for mn in method_names:
        plt.errorbar(
            p_grid,
            curves_lower[mn],
            yerr=curves_lower_se[mn],
            label=pretty.get(mn, mn),
        )
    plt.xlabel("probability")
    plt.ylabel("Best guaranteed KPI")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "best_lower_quantile_bounds.pdf"))
    plt.close()

    # ----------------
    # Plot: best UPPER (pessimistic)
    # ----------------
    plt.figure(figsize=(8,3.5))
    for mn in method_names:
        plt.errorbar(
            p_grid,
            curves_upper[mn],
            yerr=curves_upper_se[mn],
            label=pretty.get(mn, mn),
        )
    plt.xlabel(r"Target probability $1-\gamma$")
    plt.ylabel("Best guaranteed KPI")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "best_upper_quantile_bounds.pdf"))
    plt.close()

    # save metadata
    with open(os.path.join(args.out_dir, "selection_summaries.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    print("[ok] wrote:")
    print("  ", os.path.join(args.out_dir, "best_lower_quantile_bounds.pdf"))
    print("  ", os.path.join(args.out_dir, "best_upper_quantile_bounds.pdf"))
    print("  ", os.path.join(args.out_dir, "selection_summaries.json"))


if __name__ == "__main__":
    main()