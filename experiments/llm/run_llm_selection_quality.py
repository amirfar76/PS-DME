#!/usr/bin/env python3
"""
Standalone LLM experiment:
1) Best guaranteed KPI vs split ratio
2) Average band width vs split ratio

This applies the same experiment structure used for the O-RAN dataset to the
LLM materialized-results dataset.

Definitions
-----------
We read rewards from the JSONL input and convert them to a negatively oriented KPI:

    KPI = 1 - reward

Hence, lower is better.

For each selected strategy k, define the lower confidence band L_k(x).

Given a target failure probability gamma, the guaranteed KPI for strategy k is

    X_k^* = inf { x : L_k(x) >= 1 - gamma }.

In the code below this is implemented via the empirical quantile crossing implied by
the lower band.

The reported best guaranteed KPI is

    X^* = min_{k in K_sel} X_k^*.

We compare:
- SS-DME: selection uses only a fraction r of the calibration examples,
          inference uses the rest
- PS-DME: selection and inference both use the full calibration examples

Outputs
-------
out_dir/
    llm_best_guaranteed_kpi_vs_split.pdf
    llm_best_guaranteed_kpi_vs_split.csv
    llm_band_width_vs_split.pdf
    llm_band_width_vs_split.csv
    llm_best_guaranteed_kpi_vs_split_summary.json
    prepared_metadata_best_guaranteed_kpi.csv
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 15,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "mathtext.fontset": "cm",
})


@dataclass
class PreparedDataset:
    scores: np.ndarray          # shape (n_examples, K), entries are KPI = 1 - reward
    strategy_names: List[str]
    metadata: pd.DataFrame


# ---------------------------------------------------------------------
# Loading / preparation
# ---------------------------------------------------------------------

def load_materialized(path: str | Path) -> Tuple[np.ndarray, List[str]]:
    """
    Returns
    -------
    scores:
        shape (n_examples, K), storing KPI = 1 - reward
    strategy_names:
        sorted list of strategy names
    """
    rows = []
    path = Path(path)

    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            r = json.loads(line)

            if "example_index" in r:
                ex_idx = int(r["example_index"])
            elif "example_idx" in r:
                ex_idx = int(r["example_idx"])
            else:
                raise KeyError(
                    f"Missing example_index/example_idx on line {ln}. Keys: {sorted(r.keys())}"
                )

            if "strategy_name" not in r:
                raise KeyError(
                    f"Missing strategy_name on line {ln}. Keys: {sorted(r.keys())}"
                )
            if "score" not in r:
                raise KeyError(
                    f"Missing score on line {ln}. Keys: {sorted(r.keys())}"
                )

            reward = float(r["score"])
            kpi = 1.0 - reward
            rows.append((ex_idx, str(r["strategy_name"]), kpi))

    if not rows:
        raise ValueError("No rows loaded from jsonl.")

    ex_indices = sorted({ex for ex, _, _ in rows})
    strategy_names = sorted({s for _, s, _ in rows})

    ex_to_i = {ex: i for i, ex in enumerate(ex_indices)}
    s_to_j = {s: j for j, s in enumerate(strategy_names)}

    scores = np.full((len(ex_indices), len(strategy_names)), np.nan, dtype=float)

    for ex, s, kpi in rows:
        scores[ex_to_i[ex], s_to_j[s]] = kpi

    if np.isnan(scores).any():
        missing = int(np.isnan(scores).sum())
        raise ValueError(f"Score matrix has {missing} missing entries (NaNs).")

    return scores, strategy_names


def prepare_dataset(
    input_path: str | Path,
    max_examples: int | None,
    seed: int,
    support_min: float,
    support_max: float,
) -> PreparedDataset:
    scores, strategy_names = load_materialized(input_path)

    n_total = scores.shape[0]
    if max_examples is not None and max_examples < n_total:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_total, size=max_examples, replace=False)
        idx = np.sort(idx)
        scores = scores[idx, :]

    scores = np.asarray(scores, dtype=float)
    scores = np.clip(scores, support_min, support_max)

    meta = pd.DataFrame({
        "strategy": strategy_names,
        "n_observations": [scores.shape[0]] * len(strategy_names),
        "mean_kpi": np.mean(scores, axis=0),
        "std_kpi": np.std(scores, axis=0, ddof=1) if scores.shape[0] > 1 else np.zeros(scores.shape[1]),
        "min_kpi": np.min(scores, axis=0),
        "max_kpi": np.max(scores, axis=0),
    }).sort_values("strategy").reset_index(drop=True)

    return PreparedDataset(
        scores=scores,
        strategy_names=strategy_names,
        metadata=meta,
    )


# ---------------------------------------------------------------------
# Experiment utilities
# ---------------------------------------------------------------------

def parse_float_list(value: str) -> List[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def random_calibration_subsample_indices(
    n_total: int,
    calib_fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
    n_calib = max(4, int(round(calib_fraction * n_total)))
    n_calib = min(n_calib, n_total)
    idx = rng.permutation(n_total)[:n_calib]
    return np.sort(idx)


def split_indices(
    n: int,
    selection_fraction: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    if n < 2:
        idx = np.arange(n, dtype=int)
        return idx.copy(), np.array([], dtype=int)

    perm = rng.permutation(n)

    n_sel = int(round(selection_fraction * n))
    n_sel = max(1, min(n_sel, n - 1))

    sel_idx = np.sort(perm[:n_sel])
    inf_idx = np.sort(perm[n_sel:])

    return sel_idx, inf_idx


def select_top_m_by_mean(scores_subset: np.ndarray, m: int) -> np.ndarray:
    """
    Lower KPI is better.
    scores_subset has shape (n_examples, K).
    Returns selected strategy indices.
    """
    if scores_subset.size == 0:
        return np.array([], dtype=int)

    means = np.mean(scores_subset, axis=0)
    m = min(m, scores_subset.shape[1])
    return np.argsort(means)[:m]


def empirical_quantile_higher_from_sorted(sorted_samples: np.ndarray, p: float) -> float:
    n = int(sorted_samples.size)
    if n == 0:
        return np.nan
    if p <= 0.0:
        return float(sorted_samples[0])
    if p >= 1.0:
        return float(sorted_samples[-1])

    k = int(np.ceil(n * p))
    k = min(max(k, 1), n)
    return float(sorted_samples[k - 1])


def power_e_calibrator_inverse(e_value_threshold: float, tau: float) -> float:
    if e_value_threshold < 1.0 - tau:
        return 1.0
    return float(((1.0 - tau) / e_value_threshold) ** (1.0 / tau))


def ss_dme_radius(n_eval: int, K_total: int, selected_size: int, delta: float) -> float:
    if n_eval <= 0 or selected_size <= 0:
        return np.nan

    return float(np.sqrt(
        (1.0 / (2.0 * n_eval)) *
        np.log((2.0 * K_total) / (delta * selected_size))
    ))


def ps_dme_radius(
    n_full: int,
    K_total: int,
    selected_size: int,
    delta: float,
    tau: float,
) -> float:
    if n_full <= 0 or selected_size <= 0:
        return np.nan

    e_thr = K_total / (delta * selected_size)
    finv = power_e_calibrator_inverse(e_thr, tau=tau)

    if finv <= 0.0 or finv >= 1.0:
        return np.nan

    return float(np.sqrt(
        (1.0 / (2.0 * n_full)) *
        np.log(2.0 / finv)
    ))


def guaranteed_kpi_from_lower_band(
    inference_samples: np.ndarray,
    eps: float,
    gamma_target: float,
) -> float:
    """
    L_k(x) = max(0, Fhat(x) - eps)

    We need the smallest x at which L_k(x) >= 1 - gamma_target.
    This is equivalent to the empirical quantile at level
        p_req = 1 - gamma_target + eps
    whenever p_req <= 1.
    """
    samples = np.asarray(inference_samples, dtype=float)
    samples = samples[np.isfinite(samples)]
    if len(samples) == 0 or not np.isfinite(eps):
        return np.nan

    p_req = (1.0 - gamma_target) + eps
    if p_req > 1.0:
        return np.nan

    s = np.sort(samples)
    return empirical_quantile_higher_from_sorted(s, p_req)


# ---------------------------------------------------------------------
# Crossing detection
# ---------------------------------------------------------------------

def _deduplicate_close(values: List[float], tol: float = 1e-10) -> List[float]:
    if not values:
        return []
    vals = sorted(values)
    dedup = [vals[0]]
    for v in vals[1:]:
        if abs(v - dedup[-1]) > tol:
            dedup.append(v)
    return dedup


def find_piecewise_linear_crossings(
    x: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    tol: float = 1e-12,
) -> List[float]:
    x = np.asarray(x, dtype=float)
    y1 = np.asarray(y1, dtype=float)
    y2 = np.asarray(y2, dtype=float)

    order = np.argsort(x)
    x = x[order]
    y1 = y1[order]
    y2 = y2[order]

    crossings: List[float] = []

    for i in range(len(x) - 1):
        x0, x1 = x[i], x[i + 1]
        a0, a1 = y1[i], y1[i + 1]
        b0, b1 = y2[i], y2[i + 1]

        if not (np.isfinite(a0) and np.isfinite(a1) and np.isfinite(b0) and np.isfinite(b1)):
            continue

        d0 = a0 - b0
        d1 = a1 - b1

        if abs(d0) <= tol and abs(d1) <= tol:
            crossings.extend([x0, x1])
            continue

        if abs(d0) <= tol:
            crossings.append(x0)
        if abs(d1) <= tol:
            crossings.append(x1)

        if d0 * d1 < 0.0:
            t = d0 / (d0 - d1)
            xc = x0 + t * (x1 - x0)
            crossings.append(float(xc))

    return _deduplicate_close(crossings, tol=1e-10)


def extract_two_method_curves(
    df: pd.DataFrame,
    value_col: str,
    x_col: str = "split_frac",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ss = df[df["method"] == "SS-DME"][[x_col, value_col]].copy()
    ps = df[df["method"] == "PS-DME"][[x_col, value_col]].copy()

    merged = pd.merge(
        ss,
        ps,
        on=x_col,
        how="inner",
        suffixes=("_ss", "_ps"),
    ).sort_values(x_col)

    return (
        merged[x_col].to_numpy(dtype=float),
        merged[f"{value_col}_ss"].to_numpy(dtype=float),
        merged[f"{value_col}_ps"].to_numpy(dtype=float),
    )


# ---------------------------------------------------------------------
# Core experiment
# ---------------------------------------------------------------------

def run_experiment_vs_split(
    scores: np.ndarray,
    strategy_names: List[str],
    num_trials: int,
    gamma_target: float,
    M: int,
    delta: float,
    calib_fraction: float,
    split_fracs: List[float],
    tau: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    scores shape: (n_examples, K)

    Returns
    -------
    df_best:
        columns = [split_frac, method, best_guaranteed_kpi]
    df_width:
        columns = [split_frac, method, avg_band_width]
    """
    rng = np.random.default_rng(seed)
    best_rows = []
    width_rows = []

    n_total, K_total = scores.shape
    if K_total != len(strategy_names):
        raise ValueError("Mismatch between scores.shape[1] and len(strategy_names).")

    for trial in range(num_trials):
        calib_idx = random_calibration_subsample_indices(
            n_total=n_total,
            calib_fraction=calib_fraction,
            rng=rng,
        )
        calib_scores = scores[calib_idx, :]  # shape (n_calib, K)
        n_calib = calib_scores.shape[0]

        if n_calib < 4:
            continue

        # -------------------------------------------------------------
        # PS-DME
        # -------------------------------------------------------------
        selected_full = select_top_m_by_mean(calib_scores, m=M)

        ps_best = np.nan
        ps_avg_width = np.nan

        if len(selected_full) > 0:
            eps_ps = ps_dme_radius(
                n_full=n_calib,
                K_total=K_total,
                selected_size=len(selected_full),
                delta=delta,
                tau=tau,
            )

            ps_best_values = []
            ps_width_values = []

            for j in selected_full:
                samples_j = calib_scores[:, int(j)]

                if np.isfinite(eps_ps):
                    ps_width_values.append(float(eps_ps))

                x_star = guaranteed_kpi_from_lower_band(
                    inference_samples=samples_j,
                    eps=eps_ps,
                    gamma_target=gamma_target,
                )
                if np.isfinite(x_star):
                    ps_best_values.append(float(x_star))

            if len(ps_best_values) > 0:
                ps_best = float(np.min(ps_best_values))
            if len(ps_width_values) > 0:
                ps_avg_width = float(np.mean(ps_width_values))

        for frac in split_fracs:
            best_rows.append({
                "trial": trial,
                "split_frac": float(frac),
                "method": "PS-DME",
                "best_guaranteed_kpi": ps_best,
            })
            width_rows.append({
                "trial": trial,
                "split_frac": float(frac),
                "method": "PS-DME",
                "avg_band_width": ps_avg_width,
            })

        # -------------------------------------------------------------
        # SS-DME
        # -------------------------------------------------------------
        for frac in split_fracs:
            sel_idx, inf_idx = split_indices(
                n=n_calib,
                selection_fraction=frac,
                rng=rng,
            )

            if len(sel_idx) == 0 or len(inf_idx) == 0:
                best_rows.append({
                    "trial": trial,
                    "split_frac": float(frac),
                    "method": "SS-DME",
                    "best_guaranteed_kpi": np.nan,
                })
                width_rows.append({
                    "trial": trial,
                    "split_frac": float(frac),
                    "method": "SS-DME",
                    "avg_band_width": np.nan,
                })
                continue

            scores_sel = calib_scores[sel_idx, :]
            scores_inf = calib_scores[inf_idx, :]

            selected_split = select_top_m_by_mean(scores_sel, m=M)

            if len(selected_split) == 0:
                best_rows.append({
                    "trial": trial,
                    "split_frac": float(frac),
                    "method": "SS-DME",
                    "best_guaranteed_kpi": np.nan,
                })
                width_rows.append({
                    "trial": trial,
                    "split_frac": float(frac),
                    "method": "SS-DME",
                    "avg_band_width": np.nan,
                })
                continue

            eps_ss = ss_dme_radius(
                n_eval=len(inf_idx),
                K_total=K_total,
                selected_size=len(selected_split),
                delta=delta,
            )

            ss_best_values = []
            ss_width_values = []

            for j in selected_split:
                samples_j = scores_inf[:, int(j)]

                if np.isfinite(eps_ss):
                    ss_width_values.append(float(eps_ss))

                x_star = guaranteed_kpi_from_lower_band(
                    inference_samples=samples_j,
                    eps=eps_ss,
                    gamma_target=gamma_target,
                )
                if np.isfinite(x_star):
                    ss_best_values.append(float(x_star))

            ss_best = float(np.min(ss_best_values)) if len(ss_best_values) > 0 else np.nan
            ss_avg_width = float(np.mean(ss_width_values)) if len(ss_width_values) > 0 else np.nan

            best_rows.append({
                "trial": trial,
                "split_frac": float(frac),
                "method": "SS-DME",
                "best_guaranteed_kpi": ss_best,
            })
            width_rows.append({
                "trial": trial,
                "split_frac": float(frac),
                "method": "SS-DME",
                "avg_band_width": ss_avg_width,
            })

    df_best = pd.DataFrame(best_rows)
    df_width = pd.DataFrame(width_rows)

    if df_best.empty:
        df_best = pd.DataFrame(columns=["split_frac", "method", "best_guaranteed_kpi"])
    else:
        df_best = (
            df_best.groupby(["split_frac", "method"], as_index=False)["best_guaranteed_kpi"]
            .mean()
        )

    if df_width.empty:
        df_width = pd.DataFrame(columns=["split_frac", "method", "avg_band_width"])
    else:
        df_width = (
            df_width.groupby(["split_frac", "method"], as_index=False)["avg_band_width"]
            .mean()
        )

    return df_best, df_width


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def save_best_guaranteed_kpi_vs_split_plot(
    df: pd.DataFrame,
    path: Path,
    gamma_target: float,
) -> None:
    if df.empty:
        raise RuntimeError("Best-guaranteed-KPI DataFrame is empty; nothing to plot.")

    plt.figure(figsize=(7.2, 5.2))

    for method in ["SS-DME", "PS-DME"]:
        sub = df[df["method"] == method].sort_values("split_frac")
        if sub.empty:
            continue

        plt.plot(
            sub["split_frac"].to_numpy(),
            sub["best_guaranteed_kpi"].to_numpy(),
            linewidth=2.4,
            marker="o",
            label=method,
        )

    plt.xlabel(r"Selection split ratio $|\mathcal{D}^{\mathrm{sel}}|/|\mathcal{D}|$")
    plt.ylabel(
        rf"Best guaranteed KPI at target probability $1-\gamma = {1.0 - gamma_target:.2f}$"
    )
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def save_band_width_vs_split_plot(
    df: pd.DataFrame,
    path: Path,
) -> None:
    if df.empty:
        raise RuntimeError("Band-width DataFrame is empty; nothing to plot.")

    plt.figure(figsize=(7.2, 5.2))

    for method in ["SS-DME", "PS-DME"]:
        sub = df[df["method"] == method].sort_values("split_frac")
        if sub.empty:
            continue

        plt.plot(
            sub["split_frac"].to_numpy(),
            sub["avg_band_width"].to_numpy(),
            linewidth=2.4,
            marker="o",
            label=method,
        )

    plt.xlabel(r"Selection split ratio $|\mathcal{D}^{\mathrm{sel}}|/|\mathcal{D}|$")
    plt.ylabel("Average confidence-band width")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LLM best guaranteed KPI and band width vs split ratio for SS-DME and PS-DME."
    )
    parser.add_argument("--input", type=str, required=True, help="Path to materialized_results.jsonl")
    parser.add_argument(
        "--out_dir",
        type=str,
        default="outputs_llm_best_guaranteed_kpi_vs_split",
    )

    parser.add_argument("--num_trials", type=int, default=100)
    parser.add_argument("--selection_top_m", type=int, default=3)
    parser.add_argument(
        "--calib_fraction",
        type=float,
        default=0.50,
        help="Fraction of available examples used as the calibration dataset.",
    )
    parser.add_argument(
        "--gamma_target",
        type=float,
        default=0.10,
        help="Failure probability gamma in X*_k = inf{x : L_k(x) >= 1-gamma}.",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=0.10,
        help="Target FCR level delta.",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.5,
        help="Power-family e-calibrator parameter for PS-DME.",
    )
    parser.add_argument(
        "--split_fracs",
        type=str,
        default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="If set, randomly subsample this many examples from the JSON file.",
    )
    parser.add_argument("--support_min", type=float, default=0.0)
    parser.add_argument("--support_max", type=float, default=1.0)

    args = parser.parse_args()

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prepared = prepare_dataset(
        input_path=args.input,
        max_examples=args.max_examples,
        seed=args.seed,
        support_min=args.support_min,
        support_max=args.support_max,
    )
    scores = prepared.scores
    strategy_names = prepared.strategy_names
    metadata = prepared.metadata.copy()

    if len(strategy_names) < 3:
        raise RuntimeError(
            f"Only {len(strategy_names)} strategies were available after preparation. "
            "Need at least 3 for a meaningful experiment."
        )

    metadata.to_csv(
        output_dir / "prepared_metadata_best_guaranteed_kpi.csv",
        index=False,
    )

    split_fracs = parse_float_list(args.split_fracs)

    df_best, df_width = run_experiment_vs_split(
        scores=scores,
        strategy_names=strategy_names,
        num_trials=args.num_trials,
        gamma_target=args.gamma_target,
        M=args.selection_top_m,
        delta=args.delta,
        calib_fraction=args.calib_fraction,
        split_fracs=split_fracs,
        tau=args.tau,
        seed=args.seed,
    )

    best_csv_path = output_dir / "llm_best_guaranteed_kpi_vs_split.csv"
    best_pdf_path = output_dir / "llm_best_guaranteed_kpi_vs_split.pdf"

    width_csv_path = output_dir / "llm_band_width_vs_split.csv"
    width_pdf_path = output_dir / "llm_band_width_vs_split.pdf"

    json_path = output_dir / "llm_best_guaranteed_kpi_vs_split_summary.json"

    df_best.to_csv(best_csv_path, index=False)
    df_width.to_csv(width_csv_path, index=False)

    save_best_guaranteed_kpi_vs_split_plot(
        df=df_best,
        path=best_pdf_path,
        gamma_target=args.gamma_target,
    )
    save_band_width_vs_split_plot(
        df=df_width,
        path=width_pdf_path,
    )

    x_best, y_best_ss, y_best_ps = extract_two_method_curves(
        df_best,
        value_col="best_guaranteed_kpi",
        x_col="split_frac",
    )
    best_crossings = find_piecewise_linear_crossings(x_best, y_best_ss, y_best_ps)

    x_w, y_w_ss, y_w_ps = extract_two_method_curves(
        df_width,
        value_col="avg_band_width",
        x_col="split_frac",
    )
    width_crossings = find_piecewise_linear_crossings(x_w, y_w_ss, y_w_ps)

    print("\n[info] Crossings for best guaranteed KPI curve:")
    if best_crossings:
        for xc in best_crossings:
            print(f"  split ratio = {xc:.10f}")
    else:
        print("  No crossings found.")

    print("\n[info] Crossings for band-width curve:")
    if width_crossings:
        for xc in width_crossings:
            print(f"  split ratio = {xc:.10f}")
    else:
        print("  No crossings found.")

    summary = {
        "dataset_type": "LLM materialized results",
        "input_file": str(Path(args.input).resolve()),
        "n_examples_used": int(scores.shape[0]),
        "n_strategies": int(len(strategy_names)),
        "strategies": strategy_names,
        "num_trials": int(args.num_trials),
        "selection_top_m": int(args.selection_top_m),
        "calib_fraction": float(args.calib_fraction),
        "delta": float(args.delta),
        "gamma_target": float(args.gamma_target),
        "target_probability": float(1.0 - args.gamma_target),
        "tau": float(args.tau),
        "split_fracs": split_fracs,
        "support_min": float(args.support_min),
        "support_max": float(args.support_max),
        "kpi_definition": "KPI = 1 - reward, where reward is read from input field 'score'. Lower is better.",
        "metric_definition": (
            "For each selected strategy k, X*_k is the KPI at which the lower CDF band "
            "first reaches 1-gamma; the reported best guaranteed KPI is min_{k in K_sel} X*_k."
        ),
        "width_definition": (
            "Average confidence-band width means the average DKW/e-value radius epsilon_k "
            "across the selected strategies, averaged again over trials."
        ),
        "best_guaranteed_kpi_crossings": best_crossings,
        "band_width_crossings": width_crossings,
        "ss_dme_note": (
            "SS-DME uses a split of the calibration examples: a fraction split_frac "
            "for selection and the remainder for inference."
        ),
        "ps_dme_note": (
            "PS-DME uses the full calibration examples for both selection and inference; "
            "therefore its curve is flat as a function of split ratio."
        ),
        "lower_is_better_for_best_guaranteed_kpi": True,
        "lower_is_better_for_band_width": True,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[ok] Prepared {len(strategy_names)} strategies.")
    print(f"[ok] Wrote: {best_pdf_path.resolve()}")
    print(f"[ok] Wrote: {best_csv_path.resolve()}")
    print(f"[ok] Wrote: {width_pdf_path.resolve()}")
    print(f"[ok] Wrote: {width_csv_path.resolve()}")
    print(f"[ok] Wrote: {json_path.resolve()}")


if __name__ == "__main__":
    main()