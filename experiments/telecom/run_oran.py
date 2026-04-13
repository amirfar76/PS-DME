#!/usr/bin/env python3
"""
Standalone O-RAN experiment:
Best guaranteed KPI vs split ratio, with two calibration regimes and two target probabilities.

What this script produces
-------------------------
A single figure with two subplots:
    (left)  lower calibration fraction
    (right) higher calibration fraction

Each subplot contains 4 curves:
    - SS-DME for gamma_1
    - PS-DME for gamma_1
    - SS-DME for gamma_2
    - PS-DME for gamma_2

Hence, each panel compares two target probabilities 1-gamma and two methods.

Compatibility
-------------
The core computation for each individual setting is unchanged relative to the
original script. Therefore, if you run the old script with a given
    --calib_fraction c
    --gamma_target g
and run this script with the same c and g included in:
    --calib_fractions ...
    --gamma_targets ...
then the corresponding curve is exactly the same.

Outputs
-------
output_dir/
    oran_best_guaranteed_kpi_two_calib_two_gamma.pdf
    oran_best_guaranteed_kpi_two_calib_two_gamma.csv
    oran_best_guaranteed_kpi_two_calib_two_gamma_summary.json
    prepared_metadata_best_guaranteed_kpi.csv
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt


plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 16,
    "axes.labelsize": 20,
    "axes.titlesize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 18,
    "mathtext.fontset": "cm",
})


DATASET_ZIP_URL = (
    "https://codeload.github.com/wineslab/colosseum-oran-commag-dataset/"
    "zip/refs/heads/main"
)


@dataclass
class PreparedDataset:
    observations: Dict[str, np.ndarray]
    metadata: pd.DataFrame


# ---------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------

def ensure_dataset_downloaded(data_dir: str | Path) -> Path:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    extracted_root = data_dir / "colosseum-oran-commag-dataset-main"
    if extracted_root.exists():
        return extracted_root

    zip_path = data_dir / "colosseum_oran_commag_dataset_main.zip"
    if not zip_path.exists():
        print(f"[info] Downloading dataset from {DATASET_ZIP_URL}")
        response = requests.get(DATASET_ZIP_URL, timeout=120)
        response.raise_for_status()
        zip_path.write_bytes(response.content)
        print(f"[info] Saved dataset zip to {zip_path}")

    print(f"[info] Extracting dataset to {data_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)

    if not extracted_root.exists():
        raise FileNotFoundError(
            f"Expected extracted dataset folder {extracted_root} was not found after extraction."
        )
    return extracted_root


def discover_metric_files(
    dataset_root: str | Path,
    scenario_root: str = "slice_traffic/rome_static_close",
) -> List[Path]:
    dataset_root = Path(dataset_root)
    scenario_path = dataset_root / scenario_root
    if not scenario_path.exists():
        raise FileNotFoundError(
            f"Scenario path {scenario_path} does not exist. "
            f"Available dataset root: {dataset_root}"
        )

    files = sorted(scenario_path.rglob("*_metrics.csv"))
    if not files:
        raise FileNotFoundError(
            f"No '*_metrics.csv' files were found under {scenario_path}."
        )
    return files


def config_name_from_path(path: str | Path) -> Optional[str]:
    path_str = str(path)
    match = re.search(r"(tr\d+)", path_str)
    return match.group(1) if match else None


def _coerce_timestamp(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() >= 0.8:
        return numeric

    dt = pd.to_datetime(series, errors="coerce", utc=True)
    if dt.notna().mean() >= 0.8:
        return dt.view("int64") / 1e9

    return pd.Series(np.arange(len(series), dtype=float), index=series.index)


def _read_metrics_csv_robust(
    path: str | Path,
    slice_id_col: Optional[int],
    timestamp_col: Optional[int],
    dl_buffer_col: Optional[int],
) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, low_memory=False)
        required = {"slice_id", "Timestamp", "dl_buffer [bytes]"}
        if required.issubset(df.columns):
            return df[["slice_id", "Timestamp", "dl_buffer [bytes]"]].copy()
    except Exception:
        pass

    if slice_id_col is None or timestamp_col is None or dl_buffer_col is None:
        raise RuntimeError(
            f"Could not read {path} using named columns, and headerless fallback "
            f"requires --slice_id_col, --timestamp_col, and --dl_buffer_col."
        )

    raw = pd.read_csv(path, header=None, low_memory=False)
    max_idx = max(slice_id_col, timestamp_col, dl_buffer_col)
    if raw.shape[1] <= max_idx:
        raise RuntimeError(
            f"File {path} has only {raw.shape[1]} columns, but one requested index is {max_idx}."
        )

    return pd.DataFrame({
        "slice_id": raw.iloc[:, slice_id_col],
        "Timestamp": raw.iloc[:, timestamp_col],
        "dl_buffer [bytes]": raw.iloc[:, dl_buffer_col],
    })


def select_top_m_by_empirical_quantile(
    samples_dict: Dict[str, np.ndarray],
    m: int,
    p: float,
) -> List[str]:
    if not samples_dict:
        return []

    scored = []
    for config, values in samples_dict.items():
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if len(values) == 0:
            continue
        s = np.sort(values)
        q = empirical_quantile_higher_from_sorted(s, p)
        scored.append((config, float(q)))

    scored.sort(key=lambda x: x[1])
    return [config for config, _ in scored[:min(m, len(scored))]]


def build_windowed_buffer_table(
    metric_files: List[Path],
    slice_id: int = 2,
    block_size_timestamps: int = 5,
    min_rows_per_config: int = 50,
    slice_id_col: Optional[int] = None,
    timestamp_col: Optional[int] = None,
    dl_buffer_col: Optional[int] = None,
) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []

    for path in metric_files:
        config_name = config_name_from_path(path)
        if config_name is None:
            continue

        try:
            df = _read_metrics_csv_robust(
                path=path,
                slice_id_col=slice_id_col,
                timestamp_col=timestamp_col,
                dl_buffer_col=dl_buffer_col,
            )
        except Exception as exc:
            print(f"[warn] Failed to read {path}: {exc}")
            continue

        required_cols = {"slice_id", "Timestamp", "dl_buffer [bytes]"}
        if not required_cols.issubset(df.columns):
            continue

        df["slice_id"] = pd.to_numeric(df["slice_id"], errors="coerce")
        df = df[df["slice_id"] == slice_id].copy()
        if df.empty:
            continue

        df["timestamp_num"] = _coerce_timestamp(df["Timestamp"])
        df["dl_buffer [bytes]"] = pd.to_numeric(df["dl_buffer [bytes]"], errors="coerce")

        df = df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["timestamp_num", "dl_buffer [bytes]"]
        )
        if df.empty:
            continue

        ts_df = (
            df.groupby("timestamp_num", as_index=False)
            .agg(
                buffer_bytes=("dl_buffer [bytes]", "sum"),
                n_reports=("slice_id", "size"),
            )
            .sort_values("timestamp_num")
            .reset_index(drop=True)
        )

        ts_df = ts_df[ts_df["buffer_bytes"] > 0.0].copy()
        if ts_df.empty:
            continue

        ts_df["block_id"] = np.arange(len(ts_df)) // max(1, int(block_size_timestamps))

        block_df = (
            ts_df.groupby("block_id", as_index=False)
            .agg(
                buffer_bytes=("buffer_bytes", "mean"),
                n_reports=("n_reports", "sum"),
                start_timestamp=("timestamp_num", "min"),
                end_timestamp=("timestamp_num", "max"),
            )
        )
        block_df["config"] = config_name
        block_df["source_file"] = str(path)
        rows.append(block_df)

    if not rows:
        raise RuntimeError("No valid block-level buffer observations were constructed from the dataset.")

    table = pd.concat(rows, axis=0, ignore_index=True)

    table = (
        table.groupby(["config", "start_timestamp", "end_timestamp"], as_index=False)
        .agg(
            buffer_bytes=("buffer_bytes", "mean"),
            n_reports=("n_reports", "sum"),
            n_source_files=("source_file", "count"),
        )
        .sort_values(["config", "start_timestamp", "end_timestamp"])
        .reset_index(drop=True)
    )

    counts = table.groupby("config").size()
    keep_configs = counts[counts >= min_rows_per_config].index.tolist()
    table = table[table["config"].isin(keep_configs)].copy()

    if table.empty:
        raise RuntimeError(
            "After filtering for minimum rows per configuration, no data remained. "
            "Try reducing min_rows_per_config or block_size_timestamps."
        )

    return table


def prepare_dataset(
    data_dir: str | Path,
    scenario_root: str = "slice_traffic/rome_static_close",
    slice_id: int = 2,
    block_size_timestamps: int = 5,
    min_rows_per_config: int = 50,
    cache_csv_name: str = "prepared_windowed_buffer_table_active_only_v2.csv",
    slice_id_col: Optional[int] = None,
    timestamp_col: Optional[int] = None,
    dl_buffer_col: Optional[int] = None,
) -> PreparedDataset:
    data_dir = Path(data_dir)
    dataset_root = ensure_dataset_downloaded(data_dir)
    cache_path = data_dir / cache_csv_name

    if cache_path.exists():
        table = pd.read_csv(cache_path)
    else:
        metric_files = discover_metric_files(
            dataset_root=dataset_root,
            scenario_root=scenario_root,
        )
        table = build_windowed_buffer_table(
            metric_files=metric_files,
            slice_id=slice_id,
            block_size_timestamps=block_size_timestamps,
            min_rows_per_config=min_rows_per_config,
            slice_id_col=slice_id_col,
            timestamp_col=timestamp_col,
            dl_buffer_col=dl_buffer_col,
        )
        table.to_csv(cache_path, index=False)

    observations: Dict[str, np.ndarray] = {}
    for config, group in table.groupby("config"):
        values = group["buffer_bytes"].astype(float).to_numpy()
        values = values[np.isfinite(values)]
        if len(values) > 0:
            observations[str(config)] = values

    if not observations:
        raise RuntimeError("No valid observations were extracted from the prepared table.")

    meta = (
        table.groupby("config", as_index=False)
        .agg(
            n_observations=("buffer_bytes", "size"),
            mean_buffer_bytes=("buffer_bytes", "mean"),
            std_buffer_bytes=("buffer_bytes", "std"),
            min_buffer_bytes=("buffer_bytes", "min"),
            max_buffer_bytes=("buffer_bytes", "max"),
        )
        .sort_values("config")
        .reset_index(drop=True)
    )

    return PreparedDataset(observations=observations, metadata=meta)


# ---------------------------------------------------------------------
# Experiment utilities
# ---------------------------------------------------------------------

def parse_float_list(value: str) -> List[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def random_calibration_subsample(
    observations: Dict[str, np.ndarray],
    calib_fraction: float,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    calib: Dict[str, np.ndarray] = {}

    for config, values in observations.items():
        values = np.asarray(values, dtype=float)
        n_total = len(values)
        if n_total < 5:
            continue

        idx = np.arange(n_total)
        rng.shuffle(idx)

        n_calib = max(4, int(round(calib_fraction * n_total)))
        n_calib = min(n_calib, n_total)

        calib_idx = idx[:n_calib]
        calib[config] = values[calib_idx]

    return calib


def split_array(
    values: np.ndarray,
    selection_fraction: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return values.copy(), np.array([], dtype=float)

    idx = np.arange(n)
    rng.shuffle(idx)

    n_sel = int(round(selection_fraction * n))
    n_sel = max(1, min(n_sel, n - 1))

    sel_idx = idx[:n_sel]
    inf_idx = idx[n_sel:]

    return values[sel_idx], values[inf_idx]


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
    """
    Find all x-values where the piecewise-linear interpolants of (x,y1) and (x,y2) cross.
    """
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
    observations: Dict[str, np.ndarray],
    num_trials: int,
    gamma_target: float,
    M: int,
    delta: float,
    calib_fraction: float,
    split_fracs: List[float],
    tau: float,
    seed: int,
) -> pd.DataFrame:
    """
    Returns
    -------
    df_best:
        columns = [split_frac, method, best_guaranteed_kpi, best_guaranteed_kpi_err]
    """
    rng = np.random.default_rng(seed)
    best_rows = []

    for trial in range(num_trials):
        calib = random_calibration_subsample(
            observations=observations,
            calib_fraction=calib_fraction,
            rng=rng,
        )

        configs = sorted([c for c, v in calib.items() if len(v) >= 4])
        K_total = len(configs)
        if K_total == 0:
            continue

        # -------------------------------------------------------------
        # PS-DME
        # -------------------------------------------------------------
        full_dict = {c: calib[c] for c in configs}
        selected_full = select_top_m_by_empirical_quantile(
            full_dict,
            m=M,
            p=1.0 - gamma_target,
        )

        ps_best = np.nan

        if len(selected_full) > 0:
            ps_best_values = []

            for c in selected_full:
                eps_ps = ps_dme_radius(
                    n_full=len(calib[c]),
                    K_total=K_total,
                    selected_size=len(selected_full),
                    delta=delta,
                    tau=tau,
                )

                x_star = guaranteed_kpi_from_lower_band(
                    inference_samples=calib[c],
                    eps=eps_ps,
                    gamma_target=gamma_target,
                )
                if np.isfinite(x_star):
                    ps_best_values.append(float(x_star))

            if len(ps_best_values) > 0:
                ps_best = float(np.min(ps_best_values))

        for frac in split_fracs:
            best_rows.append({
                "trial": trial,
                "split_frac": float(frac),
                "method": "PS-DME",
                "best_guaranteed_kpi": ps_best,
            })

        # -------------------------------------------------------------
        # SS-DME
        # -------------------------------------------------------------
        for frac in split_fracs:
            sel_dict: Dict[str, np.ndarray] = {}
            inf_dict: Dict[str, np.ndarray] = {}

            for c in configs:
                sel_vals, inf_vals = split_array(
                    calib[c],
                    selection_fraction=frac,
                    rng=rng,
                )
                if len(sel_vals) > 0 and len(inf_vals) > 0:
                    sel_dict[c] = sel_vals
                    inf_dict[c] = inf_vals

            valid_configs = sorted(set(sel_dict.keys()).intersection(set(inf_dict.keys())))
            if len(valid_configs) == 0:
                best_rows.append({
                    "trial": trial,
                    "split_frac": float(frac),
                    "method": "SS-DME",
                    "best_guaranteed_kpi": np.nan,
                })
                continue

            selected_split = select_top_m_by_empirical_quantile(
                {c: sel_dict[c] for c in valid_configs},
                m=M,
                p=1.0 - gamma_target,
            )

            if len(selected_split) == 0:
                best_rows.append({
                    "trial": trial,
                    "split_frac": float(frac),
                    "method": "SS-DME",
                    "best_guaranteed_kpi": np.nan,
                })
                continue

            ss_best_values = []

            for c in selected_split:
                eps_ss = ss_dme_radius(
                    n_eval=len(inf_dict[c]),
                    K_total=K_total,
                    selected_size=len(selected_split),
                    delta=delta,
                )

                x_star = guaranteed_kpi_from_lower_band(
                    inference_samples=inf_dict[c],
                    eps=eps_ss,
                    gamma_target=gamma_target,
                )
                if np.isfinite(x_star):
                    ss_best_values.append(float(x_star))

            ss_best = float(np.min(ss_best_values)) if len(ss_best_values) > 0 else np.nan

            best_rows.append({
                "trial": trial,
                "split_frac": float(frac),
                "method": "SS-DME",
                "best_guaranteed_kpi": ss_best,
            })

    df_best = pd.DataFrame(best_rows)

    if df_best.empty:
        df_best = pd.DataFrame(
            columns=[
                "split_frac",
                "method",
                "best_guaranteed_kpi",
                "best_guaranteed_kpi_err",
            ]
        )
    else:
        df_best = (
            df_best.groupby(["split_frac", "method"], as_index=False)["best_guaranteed_kpi"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        df_best["std"] = df_best["std"].fillna(0.0)
        df_best["best_guaranteed_kpi_err"] = df_best["std"] / np.sqrt(df_best["count"])
        df_best = df_best.rename(columns={"mean": "best_guaranteed_kpi"})
        df_best = df_best[
            ["split_frac", "method", "best_guaranteed_kpi", "best_guaranteed_kpi_err"]
        ]

    return df_best


def run_multi_setting_experiment(
    observations: Dict[str, np.ndarray],
    num_trials: int,
    gamma_targets: List[float],
    calib_fractions: List[float],
    M: int,
    delta: float,
    split_fracs: List[float],
    tau: float,
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, List[float]]]]:
    """
    Runs the core experiment independently for each (calib_fraction, gamma_target)
    combination so each curve remains exactly compatible with the original script.

    Returns
    -------
    df_all:
        columns = [calib_fraction, gamma_target, split_frac, method, best_guaranteed_kpi, best_guaranteed_kpi_err]
    crossings:
        nested dict keyed by calib_fraction string then gamma string
    """
    all_rows = []
    crossings: Dict[str, Dict[str, List[float]]] = {}

    for calib_fraction in calib_fractions:
        cf_key = f"{calib_fraction:.12g}"
        crossings[cf_key] = {}

        for gamma_target in gamma_targets:
            g_key = f"{gamma_target:.12g}"

            df_best = run_experiment_vs_split(
                observations=observations,
                num_trials=num_trials,
                gamma_target=gamma_target,
                M=M,
                delta=delta,
                calib_fraction=calib_fraction,
                split_fracs=split_fracs,
                tau=tau,
                seed=seed,
            ).copy()

            df_best["calib_fraction"] = float(calib_fraction)
            df_best["gamma_target"] = float(gamma_target)
            all_rows.append(df_best)

            x_best, y_best_ss, y_best_ps = extract_two_method_curves(
                df_best,
                value_col="best_guaranteed_kpi",
                x_col="split_frac",
            )
            best_crossings = find_piecewise_linear_crossings(x_best, y_best_ss, y_best_ps)
            crossings[cf_key][g_key] = best_crossings

    if all_rows:
        df_all = pd.concat(all_rows, axis=0, ignore_index=True)
    else:
        df_all = pd.DataFrame(
            columns=[
                "calib_fraction",
                "gamma_target",
                "split_frac",
                "method",
                "best_guaranteed_kpi",
                "best_guaranteed_kpi_err",
            ]
        )

    df_all = df_all[
        [
            "calib_fraction",
            "gamma_target",
            "split_frac",
            "method",
            "best_guaranteed_kpi",
            "best_guaranteed_kpi_err",
        ]
    ].copy()

    return df_all, crossings


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def save_two_panel_best_guaranteed_kpi_plot(
    df: pd.DataFrame,
    path: Path,
    calib_fractions: List[float],
    gamma_targets: List[float],
) -> None:
    if df.empty:
        raise RuntimeError("Best-guaranteed-KPI DataFrame is empty; nothing to plot.")

    if len(calib_fractions) != 2:
        raise ValueError("This plotting function expects exactly 2 calibration fractions.")
    if len(gamma_targets) != 2:
        raise ValueError("This plotting function expects exactly 2 gamma targets.")

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), sharey=False)

    method_style = {
        "SS-DME": {"linestyle": "-", "marker": "o"},
        "PS-DME": {"linestyle": "--", "marker": "s"},
    }
    gamma_linewidth = {
        gamma_targets[0]: 2.6,
        gamma_targets[1]: 2.0,
    }

    for i, (ax, calib_fraction) in enumerate(zip(axes, calib_fractions)):
        sub_panel = df[np.isclose(df["calib_fraction"], calib_fraction)].copy()

        for gamma_target in gamma_targets:
            sub_gamma = sub_panel[np.isclose(sub_panel["gamma_target"], gamma_target)].copy()

            for method in ["SS-DME", "PS-DME"]:
                sub = sub_gamma[sub_gamma["method"] == method].sort_values("split_frac")
                if sub.empty:
                    continue
                label = rf"{method}, $\gamma={gamma_target:g}$"

                ax.errorbar(
                    sub["split_frac"].to_numpy(),
                    sub["best_guaranteed_kpi"].to_numpy(),
                    yerr=sub["best_guaranteed_kpi_err"].to_numpy(),
                    linewidth=gamma_linewidth[gamma_target],
                    linestyle=method_style[method]["linestyle"],
                    marker=method_style[method]["marker"],
                    capsize=3,
                    label=label,
                )
        yvals = []
        for line in ax.get_lines():
            y = np.asarray(line.get_ydata(), dtype=float)
            y = y[np.isfinite(y)]
            if y.size > 0:
                yvals.extend(y.tolist())
        yvals = np.asarray(yvals, dtype=float)
        y_min = np.nanmin(yvals)

        y_cap = np.nanpercentile(yvals, 90)
        if np.isfinite(y_cap) and y_cap > y_min:
            pad = 0.05 * (y_cap - y_min)
            ax.set_ylim(y_min - pad, y_cap + pad)
        ax.set_xlabel(r"Selection split ratio $n^{\mathrm{sel}}/n$")
        ax.set_ylabel("Best guaranteed buffer occupancy")
        ax.grid(alpha=0.25)
        #if i == 0:
        #    ax.set_ylim(top=175)
        ax.legend()

    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run O-RAN best guaranteed KPI vs split ratio for SS-DME and PS-DME, "
            "for two calibration fractions and two gamma targets."
        )
    )
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs_best_guaranteed_kpi_two_calib_two_gamma",
    )
    parser.add_argument(
        "--scenario_root",
        type=str,
        default="slice_traffic/rome_static_close",
    )
    parser.add_argument(
        "--slice_id",
        type=int,
        default=2,
        help="URLLC slice is 2 in slice_traffic.",
    )
    parser.add_argument("--block_size_timestamps", type=int, default=5)
    parser.add_argument("--min_rows_per_config", type=int, default=50)
    parser.add_argument(
        "--cache_csv_name",
        type=str,
        default="prepared_windowed_buffer_table_active_only_v2.csv",
    )

    parser.add_argument("--slice_id_col", type=int, default=None)
    parser.add_argument("--timestamp_col", type=int, default=None)
    parser.add_argument("--dl_buffer_col", type=int, default=None)

    parser.add_argument("--num_trials", type=int, default=100)
    parser.add_argument("--selection_top_m", type=int, default=6)

    parser.add_argument(
        "--calib_fractions",
        type=str,
        default="0.15,0.30",
        help="Exactly two calibration fractions: lower,higher",
    )
    parser.add_argument(
        "--gamma_targets",
        type=str,
        default="0.10,0.20",
        help="Exactly two target failure probabilities gamma.",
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

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prepared = prepare_dataset(
        data_dir=args.data_dir,
        scenario_root=args.scenario_root,
        slice_id=args.slice_id,
        block_size_timestamps=args.block_size_timestamps,
        min_rows_per_config=args.min_rows_per_config,
        cache_csv_name=args.cache_csv_name,
        slice_id_col=args.slice_id_col,
        timestamp_col=args.timestamp_col,
        dl_buffer_col=args.dl_buffer_col,
    )
    observations = prepared.observations
    metadata = prepared.metadata.copy()

    if len(observations) < 3:
        raise RuntimeError(
            f"Only {len(observations)} configurations were available after preparation. "
            "Need at least 3 for a meaningful experiment."
        )

    metadata.to_csv(
        output_dir / "prepared_metadata_best_guaranteed_kpi.csv",
        index=False,
    )

    calib_fractions = parse_float_list(args.calib_fractions)
    gamma_targets = parse_float_list(args.gamma_targets)
    split_fracs = parse_float_list(args.split_fracs)

    if len(calib_fractions) != 2:
        raise ValueError(
            f"--calib_fractions must contain exactly 2 values, got {len(calib_fractions)}."
        )
    if len(gamma_targets) != 2:
        raise ValueError(
            f"--gamma_targets must contain exactly 2 values, got {len(gamma_targets)}."
        )

    calib_fractions = sorted(calib_fractions)

    df_all, crossings = run_multi_setting_experiment(
        observations=observations,
        num_trials=args.num_trials,
        gamma_targets=gamma_targets,
        calib_fractions=calib_fractions,
        M=args.selection_top_m,
        delta=args.delta,
        split_fracs=split_fracs,
        tau=args.tau,
        seed=args.seed,
    )

    csv_path = output_dir / "oran_best_guaranteed_kpi_two_calib_two_gamma.csv"
    pdf_path = output_dir / "oran_best_guaranteed_kpi_two_calib_two_gamma.pdf"
    json_path = output_dir / "oran_best_guaranteed_kpi_two_calib_two_gamma_summary.json"

    df_all.to_csv(csv_path, index=False)

    save_two_panel_best_guaranteed_kpi_plot(
        df=df_all,
        path=pdf_path,
        calib_fractions=calib_fractions,
        gamma_targets=gamma_targets,
    )

    print("\n[info] Crossings for SS-DME vs PS-DME within each panel and gamma:")
    for calib_fraction in calib_fractions:
        cf_key = f"{calib_fraction:.12g}"
        print(f"  calibration fraction = {calib_fraction:g}")
        for gamma_target in gamma_targets:
            g_key = f"{gamma_target:.12g}"
            vals = crossings[cf_key][g_key]
            if vals:
                vals_str = ", ".join(f"{x:.10f}" for x in vals)
                print(f"    gamma = {gamma_target:g}: {vals_str}")
            else:
                print(f"    gamma = {gamma_target:g}: no crossings found")

    summary = {
        "n_configurations": int(len(observations)),
        "configurations": sorted(list(observations.keys())),
        "num_trials": int(args.num_trials),
        "selection_top_m": int(args.selection_top_m),
        "calib_fractions": [float(x) for x in calib_fractions],
        "gamma_targets": [float(x) for x in gamma_targets],
        "target_probabilities": [float(1.0 - g) for g in gamma_targets],
        "delta": float(args.delta),
        "tau": float(args.tau),
        "scenario_root": args.scenario_root,
        "slice_id": int(args.slice_id),
        "block_size_timestamps": int(args.block_size_timestamps),
        "split_fracs": split_fracs,
        "metric_definition": (
            "For each selected configuration k, X*_k is the KPI at which the lower CDF band "
            "first reaches 1-gamma; the reported best guaranteed KPI is min_{k in K_sel} X*_k."
        ),
        "crossings_by_calib_fraction_and_gamma": crossings,
        "ss_dme_note": (
            "SS-DME uses a split of the calibration dataset: a fraction split_frac "
            "for selection and the remainder for inference."
        ),
        "ps_dme_note": (
            "PS-DME uses the full calibration dataset for both selection and inference; "
            "therefore its curve is flat as a function of split ratio."
        ),
        "lower_is_better_for_best_guaranteed_kpi": True,
        "compatibility_note": (
            "Each (calib_fraction, gamma_target) setting is run independently with the same "
            "core logic and seed usage as in the original script, so the resulting curve "
            "matches the original script for that setting."
        ),
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[ok] Prepared {len(observations)} configurations.")
    print(f"[ok] Wrote: {pdf_path.resolve()}")
    print(f"[ok] Wrote: {csv_path.resolve()}")
    print(f"[ok] Wrote: {json_path.resolve()}")


if __name__ == "__main__":
    main()