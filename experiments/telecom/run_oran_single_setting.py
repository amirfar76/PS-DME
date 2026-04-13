#!/usr/bin/env python3
"""
Standalone O-RAN experiment:
1) Best guaranteed KPI vs split ratio
2) Average band width vs split ratio

Definitions
-----------
For each selected configuration k, define the lower confidence band L_k(x).

Given a target failure probability gamma, the guaranteed KPI for configuration k is
    X_k^* = inf { x : L_k(x) >= 1 - gamma }.
In the code below this is implemented via the empirical quantile crossing implied by
the lower band.

The reported best guaranteed KPI is
    X^* = min_{k in K_sel} X_k^*.

We compare:
- SS-DME: selection uses only a fraction r of the calibration data, inference uses the rest
- PS-DME: selection and inference both use the full calibration data

Outputs
-------
output_dir/
    oran_best_guaranteed_kpi_vs_split.pdf
    oran_best_guaranteed_kpi_vs_split.csv
    oran_band_width_vs_split.pdf
    oran_band_width_vs_split.csv
    oran_best_guaranteed_kpi_vs_split_summary.json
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
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 16,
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


def select_top_m_by_mean(samples_dict: Dict[str, np.ndarray], m: int) -> List[str]:
    if not samples_dict:
        return []

    scored = []
    for config, values in samples_dict.items():
        values = np.asarray(values, dtype=float)
        if len(values) == 0:
            continue
        scored.append((config, float(np.mean(values))))

    scored.sort(key=lambda x: x[1])
    return [config for config, _ in scored[:min(m, len(scored))]]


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

    Returns all crossings over the union of consecutive intervals for which both curves
    have finite values.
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
            # Linear interpolation of the difference
            t = d0 / (d0 - d1)
            xc = x0 + t * (x1 - x0)
            crossings.append(float(xc))

    return _deduplicate_close(crossings, tol=1e-10)


def extract_two_method_curves(
    df: pd.DataFrame,
    value_col: str,
    x_col: str = "split_frac",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns x, y_ss, y_ps on the common x-grid.
    """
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
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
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
        ps_avg_width = np.nan

        if len(selected_full) > 0:
            ps_best_values = []
            ps_width_values = []

            for c in selected_full:
                eps_ps = ps_dme_radius(
                    n_full=len(calib[c]),
                    K_total=K_total,
                    selected_size=len(selected_full),
                    delta=delta,
                    tau=tau,
                )
                if np.isfinite(eps_ps):
                    ps_width_values.append(float(eps_ps))

                x_star = guaranteed_kpi_from_lower_band(
                    inference_samples=calib[c],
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
                width_rows.append({
                    "trial": trial,
                    "split_frac": float(frac),
                    "method": "SS-DME",
                    "avg_band_width": np.nan,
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
                width_rows.append({
                    "trial": trial,
                    "split_frac": float(frac),
                    "method": "SS-DME",
                    "avg_band_width": np.nan,
                })
                continue

            ss_best_values = []
            ss_width_values = []

            for c in selected_split:
                eps_ss = ss_dme_radius(
                    n_eval=len(inf_dict[c]),
                    K_total=K_total,
                    selected_size=len(selected_split),
                    delta=delta,
                )
                if np.isfinite(eps_ss):
                    ss_width_values.append(float(eps_ss))

                x_star = guaranteed_kpi_from_lower_band(
                    inference_samples=inf_dict[c],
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
        "Best guaranteed buffer occupancy"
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
    plt.ylabel("Confidence-band width")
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
        description="Run O-RAN best guaranteed KPI and band width vs split ratio for SS-DME and PS-DME."
    )
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs_best_guaranteed_kpi_vs_split",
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

    # Needed only if CSVs are headerless
    parser.add_argument("--slice_id_col", type=int, default=None)
    parser.add_argument("--timestamp_col", type=int, default=None)
    parser.add_argument("--dl_buffer_col", type=int, default=None)

    parser.add_argument("--num_trials", type=int, default=100)
    parser.add_argument("--selection_top_m", type=int, default=6)
    parser.add_argument(
        "--calib_fraction",
        type=float,
        default=0.30,
        help="Fraction of available observations used as the calibration dataset.",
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

    split_fracs = parse_float_list(args.split_fracs)

    df_best, df_width = run_experiment_vs_split(
        observations=observations,
        num_trials=args.num_trials,
        gamma_target=args.gamma_target,
        M=args.selection_top_m,
        delta=args.delta,
        calib_fraction=args.calib_fraction,
        split_fracs=split_fracs,
        tau=args.tau,
        seed=args.seed,
    )

    best_csv_path = output_dir / "oran_best_guaranteed_kpi_vs_split.csv"
    best_pdf_path = output_dir / "oran_best_guaranteed_kpi_vs_split.pdf"

    width_csv_path = output_dir / "oran_band_width_vs_split.csv"
    width_pdf_path = output_dir / "oran_band_width_vs_split.pdf"

    json_path = output_dir / "oran_best_guaranteed_kpi_vs_split_summary.json"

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

    # -------------------------------------------------------------
    # Crossings: best guaranteed KPI figure
    # -------------------------------------------------------------
    x_best, y_best_ss, y_best_ps = extract_two_method_curves(
        df_best,
        value_col="best_guaranteed_kpi",
        x_col="split_frac",
    )
    best_crossings = find_piecewise_linear_crossings(x_best, y_best_ss, y_best_ps)

    # -------------------------------------------------------------
    # Crossings: band-width figure
    # -------------------------------------------------------------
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
        "n_configurations": int(len(observations)),
        "configurations": sorted(list(observations.keys())),
        "num_trials": int(args.num_trials),
        "selection_top_m": int(args.selection_top_m),
        "calib_fraction": float(args.calib_fraction),
        "delta": float(args.delta),
        "gamma_target": float(args.gamma_target),
        "target_probability": float(1.0 - args.gamma_target),
        "tau": float(args.tau),
        "scenario_root": args.scenario_root,
        "slice_id": int(args.slice_id),
        "block_size_timestamps": int(args.block_size_timestamps),
        "split_fracs": split_fracs,
        "metric_definition": (
            "For each selected configuration k, X*_k is the KPI at which the lower CDF band "
            "first reaches 1-gamma; the reported best guaranteed KPI is min_{k in K_sel} X*_k."
        ),
        "width_definition": (
            "Average confidence-band width means the average DKW/e-value radius epsilon_k "
            "across the selected configurations, averaged again over trials."
        ),
        "best_guaranteed_kpi_crossings": best_crossings,
        "band_width_crossings": width_crossings,
        "ss_dme_note": (
            "SS-DME uses a split of the calibration dataset: a fraction split_frac "
            "for selection and the remainder for inference."
        ),
        "ps_dme_note": (
            "PS-DME uses the full calibration dataset for both selection and inference; "
            "therefore its curve is flat as a function of split ratio."
        ),
        "lower_is_better_for_best_guaranteed_kpi": True,
        "lower_is_better_for_band_width": True,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[ok] Prepared {len(observations)} configurations.")
    print(f"[ok] Wrote: {best_pdf_path.resolve()}")
    print(f"[ok] Wrote: {best_csv_path.resolve()}")
    print(f"[ok] Wrote: {width_pdf_path.resolve()}")
    print(f"[ok] Wrote: {width_csv_path.resolve()}")
    print(f"[ok] Wrote: {json_path.resolve()}")


if __name__ == "__main__":
    main()