#!/usr/bin/env python3
"""
Post-selection confidence bands for latency CDFs from real server logs.

COMPARE MULTIPLE e-calibrators, shown as "Power (tau=...)".

All epsilons computed EXACTLY via your draft:
  eps_j(f) = sqrt( (1/(2 n_j)) * log( 2 / f^{-1}( K/(delta |S|) ) ) )

Outputs:
  - fcp_density.pdf (tau=1/2 only, backward-compatible)
  - cdf_band_representative.pdf (tau=1/2 only)
  - fcp_density_latency.pdf (ALL in CAL_ORDER on ONE axis)
  - cdf_band_compare_calibrators.pdf (ONE axis, overlaid bands, with your custom draw order)
  - selected_configs_rep0.csv (includes eps/fail per calibrator)

Data:
  Expects combined-log-format lines at: data_dir/logfiles.log

KPI:
  response_time = last integer on line (assumed ms)

Proxy failure:
  sup_x |F_hold(x) - F_cal(x)| > eps  on union grid.
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Callable

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt


# ----------------------------
# Matplotlib: LaTeX-like fonts (no LaTeX install needed)
# ----------------------------
def set_paper_rcparams() -> None:
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# ----------------------------
# Log parsing
# ----------------------------
LOG_RE = re.compile(
    r'^(\S+)\s+-\s+-\s+\[([^\]]+)\]\s+"(?P<method>[A-Z]+)\s+(?P<path>\S+)\s+HTTP/[^"]+"\s+'
    r'(?P<status>\d{3})\s+(?P<bytes>\d+)\s+"(?P<ref>[^"]*)"\s+"(?P<ua>[^"]*)"\s+(?P<rt>\d+)\s*$'
)


def parse_log_file_to_df(path: str) -> pd.DataFrame:
    rows = []
    bad = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\n")
            m = LOG_RE.match(line)
            if not m:
                bad += 1
                continue
            method = m.group("method")
            pth = m.group("path")
            rt = float(m.group("rt"))
            rows.append({"config": f"{method} {pth}", "response_time": rt})

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(
            "Parsed zero rows. The log regex didn't match your file. "
            f"Skipped lines: {bad}."
        )
    print(f"[info] Parsed {len(df)} rows from log. Skipped {bad} non-matching lines.")
    return df


# ----------------------------
# CDF helpers
# ----------------------------
def ecdf_at_points(sorted_y: np.ndarray, x: np.ndarray) -> np.ndarray:
    n = sorted_y.size
    if n == 0:
        return np.zeros_like(x, dtype=float)
    return np.searchsorted(sorted_y, x, side="right") / n


# ----------------------------
# Power e-calibrators (including tau=1/2)
# ----------------------------
def finv_power(t: float, tau: float) -> float:
    """Generalised inverse of the power e-calibrator from the paper.

    Paper (eq. power_e-calibrator): f_tau(p) = (1 - tau) * p^{-tau}, tau in (0, 1).
    Generalised inverse: f^{-1}(t) = ((1 - tau) / t)^{1/tau}.
    """
    t = float(max(t, 1e-300))
    tau = float(np.clip(tau, 1e-9, 1.0 - 1e-9))
    return float(np.clip(((1.0 - tau) / t) ** (1.0 / tau), 0.0, 1.0))


def epsilon_from_finv(
    n_j: int,
    K: int,
    S_size: int,
    delta: float,
    finv: Callable[[float], float],
) -> float:
    """
    Implements your Eq. (width_general):
      eps = sqrt( (1/(2 n_j)) * log( 2 / f^{-1}( K/(delta |S|) ) ) )
    """
    if n_j <= 0:
        return float("inf")

    S_size = max(int(S_size), 1)
    t = float(K / (delta * S_size))
    u = float(finv(t))

    # Safety: u should be in [0,1].
    u = float(np.clip(u, 1e-300, 1.0))

    inside = 2.0 / u
    inside = max(inside, 1.0)  # keep log nonnegative
    return float(np.sqrt((1.0 / (2.0 * n_j)) * np.log(inside)))


# -----------------------------------------------------------------------------
# Calibrators
# -----------------------------------------------------------------------------
# IMPORTANT:
# - CAL_ORDER controls which calibrators are included AND the order used in:
#   (i) the main loop, (ii) density overlay plots, (iii) legend ordering.
# - For the *band overlay draw order*, we will use a separate explicit list
#   inside plot_representative_band_overlay_calibrators as requested.
CAL_ORDER = [
    ("pow1100", 1.0 / 100.0),
    ("pow12",   1.0 / 2.0),
    ("pow13",   1.0 / 3.0),
]

CALIBRATORS: Dict[str, Dict[str, object]] = {
    "pow1100": {
        "tau": 1.0 / 100.0,
        "title": r"Power ($\tau=\frac{1}{100}$)",
        "finv": lambda t: finv_power(t, tau=1.0 / 100.0),
    },
    "pow13": {
        "tau": 1.0 / 3.0,
        "title": r"Power ($\tau=\frac{1}{3}$)",
        "finv": lambda t: finv_power(t, tau=1.0 / 3.0),
    },
    "pow12": {
        "tau": 1.0 / 2.0,
        # IMPORTANT: this is the old sqrt calibrator, but named as tau=1/2.
        "title": r"Power ($\tau=\frac{1}{2}$)",
        "finv": lambda t: finv_power(t, tau=1.0 / 2.0),
    },
    # keep available if you want later
    "pow23": {
        "tau": 2.0 / 3.0,
        "title": r"Power ($\tau=\frac{2}{3}$)",
        "finv": lambda t: finv_power(t, tau=2.0 / 3.0),
    },
}


# ----------------------------
# Proxy failure test
# ----------------------------
def proxy_failure_vs_holdout(y_cal: np.ndarray, y_hold: np.ndarray, eps: float) -> bool:
    y_cal = np.asarray(y_cal, dtype=float)
    y_hold = np.asarray(y_hold, dtype=float)
    y_cal = y_cal[np.isfinite(y_cal)]
    y_hold = y_hold[np.isfinite(y_hold)]

    if y_cal.size == 0 or y_hold.size == 0:
        return True

    cal_s = np.sort(y_cal)
    hold_s = np.sort(y_hold)

    grid = np.unique(np.concatenate([cal_s, hold_s]))
    F_cal = ecdf_at_points(cal_s, grid)
    F_hold = ecdf_at_points(hold_s, grid)

    sup = float(np.max(np.abs(F_hold - F_cal)))
    return sup > eps


# ----------------------------
# Experiment core
# ----------------------------
@dataclass
class SelectedBand:
    config: str
    y_cal: np.ndarray
    y_hold: np.ndarray
    eps: float
    fail: bool
    mean_cal: float


def pick_fixed_candidate_set(df: pd.DataFrame, K: int, min_total: int) -> List[str]:
    counts = df["config"].value_counts()
    eligible = counts[counts >= min_total]
    if eligible.empty:
        raise RuntimeError(f"No configs have total count >= min_total={min_total}. Lower --min_total.")
    candidates = eligible.index[:K].tolist()
    if len(candidates) < K:
        print(f"[warn] Only {len(candidates)} configs satisfy min_total; using K={len(candidates)}.")
    return candidates


def one_replication_fixedK_multi_calibrators(
    df: pd.DataFrame,
    candidates: List[str],
    M: int,
    delta: float,
    cal_frac: float,
    rng: np.random.Generator,
    calibrator_keys: List[str],
) -> Tuple[Dict[str, float], Dict[str, List[SelectedBand]]]:
    K = len(candidates)

    d0 = df[df["config"].isin(candidates)][["config", "response_time"]].copy()
    d0["response_time"] = pd.to_numeric(d0["response_time"], errors="coerce")
    d0 = d0[np.isfinite(d0["response_time"])].copy()

    n = len(d0)
    if n < 10:
        raise RuntimeError("Not enough rows after restricting to candidate set.")

    idx = np.arange(n)
    rng.shuffle(idx)

    n_cal = int(np.floor(cal_frac * n))
    n_cal = max(n_cal, 1)  # avoid empty calibration
    cal_idx = idx[:n_cal]
    hold_idx = idx[n_cal:]

    d_cal = d0.iloc[cal_idx]
    d_hold = d0.iloc[hold_idx]

    means_series = d_cal.groupby("config")["response_time"].mean()
    means: Dict[str, float] = {c: float(means_series.get(c, np.inf)) for c in candidates}

    finite = [(c, m) for c, m in means.items() if np.isfinite(m)]
    finite.sort(key=lambda t: t[1])
    S = [c for c, _ in finite[: min(M, len(finite))]]
    S_size = len(S)

    cal_groups = {c: g["response_time"].to_numpy() for c, g in d_cal.groupby("config")}
    hold_groups = {c: g["response_time"].to_numpy() for c, g in d_hold.groupby("config")}

    fcp_by_cal: Dict[str, float] = {}
    bands_by_cal: Dict[str, List[SelectedBand]] = {}

    for key in calibrator_keys:
        finv = CALIBRATORS[key]["finv"]  # type: ignore
        selected_bands: List[SelectedBand] = []
        fails = 0

        for c in S:
            y_cal = cal_groups.get(c, np.array([], dtype=float))
            y_hold = hold_groups.get(c, np.array([], dtype=float))

            eps = epsilon_from_finv(n_j=y_cal.size, K=K, S_size=S_size, delta=delta, finv=finv)
            fail = proxy_failure_vs_holdout(y_cal=y_cal, y_hold=y_hold, eps=eps)
            fails += int(fail)

            selected_bands.append(
                SelectedBand(
                    config=c,
                    y_cal=y_cal,
                    y_hold=y_hold,
                    eps=eps,
                    fail=fail,
                    mean_cal=means[c],
                )
            )

        fcp_by_cal[key] = fails / max(S_size, 1)
        bands_by_cal[key] = selected_bands

    return fcp_by_cal, bands_by_cal


# ----------------------------
# Plotting helpers
# ----------------------------
def plot_fcp_density_single(outpath_pdf: str, fcps: np.ndarray, delta: float, show: bool) -> None:
    fcps = np.asarray(fcps, dtype=float)
    fcps = fcps[np.isfinite(fcps)]

    fig, ax = plt.subplots(figsize=(6.8, 4.0))

    try:
        import seaborn as sns  # type: ignore
        sns.kdeplot(
            fcps,
            ax=ax,
            fill=True,
            clip=(0.0, 1.0),
            cut=0,
            bw_adjust=1.0,
            warn_singular=False,
        )
    except Exception:
        hist, edges = np.histogram(fcps, bins=40, range=(0.0, 1.0), density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax.fill_between(centers, 0.0, hist, alpha=0.25)
        ax.plot(centers, hist, linewidth=2.0)

    ax.axvline(delta, linestyle="--", linewidth=2.0, color="black")
    ax.set_xlabel("FCP")
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(outpath_pdf, format="pdf", bbox_inches="tight", pad_inches=0.02)
    if show:
        plt.show()
    plt.close(fig)


def plot_fcp_density_overlay_calibrators(
    outpath_pdf: str,
    fcps_by_cal: Dict[str, np.ndarray],
    delta: float,
    show: bool,
    fcp_xlim: Optional[Tuple[float, float]] = None,
    bw_adjust: float = 1.0,
) -> None:
    import seaborn as sns  # type: ignore

    # Distinct colors (so tau=1/100 doesn't collide with others)
    colors = {
        "pow1100": "#2ca02c",  # purple
        "pow12":   "#1f77b4",  # blue
        "pow13":   "#d62728",  # red
        "pow23":   "#2ca02c",  # green (unused unless you add to CAL_ORDER)
    }

    keys = [k for k, _ in CAL_ORDER]

    all_fcps = np.concatenate([np.asarray(fcps_by_cal[k], float) for k in keys])
    all_fcps = all_fcps[np.isfinite(all_fcps)]
    if all_fcps.size == 0:
        all_fcps = np.array([0.0])

    if fcp_xlim is None:
        q995 = float(np.quantile(all_fcps, 0.995))
        x_hi = min(1.0, max(delta * 1.8, q995 * 1.25, 0.12))
        xlim_use = (0.0, x_hi)
    else:
        xlim_use = (float(fcp_xlim[0]), float(fcp_xlim[1]))

    fig, ax = plt.subplots(figsize=(6.8, 4.0))

    kde_lines = []
    all_zero_by_key: Dict[str, bool] = {}

    for key in keys:
        raw = np.asarray(fcps_by_cal[key], dtype=float)
        raw = raw[np.isfinite(raw)]
        if raw.size < 2:
            continue

        all_zero_by_key[key] = bool(np.all(raw == 0.0))
        data = raw

        if float(np.var(data)) < 1e-16:
            data = np.clip(np.concatenate([data, data + 1e-12]), 0.0, 1.0)

        n_before = len(ax.lines)

        sns.kdeplot(
            data,
            ax=ax,
            bw_adjust=bw_adjust,
            cut=0,
            clip=(0.0, 1.0),
            fill=True,
            alpha=0.18,
            linewidth=2.6,
            color=colors[key],
            label=CALIBRATORS[key]["title"],  # type: ignore
            warn_singular=False,
            gridsize=512,
        )

        new_lines = ax.lines[n_before:]
        if len(new_lines) > 0:
            kde_lines.extend(new_lines)

    ax.axvline(delta, linestyle="--", linewidth=2.8, color="black", label=r"$\delta$")

    ax.set_xlim(*xlim_use)
    ax.set_xlabel("FCP")
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.25)

    xs_exclude = max(1e-6, 0.01 * xlim_use[1])
    y_pool = []
    for ln in kde_lines:
        x = np.asarray(ln.get_xdata(), float)
        y = np.asarray(ln.get_ydata(), float)
        m = np.isfinite(x) & np.isfinite(y) & (x >= xs_exclude) & (x <= xlim_use[1])
        if np.any(m):
            y_pool.append(y[m])

    if len(y_pool) > 0:
        ycat = np.concatenate(y_pool)
        y_cap = float(np.quantile(ycat, 0.995))
        ax.set_ylim(0.0, max(1e-6, 1.05 * y_cap))

    # OPTIONAL manual overrides
    # ax.set_ylim(0, 50)
    # ax.set_xlim(0, 0.11)

    y_top = ax.get_ylim()[1]
    x0_base = 0.0
    dx = 0.004 * (ax.get_xlim()[1] - ax.get_xlim()[0])
    offsets = np.linspace(-dx, dx, max(1, len(keys)))

    for i, key in enumerate(keys):
        if not all_zero_by_key.get(key, False):
            continue
        y_tip = 0.90 * y_top
        x0 = x0_base + offsets[i]
        ax.annotate(
            "",
            xy=(x0, y_tip),
            xytext=(x0, 0.0),
            arrowprops=dict(arrowstyle="-|>", lw=3.0, color=colors[key], alpha=0.95),
            zorder=10,
            clip_on=False,
        )

    handles, labels = ax.get_legend_handles_labels()
    hl = {lab: han for han, lab in zip(handles, labels)}
    desired = [CALIBRATORS[k]["title"] for k in keys] + [r"$\delta$"]  # type: ignore
    ax.legend(
        [hl[d] for d in desired if d in hl],
        [d for d in desired if d in hl],
        frameon=True,
        loc="upper right",
    )

    fig.tight_layout()
    fig.savefig(outpath_pdf, format="pdf", bbox_inches="tight", pad_inches=0.02)
    if show:
        plt.show()
    plt.close(fig)


def plot_representative_band(
    outpath_pdf: str,
    sb: SelectedBand,
    show: bool,
    xlim: Optional[Tuple[float, float]],
    ylim: Optional[Tuple[float, float]],
) -> None:
    y_cal = np.sort(sb.y_cal.astype(float))
    y_hold = np.sort(sb.y_hold.astype(float))
    grid = np.unique(np.concatenate([y_cal, y_hold]))
    F_cal = ecdf_at_points(y_cal, grid)
    F_hold = ecdf_at_points(y_hold, grid)

    L = np.clip(F_cal - sb.eps, 0.0, 1.0)
    U = np.clip(F_cal + sb.eps, 0.0, 1.0)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.fill_between(grid, L, U, alpha=0.25, label="Post-selection band")
    ax.plot(grid, F_cal, linewidth=2.2, color="black", label=r"$\widehat F$ (calibration)")
    ax.plot(grid, F_hold, linewidth=2.2, linestyle="--", color="black", label=r"$\widehat F$ (holdout)")

    ax.set_xlabel("Response time (ms)")
    ax.set_ylabel("CDF")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, alpha=0.25)

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    fig.tight_layout()
    fig.savefig(outpath_pdf, format="pdf", bbox_inches="tight", pad_inches=0.02)
    if show:
        plt.show()
    plt.close(fig)


def plot_representative_band_overlay_calibrators(
    outpath_pdf: str,
    sb_by_cal: Dict[str, SelectedBand],
    show: bool,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
) -> None:
    """
    ONE axis:
      - plot F_cal and F_hold once
      - overlay bands (eps differs by calibrator)
      - CUSTOM DRAW ORDER (first drawn -> last drawn / on top):
            1/100  then  1/2  then  1/3
    """
    colors = {
        "pow1100": "#2ca02c",  # purple
        "pow12":   "#1f77b4",  # blue
        "pow13":   "#d62728",  # red
        "pow23":   "#2ca02c",  # green (unused unless you add to CAL_ORDER)
    }

    # Reference ECDFs (identical across calibrators)
    sb_ref = sb_by_cal["pow12"]  # tau=1/2
    y_cal = np.sort(sb_ref.y_cal.astype(float))
    y_hold = np.sort(sb_ref.y_hold.astype(float))
    grid = np.unique(np.concatenate([y_cal, y_hold]))
    F_cal = ecdf_at_points(y_cal, grid)
    F_hold = ecdf_at_points(y_hold, grid)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))

    # --- Draw bands in YOUR requested order ---
    band_handles: Dict[str, object] = {}
    band_labels: Dict[str, str] = {}

    draw_order = ["pow1100", "pow12", "pow13"]  # first drawn -> last drawn (on top)
    draw_order = [k for k in draw_order if k in sb_by_cal]  # safety

    for key in draw_order:
        eps = sb_by_cal[key].eps
        L = np.clip(F_cal - eps, 0.0, 1.0)
        U = np.clip(F_cal + eps, 0.0, 1.0)

        label = f"{CALIBRATORS[key]['title']}  ($\\varepsilon={eps:.3f}$)"  # type: ignore
        h = ax.fill_between(
            grid, L, U,
            alpha=0.18,
            color=colors[key],
            label=label,
        )
        band_handles[key] = h
        band_labels[key] = label

    # --- Plot ECDF lines (on top) ---
    h_cal, = ax.plot(grid, F_cal, linewidth=2.2, color="black", label=r"$\widehat F$ (calibration)")
    h_hold, = ax.plot(grid, F_hold, linewidth=2.2, linestyle="--", color="black", label=r"$\widehat F$ (holdout)")

    ax.set_xlabel("Response time (ms)")
    ax.set_ylabel("CDF")
    ax.grid(True, alpha=0.25)

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    # --- Legend in the SAME order as bands ---
    legend_handles = [band_handles[k] for k in draw_order]
    legend_labels = [band_labels[k] for k in draw_order]
    legend_handles += [h_cal, h_hold]
    legend_labels += [r"$\widehat F$ (calibration)", r"$\widehat F$ (holdout)"]

    ax.legend(legend_handles, legend_labels, loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(outpath_pdf, format="pdf", bbox_inches="tight", pad_inches=0.02)
    if show:
        plt.show()
    plt.close(fig)


# ----------------------------
# Main
# ----------------------------
def main() -> None:
    set_paper_rcparams()

    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data/server_logs", help="Folder containing logfiles.log")
    ap.add_argument("--logfile", type=str, default="logfiles.log", help="Log filename within data_dir")

    ap.add_argument("--K", type=int, default=30, help="Fixed number of candidate configurations")
    ap.add_argument("--M", type=int, default=12, help="Number of selected configurations")
    ap.add_argument("--delta", type=float, default=0.1, help="Target FCR level (paper delta)")
    ap.add_argument("--min_total", type=int, default=200, help="Min total samples per config to be eligible")

    ap.add_argument("--cal_frac", type=float, default=0.3, help="Calibration fraction (holdout = 1 - cal_frac)")
    ap.add_argument("--reps", type=int, default=300, help="Number of random splits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default="outputs_post_selection_cdf", help="Output directory")

    ap.add_argument("--show", action="store_true", help="Display figures interactively")
    ap.add_argument("--xlim", type=float, nargs=2, default=None, metavar=("XMIN", "XMAX"))
    ap.add_argument("--ylim", type=float, nargs=2, default=None, metavar=("YMIN", "YMAX"))

    ap.add_argument("--min_cal_for_compare", type=int, default=30,
                    help="Pick representative config with small n_cal but >= this value for clearer comparison.")

    ap.add_argument("--fcp_xlim", type=float, nargs=2, default=None, metavar=("XMIN", "XMAX"),
                    help="Optional x-limits for FCP density plot (overlay). Default is auto-zoom near 0.")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    log_path = os.path.join(args.data_dir, args.logfile)
    if not os.path.exists(log_path):
        raise FileNotFoundError(f"Could not find log file at: {log_path}")

    df = parse_log_file_to_df(log_path)

    candidates = pick_fixed_candidate_set(df, K=args.K, min_total=args.min_total)
    K_fixed = len(candidates)
    df = df[df["config"].isin(candidates)].copy()
    print(f"[info] Fixed candidate set size K={K_fixed} (min_total={args.min_total}).")

    rng = np.random.default_rng(args.seed)

    calibrator_keys = [k for k, _ in CAL_ORDER]
    print("[debug] calibrator_keys =", calibrator_keys)
    print("[debug] titles =", [CALIBRATORS[k]["title"] for k in calibrator_keys])  # type: ignore

    fcps_by_cal: Dict[str, List[float]] = {k: [] for k in calibrator_keys}
    rep0_bands_by_cal: Optional[Dict[str, List[SelectedBand]]] = None

    for r in range(args.reps):
        fcp_dict, bands_dict = one_replication_fixedK_multi_calibrators(
            df=df,
            candidates=candidates,
            M=args.M,
            delta=args.delta,
            cal_frac=args.cal_frac,
            rng=rng,
            calibrator_keys=calibrator_keys,
        )

        for k in calibrator_keys:
            fcps_by_cal[k].append(float(fcp_dict[k]))

        if r == 0:
            rep0_bands_by_cal = bands_dict

        if (r + 1) % max(1, args.reps // 10) == 0:
            msg = " | ".join([f"{k}: {np.mean(fcps_by_cal[k]):.4f}" for k in calibrator_keys])
            print(f"[info] rep {r+1:4d}/{args.reps}: mean FCP so far = {msg}")

    fcps_by_cal_arr: Dict[str, np.ndarray] = {k: np.asarray(v, dtype=float) for k, v in fcps_by_cal.items()}

    print("\n========== Summary (by calibrator) ==========")
    print(f"K={K_fixed}, M={args.M}, delta={args.delta}, min_total={args.min_total}, cal_frac={args.cal_frac}, reps={args.reps}")
    for k in calibrator_keys:
        arr = fcps_by_cal_arr[k]
        print(f"[{k}] mean FCP = {arr.mean():.4f} | median = {np.median(arr):.4f} | frac(FCP > delta) = {np.mean(arr > args.delta):.4f}")

    # Backward-compatible single density (tau=1/2 only)
    fcp_pdf = os.path.join(args.out_dir, "fcp_density.pdf")
    plot_fcp_density_single(fcp_pdf, fcps_by_cal_arr["pow12"], args.delta, show=args.show)
    print(f"[saved] {fcp_pdf}")

    # Overlay density (all in CAL_ORDER)
    fcp_pdf = os.path.join(args.out_dir, "fcp_density_latency.pdf")
    plot_fcp_density_overlay_calibrators(
        outpath_pdf=fcp_pdf,
        fcps_by_cal=fcps_by_cal_arr,
        delta=args.delta,
        show=args.show,
        fcp_xlim=tuple(args.fcp_xlim) if getattr(args, "fcp_xlim", None) is not None else None,
    )
    print(f"[saved] {fcp_pdf}")

    # Representative band plots
    if rep0_bands_by_cal is not None and rep0_bands_by_cal["pow12"]:
        rep0_sorted = sorted(rep0_bands_by_cal["pow12"], key=lambda sb: (-sb.y_hold.size, -sb.y_cal.size))
        rep_band = rep0_sorted[0]

        band_pdf = os.path.join(args.out_dir, "cdf_band_representative.pdf")
        plot_representative_band(
            band_pdf,
            rep_band,
            show=args.show,
            xlim=tuple(args.xlim) if args.xlim is not None else None,
            ylim=tuple(args.ylim) if args.ylim is not None else None,
        )
        print(f"[saved] {band_pdf}")

        cand = [sb for sb in rep0_bands_by_cal["pow12"] if sb.y_cal.size >= args.min_cal_for_compare]
        sb_ref = sorted(cand, key=lambda sb: (sb.y_cal.size, -sb.y_hold.size))[0] if cand else rep_band
        config_star = sb_ref.config

        sb_by_cal: Dict[str, SelectedBand] = {}
        for k in calibrator_keys:
            sb_by_cal[k] = next(sb for sb in rep0_bands_by_cal[k] if sb.config == config_star)

        print("\n[debug] Representative config for overlay:", config_star)
        for k in calibrator_keys:
            sbk = sb_by_cal[k]
            print(f"  {CALIBRATORS[k]['title']}: n_cal={sbk.y_cal.size}, eps={sbk.eps:.6f}, fail={sbk.fail}")  # type: ignore

        band_comp_pdf = os.path.join(args.out_dir, "cdf_band_compare_calibrators.pdf")
        plot_representative_band_overlay_calibrators(
            band_comp_pdf,
            sb_by_cal=sb_by_cal,
            show=args.show,
            xlim=tuple(args.xlim) if args.xlim is not None else None,
            ylim=tuple(args.ylim) if args.ylim is not None else None,
        )
        print(f"[saved] {band_comp_pdf}")

        # export rep0 table
        rows = []
        lookup: Dict[str, Dict[str, SelectedBand]] = {k: {sb.config: sb for sb in rep0_bands_by_cal[k]} for k in calibrator_keys}
        for sb0 in rep0_bands_by_cal["pow12"]:
            row = {
                "config": sb0.config,
                "n_cal": int(sb0.y_cal.size),
                "n_hold": int(sb0.y_hold.size),
                "mean_cal": float(sb0.mean_cal),
                "mean_hold": float(np.mean(sb0.y_hold)) if sb0.y_hold.size else np.nan,
            }
            for k in calibrator_keys:
                sbk = lookup[k][sb0.config]
                row[f"eps_{k}"] = float(sbk.eps)
                row[f"fail_{k}"] = int(sbk.fail)
            rows.append(row)

        out_csv = os.path.join(args.out_dir, "selected_configs_rep0.csv")
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[saved] {out_csv}")

    print("\nDone.")


if __name__ == "__main__":
    main()