#!/usr/bin/env python3
"""
Post-selection confidence bands for latency CDFs from real server logs.

Implements:
  - Fixed candidate set size K across repetitions (theory-aligned).
  - Large holdout by default (cal_frac=0.3).
  - Paper-ready plotting:
      * no titles
      * LaTeX-like fonts (Computer Modern via mathtext; no LaTeX install required)
      * PDF outputs
      * optional interactive display (--show)
      * FCP shown as smooth density (seaborn if available; fallbacks otherwise)
      * CDF band plot with optional zoomed inset "magnifier" on the SAME plot (--inset ...)

Data:
  Expects combined-log-format lines at: data_dir/logfiles.log
  Example line (from user):
    233.223.117.90 - - [27/Dec/2037:12:00:00 +0530] "DELETE /usr/admin HTTP/1.0" 502 4963 "-" "UA..." 45

Config j:
  j = (METHOD, PATH), e.g. "GET /usr/admin"

KPI:
  response_time = last integer on line (assumed ms)
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

from matplotlib.patches import Rectangle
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
        "mathtext.fontset": "cm",          # Computer Modern mathtext
        "axes.unicode_minus": False,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
        "pdf.fonttype": 42,                # embed TrueType fonts in PDF
        "ps.fonttype": 42,
    })


# ----------------------------
# Log parsing (matches your example lines)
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


def _finv_power(t: float, tau: float) -> float:
    """Generalised inverse of power e-calibrator f_tau(p) = (1-tau)*p^{-tau}."""
    t = float(max(t, 1e-300))
    tau = float(np.clip(tau, 1e-9, 1.0 - 1e-9))
    return float(np.clip(((1.0 - tau) / t) ** (1.0 / tau), 0.0, 1.0))


def _optimal_tau(K: int, S_size: int, delta: float) -> float:
    """Optimal power-calibrator parameter tau* (Corollary 1 of paper)."""
    from scipy.special import lambertw
    arg = float(np.clip(-delta * S_size / (np.e * K), -1.0 / np.e + 1e-15, -1e-300))
    w = float(np.real(lambertw(arg, k=-1)))
    return float(np.clip(-1.0 / w, 1e-9, 1.0 - 1e-9))


def epsilon_ps_dme(n_j: int, K: int, S_size: int, delta: float, tau: float = None) -> float:
    """PS-DME band half-width (paper eq. width_general_new).

    eps_k = sqrt( (1/(2n_j)) * log( 2 / f^{-1}(K / (delta * |K_sel|)) ) )

    If tau is None the optimal tau* from Corollary 1 is used.
    """
    if n_j <= 0:
        return float("inf")
    K = max(int(K), 1)
    S_size = max(int(S_size), 1)
    delta = float(np.clip(delta, 1e-12, 1.0 - 1e-12))
    if tau is None:
        tau = _optimal_tau(K=K, S_size=S_size, delta=delta)
    finv = _finv_power(K / (delta * S_size), tau)
    finv = float(np.clip(finv, 1e-300, 1.0))
    return float(np.sqrt((1.0 / (2.0 * n_j)) * np.log(2.0 / finv)))


def proxy_failure_vs_holdout(y_cal: np.ndarray, y_hold: np.ndarray, eps: float) -> bool:
    """
    Proxy failure if sup_x |F_hold(x) - F_cal(x)| > eps (evaluated on union grid).
    """
    y_cal = np.asarray(y_cal, dtype=float)
    y_hold = np.asarray(y_hold, dtype=float)
    y_cal = y_cal[np.isfinite(y_cal)]
    y_hold = y_hold[np.isfinite(y_hold)]

    if y_cal.size == 0 or y_hold.size == 0:
        return True  # conservative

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
    """
    Choose a FIXED set of K candidate configs once from the full dataset.
    We require total count >= min_total to avoid tiny groups.
    """
    counts = df["config"].value_counts()
    eligible = counts[counts >= min_total]
    if eligible.empty:
        raise RuntimeError(
            f"No configs have total count >= min_total={min_total}. Lower --min_total."
        )

    candidates = eligible.index[:K].tolist()
    if len(candidates) < K:
        print(f"[warn] Only {len(candidates)} configs satisfy min_total; using K={len(candidates)}.")
    return candidates


def one_replication_fixedK(
    df: pd.DataFrame,
    candidates: List[str],
    M: int,
    delta: float,
    cal_frac: float,
    rng: np.random.Generator,
) -> Tuple[float, List[SelectedBand]]:
    """
    One random split + selection + band construction using fixed candidates (K fixed).
    """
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

    selected_bands: List[SelectedBand] = []
    fails = 0

    for c in S:
        y_cal = cal_groups.get(c, np.array([], dtype=float))
        y_hold = hold_groups.get(c, np.array([], dtype=float))
        eps = epsilon_ps_dme(n_j=y_cal.size, K=K, S_size=S_size, delta=delta)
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

    fcp = fails / max(S_size, 1)
    return fcp, selected_bands


# ----------------------------
# Plotting helpers
# ----------------------------
def _try_density_plot(ax, data: np.ndarray) -> None:
    """
    Continuous density plot:
      - prefer seaborn.kdeplot
      - else scipy.stats.gaussian_kde
      - else smoothed histogram
    """
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if data.size < 5:
        ax.hist(data, bins=10, density=True)
        return

    # seaborn kde
    try:
        import seaborn as sns  # type: ignore

        sns.kdeplot(
            data,
            ax=ax,
            fill=True,
            clip=(0.0, 1.0),  # <-- IMPORTANT: truncate support
            bw_adjust=1.0,
            cut=0,  # <-- no extension beyond data range
        )

        ax.set_xlim(left=0.0)  # <-- hard lower bound
        return
    except Exception:
        pass

    # scipy kde
    try:
        from scipy.stats import gaussian_kde  # type: ignore
        kde = gaussian_kde(data)
        xs = np.linspace(np.min(data), np.max(data), 400)
        ys = kde(xs)
        ax.fill_between(xs, 0.0, ys, alpha=0.25)
        ax.plot(xs, ys, linewidth=2.0)
        return
    except Exception:
        pass

    # fallback: smoothed histogram
    hist, edges = np.histogram(data, bins=25, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    k = 5
    kernel = np.ones(k) / k
    smooth = np.convolve(hist, kernel, mode="same")
    ax.fill_between(centers, 0.0, smooth, alpha=0.25)
    ax.plot(centers, smooth, linewidth=2.0)


def plot_fcp_density(outpath_pdf: str, fcps: np.ndarray, delta: float, show: bool) -> None:
    fig, ax = plt.subplots()
    _try_density_plot(ax, fcps)
    ax.axvline(delta, linestyle="--", linewidth=2.0)
    ax.set_xlabel("FCP")
    ax.set_ylabel("Density")
    # no title
    fig.tight_layout()
    fig.savefig(outpath_pdf, format="pdf")
    if show:
        plt.show()
    plt.close(fig)


def _apply_zoom(ax, xlim: Optional[Tuple[float, float]], ylim: Optional[Tuple[float, float]]) -> None:
    if xlim is not None:
        ax.set_xlim(xlim[0], xlim[1])
    if ylim is not None:
        ax.set_ylim(ylim[0], ylim[1])


def plot_representative_band(
    outpath_pdf: str,
    sb: SelectedBand,
    show: bool,
    xlim: Optional[Tuple[float, float]],
    ylim: Optional[Tuple[float, float]],
    inset: bool,
    inset_xlim: Optional[Tuple[float, float]],
    inset_ylim: Optional[Tuple[float, float]],
    inset_q: Tuple[float, float],
    inset_loc: str,   # ignored; we force bottom right
    inset_zoom: float,
) -> None:
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    from matplotlib.patches import Rectangle

    y_cal = np.sort(sb.y_cal.astype(float))
    y_hold = np.sort(sb.y_hold.astype(float))

    grid = np.unique(np.concatenate([y_cal, y_hold]))
    F_cal = ecdf_at_points(y_cal, grid)
    F_hold = ecdf_at_points(y_hold, grid)

    L = np.clip(F_cal - sb.eps, 0.0, 1.0)
    U = np.clip(F_cal + sb.eps, 0.0, 1.0)

    fig, ax = plt.subplots()

    ax.fill_between(grid, L, U, alpha=0.25, label="Post-selection band")
    ax.plot(grid, F_cal, linewidth=2.0, label=r"$\widehat F$ (calibration)")
    ax.plot(grid, F_hold, linewidth=2.0, linestyle="--", label=r"$\widehat F$ (holdout)")

    ax.set_xlabel("Response time (ms)")
    ax.set_ylabel("CDF")

    # Keep legend in TOP-LEFT (as you requested)
    ax.legend(loc="upper left", frameon=True)

    _apply_zoom(ax, xlim=xlim, ylim=ylim)

    if inset:
        # --- choose inset x-window ---
        if inset_xlim is None:
            qlo, qhi = inset_q
            qlo = float(np.clip(qlo, 0.0, 1.0))
            qhi = float(np.clip(qhi, 0.0, 1.0))
            if qhi <= qlo:
                qlo, qhi = 0.40, 0.60
            x0, x1 = np.quantile(y_cal, [qlo, qhi])
            inset_xlim_use = (float(x0), float(x1))
        else:
            inset_xlim_use = (float(inset_xlim[0]), float(inset_xlim[1]))

        # --- choose inset y-window ---
        if inset_ylim is None:
            mask = (grid >= inset_xlim_use[0]) & (grid <= inset_xlim_use[1])
            if np.any(mask):
                y_lo = float(np.min(np.concatenate([L[mask], F_cal[mask], F_hold[mask]])))
                y_hi = float(np.max(np.concatenate([U[mask], F_cal[mask], F_hold[mask]])))
                pad = 0.10 * max(1e-6, (y_hi - y_lo))
                inset_ylim_use = (max(0.0, y_lo - pad), min(1.0, y_hi + pad))
            else:
                inset_ylim_use = (0.0, 1.0)
        else:
            inset_ylim_use = (float(inset_ylim[0]), float(inset_ylim[1]))

        # --- create inset axes in BOTTOM-RIGHT (as you requested) ---
        w = int(round(38 * inset_zoom))
        h = int(round(38 * inset_zoom))

        axins = inset_axes(
            ax,
            width=f"{w}%",
            height=f"{h}%",
            loc="lower right",   # force bottom right
            borderpad=2.0,
        )

        axins.fill_between(grid, L, U, alpha=0.25)
        axins.plot(grid, F_cal, linewidth=2.0)
        axins.plot(grid, F_hold, linewidth=2.0, linestyle="--")
        axins.set_xlim(inset_xlim_use[0], inset_xlim_use[1])
        axins.set_ylim(inset_ylim_use[0], inset_ylim_use[1])
        axins.tick_params(labelsize=9)

        # --- draw rectangle ONLY (no diagonal connectors) ---
        rx0, rx1 = inset_xlim_use
        ry0, ry1 = inset_ylim_use
        rect = Rectangle(
            (rx0, ry0),
            rx1 - rx0,
            ry1 - ry0,
            fill=False,
            ec="0.25",
            lw=1.4,
            zorder=10,
        )
        ax.add_patch(rect)

    # DO NOT use tight_layout() with inset_axes; it can clip the inset.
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
    ap.add_argument("--min_total", type=int, default=200,
                    help="Minimum total samples per config in the full dataset to be eligible for candidate set")

    ap.add_argument("--cal_frac", type=float, default=0.3, help="Calibration fraction (holdout = 1 - cal_frac)")
    ap.add_argument("--reps", type=int, default=300, help="Number of random splits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default="outputs_post_selection_cdf", help="Output directory")

    # Plot / display
    ap.add_argument("--show", action="store_true", help="Display figures interactively")
    ap.add_argument("--xlim", type=float, nargs=2, default=None, metavar=("XMIN", "XMAX"),
                    help="Main-axes x-limits for the CDF band plot (optional)")
    ap.add_argument("--ylim", type=float, nargs=2, default=None, metavar=("YMIN", "YMAX"),
                    help="Main-axes y-limits for the CDF band plot (optional)")

    # Inset magnifier options
    ap.add_argument("--inset", action="store_true", help="Add a zoomed-in inset panel to the CDF band plot")
    ap.add_argument("--inset_xlim", type=float, nargs=2, default=None, metavar=("XMIN", "XMAX"),
                    help="Inset x-limits for magnified region")
    ap.add_argument("--inset_ylim", type=float, nargs=2, default=None, metavar=("YMIN", "YMAX"),
                    help="Inset y-limits for magnified region")
    ap.add_argument("--inset_q", type=float, nargs=2, default=[0.40, 0.60], metavar=("QLO", "QHI"),
                    help="If inset limits not set, choose inset x-window from calibration quantiles [QLO,QHI]")
    ap.add_argument("--inset_loc", type=str, default="upper left",
                    choices=["upper left", "upper right", "lower left", "lower right"],
                    help="Inset location")
    ap.add_argument("--inset_zoom", type=float, default=1.0,
                    help="Inset size multiplier (1.0 is default; try 1.2 or 1.5 for bigger inset)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    log_path = os.path.join(args.data_dir, args.logfile)
    if not os.path.exists(log_path):
        raise FileNotFoundError(f"Could not find log file at: {log_path}")

    df = parse_log_file_to_df(log_path)

    # Fixed candidate set once (K fixed across reps)
    candidates = pick_fixed_candidate_set(df, K=args.K, min_total=args.min_total)
    K_fixed = len(candidates)
    df = df[df["config"].isin(candidates)].copy()
    print(f"[info] Fixed candidate set size K={K_fixed} (min_total={args.min_total}).")

    rng = np.random.default_rng(args.seed)

    fcps: List[float] = []
    rep0_selected: List[SelectedBand] = []

    for r in range(args.reps):
        fcp, selected = one_replication_fixedK(
            df=df,
            candidates=candidates,
            M=args.M,
            delta=args.delta,
            cal_frac=args.cal_frac,
            rng=rng,
        )
        fcps.append(float(fcp))
        if r == 0:
            rep0_selected = selected

        if (r + 1) % max(1, args.reps // 10) == 0:
            print(f"[info] rep {r+1:4d}/{args.reps}: mean FCP so far = {np.mean(fcps):.4f}")

    fcps_arr = np.asarray(fcps, dtype=float)

    print("\n========== Summary ==========")
    print(f"K={K_fixed}, M={args.M}, delta={args.delta}, min_total={args.min_total}, cal_frac={args.cal_frac}, reps={args.reps}")
    print(f"Mean FCP (proxy FCR) = {fcps_arr.mean():.4f}")
    print(f"Median FCP           = {np.median(fcps_arr):.4f}")
    print(f"Frac(FCP > delta)    = {np.mean(fcps_arr > args.delta):.4f}")

    # Save FCP density (PDF) + optionally show
    fcp_pdf = os.path.join(args.out_dir, "fcp_density.pdf")
    plot_fcp_density(fcp_pdf, fcps_arr, args.delta, show=args.show)
    print(f"[saved] {fcp_pdf}")

    # Representative band: prefer max holdout size for nicer proxy truth
    rep_band = None
    if rep0_selected:
        rep0_selected_sorted = sorted(rep0_selected, key=lambda sb: (-sb.y_hold.size, -sb.y_cal.size))
        rep_band = rep0_selected_sorted[0]

    if rep_band is not None:
        band_pdf = os.path.join(args.out_dir, "cdf_band_representative.pdf")
        plot_representative_band(
            band_pdf,
            rep_band,
            show=args.show,
            xlim=tuple(args.xlim) if args.xlim is not None else None,
            ylim=tuple(args.ylim) if args.ylim is not None else None,
            inset=args.inset,
            inset_xlim=tuple(args.inset_xlim) if args.inset_xlim is not None else None,
            inset_ylim=tuple(args.inset_ylim) if args.inset_ylim is not None else None,
            inset_q=(float(args.inset_q[0]), float(args.inset_q[1])),
            inset_loc=args.inset_loc,
            inset_zoom=float(args.inset_zoom),
        )
        print(f"[saved] {band_pdf}")

        # Save selected configs (rep0) CSV
        rows = []
        for sb in rep0_selected:
            rows.append(
                {
                    "config": sb.config,
                    "n_cal": int(sb.y_cal.size),
                    "n_hold": int(sb.y_hold.size),
                    "mean_cal": float(sb.mean_cal),
                    "mean_hold": float(np.mean(sb.y_hold)) if sb.y_hold.size else np.nan,
                    "eps": float(sb.eps),
                    "fail_vs_holdout": int(sb.fail),
                }
            )
        out_csv = os.path.join(args.out_dir, "selected_configs_rep0.csv")
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[saved] {out_csv}")

    print("\nDone.")


if __name__ == "__main__":
    main()
