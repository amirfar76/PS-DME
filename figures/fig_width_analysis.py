#!/usr/bin/env python3
"""
Readable width comparison figure for PS-DME vs SS-DME.

Changes:
1) x-axis is evaluation ratio rho = |D^eval| / |D|
2) includes several tau values for PS-DME
3) zooms into the meaningful region so the curves are readable
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import lambertw


def configure_latex_fonts():
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "font.size": 16,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "legend.fontsize": 14,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "lines.linewidth": 2.4,
    })


def optimal_tau(alpha_ratio):
    z = -alpha_ratio / np.e
    w = np.real(lambertw(z, k=-1))
    return 1.0 + 1.0 / w


def ps_dme_width_given_tau(n, alpha_ratio, tau):
    c = 1.0 / alpha_ratio
    f_inv = ((1.0 - tau) / c) ** (1.0 / tau)
    return np.sqrt((1.0 / (2.0 * n)) * np.log(2.0 / f_inv))


def ps_dme_width_optimal(n, alpha_ratio):
    tau = optimal_tau(alpha_ratio)
    eps = ps_dme_width_given_tau(n=n, alpha_ratio=alpha_ratio, tau=tau)
    return eps, tau


def ss_dme_width_from_rho(n, rho, delta):
    return np.sqrt((1.0 / (2.0 * rho * n)) * np.log(2.0 / delta))


def crossing_rho_for_tau(alpha_ratio, delta, tau):
    c = 1.0 / alpha_ratio
    f_inv = ((1.0 - tau) / c) ** (1.0 / tau)
    return np.log(2.0 / delta) / np.log(2.0 / f_inv)


def crossing_rho_optimal(alpha_ratio, delta):
    z = -alpha_ratio / np.e
    w = np.real(lambertw(z, k=-1))
    return np.log(2.0 / delta) / (np.log(2.0) - w)


def main():
    configure_latex_fonts()

    alpha_ratio = 0.01  # delta*|K_sel|/K, used for PS-DME e-value correction
    delta = 0.1         # FCR level, used for SS-DME width
    n = 100

    # Zoomed-in region only
    rho_min = 0.05
    rho_max = 1.0
    rho_grid = np.linspace(rho_min, rho_max, 3000)

    tau_list = [0.25, 0.50, 0.75]

    eps_ss = ss_dme_width_from_rho(n=n, rho=rho_grid, delta=delta)
    eps_ps_opt, tau_star = ps_dme_width_optimal(n=n, alpha_ratio=alpha_ratio)

    # widths for fixed taus
    ps_widths = {}
    for tau in tau_list:
        ps_widths[tau] = ps_dme_width_given_tau(n=n, alpha_ratio=alpha_ratio, tau=tau)

    rho_cross_opt = crossing_rho_optimal(alpha_ratio, delta)
    eps_cross_opt = ss_dme_width_from_rho(n=n, rho=rho_cross_opt, delta=delta)

    print(f"delta*|K_sel|/K = {alpha_ratio:.6f}")
    print(f"delta = {delta:.6f}")
    print(f"Optimal tau* = {tau_star:.12f}")
    print(f"Optimal crossing rho = {rho_cross_opt:.12f}")
    print()

    for tau in tau_list:
        rho_cross_tau = crossing_rho_for_tau(alpha_ratio, delta, tau)
        print(f"tau = {tau:.2f}: width = {ps_widths[tau]:.12f}, crossing rho = {rho_cross_tau:.12f}")

    fig, ax = plt.subplots(figsize=(7.6, 4.8))

    ax.plot(rho_grid, eps_ss, label=r'SS-DME')

    for tau in tau_list:
        ax.plot(
            rho_grid,
            np.full_like(rho_grid, ps_widths[tau]),
            linestyle='--',
            label=rf'PS-DME ($\tau={tau:.2f}$)'
        )

    ax.plot(
        rho_grid,
        np.full_like(rho_grid, eps_ps_opt),
        label=rf'PS-DME optimal ($\tau^\star={tau_star:.3f}$)'
    )

    if rho_min < rho_cross_opt < rho_max:
        ax.plot(rho_cross_opt, eps_cross_opt, marker='o', markersize=6, zorder=5)
        ax.axvline(rho_cross_opt, linestyle=':', linewidth=1.2)


    # Tight y-limits around the interesting region
    ymax = max(
        np.max(eps_ss),
        max(ps_widths.values()),
        eps_ps_opt
    )
    ax.set_xlim(rho_min, rho_max)
    ax.set_ylim(0.0, min(1.2 * ymax, 1.0))

    ax.set_xlabel(r'Evaluation ratio $n_k^{\mathrm{eval}}/n_k$')
    ax.set_ylabel(r'Band width $\varepsilon_k$')
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, loc='upper right')
    fig.tight_layout()

    fig.savefig("width_analysis_zoomed_eval_ratio_multiple_tau.pdf", bbox_inches="tight")
    fig.savefig("width_analysis_zoomed_eval_ratio_multiple_tau.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()