import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# -----------------------------
# Matplotlib LaTeX-style setup
# -----------------------------
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "axes.linewidth": 1.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.labelsize": 16,

    # Tick label sizes
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,

    # Legend font size
    "legend.fontsize": 14,
})

# -----------------------------
# Empirical CDF helper
# -----------------------------
def empirical_cdf(sample, x_grid):
    return np.searchsorted(np.sort(sample), x_grid, side="right") / len(sample)


# =====================================================
# Example 1: No Miscoverage
# =====================================================
np.random.seed(0)
n = 300
sample = np.random.normal(0, 1, n)

x = np.linspace(-3, 3, 500)

true_cdf = norm.cdf(x, 0, 1)
emp_cdf = empirical_cdf(sample, x)

epsilon = 0.06  # sufficiently wide

lower = np.maximum(0, emp_cdf - epsilon)
upper = np.minimum(1, emp_cdf + epsilon)

plt.figure(figsize=(5,4))
plt.plot(x, true_cdf, linewidth=2, label=r"True CDF")
plt.plot(x, emp_cdf, linewidth=2, label=r"Empirical CDF")
plt.fill_between(x, lower, upper, alpha=0.2, label=r"Confidence Band")

plt.xlabel(r"$x$")
plt.ylabel(r"$F(x)$")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig("figure_no_miscoverage.pdf",
            format="pdf",
            bbox_inches="tight")
plt.show()


# =====================================================
# Example 2: Wider Band but Still Local Miscoverage
# =====================================================
np.random.seed(1)
sample = np.random.normal(0, 1, n)

# Slightly larger shift for localized discrepancy
true_cdf = norm.cdf(x, 0.35, 1)
emp_cdf = empirical_cdf(sample, x)

epsilon = 0.07  # wider band than before

lower = np.maximum(0, emp_cdf - epsilon)
upper = np.minimum(1, emp_cdf + epsilon)

mis = (true_cdf < lower) | (true_cdf > upper)

# -------------------------------------------------
# Find contiguous miscoverage regions
# -------------------------------------------------
mis_idx = np.where(mis)[0]

regions = []
if len(mis_idx) > 0:
    start = mis_idx[0]
    for i in range(1, len(mis_idx)):
        if mis_idx[i] != mis_idx[i - 1] + 1:
            regions.append((start, mis_idx[i - 1]))
            start = mis_idx[i]
    regions.append((start, mis_idx[-1]))

plt.figure(figsize=(5,4))

plt.plot(x, true_cdf, linewidth=2, label=r"True CDF")
plt.plot(x, emp_cdf, linewidth=2, label=r"Empirical CDF")
plt.fill_between(x, lower, upper, alpha=0.2, label=r"Confidence Band")

# Miscoverage points
plt.scatter(x[mis], true_cdf[mis], color="red", s=12, zorder=5, label=r"Miscoverage")

# -------------------------------------------------
# Mark only the interval boundaries and x-axis region
# -------------------------------------------------
for s, e in regions:
    # left boundary dashed line
    plt.plot(
        [x[s], x[s]],
        [0, true_cdf[s]],
        color="red",
        linestyle="--",
        linewidth=1.2
    )

    # right boundary dashed line
    plt.plot(
        [x[e], x[e]],
        [0, true_cdf[e]],
        color="red",
        linestyle="--",
        linewidth=1.2
    )

    # red segment on x-axis
    plt.plot(
        [x[s], x[e]],
        [0, 0],
        color="red",
        linewidth=3,
        solid_capstyle="butt"
    )

plt.xlabel(r"$x$")
plt.ylabel(r"$F(x)$")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig("figure_miscoverage.pdf", format="pdf", bbox_inches="tight")
plt.show()