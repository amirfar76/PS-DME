from __future__ import annotations

import numpy as np
from scipy.special import lambertw
from typing import Tuple


# ---------------------------------------------------------------------------
# Epsilon formulas matching the published paper equations
# ---------------------------------------------------------------------------

def _finv_power(t: float, tau: float) -> float:
    """Generalised inverse of power e-calibrator f_tau(p) = (1-tau)*p^{-tau}."""
    t = float(max(t, 1e-300))
    tau = float(np.clip(tau, 1e-9, 1.0 - 1e-9))
    return float(np.clip(((1.0 - tau) / t) ** (1.0 / tau), 0.0, 1.0))


def _optimal_tau(K: int, S: int, delta: float) -> float:
    """Optimal power-calibrator parameter tau* (Corollary 1 of paper)."""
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


# ---------------------------------------------------------------------------
# Kept for backward compatibility with analyze.py
# analyze.py calls: eps_sqrt_calibrator(n, K, S, delta)
# We redirect it to the correct PS-DME formula.
# ---------------------------------------------------------------------------

def eps_sqrt_calibrator(n: int, K: int, S: int, delta: float) -> float:
    """PS-DME band half-width. Alias for eps_ps_dme with optimal tau*."""
    return eps_ps_dme(n=n, K=K, S=S, delta=delta)


def cdf_band_from_samples(
    samples: np.ndarray, eps: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (x_grid, L(x), U(x)) for an empirical CDF band on sample points."""
    x = np.sort(samples)
    n = len(x)
    Fhat = np.arange(1, n + 1) / n
    L = np.clip(Fhat - eps, 0.0, 1.0)
    U = np.clip(Fhat + eps, 0.0, 1.0)
    return x, L, U
