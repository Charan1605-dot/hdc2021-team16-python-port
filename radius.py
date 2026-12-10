"""Radius estimation with uncertainty quantification (DTU's x_update / r_update).

Follows Riis, Dong & Hansen (Inverse Problems 37, 065007, 2021) as implemented
in DTU's x_update.m and r_update.m. The model-error covariance is
C = sigma^2 I + U U^T with U = (eta - mean(eta)) / sqrt(Sr-1); its inverse is
applied through the Woodbury identity (an Sr x Sr solve) rather than DTU's
egrss semiseparable factorisation. The maths is identical.
"""
import numpy as np

from .blur import Blur
from .solver import fista_tv


def sample_radii(mu, delta, n, rng, min_r=0.0):
    """r ~ N(mu, delta^2), resampled until r > min_r (as normrnd + while loop)."""
    r = rng.normal(mu, delta, n)
    bad = r <= min_r
    while bad.any():
        r[bad] = rng.normal(mu, delta, int(bad.sum()))
        bad = r <= min_r
    return r


def model_error_samples(x, mu, delta, Sr, rng):
    """eta_i = A(r_i) x - A(mu) x, columns of an (N, Sr) matrix, and the r_i."""
    Amu_x = Blur.disk(mu).forward(x).ravel()
    rs = sample_radii(mu, delta, Sr, rng)
    eta = np.empty((x.size, Sr))
    for i, r in enumerate(rs):
        eta[:, i] = Blur.disk(r).forward(x).ravel() - Amu_x
    return eta, rs, Amu_x


def make_cinv(U, sigma):
    """v -> (sigma^2 I + U U^T)^-1 v via Woodbury."""
    S = sigma ** 2 * np.eye(U.shape[1]) + U.T @ U
    Sinv = np.linalg.inv(S)
    return lambda v: (v - U @ (Sinv @ (U.T @ v))) / sigma ** 2


def x_update(x, mu_r, delta_r, b, sigma, Sr, lam, use_weight, rng, maxiters=100):
    """Deblur b with radius mu_r, optionally weighting by the model-error covariance."""
    blur = Blur.disk(mu_r)
    if use_weight and Sr > 0:
        eta, _, _ = model_error_samples(x, mu_r, delta_r, Sr, rng)
        mu_eta = eta.mean(axis=1)
        U = (eta - mu_eta[:, None]) / np.sqrt(Sr - 1)
        cinv = make_cinv(U, sigma)
        shape = b.shape
        weight = lambda v: cinv(v.ravel()).reshape(shape)
        bt = (b.ravel() - mu_eta).reshape(shape)
        return fista_tv(blur, bt, lam, x0=x, weight=weight, maxiters=maxiters)
    return fista_tv(blur, b, lam, x0=x, maxiters=maxiters)


def r_update(x, b, mu_r, delta_r, sigma, Sr, alpha, rng):
    """One Bayesian update of (mu_r, delta_r) from the current image estimate x."""
    eta, rs, Amu_x = model_error_samples(x, mu_r, delta_r, Sr, rng)
    mu_eta = eta.mean(axis=1)
    dev = eta - mu_eta[:, None]
    c_tilde = dev @ (rs - rs.mean()) / (Sr - 1)
    U = dev / np.sqrt(Sr - 1)
    cinv = make_cinv(U, sigma)
    b_tilde = b.ravel() - Amu_x - mu_eta
    mu_new = mu_r + float(c_tilde @ cinv(b_tilde))
    var_new = delta_r ** 2 - alpha * float(c_tilde @ cinv(c_tilde))
    # DTU takes sqrt() directly; a negative variance would give NaN, so flag it.
    delta_new = float(np.sqrt(var_new)) if var_new > 0 else float("nan")
    return float(mu_new), delta_new
