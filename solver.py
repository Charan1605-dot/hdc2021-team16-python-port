"""Smoothed-TV least squares by accelerated projected gradient (FISTA).

Port of DTU's FISTA_TVsmooth.m and FISTA_TVsmooth_CholGenerator.m:

    min_x  1/2 (A x - b)^T W (A x - b) + lam * TV_rho(x)     s.t. 0 <= x <= 1

W = I gives the plain problem; W = (sigma^2 I + U U^T)^-1 is the model-error
weighting used in the radius-estimation patch loop (Woodbury form, instead of
DTU's egrss semiseparable Cholesky).
"""
import numpy as np

RHO = 1e-2  # smoothing parameter of TV (DTU: 10^-2)


def _grad_x(x):
    d = np.zeros_like(x)
    d[:-1, :] = x[1:, :] - x[:-1, :]  # Neumann: last row difference is 0
    return d


def _grad_y(x):
    d = np.zeros_like(x)
    d[:, :-1] = x[:, 1:] - x[:, :-1]
    return d


def _div_t(px, py):
    """D^T [px; py] for the forward-difference operators above."""
    out = -px
    out[1:, :] += px[:-1, :]
    out -= py
    out[:, 1:] += py[:, :-1]
    return out


def tv_value(x, rho=RHO):
    dx, dy = _grad_x(x), _grad_y(x)
    return float(np.sum(np.sqrt(dx ** 2 + dy ** 2 + rho ** 2)))


def tv_grad(x, rho=RHO):
    dx, dy = _grad_x(x), _grad_y(x)
    phi = np.sqrt(dx ** 2 + dy ** 2 + rho ** 2)
    return _div_t(dx / phi, dy / phi)


def objective(blur, x, b, lam, weight=None, rho=RHO):
    r = blur.forward(x) - b
    quad = float(np.sum(r * r)) if weight is None else float(np.sum(r * weight(r)))
    return 0.5 * quad + lam * tv_value(x, rho)


def lipschitz(blur, shape, lam, weight=None, rho=RHO, n_iter=10, seed=0):
    """||A^T W A|| by power iteration, plus 8*lam/rho for the TV term (as in DTU)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(shape)

    def M(v):
        w = blur.forward(v)
        if weight is not None:
            w = weight(w)
        return blur.adjoint(w)

    for _ in range(n_iter):
        z1 = M(z)
        z = z1 / np.linalg.norm(z1)
    return float(np.sum(z * M(z))) + 8 * lam / rho


def fista_tv(blur, b, lam, x0=None, weight=None, rho=RHO, maxiters=100, eps=1e-6,
             seed=0, track=False):
    """Returns x (and objective history when track=True)."""
    b = np.asarray(b, dtype=float)
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=float)
    L = lipschitz(blur, b.shape, lam, weight, rho, seed=seed)
    y, xold, told = x.copy(), x.copy(), 1.0
    hist = [objective(blur, x, b, lam, weight, rho)] if track else None
    for _ in range(maxiters):
        res = blur.forward(y) - b
        if weight is not None:
            res = weight(res)
        grad = blur.adjoint(res) + lam * tv_grad(y, rho)
        x = np.clip(y - grad / L, 0.0, 1.0)
        t = (1 + np.sqrt(1 + 4 * told ** 2)) / 2
        y = x + (told - 1) / t * (x - xold)
        done = np.linalg.norm(x - xold) / max(np.linalg.norm(xold), 1e-300) < eps
        xold, told = x, t
        if track:
            hist.append(objective(blur, x, b, lam, weight, rho))
        if done:
            break
    return (x, hist) if track else x
