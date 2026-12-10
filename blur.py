"""Blur operators for the Helsinki Deblur Challenge pipeline.

Port of DTU's convb.m (fspecial('disk') + symmetric padding + 'valid' conv2),
extended so that:
  * any odd-sized kernel can be used (e.g. a measured PSF), and
  * the transpose A^T is the *true* adjoint, not "A applied again".
DTU's MATLAB code reuses convb as its own transpose, which is only valid for a
symmetric kernel. `Blur.adjoint` removes that restriction.
"""
from functools import lru_cache

import numpy as np
from scipy.signal import fftconvolve


@lru_cache(maxsize=64)
def _disk_cached(r_key: float) -> np.ndarray:
    r = r_key
    crad = max(int(np.ceil(r - 0.5)), 0)
    n = 2 * crad + 1
    ss = 32 if r < 20 else 16 if r < 60 else 8
    g = (np.arange(n * ss) + 0.5) / ss - n / 2
    X, Y = np.meshgrid(g, g)
    inside = (X ** 2 + Y ** 2 <= r * r).astype(float)
    k = inside.reshape(n, ss, n, ss).mean(axis=(1, 3))
    k /= k.sum()
    k.setflags(write=False)
    return k


def disk_kernel(r: float) -> np.ndarray:
    """Normalised disk PSF of radius r (pixels), size 2*ceil(r-0.5)+1.

    Same size rule as MATLAB's fspecial('disk', r). Pixel weights are the
    fraction of each pixel covered by the disk (supersampled), which matches
    fspecial's analytic area weights up to supersampling error, but is not
    bit-identical (fspecial also special-cases tiny radii).
    """
    return _disk_cached(round(float(r), 6))


def _reflect_index(n_valid: int, pad: int) -> np.ndarray:
    """Index map for MATLAB padarray(...,'symmetric') (half-sample reflection)."""
    j = np.arange(-pad, n_valid + pad)
    j = np.mod(j, 2 * n_valid)
    return np.where(j >= n_valid, 2 * n_valid - 1 - j, j)


class Blur:
    """c = conv2(padarray(x, p, 'symmetric'), kernel, 'valid') and its adjoint."""

    def __init__(self, kernel: np.ndarray):
        kernel = np.asarray(kernel, dtype=float)
        if kernel.ndim != 2 or kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
            raise ValueError("kernel must be 2-D with odd side lengths")
        self.kernel = kernel
        self.ph, self.pw = kernel.shape[0] // 2, kernel.shape[1] // 2

    @classmethod
    def disk(cls, r: float) -> "Blur":
        return cls(disk_kernel(r))

    def forward(self, x: np.ndarray) -> np.ndarray:
        xp = np.pad(x, ((self.ph, self.ph), (self.pw, self.pw)), mode="symmetric")
        return fftconvolve(xp, self.kernel, mode="valid")

    __call__ = forward

    def adjoint(self, y: np.ndarray) -> np.ndarray:
        m, n = y.shape
        g = fftconvolve(y, self.kernel[::-1, ::-1], mode="full")  # (m+2ph, n+2pw)
        ri = _reflect_index(m, self.ph)
        ci = _reflect_index(n, self.pw)
        out = np.zeros((m, n))
        np.add.at(out, (ri[:, None], ci[None, :]), g)
        return out

    def is_symmetric_operator(self, shape=(40, 50), seed=0, tol=1e-9) -> bool:
        """True when A == A^T on images of this shape (so DTU's shortcut is exact)."""
        rng = np.random.default_rng(seed)
        x, y = rng.standard_normal(shape), rng.standard_normal(shape)
        a, c = np.sum(self.forward(x) * y), np.sum(x * self.forward(y))
        return abs(a - c) <= tol * max(abs(a), abs(c), 1.0)
