"""DTU's full deblurring pipeline (main.m), ported to Python.

All numbers below are copied from kennethscheel/HDC_2021_team_DTU_1/main.m
(commit 95fcf7c). `step` is the blur category 0..19 of the challenge.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from .blur import Blur
from .radius import r_update, x_update
from .solver import fista_tv

# --- parameters copied from main.m -------------------------------------------------
R0 = [1, 4, 12, 18, 25, 37, 43, 49, 61, 66, 74, 85, 90, 96, 101, 107, 114, 120, 126, 130]
DR0 = 0.3
ESTIMATE_R = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1]
LAMBDAS_DEBLUR = [1e-3, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2] + [1e-3] * 14
LAMBDAS_PATCH = [1] * 10 + [0.1] * 10
PATCH = {"fast": (300, 150), "medium": (600, 280), "slow": (1800, 400)}  # (width, height)
N_ITER, SR, SX, ALPHA, MID_SHIFT = 10, 100, 100, 0.1, 40


@dataclass
class Config:
    step: int = 15
    speed: str = "medium"
    n_iter: int = N_ITER
    Sr: int = SR
    Sx: int = SX
    alpha: float = ALPHA
    mid_shift: int = MID_SHIFT
    sharpen: bool = True            # imsharpen(x,'Radius',60,'Amount',5)
    estimate_r: bool | None = None  # None -> follow ESTIMATE_R[step]
    mu_r0: float | None = None      # None -> R0[step]
    delta_r0: float = DR0
    lam_deblur: float | None = None
    lam_patch: float | None = None
    seed: int = 0
    trace: list = field(default_factory=list)  # filled with (k, mu_r, delta_r)

    def resolved(self):
        s = self.step
        return dict(
            estimate_r=bool(ESTIMATE_R[s]) if self.estimate_r is None else self.estimate_r,
            mu_r0=float(R0[s]) if self.mu_r0 is None else self.mu_r0,
            lam_deblur=LAMBDAS_DEBLUR[s] if self.lam_deblur is None else self.lam_deblur,
            lam_patch=LAMBDAS_PATCH[s] if self.lam_patch is None else self.lam_patch,
        )


def estimate_noise_sigma(b, size=50):
    """std2(b(1:50,1:50)): sample std of the top-left corner (MATLAB std2 uses N-1)."""
    return float(np.std(b[:size, :size], ddof=1))


def imsharpen(x, radius=60.0, amount=5.0):
    """Unsharp mask as MATLAB imsharpen with Threshold 0: x + amount*(x - G_radius*x)."""
    blurred = ndimage.gaussian_filter(x, radius, mode="nearest", truncate=2.0)
    return np.clip(x + amount * (x - blurred), 0.0, 1.0)


def bilateral(x, degree_of_smoothing, spatial_sigma):
    """imbilatfilt: degreeOfSmoothing is a *variance* of the range Gaussian (MATLAB docs)."""
    d = 2 * int(np.ceil(2 * spatial_sigma)) + 1
    return cv2.bilateralFilter(x.astype(np.float32), d, float(np.sqrt(degree_of_smoothing)),
                               float(spatial_sigma)).astype(float)


def take_patch(b, patch_w, patch_h, mid_shift):
    """b(mid(1)-hh : mid(1)+hh, mid(2)-hw : mid(2)+hw) with MATLAB 1-based inclusive indexing."""
    mid = (b.shape[0] // 2 + mid_shift, b.shape[1] // 2 + mid_shift)
    hh, hw = patch_h // 2, patch_w // 2
    return b[mid[0] - hh - 1: mid[0] + hh, mid[1] - hw - 1: mid[1] + hw]


def estimate_radius(b, cfg: Config, verbose=False):
    """Run the patch loop; returns (mu_r, delta_r)."""
    p = cfg.resolved()
    rng = np.random.default_rng(cfg.seed)
    sigma = estimate_noise_sigma(b)
    mu, delta = p["mu_r0"], cfg.delta_r0
    cfg.trace.append((0, mu, delta))
    if not p["estimate_r"]:
        return mu, delta, sigma
    w, h = PATCH[cfg.speed]
    bp = take_patch(b, w, h, cfg.mid_shift)
    x = np.zeros_like(bp)
    for k in range(1, cfg.n_iter + 1):
        x = x_update(x, mu, delta, bp, sigma, cfg.Sx, p["lam_patch"], True, rng)
        x = ndimage.median_filter(x, size=5, mode="constant", cval=0.0)
        x = bilateral(x, 2 * sigma, 4)
        mu, delta = r_update(x, bp, mu, delta, sigma, cfg.Sr, cfg.alpha, rng)
        cfg.trace.append((k, mu, delta))
        if verbose:
            print(f"  iter {k:2d}: mu_r={mu:8.3f} delta_r={delta:7.4f}", flush=True)
        if not np.isfinite(delta):
            break  # variance went negative: the update has broken down
    return mu, delta, sigma


def deblur(b, cfg: Config | None = None, kernel=None, verbose=False):
    """Deblur one image b in [0,1]. `kernel` overrides the disk model (e.g. a measured PSF)."""
    cfg = cfg or Config()
    p = cfg.resolved()
    if kernel is None:
        mu, delta, _ = estimate_radius(b, cfg, verbose)
        blur = Blur.disk(mu)
    else:
        mu, delta = float("nan"), float("nan")
        blur = Blur(kernel)
    x = fista_tv(blur, b, p["lam_deblur"], x0=np.zeros_like(b), maxiters=100)
    if cfg.sharpen:
        x = imsharpen(x, 60.0, 5.0)
    return x, mu, delta
