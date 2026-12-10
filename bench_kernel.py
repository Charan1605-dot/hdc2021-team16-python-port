"""Synthetic OCR benchmark: does a measured (non-disk) kernel beat the best disk?

True blur = lopsided hexagonal aperture PSF (R=18 px, soft edge, off-centre).
PSF "photo" = that kernel, dim, on a noisy background (peak SNR ~24).
Methods (all TV-FISTA, lam=1e-3, 100 iters):
  blurred     : no deblurring
  disk        : disk of equal-area radius to the measured kernel (best-case disk model)
  measured    : kernel_from_psf_image(photo), true adjoint
  measured_AT : same kernel but DTU's shortcut A^T = A
  oracle      : the exact kernel
"""
import json
import sys

import numpy as np
from scipy import ndimage

from hdc.blur import Blur
from hdc.psf import equal_area_radius, kernel_from_psf_image
from hdc.solver import fista_tv
from hdc.synth import make_observation, ocr_score, random_text, render_text
from tests.test_psf import hexagon_psf

N_TEXT = int(sys.argv[1]) if len(sys.argv) > 1 else 8
SIGMA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
LAM, PSF_AMP = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3, 200

truth_k = hexagon_psf()  # 161x161, offset (1.5,-1.0)
c = truth_k.shape[0] // 2
true_k = truth_k[c - 30:c + 31, c - 30:c + 31]
true_k = true_k / true_k.sum()
rng0 = np.random.default_rng(7)
photo = 0.02 + PSF_AMP * truth_k + 0.01 * rng0.standard_normal(truth_k.shape)
k_meas = kernel_from_psf_image(photo)
r_eq = equal_area_radius(k_meas)
print(f"measured kernel {k_meas.shape}, equal-area disk radius {r_eq:.2f}", flush=True)


class Shortcut(Blur):
    def adjoint(self, y):
        return self.forward(y)


methods = {
    "blurred": None,
    "disk": Blur.disk(r_eq),
    "measured": Blur(k_meas),
    "measured_AT": Shortcut(k_meas),
    "oracle": Blur(true_k),
}
scores = {m: [] for m in methods}
example = {}
for t in range(N_TEXT):
    rng = np.random.default_rng(500 + t)
    text = random_text(rng)
    x = render_text(text, h=300, w=900, size=90)
    b = make_observation(x, Blur(true_k), SIGMA, rng)
    for name, op in methods.items():
        img = b if op is None else fista_tv(op, b, LAM, maxiters=100)
        pred, sc = ocr_score(img, text)
        scores[name].append(sc)
        if t == 0:
            example[name] = (img, pred, sc)
    print(f"text {t}: " + "  ".join(f"{m}={scores[m][-1]:.0f}" for m in methods), flush=True)

print("\nmean OCR score over", N_TEXT, "texts:")
for m, v in scores.items():
    print(f"  {m:12s} {np.mean(v):5.1f}   (min {np.min(v):.0f}, max {np.max(v):.0f})")
json.dump({m: v for m, v in scores.items()}, open(f"bench_kernel_s{SIGMA}.json", "w"))
np.savez(f"bench_kernel_example_s{SIGMA}.npz", **{m: example[m][0] for m in example}, x=x, text=text)
