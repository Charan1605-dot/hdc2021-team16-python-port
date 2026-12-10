"""Cheap alternative to the radius loop: scan r on a patch and look at the data misfit.

For each assumed radius r: TV-deblur the patch, record
  resid2 = ||A(r)x - b||^2 / (N sigma^2)   (discrepancy principle: ~1 when r is right)
  obj    = 1/2||A(r)x - b||^2 + lam*TV(x)
and report argmin(obj) and the r where |resid2 - 1| is smallest, over several random texts.
"""
import json
import sys

import numpy as np

from hdc.blur import Blur
from hdc.pipeline import estimate_noise_sigma, take_patch
from hdc.solver import fista_tv, tv_value
from hdc.synth import make_observation, random_text, render_text

SIGMA, LAM = 0.02, 1e-3
R_TRUES = [float(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else [18.0]
N_TEXT = int(sys.argv[2]) if len(sys.argv) > 2 else 6
res = {}
for R_TRUE in R_TRUES:
    grid = np.arange(R_TRUE - 5, R_TRUE + 5.01, 1.0)
    rows = []
    for seed in range(N_TEXT):
        rng = np.random.default_rng(100 + seed)
        x = render_text(random_text(rng), h=300, w=900, size=90)
        b = make_observation(x, Blur.disk(R_TRUE), SIGMA, rng)
        bp = take_patch(b, 300, 150, 0)
        sig = estimate_noise_sigma(b)
        N = bp.size
        obj, r2 = [], []
        for r in grid:
            B = Blur.disk(r)
            xr = fista_tv(B, bp, LAM, maxiters=100)
            rr = B.forward(xr) - bp
            r2.append(float(np.sum(rr ** 2)) / (N * sig ** 2))
            obj.append(0.5 * float(np.sum(rr ** 2)) + LAM * tv_value(xr))
        r2a = np.array(r2)
        knee = grid[np.where(r2a <= r2a.min() + 0.04)[0].max()]  # largest r still at the noise floor
        rows.append((grid[int(np.argmin(obj))], grid[int(np.argmin(np.abs(r2a - 1)))], r2, knee))
    am = np.array([r[0] for r in rows]); dp = np.array([r[1] for r in rows]); kn = np.array([r[3] for r in rows])
    print(f"true r={R_TRUE:5.1f} | argmin objective: mean {am.mean():.2f} (err {np.abs(am-R_TRUE).mean():.2f}) "
          f"| discrepancy r: mean {dp.mean():.2f} (err {np.abs(dp-R_TRUE).mean():.2f}) "
          f"| knee r: {sorted(kn.tolist())} (mean abs err {np.abs(kn-R_TRUE).mean():.2f})", flush=True)
    print("   mean resid2 by r:", " ".join(f"{g:.0f}:{np.mean([r[2][i] for r in rows]):.2f}" for i, g in enumerate(grid)), flush=True)
    res[str(R_TRUE)] = [(float(a), float(d), float(k)) for a, d, _, k in rows]
json.dump(res, open(f"scan_results_{sys.argv[1].replace(',','_')}.json", "w"))
