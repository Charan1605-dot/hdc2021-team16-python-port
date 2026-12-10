"""Does DTU's radius loop converge (MATLAB-faithful settings) on a synthetic image?"""
import json
import sys
import time

import numpy as np

from hdc import Config
from hdc.blur import Blur
from hdc.pipeline import estimate_radius
from hdc.synth import make_observation, render_text

R_TRUE, SIGMA = 18.0, 0.02
text = "mxbwknaedhus"
x_true = render_text(text, h=300, w=900, size=90)
rng = np.random.default_rng(0)
b = make_observation(x_true, Blur.disk(R_TRUE), SIGMA, rng)

starts = [float(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else [16, 17, 19, 20]
lam_patch = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
out = {}
for s0 in starts:
    cfg = Config(step=3, speed="fast", estimate_r=True, mu_r0=s0, lam_patch=lam_patch, seed=1)
    t = time.time()
    mu, delta, sig = estimate_radius(b, cfg, verbose=True)
    print(f"start {s0}: final mu={mu:.3f} delta={delta:.4f}  (true {R_TRUE}; sigma_est={sig:.4f}; {time.time()-t:.0f}s)", flush=True)
    out[str(s0)] = cfg.trace
json.dump(out, open(f"trace_lam{lam_patch}.json", "w"))
