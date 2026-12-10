"""Deblur a folder of HDC .tif images (same interface as DTU's main.m).

  python run_deblur.py INPUT_DIR OUTPUT_DIR STEP [--speed fast|medium|slow]
                       [--psf focusStep_N_PSF.tif]   # use a measured kernel instead of a disk
                       [--no-sharpen]
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image

from hdc import Config, deblur
from hdc.psf import kernel_from_psf_image


def load_gray(path):
    a = np.asarray(Image.open(path))
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    return a.astype(float) / (65535.0 if a.dtype == np.uint16 else 255.0)  # im2double


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir"); ap.add_argument("output_dir"); ap.add_argument("step", type=int)
    ap.add_argument("--speed", default="medium", choices=["fast", "medium", "slow"])
    ap.add_argument("--psf", default=None)
    ap.add_argument("--no-sharpen", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    kernel = None
    if a.psf:
        p = load_gray(a.psf)
        kernel = kernel_from_psf_image(p)
        print(f"measured kernel {kernel.shape} from {a.psf}")
    for f in sorted(glob.glob(os.path.join(a.input_dir, "*.tif"))):
        b = load_gray(f)
        x, mu, delta = deblur(b, Config(step=a.step, speed=a.speed, sharpen=not a.no_sharpen),
                              kernel=kernel, verbose=True)
        out = os.path.join(a.output_dir, os.path.splitext(os.path.basename(f))[0] + ".png")
        Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8)).save(out)
        print(f"{os.path.basename(f)} -> {out}  (radius {mu:.2f} +/- {delta:.3f})")


if __name__ == "__main__":
    main()
