"""Synthetic stand-ins for HDC images (real data is not reachable from this sandbox)."""
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
INK, PAPER = 0.10, 0.85  # not 0/1: clipped noise on a saturated background biases std estimates


def random_text(rng, n=12):
    return "".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), n))


def render_text(text, h=140, w=900, size=90):
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, size)
    bb = d.textbbox((0, 0), text, font=font)
    d.text(((w - (bb[2] - bb[0])) / 2 - bb[0], (h - (bb[3] - bb[1])) / 2 - bb[1]), text, font=font, fill=0)
    a = np.asarray(img, dtype=float) / 255.0
    return INK + (PAPER - INK) * a


def make_observation(x_true, blur, sigma, rng):
    return np.clip(blur.forward(x_true) + sigma * rng.standard_normal(x_true.shape), 0, 1)


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ocr_score(img, truth, psm=7):
    """Return (read text, 100*(1 - edit distance / len(truth)))."""
    # stretch contrast first, like a human would; imsharpen does this in the real pipeline
    a = np.clip(img, 0, 1)
    arr = (255 * a).astype(np.uint8)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "i.png")
        Image.fromarray(arr).save(p)
        out = subprocess.run(["tesseract", p, "-", "--psm", str(psm)], capture_output=True, text=True).stdout
    pred = "".join(out.split())
    return pred, max(0.0, 100 * (1 - levenshtein(pred, truth) / len(truth)))
