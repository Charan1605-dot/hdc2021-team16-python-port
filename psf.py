"""Turn a photographed point-source image (HDC's focusStep_N_PSF.tif) into a blur kernel."""
import numpy as np
from scipy import ndimage


def kernel_from_psf_image(psf, border=15, n_sigma=3.0, margin=2, center=True):
    """Background-subtract, find the blob support, crop, centre, normalise.

    psf     : 2-D array, point-source photo (bright blob on a dark noisy background).
    border  : width of the frame used to estimate background level and noise std.
    n_sigma : support = smoothed image above n_sigma times the smoothed-noise std.
    margin  : extra pixels kept around the bounding box of the surviving blob.
    center  : shift the kernel (linear interpolation) so its centroid is the middle pixel.
    Returns an odd-sized kernel with sum 1.
    """
    psf = np.asarray(psf, dtype=float)
    frame = np.concatenate([psf[:border].ravel(), psf[-border:].ravel(),
                            psf[border:-border, :border].ravel(), psf[border:-border, -border:].ravel()])
    bg, noise = np.median(frame), np.std(frame)
    d = psf - bg
    # Find the support on a smoothed copy (noise std drops by 2*sqrt(pi)*sigma_s), then keep the
    # *raw* values inside that support so soft edges of a dim PSF are not thresholded away.
    sig_s = 2.0
    smooth = ndimage.gaussian_filter(d, sig_s)
    thr = n_sigma * noise / (2 * np.sqrt(np.pi) * sig_s)
    lab, _ = ndimage.label(smooth > thr)
    peak = np.unravel_index(np.argmax(smooth), smooth.shape)
    mask = ndimage.binary_dilation(lab == lab[peak], iterations=2)
    k = np.where(mask, d, 0.0)  # zero-mean noise inside the mask averages out; not clipped, to stay unbiased
    ys, xs = np.nonzero(k)
    cy, cx = ndimage.center_of_mass(k)
    half = int(np.ceil(max(cy - ys.min(), ys.max() - cy, cx - xs.min(), xs.max() - cx))) + margin
    padded = np.pad(k, half + 2)
    cy, cx = cy + half + 2, cx + half + 2
    if center:
        padded = ndimage.shift(padded, (round(cy) - cy, round(cx) - cx), order=1, mode="constant")
        cy, cx = round(cy), round(cx)
    else:
        cy, cx = round(cy), round(cx)
    out = padded[cy - half: cy + half + 1, cx - half: cx + half + 1]
    return out / out.sum()


def equal_area_radius(kernel, level=0.5):
    """Radius of the disk with the same effective support as the kernel (for a disk baseline)."""
    area = float((kernel > level * kernel.max()).sum())
    return float(np.sqrt(area / np.pi))
