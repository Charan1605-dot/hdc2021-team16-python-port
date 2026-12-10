import numpy as np

from hdc.psf import equal_area_radius, kernel_from_psf_image


def hexagon_psf(R=18, soft=1.5, offset=(1.5, -1.0), size=161):
    from scipy import ndimage
    c = size // 2
    Y, X = np.mgrid[:size, :size] - c
    ang = np.arctan2(Y, X)
    rad = np.hypot(X, Y)
    # regular hexagon of circumradius R
    hexr = R * np.cos(np.pi / 6) / np.cos(((ang + np.pi / 6) % (np.pi / 3)) - np.pi / 6)
    k = (rad <= hexr).astype(float)
    k = ndimage.gaussian_filter(k, soft)
    k = ndimage.shift(k, offset, order=1)
    return k / k.sum()


def _l1_error(amp, seed=0):
    from scipy import ndimage
    rng = np.random.default_rng(seed)
    truth = hexagon_psf()
    photo = 0.02 + amp * truth + 0.01 * rng.standard_normal(truth.shape)  # blob on noisy background
    k = kernel_from_psf_image(photo)
    assert k.shape[0] % 2 == 1 and abs(k.sum() - 1) < 1e-12
    cy, cx = ndimage.center_of_mass(truth)
    t = ndimage.shift(truth, (truth.shape[0] // 2 - cy, truth.shape[1] // 2 - cx), order=1)
    h, c = k.shape[0] // 2, t.shape[0] // 2
    t = t[c - h: c + h + 1, c - h: c + h + 1]
    return float(np.abs(k - t / t.sum()).sum())


def test_recovers_lopsided_kernel_and_improves_with_snr():
    e_dim, e_mid, e_bright = _l1_error(40), _l1_error(200), _l1_error(1000)  # peak SNR ~5, ~24, ~120
    assert e_mid < 0.08 and e_bright < 0.03
    assert e_dim > e_mid > e_bright


def test_equal_area_radius_of_disk_kernel():
    from hdc.blur import disk_kernel
    assert abs(equal_area_radius(disk_kernel(14.0)) - 14.0) < 0.6
