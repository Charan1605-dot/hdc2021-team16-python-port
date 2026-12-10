import numpy as np
import pytest

from hdc.blur import Blur, disk_kernel
from hdc.solver import fista_tv, objective, tv_grad, tv_value, RHO


def test_disk_kernel_properties():
    for r in (1, 4.3, 12, 18.6):
        k = disk_kernel(r)
        assert k.shape[0] == k.shape[1] == 2 * int(np.ceil(r - 0.5)) + 1  # fspecial size rule
        assert abs(k.sum() - 1) < 1e-12
        assert np.allclose(k, k[::-1, ::-1]) and np.allclose(k, k.T)
        assert k.min() >= 0


def test_disk_second_moment_is_r2_over_2():
    # for a uniform disk E[x^2 + y^2] = r^2 / 2 (pixel-quantisation adds ~1/6)
    for r in (8.0, 15.0, 40.0):
        k = disk_kernel(r)
        c = k.shape[0] // 2
        Y, X = np.mgrid[-c:c + 1, -c:c + 1]
        m2 = float(np.sum(k * (X ** 2 + Y ** 2)))
        assert abs(m2 - (r * r / 2 + 1 / 6)) < 0.02 * r * r / 2


def test_adjoint_identity_symmetric_kernel():
    rng = np.random.default_rng(0)
    B = Blur.disk(7.3)
    x, y = rng.standard_normal((37, 53)), rng.standard_normal((37, 53))
    assert np.sum(B.forward(x) * y) == pytest.approx(np.sum(x * B.adjoint(y)), rel=1e-10)


def test_adjoint_identity_nonsymmetric_kernel():
    rng = np.random.default_rng(1)
    k = rng.random((9, 13)); k /= k.sum()
    B = Blur(k)
    x, y = rng.standard_normal((30, 41)), rng.standard_normal((30, 41))
    assert np.sum(B.forward(x) * y) == pytest.approx(np.sum(x * B.adjoint(y)), rel=1e-10)
    assert not np.allclose(B.forward(x), B.adjoint(x))  # DTU's A^T = A shortcut would be wrong here


def test_dtu_shortcut_exact_for_disk_with_symmetric_padding():
    rng = np.random.default_rng(2)
    B = Blur.disk(9.0)
    x = rng.standard_normal((45, 60))
    assert np.allclose(B.forward(x), B.adjoint(x), atol=1e-10)
    assert B.is_symmetric_operator()


def test_blur_preserves_constant_image():
    B = Blur.disk(11.0)
    assert np.allclose(B.forward(np.full((40, 40), 0.7)), 0.7)


def test_tv_grad_matches_finite_difference():
    rng = np.random.default_rng(3)
    x = rng.random((8, 9))
    g = tv_grad(x)
    num = np.zeros_like(x)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            e = np.zeros_like(x); e[i, j] = 1e-6
            num[i, j] = (tv_value(x + e) - tv_value(x - e)) / 2e-6
    assert np.allclose(g, num, atol=1e-5)


def test_fista_decreases_objective_and_respects_box():
    rng = np.random.default_rng(4)
    x_true = np.zeros((40, 80)); x_true[10:30, 20:60] = 1.0
    B = Blur.disk(5.0)
    b = np.clip(B.forward(x_true) + 0.02 * rng.standard_normal(x_true.shape), 0, 1)
    x, hist = fista_tv(B, b, 1e-3, maxiters=60, track=True)
    assert x.min() >= 0 and x.max() <= 1
    assert hist[-1] < hist[0]
    assert np.mean((x - x_true) ** 2) < np.mean((b - x_true) ** 2)


def test_fista_with_nonsymmetric_kernel_uses_true_adjoint():
    """With a lopsided PSF, true-adjoint FISTA must beat the A^T=A shortcut."""
    rng = np.random.default_rng(5)
    x_true = np.zeros((50, 90)); x_true[15:35, 25:65] = 1.0
    k = np.zeros((11, 11)); k[2:9, 1:6] = 1.0; k /= k.sum()  # off-centre box
    B = Blur(k)
    b = np.clip(B.forward(x_true) + 0.01 * rng.standard_normal(x_true.shape), 0, 1)
    good = fista_tv(B, b, 1e-3, maxiters=80)

    class Shortcut(Blur):
        def adjoint(self, y):
            return self.forward(y)

    bad = fista_tv(Shortcut(k), b, 1e-3, maxiters=80)
    e = lambda z: float(np.mean((z - x_true) ** 2))
    assert e(good) < e(bad)
