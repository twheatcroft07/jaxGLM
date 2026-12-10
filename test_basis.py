"""Kernel bases (design.raised_cosine_basis, boxcar_basis, basis_design, kernels_from_basis): fast CPU tier."""
import numpy as np
import pytest

import design as dz


@pytest.mark.parametrize("lo,hi,w", [(-30, 50, 2), (-30, 50, 4), (-20, 220, 10), (0, 7, 8), (-3, 3, 16)])
def test_raised_cosines_tile_the_window(lo, hi, w):
    lags, B = dz.raised_cosine_basis(lo, hi, w)
    assert lags[0] == lo and lags[-1] == hi and B.shape[0] == hi - lo + 1
    assert np.allclose(B.sum(1), 1.0)                     # a partition of unity: a flat kernel is representable
    assert B.max() <= 1.0 + 1e-12 and B.min() >= 0.0
    assert (B.any(0)).all()                               # no empty bump


def test_raised_cosine_peaks_are_width_apart_and_half_height_at_half_width():
    lags, B = dz.raised_cosine_basis(0, 40, 8)
    peaks = lags[B.argmax(0)]
    assert np.all(np.diff(peaks) == 8)
    c = peaks[2]
    j = 2
    assert B[lags == c + 4, j][0] == pytest.approx(0.5)   # full width at half height = width


@pytest.mark.parametrize("step", [1, 2, 4, 8])
def test_boxcar_is_one_weight_per_step(step):
    lags, B = dz.boxcar_basis(-30, 50, step)
    assert np.allclose(B.sum(1), 1.0) and set(np.unique(B)) <= {0.0, 1.0}
    assert B.shape[1] == int(np.ceil(81 / step))
    if step == 1:
        assert np.array_equal(B, np.eye(81))


def test_basis_design_with_identity_basis_equals_the_shift_design():
    rng = np.random.default_rng(0)
    T = 500
    v = (rng.random(T) < 0.02).astype(float)
    groups = np.repeat(np.arange(5), 100)
    Xs, _ = dz.build_design({"e": v}, range(-10, 21), groups=groups)
    Xb, names = dz.basis_design({"e": v}, {"e": dz.boxcar_basis(-10, 20, 1)}, groups=groups)
    assert np.array_equal(Xs, Xb) and names[0] == "e_b0" and len(names) == 31


def test_basis_design_keeps_unbased_columns_and_recovers_a_kernel():
    rng = np.random.default_rng(1)
    T = 4000
    v = (rng.random(T) < 0.01).astype(float)
    drift = np.linspace(-1, 1, T)
    bases = {"e": dz.raised_cosine_basis(-5, 30, 4), "drift": None}
    X, names = dz.basis_design({"e": v, "drift": drift}, bases)
    assert names[-1] == "drift" and np.array_equal(X[:, -1], drift)
    lags, B = bases["e"]
    w_true = np.sin(np.linspace(0, np.pi, B.shape[1]))
    y = X[:, :-1] @ w_true
    w_hat, *_ = np.linalg.lstsq(X[:, :-1], y, rcond=None)
    K = dz.kernels_from_basis(np.r_[w_hat, 0.0][:, None], names, bases)
    assert np.allclose(K["e"][1][:, 0], B @ w_true, atol=1e-8) and np.array_equal(K["e"][0], lags)


def test_bump_response_lands_at_its_lag():
    """An event followed 14 bins later by a response (a bump's centre): the kernel from bumps peaks at lag 14, and
    one between two centres (lag 12) peaks within half a bump's width of it."""
    T = 3000
    v = np.zeros(T); v[50::150] = 1.0
    bases = {"e": dz.raised_cosine_basis(-10, 40, 4)}
    X, names = dz.basis_design({"e": v}, bases)
    for lag, tol in ((14, 0), (12, 2)):
        y = np.zeros(T); y[50 + lag::150] = 1.0
        w, *_ = np.linalg.lstsq(X, y, rcond=None)
        lags, k = dz.kernels_from_basis(w[:, None], names, bases)["e"]
        assert abs(lags[np.argmax(k[:, 0])] - lag) <= tol
