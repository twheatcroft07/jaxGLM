"""Trial tools in encoding.py: interleaved folds, the test split and the trial-shuffle test (lane 67b, 10 Dec 2026)."""
import numpy as np
import pytest

import design as dz
import encoding as enc


def test_interleaved_folds_by_first_appearance():
    rows = np.array([7, 7, 3, 3, 3, 9, 1, 1, 5, 2])          # trials in order 7, 3, 9, 1, 5, 2
    f = enc.interleaved_folds(rows, n_folds=3)
    assert f.tolist() == [0, 0, 1, 1, 1, 2, 0, 0, 1, 2]
    assert len(enc.make_folds(len(rows), fold_ids=f)) == 3


def test_trial_test_split_every_fifth_seeded():
    m = enc.trial_test_split(23, every=5, seed=4)
    assert m.sum() in (4, 5)
    idx = np.where(m)[0]
    assert np.all(np.diff(idx) == 5)
    assert np.array_equal(m, enc.trial_test_split(23, every=5, seed=4))


def _trials(n=80, L=100, anchor=20, seed=0):
    rng = np.random.default_rng(seed)
    delay = rng.integers(10, 41, n)                            # event 10-40 bins after the anchor, varying by trial
    groups = np.repeat(np.arange(n), L)
    a = np.zeros(n * L); a[np.arange(n) * L + anchor] = 1
    return rng, delay, groups, a, n, L, anchor


def _event(delay, n, L, anchor):
    e = np.zeros(n * L); e[np.arange(n) * L + anchor + delay] = 1
    return e


def test_trial_shuffle_test_credits_event_not_trial_clock():
    rng, delay, groups, a, n, L, anchor = _trials()
    ev_basis = {"ev": dz.boxcar_basis(0, 10, 2)}
    Xa, _ = dz.basis_design({"anchor": a}, {"anchor": dz.boxcar_basis(0, 70, 5)}, groups)
    real = _event(delay, n, L, anchor)
    Xe, _ = dz.basis_design({"ev": real}, ev_basis, groups)
    clock, _ = dz.basis_design({"anchor": a}, {"anchor": dz.boxcar_basis(0, 70, 70)}, groups)
    eta = np.c_[-2.0 + 1.6 * Xe[:, :3].sum(1),              # u0: follows the event
                -2.0 + 1.2 * clock[:, 0],                     # u1: follows the trial clock only
                np.full(n * L, -2.0)]                         # u2: flat
    Y = rng.poisson(np.exp(eta)).astype(np.float32)
    Xk = enc._zscore_cols(Xa)

    def make_cols(perm):
        d = delay if perm is None else delay[perm]
        return dz.basis_design({"ev": _event(d, n, L, anchor)}, ev_basis, groups)[0]

    perms = [rng.permutation(n) for _ in range(40)]
    r = enc.trial_shuffle_test(Xk, make_cols, Y, 1e-3, perms)
    assert r["null"].shape == (40, 3)
    assert r["p_emp"][0] == pytest.approx(1 / 41) and r["p_gamma"][0] < 1e-4
    assert r["p_emp"][1] > 0.01 and r["p_emp"][2] > 0.01
    assert np.all((r["p_gamma"] > 0) & (r["p_gamma"] <= 1))


def test_one_se_paired_ignores_what_every_alpha_shares():
    """Folds whose deviances differ at every alpha alike (their sizes) swamp the original 1-SE rule, which then picks
    the top of the grid; the paired SE leaves the curve's own minimum (lane 67b, 10 Dec 2026)."""
    rng = np.random.default_rng(0)
    A, F, U = 6, 5, 3
    offset = np.array([100.0, 300.0, 50.0, 400.0, 200.0])          # the same at every alpha
    curve = np.array([5.0, 2.0, 0.0, 1.0, 4.0, 9.0])               # the alphas' own effect, alike in every fold
    D = offset[None, :, None] + curve[:, None, None] + 0.1 * rng.standard_normal((A, F, U))
    assert (enc.one_se_index(D, "fold") == A - 1).all()
    assert (enc.one_se_index(D, "paired") == 2).all()
    # a flat stretch next to the minimum is still taken, toward the larger alpha
    curve2 = np.array([5.0, 2.0, 0.0, 0.0, 4.0, 9.0])
    D2 = np.broadcast_to(offset[None, :, None] + curve2[:, None, None], (A, F, U))
    assert (enc.one_se_index(D2, "paired") == 3).all()


def test_shuffle_p_gamma_is_the_tests_own():
    """shuffle_p is the trial-shuffle test's p step, so a caller can score its own (e.g. adjusted) nulls alike."""
    rng = np.random.default_rng(3)
    null = rng.gamma(2.0, 1.5, (200, 4))
    null[:, 3] = 0.0                                          # no spread: falls back to the empirical p
    stat = np.array([3.0, 9.0, 0.5, 1.0])
    p_emp, p_gamma = enc.shuffle_p(stat, null)
    assert np.allclose(p_emp, (1 + (null >= stat).sum(0)) / 201)
    from scipy.stats import gamma
    m, v = null[:, 0].mean(), null[:, 0].var(ddof=1)
    assert p_gamma[0] == pytest.approx(gamma.sf(3.0, m * m / v, scale=v / m))
    assert p_gamma[1] < p_gamma[0] < p_gamma[2] and p_gamma[3] == p_emp[3]
