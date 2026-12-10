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
