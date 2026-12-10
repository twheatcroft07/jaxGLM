"""Regression tests for three bugs fixed in commit 60b6eb0 (2026-06). Each pins a specific failure
mode the prior unit tests did NOT exercise (they gave false-green), so the bugs can't silently
reappear.
"""
import numpy as np
import jax.numpy as jnp

import poisson_glm as pg
import encoding as enc
import design as dz


def test_unstandardize_weights_multi_unit():
    """Bug: `w_z / std` broadcast (P,U)/(P,) crashed, and the intercept term summed to a scalar
    instead of per-unit. Pin both the many-unit and the single-unit paths."""
    P, U = 5, 4
    rng = np.random.default_rng(0)
    w_z = jnp.asarray(rng.standard_normal((P, U)))
    b_z = jnp.asarray(rng.standard_normal(U))
    mean = jnp.asarray(rng.standard_normal(P))
    std = jnp.asarray(rng.random(P) + 0.5)

    w, b = pg.unstandardize_weights(w_z, b_z, mean, std)
    assert w.shape == (P, U) and b.shape == (U,)
    assert np.allclose(np.asarray(w), np.asarray(w_z) / np.asarray(std)[:, None])
    exp_b = np.asarray(b_z) - (np.asarray(w_z) * (np.asarray(mean) / np.asarray(std))[:, None]).sum(0)
    assert np.allclose(np.asarray(b), exp_b)

    # single-unit (1-D) path must still work
    w1, b1 = pg.unstandardize_weights(w_z[:, 0], float(b_z[0]), mean, std)
    assert np.asarray(w1).shape == (P,)


def test_frac_deviance_explained_returns_triple():
    """Bug: run_pipeline did `np.asarray(frac_deviance_explained(...))` expecting one array, but it
    returns (d2, dev_m, dev_0) -> medianing the whole tuple reported D2 like 4141. Pin the contract:
    3-tuple, per-unit, and d2 <= 1."""
    rng = np.random.default_rng(1)
    y = jnp.asarray(rng.poisson(2.0, (300, 3)).astype(float))
    mu = jnp.asarray(np.full((300, 3), 2.0))
    out = pg.frac_deviance_explained(y, mu, y.mean(0), "poisson")
    assert isinstance(out, tuple) and len(out) == 3
    d2, dev_m, dev_0 = out
    assert np.asarray(d2).shape == (3,)
    assert np.all(np.asarray(d2) <= 1.0 + 1e-6)


def test_one_se_never_picks_smaller_alpha():
    """Bug: plain-argmin CV pinned noisy units at the grid-floor alpha -> overfit -> held-out D2 ~
    -99. The 1-SE rule must select an alpha >= the argmin alpha (more regularization, never less)."""
    rng = np.random.default_rng(2)
    T = 1500
    events = {f"e{j}": (rng.random(T) < 0.03).astype(float) for j in range(6)}
    X, _ = dz.build_design(events, range(-3, 6))
    P = X.shape[1]
    Wr = rng.standard_normal((P, 40)) * rng.binomial(1, 0.1, (P, 40)) * 0.3   # mostly weak units
    Y = rng.poisson(np.exp(np.clip(X @ Wr - 0.5, -6, 6))).astype(float)
    Xz, *_ = pg.standardize(jnp.asarray(X))
    Yj = jnp.asarray(Y)
    fold = (np.arange(T) % 5).astype(int)
    alphas = enc.alpha_grid(Xz, Yj, l1_ratio=0.5, n=10)

    a_plain, _ = enc.cv_select_alpha(Xz, Yj, alphas, fold_ids=fold, one_se=False, max_iter=600)
    a_se, _ = enc.cv_select_alpha(Xz, Yj, alphas, fold_ids=fold, one_se=True, max_iter=600)
    assert np.all(np.asarray(a_se) >= np.asarray(a_plain) - 1e-12), "1-SE chose a smaller alpha"
    assert np.median(a_se) >= np.median(a_plain)


# --- structural gates added from the NeuroAgent contract review -------------------------------
# These encode failures the shape-only checks provably cannot see. Each one is silent today
# without the gate: the fit succeeds and returns a number.

def test_response_cannot_predict_itself():
    """A response listed as its own predictor is exact self-prediction (D2 -> 1) with a lag window
    spanning zero. Predictors and responses are both just column lists over one table, so nothing
    else in the pipeline distinguishes them."""
    import validate as v
    import pytest
    with pytest.raises(v.DesignError, match="cannot predict itself"):
        v.check_design(np.random.randn(200, 4), np.random.randn(200, 2),
                       predictor_names=["evtA", "unit_0"], response_names=["unit_0", "unit_1"])


def test_pooling_session_scoped_responses_is_refused():
    """Unit 1 in one session is not unit 1 in the next. Pooling session-scoped responses fits one
    model over unrelated neurons and fails silently; undeclared scope is equally unsafe because
    both code paths (reused names, namespaced names) produce a wrong or accidental outcome."""
    import validate as v
    import pytest
    sess = np.array([0] * 100 + [1] * 100)
    X, Y = np.random.randn(200, 4), np.random.randn(200, 2)
    with pytest.raises(v.DesignError, match="response_scope is undeclared"):
        v.check_design(X, Y, session_ids=sess)
    with pytest.raises(v.DesignError, match="no correct way to pool"):
        v.check_design(X, Y, session_ids=sess, response_scope="session_scoped")
    v.check_design(X, Y, session_ids=sess, response_scope="shared")          # legitimate
    v.check_design(X, Y, session_ids=np.zeros(200))                          # single session


def test_events_per_free_parameter_warns():
    """Rows-per-parameter cannot see this: a long recording with few events passes it and is still
    unidentifiable, because one event constrains the whole kernel rather than one lag weight."""
    import validate as v
    import warnings as wn
    names = [f"evtA_{k}" for k in range(-5, 6)]                              # 11 lags
    with wn.catch_warnings(record=True) as w:
        wn.simplefilter("always")
        v.check_design(np.random.randn(3000, 11), np.random.randn(3000, 2),
                       names=names, n_events_per_predictor={"evtA": 5})      # 5 events < 11 lags
    assert any("constrain the kernel" in str(x.message) for x in w)
