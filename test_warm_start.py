"""poisson_glm's start option (fit_one w_init/b_init, fit_units_alpha_start): fast CPU tier."""
import numpy as np
import jax.numpy as jnp

import poisson_glm as pg


def _data(T=3000, P=12, U=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, P)).astype(np.float32)
    W = (0.3 * rng.standard_normal((P, U))).astype(np.float32)
    Y = rng.poisson(np.exp(X @ W - 1.0)).astype(np.float32)
    return jnp.asarray(X), jnp.asarray(Y)


def test_default_start_is_unchanged():
    X, Y = _data()
    a = jnp.full(Y.shape[1], 1e-3)
    W1, b1, n1, c1 = pg.fit_units_alpha(X, Y, a, 0.0, 1.0, 3000, 1e-9)
    P, U = X.shape[1], Y.shape[1]
    W2, b2, n2, c2 = pg.fit_units_alpha_start(X, Y, a, 0.0, jnp.zeros((P, U)), jnp.log(Y.mean(0)), 1.0, 3000, 1e-9)
    assert np.allclose(W1, W2, atol=1e-6) and np.allclose(b1, b2, atol=1e-6)


def test_a_warm_start_reaches_the_same_solution_in_fewer_iterations():
    # tol 1e-6, not 1e-8: in float32 on a GPU one of the 4 units never met 1e-8 in 5000 iterations (Kempner H100,
    # job 866246, 10 Dec 2026), while the CPU met it; the warm start's point doesn't depend on the last digits.
    X, Y = _data()
    a = jnp.full(Y.shape[1], 1e-3)
    W, b, n_cold, conv = pg.fit_units_alpha(X, Y, a, 0.0, 1.0, 5000, 1e-6)
    assert bool(np.all(conv))
    W2, b2, n_warm, conv2 = pg.fit_units_alpha_start(X, Y, a, 0.0, W, b, 1.0, 5000, 1e-6)
    assert bool(np.all(conv2)) and np.all(np.asarray(n_warm) < np.asarray(n_cold))
    assert np.allclose(W, W2, atol=1e-4)
    rng = np.random.default_rng(3)                     # convex: any start ends at the same fit
    W3, b3, _, conv3 = pg.fit_units_alpha_start(X, Y, a, 0.0, jnp.asarray(rng.standard_normal(W.shape) * 0.5,
                                                dtype=jnp.float32), b + 0.5, 1.0, 20000, 1e-6)
    assert bool(np.all(conv3)) and np.allclose(W, W3, atol=2e-3)
