"""Encoding-model orchestration on top of poisson_glm's batched solver.

Two outputs, both per unit and both family-agnostic ('poisson' spikes / 'gaussian' continuous):

  cv_select_alpha       -- choose elastic-net strength (lambda) per unit by held-out deviance
  predictor_importance  -- held-out D^2 of the full model, and of the model with each predictor
                           GROUP removed; the drop (delta-D^2) is that group's encoding
                           contribution. This is the core scientific figure.

D^2 is computed held-out (cross-validated): for each fold we fit on the train rows and score
deviance on the held-out rows, against an intercept-only null also fit on train. So delta-D^2 is
an out-of-sample contribution, not an in-sample one. The per-unit lambda is selected first (on
the full model) and then reused for the full and ablated fits -- a controlled ablation.
"""
import warnings
import numpy as np
import jax.numpy as jnp
from scipy.stats import wilcoxon

import poisson_glm as pg


def make_folds(T, n_folds=5, fold_ids=None):
    """Return a list of held-out index arrays. If fold_ids (length T) is given, fold by it
    (e.g. one fold per trial-block); otherwise split into contiguous blocks."""
    if fold_ids is not None:
        fold_ids = np.asarray(fold_ids)
        return [np.where(fold_ids == f)[0] for f in np.unique(fold_ids)]
    edges = np.linspace(0, T, n_folds + 1).astype(int)
    return [np.arange(edges[i], edges[i + 1]) for i in range(n_folds)]


def _heldout_deviance(X, Y, alpha_per_unit, l1_ratio, folds, family, kw):
    """Per-unit summed held-out model and null deviance over folds. alpha_per_unit: (U,)."""
    T, U = Y.shape
    allidx = np.arange(T)
    dev = np.zeros(U)
    devnull = np.zeros(U)
    for te in folds:
        tr = np.setdiff1d(allidx, te)
        W, b, _, _ = pg.fit_units_alpha(X[tr], Y[tr], jnp.asarray(alpha_per_unit), l1_ratio,
                                        kw["L0"], kw["max_iter"], kw["tol"], family)
        mu = pg.predict_rate(X[te], W, b, family)
        dev += np.asarray(pg.deviance(Y[te], mu, family))
        mu0 = jnp.broadcast_to(Y[tr].mean(0)[None, :], Y[te].shape)   # intercept-only null
        devnull += np.asarray(pg.deviance(Y[te], mu0, family))
    return dev, devnull


def alpha_grid(X, Y, l1_ratio=0.5, n=50, ratio=1e-3):
    """Data-driven log-spaced elastic-net `alpha` grid for cross-validation.

    Returns `n` alphas from `alpha_max` (the smallest alpha that zeros ALL weights) down to
    `alpha_max * ratio`, log-spaced — the standard glmnet-style range, computed from the data
    rather than guessed. `alpha_max` is the KKT bound at w=0 for the mean-loss objective:

        alpha_max = max_j |X_jᵀ (y − mean(y))| / (T · l1_ratio)

    `X` should be standardized `(T, P)`; `Y` is `(T, U)` and the grid covers every unit (top =
    max alpha_max across units). Family-agnostic: `mean(y)` is the intercept-only prediction for
    both Poisson and Gaussian. For ridge (`l1_ratio≈0`) a small surrogate l1_ratio avoids the
    division by zero and gives a sensible scale (same grid shape). Feed the result to
    `cv_select_alpha` / `predictor_importance` / the significance tests.
    """
    X = np.asarray(X); Y = np.asarray(Y); T = Y.shape[0]
    lr = max(float(l1_ratio), 1e-2)
    r0 = Y - Y.mean(0)[None, :]                          # intercept-only residual, per unit
    amax = (np.abs(X.T @ r0) / T).max(0) / lr            # per-unit alpha_max -> (U,)
    top = max(float(amax.max()), 1e-8)
    return np.geomspace(top * ratio, top, n)


def one_se_index(cv_dev_folds, se="fold"):
    """The 1-SE rule on per-fold held-out deviances (A, F, U), alphas ascending: each unit's index of the LARGEST
    alpha whose mean deviance over folds is within one standard error of its minimum.

    se="fold": the SE is the spread of each alpha's fold deviances, std (ddof 0) / sqrt(F) (the original rule).
        That spread includes what differs between folds at every alpha alike (their sizes and spike counts), so with
        few, unequal folds it can exceed the whole curve and the rule picks the top of the grid.
    se="paired": the SE of each alpha's per-fold difference from the best alpha, std (ddof 1) / sqrt(F); the
        fold-to-fold variation common to all alphas cancels, as in a paired test."""
    D = np.asarray(cv_dev_folds, dtype=float)
    A, F, U = D.shape
    u = np.arange(U)
    m = D.mean(1)                                                         # (A,U)
    best = np.argmin(m, axis=0)                                           # (U,)
    if se == "fold":
        within = m <= (m[best, u] + D.std(1)[best, u] / np.sqrt(max(F, 1)))[None, :]
    elif se == "paired":
        d = D - D[best, :, u].T[None]                                     # (A,F,U), zero at best
        s = d.std(1, ddof=1) / np.sqrt(F) if F > 1 else np.zeros((A, U))
        within = (m - m[best, u][None, :]) <= s
    else:
        raise ValueError(f"se must be 'fold' or 'paired', not {se!r}")
    last_ok = (A - 1) - within[::-1].argmax(0)                            # largest-alpha index within 1 SE
    return np.where(within.any(0), last_ok, best)


def cv_select_alpha(X, Y, alphas, l1_ratio=0.5, fold_ids=None, n_folds=5, family="poisson",
                    L0=1.0, max_iter=2000, tol=1e-8, one_se=False, se="fold"):
    """Pick alpha per unit by held-out deviance. Returns (alpha_star (U,), cv_dev (A,U)).

    one_se=True applies the standard 1-SE rule: pick the LARGEST alpha (most regularization)
    whose mean CV deviance is within one cross-fold standard error of that unit's minimum. This
    guards against selecting the grid-floor alpha and overfitting on noisy units (which otherwise
    drives held-out D^2 to large negatives, e.g. -99). Default False keeps the plain-argmin
    behaviour the reproductions were validated against. `alphas` must be ascending (alpha_grid is).
    se: which standard error the rule uses, "fold" (default, the original) or "paired" (see one_se_index).
    """
    X = jnp.asarray(X); Y = jnp.asarray(Y)
    T, U = Y.shape
    folds = make_folds(T, n_folds, fold_ids)
    alphas = np.asarray(alphas)
    A, F = len(alphas), len(folds)
    cv_dev_folds = np.zeros((A, F, U))
    allidx = np.arange(T)
    for fi, te in enumerate(folds):
        tr = np.setdiff1d(allidx, te)
        Wg, bg, _, _ = pg.fit_units_grid(X[tr], Y[tr], jnp.asarray(alphas), l1_ratio,
                                         L0, max_iter, tol, family)         # (A,P,U),(A,U)
        for a in range(A):
            mu = pg.predict_rate(X[te], Wg[a], bg[a], family)
            cv_dev_folds[a, fi] = np.asarray(pg.deviance(Y[te], mu, family))
    cv_dev = cv_dev_folds.sum(1)                                            # (A,U), unchanged return
    if one_se:
        alpha_star = alphas[one_se_index(cv_dev_folds, se)]
    else:
        alpha_star = alphas[np.argmin(cv_dev, axis=0)]
    return alpha_star, cv_dev


def regularization_path(X, Y, alphas, l1_ratio=0.5, fold_ids=None, n_folds=5, family="poisson",
                        L0=1.0, max_iter=2000, tol=1e-8):
    """For each alpha: full-data fit -> mean data term & mean penalty term (across units), plus
    the mean held-out CV deviance. Returns dict {alphas, data, penalty, cv_dev (each (A,)),
    alpha_cvmin} -- the 'are we in the right scale?' diagnostic. Plot with
    viz.plot_regularization_path: data term rises, penalty bumps, CV deviance dips at the sweet
    spot. Standardize X first."""
    X = jnp.asarray(X); Y = jnp.asarray(Y)
    alphas = np.asarray(alphas)
    _, cv_dev_AU = cv_select_alpha(X, Y, alphas, l1_ratio, fold_ids, n_folds, family, L0, max_iter, tol)
    cv_dev = cv_dev_AU.mean(1)                                       # mean over units
    Wg, bg, _, _ = pg.fit_units_grid(X, Y, jnp.asarray(alphas), l1_ratio, L0, max_iter, tol, family)
    recon = np.zeros(len(alphas)); penalty = np.zeros(len(alphas))
    for a in range(len(alphas)):
        ot = pg.objective_terms(X, Y, Wg[a], bg[a], float(alphas[a]), l1_ratio, family)
        recon[a] = float(np.asarray(ot["recon"]).mean())            # deviance/(2T), >= 0
        penalty[a] = float(np.asarray(ot["penalty"]).mean())
    return dict(alphas=alphas, recon=recon, penalty=penalty, cv_dev=cv_dev,
                alpha_cvmin=float(alphas[int(np.argmin(cv_dev))]))


def predictor_importance(X, Y, subsets, alphas, l1_ratio=0.5, fold_ids=None, n_folds=5,
                         family="poisson", L0=1.0, max_iter=2000, tol=1e-8, one_se=False, alpha_star=None,
                         se="fold"):
    """Held-out D^2 of the full model and delta-D^2 for removing each predictor group.

    subsets: {group_name: array_of_column_indices_to_drop}.
    one_se: pass through to cv_select_alpha's 1-SE rule (robust against grid-floor overfit).
    alpha_star: optional per-unit alpha (U,) already chosen for the full model on these rows; then no
    selection is run here (cv_dev is returned as None).
    Returns dict with alpha_star (U,), d2_full (U,), delta_d2 {name: (U,)}, d2_subset {name:(U,)},
    cv_dev (A,U), and the summed held-out deviances dev_full, devnull (U,) and dev_subset {name: (U,)},
    from which a pooled D^2 over units follows.
    """
    X = jnp.asarray(X); Y = jnp.asarray(Y)
    T, U = Y.shape
    kw = dict(L0=L0, max_iter=max_iter, tol=tol)
    folds = make_folds(T, n_folds, fold_ids)

    if alpha_star is None:
        alpha_star, cv_dev = cv_select_alpha(X, Y, alphas, l1_ratio, fold_ids, n_folds, family,
                                             L0, max_iter, tol, one_se=one_se, se=se)
    else:
        alpha_star, cv_dev = np.asarray(alpha_star, dtype=float), None
    dev_full, devnull = _heldout_deviance(X, Y, alpha_star, l1_ratio, folds, family, kw)
    d2_full = 1.0 - dev_full / np.clip(devnull, 1e-10, None)

    delta_d2, d2_subset, dev_subset = {}, {}, {}
    for name, cols in subsets.items():
        Xs = X.at[:, jnp.asarray(cols)].set(0.0)            # zero the group == remove it
        dev_s, _ = _heldout_deviance(Xs, Y, alpha_star, l1_ratio, folds, family, kw)
        d2s = 1.0 - dev_s / np.clip(devnull, 1e-10, None)
        d2_subset[name] = d2s
        dev_subset[name] = dev_s
        delta_d2[name] = d2_full - d2s                       # contribution of the group
    return dict(alpha_star=alpha_star, d2_full=d2_full, delta_d2=delta_d2,
                d2_subset=d2_subset, cv_dev=cv_dev, dev_full=dev_full, devnull=devnull,
                dev_subset=dev_subset)


def _per_fold_deviance(X, Y, alpha_per_unit, l1_ratio, folds, family, kw):
    """Per-fold (not summed) held-out model and null deviance: each (n_folds, U)."""
    T, U = Y.shape
    allidx = np.arange(T)
    dev = np.zeros((len(folds), U)); devnull = np.zeros((len(folds), U))
    for i, te in enumerate(folds):
        tr = np.setdiff1d(allidx, te)
        W, b, _, _ = pg.fit_units_alpha(X[tr], Y[tr], jnp.asarray(alpha_per_unit), l1_ratio,
                                        kw["L0"], kw["max_iter"], kw["tol"], family)
        mu = pg.predict_rate(X[te], W, b, family)
        dev[i] = np.asarray(pg.deviance(Y[te], mu, family))
        mu0 = jnp.broadcast_to(Y[tr].mean(0)[None, :], Y[te].shape)
        devnull[i] = np.asarray(pg.deviance(Y[te], mu0, family))
    return dev, devnull


def wilcoxon_full_vs_null(X, Y, alphas, l1_ratio=0.5, fold_ids=None, n_folds=10, family="poisson",
                          L0=1.0, max_iter=2000, tol=1e-8, null_cols=None, alpha_star=None,
                          alpha_null=None):
    """Per-unit Wilcoxon signed-rank test that the full model beats the intercept-only null,
    paired across CV folds on held-out deviance (the refactoredHarveyGLM test). One-sided.
    Note: min achievable p ~ 2^-n_folds, so use enough folds (default 10). Returns dict with
    stat, pvalue, significant (U,).

    null_cols: optional column indices of a reduced null model (e.g. slow-drift regressors that every
    model keeps), fitted at alpha_null (U,), which is then required; default the intercept-only null.
    alpha_star: optional per-unit alpha for the full model; default chosen here by CV on `alphas`."""
    X = jnp.asarray(X); Y = jnp.asarray(Y); U = Y.shape[1]
    kw = dict(L0=L0, max_iter=max_iter, tol=tol)
    folds = make_folds(Y.shape[0], n_folds, fold_ids)
    if alpha_star is None:
        alpha_star, _ = cv_select_alpha(X, Y, alphas, l1_ratio, fold_ids, n_folds, family, L0, max_iter, tol)
    dev, devnull = _per_fold_deviance(X, Y, alpha_star, l1_ratio, folds, family, kw)
    if null_cols is not None:
        if alpha_null is None:
            raise ValueError("a reduced null needs its own alpha (alpha_null)")
        devnull, _ = _per_fold_deviance(X[:, jnp.asarray(null_cols)], Y, alpha_null, l1_ratio, folds,
                                        family, kw)
    diff = devnull - dev                                     # > 0 => full model better per fold
    stat = np.full(U, np.nan); pval = np.ones(U)
    for u in range(U):
        d = diff[:, u]
        if np.allclose(d, 0):
            continue
        try:
            stat[u], pval[u] = wilcoxon(d, alternative="greater")
        except ValueError:
            pass
    return dict(stat=stat, pvalue=pval, significant=pval < 0.05, alpha_star=alpha_star)


def _cv_selected_d2(X, Y, alphas, l1_ratio, fold_ids, n_folds, family, kw):
    """Held-out D^2 per unit AFTER selecting alpha by CV on this same (X, Y). This is the full
    statistic whose null distribution the permutation test approximates -- alpha selection is part
    of it, so it must be re-run on every shuffle (see permutation_null_d2)."""
    folds = make_folds(Y.shape[0], n_folds, fold_ids)
    alpha_star, _ = cv_select_alpha(X, Y, alphas, l1_ratio, fold_ids, n_folds, family,
                                    kw["L0"], kw["max_iter"], kw["tol"])
    dev, devnull = _heldout_deviance(X, Y, alpha_star, l1_ratio, folds, family, kw)
    return 1.0 - dev / np.clip(devnull, 1e-10, None), alpha_star


def permutation_null_d2(X, Y, alpha, l1_ratio=0.5, fold_ids=None, n_folds=5, family="poisson",
                        n_perm=200, seed=0, select_alpha=False, L0=1.0, max_iter=2000, tol=1e-8):
    """Per-unit significance of held-out D^2 against a circular-shift null. The response is
    circularly shifted relative to the design by random offsets (preserving each signal's own
    autocorrelation while destroying the design relationship); the statistic is recomputed each
    time. p = (1 + #{null D^2 >= observed}) / (n_perm + 1). Returns dict d2_obs, pvalue, significant.

    Validity hinges on the observed fit and the shuffles being *exchangeable* under H0 -- i.e. the
    exact same Y -> D^2 procedure applied to each. Two ways to get that:

    * FAST (default, `select_alpha=False`): `alpha` is a FIXED regularization (scalar or per-unit
      (U,)) used identically for the observed fit and every shuffle. Each shuffle is then just one
      held-out CV pass -- no inner alpha search -- so it's ~len(grid) x cheaper. For the test to be
      valid `alpha` must not be tuned to the observed design alignment (pass a standard value, or an
      alpha chosen on separate data; using the full-fit CV alpha is the common pragmatic choice and
      only mildly optimistic).

    * FAITHFUL (`select_alpha=True`): `alpha` is treated as a CV *grid* and re-selected by
      cross-validation inside the observed fit AND inside every shuffle, making the *CV-selected*
      D^2 the test statistic. Correct but ~len(grid)*n_folds x slower per shuffle. NB selecting
      alpha once on the observed data and reusing it for the shuffles (without re-selecting) is
      anti-conservative -- it hands the observed fit an alpha tuned to its own (possibly spurious)
      structure while the null can't -- which is exactly why this is all-or-nothing.

    Calibration (FPR ~ alpha, p-values ~ uniform) is checked in test_significance_calibration.py.
    NOTE: well-calibrated for Gaussian (FPR ~ 0.06); mildly anti-conservative for Poisson
    (FPR ~ 0.095) because circular-shift nulls don't fully destroy count structure under the log
    link -- for strict Poisson significance prefer wilcoxon_full_vs_null."""
    if family == "poisson":
        warnings.warn("permutation_null_d2 is mildly anti-conservative for Poisson (FPR ~ 0.095 at "
                      "alpha=0.05); prefer wilcoxon_full_vs_null, or read p as a lower bound.",
                      stacklevel=2)
    X = jnp.asarray(X); Y = jnp.asarray(Y); T, U = Y.shape
    kw = dict(L0=L0, max_iter=max_iter, tol=tol)
    if select_alpha:
        stat = lambda Yp: _cv_selected_d2(X, Yp, alpha, l1_ratio, fold_ids, n_folds, family, kw)[0]
    else:
        folds = make_folds(T, n_folds, fold_ids)
        a = np.broadcast_to(np.asarray(alpha, dtype=float), (U,)).copy()
        def stat(Yp):
            dev, devnull = _heldout_deviance(X, Yp, a, l1_ratio, folds, family, kw)
            return 1.0 - dev / np.clip(devnull, 1e-10, None)
    d2_obs = stat(Y)
    Ynp = np.asarray(Y)
    rng = np.random.default_rng(seed)
    null_ge = np.zeros(U)
    for _ in range(n_perm):
        sh = int(rng.integers(T // 10, T - T // 10))         # avoid near-zero shifts
        Yp = jnp.asarray(np.roll(Ynp, sh, axis=0))
        null_ge += stat(Yp) >= d2_obs
    pval = (1.0 + null_ge) / (n_perm + 1.0)
    return dict(d2_obs=np.asarray(d2_obs), pvalue=pval, significant=pval < 0.05)


# ------------------------------------------------------------------ trials: interleaved folds, test split, shuffle test
def interleaved_folds(trial_of_row, n_folds=5):
    """Fold id per row (pass as fold_ids): the trials, in order of first appearance, go to folds 0, 1, ..., n_folds-1,
    0, 1, ... Every fold then spans the whole session, so a slow-drift regressor is never extrapolated over a held-out
    block of trials."""
    t = np.asarray(trial_of_row)
    _, first, inv = np.unique(t, return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(first))
    return (rank[inv.ravel()] % int(n_folds)).astype(int)


def trial_test_split(n_trials, every=5, seed=0):
    """Test-set mask over trials (n_trials,): every `every`-th trial from an offset drawn with `seed`."""
    off = int(np.random.default_rng(seed).integers(int(every)))
    return (np.arange(int(n_trials)) - off) % int(every) == 0


def _zscore_cols(G, eps=1e-8):
    G = np.asarray(G, dtype=float)
    sd = G.std(0)
    return (G - G.mean(0)) / np.where(sd < eps, 1.0, sd)


def trial_shuffle_test(X_keep, make_cols, Y, alpha, perms, l1_ratio=0.0, family="poisson", L0=1.0,
                       max_iter=1000, tol=1e-7, zscore=True):
    """Do some columns carry information beyond the rest of the design, judged against the same columns rebuilt with
    the trials shuffled?

    X_keep    : (T, Pk) columns in every fit (standardized as wanted).
    make_cols : perm -> (T, Pg), the tested columns; perm None gives the real ones. The caller says what a permutation
                does, e.g. give each trial another trial's delays of the tested events after a trial anchor (a
                trial-clock null: only timing that varies from trial to trial can beat it).
    alpha     : (U,) or scalar, fixed for every fit, so nothing is tuned to the real columns (take it from the model
                without them).
    perms     : a sequence of permutations, passed to make_cols one by one.
    zscore    : z-score the tested columns of every draw (as the real ones).
    Statistic per unit: the in-sample deviance of the X_keep-only fit minus that of the X_keep + tested fit (> 0 when
    the tested columns help). Every fit uses the same alpha and rows, so the real and the shuffled fits are
    exchangeable under the null. Null fits start from the real fit (warm starts).
    Returns dict stat (U,), null (n_perm, U), p_emp (U,) = (1 + #{null >= stat}) / (n_perm + 1), and p_gamma (U,): the
    upper tail of a gamma matched to the null's mean and variance (Satterthwaite's approximation of a deviance
    difference), finer than p_emp's floor of 1 / (n_perm + 1) when many tests are corrected together; p_emp where
    the null's mean or variance is not positive (shuffle_p). Also dev_keep, dev_real (U,)."""
    Y = jnp.asarray(Y)
    U = Y.shape[1]
    a = jnp.asarray(np.broadcast_to(np.asarray(alpha, dtype=float), (U,)).copy(), dtype=Y.dtype)
    Xk = jnp.asarray(X_keep, dtype=Y.dtype)
    prep = _zscore_cols if zscore else (lambda G: np.asarray(G, dtype=float))
    Wk, bk, _, _ = pg.fit_units_alpha(Xk, Y, a, l1_ratio, L0, max_iter, tol, family)
    dev_keep = np.asarray(pg.deviance(Y, pg.predict_rate(Xk, Wk, bk, family), family))

    def fit_dev(G, W0=None, b0=None):
        X = jnp.concatenate([Xk, jnp.asarray(prep(G), dtype=Y.dtype)], 1)
        if W0 is None:
            W, b, _, _ = pg.fit_units_alpha(X, Y, a, l1_ratio, L0, max_iter, tol, family)
        else:
            W, b, _, _ = pg.fit_units_alpha_start(X, Y, a, l1_ratio, W0, b0, L0, max_iter, tol, family)
        return np.asarray(pg.deviance(Y, pg.predict_rate(X, W, b, family), family)), W, b

    dev_real, W_real, b_real = fit_dev(make_cols(None))
    stat = dev_keep - dev_real
    null = np.zeros((len(perms), U))
    for i, p in enumerate(perms):
        null[i] = dev_keep - fit_dev(make_cols(p), W_real, b_real)[0]
    p_emp, p_gamma = shuffle_p(stat, null)
    return dict(stat=stat, null=null, p_emp=p_emp, p_gamma=p_gamma, dev_keep=dev_keep, dev_real=dev_real)


def shuffle_p(stat, null):
    """trial_shuffle_test's p's from its statistic (U,) and null (n_perm, U): p_emp = (1 + #{null >= stat}) /
    (n_perm + 1), and p_gamma, the upper tail of a gamma matched to the null's mean and variance (p_emp where either
    is not positive)."""
    from scipy.stats import gamma as _gamma
    stat, null = np.asarray(stat, dtype=float), np.asarray(null, dtype=float)
    n = null.shape[0]
    p_emp = (1.0 + (null >= stat[None, :]).sum(0)) / (n + 1.0)
    m = null.mean(0)
    v = null.var(0, ddof=1) if n > 1 else np.zeros(null.shape[1])
    ok = (m > 0) & (v > 0)
    p_gamma = p_emp.copy()
    p_gamma[ok] = _gamma.sf(stat[ok], m[ok] ** 2 / v[ok], scale=v[ok] / m[ok])
    return p_emp, p_gamma
