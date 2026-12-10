"""Design-matrix construction for jaxGLM: bin raw event/spike/signal times onto a time grid,
then expand predictors into shift-kernels. A jaxGLM-native port of the Sabatini `sglm` tooling.

Units convention (this is the only place physical time enters the pipeline):
  - raw inputs are in SECONDS: spike/event times, t_start, bin_width.
  - `bin_width` (seconds) defines the grid; everything downstream is indexed in BINS.
  - `shifts` in build_design are integer BIN lags (a +k column = predictor k bins later, so the
    coefficient on `name_+k` is the response k bins AFTER the event; -k is before). Zero-filled
    at edges (no wraparound) -- matches pandas `.shift` / sglm.
  - counts (spikes per bin) and indicator values are dimensionless.

Pure numpy (no jax/pandas) so it composes with anything; the binned X/Y feed straight into
poisson_glm / encoding.
"""
import re
import numpy as np


# ------------------------------------------------------------------- binning (seconds -> bins)
def make_grid(t_start, t_stop, bin_width):
    """Define the time grid. t_start/t_stop/bin_width in SECONDS. Returns (t_start, bin_width,
    n_bins); n_bins covers [t_start, t_stop)."""
    n_bins = int(np.floor((t_stop - t_start) / bin_width))
    return t_start, bin_width, n_bins


def bin_spikes(spike_times, spike_units, n_units, t_start, bin_width, n_bins):
    """Spike counts per bin per unit -> Y (n_bins, n_units).
    spike_times : array, SECONDS.  spike_units : int array, the unit column (0..n_units-1) for
    each spike; negative / out-of-range entries are dropped.  t_start, bin_width : SECONDS."""
    bi = np.floor((np.asarray(spike_times) - t_start) / bin_width).astype(int)
    su = np.asarray(spike_units)
    keep = (bi >= 0) & (bi < n_bins) & (su >= 0) & (su < n_units)
    Y = np.zeros((n_bins, n_units))
    np.add.at(Y, (bi[keep], su[keep]), 1.0)
    return Y


def events_from_times(event_times, t_start, bin_width, n_bins):
    """Binary indicator (n_bins,) with 1.0 in the bin containing each event time.
    event_times, t_start, bin_width : SECONDS. NaN / out-of-range events are dropped."""
    bi = np.floor((np.asarray(event_times, dtype=float) - t_start) / bin_width)
    bi = bi[np.isfinite(bi)].astype(int)
    bi = bi[(bi >= 0) & (bi < n_bins)]
    v = np.zeros(n_bins)
    v[bi] = 1.0
    return v


def resample_continuous(sample_times, values, t_start, bin_width, n_bins):
    """Average a continuous signal (e.g. photometry) onto the grid -> (n_bins,).
    sample_times, t_start, bin_width : SECONDS. Empty bins are 0."""
    bi = np.floor((np.asarray(sample_times) - t_start) / bin_width).astype(int)
    vals = np.asarray(values, dtype=float)
    keep = (bi >= 0) & (bi < n_bins)
    out = np.zeros(n_bins); cnt = np.zeros(n_bins)
    np.add.at(out, bi[keep], vals[keep]); np.add.at(cnt, bi[keep], 1.0)
    return out / np.maximum(cnt, 1.0)


def shift_signal(v, k, groups=None):
    """Shift a 1-D array by k samples with zero fill. +k moves values forward in time (later).

    If `groups` (length-T labels, one per bin) is given, the shift is confined within each group:
    a value is never pulled across a group boundary (zero-filled instead). Use this to stop event
    kernels from bleeding across session/trial boundaries when blocks are concatenated into one
    grid -- the jaxGLM equivalent of sglm's `shift_bounding_column='SessionName'`. Groups are
    assumed contiguous (the usual time-ordered case); a value at destination bin i is kept only if
    its source bin i-k carries the same label."""
    v = np.asarray(v, dtype=float)
    out = np.zeros_like(v)
    if k == 0:
        out[:] = v
    elif k > 0:
        out[k:] = v[:-k]
    else:
        out[:k] = v[-k:]
    if groups is not None:
        g = np.asarray(groups)
        idx = np.arange(len(v))
        src = idx - k                                   # destination i pulls from source i-k
        same = (src >= 0) & (src < len(v))
        same[same] &= g[src[same]] == g[idx[same]]      # ...only if same group label
        out[~same] = 0.0
    return out


def events_from_indices(indices, T):
    """Binary indicator vector of length T with 1.0 at each valid BIN index (use when events are
    already given as grid indices, e.g. NWB trial-table '*_index' columns; for event times in
    seconds use events_from_times). NaN / out-of-range indices are dropped."""
    v = np.zeros(T)
    idx = np.asarray(indices, dtype=float)
    idx = idx[np.isfinite(idx)]
    idx = idx[(idx >= 0) & (idx < T)].astype(int)
    v[idx] = 1.0
    return v


def build_design(predictors, shifts, groups=None):
    """Expand predictors into a shift-kernel design matrix.

    predictors : dict {name: 1-D array length T} -- event indicators or continuous regressors,
                 already on the time grid (n_bins long).
    shifts     : integer BIN lags -- a range / list applied to every predictor, OR a dict
                 {name: list_of_shifts} for per-predictor windows. (To express a window in
                 seconds, divide by bin_width: e.g. +/-0.5 s at 20 ms -> range(-25, 26).)
    groups     : optional length-T labels (e.g. session or trial id per bin). When given, shifts
                 do not cross group boundaries -- essential when several sessions/trials are
                 concatenated into one grid, so a kernel near a boundary doesn't pull data from
                 the neighbouring block. The sglm `shift_bounding_column` equivalent. Build it with
                 `group_ids_from_labels`.
    Returns (X (T, total_shifts), names) where names are '{predictor}_{shift}'. No intercept
    column (the solver adds the intercept). Next: z-score with `poisson_glm.standardize(X)`, then
    fit with `poisson_glm.fit_units(Xz, Y, ...)` (or run `encoding.cv_select_alpha` /
    `encoding.predictor_importance`). The solver, standardize, and family live in poisson_glm.py;
    CV / importance / significance live in encoding.py.
    """
    keys = list(predictors)
    cols, names = [], []
    for name in keys:
        sh = shifts[name] if isinstance(shifts, dict) else list(shifts)
        v = np.asarray(predictors[name], dtype=float)
        for k in sh:
            cols.append(shift_signal(v, k, groups))
            names.append(f"{name}_{k}")
    return np.stack(cols, 1), names


def group_ids_from_labels(*label_arrays):
    """Turn one or more per-bin label arrays (e.g. SessionName, or SessionName + TrialNumber) into
    a contiguous integer group id per bin, for `build_design(..., groups=...)`. A new id starts
    whenever any label changes between consecutive bins (so distinct blocks that happen to reuse a
    label are still separated). Returns int array (T,)."""
    cols = [np.asarray(a) for a in label_arrays]
    T = len(cols[0])
    changed = np.zeros(T, dtype=bool)
    changed[0] = True
    for c in cols:
        changed[1:] |= c[1:] != c[:-1]
    return np.cumsum(changed) - 1


def kernels_from_weights(W, names):
    """Parse '{pred}_{shift}' column names + fitted weights W (P, U) back into per-predictor
    kernels. Returns {pred: (shifts (S,), kernel (S, U))}, each sorted by shift. Inverse of
    build_design's column layout -- use for plotting / inspecting the fitted kernels."""
    W = np.asarray(W)
    groups = {}
    for i, nm in enumerate(names):
        m = re.match(r"^(.*)_(-?\d+)$", nm)
        if m is None:
            continue
        groups.setdefault(m.group(1), []).append((int(m.group(2)), i))
    out = {}
    for pred, lst in groups.items():
        lst.sort()
        shifts = np.array([s for s, _ in lst])
        idx = [i for _, i in lst]
        out[pred] = (shifts, W[idx, :])
    return out


# ------------------------------------------------------------------- kernel bases (bumps, steps)
# A basis expresses each predictor's kernel over its BIN lags lo..hi as a few weights instead of one weight per
# lag: column j of B (L lags, K functions) is one basis function, the kernel is B @ w, and the design columns are
# the predictor's shifted copies projected on B. The shift design (build_design) is the identity basis.
def lag_range(lo, hi):
    """The integer BIN lags lo..hi, inclusive."""
    return np.arange(int(lo), int(hi) + 1)


def raised_cosine_basis(lo, hi, width):
    """Raised-cosine bumps over BIN lags lo..hi: bump j is 0.5 * (1 + cos(pi * (lag - c_j) / width)) within `width`
    bins of its centre c_j and 0 beyond, centres every `width` bins from lo until one reaches hi. `width` (bins) is
    each bump's full width at half height and the spacing, so the bumps sum to 1 at every lag. Returns (lags (L,),
    B (L, K))."""
    if width <= 0:
        raise ValueError("width must be positive")
    lags = lag_range(lo, hi)
    centres = np.arange(lo, hi + width, width, dtype=float)
    centres = centres[centres <= hi + width - 1e-9]
    if centres[-1] < hi:
        centres = np.r_[centres, centres[-1] + width]
    d = (lags[:, None] - centres[None, :]) / float(width)
    B = np.where(np.abs(d) < 1.0, 0.5 * (1.0 + np.cos(np.pi * d)), 0.0)
    keep = B.any(0)
    return lags, B[:, keep]


def boxcar_basis(lo, hi, step):
    """One free weight per time step of `step` bins over BIN lags lo..hi: column j is 1 on lags lo + j*step ..
    lo + (j+1)*step - 1 (the last step may be shorter). step=1 is the plain shift design. Returns (lags, B)."""
    if step < 1:
        raise ValueError("step must be at least 1 bin")
    lags = lag_range(lo, hi)
    j = (lags - lags[0]) // int(step)
    B = np.zeros((len(lags), int(j.max()) + 1))
    B[np.arange(len(lags)), j] = 1.0
    return lags, B


def basis_design(predictors, bases, groups=None):
    """Design columns from predictors on the grid and a basis per predictor.

    predictors : dict {name: 1-D array length T} (event indicators or regressors on the grid).
    bases      : dict {name: (lags, B)} from raised_cosine_basis / boxcar_basis; a name absent from bases, or
                 mapped to None, is one column as it stands (no lags), e.g. a slow-drift regressor.
    groups     : as in build_design: lags never cross a group boundary.
    Returns (X (T, columns), names): '{name}_b{j}' for basis function j, '{name}' for a column as it stands."""
    cols, names = [], []
    for name, v in predictors.items():
        spec = bases.get(name)
        v = np.asarray(v, dtype=float)
        if spec is None:
            cols.append(v[:, None]); names.append(str(name))
            continue
        lags, B = spec
        S = np.stack([shift_signal(v, int(k), groups) for k in lags], 1)      # (T, L)
        cols.append(S @ B)
        names += [f"{name}_b{j}" for j in range(B.shape[1])]
    return np.concatenate(cols, 1), names


def kernels_from_basis(W, names, bases):
    """Each based predictor's kernel at every lag from basis weights W (P, U): {name: (lags (L,), B @ W_name (L, U))}.
    The inverse of basis_design's layout, for plotting and for heatmaps on a common lag grid."""
    W = np.asarray(W)
    out = {}
    for name, spec in bases.items():
        if spec is None:
            continue
        lags, B = spec
        idx = [names.index(f"{name}_b{j}") for j in range(B.shape[1])]
        out[name] = (lags, B @ W[idx, :])
    return out
