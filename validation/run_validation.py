"""Ground-truth validation suite for the jaxGLM CLI.

WHAT THIS IS FOR. The `test_*.py` files at the repo root are for a developer at a terminal: they
import the library and read pass/fail lines. This suite is for an *agent* (NeuroAgent) that has
to decide whether a fit it just ran can be trusted. So it differs in three ways:

  1. It drives the **command-line path** (`jaxglm <project>/config.yaml`) end to end, because that
     is what the platform actually invokes. Testing the Python API would skip the config parsing,
     the design construction, the CV wiring and the output writing -- which is where the two bugs
     pinned in test_regressions.py actually lived.
  2. It writes a **machine-readable `validation_report.json`**: every case reports the statistic
     it measured, the threshold it was compared against, and a verdict. A model can read that; it
     cannot read pytest's exit code.
  3. It is **self-contained** -- synthetic data generated here from a fixed seed, CPU-only, no
     cluster filesystem. It runs anywhere, so it can gate a run before real data is touched.

Every case has a KNOWN right answer, so a failure localises to a specific defect rather than
just saying "numbers changed".

    python validation/run_validation.py [--outdir DIR] [--case NAME ...]

Exit status is 0 only if every case passes.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SEED = 20260728


# --------------------------------------------------------------------------------------------
# synthetic data generation
# --------------------------------------------------------------------------------------------
def simulate(kernel, n_trials, bins, n_units, baseline_rate, seed,
             n_noise_predictors=1, gain_spread=0.0):
    """Simulate spike counts driven by a KNOWN kernel on a synthetic event design.

    kernel : h[k] for k = 0..K, the log-rate bump k bins AFTER each event of `evt_signal`.
    Returns (dataframe, h) where the dataframe is the long-format contract run_pipeline reads.

    Ground truth is built with np.convolve, NOT design.shift_signal -- so a sign or off-by-one
    error in the lag convention cannot cancel out between data generation and fitting. This is
    the same guard as test_cpu.test_absolute_lag_convention_independent_groundtruth, applied
    here to the Poisson CLI path rather than a single gaussian library call.

    Convolution is done PER TRIAL, matching the boundary-aware shifting the pipeline applies
    (kernels must not bleed across trial boundaries).
    """
    rng = np.random.default_rng(seed)
    h = np.asarray(kernel, dtype=float)
    K = len(h) - 1
    pred_names = ["evt_signal"] + [f"evt_noise{i}" for i in range(n_noise_predictors)]
    # per-unit gain: 1.0 for all units unless a spread is requested (heterogeneous drive)
    gains = 1.0 + gain_spread * np.arange(n_units) / max(n_units - 1, 1)

    rows = []
    for tr in range(n_trials):
        ev = {}
        for p in pred_names:
            # keep the event early enough that the whole kernel fits inside the trial
            ev[p] = np.zeros(bins)
            ev[p][int(rng.integers(1, max(bins - K - 1, 2)))] = 1.0
        drive = np.convolve(ev["evt_signal"], h)[:bins]     # causal: y[t] += h[k]*e[t-k]
        counts = np.zeros((bins, n_units), dtype=int)
        for u in range(n_units):
            rate = baseline_rate * np.exp(gains[u] * drive)
            counts[:, u] = rng.poisson(rate)
        for b in range(bins):
            row = {"SessionName": "S1", "TrialNumber": tr}
            row.update({p: ev[p][b] for p in pred_names})
            for u in range(n_units):
                row[f"unit_{u}"] = int(counts[b, u])
            rows.append(row)
    return pd.DataFrame(rows), h, pred_names


CONFIG = """\
project:
  name: {name}
  path: {path}
data:
  glob: "data/*.csv"
  session_col: SessionName
  trial_col: TrialNumber
  time_col: null
  predictors: [{predictors}]
  responses_prefix: "unit_"
glm:
  family: {family}
  l1_ratio: {l1_ratio}
  alpha: {alpha}
  shift_default: [{lo}, {hi}]
  standardize: true
  max_iter: {max_iter}
  tol: 1.0e-7
cv:
  n_folds: 5
  group_by_trial: true
significance:
  run_wilcoxon: {run_wilcoxon}
  run_permutation: false
outputs:
  predictor_importance: {importance}
  kernels_plot: false
  reconstruction_plot: false
"""


def build_project(path, df, pred_names, *, lo, hi, family="poisson", alpha="[0.005]",
                  l1_ratio=0.0, max_iter=1500, run_wilcoxon="true", importance="true"):
    (path / "data").mkdir(parents=True, exist_ok=True)
    df.to_csv(path / "data" / "sim.csv", index=False)
    (path / "config.yaml").write_text(CONFIG.format(
        name=path.name, path=str(path), predictors=", ".join(pred_names), family=family,
        alpha=alpha, l1_ratio=l1_ratio, lo=lo, hi=hi, max_iter=max_iter,
        run_wilcoxon=run_wilcoxon, importance=importance))
    return path / "config.yaml"


def run_cli(config_path):
    """Invoke the CLI exactly as the platform would. Returns (returncode, stdout, stderr)."""
    exe = shutil.which("jaxglm")
    cmd = [exe, str(config_path)] if exe else [sys.executable, str(REPO / "run_pipeline.py"),
                                               str(config_path)]
    env = dict(os.environ)
    env.setdefault("JAX_PLATFORMS", "cpu")
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    timeout = float(os.environ.get("JAXGLM_CLI_TIMEOUT_S", 3600))   # raise it for a long run (a GPU calibration run outran 3600 s)
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, env=env, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def load_kernel(fit, predictor):
    """Recover h[k] per lag for one predictor from the saved (un-standardized) weights."""
    names = [str(n) for n in fit["names"]]
    idx = [(i, int(n.rsplit("_", 1)[1])) for i, n in enumerate(names)
           if n.rsplit("_", 1)[0] == predictor]
    idx.sort(key=lambda t: t[1])
    lags = np.array([k for _, k in idx])
    W = np.asarray(fit["W"])[[i for i, _ in idx], :]        # (n_lags, n_units)
    return lags, W


# --------------------------------------------------------------------------------------------
# cases
# --------------------------------------------------------------------------------------------
def case_kernel_recovery(outdir):
    """Known kernel in -> same kernel out, and the inert predictor must not steal credit."""
    h = np.array([0.0, 0.35, 0.75, 1.0, 0.75, 0.35, 0.0])
    df, h, preds = simulate(h, n_trials=140, bins=26, n_units=8, baseline_rate=1.2,
                            seed=SEED, n_noise_predictors=1)
    # significance off: this case is about ΔD² attribution, and the Wilcoxon refit is the most
    # expensive part of a run. Only null_calibration needs p-values.
    cfg = build_project(outdir / "kernel_recovery", df, preds, lo=0, hi=len(h) - 1,
                        run_wilcoxon="false")
    rc, out, err = run_cli(cfg)
    if rc != 0:
        return dict(passed=False, error=f"CLI exited {rc}", stderr=err[-2000:])

    fit = np.load(outdir / "kernel_recovery" / "models" / "fit.npz", allow_pickle=True)
    lags, W = load_kernel(fit, "evt_signal")
    rec = W.mean(axis=1)                                    # average kernel across units
    corr = float(np.corrcoef(rec, h)[0, 1])
    dd_sig = float(np.median(fit["delta_d2__evt_signal"]))
    dd_noise = float(np.median(fit["delta_d2__evt_noise0"]))
    return dict(
        passed=bool(corr > 0.90 and dd_sig > dd_noise),
        metrics={"kernel_corr": round(corr, 4),
                 "delta_d2_signal": round(dd_sig, 5),
                 "delta_d2_noise": round(dd_noise, 5)},
        thresholds={"kernel_corr": "> 0.90", "delta_d2": "signal > noise"},
        detail="Recovered kernel matches the injected one and held-out delta-D2 attributes to "
               "the driving predictor rather than the inert one.",
        artifacts={"true_kernel": h.tolist(), "recovered_kernel": rec.tolist(),
                   "lags": lags.tolist()})


def case_lag_fidelity(outdir):
    """The timebase test: an asymmetric kernel must come back at the RIGHT lag, not reversed.

    This is the case that would catch a video/neural clock-drift-style bug, or an off-by-one in
    the shift convention. A monotone ramp makes a flip unmistakable.
    """
    K = 8
    h = np.concatenate([[0.0], np.linspace(0.15, 1.1, K)])   # strictly increasing with lag
    df, h, preds = simulate(h, n_trials=160, bins=28, n_units=8, baseline_rate=1.5,
                            seed=SEED + 1, n_noise_predictors=0)
    cfg = build_project(outdir / "lag_fidelity", df, preds, lo=0, hi=K, importance="false",
                        run_wilcoxon="false")
    rc, out, err = run_cli(cfg)
    if rc != 0:
        return dict(passed=False, error=f"CLI exited {rc}", stderr=err[-2000:])

    fit = np.load(outdir / "lag_fidelity" / "models" / "fit.npz", allow_pickle=True)
    lags, W = load_kernel(fit, "evt_signal")
    rec = W.mean(axis=1)
    corr = float(np.corrcoef(rec, h)[0, 1])
    corr_rev = float(np.corrcoef(rec, h[::-1])[0, 1])
    peak_lag = int(lags[int(np.argmax(rec))])
    true_peak = int(lags[int(np.argmax(h))])
    return dict(
        passed=bool(corr > 0.90 and corr > corr_rev and peak_lag == true_peak),
        metrics={"kernel_corr": round(corr, 4), "corr_time_reversed": round(corr_rev, 4),
                 "peak_lag_recovered": peak_lag, "peak_lag_true": true_peak},
        thresholds={"kernel_corr": "> 0.90", "orientation": "corr > corr_time_reversed",
                    "peak_lag": "== true peak lag"},
        detail="Kernel recovered at the correct lag and not time-reversed. Ground truth built "
               "with np.convolve, independently of design.shift_signal.",
        artifacts={"true_kernel": h.tolist(), "recovered_kernel": rec.tolist(),
                   "lags": lags.tolist()})


def case_null_calibration(outdir):
    """No predictor has any effect. Significance must not manufacture hits."""
    h = np.array([0.0])                                      # flat: zero drive
    df, h, preds = simulate(h, n_trials=140, bins=24, n_units=60, baseline_rate=1.5,
                            seed=SEED + 2, n_noise_predictors=1)
    # Explicit 3-point alpha grid, NOT alpha="cv". `cv` makes run_pipeline call
    # encoding.alpha_grid with its default n=50, and it does so three times (alpha selection,
    # importance, significance) -- 50 alphas x 5 folds x 60 units pushed this case past a 3600 s
    # timeout while every other case finished in 5-24 s. The significance machinery under test is
    # identical either way; only the grid size differs. Worth knowing for NeuroAgent: a bare
    # `alpha: cv` is far more expensive than it looks.
    cfg = build_project(outdir / "null_calibration", df, preds, lo=-3, hi=6,
                        alpha="[0.001, 0.01, 0.1]")
    rc, out, err = run_cli(cfg)
    if rc != 0:
        return dict(passed=False, error=f"CLI exited {rc}", stderr=err[-2000:])

    fit = np.load(outdir / "null_calibration" / "models" / "fit.npz", allow_pickle=True)
    p = np.asarray(fit["wilcoxon_p"])
    fpr = float(np.mean(p < 0.05))
    dd = np.asarray(fit["delta_d2__evt_signal"])
    med_dd = float(np.median(dd))
    frac_gt_1pct = float(np.mean(dd > 0.01))
    return dict(
        passed=bool(fpr <= 0.15 and abs(med_dd) < 0.02),
        metrics={"wilcoxon_fpr_at_0.05": round(fpr, 4), "n_units": int(p.size),
                 "median_delta_d2": round(med_dd, 5),
                 "frac_delta_d2_gt_1pct": round(frac_gt_1pct, 4)},
        thresholds={"wilcoxon_fpr_at_0.05": "<= 0.15 (nominal 0.05; Wilcoxon runs conservative)",
                    "median_delta_d2": "|median| < 0.02"},
        detail="Under a true null the test does not over-reject and delta-D2 sits near zero. "
               "frac_delta_d2_gt_1pct is the null baseline for the same statistic reported on "
               "real data -- a penalized delta-D2 is not symmetric about zero, so this number "
               "is what a real frac>1%% has to beat.",
        artifacts={"pvalues": p.round(4).tolist(), "delta_d2": dd.round(5).tolist()})


def case_wrong_family(outdir):
    """Spike counts fit under a Gaussian noise model.

    The failure mode this documents is NOT a crash -- it is that the fit succeeds and returns
    plausible numbers. `glm.family` defaults to `gaussian` in the config template while the
    library defaults to `poisson`, so an agent that accepts the template default silently fits
    counts with the wrong noise model. This case measures the cost.
    """
    h = np.array([0.0, 0.4, 0.9, 1.2, 0.9, 0.4, 0.0])
    df, h, preds = simulate(h, n_trials=140, bins=26, n_units=8, baseline_rate=1.2,
                            seed=SEED + 3, n_noise_predictors=0)
    res = {}
    for family in ("poisson", "gaussian"):
        cfg = build_project(outdir / f"wrong_family_{family}", df, preds, lo=0, hi=len(h) - 1,
                            family=family, importance="false", run_wilcoxon="false")
        rc, out, err = run_cli(cfg)
        if rc != 0:
            return dict(passed=False, error=f"CLI exited {rc} for family={family}",
                        stderr=err[-2000:])
        fit = np.load(outdir / f"wrong_family_{family}" / "models" / "fit.npz", allow_pickle=True)
        lags, W = load_kernel(fit, "evt_signal")
        res[family] = float(np.corrcoef(W.mean(axis=1), h)[0, 1])

    return dict(
        passed=bool(res["poisson"] >= res["gaussian"]),
        metrics={"kernel_corr_poisson": round(res["poisson"], 4),
                 "kernel_corr_gaussian": round(res["gaussian"], 4),
                 "gaussian_fit_completed_without_error": True},
        thresholds={"kernel_corr": "poisson >= gaussian"},
        detail="The Gaussian fit on Poisson counts RUNS AND RETURNS NUMBERS -- there is no "
               "error to alert on. That is the reason family must be set explicitly rather "
               "than inherited from the config template default.")


def case_underdetermined(outdir):
    """A design with more free parameters than data must warn, not silently return weights."""
    h = np.array([0.0, 0.5, 0.5])
    df, h, preds = simulate(h, n_trials=8, bins=14, n_units=3, baseline_rate=1.0,
                            seed=SEED + 4, n_noise_predictors=1)
    # +/-30 lags x 2 predictors = 122 columns against 112 rows -> under-determined
    cfg = build_project(outdir / "underdetermined", df, preds, lo=-30, hi=30,
                        importance="false", run_wilcoxon="false")
    rc, out, err = run_cli(cfg)
    blob = out + err
    warned = ("few rows per parameter" in blob) or ("under-determined" in blob)
    return dict(
        passed=bool(warned),
        metrics={"warned": warned, "cli_returncode": rc},
        thresholds={"warned": "validate.check_design emits a rows-per-parameter warning"},
        detail="Events-per-free-parameter is the check most likely to be missing from an "
               "agent-built design (a wide lag window against few events is unidentifiable).",
        artifacts={"warning_lines": [l for l in blob.splitlines()
                                     if "parameter" in l or "UserWarning" in l][:5]})


CASES = {
    "kernel_recovery": case_kernel_recovery,
    "lag_fidelity": case_lag_fidelity,
    "null_calibration": case_null_calibration,
    "wrong_family": case_wrong_family,
    "underdetermined": case_underdetermined,
}


# --------------------------------------------------------------------------------------------
def plot_kernels(report, outdir):
    """Overlay injected vs recovered kernels -- the check a person can verify by eye."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(n, r) for n, r in report["cases"].items()
              if r.get("artifacts", {}).get("true_kernel")]
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.6), squeeze=False)
    for ax, (name, r) in zip(axes[0], panels):
        a = r["artifacts"]
        ax.plot(a["lags"], a["true_kernel"], "o-", label="injected", color="#333333")
        ax.plot(a["lags"], a["recovered_kernel"], "s--", label="recovered", color="#c1442e")
        ax.set_title(f"{name}\ncorr = {r['metrics']['kernel_corr']:.3f}")
        ax.set_xlabel("lag (bins)"); ax.set_ylabel("kernel weight")
        ax.axhline(0, lw=0.6, color="0.7"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = outdir / "kernel_recovery.png"
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=str(REPO / "validation" / "_run"))
    ap.add_argument("--case", action="append", choices=sorted(CASES),
                    help="run only these cases (repeatable; default: all)")
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    selected = args.case or list(CASES)

    report = {"suite": "jaxGLM ground-truth validation", "seed": SEED,
              "python": sys.version.split()[0], "cases": {}}
    print(f"jaxGLM validation -> {outdir}\n")
    for name in selected:
        t0 = time.time()
        print(f"[{name}] running ...", flush=True)
        try:
            r = CASES[name](outdir)
        except Exception as exc:                              # a crash is a failed case, not a stop
            r = dict(passed=False, error=f"{type(exc).__name__}: {exc}")
        r["seconds"] = round(time.time() - t0, 1)
        report["cases"][name] = r
        verdict = "PASS" if r.get("passed") else "FAIL"
        print(f"[{name}] {verdict}  ({r['seconds']}s)")
        for k, v in (r.get("metrics") or {}).items():
            print(f"    {k} = {v}")
        if r.get("error"):
            print(f"    ERROR: {r['error']}")
        print()

    n_pass = sum(1 for r in report["cases"].values() if r.get("passed"))
    report["summary"] = {"n_cases": len(report["cases"]), "n_passed": n_pass,
                         "all_passed": n_pass == len(report["cases"])}

    fig = plot_kernels(report, outdir)
    if fig:
        report["figures"] = [str(fig)]

    (outdir / "validation_report.json").write_text(json.dumps(report, indent=2))
    print(f"{n_pass}/{len(report['cases'])} cases passed")
    print(f"-> {outdir / 'validation_report.json'}")
    if fig:
        print(f"-> {fig}")
    return 0 if report["summary"]["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
