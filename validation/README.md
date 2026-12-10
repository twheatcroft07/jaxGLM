# `validation/` — ground-truth checks against the CLI

```bash
python validation/run_validation.py                    # all cases
python validation/run_validation.py --case lag_fidelity
```

Exit status is 0 only if every case passes. Writes `validation_report.json` (case → metrics →
thresholds → verdict) plus a kernel-overlay figure.

## How this differs from the `test_*.py` suite at the repo root

The pytest suite is for a developer reading pass/fail lines. This suite is for an **agent** that
has to decide whether a fit it just ran can be trusted, so:

- it drives the **CLI** (`jaxglm <project>/config.yaml`), not the Python API — the path the
  platform actually invokes, and where both bugs pinned in `test_regressions.py` lived;
- it emits **machine-readable** results rather than an exit code;
- it is **self-contained** — synthetic data from a fixed seed, CPU-only, no cluster filesystem —
  so it can gate a run before real data is touched.

Each case has a known right answer, so a failure points at a defect rather than just saying
"numbers moved".

## Cases

| Case | What a failure means |
|---|---|
| `kernel_recovery` | The fit does not recover a kernel it was given, or held-out ΔD² credits an inert predictor. |
| `lag_fidelity` | The timebase is wrong: kernel recovered at the wrong lag, or time-reversed. Ground truth is built with `np.convolve`, independently of `design.shift_signal`, so a shared convention bug cannot cancel out. This is the case that corresponds to a clock-drift error. |
| `null_calibration` | Significance over-rejects with no true effect. Also reports the **null baseline for `frac(ΔD² > 1%)`** — a penalized ΔD² is not symmetric about zero, so that statistic has no reference point without this. |
| `wrong_family` | Poisson counts fit under `family=gaussian`. Documents that this **completes and returns numbers** — there is no error to alert on, which is why family must be set deliberately. |
| `underdetermined` | A design with more free parameters than rows returns weights without warning. Events-per-free-parameter is the check most likely to be missing from an agent-assembled design. |

## Relationship to the NeuroAgent tool contract

`neuroagent/input_schema.yml` declares these as the tool's `validation_tests`, cross-referenced
to the `assumptions` and `failure_modes` blocks each one covers. See `neuroagent/README.md`.

## A note on the two pytest tiers

`pytest -q` (fast) does **not** establish solver correctness. Five test files were standalone
scripts with no pytest-collectable functions, so the ground-truth and calibration checks never
ran under pytest at all — a green run was not evidence they had passed. They are now collected
via `test_standalone_suites.py`, but they are `slow`-marked and take ~40 s to ~9 min each on
CPU, so they run only under `pytest -m slow`. Anything gating on the fast tier should know that.
