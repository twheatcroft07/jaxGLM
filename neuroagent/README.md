# NeuroAgent handover — the jaxGLM `check` layer

This directory is a **patch bundle for the NeuroAgent platform**, not part of the jaxGLM
library. It exists because `Lab/Tools/internal/jaxGLM/` is owned by `bdesinghu` and is not
group-writable, so these files cannot be edited in place.

## Why

The tool contract is "input schema, output schema, assumptions, failure modes, example usage,
validation tests", and the platform's design principle is that agents **propose, execute,
check, document**. Propose, execute and document have machinery. `check` had none: the live
`input_schema.yml` implements `inputs`, `parameters` and `outputs` only.

That gap matters more for a GLM than for most tools, because the characteristic failure of a
regression fit is not a crash. It is a plausible number. An agent that fits spike counts with a
Gaussian noise model gets weights, a D², and p-values, with nothing to alert on.

## What's here

| File | What to do with it |
|---|---|
| `input_schema.yml` | Proposed replacement for `Lab/Tools/internal/jaxGLM/input_schema.yml`. Adds `assumptions`, `failure_modes`, `validation_tests`; also fixes the two defects below. |
| `lint_input_schema.py` | Proposed replacement for `Lab/Tools/_schema/lint_input_schema.py`. Validates the three new blocks. Everything it checked before is unchanged. |

The tests those blocks point at live in the library itself, at `validation/run_validation.py`
(one directory up). That suite drives the **CLI** end to end on synthetic data with a known
right answer, and writes a machine-readable `validation_report.json` — case, metrics,
thresholds, verdict — which is what an agent can actually reason about. It is CPU-only, needs
no cluster filesystem, and is seeded, so it can gate a run before real data is touched.

## Relationship to the meeting artifact

The page **"GLM path — validation checks"** (NeuroAgent · GLM tool contract) is the fuller
statement of this: six proposals plus ten pipeline stages with gate/warn/look thresholds. This
bundle implements a subset of it. What is carried over here, and what is not:

| From the artifact | Status here |
|---|---|
| Define `assumptions` / `failure_modes` / `validation_tests` | **Done** — the three blocks, plus a linter that checks them |
| Pooling semantics (`shared` vs `session_scoped`) | **Done and gated** in `validate.check_design`; `data.response_scope` added |
| Response must not predict itself | **Done and gated** — `check_design` now receives response names |
| Events per free parameter (N < L fail, N < 10L warn) | **Done** — `n_events_per_parameter`, wired into the CLI |
| Model scope (task-only vs coupled) | Declared as `glm.model_scope` + a failure mode; **not yet enforced** (no check that coupling terms are strictly causal) |
| ΔD² leave-out grouping | Declared as `outputs.importance_groups` + an assumption; **not yet implemented** — `run_pipeline` still hardcodes one group per predictor |
| Regularisation balance, multiple comparisons | Captured as failure modes; **no automated check** |
| Temporal-locking test | **Not done** |
| Raw peri-event average, trial-time-only baseline | **Not done** — both are in the artifact's "new work" list |
| One self-contained HTML report per run | **Not done** — `validation/` emits JSON, not a per-run report |
| `sorted_units.nwb` → binned table conversion | **Not done** — still prose in the schema `prep` field |

Two further points from the artifact worth acting on but not addressed here. Thresholds should
be **calibrated against the three reproductions** (IBL, Chantranupong, Kim), which have
known-good answers, and set to pass those while failing deliberately broken variants — the
numbers in `failure_modes` are currently conventions, not calibrated values. And there is a
**coverage gap**: Chantranupong is the only reproduction that pools sessions, and its responses
are photometry channels, i.e. the legitimately `shared` case. Nothing in the suite exercises the
`session_scoped` path, which is the one that fails silently.

## Two defects fixed in the schema

1. **`glm.family` defaulted to `gaussian`** while the library defaults to `poisson`. The live
   schema documents the inconsistency in a `description` rather than resolving it. Fitting
   counts under a Gaussian model returns numbers, so an agent accepting the template default
   gets a wrong noise model silently. Default is now `poisson`, and the validation case
   `wrong_family` measures the cost. The library-side template (`project.py`) is fixed to match.
2. **No `bin_width` anywhere**, so `glm.shift_default: [-20, 20]` had no physical meaning — the
   same window is ±0.4 s at 20 ms bins and ±2 s at 100 ms. Added as `data.bin_width` (seconds
   per row, optional), threaded through to the kernel and reconstruction plots so their axes are
   labelled in seconds instead of bins.

## Verify before adopting

```bash
PY=/n/holystore01/LABS/kempner_project_e/Lab/Tools/external/nemos/.venv/bin/python

# proposed schema passes the proposed linter
$PY lint_input_schema.py input_schema.yml

# and still passes the CURRENT linter -- so the schema can be adopted before the linter
$PY /n/holystore01/LABS/kempner_project_e/Lab/Tools/_schema/lint_input_schema.py input_schema.yml

# the current schema under the proposed linter, to see what the new checks catch
$PY lint_input_schema.py /n/holystore01/LABS/kempner_project_e/Lab/Tools/internal/jaxGLM/input_schema.yml
```

The third command should report exactly two warnings, one per missing block.

## Open question for Max

These changes reach the agent only when the pinned commit in `neuroagent/code-archive/` is
updated. **How does that re-pin happen, and who triggers it?** It gates this bundle and any
future library fix.

## Note on `validation_tests: unit_tests_full`

The schema declares two test tiers deliberately. `pytest -q` (fast) does **not** establish
solver correctness — until recently five of the repo's test files were standalone scripts with
no pytest-collectable functions, so the ground-truth and calibration checks never ran under
pytest at all and a green run was not evidence they had passed. They are now collected via
`test_standalone_suites.py`, but they are `slow`-marked and still only run under
`pytest -m slow`. Anything gating on the fast tier alone should know that.
