"""Pytest entry points for the five standalone validation scripts.

Those files (`test_synthetic.py`, `test_encoding.py`, `test_significance.py`,
`test_significance_calibration.py`, `test_diagnostics.py`) are written as SCRIPTS: all their
work sits inside `main()`/`run()` behind an `if __name__ == "__main__"` guard. They match
pytest's `test_*.py` filename pattern, so pytest imported them -- and collected NOTHING from
them, because none defines a `test_*` function.

That mattered. Those five carry the checks that establish the solver is *correct* rather than
merely *runnable*: known-weight recovery, agreement with an independent Newton/IRLS solve, the
OLS closed form, and the false-positive-rate calibration of both significance tests. Until this
module existed, a green `pytest` run was not evidence that any of them had passed -- they ran
only when someone remembered `sbatch run_solver_check.sh`.

Each script runs here in a SUBPROCESS. Two reasons. `test_synthetic` and `test_diagnostics`
enable jax's x64 mode, which is process-global -- run in-process it would silently put the whole
session in float64, while production (`event_glm.py`) fits in float32, so the suite would stop
exercising the precision the pipeline actually uses. And a subprocess reproduces exactly how
these files are documented to be run. The scripts assert internally, so a non-zero exit status
IS the failure; this module only has to surface their output.

All are `slow`-marked -- on CPU they take ~40 s to ~9 min each. The default fast tier skips
them; run them with `pytest -m slow` (see `run_pytest.sh`).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent

# (script, approximate CPU runtime) -- the times are why every one of these is slow-marked.
SCRIPTS = [
    "test_synthetic.py",                 # ~40 s   weight recovery, ridge==IRLS, L1, grid==loop, OLS
    "test_encoding.py",                  #         delta-D2 isolates signal from noise predictors
    "test_significance.py",              #         tests flag signal units, not noise units
    "test_significance_calibration.py",  #         FPR ~ alpha, p-values uniform, power on signal
    "test_diagnostics.py",               # ~9 min  objective decomposition + regularization path
]

TIMEOUT_S = 3600    # each script's limit; JAXGLM_SUITE_TIMEOUT_S raises it for a long run (a GPU calibration run outran it)


def timeout_s():
    return float(os.environ.get("JAXGLM_SUITE_TIMEOUT_S", TIMEOUT_S))


@pytest.mark.slow
@pytest.mark.parametrize("script", SCRIPTS)
def test_standalone_script(script):
    """Run one standalone validation script and require a clean exit."""
    proc = subprocess.run(
        [sys.executable, script],
        cwd=HERE, capture_output=True, text=True, timeout=timeout_s(),
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-40:])
        pytest.fail(f"{script} exited {proc.returncode}\n--- last 40 lines ---\n{tail}")
