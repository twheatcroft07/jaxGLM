"""The two hard-coded 3600 s subprocess limits can be raised from the environment.

test_significance_calibration.py (run by test_standalone_suites.py) and the validation case
null_calibration (run through validation/run_validation.py's run_cli) both outran 3600 s in a GPU
run (10 Dec 2026), so neither was decided. JAXGLM_SUITE_TIMEOUT_S and
JAXGLM_CLI_TIMEOUT_S raise the limits for a long run; unset, both stay 3600 s.
"""
import importlib.util
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_suite_timeout_defaults_to_an_hour_and_reads_the_environment(monkeypatch):
    suites = _load(HERE / "test_standalone_suites.py", "suites_under_test")
    monkeypatch.delenv("JAXGLM_SUITE_TIMEOUT_S", raising=False)
    assert suites.timeout_s() == 3600
    monkeypatch.setenv("JAXGLM_SUITE_TIMEOUT_S", "14400")
    assert suites.timeout_s() == 14400


def test_run_cli_passes_the_environment_timeout_to_the_subprocess(monkeypatch, tmp_path):
    rv = _load(HERE / "validation" / "run_validation.py", "run_validation_under_test")
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(rv.subprocess, "run", fake_run)
    monkeypatch.delenv("JAXGLM_CLI_TIMEOUT_S", raising=False)
    rv.run_cli(tmp_path / "config.yaml")
    assert seen["timeout"] == 3600
    monkeypatch.setenv("JAXGLM_CLI_TIMEOUT_S", "14400")
    rv.run_cli(tmp_path / "config.yaml")
    assert seen["timeout"] == 14400
