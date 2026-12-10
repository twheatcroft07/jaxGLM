#!/bin/bash
#SBATCH --job-name=jaxGLM_install
#SBATCH --account=kempner_bsabatini_lab
#SBATCH --partition=kempner_interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/install_%j.out
# Build the jaxGLM conda env on a GPU node (NOT login). Submit from the clone to install from:
#   cd <clone> && mkdir -p logs && sbatch install_env.sh
# then check logs/install_<jobid>.out and confirm `import jax; jax.devices()` lists a GPU.
#
# The env goes to $JAXGLM_ENV (default ~/.conda/envs/jaxGLM), in home, not netscratch: netscratch is
# purged, and the June env there lost its python that way. Package caches stay on netscratch.
# Account and partition: kempner_bsabatini_lab on kempner_interactive, the partition FASRC names for
# short GPU checks; the bsabatini_lab account (gpu_test) has FairShare 0 and waits behind everyone.
# JAXGLM_EDITABLE=1 (the default, as before) also installs the submitting clone editable, so its
# modules import from anywhere. Jobs that run from a clone of their own at a pushed commit submit
# with JAXGLM_EDITABLE=0, so that no import can come from another clone.

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
ENV_PREFIX="${JAXGLM_ENV:-$HOME/.conda/envs/jaxGLM}"

# Keep all package caches off $HOME (per cache-location policy).
CACHE=/n/netscratch/kempner_bsabatini_lab/Lab/twheatcroft/_caches
export CONDA_PKGS_DIRS=$CACHE/conda_pkgs
export PIP_CACHE_DIR=$CACHE/pip
export XDG_CACHE_HOME=$CACHE/xdg
export PYTHONNOUSERSITE=1
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME"

module purge || true
source /n/sw/Mambaforge-23.11.0-0/etc/profile.d/conda.sh

if [ ! -x "$ENV_PREFIX/bin/python" ]; then
  if [ -e "$ENV_PREFIX" ]; then
    echo "$ENV_PREFIX exists but has no python: remove it by hand, then resubmit"; exit 1
  fi
  conda create -y -p "$ENV_PREFIX" python=3.11
fi
PY="$ENV_PREFIX/bin/python"

# jax with bundled CUDA 12 wheels (self-contained; no cluster CUDA modules needed), at the version in
# requirements-lock.txt; then the runtime + dev dependencies (numpy/scipy/pandas/pyyaml/matplotlib/pytest).
JAXV=$(sed -n 's/^jax==//p' "$REPO/requirements-lock.txt" | head -1)
"$PY" -m pip install --upgrade "jax[cuda12]${JAXV:+==$JAXV}" optax -r "$REPO/requirements.txt"
if [ "${JAXGLM_EDITABLE:-1}" = 1 ]; then
  "$PY" -m pip install -e "$REPO"
fi

echo "=== env: $ENV_PREFIX (repo $REPO at $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?')) ==="
"$PY" -m pip freeze
echo "=== sanity ==="
"$PY" - <<'PY'
import jax, jax.numpy as jnp
print("jax", jax.__version__)
print("devices", jax.devices())
x = jnp.ones((1024, 1024))
print("matmul ok, trace:", float((x @ x).trace()))
PY
echo "=== done ==="
