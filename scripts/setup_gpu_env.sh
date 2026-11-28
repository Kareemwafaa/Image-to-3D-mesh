#!/usr/bin/env bash
# Builds an isolated Python environment for the GPU backend.
#
#   bash scripts/setup_gpu_env.sh            # creates /tmp/tessel-env
#   TESSEL_ENV=~/tessel-env bash scripts/setup_gpu_env.sh
#
# Hosted notebooks (Colab, Kaggle) come with hundreds of preinstalled packages
# whose versions change without notice. Installing our pinned stack into its
# own virtual environment, with its own Python 3.11, makes a run reproducible
# no matter what the host image ships. uv does the install in a minute or two.
set -euo pipefail

ENV_DIR="${TESSEL_ENV:-/tmp/tessel-env}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

REQ="$ROOT/backend/requirements/lite-gpu.txt"
OVERRIDES=()
if [[ ! -f "$REQ" ]]; then
  # Older layout. Its transformers pin conflicts with its huggingface-hub pin,
  # so pin a patch release that accepts both.
  REQ="$ROOT/backend/requirements-gpu.txt"
  printf 'transformers==4.35.2\n' > /tmp/tessel-overrides.txt
  OVERRIDES=(--override /tmp/tessel-overrides.txt)
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "==> Installing uv"
  python3 -m pip install --quiet uv
fi

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  echo "==> Creating Python 3.11 environment in $ENV_DIR"
  uv venv --quiet --python 3.11 "$ENV_DIR"
fi

echo "==> Installing $(realpath --relative-to="$ROOT" "$REQ")"
uv pip install --quiet --python "$ENV_DIR/bin/python" -r "$REQ" "uvicorn[standard]>=0.30" "${OVERRIDES[@]}"

# Check every import each pipeline stage needs, the GPU, and fetch InstantMesh's
# model code, so a missing package fails here and not after a 5 GB download.
echo "==> Checking the environment"
if [[ -f "$ROOT/backend/app/doctor.py" ]]; then
  (cd "$ROOT/backend" && "$ENV_DIR/bin/python" -m app.doctor --fetch ${TESSEL_DOCTOR_ARGS:-})
else
  "$ENV_DIR/bin/python" -c "import torch; print('==> Ready: torch', torch.__version__)"
fi
