#!/bin/bash
# One-command environment rebuild for hcin-smartgrid-safe-marl on a fresh box
# (AutoDL / any Linux GPU box with conda or miniforge).
# Usage:  bash setup_env.sh
# Reference env captured from dghpc `cl` on 2026-08-02 (Python 3.11.15, torch 2.13.0+cu130).
set -e

ENV_NAME="${ENV_NAME:-cl}"
PYVER="3.11"

echo "==> [1/4] creating conda env '$ENV_NAME' (python $PYVER)"
# Locate conda base robustly (conda is usually NOT on PATH in non-interactive ssh).
# NB: keep these set -e safe — a failing `conda info` must not kill the script.
CONDA_BASE="${CONDA_BASE:-}"
if command -v conda >/dev/null 2>&1; then
  CONDA_BASE=$(conda info --base 2>/dev/null || true)
fi
for c in "$CONDA_BASE" /root/miniconda3 /opt/conda "$HOME/miniconda3" "$HOME/miniforge3" /root/miniforge3; do
  if [ -n "$c" ] && [ -f "$c/etc/profile.d/conda.sh" ]; then CONDA_BASE="$c"; break; fi
done
if [ ! -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
  echo "FATAL: could not find conda. Set CONDA_BASE=/path/to/conda and re-run." >&2; exit 1
fi
echo "    using conda at: $CONDA_BASE"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda create -y -n "$ENV_NAME" "python=$PYVER" || echo "env may already exist, continuing"
conda activate "$ENV_NAME"

echo "==> [2/4] installing torch matched to THIS box's CUDA"
# Detect CUDA major from nvidia-smi; pick a torch wheel index accordingly.
# Adjust the index-url if your box has a different CUDA (see pytorch.org/get-started).
CUDA_TAG="cu121"   # safe default for most AutoDL images (CUDA 12.1)
if command -v nvidia-smi >/dev/null 2>&1; then
  CU=$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+' | head -1)
  echo "    detected CUDA runtime: ${CU:-unknown}"
  case "$CU" in
    13.*) CUDA_TAG="cu130";; 12.[4-9]*) CUDA_TAG="cu124";; 12.*) CUDA_TAG="cu121";; 11.*) CUDA_TAG="cu118";;
  esac
fi
echo "    using torch index: $CUDA_TAG"
pip install torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}" || \
  pip install torch torchvision   # fallback to default (CPU/latest) if index fails

echo "==> [3/4] installing project deps"
pip install -r requirements.txt

echo "==> [4/4] sanity check"
python - <<'PY'
import torch, citylearn, numpy, gymnasium
print("torch      ", torch.__version__, "| cuda avail:", torch.cuda.is_available())
print("citylearn  ", citylearn.__version__)
print("numpy      ", numpy.__version__)
print("gymnasium  ", gymnasium.__version__)
PY
echo "==> DONE. Activate with: conda activate $ENV_NAME"
