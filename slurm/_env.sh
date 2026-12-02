#!/usr/bin/env bash
# Shared environment setup, sourced by every sbatch job in this folder.
# >>>>>>>>>>>>>>>>>>>>>> EDIT THESE FOR YOUR CLUSTER >>>>>>>>>>>>>>>>>>>>>>>>>>>>>
REPO="${RCRLVLM_REPO:-$HOME/rcrlvlm}"        # path to the repo on the cluster
VENV="${RCRLVLM_VENV:-$REPO/.venv}"          # python venv to use/create
PYTHON="${RCRLVLM_PYTHON:-python3.11}"       # base interpreter for venv creation
# If your cluster uses modules, uncomment + adjust:
# module load cuda/12.4 2>/dev/null || true
# module load python/3.11 2>/dev/null || true
# <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

set -euo pipefail
cd "$REPO"

# One-time venv bootstrap (idempotent; reused across jobs).
if [[ ! -d "$VENV" ]]; then
  echo "[_env] creating venv at $VENV"
  "$PYTHON" -m venv "$VENV"
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  pip install --upgrade pip
  pip install -r requirements.txt
else
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi

# HF + W&B caches on fast scratch if available (edit SCRATCH if your site differs).
export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME}/.cache/huggingface}"
export WANDB_DIR="${WANDB_DIR:-$REPO}"
# Secrets (NEVER commit these): put ANTHROPIC_API_KEY / WANDB_API_KEY in $REPO/.env
if [[ -f "$REPO/.env" ]]; then set -a; source "$REPO/.env"; set +a; fi

echo "[_env] repo=$REPO venv=$VENV"
python -c "import torch; print('[_env] torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
