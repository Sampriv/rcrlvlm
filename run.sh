#!/usr/bin/env bash
# Low-impact launcher: caps CPU threads and runs niced so the laptop stays
# responsive while the recursive VLM loop trains in the background.
#
#   ./run.sh                         # fast laptop-safe validation (configs/tiny.yaml)
#   ./run.sh configs/small.yaml      # bigger model
#   ./run.sh configs/tiny.yaml dpo.beta=0.2   # with overrides
set -euo pipefail
cd "$(dirname "$0")"

CONFIG="${1:-configs/tiny.yaml}"
shift || true
OVERRIDES="$*"

# Load local secrets (ANTHROPIC_API_KEY for the Claude HPO backend, etc.) if present.
if [ -f .env ]; then set -a; . ./.env; set +a; echo "[run.sh] loaded .env"; fi

# Keep the box usable: limit math-library thread pools and lower priority.
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1   # CPU-fallback for any op MPS lacks
export PYTHONUNBUFFERED=1

LOG="outputs/$(basename "${CONFIG%.yaml}")_run.log"
mkdir -p outputs
echo "[run.sh] config=$CONFIG overrides=$OVERRIDES log=$LOG"
# nice keeps the UI responsive; tee so you can watch + keep a file.
nice -n 10 python3 -u scripts/run_loop.py --config "$CONFIG" ${OVERRIDES:+--override $OVERRIDES} 2>&1 | tee "$LOG"
