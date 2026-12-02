#!/usr/bin/env bash
#SBATCH --job-name=rcrlvlm-pope
#SBATCH --output=slurm/logs/pope_%j.out
#SBATCH --error=slurm/logs/pope_%j.out
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# >>>>>>>>>>>>>>>>>>>>>> EDIT FOR YOUR CLUSTER >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
#SBATCH --partition=gpu
###SBATCH --account=YOUR_ACCOUNT
#SBATCH --gres=gpu:1
###SBATCH --constraint=l40s
# <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
#
# JUDGE-INDEPENDENT POPE ladder on the 2.2B checkpoints. Run AFTER scale_ab finishes.
# The decisive contrast: vanilla best-round vs vanilla collapsed-final vs guarded.
# If the judge-driven collapse is real (not a judge artifact), the collapsed
# vanilla checkpoint must hallucinate MORE on POPE (lower F1) than the guarded one.
set -euo pipefail
mkdir -p slurm/logs outputs/eval
source slurm/_env.sh

CFG=configs/scale_2b.yaml      # supplies the 2.2B base model id for adapter loading
SPLIT="${1:-adversarial}"
LIMIT="${2:-500}"              # GPU can afford the full set; bump as you like

# rung label | adapter ("" = frozen base). Edit round indices to the actual
# best/collapsed rounds reported by the A/B run summaries.
LADDER=(
  "2b_base|"
  "2b_vanilla_best|outputs/rcrlvlm-2b/round_1/student"
  "2b_vanilla_final|outputs/rcrlvlm-2b/round_12/student"
  "2b_guarded_best|outputs/rcrlvlm-2b-guarded/round_1/student"
  "2b_guarded_final|outputs/rcrlvlm-2b-guarded/round_12/student"
)
for entry in "${LADDER[@]}"; do
  label="${entry%%|*}"; adapter="${entry#*|}"
  out="outputs/eval/pope_${label}__${SPLIT}.json"
  [[ -f "$out" ]] && { echo "SKIP $label (exists)"; continue; }
  [[ -n "$adapter" && ! -d "$adapter" ]] && { echo "SKIP $label (missing $adapter)"; continue; }
  echo "==== POPE $label ===="
  args=(--config "$CFG" --split "$SPLIT" --limit "$LIMIT" --out "$out")
  [[ -n "$adapter" ]] && args+=(--adapter "$adapter")
  python scripts/eval_pope.py "${args[@]}"
done
echo "==== POPE ladder complete; results in outputs/eval/ ===="
