#!/usr/bin/env bash
#SBATCH --job-name=rcrlvlm-2b-ab
#SBATCH --output=slurm/logs/ab_%A_%a.out
#SBATCH --error=slurm/logs/ab_%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --array=0-1                     # 0 = vanilla, 1 = guarded (run in parallel)
# >>>>>>>>>>>>>>>>>>>>>> EDIT FOR YOUR CLUSTER >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
#SBATCH --partition=gpu                 # <-- your GPU partition name
###SBATCH --account=YOUR_ACCOUNT        # <-- uncomment + set if required
#SBATCH --gres=gpu:1                    # one GPU per arm; the array gives each arm its own
###SBATCH --constraint=l40s             # <-- a40|l40s for 2.2B; b200 if you also scale to 7B
# <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
#
# The SCALE-UP A/B. Array task 0 runs the vanilla (no-guard) arm, task 1 runs the
# guarded arm, on separate GPUs simultaneously. Same code, same seed, same data
# split -> the ONLY difference is hpo.anchor_guard. Submit AFTER verify.sbatch passes.
#
# IMPORTANT: set anchor_tol in configs/scale_2b_guarded.yaml from the verify job's
# suggested value before submitting (the 2.2B anchor noise floor differs from 500M).
set -euo pipefail
mkdir -p slurm/logs
source slurm/_env.sh

CONFIGS=(configs/scale_2b.yaml configs/scale_2b_guarded.yaml)
CFG="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
echo "==== arm $SLURM_ARRAY_TASK_ID -> $CFG ===="
python scripts/run_loop.py --config "$CFG"
echo "==== arm $SLURM_ARRAY_TASK_ID done ===="
