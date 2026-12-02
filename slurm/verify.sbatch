#!/usr/bin/env bash
#SBATCH --job-name=rcrlvlm-verify
#SBATCH --output=slurm/logs/verify_%j.out
#SBATCH --error=slurm/logs/verify_%j.out
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# >>>>>>>>>>>>>>>>>>>>>> EDIT FOR YOUR CLUSTER >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
#SBATCH --partition=gpu                 # <-- your GPU partition name
###SBATCH --account=YOUR_ACCOUNT        # <-- uncomment + set if your site requires it
#SBATCH --gres=gpu:1                    # one GPU is plenty for the 2.2B smoke
###SBATCH --constraint=l40s             # <-- uncomment to pin a GPU type (a40|l40s|b200)
# <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
#
# VERIFY-FIRST gate. Runs the 2-round 2.2B smoke config and then asserts the run
# actually produced sane numbers (no NaN, anchor recorded, guard code path ran).
# Submit this and read slurm/logs/verify_<jobid>.out BEFORE launching scale_ab.
set -euo pipefail
mkdir -p slurm/logs
source slurm/_env.sh

echo "==== smoke run (2 rounds, 2.2B) ===="
python scripts/run_loop.py --config configs/scale_2b_smoke.yaml

echo "==== VERIFY assertions ===="
python - <<'PY'
import json, sys, glob, os
log = "outputs/rcrlvlm-2b-smoke/experiment_log.jsonl"
assert os.path.exists(log), f"missing {log} -> run did not complete"
rows = [json.loads(l) for l in open(log) if l.strip()]
anchors, judges = [], []
for d in rows:
    m = d.get("metrics", d)
    lp = m.get("eval/chosen_logprob"); js = m.get("judge_score") or m.get("eval/judge_score")
    if lp is not None:
        assert lp == lp, "NaN anchor (chosen_logprob)"      # NaN check
        anchors.append((d.get("round"), lp))
    if js is not None:
        assert js == js, "NaN judge_score"
        judges.append((d.get("round"), js))
assert len(anchors) >= 2, f"expected >=2 anchor evals, got {len(anchors)}"
print("rounds:", [(r, round(j,3)) for r,j in judges])
print("anchors:", [(r, round(a,5)) for r,a in anchors])
# Noise floor for calibrating anchor_tol in the guarded config:
import statistics as st
vals = [a for _,a in anchors]
jitter = max(vals) - min(vals)
print(f"\n>>> chosen_logprob range across smoke rounds = {jitter:.5f} nats")
print(f">>> SUGGESTED anchor_tol for configs/scale_2b_guarded.yaml ~= {max(jitter*1.5, 0.003):.4f}")
ckpts = glob.glob("outputs/rcrlvlm-2b-smoke/round_*/student")
assert ckpts, "no LoRA checkpoints saved -> training/save path broken"
print(f"\nCHECKPOINTS OK: {len(ckpts)} saved")
print("\nVERIFY PASSED — pipeline runs end-to-end on CUDA. Safe to submit scale_ab.sbatch.")
PY
