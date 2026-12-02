# Cluster runs (SLURM): scale-up A/B at SmolVLM-2.2B

Same code path as the laptop 256M/500M runs — only the model id and GPU-afforded
capacity knobs change. The repeatability ladder is **256M → 500M → 2.2B**.

## 0. One-time edits

Open **`slurm/_env.sh`** and set `REPO`, `VENV`, `PYTHON` (and uncomment any
`module load` lines your site needs). Put secrets in `$REPO/.env` (gitignored) —
`WANDB_API_KEY=...` and optionally `ANTHROPIC_API_KEY=...` for the Claude HPO
backend (it falls back to the deterministic rule controller without it).

In each `*.sbatch`, fill the `EDIT FOR YOUR CLUSTER` block: `--partition`,
`--account` (if required), and `--constraint` to pin a GPU type
(`a40`|`l40s`|`b200`). A single A40/L40S (48 GB) is plenty for 2.2B + LoRA.

## 1. Verify FIRST (gate — do not skip)

```bash
sbatch slurm/verify.sbatch
# when it finishes:
cat slurm/logs/verify_<jobid>.out
```

Runs a 2-round 2.2B smoke and asserts: no NaN anchor/judge, ≥2 evals recorded,
LoRA checkpoints saved, guard code path executed on CUDA. It also prints:

```
>>> chosen_logprob range across smoke rounds = X.XXXXX nats
>>> SUGGESTED anchor_tol for configs/scale_2b_guarded.yaml ~= 0.XXXX
```

**Set `hpo.anchor_tol` in `configs/scale_2b_guarded.yaml` to that suggested value.**
`anchor_tol` is an absolute log-prob (nats) tolerance, and the anchor noise floor
differs by model size — this calibration is what makes the guard fire on real
regression rather than on noise. (At 500M: jitter ~0.002, tol 0.005.)

## 2. The A/B (parallel arms)

```bash
sbatch slurm/scale_ab.sbatch       # array: task 0 = vanilla, task 1 = guarded
squeue -u $USER
```

Two GPUs, two arms, simultaneously. Same seed/data split; the only difference is
`hpo.anchor_guard`. Watch live on W&B (project `rcrlvlm`, runs
`rcrlvlm-2b-vanilla-12r` / `rcrlvlm-2b-guarded-12r`).

Expected result (mirrors the 500M finding): the **vanilla** arm's judge-independent
anchor (`eval/chosen_logprob`) regresses mid-run and its held-out judge score
collapses below baseline; the **guarded** arm detects the anchor regression, backs
β off, and holds quality above baseline.

## 3. Judge-INDEPENDENT confirmation (POPE)

After the A/B finishes, check the actual best/collapsed round indices in each run's
`experiment_log.jsonl`, edit the round numbers in `slurm/pope_ladder.sbatch`'s
`LADDER`, then:

```bash
sbatch slurm/pope_ladder.sbatch adversarial 500
cat slurm/logs/pope_<jobid>.out
```

The killer test: if the collapse is real and not a judge artifact, the **collapsed
vanilla** checkpoint hallucinates more on POPE (lower F1, higher yes-ratio) than the
**guarded** checkpoint.

## Files

| file | what |
|---|---|
| `_env.sh` | shared venv + cache + secrets bootstrap (sourced by every job) |
| `verify.sbatch` | 2-round smoke + assertions + anchor_tol suggestion (run first) |
| `scale_ab.sbatch` | the 12-round vanilla-vs-guarded A/B (array of 2, parallel) |
| `pope_ladder.sbatch` | judge-free POPE eval across the checkpoint ladder |
| `configs/scale_2b*.yaml` | the matching configs (vanilla / guarded / smoke) |
