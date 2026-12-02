# rcrlvlm — Recursive Self-Improving Vision-Language Models

A reference implementation of the unified framework in
[`vlm_recursive_learning.md`](vlm_recursive_learning.md): a closed-loop system in
which a VLM acts as **both student and judge**. It curates its own multimodal
preference data, trains itself via DPO (the weights are adjusted in-loop), improves
its own judge, and an HPO agent adapts the training configuration each round — with
no human in the loop. Convergence is the VLM's own approval of its outputs.

The code is deliberately **scale-invariant**: the exact same loop that runs a
256M-parameter `SmolVLM` smoke test on a laptop runs a multi-billion-parameter VLM on
a GPU by changing only a YAML config.

## The loop

Each round executes the five stages from the framework (see `rcrlvlm/loop.py`):

| Stage | Module | Paper component |
|---|---|---|
| 1. Data curation (self-reward) | `preference.py`, `judge.py` | 1 (RLAIF), 3 (calibration), 4 (judge failure modes) |
| 2. DPO training (weights updated) | `dpo_step.py` | 2 (self-rewarding DPO) |
| 3. Judge self-improvement | `judge_improve.py` | 6 (self-improving judge) |
| 4. Hyperparameter update | `hpo_agent.py` | 5 (AgentHPO) |
| 5. Convergence + drift check | `metrics.py` | convergence criterion |

```
raw (image,prompt) pool
   └─▶ student generates N candidates
        └─▶ calibrated judge ranks → (chosen, rejected) preference pairs
             └─▶ DPO updates student weights
                  └─▶ judge fine-tunes on consistency-filtered self-judgments
                       └─▶ HPO agent reads metrics → proposes next lr/β/n_candidates
                            └─▶ evaluate; converge on judge-approval, anchor on drift
                                 └──────────── loop ────────────┘
```

## Install

```bash
pip install "transformers>=5.0" "trl>=1.5" "datasets>=3" accelerate peft wandb pillow num2words
```

Tested on Apple M4 (MPS, torch 2.10), transformers 5.9, trl 1.5.1, Python 3.13.

## Run

```bash
# fast end-to-end smoke test of every component (minutes)
python scripts/smoke_test.py

# full recursive loop, tiny scale (SmolVLM-256M, self-reward, 3 rounds)
python scripts/run_loop.py --config configs/tiny.yaml

# bigger model, same code path
python scripts/run_loop.py --config configs/small.yaml

# scale-up template (GPU) — change only the model id + batch sizes
python scripts/run_loop.py --config configs/scale.yaml

# ablation study (full vs no-HPO vs static-judge vs no-calibration vs external-pairs)
python scripts/run_ablations.py --config configs/tiny.yaml

# overrides without editing YAML
python scripts/run_loop.py --config configs/tiny.yaml --override dpo.beta=0.2 wandb.mode=online
```

## Weights & Biases

Logging is on by default (`wandb.mode: offline`). To stream live: `wandb login` then set
`wandb.mode: online` (or `--override wandb.mode=online`). Each round logs DPO metrics
(`dpo/loss`, `dpo/reward_margin`, `dpo/reward_accuracy`), judge metrics
(`judge/consistency_rate`, `judge/grounding_rate`), eval metrics
(`eval/judge_score`, `eval/win_rate_vs_base`, `eval/chosen_logprob`), and the HPO
agent's proposals (`hpo/learning_rate`, `hpo/beta`, `hpo/num_candidates`). Offline runs
sync later with `wandb sync outputs/**/wandb/offline-run-*`.

## Outputs

```
outputs/<exp>/
  config.resolved.yaml     # exact merged config used
  experiment_log.jsonl     # per-round metrics (one JSON per round)
  hpo_history.jsonl        # the agent's config proposals + reasoning
  summary.json             # judge_score trajectory + total improvement
  round_t/student/         # LoRA checkpoint after round t
```

## Reproducibility

* Everything is seeded (`set_seed`) and the resolved config is saved.
* `judge_score` trajectory and the baseline are written to `summary.json`.
* The ablation harness reproduces the paper's main table into
  `outputs/ablations/results.{csv,md}`.

## Key design choices (and the risks they address)

* **Calibration** (order-shuffle + per-prompt z-normalization + grounding-required
  prompt + multi-prompt ensemble) mitigates the MLLM-as-a-judge failure modes
  (position/verbosity bias, hallucinated grounding).
* **Drift anchoring**: `win_rate_vs_base` (vs a frozen round-0 baseline) and
  `chosen_logprob` (judge-independent) detect reward hacking — if the judge's approval
  rises while these fall, the loop is gaming the judge.
* **Collusion control**: `model.separate_judge=true` decouples judge weights from the
  student to avoid student-judge collusion at scale.
* **Collapse control**: the HPO agent watches the reward margin and backs off
  lr/β when it detects KL/margin blow-up.

See [`paper/paper.md`](paper/paper.md) for the full writeup.
