"""The recursive VLM self-improvement loop (the unified framework).

Each round runs the five stages from vlm_recursive_learning.md:
  1. DATA CURATION          (preference.build_preference_dataset + calibrated judge)
  2. TRAINING               (dpo_step.run_dpo — the weights are adjusted here)
  3. JUDGE IMPROVEMENT      (judge_improve.improve_judge)
  4. HYPERPARAMETER UPDATE  (hpo_agent.HPOAgent.propose/apply)
  5. CONVERGENCE CHECK      (metrics.evaluate + ConvergenceState)

Everything is logged to W&B (one run, round as step) and to a local JSONL
experiment log so results are reproducible and paper-ready.
"""
from __future__ import annotations

import time
from pathlib import Path

from .config import Config
from .data import load_pool
from .dpo_step import run_dpo
from .hpo_agent import HPOAgent, RoundRecord
from .judge import CalibratedJudge
from .judge_improve import improve_judge
from .metrics import ConvergenceState, evaluate
from .models import clone_vlm, load_vlm
from .preference import build_preference_dataset
from .utils import append_jsonl, ensure_dir, get_logger, set_seed, write_json

log = get_logger(__name__)


class RecursiveVLMTrainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        set_seed(cfg.seed)
        ensure_dir(cfg.output_dir)
        self.log_path = str(Path(cfg.output_dir) / "experiment_log.jsonl")
        self.wandb_run = None
        self.report_to: list[str] = []

    # ---- W&B ---------------------------------------------------------------
    def _init_wandb(self):
        wc = self.cfg.wandb
        if not wc.enabled or wc.mode == "disabled":
            return
        try:
            import wandb
        except Exception:
            log.warning("wandb not available; continuing without it")
            return
        self.wandb_run = wandb.init(
            project=wc.project,
            entity=wc.entity or None,
            name=wc.run_name or self.cfg.experiment,
            mode=wc.mode,
            config=self.cfg.to_dict(),
            reinit=True,
        )
        self.report_to = ["wandb"]

    def _log(self, metrics: dict, step: int):
        append_jsonl(self.log_path, {"round": step, **metrics})
        if self.wandb_run is not None:
            self.wandb_run.log(metrics, step=step)

    # ---- main loop ---------------------------------------------------------
    def run(self):
        cfg = self.cfg
        self._init_wandb()
        log.info("=== Recursive VLM loop: %s ===", cfg.experiment)
        cfg.save(str(Path(cfg.output_dir) / "config.resolved.yaml"))

        # models
        student = load_vlm(cfg.model.student_id, cfg.model, name="student", trainable=True)
        if cfg.model.use_lora:
            student.set_trainable_lora(cfg.model)
        # judge: same weights (co-evolution) or an independent clone (anti-collusion)
        if cfg.model.separate_judge:
            judge_vlm = (load_vlm(cfg.model.judge_id or cfg.model.student_id, cfg.model,
                                  name="judge", trainable=True)
                         if cfg.model.judge_id else clone_vlm(student, "judge"))
        else:
            judge_vlm = student
        judge = CalibratedJudge(judge_vlm, cfg.judge, ablate_calibration=cfg.ablate_calibration)

        # data
        train_pool, eval_pool = load_pool(cfg.data)

        agent = HPOAgent(cfg)
        conv = ConvergenceState(epsilon=cfg.loop.convergence_epsilon, patience=cfg.loop.patience)

        # round-0 baseline answers (frozen anchor for win-rate drift detection)
        log.info("--- Round 0: baseline eval ---")
        base_metrics, baseline_answers = evaluate(student, judge, eval_pool, None)
        self._log({"round_idx": 0, **base_metrics.to_dict(),
                   "dpo/learning_rate": cfg.dpo.learning_rate, "dpo/beta": cfg.dpo.beta}, step=0)
        prev_eval = base_metrics

        for t in range(1, cfg.loop.max_rounds + 1):
            t0 = time.time()
            log.info("================ ROUND %d/%d ================", t, cfg.loop.max_rounds)

            # 1. DATA CURATION
            train_ds, pairs = build_preference_dataset(cfg, train_pool, student, judge)
            if train_ds is None or len(train_ds) == 0:
                log.warning("no preference pairs this round; stopping early")
                break

            # 2. TRAINING (weights adjusted)
            dpo_metrics = run_dpo(cfg, student, train_ds, round_idx=t,
                                  output_dir=cfg.output_dir, report_to=self.report_to)
            student.model.eval()  # leave train mode (DPOTrainer leaves it on) before judge/eval gens

            # 3. JUDGE IMPROVEMENT
            ji_metrics = improve_judge(cfg, judge, pairs)

            # 5(a). CONVERGENCE EVAL  (run before HPO so the agent sees fresh eval)
            eval_metrics, _ = evaluate(student, judge, eval_pool, baseline_answers)

            # 4. HYPERPARAMETER UPDATE
            combined = {**dpo_metrics.to_dict(), **ji_metrics.to_dict(), **eval_metrics.to_dict()}
            proposal = agent.propose(combined)
            agent.record(RoundRecord(round_idx=t,
                                     config={"lr": cfg.dpo.learning_rate, "beta": cfg.dpo.beta,
                                             "num_candidates": cfg.data.num_candidates},
                                     metrics=combined, reasoning=proposal.reasoning))
            agent.apply(proposal)

            # logging
            round_log = {
                "round_idx": t,
                "n_pairs": len(train_ds),
                "time_sec": round(time.time() - t0, 1),
                **combined,
                "hpo/learning_rate": proposal.learning_rate,
                "hpo/beta": proposal.beta,
                "hpo/num_candidates": proposal.num_candidates,
                "hpo/backend": proposal.backend,
            }
            self._log(round_log, step=t)
            append_jsonl(str(Path(cfg.output_dir) / "hpo_history.jsonl"),
                         {"round": t, "reasoning": proposal.reasoning, **proposal.to_dict()})

            # checkpoint
            if t % cfg.loop.save_every == 0:
                ckpt = Path(cfg.output_dir) / f"round_{t}" / "student"
                ensure_dir(ckpt)
                try:
                    student.model.save_pretrained(str(ckpt))
                    log.info("saved student checkpoint -> %s", ckpt)
                except Exception as e:
                    log.warning("checkpoint failed: %s", e)

            # 5(b). CONVERGENCE CHECK on the judge's approval signal
            converged = conv.update(eval_metrics.judge_score)
            delta = (eval_metrics.judge_score - prev_eval.judge_score)
            log.info("round %d: judge_score delta=%+.4f (eps=%.3f, below=%d/%d)",
                     t, delta, cfg.loop.convergence_epsilon, conv.below_count, cfg.loop.patience)
            prev_eval = eval_metrics
            if converged:
                log.info("CONVERGED after round %d (delta < eps for %d rounds)", t, cfg.loop.patience)
                break

        # final summary
        # Iterative DPO is non-monotone: the loop saves every round_t/student
        # checkpoint, so we report BOTH the last round and the best round. The
        # best-of-loop is the checkpoint you would actually deploy; the final
        # round is reported for transparency about the trajectory's shape.
        best_round = (max(range(len(conv.history)), key=lambda i: conv.history[i]) + 1
                      if conv.history else None)
        best_score = max(conv.history) if conv.history else None
        summary = {
            "experiment": cfg.experiment,
            "rounds_run": len(conv.history),
            "judge_score_history": conv.history,
            "baseline_judge_score": base_metrics.judge_score,
            "final_judge_score": conv.history[-1] if conv.history else None,
            "final_improvement": (conv.history[-1] - base_metrics.judge_score) if conv.history else None,
            "best_round": best_round,
            "best_judge_score": best_score,
            "best_improvement": (best_score - base_metrics.judge_score) if best_score is not None else None,
        }
        write_json(str(Path(cfg.output_dir) / "summary.json"), summary)
        log.info("SUMMARY: %s", summary)
        if self.wandb_run is not None:
            try:
                import wandb
                self.wandb_run.summary.update(summary)
                wandb.finish()
            except Exception:
                pass
        return summary
