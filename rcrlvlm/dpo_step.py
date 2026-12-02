"""Self-rewarding DPO training step (Component 2).

Wraps TRL's DPOTrainer for vision-language models. Returns the metrics the
HPO agent reads back (loss, reward margin, accuracy, grad norm).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Config
from .models import VLM
from .utils import get_logger

log = get_logger(__name__)


@dataclass
class DPOMetrics:
    loss: float = float("nan")
    reward_margin: float = float("nan")     # mean (chosen - rejected) implicit reward
    reward_accuracy: float = float("nan")   # fraction with chosen > rejected
    chosen_reward: float = float("nan")
    rejected_reward: float = float("nan")
    grad_norm: float = float("nan")
    n_pairs: int = 0

    def to_dict(self) -> dict[str, float]:
        return {f"dpo/{k}": v for k, v in self.__dict__.items()}


def _extract_metrics(log_history: list[dict], n_pairs: int) -> DPOMetrics:
    m = DPOMetrics(n_pairs=n_pairs)

    def last(key: str):
        vals = [h[key] for h in log_history if key in h]
        return vals[-1] if vals else None

    def avg(key: str):
        vals = [h[key] for h in log_history if key in h]
        return sum(vals) / len(vals) if vals else None

    loss = last("loss") if last("loss") is not None else last("train_loss")
    if loss is not None:
        m.loss = float(loss)
    for src, dst in [("rewards/margins", "reward_margin"),
                     ("rewards/accuracies", "reward_accuracy"),
                     ("rewards/chosen", "chosen_reward"),
                     ("rewards/rejected", "rejected_reward"),
                     ("grad_norm", "grad_norm")]:
        v = avg(src)
        if v is not None:
            setattr(m, dst, float(v))
    return m


def run_dpo(cfg: Config, student: VLM, train_ds: Any, *, round_idx: int,
            output_dir: str, report_to: list[str]) -> DPOMetrics:
    from trl import DPOConfig, DPOTrainer

    d = cfg.dpo
    out = str(Path(output_dir) / f"round_{round_idx}" / "dpo")
    args = DPOConfig(
        output_dir=out,
        learning_rate=d.learning_rate,
        beta=d.beta,
        label_smoothing=d.label_smoothing,
        loss_type=d.loss_type,
        per_device_train_batch_size=d.per_device_train_batch_size,
        gradient_accumulation_steps=d.gradient_accumulation_steps,
        num_train_epochs=d.num_train_epochs,
        max_length=d.max_length,
        warmup_ratio=d.warmup_ratio,
        max_grad_norm=d.max_grad_norm,
        optim=d.optim,
        logging_steps=1,
        save_strategy="no",
        report_to=report_to,
        seed=cfg.seed,
        remove_unused_columns=False,
        bf16=(student.dtype.__str__() == "torch.bfloat16"),
        gradient_checkpointing=cfg.model.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False}
        if cfg.model.gradient_checkpointing else None,
        dataset_num_proc=1,
        precompute_ref_log_probs=False,
        run_name=f"{cfg.experiment}-r{round_idx}-dpo",
    )
    log.info("DPO round %d: %d pairs lr=%.2e beta=%.3f", round_idx, len(train_ds),
             d.learning_rate, d.beta)
    if cfg.model.gradient_checkpointing and hasattr(student.model, "enable_input_require_grads"):
        # frozen LoRA base needs input grads enabled for checkpointing to flow
        student.model.enable_input_require_grads()
    trainer = DPOTrainer(
        model=student.model,
        ref_model=None,                 # PEFT/LoRA: reference = base model with adapters off
        args=args,
        train_dataset=train_ds,
        processing_class=student.processor,
    )
    trainer.train()
    metrics = _extract_metrics(trainer.state.log_history, n_pairs=len(train_ds))
    # keep the (now-updated) model on the wrapper
    student.model = trainer.model
    log.info("DPO round %d done: loss=%.4f margin=%.4f acc=%.3f", round_idx,
             metrics.loss, metrics.reward_margin, metrics.reward_accuracy)
    return metrics
