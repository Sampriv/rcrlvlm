"""Typed, YAML-backed configuration for the recursive VLM loop.

Every knob the framework exposes lives here so that scaling from a 256M
smoke test to a multi-billion-parameter run is a one-file change.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    student_id: str = "HuggingFaceTB/SmolVLM-256M-Instruct"
    # If judge_id is empty the student is reused as judge (with optional weight freeze).
    judge_id: str = ""
    separate_judge: bool = False  # if True and judge_id empty, deep-copy student at round 0
    dtype: str = "auto"           # auto|float32|bfloat16|float16
    device: str = "auto"          # auto|cpu|mps|cuda
    # Idefics3/SmolVLM shatter each image into many sub-image patches (1000+ visual
    # tokens). Disabling splitting collapses that to ~64 tokens — the single biggest
    # memory lever for DPO (4 forward passes) on MPS. Re-enable only on a big GPU.
    image_splitting: bool = False
    gradient_checkpointing: bool = True
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # Modules to target with LoRA; empty -> let peft pick linear layers.
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    max_new_tokens: int = 64


@dataclass
class DataConfig:
    # Source of (image, prompt) pool + optional reference answers.
    dataset_id: str = "HuggingFaceH4/rlaif-v_formatted"
    split: str = "train"
    pool_size: int = 64           # number of prompts sampled into the pool
    eval_size: int = 16           # held-out eval prompts
    image_max_side: int = 384     # downscale long side for memory
    seed: int = 0
    # If True, use the dataset's own chosen/rejected pairs (fast baseline path).
    # If False, generate candidates with the student and let the judge build pairs.
    use_external_pairs: bool = False
    num_candidates: int = 3       # candidates generated per prompt in self-reward mode
    gen_temperature: float = 0.9
    gen_top_p: float = 0.95
    # How preference pairs are LABELLED each round (the "reward"):
    #   judge      -> the calibrated self-judge ranks candidates (gameable; the loop we study)
    #   none       -> NO quality signal: candidates are paired at random (control; pure
    #                 self-training on unfiltered outputs -> the model-collapse setup)
    #   verifiable -> reward = does the candidate MATCH a ground-truth short answer
    #                 (RLVR; grounded -> should NOT reward-hack). Pool is pulled from
    #                 `verifiable_dataset_id` (short-answer QA with checkable gold).
    reward_mode: str = "judge"
    verifiable_dataset_id: str = "lmms-lab/POPE"
    verifiable_split: str = "test"


@dataclass
class JudgeConfig:
    # Calibration / failure-mode mitigations (Components 3 & 4).
    calibrate: bool = True
    shuffle_order: bool = True     # mitigate position bias
    ensemble_prompts: int = 2      # number of judge prompt variants to average
    require_grounding: bool = True # judge must cite visual evidence
    length_penalty: float = 0.0    # subtract penalty * (len/maxlen) to fight verbosity bias
    score_scale: int = 10          # judge scores responses on 1..score_scale
    margin_threshold: float = 1.0  # min score gap to accept a preference pair
    max_pairs_per_round: int = 64


@dataclass
class DPOConfigBlock:
    learning_rate: float = 5e-5
    beta: float = 0.1              # KL penalty; the HPO agent adapts this
    label_smoothing: float = 0.0
    loss_type: str = "sigmoid"     # sigmoid|ipo|... (ablate SimPO etc.)
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    num_train_epochs: float = 1.0
    max_length: int = 1024
    max_prompt_length: int = 512
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch"


@dataclass
class JudgeImproveConfig:
    enabled: bool = True
    n_tasks: int = 16             # self-synthesized judgment tasks per round
    consistency_filter: bool = True
    learning_rate: float = 5e-5
    num_train_epochs: float = 1.0


@dataclass
class HPOConfig:
    enabled: bool = True
    backend: str = "rule"          # rule|claude  (claude uses the Anthropic API if available)
    # Bounds the agent must respect.
    lr_min: float = 1e-6
    lr_max: float = 5e-4
    beta_min: float = 0.01
    beta_max: float = 0.5
    kl_collapse_threshold: float = 50.0   # reward margin blow-up => reduce beta-ish signal
    target_reward_margin: float = 2.0     # desired chosen-rejected logprob margin
    # Anchor guard (anti-collapse): when the judge-INDEPENDENT anchor
    # (eval/chosen_logprob) regresses below its best-so-far by > anchor_tol, the
    # controller treats it as self-reward over-optimization and BACKS OFF beta
    # (x anchor_backoff) and freezes candidate escalation, instead of cranking
    # beta toward target_reward_margin. This is the experimental anti-collapse
    # mechanism; off by default to preserve the vanilla baseline behavior.
    anchor_guard: bool = False
    anchor_tol: float = 0.005             # logprob regression tolerance (nats)
    anchor_backoff: float = 0.7           # beta multiplier when the anchor regresses


@dataclass
class LoopConfig:
    max_rounds: int = 3
    convergence_epsilon: float = 0.01     # min eval-delta to keep going
    patience: int = 2                     # stop after this many sub-epsilon rounds
    eval_every: int = 1
    save_every: int = 1


@dataclass
class WandbConfig:
    enabled: bool = True
    project: str = "rcrlvlm"
    entity: str = ""
    mode: str = "online"          # online|offline|disabled
    run_name: str = ""


@dataclass
class Config:
    experiment: str = "rcrlvlm-tiny"
    output_dir: str = "outputs/rcrlvlm-tiny"
    seed: int = 0
    # Ablation switches (set False to remove a component for the ablation study).
    ablate_hpo: bool = False
    ablate_judge_improve: bool = False
    ablate_calibration: bool = False
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    dpo: DPOConfigBlock = field(default_factory=DPOConfigBlock)
    judge_improve: JudgeImproveConfig = field(default_factory=JudgeImproveConfig)
    hpo: HPOConfig = field(default_factory=HPOConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    # ---- (de)serialization -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @staticmethod
    def _merge(base: dict, override: dict) -> dict:
        out = copy.deepcopy(base)
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = Config._merge(out[k], v)
            else:
                out[k] = v
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        base = asdict(cls())
        merged = cls._merge(base, d or {})
        return cls(
            experiment=merged["experiment"],
            output_dir=merged["output_dir"],
            seed=merged["seed"],
            ablate_hpo=merged["ablate_hpo"],
            ablate_judge_improve=merged["ablate_judge_improve"],
            ablate_calibration=merged["ablate_calibration"],
            model=ModelConfig(**merged["model"]),
            data=DataConfig(**merged["data"]),
            judge=JudgeConfig(**merged["judge"]),
            dpo=DPOConfigBlock(**merged["dpo"]),
            judge_improve=JudgeImproveConfig(**merged["judge_improve"]),
            hpo=HPOConfig(**merged["hpo"]),
            loop=LoopConfig(**merged["loop"]),
            wandb=WandbConfig(**merged["wandb"]),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        return cls.from_dict(d)
