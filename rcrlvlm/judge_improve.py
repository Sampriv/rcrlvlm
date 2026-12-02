"""Self-improving VLM judge (Component 6).

Each round the judge:
  1. synthesizes judgment tasks (image, question, response_A, response_B) from the
     round's preference pairs,
  2. produces a chain-of-thought + verdict for each,
  3. keeps only *internally consistent* traces — the stated verdict must agree
     with the score-based preference AND cite visual grounding,
  4. fine-tunes on the kept traces (a short, MPS-safe manual SGD loop over LoRA
     params) so the judge gets stricter in lock-step with the student.

This yields the co-evolutionary dynamic the framework calls for, while staying
cheap enough to run on a laptop.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from .config import Config
from .judge import CalibratedJudge, PreferencePair
from .models import VLM
from .utils import get_logger

log = get_logger(__name__)

VERDICT_PROMPT = (
    "Compare two answers about the image. Think step by step, cite what is visible, "
    "then end with 'Verdict: A' or 'Verdict: B'.\n"
    "QUESTION: {q}\nANSWER A: {a}\nANSWER B: {b}\nReasoning:"
)
GROUNDING_WORDS = ("image", "shows", "visible", "see", "appears", "depicts", "picture")


@dataclass
class JudgeImproveMetrics:
    n_tasks: int = 0
    n_consistent: int = 0
    consistency_rate: float = float("nan")
    sft_loss: float = float("nan")
    grounding_rate: float = float("nan")

    def to_dict(self) -> dict[str, float]:
        return {f"judge/{k}": v for k, v in self.__dict__.items()}


def _verdict(text: str) -> str | None:
    m = re.search(r"verdict[:\s]+\(?([ab])\)?", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def _build_target_inputs(vlm: VLM, image, prompt_text: str, target: str):
    messages = [{"role": "user",
                 "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
    prompt = vlm.processor.apply_chat_template(messages, add_generation_prompt=True)
    full = prompt + " " + target
    p_ids = vlm.processor(text=prompt, images=[image], return_tensors="pt")["input_ids"]
    enc = vlm.processor(text=full, images=[image], return_tensors="pt")
    enc = {k: v.to(vlm.device) for k, v in enc.items()}
    labels = enc["input_ids"].clone()
    plen = p_ids.shape[1]
    labels[:, :plen] = -100
    return enc, labels


def improve_judge(cfg: Config, judge: CalibratedJudge, pairs: list[PreferencePair]) -> JudgeImproveMetrics:
    jc = cfg.judge_improve
    m = JudgeImproveMetrics()
    if not jc.enabled or cfg.ablate_judge_improve or not pairs:
        log.info("judge improvement skipped (enabled=%s ablate=%s pairs=%d)",
                 jc.enabled, cfg.ablate_judge_improve, len(pairs))
        return m

    vlm = judge.vlm
    tasks = pairs[: jc.n_tasks]
    m.n_tasks = len(tasks)
    kept = []        # (image, prompt_text, target_text)
    grounded = 0
    for p in tasks:
        # randomize which slot the chosen answer occupies to avoid teaching position bias
        import random
        chosen_is_a = random.random() < 0.5
        a, b = (p.chosen, p.rejected) if chosen_is_a else (p.rejected, p.chosen)
        gold = "A" if chosen_is_a else "B"
        vp = VERDICT_PROMPT.format(q=p.prompt, a=a, b=b)
        # judge must reconstruct the image from the pair; fetch it from meta if present
        image = p.meta.get("image")
        if image is None:
            continue
        trace = vlm.generate(image, vp, temperature=0.0, max_new_tokens=96)
        verdict = _verdict(trace)
        is_grounded = any(w in trace.lower() for w in GROUNDING_WORDS)
        grounded += int(is_grounded)
        consistent = (verdict == gold)
        if jc.consistency_filter and not (consistent and is_grounded):
            continue
        # teaching target: a clean grounded rationale ending in the correct verdict
        target = trace if verdict == gold else f"{trace}\nVerdict: {gold}"
        kept.append((image, vp, target))

    m.n_consistent = len(kept)
    m.consistency_rate = len(kept) / max(1, len(tasks))
    m.grounding_rate = grounded / max(1, len(tasks))
    log.info("judge tasks=%d consistent&grounded=%d (%.0f%%)", len(tasks), len(kept),
             100 * m.consistency_rate)
    if not kept:
        return m

    # short SFT over trainable params (LoRA adapters if present)
    vlm.model.train()
    params = [p for p in vlm.model.parameters() if p.requires_grad]
    if not params:
        log.warning("judge has no trainable params; skipping SFT")
        vlm.model.eval()
        return m
    opt = torch.optim.AdamW(params, lr=jc.learning_rate)
    losses = []
    n_epochs = max(1, int(jc.num_train_epochs))
    for _ in range(n_epochs):
        for image, vp, target in kept:
            enc, labels = _build_target_inputs(vlm, image, vp, target)
            out = vlm.model(**enc, labels=labels)
            loss = out.loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
    vlm.model.eval()
    m.sft_loss = sum(losses) / len(losses) if losses else float("nan")
    log.info("judge SFT done: loss=%.4f over %d steps", m.sft_loss, len(losses))
    return m
