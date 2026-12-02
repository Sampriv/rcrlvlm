"""Model loading and inference helpers for the student/judge VLMs.

A single code path supports SmolVLM-256M (smoke test) through multi-billion
parameter VLMs by changing only `ModelConfig.student_id` / `judge_id`.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from .config import ModelConfig
from .utils import autocast_dtype, get_logger, pick_device

log = get_logger(__name__)


def _resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "auto":
        return autocast_dtype(device)
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


@dataclass
class VLM:
    """Wraps a vision-language model + processor with generation/scoring helpers."""

    model: Any
    processor: Any
    device: torch.device
    dtype: torch.dtype
    max_new_tokens: int = 64
    name: str = "vlm"

    # ---- chat formatting ---------------------------------------------------
    def build_inputs(self, image: Image.Image, text: str) -> dict:
        messages = [{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": text}],
        }]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[image], return_tensors="pt")
        return {k: v.to(self.device) for k, v in inputs.items()}

    # ---- generation --------------------------------------------------------
    @torch.no_grad()
    def generate(self, image: Image.Image, text: str, *, temperature: float = 0.0,
                 top_p: float = 1.0, max_new_tokens: int | None = None) -> str:
        inputs = self.build_inputs(image, text)
        do_sample = temperature and temperature > 0
        gen = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            do_sample=bool(do_sample),
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            pad_token_id=self.processor.tokenizer.pad_token_id
            or self.processor.tokenizer.eos_token_id,
        )
        in_len = inputs["input_ids"].shape[1]
        out = gen[0][in_len:]
        text_out = self.processor.tokenizer.decode(out, skip_special_tokens=True)
        return text_out.strip()

    @torch.no_grad()
    def generate_candidates(self, image: Image.Image, text: str, n: int,
                            temperature: float, top_p: float) -> list[str]:
        cands: list[str] = []
        for _ in range(n):
            cands.append(self.generate(image, text, temperature=temperature, top_p=top_p))
        # de-duplicate while preserving order; fall back if all identical
        seen, uniq = set(), []
        for c in cands:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        return uniq if len(uniq) > 1 else cands

    @torch.no_grad()
    def score_text(self, image: Image.Image, prompt_text: str, response: str) -> float:
        """Average per-token log-prob the model assigns to `response` (for analysis/eval)."""
        messages = [{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt_text}],
        }]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        full = prompt + response
        p_inputs = self.processor(text=prompt, images=[image], return_tensors="pt")
        f_inputs = self.processor(text=full, images=[image], return_tensors="pt")
        f_inputs = {k: v.to(self.device) for k, v in f_inputs.items()}
        labels = f_inputs["input_ids"].clone()
        plen = p_inputs["input_ids"].shape[1]
        labels[:, :plen] = -100
        out = self.model(**f_inputs, labels=labels)
        # mean NLL -> log prob = -loss
        return float(-out.loss.detach().cpu())

    def set_trainable_lora(self, mcfg: ModelConfig):
        from peft import LoraConfig, get_peft_model
        peft_cfg = LoraConfig(
            r=mcfg.lora_r,
            lora_alpha=mcfg.lora_alpha,
            lora_dropout=mcfg.lora_dropout,
            target_modules=mcfg.lora_target_modules or "all-linear",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.model, peft_cfg)
        return peft_cfg


def load_vlm(model_id: str, mcfg: ModelConfig, *, name: str = "vlm",
             trainable: bool = False) -> VLM:
    device = pick_device(mcfg.device)
    dtype = _resolve_dtype(mcfg.dtype, device)
    log.info("Loading %s (%s) on %s dtype=%s", name, model_id, device, dtype)
    processor = AutoProcessor.from_pretrained(model_id)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    # Collapse image-splitting to cut visual-token count (key MPS memory lever).
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor,
                                                         "do_image_splitting"):
        processor.image_processor.do_image_splitting = bool(mcfg.image_splitting)
        log.info("%s: do_image_splitting=%s", name, mcfg.image_splitting)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
    model.to(device)
    if not trainable:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return VLM(model=model, processor=processor, device=device, dtype=dtype,
               max_new_tokens=mcfg.max_new_tokens, name=name)


def clone_vlm(src: VLM, name: str) -> VLM:
    """Independent deep copy (separate-judge setting to avoid student-judge collusion)."""
    model = copy.deepcopy(src.model)
    return VLM(model=model, processor=src.processor, device=src.device, dtype=src.dtype,
               max_new_tokens=src.max_new_tokens, name=name)
