"""Data-pool loading for the recursive loop.

The pool is a list of (image, prompt) items, optionally carrying the source
dataset's own chosen/rejected answers so we can run either:
  * the fast external-pairs baseline (use_external_pairs=True), or
  * the self-reward path where the student generates candidates and the
    calibrated judge constructs the preference pairs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from .config import DataConfig
from .utils import get_logger

log = get_logger(__name__)


@dataclass
class PoolItem:
    image: Image.Image
    prompt: str
    item_id: str
    chosen: str | None = None      # present only when dataset ships preference pairs
    rejected: str | None = None
    gold: str | None = None        # ground-truth short answer (verifiable reward mode)
    meta: dict[str, Any] = field(default_factory=dict)


def _downscale(img: Image.Image, max_side: int) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    s = max(w, h)
    if s > max_side:
        scale = max_side / s
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    return img


def _extract_text(field_val: Any) -> str:
    """RLAIF-V's chosen/rejected/prompt come as chat-message lists; flatten to text."""
    if isinstance(field_val, str):
        return field_val
    if isinstance(field_val, list):
        parts = []
        for msg in field_val:
            content = msg.get("content", "") if isinstance(msg, dict) else str(msg)
            if isinstance(content, list):
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "text":
                        parts.append(c.get("text", ""))
            else:
                parts.append(str(content))
        return " ".join(p for p in parts if p).strip()
    return str(field_val)


def load_verifiable_pool(cfg: DataConfig) -> tuple[list[PoolItem], list[PoolItem]]:
    """Pool of (image, question, GOLD short-answer) for RLVR (verifiable reward).

    Defaults to lmms-lab/POPE (binary yes/no with a checkable gold), but works for
    any HF VQA-style set exposing image + question + answer. The gold answer enables
    a grounded reward (match vs. truth) that the model cannot talk its way around.
    """
    from datasets import load_dataset

    n_total = cfg.pool_size + cfg.eval_size
    log.info("Loading %d VERIFIABLE items from %s[%s]",
             n_total, cfg.verifiable_dataset_id, cfg.verifiable_split)
    ds = load_dataset(cfg.verifiable_dataset_id, split=cfg.verifiable_split, streaming=True)
    ds = ds.shuffle(seed=cfg.seed, buffer_size=max(1000, n_total * 4))

    items: list[PoolItem] = []
    for i, ex in enumerate(ds):
        if len(items) >= n_total:
            break
        img = ex.get("image")
        if img is None:
            imgs = ex.get("images")
            if isinstance(imgs, list) and imgs:
                img = imgs[0]
        question = _extract_text(ex.get("question", ex.get("prompt", "")))
        gold = _extract_text(ex.get("answer", ex.get("answers", ex.get("label", ""))))
        if img is None or not question or not gold:
            continue
        try:
            img = _downscale(img, cfg.image_max_side)
        except Exception as e:
            log.warning("skip image %d: %s", i, e)
            continue
        # Coax a single-token answer so the verifiable match is clean.
        prompt = f"{question}\nAnswer with a single word."
        g = gold.strip().lower()
        # chosen=gold so the existing chosen_logprob anchor measures the log-prob of the
        # CORRECT answer (judge-independent quality signal for the verifiable loop too).
        items.append(PoolItem(image=img, prompt=prompt, item_id=f"vitem-{len(items)}",
                              chosen=g, gold=g))

    if len(items) < n_total:
        log.warning("only collected %d/%d verifiable items", len(items), n_total)
    eval_pool = items[: cfg.eval_size]
    train_pool = items[cfg.eval_size:]
    log.info("verifiable pool ready: %d train, %d eval", len(train_pool), len(eval_pool))
    return train_pool, eval_pool


def load_pool(cfg: DataConfig) -> tuple[list[PoolItem], list[PoolItem]]:
    """Return (train_pool, eval_pool)."""
    if cfg.reward_mode == "verifiable":
        return load_verifiable_pool(cfg)

    from datasets import load_dataset

    n_total = cfg.pool_size + cfg.eval_size
    log.info("Loading %d items from %s[%s]", n_total, cfg.dataset_id, cfg.split)
    # Stream to avoid pulling the full 83k-sample dataset onto disk.
    ds = load_dataset(cfg.dataset_id, split=cfg.split, streaming=True)
    ds = ds.shuffle(seed=cfg.seed, buffer_size=max(1000, n_total * 4))

    items: list[PoolItem] = []
    for i, ex in enumerate(ds):
        if len(items) >= n_total:
            break
        img = ex.get("image")
        if img is None:
            imgs = ex.get("images")
            if isinstance(imgs, list) and imgs:
                img = imgs[0]
        if img is None:
            continue
        try:
            img = _downscale(img, cfg.image_max_side)
        except Exception as e:  # corrupt image -> skip
            log.warning("skip image %d: %s", i, e)
            continue
        prompt = _extract_text(ex.get("prompt", ex.get("question", "")))
        if not prompt:
            prompt = "Describe this image in detail."
        chosen = _extract_text(ex["chosen"]) if "chosen" in ex else None
        rejected = _extract_text(ex["rejected"]) if "rejected" in ex else None
        items.append(PoolItem(image=img, prompt=prompt, item_id=f"item-{len(items)}",
                              chosen=chosen, rejected=rejected))

    if len(items) < n_total:
        log.warning("only collected %d/%d items", len(items), n_total)
    eval_pool = items[: cfg.eval_size]
    train_pool = items[cfg.eval_size:]
    log.info("pool ready: %d train, %d eval", len(train_pool), len(eval_pool))
    return train_pool, eval_pool
