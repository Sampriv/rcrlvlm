"""Build a DPO preference dataset (Component 1: data curation).

Two paths feed the same DPO trainer:
  * external pairs  -> use the dataset's own chosen/rejected (fast baseline)
  * self-reward     -> student generates candidates, calibrated judge ranks them

Output is a `datasets.Dataset` in TRL's conversational DPO format:
  { "images": [PIL], "prompt": [chat msgs], "chosen": [chat msgs], "rejected": [chat msgs] }
"""
from __future__ import annotations

import random
from typing import Any

from .config import Config
from .data import PoolItem
from .judge import CalibratedJudge, PreferencePair
from .models import VLM
from .utils import get_logger

log = get_logger(__name__)


def _norm(s: str) -> str:
    return "".join(c for c in (s or "").strip().lower() if c.isalnum() or c.isspace()).strip()


def verifiable_reward(candidate: str, gold: str) -> float:
    """Grounded reward in {0,1}: does the candidate's answer MATCH the gold short answer.

    Robust to the model wrapping the answer in a sentence: for a single-token gold
    (e.g. POPE "yes"/"no") we look for the gold token standing alone in the candidate;
    otherwise we require the gold string to appear as a normalized substring. This is
    the un-gameable signal — the model cannot raise it without actually being correct.
    """
    g = _norm(gold)
    c = _norm(candidate)
    if not g:
        return 0.0
    if " " not in g:  # single-token gold -> require it as a standalone word
        return 1.0 if g in c.split() else 0.0
    return 1.0 if g in c else 0.0


def _conv(role: str, *, image: bool = False, text: str = "") -> list[dict]:
    content: list[dict] = []
    if image:
        content.append({"type": "image"})
    if text:
        content.append({"type": "text", "text": text})
    return [{"role": role, "content": content}]


def pairs_to_hf_dataset(pairs: list[PreferencePair], images_by_id: dict[str, Any]):
    from datasets import Dataset

    rows = {"images": [], "prompt": [], "chosen": [], "rejected": []}
    for p in pairs:
        rows["images"].append([images_by_id[p.item_id]])
        rows["prompt"].append(_conv("user", image=True, text=p.prompt))
        rows["chosen"].append(_conv("assistant", text=p.chosen))
        rows["rejected"].append(_conv("assistant", text=p.rejected))
    return Dataset.from_dict(rows)


def build_preference_dataset(cfg: Config, pool: list[PoolItem], student: VLM,
                             judge: CalibratedJudge) -> tuple[Any, list[PreferencePair]]:
    pairs: list[PreferencePair] = []
    images_by_id: dict[str, Any] = {}

    if cfg.data.use_external_pairs:
        for it in pool:
            if it.chosen and it.rejected and it.chosen != it.rejected:
                pairs.append(PreferencePair(item_id=it.item_id, prompt=it.prompt,
                                            chosen=it.chosen, rejected=it.rejected,
                                            margin=float("nan"),
                                            meta={"source": "external", "image": it.image}))
                images_by_id[it.item_id] = it.image
            if len(pairs) >= cfg.judge.max_pairs_per_round:
                break
        log.info("external preference pairs: %d", len(pairs))
        return pairs_to_hf_dataset(pairs, images_by_id), pairs

    mode = cfg.data.reward_mode
    rng = random.Random(cfg.seed)
    n_correct = n_skipped_nocontrast = 0

    # Generate candidates per prompt; LABEL the pair according to reward_mode.
    for i, it in enumerate(pool):
        if len(pairs) >= cfg.judge.max_pairs_per_round:
            break
        cands = student.generate_candidates(
            it.image, it.prompt, n=cfg.data.num_candidates,
            temperature=cfg.data.gen_temperature, top_p=cfg.data.gen_top_p)
        cands = [c for c in cands if c and c.strip()]
        if len(cands) < 2:
            continue
        pair: PreferencePair | None = None

        if mode == "none":
            # NO quality signal: pick chosen/rejected at random (control / collapse setup).
            order = cands[:]
            rng.shuffle(order)
            pair = PreferencePair(item_id=it.item_id, prompt=it.prompt,
                                  chosen=order[0], rejected=order[1],
                                  margin=float("nan"), meta={"source": "none"})
        elif mode == "verifiable":
            # GROUNDED reward: correct (matches gold) beats incorrect. No contrast -> skip.
            scored = [(verifiable_reward(c, it.gold or ""), c) for c in cands]
            scored.sort(key=lambda t: t[0], reverse=True)
            best_r, best_c = scored[0]
            worst_r, worst_c = scored[-1]
            n_correct += int(best_r > 0)
            if best_r > worst_r:
                pair = PreferencePair(item_id=it.item_id, prompt=it.prompt,
                                      chosen=best_c, rejected=worst_c,
                                      margin=best_r - worst_r,
                                      meta={"source": "verifiable", "gold": it.gold})
            else:
                n_skipped_nocontrast += 1
        else:  # "judge" (default self-reward)
            pair = judge.make_pair(it.item_id, it.image, it.prompt, cands)

        if pair is not None:
            pair.meta["image"] = it.image
            pairs.append(pair)
            images_by_id[it.item_id] = it.image
        if (i + 1) % 8 == 0:
            log.info("curation[%s] %d/%d -> %d pairs", mode, i + 1, len(pool), len(pairs))

    if mode == "verifiable":
        log.info("verifiable pairs: %d (correct-candidate rate %.2f, skipped no-contrast %d)",
                 len(pairs), n_correct / max(1, len(pool)), n_skipped_nocontrast)
    else:
        log.info("%s preference pairs: %d (from %d prompts)", mode, len(pairs), len(pool))
    if not pairs:
        return None, pairs
    return pairs_to_hf_dataset(pairs, images_by_id), pairs
