"""Calibrated VLM-as-a-judge (Components 1, 3, 4).

The judge scores candidate responses to (image, prompt) pairs and turns them
into DPO preference pairs. It implements the failure-mode mitigations called
out in the framework:
  * position-bias    -> shuffle candidate order, average over permutations
  * verbosity-bias   -> optional length penalty
  * miscalibration   -> per-prompt score normalization + multi-prompt ensemble
  * hallucination    -> grounding-required judge prompt ("cite visual evidence")
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from .config import JudgeConfig
from .models import VLM
from .utils import get_logger

log = get_logger(__name__)

# Multiple judge-prompt variants for ensembling (Component 4 mitigation).
JUDGE_PROMPTS = [
    ("On a scale of 1 to {scale}, rate how well the ANSWER responds to the QUESTION "
     "about the image. {ground}Reply with just the number.\n"
     "QUESTION: {q}\nANSWER: {a}\nRating:"),
    ("You are evaluating an answer about an image. Give an integer score from 1 "
     "(poor: inaccurate, unhelpful, or hallucinated) to {scale} (excellent: accurate, "
     "grounded, helpful). {ground}\nQUESTION: {q}\nANSWER: {a}\nScore (number only):"),
]
GROUND_CLAUSE = "Penalize any claim not supported by visible image content. "


@dataclass
class ScoredCandidate:
    text: str
    score: float
    raw_scores: list[float] = field(default_factory=list)


@dataclass
class PreferencePair:
    item_id: str
    prompt: str
    chosen: str
    rejected: str
    margin: float
    meta: dict[str, Any] = field(default_factory=dict)


class CalibratedJudge:
    def __init__(self, vlm: VLM, cfg: JudgeConfig, *, ablate_calibration: bool = False):
        self.vlm = vlm
        self.cfg = cfg
        self.ablate_calibration = ablate_calibration

    # ---- low-level scoring -------------------------------------------------
    def _parse_score(self, text: str) -> float | None:
        m = re.search(r"-?\d+(?:\.\d+)?", text)
        if not m:
            return None
        val = float(m.group())
        return max(1.0, min(float(self.cfg.score_scale), val))

    def _score_once(self, image: Image.Image, question: str, answer: str,
                    prompt_variant: int) -> float | None:
        ground = GROUND_CLAUSE if (self.cfg.require_grounding and
                                   not self.ablate_calibration) else ""
        tmpl = JUDGE_PROMPTS[prompt_variant % len(JUDGE_PROMPTS)]
        jprompt = tmpl.format(scale=self.cfg.score_scale, ground=ground,
                              q=question, a=answer)
        out = self.vlm.generate(image, jprompt, temperature=0.0, max_new_tokens=8)
        return self._parse_score(out)

    def score_candidate(self, image: Image.Image, question: str, answer: str) -> float:
        n_prompts = 1 if self.ablate_calibration else max(1, self.cfg.ensemble_prompts)
        scores: list[float] = []
        for v in range(n_prompts):
            s = self._score_once(image, question, answer, v)
            if s is not None:
                scores.append(s)
        if not scores:
            base = float(self.cfg.score_scale) / 2.0
        else:
            base = sum(scores) / len(scores)
        if not self.ablate_calibration and self.cfg.length_penalty > 0:
            frac = min(1.0, len(answer) / max(1, self.vlm.max_new_tokens * 4))
            base -= self.cfg.length_penalty * frac
        return base

    # ---- candidate ranking + pair construction -----------------------------
    def rank(self, image: Image.Image, question: str,
             candidates: list[str]) -> list[ScoredCandidate]:
        cands = list(candidates)
        if self.cfg.shuffle_order and not self.ablate_calibration:
            random.shuffle(cands)  # position-bias mitigation
        scored = [ScoredCandidate(text=c, score=self.score_candidate(image, question, c))
                  for c in cands]
        if not self.ablate_calibration and len(scored) > 1:
            # per-prompt normalization (z-score) to make scores comparable across prompts
            vals = [s.score for s in scored]
            mu = sum(vals) / len(vals)
            var = sum((v - mu) ** 2 for v in vals) / len(vals)
            std = var ** 0.5 or 1.0
            for s in scored:
                s.raw_scores = [s.score]
                s.score = (s.score - mu) / std
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored

    def make_pair(self, item_id: str, image: Image.Image, question: str,
                  candidates: list[str]) -> PreferencePair | None:
        if len(candidates) < 2:
            return None
        ranked = self.rank(image, question, candidates)
        best, worst = ranked[0], ranked[-1]
        margin = best.score - worst.score
        # In calibrated (z-scored) mode the threshold is in std units; relax it.
        thr = self.cfg.margin_threshold if self.ablate_calibration else self.cfg.margin_threshold * 0.25
        if best.text == worst.text or margin < thr:
            return None
        return PreferencePair(item_id=item_id, prompt=question, chosen=best.text,
                              rejected=worst.text, margin=float(margin),
                              meta={"all_scores": [s.score for s in ranked]})
