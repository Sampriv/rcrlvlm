"""Hyperparameter-optimization agent (Component 5 / AgentHPO).

Reads each round's metrics and proposes the next round's config. Two backends:
  * "rule"   — a transparent, deterministic controller (default; no API needed)
  * "claude" — an LLM agent (Anthropic API) that reasons over the experiment
               history and emits a JSON config patch; falls back to "rule".

The agent only adjusts a safe subset of knobs (lr, beta, num_candidates) within
configured bounds, and records its reasoning in the experiment history buffer.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .utils import get_logger

log = get_logger(__name__)


@dataclass
class RoundRecord:
    round_idx: int
    config: dict[str, Any]
    metrics: dict[str, float]
    reasoning: str = ""


@dataclass
class HPOProposal:
    learning_rate: float
    beta: float
    num_candidates: int
    reasoning: str
    backend: str = "rule"

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class HPOAgent:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.history: list[RoundRecord] = []
        self._best_anchor: float = float("-inf")   # best judge-independent chosen_logprob seen

    def record(self, rec: RoundRecord) -> None:
        self.history.append(rec)

    # ---- rule-based controller --------------------------------------------
    def _rule(self, m: dict[str, float]) -> HPOProposal:
        h = self.cfg.hpo
        d = self.cfg.dpo
        lr, beta = d.learning_rate, d.beta
        ncand = self.cfg.data.num_candidates
        notes = []

        margin = m.get("dpo/reward_margin", float("nan"))
        acc = m.get("dpo/reward_accuracy", float("nan"))
        loss = m.get("dpo/loss", float("nan"))
        consistency = m.get("judge/consistency_rate", float("nan"))
        anchor = m.get("eval/chosen_logprob", float("nan"))

        # 0) ANCHOR GUARD (anti-collapse). The judge-independent anchor is the only
        # signal the self-rewarding loop cannot game. If it regresses below its
        # best-so-far, the loop is over-optimizing the judge: back off beta and
        # stop escalating candidates, regardless of what the (gameable) reward
        # margin says. This branch deliberately pre-empts the margin->beta-raise.
        anchor_regressed = (
            h.anchor_guard and anchor == anchor
            and self._best_anchor > float("-inf")
            and anchor < self._best_anchor - h.anchor_tol
        )
        if anchor_regressed:
            beta = max(h.beta_min, beta * h.anchor_backoff)
            lr = max(h.lr_min, lr * 0.9)
            notes.append(
                f"ANCHOR GUARD: chosen_logprob {anchor:.3f} < best {self._best_anchor:.3f}"
                f"-{h.anchor_tol} (over-optimization) -> beta*{h.anchor_backoff}, lr*0.9, freeze ncand")
        # 1) KL/reward-margin collapse -> the model is over-separating: reduce lr & beta.
        elif margin == margin and margin > h.kl_collapse_threshold:
            lr *= 0.5
            beta = max(h.beta_min, beta * 0.7)
            notes.append(f"reward margin {margin:.1f} > {h.kl_collapse_threshold} (collapse risk) -> lr*0.5, beta*0.7")
        # 2) Under-separating (accuracy near chance) -> push harder.
        elif acc == acc and acc < 0.55:
            lr = min(h.lr_max, lr * 1.5)
            beta = min(h.beta_max, beta * 1.2)
            notes.append(f"reward acc {acc:.2f} < 0.55 (weak signal) -> lr*1.5, beta*1.2")
        # 3) Healthy band: nudge toward target margin.
        elif margin == margin:
            if margin < h.target_reward_margin:
                beta = min(h.beta_max, beta * 1.1)
                notes.append(f"margin {margin:.2f} < target {h.target_reward_margin} -> beta*1.1")
            else:
                notes.append(f"margin {margin:.2f} near target -> hold")

        # 4) If the judge is becoming inconsistent, gather more candidates for cleaner
        # pairs -- but NOT while the anchor is regressing (more self-labelled pairs
        # would only deepen the over-optimization the guard is trying to arrest).
        if consistency == consistency and consistency < 0.5 and not anchor_regressed:
            ncand = min(6, ncand + 1)
            notes.append(f"judge consistency {consistency:.2f} low -> num_candidates+1")

        # Track the best judge-independent anchor seen so far (for the guard above).
        if anchor == anchor:
            self._best_anchor = max(self._best_anchor, anchor)

        # 5) Diverging loss -> back off lr.
        if loss == loss and loss > 2.0:
            lr *= 0.7
            notes.append(f"loss {loss:.2f} high -> lr*0.7")

        lr = float(min(h.lr_max, max(h.lr_min, lr)))
        beta = float(min(h.beta_max, max(h.beta_min, beta)))
        reasoning = "; ".join(notes) or "metrics nominal -> hold config"
        return HPOProposal(learning_rate=lr, beta=beta, num_candidates=int(ncand),
                           reasoning=reasoning, backend="rule")

    # ---- optional Claude backend ------------------------------------------
    def _claude(self, m: dict[str, float]) -> HPOProposal | None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return None
        try:
            import anthropic
        except Exception:
            return None
        h = self.cfg.hpo
        hist = [{"round": r.round_idx, "config": r.config, "metrics": r.metrics}
                for r in self.history[-5:]]
        sys = (
            "You are an HPO agent for DPO fine-tuning of a vision-language model. "
            "Given the experiment history, propose the next learning_rate, beta, and "
            "num_candidates. Respect bounds lr in [{lmin:.0e},{lmax:.0e}], beta in "
            "[{bmin},{bmax}], num_candidates in [2,6]. Reason about reward margin "
            "(avoid collapse), accuracy (avoid chance), and loss. Respond with ONLY a "
            "JSON object: {{\"learning_rate\":float,\"beta\":float,"
            "\"num_candidates\":int,\"reasoning\":str}}."
        ).format(lmin=h.lr_min, lmax=h.lr_max, bmin=h.beta_min, bmax=h.beta_max)
        try:
            client = anthropic.Anthropic()
            msg = client.messages.create(
                model=os.environ.get("RCRLVLM_HPO_MODEL", "claude-sonnet-4-5"),
                max_tokens=400,
                system=sys,
                messages=[{"role": "user", "content": json.dumps(
                    {"history": hist, "latest_metrics": m,
                     "current": {"learning_rate": self.cfg.dpo.learning_rate,
                                 "beta": self.cfg.dpo.beta,
                                 "num_candidates": self.cfg.data.num_candidates}})}],
            )
            text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            start, end = text.find("{"), text.rfind("}")
            obj = json.loads(text[start:end + 1])
            lr = float(min(h.lr_max, max(h.lr_min, obj["learning_rate"])))
            beta = float(min(h.beta_max, max(h.beta_min, obj["beta"])))
            ncand = int(min(6, max(2, obj.get("num_candidates", self.cfg.data.num_candidates))))
            return HPOProposal(lr, beta, ncand, obj.get("reasoning", "")[:500], backend="claude")
        except Exception as e:
            log.warning("claude HPO backend failed (%s); using rule backend", e)
            return None

    def propose(self, metrics: dict[str, float]) -> HPOProposal:
        if not self.cfg.hpo.enabled or self.cfg.ablate_hpo:
            return HPOProposal(self.cfg.dpo.learning_rate, self.cfg.dpo.beta,
                               self.cfg.data.num_candidates,
                               "HPO disabled (ablation) -> hold config", backend="none")
        if self.cfg.hpo.backend == "claude":
            p = self._claude(metrics)
            if p is not None:
                return p
        return self._rule(metrics)

    def apply(self, proposal: HPOProposal) -> None:
        self.cfg.dpo.learning_rate = proposal.learning_rate
        self.cfg.dpo.beta = proposal.beta
        self.cfg.data.num_candidates = proposal.num_candidates
        log.info("HPO[%s]: lr=%.2e beta=%.3f ncand=%d | %s", proposal.backend,
                 proposal.learning_rate, proposal.beta, proposal.num_candidates,
                 proposal.reasoning)
