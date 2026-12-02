"""Held-out evaluation + convergence + drift anchors (Component 5/Convergence).

We track three complementary signals each round:
  * judge_score      — the judge's own mean approval of the student's answers
                       (the framework's convergence criterion: "the VLM's own
                       approval of its outputs").
  * win_rate_vs_base — fraction of eval prompts where the *current* student beats
                       the frozen round-0 baseline answer, as scored by the judge.
                       A within-loop anchor that detects self-flattery drift.
  * chosen_logprob   — student's average log-prob of the dataset's reference
                       "chosen" answer. A judge-independent ground-truth anchor;
                       if judge_score rises while this falls, the loop is reward
                       hacking rather than genuinely improving.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .data import PoolItem
from .judge import CalibratedJudge
from .models import VLM
from .utils import get_logger

log = get_logger(__name__)


@dataclass
class EvalMetrics:
    judge_score: float = float("nan")
    win_rate_vs_base: float = float("nan")
    chosen_logprob: float = float("nan")
    mean_len: float = float("nan")
    n: int = 0

    def to_dict(self) -> dict[str, float]:
        return {f"eval/{k}": v for k, v in self.__dict__.items()}


def evaluate(student: VLM, judge: CalibratedJudge, eval_pool: list[PoolItem],
             baseline_answers: dict[str, str] | None) -> tuple[EvalMetrics, dict[str, str]]:
    """Returns (metrics, current_answers). current_answers can seed the baseline at round 0."""
    judge_scores, wins, lp, lens = [], [], [], []
    current_answers: dict[str, str] = {}
    for it in eval_pool:
        ans = student.generate(it.image, it.prompt, temperature=0.0)
        current_answers[it.item_id] = ans
        lens.append(len(ans))
        judge_scores.append(judge.score_candidate(it.image, it.prompt, ans))
        if it.chosen:
            try:
                lp.append(student.score_text(it.image, it.prompt, it.chosen))
            except Exception as e:
                log.warning("logprob eval failed: %s", e)
        if baseline_answers and it.item_id in baseline_answers:
            base = baseline_answers[it.item_id]
            if base and base != ans:
                pair = judge.make_pair(it.item_id, it.image, it.prompt, [ans, base])
                if pair is not None:
                    wins.append(1.0 if pair.chosen == ans else 0.0)
                else:
                    wins.append(0.5)
            else:
                wins.append(0.5)

    m = EvalMetrics(n=len(eval_pool))
    if judge_scores:
        m.judge_score = sum(judge_scores) / len(judge_scores)
    if wins:
        m.win_rate_vs_base = sum(wins) / len(wins)
    if lp:
        m.chosen_logprob = sum(lp) / len(lp)
    if lens:
        m.mean_len = sum(lens) / len(lens)
    log.info("eval: judge_score=%.3f win_vs_base=%.3f chosen_lp=%.3f n=%d",
             m.judge_score, m.win_rate_vs_base, m.chosen_logprob, m.n)
    return m, current_answers


@dataclass
class ConvergenceState:
    epsilon: float
    patience: int
    history: list[float] = field(default_factory=list)
    below_count: int = 0

    def update(self, score: float) -> bool:
        """Return True if converged (stop)."""
        if self.history:
            delta = score - self.history[-1]
            if abs(delta) < self.epsilon:
                self.below_count += 1
            else:
                self.below_count = 0
        self.history.append(score)
        return self.below_count >= self.patience
