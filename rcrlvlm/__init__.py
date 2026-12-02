"""rcrlvlm: Recursive self-improving Vision-Language Models.

A closed-loop framework where a VLM acts as both student and judge:
it curates its own preference data, trains via DPO, improves its judge,
and an HPO agent adapts the training configuration each round.

Implements the six components from vlm_recursive_learning.md:
  1. (multimodal) RLAIF                          -> judge.py / preference.py
  2. Self-rewarding DPO loop                      -> dpo_step.py
  3. Calibrated self-rewarding VLM judge          -> judge.py
  4. VLM-as-a-judge failure-mode mitigations      -> judge.py
  5. LLM/VLM agent for hyperparameter optimization-> hpo_agent.py
  6. Self-improving VLM judge                     -> judge_improve.py
The recursive outer loop tying them together lives in loop.py.
"""

__version__ = "0.1.0"
