#!/usr/bin/env python3
"""Repeatability check (paper Section 6, RQ4).

The deterministic spine of the loop must be reproducible under a fixed seed.
Generation in the self-reward path uses sampling, so we verify the parts that
*should* be bit-stable: (1) greedy student generation and (2) the calibrated
judge's score for a fixed (image, prompt, answer). Two independent loads of the
model with the same seed must produce identical outputs.

Usage: python scripts/check_repeatable.py
Exit code 0 == reproducible.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rcrlvlm.config import Config  # noqa: E402
from rcrlvlm.data import load_pool  # noqa: E402
from rcrlvlm.judge import CalibratedJudge  # noqa: E402
from rcrlvlm.models import load_vlm  # noqa: E402
from rcrlvlm.utils import set_seed  # noqa: E402


def one_pass(cfg: Config, item):
    set_seed(cfg.seed)
    student = load_vlm(cfg.model.student_id, cfg.model, name="student", trainable=False)
    judge = CalibratedJudge(student, cfg.judge)
    ans = student.generate(item.image, item.prompt, temperature=0.0)  # greedy => deterministic
    score = judge.score_candidate(item.image, item.prompt, "A red apple on a table.")
    del student
    return ans, score


def main():
    cfg = Config.load("configs/tiny.yaml")
    cfg.data.pool_size = 2
    cfg.data.eval_size = 1
    train_pool, _ = load_pool(cfg.data)
    item = train_pool[0]

    a1, s1 = one_pass(cfg, item)
    a2, s2 = one_pass(cfg, item)

    print("greedy answer pass 1:", a1[:80])
    print("greedy answer pass 2:", a2[:80])
    print(f"fixed judge score: {s1:.4f} vs {s2:.4f}")
    ok = (a1 == a2) and (abs(s1 - s2) < 1e-6)
    print("REPEATABLE" if ok else "NOT REPEATABLE")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
