#!/usr/bin/env python3
"""Fast component smoke test — validates each piece before the full loop.

Runs on the smallest possible footprint so bugs surface in seconds/minutes
rather than after a long training run.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rcrlvlm.config import Config  # noqa: E402
from rcrlvlm.data import load_pool  # noqa: E402
from rcrlvlm.judge import CalibratedJudge  # noqa: E402
from rcrlvlm.models import load_vlm  # noqa: E402
from rcrlvlm.preference import build_preference_dataset  # noqa: E402


def main():
    cfg = Config.load("configs/tiny.yaml")
    cfg.data.pool_size = 4
    cfg.data.eval_size = 2
    cfg.judge.max_pairs_per_round = 2
    cfg.data.num_candidates = 2

    t = time.time()
    print("[1] loading data pool ...")
    train_pool, eval_pool = load_pool(cfg.data)
    print(f"    pool: {len(train_pool)} train / {len(eval_pool)} eval  ({time.time()-t:.1f}s)")

    print("[2] loading student VLM ...")
    student = load_vlm(cfg.model.student_id, cfg.model, name="student", trainable=True)
    student.set_trainable_lora(cfg.model)
    trainable = sum(p.numel() for p in student.model.parameters() if p.requires_grad)
    print(f"    trainable params: {trainable/1e6:.2f}M")

    print("[3] testing generation ...")
    it = train_pool[0]
    g = student.generate(it.image, it.prompt, temperature=0.0)
    print(f"    Q: {it.prompt[:60]}")
    print(f"    A: {g[:100]}")

    print("[4] testing calibrated judge scoring ...")
    judge = CalibratedJudge(student, cfg.judge)
    s = judge.score_candidate(it.image, it.prompt, g)
    print(f"    judge score: {s:.3f}")

    print("[5] building preference pairs (self-reward) ...")
    train_ds, pairs = build_preference_dataset(cfg, train_pool, student, judge)
    print(f"    pairs: {len(pairs)}; dataset rows: {0 if train_ds is None else len(train_ds)}")
    if pairs:
        p = pairs[0]
        print(f"    chosen:   {p.chosen[:70]}")
        print(f"    rejected: {p.rejected[:70]}")
        print(f"    margin:   {p.margin:.3f}")

    print(f"[OK] smoke test passed in {time.time()-t:.1f}s")


if __name__ == "__main__":
    main()
