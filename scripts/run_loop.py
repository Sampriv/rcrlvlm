#!/usr/bin/env python3
"""Entry point: run the recursive VLM self-improvement loop from a YAML config.

Usage:
  python scripts/run_loop.py --config configs/tiny.yaml
  python scripts/run_loop.py --config configs/tiny.yaml --override ablate_hpo=true wandb.mode=offline
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rcrlvlm.config import Config  # noqa: E402
from rcrlvlm.loop import RecursiveVLMTrainer  # noqa: E402


def _coerce(v: str):
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def _apply_override(d: dict, dotted: str, value):
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[],
                    help="dotted.key=value pairs, e.g. dpo.beta=0.2 ablate_hpo=true")
    args = ap.parse_args()

    import yaml
    with open(args.config) as f:
        raw = yaml.safe_load(f) or {}
    for ov in args.override:
        if "=" not in ov:
            continue
        key, val = ov.split("=", 1)
        _apply_override(raw, key, _coerce(val))

    cfg = Config.from_dict(raw)
    print(f"[run_loop] experiment={cfg.experiment} output={cfg.output_dir}")
    trainer = RecursiveVLMTrainer(cfg)
    summary = trainer.run()
    print("[run_loop] DONE:", summary)


if __name__ == "__main__":
    main()
