#!/usr/bin/env python3
"""Ablation harness for the paper's experiments section.

Runs the full loop under several configurations to isolate each component's
contribution (Section 6 of the paper structure):

  full            — all components on
  no_hpo          — freeze hyperparameters (ablate Component 5)
  no_judge_improve— static judge (ablate Component 6)
  no_calibration  — raw judge scores, no order-shuffle/normalize/grounding (ablate 3&4)
  external_pairs  — skip self-reward curation; use dataset pairs (isolates Component 1)

Each run writes to outputs/ablations/<name>/ and the harness collates the final
judge_score + improvement into a single results table (CSV + Markdown).
"""
from __future__ import annotations

import argparse
import copy
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml  # noqa: E402

from rcrlvlm.config import Config  # noqa: E402
from rcrlvlm.loop import RecursiveVLMTrainer  # noqa: E402

ABLATIONS = {
    "full": {},
    "no_hpo": {"ablate_hpo": True},
    "no_judge_improve": {"ablate_judge_improve": True},
    "no_calibration": {"ablate_calibration": True},
    "external_pairs": {"data": {"use_external_pairs": True}},
}


def deep_merge(base: dict, ov: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in ov.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tiny.yaml")
    ap.add_argument("--only", nargs="*", default=None, help="subset of ablation names")
    args = ap.parse_args()

    with open(args.config) as f:
        base_raw = yaml.safe_load(f) or {}

    names = args.only or list(ABLATIONS.keys())
    results = []
    for name in names:
        ov = ABLATIONS[name]
        raw = deep_merge(base_raw, ov)
        raw["experiment"] = f"{base_raw.get('experiment','rcrlvlm')}-{name}"
        raw["output_dir"] = f"outputs/ablations/{name}"
        raw.setdefault("wandb", {})["run_name"] = raw["experiment"]
        cfg = Config.from_dict(raw)
        print(f"\n===== ABLATION: {name} =====")
        t0 = time.time()
        try:
            summary = RecursiveVLMTrainer(cfg).run()
        except Exception as e:
            print(f"[ablation {name}] FAILED: {e}")
            summary = {"final_judge_score": None, "baseline_judge_score": None,
                       "improvement": None, "rounds_run": 0, "error": str(e)}
        # back-compat: older summaries used "improvement" for final-vs-baseline
        final_imp = summary.get("final_improvement", summary.get("improvement"))
        results.append({
            "ablation": name,
            "rounds_run": summary.get("rounds_run"),
            "baseline_judge_score": summary.get("baseline_judge_score"),
            "best_round": summary.get("best_round"),
            "best_judge_score": summary.get("best_judge_score"),
            "best_improvement": summary.get("best_improvement"),
            "final_judge_score": summary.get("final_judge_score"),
            "final_improvement": final_imp,
            "time_sec": round(time.time() - t0, 1),
        })

    out_dir = Path("outputs/ablations")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    md = ["| Ablation | Rounds | Baseline | Best (round) | Δ Best | Final | Δ Final | Time (s) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in results:
        def fmt(x):
            return f"{x:.3f}" if isinstance(x, float) else str(x)
        best_cell = f"{fmt(r['best_judge_score'])} (r{r['best_round']})"
        md.append(f"| {r['ablation']} | {r['rounds_run']} | {fmt(r['baseline_judge_score'])} "
                  f"| {best_cell} | {fmt(r['best_improvement'])} "
                  f"| {fmt(r['final_judge_score'])} | {fmt(r['final_improvement'])} | {r['time_sec']} |")
    md_text = "\n".join(md)
    (out_dir / "results.md").write_text(md_text + "\n")
    print("\n" + md_text)
    print(f"\n[ablations] wrote {csv_path} and {out_dir/'results.md'}")


if __name__ == "__main__":
    main()
