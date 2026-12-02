#!/usr/bin/env python3
"""Collate an experiment's JSONL logs into a paper-ready Markdown report.

Usage: python scripts/report.py outputs/rcrlvlm-tiny
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load_jsonl(p: Path):
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def fmt(x, nd=4):
    if isinstance(x, (int, float)):
        return f"{x:.{nd}f}"
    return str(x)


def main():
    exp = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/rcrlvlm-tiny")
    rounds = load_jsonl(exp / "experiment_log.jsonl")
    hpo = load_jsonl(exp / "hpo_history.jsonl")
    summary = {}
    if (exp / "summary.json").exists():
        summary = json.loads((exp / "summary.json").read_text())

    lines = [f"# Report: {exp.name}", ""]
    if summary:
        lines += ["## Summary", "",
                  f"- Rounds run: {summary.get('rounds_run')}",
                  f"- Baseline judge_score: {fmt(summary.get('baseline_judge_score'))}",
                  f"- Final judge_score: {fmt(summary.get('final_judge_score'))}",
                  f"- Improvement: {fmt(summary.get('improvement'))}",
                  f"- judge_score trajectory: {summary.get('judge_score_history')}", ""]

    cols = ["round_idx", "n_pairs", "dpo/loss", "dpo/reward_margin",
            "dpo/reward_accuracy", "judge/consistency_rate", "judge/grounding_rate",
            "eval/judge_score", "eval/win_rate_vs_base", "eval/chosen_logprob",
            "hpo/learning_rate", "hpo/beta", "time_sec"]
    lines += ["## Per-round metrics", "", "| " + " | ".join(c.split("/")[-1] for c in cols) + " |",
              "|" + "---|" * len(cols)]
    for r in rounds:
        lines.append("| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |")
    lines.append("")

    if hpo:
        lines += ["## HPO agent decisions", ""]
        for h in hpo:
            lines.append(f"- **round {h.get('round')}** [{h.get('backend')}]: "
                         f"lr={fmt(h.get('learning_rate'),6)} beta={fmt(h.get('beta'),3)} "
                         f"ncand={h.get('num_candidates')} — {h.get('reasoning')}")
        lines.append("")

    out = exp / "report.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\n[report] wrote {out}")


if __name__ == "__main__":
    main()
