#!/usr/bin/env python3
"""POPE hallucination-benchmark evaluation harness.

POPE (Li et al., 2023) probes object-hallucination by asking binary
"Is there a <object> in the image?" questions. We report accuracy, precision,
recall, F1 (treating "yes" as the positive class) and the yes-ratio — the
fraction of predicted "yes" answers, which exposes a model's yes-bias.

Usage:
  # Base SmolVLM checkpoint
  python scripts/eval_pope.py --config configs/small.yaml --limit 200

  # A trained LoRA adapter on top of the base model
  python scripts/eval_pope.py --config configs/small.yaml \
      --adapter outputs/rcrlvlm-small-long/round_1/student --limit 200

  # Build/inspect prompts for 3 examples WITHOUT loading the VLM
  python scripts/eval_pope.py --config configs/small.yaml --dry-run

The script never loads the model under --dry-run, so it is safe to inspect
prompts while a training job holds the GPU/MPS.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rcrlvlm.config import Config  # noqa: E402
from rcrlvlm.utils import get_logger, write_json  # noqa: E402

log = get_logger("eval_pope")

POPE_DATASET_ID = "lmms-lab/POPE"
# Instruction appended to every question to coax a clean yes/no token.
INSTRUCTION = "Answer the question using a single word: yes or no."


# ---- prompt + parsing --------------------------------------------------------
def build_prompt(question: str) -> str:
    """Text half of the VLM prompt (the image is supplied separately).

    Matches the VLM wrapper's chat format: build_inputs(image, text) wraps this
    text with an image placeholder via the processor's chat template.
    """
    question = (question or "").strip()
    return f"{question}\n{INSTRUCTION}"


def parse_yes_no(text: str) -> str | None:
    """Extract the first yes/no token from a free-form generation.

    Case-insensitive and robust to punctuation / leading words. Returns
    "yes", "no", or None if neither token is found.
    """
    if not text:
        return None
    low = text.lower()
    # Find earliest standalone occurrence of "yes" or "no".
    best: tuple[int, str] | None = None
    for token in ("yes", "no"):
        idx = 0
        while True:
            pos = low.find(token, idx)
            if pos == -1:
                break
            before = low[pos - 1] if pos > 0 else " "
            after = low[pos + len(token)] if pos + len(token) < len(low) else " "
            if not before.isalpha() and not after.isalpha():
                if best is None or pos < best[0]:
                    best = (pos, token)
                break
            idx = pos + 1
    return best[1] if best else None


# ---- dataset -----------------------------------------------------------------
def load_pope_rows(split: str, limit: int):
    """Stream POPE rows for one category (`split`), yielding up to `limit`.

    lmms-lab/POPE exposes a single "test" split; the adversarial/popular/random
    distinction lives in the per-row `category` field, so we filter on it.
    """
    from datasets import load_dataset

    ds = load_dataset(POPE_DATASET_ID, split="test", streaming=True)
    want = split.strip().lower()
    n = 0
    for row in ds:
        cat = str(row.get("category", "")).strip().lower()
        if want and want != "all" and cat != want:
            continue
        yield row
        n += 1
        if limit and n >= limit:
            break


# ---- metrics -----------------------------------------------------------------
def compute_metrics(preds: list[str], golds: list[str]) -> dict:
    """Binary metrics with "yes" as the positive class."""
    tp = fp = tn = fn = 0
    for p, g in zip(preds, golds):
        pos_p, pos_g = (p == "yes"), (g == "yes")
        if pos_p and pos_g:
            tp += 1
        elif pos_p and not pos_g:
            fp += 1
        elif not pos_p and not pos_g:
            tn += 1
        else:
            fn += 1
    n = len(preds)
    acc = (tp + tn) / n if n else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    yes_ratio = (tp + fp) / n if n else 0.0
    return {
        "n": n,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "yes_ratio": yes_ratio,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def print_table(overall: dict, per_cat: dict) -> None:
    cols = ["n", "accuracy", "precision", "recall", "f1", "yes_ratio"]
    header = f"{'category':<14}" + "".join(f"{c:>11}" for c in cols)
    log.info(header)
    log.info("-" * len(header))

    def fmt_row(name: str, m: dict) -> str:
        cells = []
        for c in cols:
            v = m.get(c, 0)
            cells.append(f"{v:>11d}" if c == "n" else f"{v:>11.4f}")
        return f"{name:<14}" + "".join(cells)

    for name in sorted(per_cat):
        log.info(fmt_row(name, per_cat[name]))
    log.info("-" * len(header))
    log.info(fmt_row("OVERALL", overall))


# ---- main --------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="POPE hallucination eval harness")
    ap.add_argument("--config", required=True,
                    help="YAML config for model id / dtype / device / image settings")
    ap.add_argument("--adapter", default=None,
                    help="Optional LoRA adapter dir to load on top of the base model "
                         "(e.g. outputs/rcrlvlm-small-long/round_1/student)")
    ap.add_argument("--split", default="adversarial",
                    help="POPE category: adversarial|popular|random|all")
    ap.add_argument("--limit", type=int, default=200,
                    help="Max examples to evaluate (keeps it laptop-light)")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--out", default=None,
                    help="Output JSON path (default outputs/eval/pope_<tag>.json)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Build + print prompts for 3 examples WITHOUT loading the VLM")
    args = ap.parse_args()

    cfg = Config.load(args.config)

    tag = cfg.experiment
    if args.adapter:
        tag += "__" + Path(args.adapter).parent.name + "_" + Path(args.adapter).name
    tag += f"__{args.split}"
    out_path = Path(args.out) if args.out else Path(f"outputs/eval/pope_{tag}.json")

    # ---- dry run: prompts only, no model ------------------------------------
    if args.dry_run:
        log.info("DRY RUN — building prompts for 3 examples (model NOT loaded)")
        log.info("dataset=%s split=%s", POPE_DATASET_ID, args.split)
        for i, row in enumerate(itertools.islice(load_pope_rows(args.split, 3), 3)):
            img = row.get("image")
            img_desc = (f"PIL.Image size={getattr(img, 'size', '?')} "
                        f"mode={getattr(img, 'mode', '?')}")
            text = build_prompt(row.get("question", ""))
            log.info("---- example %d ----", i)
            log.info("category=%s gold=%s image=%s",
                     row.get("category"), row.get("answer"), img_desc)
            log.info("prompt text:\n%s", text)
        log.info("DRY RUN complete — no model weights were loaded.")
        return

    # ---- real eval: load model ----------------------------------------------
    from rcrlvlm.models import load_vlm  # imported late so --dry-run never touches torch model loads

    vlm = load_vlm(cfg.model.student_id, cfg.model, name="student", trainable=False)
    if args.adapter:
        from peft import PeftModel
        log.info("Loading LoRA adapter from %s", args.adapter)
        vlm.model = PeftModel.from_pretrained(vlm.model, args.adapter)
        vlm.model.eval()

    preds: list[str] = []
    golds: list[str] = []
    cats: list[str] = []
    n_skipped = 0
    n_unparsed = 0

    for i, row in enumerate(load_pope_rows(args.split, args.limit)):
        try:
            image = row["image"]
            question = row["question"]
            gold = str(row["answer"]).strip().lower()
            category = str(row.get("category", args.split))
            if image is None or not question or gold not in ("yes", "no"):
                raise ValueError("missing/invalid field")
        except Exception as e:  # malformed row -> skip + count
            n_skipped += 1
            log.warning("skip row %d: %s", i, e)
            continue

        text = build_prompt(question)
        raw = vlm.generate(image, text, temperature=0.0,
                           max_new_tokens=args.max_new_tokens)
        pred = parse_yes_no(raw)
        if pred is None:
            # Unparseable generation counts as the negative class so it still
            # penalizes recall rather than silently dropping the example.
            n_unparsed += 1
            pred = "no"

        preds.append(pred)
        golds.append(gold)
        cats.append(category)
        if (i + 1) % 25 == 0:
            log.info("processed %d examples (skipped=%d, unparsed=%d)",
                     len(preds), n_skipped, n_unparsed)

    overall = compute_metrics(preds, golds)
    per_cat: dict[str, dict] = {}
    for cat in sorted(set(cats)):
        idx = [j for j, c in enumerate(cats) if c == cat]
        per_cat[cat] = compute_metrics([preds[j] for j in idx],
                                       [golds[j] for j in idx])

    print_table(overall, per_cat)

    result = {
        "metadata": {
            "dataset": POPE_DATASET_ID,
            "config": args.config,
            "experiment": cfg.experiment,
            "model_id": cfg.model.student_id,
            "adapter": args.adapter,
            "split": args.split,
            "limit": args.limit,
            "max_new_tokens": args.max_new_tokens,
            "n_evaluated": len(preds),
            "n_skipped": n_skipped,
            "n_unparsed": n_unparsed,
        },
        "overall": overall,
        "per_category": per_cat,
    }
    write_json(out_path, result)
    log.info("wrote %s", out_path)


if __name__ == "__main__":
    main()
