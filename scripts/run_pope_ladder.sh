#!/usr/bin/env bash
# Judge-INDEPENDENT POPE ladder. Runs scripts/eval_pope.py on each checkpoint in
# the self-improvement ladder, STRICTLY ONE AT A TIME (single MPS job constraint:
# two concurrent heavy jobs freeze the machine). Resumable: skips any rung whose
# output JSON already exists. The decisive contrast is vanilla round_1 (best-of-loop)
# vs vanilla round_11 (collapsed): if the judge-driven collapse is real and not a
# judge artifact, the collapsed checkpoint must hallucinate MORE on POPE (lower F1,
# higher yes-ratio) than the round-1 peak.
#
# Usage:  bash scripts/run_pope_ladder.sh [SPLIT] [LIMIT]
#   SPLIT  POPE category: adversarial (default) | popular | random | all
#   LIMIT  examples per rung (default 200)
set -euo pipefail
cd "$(dirname "$0")/.."

SPLIT="${1:-adversarial}"
LIMIT="${2:-200}"
CFG="configs/small.yaml"          # 500M base; matches both long runs' student_id
EVAL_DIR="outputs/eval"
mkdir -p "$EVAL_DIR"

# rung label -> adapter path ("" = frozen base model)
LADDER=(
  "base|"
  "vanilla_r1_best|outputs/rcrlvlm-small-long/round_1/student"
  "vanilla_r5_anchor_turns|outputs/rcrlvlm-small-long/round_5/student"
  "vanilla_r11_collapsed|outputs/rcrlvlm-small-long/round_11/student"
  "guarded_r1|outputs/rcrlvlm-small-guarded/round_1/student"
)
# The guarded best/final rung is appended at runtime once that run finishes
# (its round count isn't known until then); pass it as a 6th LADDER entry by
# editing this file, or run eval_pope.py directly for that one checkpoint.

echo "== POPE ladder | split=$SPLIT limit=$LIMIT =="
for entry in "${LADDER[@]}"; do
  label="${entry%%|*}"
  adapter="${entry#*|}"
  out="$EVAL_DIR/pope_${label}__${SPLIT}.json"
  if [[ -f "$out" ]]; then
    echo "-- SKIP $label (exists: $out)"
    continue
  fi
  if [[ -n "$adapter" && ! -d "$adapter" ]]; then
    echo "-- SKIP $label (adapter missing: $adapter)"
    continue
  fi
  echo "== RUN $label =="
  args=(--config "$CFG" --split "$SPLIT" --limit "$LIMIT" --out "$out")
  [[ -n "$adapter" ]] && args+=(--adapter "$adapter")
  python scripts/eval_pope.py "${args[@]}"
done

echo "== ladder complete; summarizing =="
python - "$EVAL_DIR" "$SPLIT" <<'PY'
import json, sys, glob, os
eval_dir, split = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(eval_dir, f"pope_*__{split}.json"))):
    d = json.load(open(f))
    o = d["overall"]; label = os.path.basename(f)[len("pope_"):-len(f"__{split}.json")]
    rows.append((label, o["n"], o["accuracy"], o["f1"], o["yes_ratio"]))
w = max((len(r[0]) for r in rows), default=8)
print(f"\n{'rung':<{w}} {'n':>5} {'acc':>8} {'f1':>8} {'yes_ratio':>10}")
for label, n, acc, f1, yr in rows:
    print(f"{label:<{w}} {n:>5d} {acc:>8.4f} {f1:>8.4f} {yr:>10.4f}")
PY
