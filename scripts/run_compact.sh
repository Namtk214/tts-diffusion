#!/usr/bin/env bash
# Compact run (~3.7k images E0-E3; +1.7k if E4 included): so sánh MARTINI gốc
# (B0, B1, B3, B4 linear, B5 MLP) vs O1 (prompt gate) trên 1x GPU 48GB.
#
#   bash scripts/run_compact.sh                 # chạy E0-E3 + report (không gồm E4)
#   STEPS="11 12" bash scripts/run_compact.sh   # chạy thêm E4 (tilt/KL/ESS) nếu muốn
#   STEPS="05 06" bash scripts/run_compact.sh   # chạy lẻ từng bước
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CFG="--override configs/compact.yaml ${EXTRA_ARGS:-}"
FMRG_DIR="${FMRG_ROOT:-$ROOT/third_party/fmrg}"
STEPS="${STEPS:-00 01 02 07a 03 04 05 06 07b 08 09 10 12}"

run() { echo -e "\n=== $* ==="; "$@"; }
for s in $STEPS; do
  case "$s" in
    00) run python scripts/00_prepare_prompts.py $CFG \
          --sources "$FMRG_DIR/data/geneval_prompts/evaluation_metadata.jsonl" "$FMRG_DIR/data/artistic_prompts.txt" \
          --hf parti drawbench ;;
    01) run python scripts/01_generate_pool.py $CFG --split all ;;
    02) run python scripts/02_cache_and_embed.py $CFG ;;
    07a) run python scripts/07_sanity.py $CFG ;;                       # P0: kiểm tra trước khi tốn oracle
    03) for r in fit val eval; do run python scripts/03_score_oracle.py $CFG --role $r; done ;;
    04) run python scripts/04_build_feedback.py $CFG ;;
    05) run python scripts/05_train_mixers.py $CFG --regime both ;;
    06) run python scripts/06_eval_recovery.py $CFG ;;
    07b) run python scripts/07_sanity.py $CFG --methods B1 B4 B5 O1 ;;
    08) run python scripts/01_generate_pool.py $CFG --kind reference --split val --strength_val_prompts --n_seeds 32
        run python scripts/02_cache_and_embed.py $CFG --skip_embed
        run python scripts/08_select_strength.py $CFG ;;
    09) run python scripts/09_generate_guided.py $CFG ;;
    10) run python scripts/03_score_oracle.py $CFG --role guided
        run python scripts/10_eval_guided.py $CFG ;;
    11) run python scripts/01_generate_pool.py $CFG --kind reference --tilt_prompts --n_seeds 256
        run python scripts/02_cache_and_embed.py $CFG --skip_embed
        run python scripts/03_score_oracle.py $CFG --role reference --split test
        run python scripts/09_generate_guided.py $CFG --tilt_prompts --n_seeds 16
        run python scripts/03_score_oracle.py $CFG --role guided
        run python scripts/11_eval_tilt.py $CFG ;;
    12) run python scripts/12_report.py $CFG ;;
    *) echo "unknown step $s"; exit 1 ;;
  esac
done
