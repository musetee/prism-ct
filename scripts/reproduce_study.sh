#!/usr/bin/env bash
# Check the released lesion study on a CPU.
#   values      reported values against the released result files (seconds)
#   statistics  every statistic recomputed from the observer scores, compared by SHA-256 (about 2 minutes)
#   scan        one noiseless scan from phantom to background error, compared with the GPU result (about 4 minutes)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STUDY="$REPO_ROOT/studies/lesion_detectability"
PYTHON_BIN="${PYTHON:-python3}"
export PYTHONPATH="$STUDY/src${PYTHONPATH:+:$PYTHONPATH}"

values() { "$PYTHON_BIN" -m observer_stats.check_reported_values; }

statistics() {
  local out="${1:-$REPO_ROOT/outputs/study_statistics}"
  "$PYTHON_BIN" -m observer_stats.reproduce --scores "$STUDY"/results/scores/scores_eval_*.csv \
    --mechanism-json "$STUDY/results/mechanism_summary.json" --expected-draws 32 --no-figures \
    --out "$out" --verify-against "$STUDY/results"
}

scan() { "$PYTHON_BIN" -m forward_recon.end_to_end_check "$@"; }

case "${1:-}" in
  values) values ;;
  statistics) shift; statistics "$@" ;;
  scan) shift; scan "$@" ;;
  *) sed -n '2,5p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
