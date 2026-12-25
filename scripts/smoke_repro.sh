#!/usr/bin/env bash
# CPU check of the repository. The default takes one to two minutes.
# --full runs every CPU test and all study checks, which takes about 30 minutes.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHON="${PYTHON:-python3}"
export PYTHONPATH="src:src/external/katnet:studies/lesion_detectability/src:.${PYTHONPATH:+:$PYTHONPATH}"

echo "=== [1/4] Tracked files ==="
"$PYTHON" scripts/check_hygiene.py

echo "=== [2/4] Command-line entry points ==="
for script in src/scripts/run_head_ct_benchmark.py src/scripts/run_prism_supplements.py scripts/verify_against_rtk.py \
              scripts/plot_study_figures.py scripts/generate_data_figures.py; do
  "$PYTHON" "$script" --help >/dev/null
  echo "$script OK"
done
for module in observer_stats.reproduce forward_recon.pipeline forward_recon.queue_runner forward_recon.end_to_end_check; do
  "$PYTHON" -m "$module" --help >/dev/null
  echo "$module OK"
done

echo "=== [3/4] Reported values ==="
bash scripts/reproduce_study.sh values

echo "=== [4/4] Tests ==="
if [[ "${1:-}" == "--full" ]]; then
  "$PYTHON" -m pytest
  bash scripts/reproduce_study.sh statistics
  bash scripts/reproduce_study.sh scan
else
  "$PYTHON" -m pytest tests/test_no_copy_of_katnet_ct.py tests/test_prism_supplements.py tests/test_unified_benchmark.py \
    tests/test_forbild_head_3d.py tests/test_voxel_spacing.py studies/lesion_detectability/tests/test_reported_values.py
fi
echo "=== PRISM-CT CPU check passed ==="
