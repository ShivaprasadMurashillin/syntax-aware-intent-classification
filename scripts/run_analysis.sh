#!/usr/bin/env bash
set -euo pipefail

BASELINE_CHECKPOINT=${1:-}
SYNTAX_CHECKPOINT=${2:-}
TEST_PATH=${3:-}
CACHE_DIR=${4:-cache}
OUTPUT_DIR=${5:-reports/analysis}

if [[ -z "$BASELINE_CHECKPOINT" || -z "$SYNTAX_CHECKPOINT" || -z "$TEST_PATH" ]]; then
  echo "Usage: scripts/run_analysis.sh <baseline_checkpoint> <syntax_checkpoint> <test_path> [cache_dir] [output_dir]"
  exit 1
fi

python -m src.analysis \
  --baseline-checkpoint "$BASELINE_CHECKPOINT" \
  --syntax-checkpoint "$SYNTAX_CHECKPOINT" \
  --test-path "$TEST_PATH" \
  --cache-dir "$CACHE_DIR" \
  --output-dir "$OUTPUT_DIR"
