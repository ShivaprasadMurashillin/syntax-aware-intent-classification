#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p data cache checkpoints logs

python -m pip install -r requirements.txt

if ! python - <<'PY' >/dev/null 2>&1
import spacy
spacy.load("en_core_web_sm")
PY
then
  python -m spacy download en_core_web_sm
fi

python -m src.prepare_data --data-dir data

LOG_FILE="logs/train_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="logs/train.pid"

nohup python -m src.train \
  --train-path data/redwood_train.json \
  --val-path data/redwood_val.json \
  --test-path data/redwood_test.json \
  --checkpoint-dir checkpoints \
  --cache-dir cache \
  --batch-size 16 \
  --epochs 5 \
  --learning-rate 1e-4 \
  --encoder-learning-rate 2e-5 \
  --use-amp \
  > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"
echo "Training started in the background."
echo "PID: $(cat "$PID_FILE")"
echo "Log: $LOG_FILE"
echo "Follow progress with: tail -f $LOG_FILE"