# Redwood Intent Classification

This repository contains a lightweight scaffold for a syntax-aware intent classification project.

The project is structured for local editing in VS Code and remote execution in Lightning AI, where the dataset, caches, and checkpoints can live in the browser workspace or attached storage.

## What is included

- Transformer-based intent classifier
- Dependency parsing utilities
- A simple graph message-passing layer over dependency edges
- OOS scoring and discovery helpers
- Baseline TF-IDF + logistic regression code path

## Suggested workflow

1. Edit code locally in VS Code.
2. Push to GitHub.
3. Open the repo in Lightning AI.
4. Download Redwood there and cache parsed dependencies once.
5. Train and evaluate on the remote GPU session.

## Expected dataset format

The loader is flexible, but the simplest case is a JSON list of records with fields like:

- `text` or `utterance` or `query`
- `label` or `intent`

OOS data should stay separate from the in-scope intent training set.

## Quick start

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare Redwood locally in the Lightning workspace:

```bash
python -m src.prepare_data --data-dir data
```

This downloads the upstream Redwood files, creates `data/redwood_val.json` from the training split, and creates `data/oos.json` as a local alias of `data/oos_clinc.json`.

Prepare CLINC150 for the broader benchmark comparison:

```bash
python -m src.prepare_data --dataset clinc150 --data-dir data
```

This writes `data/clinc150_train.json`, `data/clinc150_val.json`, `data/clinc150_test.json`, and `data/clinc150_oos.json`. The in-scope split files exclude the `oos` label so the main classifier trains on intent-only classes, with OOS evaluated separately.

Download a spaCy model once in Lightning AI:

```bash
python -m spacy download en_core_web_sm
```

Train the main model:

```bash
python -m src.train --train-path data/redwood_train.json --val-path data/redwood_val.json --test-path data/redwood_test.json
```

Run evaluation with rejection scoring:

```bash
python -m src.eval --checkpoint checkpoints/best_model.pt --test-path data/redwood_test.json --oos-path data/oos.json
```

## Lightning AI background training

If you are connected to Lightning AI over SSH and want the job to keep running in the background on a T4 GPU, start it with output redirected to a log file:

```bash
mkdir -p logs checkpoints cache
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
	> logs/train.log 2>&1 &
```

Monitor progress with:

```bash
tail -f logs/train.log
```

Or run the bundled launcher:

```bash
bash scripts/lightning_train.sh
```

Each successful run now saves a timestamped checkpoint under `checkpoints/<run_id>/best_model.pt` and also updates `checkpoints/best_model.pt` for convenience.

If you want the OOS discovery pass after training:

```bash
python -m src.oos_discovery --checkpoint checkpoints/best_model.pt --oos-path data/oos.json
```

## Syntax vs baseline analysis

After you have a transformer-only checkpoint and a syntax-aware checkpoint for the same dataset, run the analysis script to produce:

- length bucket accuracy comparisons
- multi-clause vs single-clause comparisons
- dependency-depth bucket comparisons
- per-intent F1 deltas
- qualitative examples where syntax helps or hurts

Example:

```bash
bash scripts/run_analysis.sh \
	checkpoints/transformer_only_run/best_model.pt \
	checkpoints/syntax_run/best_model.pt \
	data/redwood_test.json \
	cache \
	reports/redwood_analysis
```

Artifacts are written to the output directory (for example `reports/redwood_analysis/summary.json`).
