# Implementation Plan

## Goal

Build a syntax-aware intent classification system that combines a transformer encoder for semantics with dependency parsing for structure, then evaluates whether syntax helps beyond a strong text-only baseline.

The project now uses two main benchmarks:

- Redwood for the primary customer-intent setup.
- CLINC150 for the broader conversational/OOS benchmark.

## Core design

1. Train only on in-scope intents.
2. Use dependency parsing as an auxiliary structure signal.
3. Keep OOS separate from the main softmax labels.
4. Add a threshold-based reject path first.
5. Optionally cluster rejected queries into candidate new intents.

The default model path is late fusion:

1. tokenize the query
2. encode with a pretrained transformer
3. parse dependencies once and cache them
4. encode the dependency graph with a small GNN
5. fuse semantic and syntactic vectors
6. classify intent

## Recommended experiment order

1. TF-IDF + logistic regression baseline.
2. Transformer-only baseline.
3. Transformer + dependency graph model.
4. Transformer + graph + OOS rejection.
5. Transformer + graph + OOS clustering.

For fair comparisons, keep the dataset split, encoder, optimizer settings, epoch count, and random seed fixed across baseline and syntax-aware runs.

Recommended comparison table:

| Dataset | Transformer-only | Syntax-aware |
| --- | --- | --- |
| Redwood | reference | compare |
| CLINC150 | reference | compare |

## Lightning AI workflow

Use Lightning AI as the execution environment only:

- keep code in GitHub
- keep data, caches, and checkpoints in the cloud workspace
- parse dependencies once and cache them
- save only the best checkpoint
- use mixed precision on GPU

Each run should save:

- a timestamped checkpoint directory
- the best model checkpoint
- the label map
- the model config
- evaluation metrics
- the log file

## Metrics

- Main task: accuracy, macro-F1
- OOS task: AUROC, AUPR, rejection F1
- Discovery task: cluster purity, NMI, manual inspection

Also record:

- per-class F1
- confusion matrix
- hardest intents by accuracy
- rejection rate

For OOS, prefer a separate evaluation path instead of mixing OOS into the main intent softmax during training.

## Dataset audit

Before training a new dataset, verify:

- file format
- text field name
- label field name
- number of labels
- class imbalance
- duplicates
- average utterance length
- OOS contents
- malformed examples

For CLINC150, use the `clinc/clinc_oos` dataset with the `plus` config and keep the `oos` label out of the in-scope train/validation/test files.

## Ablations

The paper should include at least these ablations:

1. transformer only
2. transformer + dependency graph
3. transformer + dependency graph + fusion variant
4. transformer + dependency graph + OOS thresholding
5. transformer + dependency graph + OOS thresholding + discovery

## Error analysis

Inspect:

- ambiguous queries
- compositional queries
- long utterances
- multi-clause requests
- in-scope vs near-OOS confusion

The main paper claim should be conservative: syntax helps when queries have enough grammatical structure to exploit, but the transformer baseline may already solve simpler intent cases well.
