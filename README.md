# Syntax-Aware Intent Classification

This repository contains a PyTorch and Hugging Face Transformers-based implementation of a **Syntax-Aware Intent Classification** model. The architecture fuses semantic embeddings from a pre-trained Transformer (e.g., RoBERTa) with syntactic structure derived from dependency parsing using a Graph Convolutional Network (GCN).

It is designed to handle both **In-Scope Intent Classification** and **Out-of-Scope (OOS) Detection/Rejection** on datasets like Redwood and CLINC150.

---

## 🌟 Key Features

*   **Dual Encoder Architecture:**
    *   **Semantic Encoder:** Pre-trained Transformer (`roberta-base` by default) to capture sentence-level and token-level semantic meanings.
    *   **Syntactic Encoder:** A custom multi-layer Graph Convolutional Network (GCN) built over dependency trees parsed by spaCy.
*   **Late Fusion Representation:** Combines semantic (`[CLS]`) embeddings with pooled syntactic node embeddings for the final classification head.
*   **Out-of-Scope (OOS) Rejection:** Built-in support for threshold-based rejection and OOS discovery.
*   **TF-IDF Baseline:** A lightweight TF-IDF + Logistic Regression benchmark for comparison.
*   **Evaluation and Analysis Tools:** Scripts to evaluate and compare length-bucket accuracy, dependency depth, and clause counts.

---

## 📁 Project Structure

```text
Intent_Classification/
├── configs/            # YAML model and training configuration files
├── docs/               # Project design documentation and architecture diagrams
├── figures/            # Visualizations of dependency graphs and pipeline
├── presentation/       # Interactive streamlit demo apps and UI scripts
├── reports/            # Analysis results, metrics, and baseline details
├── scripts/            # Bash helper scripts for training and analysis
├── src/                # Core Python module
│   ├── data_utils.py   # Dataset loading, label mapping, and batch collating
│   ├── parse_utils.py  # Dependency parsing and edge extraction via spaCy
│   ├── model.py        # GCN layer and late-fusion model definitions
│   ├── train.py        # Model training loop with AMP (mixed precision) support
│   ├── eval.py         # OOS evaluation and classification scoring
│   ├── baselines.py    # Baseline TF-IDF + Logistic Regression
│   └── oos_discovery.py# Reject clustering and OOS discovery utils
└── requirements.txt    # Project dependencies
```

---

## 🚀 Getting Started

### 1. Installation
Clone the repository, set up a virtual environment (optional), and install the dependencies:

```bash
pip install -r requirements.txt
```

Download the English spaCy language model for dependency parsing:
```bash
python -m spacy download en_core_web_sm
```

### 2. Prepare the Datasets
Run the data preparation script to download, preprocess, and split the datasets (Redwood and CLINC150):

```bash
# Prepare Redwood dataset
python -m src.prepare_data --data-dir data

# Prepare CLINC150 dataset
python -m src.prepare_data --dataset clinc150 --data-dir data
```
This will download the raw files, parse dependencies, split the training sets, and output files to the `data/` directory.

### 3. Model Training
To train the model on your dataset using mixed precision (`AMP`), run:

```bash
python -m src.train \
  --train-path data/redwood_train.json \
  --val-path data/redwood_val.json \
  --test-path data/redwood_test.json \
  --checkpoint-dir checkpoints \
  --cache-dir cache \
  --batch-size 16 \
  --epochs 5 \
  --learning-rate 1e-4 \
  --encoder-learning-rate 2e-5 \
  --use-amp
```

Alternatively, you can run training in the background on any Unix-based machine or cloud VM using the helper script:
```bash
bash scripts/lightning_train.sh
```

### 4. Evaluation & Rejection Scoring
Evaluate the trained model's performance on in-scope intent classification and out-of-scope rejection:

```bash
python -m src.eval \
  --checkpoint checkpoints/best_model.pt \
  --test-path data/redwood_test.json \
  --oos-path data/oos.json \
  --threshold 0.7
```

### 5. Syntax vs. Baseline Analysis
Once you have trained both a baseline (transformer-only) model and your syntax-aware model, you can run the qualitative analysis script to compare:
*   F1-score deltas per intent
*   Performance on long vs. short queries
*   Performance on single-clause vs. multi-clause sentences

```bash
bash scripts/run_analysis.sh \
  checkpoints/baseline_run/best_model.pt \
  checkpoints/syntax_run/best_model.pt \
  data/redwood_test.json \
  cache \
  reports/redwood_analysis
```

---

## 📊 Model Architecture

The model processes sentences in a late-fusion style:
1. **Tokenize:** The sentence is tokenized for both the Transformer and spaCy.
2. **Semantic Encoding:** Transformer encodes token representations, extracting the sentence-level representation via the `[CLS]` token.
3. **Syntax Graph:** Words are aligned to syntactic nodes. spaCy extracts the dependency tree (edges).
4. **Syntactic Encoding:** A custom Graph Convolutional Network (GCN) performs message passing over dependency edges to build syntax embeddings.
5. **Late Fusion:** The semantic `[CLS]` embedding and the averaged syntax-node embeddings are concatenated.
6. **Classification:** A linear head maps the fused representation to intent classes.
