# Intent Classification Demo

This folder contains interactive demo tools to showcase the intent classification model with dependency parsing.

## Quick Start

### Option 1: Interactive Streamlit Web App (Recommended)

**Installation:**
```bash
pip install streamlit
```

**Run:**
```bash
streamlit run presentation/app.py
```

This opens an interactive browser app where you can:
- Type or select example sentences
- View real-time dependency parse diagrams
- Get instant intent predictions + confidence scores
- See OOS (out-of-scope) detection

### Option 2: Command-Line Demo Script

**Run:**
```bash
python presentation/demo.py --checkpoint ../checkpoints/best_model.pt --texts "Book a flight" "What's the weather?"
```

**Options:**
- `--checkpoint` — path to model checkpoint (default: `../checkpoints/best_model.pt`)
- `--texts TEXT [TEXT ...]` — input sentences (default: 3 built-in examples)
- `--threshold FLOAT` — OOS confidence threshold (default: 0.7)
- `--popup` — attempt GUI popup for dependency diagrams (requires `cairosvg` + `Pillow`)
- `--no-popup` — open in browser or save to file instead

**Examples:**
```bash
# Interactive with default examples
python presentation/demo.py

# Custom sentences with no popup
python presentation/demo.py --texts "Book a flight from Boston to Seattle" --no-popup

# Adjust OOS threshold
python presentation/demo.py --threshold 0.5
```

## What You'll See

### 1. **Input & Dependency Parsing**
```
Input: Book a flight from Boston to Seattle
Tokens: ['Book', 'a', 'flight', 'from', 'Boston', 'to', 'Seattle']
Dependency edges: [(2, 1), (0, 2), (2, 3), (3, 4), (2, 5), (5, 6)]
```
The dependency diagram shows grammatical relationships that help the model understand complex queries.

### 2. **Model Prediction**
```
Prediction: book_flight (id=53, confidence=1.000)
```
The model outputs an intent label and confidence score. Labels map to human-readable actions (e.g., `book_flight`, `cancel_reservation`).

### 3. **OOS Detection**
```
Prediction: OOS — predicted intent: weather (id=120, confidence=0.501)
```
When confidence is below the threshold, the query is flagged as out-of-scope.

## Architecture

- **Encoder:** RoBERTa-base (transformer)
- **Syntax Module:** Dependency graph neural network (GNN)
- **Fusion:** Late fusion of semantic + syntactic embeddings
- **OOS Detection:** Max-softmax confidence threshold

## Data Format

The model expects JSON records with:
```json
{
  "text": "Book a flight from Boston to Seattle",
  "label": "intent_53"
}
```

Optional human-readable mapping via `source_intent`:
```json
{
  "text": "Book a flight",
  "label": "intent_53",
  "source_intent": "book_flight"
}
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'streamlit'` | Run `pip install streamlit` |
| Dependency diagram not showing | GUI popup requires X11 display; use `--no-popup` or Streamlit (web-based) |
| Model checkpoint not found | Verify path: `Intent_Classification/checkpoints/best_model.pt` |
| spaCy model error | Run `python -m spacy download en_core_web_sm` |

## File Structure

```
presentation/
├── app.py              # Streamlit interactive app
├── demo.py             # CLI demo script
├── README.md           # This file
└── outputs/            # Generated dependency diagrams (if saving)
```

## Presentation Tips

1. **For a live demo:** Use Streamlit (`app.py`) — it's responsive and interactive.
2. **For offline/scripted demo:** Use CLI (`demo.py`) — more portable.
3. **Show the dependency diagram** to highlight how syntax helps the model.
4. **Test edge cases:** ambiguous queries, misspellings, out-of-domain queries (OOS examples).

---

See [../paper.tex](../paper.tex) and [../README.md](../README.md) for full project details.
