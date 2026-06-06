#!/usr/bin/env python3
"""Interactive Streamlit demo for Intent Classification + Dependency Parsing.

Run with:
  streamlit run presentation/app.py
"""
import sys
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoTokenizer

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.parse_utils import parse_text, _load_spacy_model
from src.data_utils import IntentDataset, build_collate_fn
from src.model import SyntaxAwareIntentModel
from torch.utils.data import DataLoader


@st.cache_resource
def load_model_and_tokenizer(checkpoint_path: str):
    """Load model, tokenizer, and label map (cached)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    label_map = checkpoint["label_map"]
    model_config = checkpoint.get("model_config", {})

    tokenizer = AutoTokenizer.from_pretrained(
        model_config.get("encoder_name", "roberta-base")
    )
    model = SyntaxAwareIntentModel(
        encoder_name=model_config.get("encoder_name", "roberta-base"),
        num_labels=len(label_map),
        graph_hidden_size=model_config.get("graph_hidden_size", 256),
        num_graph_layers=model_config.get("num_graph_layers", 2),
        use_reject_head=model_config.get("use_reject_head", False),
        use_graph=model_config.get("use_graph", True),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    return model, tokenizer, label_map, device


@st.cache_resource
def load_human_label_map():
    """Load human-readable labels from data files."""
    import json

    human_map = {}
    data_dir = PROJECT_ROOT / "data"
    if not data_dir.exists():
        return human_map

    for p in data_dir.iterdir():
        if not p.is_file() or p.suffix.lower() not in {".json", ".ndjson"}:
            continue
        try:
            with p.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception:
            continue

        records = payload if isinstance(payload, list) else (payload.get("data") or [])
        if not isinstance(records, list):
            continue
        for rec in records:
            lbl = rec.get("label") or rec.get("intent") or rec.get("class")
            if not lbl:
                continue
            human = (
                rec.get("source_intent")
                or rec.get("source intent")
                or rec.get("source-intent")
                or rec.get("sourceIntent")
            )
            if human and lbl not in human_map:
                human_map[lbl] = human
    return human_map


def predict(model, device, tokenizer, label_map, texts_list):
    """Run batch prediction."""
    records = []
    for text in texts_list:
        words, edges = parse_text(text)
        records.append({"text": text, "words": words, "edges": edges, "label": "__oos__"})

    dataset = IntentDataset(
        records, tokenizer, label_map, max_length=128, require_label=False
    )
    collate_fn = build_collate_fn(tokenizer.pad_token_id or 0)
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False, collate_fn=collate_fn)

    all_logits = []
    with torch.no_grad():
        for batch in loader:
            outputs = model(
                batch.input_ids.to(device),
                batch.attention_mask.to(device),
                batch.word_ids,
                batch.adjacency.to(device),
                batch.node_mask.to(device),
            )
            all_logits.append(outputs["logits"].cpu())
    logits = torch.cat(all_logits, dim=0)
    return logits


def main():
    st.set_page_config(page_title="Intent Classification Demo", layout="wide")
    st.title("🔍 Intent Classification + Dependency Parsing")

    # Sidebar
    with st.sidebar:
        st.header("Settings")
        checkpoint_path = PROJECT_ROOT / "checkpoints" / "best_model.pt"
        if not checkpoint_path.exists():
            st.error(f"Checkpoint not found: {checkpoint_path}")
            return

        threshold = st.slider(
            "OOS Confidence Threshold", min_value=0.0, max_value=1.0, value=0.7, step=0.05
        )

    # Load model
    try:
        model, tokenizer, label_map, device = load_model_and_tokenizer(str(checkpoint_path))
        human_map = load_human_label_map()
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return

    # Invert label map
    if isinstance(label_map, dict):
        inv_label_map = {int(v): k for k, v in label_map.items()}
    else:
        inv_label_map = {i: str(i) for i in range(len(label_map))}

    # Example sentences
    st.subheader("📝 Try Examples:")
    examples = [
        "Book a flight from Boston to Seattle",
        "I want to cancel my flight",
        "What's the weather like in Paris?",
        "Can you translate hello to French?",
        "Find me a five-letter word ending in A",
    ]

    col1, col2, col3 = st.columns(3)
    selected_example = None
    for idx, example in enumerate(examples):
        col = [col1, col2, col3][idx % 3]
        with col:
            if st.button(example, key=f"example_{idx}"):
                selected_example = example

    # Text input
    st.subheader("✏️ Input Text:")
    user_text = st.text_area(
        "Enter a sentence to classify:",
        value=selected_example or "",
        height=80,
        key="user_input",
    )

    if user_text.strip():
        # Parse and display dependency diagram
        st.subheader("📊 Dependency Parse:")
        try:
            words, edges = parse_text(user_text)
            nlp = _load_spacy_model()
            doc = nlp(user_text)
            try:
                from spacy import displacy

                svg = displacy.render(doc, style="dep", options={"compact": True})
                # Display SVG with better styling
                st.markdown(
                    f"""
                    <div style="overflow-x: auto; display: flex; justify-content: center; padding: 20px; background-color: #f9f9f9; border-radius: 8px;">
                        {svg}
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
                # Add download buttons
                col1, col2, col3 = st.columns([1.5, 1.5, 2])
                with col1:
                    st.download_button(
                        label="📥 SVG",
                        data=svg,
                        file_name="dependency_parse.svg",
                        mime="image/svg+xml"
                    )
                
                with col2:
                    # Try to convert SVG to PNG
                    try:
                        import io
                        import cairosvg
                        png_bytes = cairosvg.svg2png(bytestring=svg.encode("utf-8"))
                        st.download_button(
                            label="📥 PNG",
                            data=png_bytes,
                            file_name="dependency_parse.png",
                            mime="image/png"
                        )
                    except Exception:
                        st.info("PNG conversion unavailable (install cairosvg)")
                    
            except Exception as e:
                st.warning(f"Dependency visualization not available: {e}")

            # Show tokens and edges
            with st.expander("View tokens and edges"):
                st.write(f"**Tokens:** {words}")
                st.write(f"**Edges (head → child):** {edges}")
        except Exception as e:
            st.error(f"Failed to parse: {e}")

        # Run prediction
        st.subheader("🎯 Prediction:")
        try:
            logits = predict(model, device, tokenizer, label_map, [user_text])
            probs = torch.softmax(logits, dim=-1)
            confidence, pred_id = probs.max(dim=-1)
            confidence = float(confidence[0].item())
            pred_id = int(pred_id[0].item())
            pred_label = inv_label_map.get(pred_id, f"LABEL_{pred_id}")
            human_label = human_map.get(pred_label) or human_map.get(str(pred_label))

            is_oos = confidence < threshold

            if is_oos:
                st.warning(
                    f"🚫 **Out-of-Scope (OOS)**\n\n"
                    f"Predicted intent: **{human_label or pred_label}** (ID: {pred_id})\n\n"
                    f"Confidence: {confidence:.1%} (below threshold {threshold:.1%})"
                )
            else:
                st.success(
                    f"✅ **In-Scope**\n\n"
                    f"Intent: **{human_label or pred_label}** (ID: {pred_id})\n\n"
                    f"Confidence: {confidence:.1%}"
                )

            # Confidence bar
            col1, col2 = st.columns([3, 1])
            with col1:
                st.progress(confidence)
            with col2:
                st.metric("Confidence", f"{confidence:.1%}")

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    st.markdown("---")
    st.markdown(
        """
    **Model Details:**
    - Encoder: RoBERTa-base
    - Syntax: Dependency GNN
    - OOS Detection: Max-softmax confidence threshold
    """
    )


if __name__ == "__main__":
    main()
