#!/usr/bin/env python3
"""Simple demo: parse input(s), run model inference, show intent + OOS score.

Usage:
  python presentation/demo.py --checkpoint ../checkpoints/best_model.pt \
    --texts "Book a flight from Boston to Seattle" "Is the cafe open today?"

The script locates the project root, imports the repo utilities, loads the
checkpointed model, runs dependency parsing via spaCy, and prints readable
outputs for each input sentence.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import torch
from transformers import AutoTokenizer
import webbrowser
import tempfile
import os


def _project_root() -> Path:
    # script is in Intent_Classification/presentation/
    return Path(__file__).resolve().parents[1]


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=str(Path(__file__).resolve().parents[1] / "checkpoints" / "best_model.pt"))
    parser.add_argument("--texts", nargs="*", help="One or more input sentences to demo.")
    parser.add_argument("--threshold", type=float, default=0.7, help="OOS threshold on max-softmax confidence")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--popup", dest="popup", action="store_true", help="Open dependency diagram in a GUI popup (if available)")
    group.add_argument("--no-popup", dest="popup", action="store_false", help="Do not attempt a GUI popup; open in browser or save instead")
    parser.set_defaults(popup=True)
    args = parser.parse_args(argv)

    root = _project_root()
    sys.path.insert(0, str(root))

    # Defer heavy imports until project path is set
    from src.parse_utils import parse_text, _load_spacy_model
    from src.data_utils import IntentDataset, build_collate_fn
    from src.model import SyntaxAwareIntentModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    label_map = checkpoint["label_map"]
    model_config = checkpoint.get("model_config", {})

    tokenizer = AutoTokenizer.from_pretrained(model_config.get("encoder_name", "roberta-base"))
    pad_token_id = tokenizer.pad_token_id or 0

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

    # demo inputs
    inputs = args.texts or [
        "Book a flight from Boston to Seattle",
        "I want to cancel my flight",
        "What's the weather like in Paris?",
    ]

    # build parsed records for the dataset (IntentDataset accepts pre-parsed words/edges)
    records = []
    for text in inputs:
        words, edges = parse_text(text)
        records.append({"text": text, "words": words, "edges": edges, "label": "__oos__"})

    dataset = IntentDataset(records, tokenizer, label_map, max_length=128, require_label=False)
    collate_fn = build_collate_fn(pad_token_id)
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False, collate_fn=collate_fn)

    # run prediction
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

    probs = torch.softmax(logits, dim=-1)
    confidences, predictions = probs.max(dim=-1)
    is_oos = confidences < args.threshold

    # invert label_map (robust to dict or list formats)
    if isinstance(label_map, dict):
        inv_label_map = {int(v): k for k, v in label_map.items()}
    elif isinstance(label_map, (list, tuple)):
        inv_label_map = {i: label for i, label in enumerate(label_map)}
    else:
        inv_label_map = {i: str(i) for i in range(len(label_map))}

    # try to build a human-readable mapping by scanning data files
    def build_human_map(root_path: Path):
        import json

        data_dir = root_path / "data"
        human_map = {}
        if not data_dir.exists():
            return human_map

        for p in data_dir.iterdir():
            if not p.is_file() or not p.suffix.lower() in {".json", ".ndjson"}:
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
                # common keys for source intent
                human = rec.get("source_intent") or rec.get("source intent") or rec.get("source-intent") or rec.get("sourceIntent")
                if human and lbl not in human_map:
                    human_map[lbl] = human
        return human_map

    human_map = build_human_map(root)

    for idx, text in enumerate(inputs):
        words, edges = parse_text(text)
        print("---")
        print(f"Input: {text}")
        print(f"Tokens: {words}")
        print(f"Dependency edges: {edges}")
        # render dependency diagram to SVG (if spaCy available)
        try:
            nlp = _load_spacy_model()
            doc = nlp(text)
            try:
                from spacy import displacy

                svg = displacy.render(doc, style="dep", options={"compact": True})

                def _show_svg_popup(svg_str: str) -> bool:
                    try:
                        import io
                        import cairosvg
                        from PIL import Image, ImageTk
                        import tkinter as tk
                    except Exception:
                        return False
                    try:
                        png_bytes = cairosvg.svg2png(bytestring=svg_str.encode("utf-8"))
                        img = Image.open(io.BytesIO(png_bytes))
                        root_win = tk.Tk()
                        root_win.title("Dependency parse")
                        tk_img = ImageTk.PhotoImage(img)
                        label = tk.Label(root_win, image=tk_img)
                        label.image = tk_img
                        label.pack()
                        root_win.mainloop()
                        return True
                    except Exception:
                        return False

                opened_popup = False
                if args.popup:
                    try:
                        opened_popup = _show_svg_popup(svg)
                    except Exception:
                        opened_popup = False

                if opened_popup:
                    print("Dependency diagram shown in GUI popup")
                else:
                    # Try to open in browser as a temporary popup HTML
                    try:
                        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".html", encoding="utf-8") as tmp:
                            tmp.write("<html><head><meta charset='utf-8'></head><body>")
                            tmp.write(svg)
                            tmp.write("</body></html>")
                            tmp_path = Path(tmp.name)
                        opened = webbrowser.open(f"file://{tmp_path}")
                        if opened:
                            print(f"Dependency diagram opened in browser (temp file): {tmp_path}")
                        else:
                            # fallback: save under presentation/outputs
                            out_dir = root / "presentation" / "outputs"
                            out_dir.mkdir(parents=True, exist_ok=True)
                            svg_path = out_dir / f"dep_{idx}.svg"
                            svg_path.write_text(svg, encoding="utf-8")
                            print(f"Dependency diagram saved: {svg_path}")
                    except Exception:
                        # fallback: save under presentation/outputs
                        out_dir = root / "presentation" / "outputs"
                        out_dir.mkdir(parents=True, exist_ok=True)
                        svg_path = out_dir / f"dep_{idx}.svg"
                        svg_path.write_text(svg, encoding="utf-8")
                        print(f"Dependency diagram saved: {svg_path}")
            except Exception:
                # displacy not available or render failed
                pass
        except Exception:
            pass
        conf = float(confidences[idx].item())
        pred_id = int(predictions[idx].item())
        pred_label = inv_label_map.get(pred_id, f"LABEL_{pred_id}")
        # map to a human-friendly label when available
        human_label = human_map.get(pred_label) or human_map.get(str(pred_label))
        label_display = human_label or pred_label
        if is_oos[idx]:
            print(f"Prediction: OOS — predicted intent: {label_display} (id={pred_id}, confidence={conf:.3f})")
        else:
            print(f"Prediction: {label_display} (id={pred_id}, confidence={conf:.3f})")


if __name__ == "__main__":
    main()
