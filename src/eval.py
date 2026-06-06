from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .data_utils import IntentDataset, build_collate_fn, load_records, parse_and_cache
from .model import SyntaxAwareIntentModel


def predict(model, loader, device):
    model.eval()
    logits_list = []
    labels_list = []
    with torch.no_grad():
        for batch in loader:
            outputs = model(
                batch.input_ids.to(device),
                batch.attention_mask.to(device),
                batch.word_ids,
                batch.adjacency.to(device),
                batch.node_mask.to(device),
            )
            logits_list.append(outputs["logits"].cpu())
            labels_list.append(batch.labels.cpu())
    return torch.cat(logits_list, dim=0), torch.cat(labels_list, dim=0)


def score_rejection(logits: torch.Tensor, threshold: float = 0.7) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    probs = torch.softmax(logits, dim=-1)
    confidences, predictions = probs.max(dim=-1)
    is_oos = confidences < threshold
    rejected_predictions = torch.where(is_oos, torch.full_like(predictions, -1), predictions)
    return rejected_predictions, confidences, is_oos


def evaluate_main(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    predictions = logits.argmax(dim=-1)
    return {
        "accuracy": float(accuracy_score(labels.numpy(), predictions.numpy())),
        "macro_f1": float(f1_score(labels.numpy(), predictions.numpy(), average="macro")),
        "macro_precision": float(precision_score(labels.numpy(), predictions.numpy(), average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels.numpy(), predictions.numpy(), average="macro", zero_division=0)),
    }


def evaluate_per_intent(logits: torch.Tensor, labels: torch.Tensor, label_map: Dict[str, int]) -> Dict[str, object]:
    predictions = logits.argmax(dim=-1)
    label_items = sorted(label_map.items(), key=lambda item: item[1])
    per_intent_accuracy = {}
    hardest = []

    for label_name, label_id in label_items:
        mask = labels == label_id
        support = int(mask.sum().item())
        if support == 0:
            continue
        correct = int((predictions[mask] == labels[mask]).sum().item())
        accuracy = correct / support
        per_intent_accuracy[label_name] = {
            "accuracy": accuracy,
            "support": support,
        }
        hardest.append({"label": label_name, "accuracy": accuracy, "support": support})

    hardest.sort(key=lambda item: (item["accuracy"], -item["support"]))
    return {
        "per_intent_accuracy": per_intent_accuracy,
        "hardest_intents": hardest[:10],
    }


def evaluate_confusion_matrix(logits: torch.Tensor, labels: torch.Tensor, num_labels: int) -> list[list[int]]:
    predictions = logits.argmax(dim=-1)
    matrix = confusion_matrix(labels.numpy(), predictions.numpy(), labels=list(range(num_labels)))
    return matrix.tolist()


def evaluate_oos(in_scope_logits: torch.Tensor, oos_logits: torch.Tensor) -> Dict[str, float]:
    in_scope_scores = torch.softmax(in_scope_logits, dim=-1).max(dim=-1).values.numpy()
    oos_scores = torch.softmax(oos_logits, dim=-1).max(dim=-1).values.numpy()
    scores = np.concatenate([in_scope_scores, oos_scores])
    targets = np.concatenate([np.ones_like(in_scope_scores), np.zeros_like(oos_scores)])
    roc_auc = roc_auc_score(targets, scores)
    aupr = average_precision_score(targets, scores)
    return {"oos_auroc": float(roc_auc), "oos_aupr": float(aupr)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test-path", type=str, required=True)
    parser.add_argument("--oos-path", type=str, default=None)
    parser.add_argument("--details-path", type=str, default=None)
    parser.add_argument("--encoder-name", type=str, default="roberta-base")
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.7)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    label_map = checkpoint["label_map"]
    model_config = checkpoint.get("model_config", {})
    tokenizer = AutoTokenizer.from_pretrained(model_config.get("encoder_name", args.encoder_name))
    pad_token_id = tokenizer.pad_token_id or 0

    test_records = load_records(args.test_path)
    test_records = parse_and_cache(test_records, Path(args.cache_dir) / "test_parsed.pt")
    test_dataset = IntentDataset(test_records, tokenizer, label_map, max_length=args.max_length)
    collate_fn = build_collate_fn(pad_token_id)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = SyntaxAwareIntentModel(
        encoder_name=model_config.get("encoder_name", args.encoder_name),
        num_labels=len(label_map),
        graph_hidden_size=model_config.get("graph_hidden_size", 256),
        num_graph_layers=model_config.get("num_graph_layers", 2),
        use_reject_head=model_config.get("use_reject_head", False),
        use_graph=model_config.get("use_graph", True),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)

    logits, labels = predict(model, test_loader, device)
    metrics = evaluate_main(logits, labels)
    detailed_metrics = {
        **metrics,
        **evaluate_per_intent(logits, labels, label_map),
        "confusion_matrix": evaluate_confusion_matrix(logits, labels, len(label_map)),
    }
    rejected_predictions, confidences, is_oos = score_rejection(logits, threshold=args.threshold)
    metrics["rejection_rate"] = float(is_oos.float().mean().item())

    if args.oos_path:
        oos_records = load_records(args.oos_path, require_label=False)
        oos_records = parse_and_cache(oos_records, Path(args.cache_dir) / "oos_parsed.pt")
        oos_dataset = IntentDataset(
            oos_records,
            tokenizer,
            label_map,
            max_length=args.max_length,
            require_label=False,
        )
        oos_loader = DataLoader(oos_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
        oos_logits, _ = predict(model, oos_loader, device)
        metrics.update(evaluate_oos(logits, oos_logits))

    if args.details_path:
        Path(args.details_path).write_text(json.dumps(detailed_metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
