from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .data_utils import IntentDataset, build_collate_fn, load_records, parse_and_cache
from .eval import predict
from .model import SyntaxAwareIntentModel


CLAUSE_MARKERS = {
    "and",
    "or",
    "but",
    "because",
    "although",
    "though",
    "since",
    "while",
    "if",
    "when",
    "that",
    "which",
    "who",
    "whom",
    "whose",
    "where",
    "unless",
    "until",
    "whereas",
    "after",
    "before",
    "once",
}


def _dependency_depth(num_nodes: int, edges: Iterable[Tuple[int, int]]) -> int:
    if num_nodes <= 1:
        return 0
    parents: Dict[int, int] = {}
    for head, child in edges:
        parents.setdefault(child, head)
    roots = [node for node in range(num_nodes) if node not in parents]
    if not roots:
        roots = [0]

    max_depth = 0
    for node in range(num_nodes):
        depth = 0
        seen = set()
        current = node
        while current in parents and current not in seen:
            seen.add(current)
            depth += 1
            current = parents[current]
        max_depth = max(max_depth, depth)
    return max_depth


def _is_multi_clause(words: List[str]) -> bool:
    return any(word.lower() in CLAUSE_MARKERS for word in words)


def _length_bucket(token_count: int) -> str:
    if token_count <= 5:
        return "short"
    if token_count <= 12:
        return "medium"
    return "long"


def _build_model(checkpoint: dict, device: torch.device) -> SyntaxAwareIntentModel:
    model_config = checkpoint.get("model_config", {})
    model = SyntaxAwareIntentModel(
        encoder_name=model_config.get("encoder_name", "roberta-base"),
        num_labels=len(checkpoint["label_map"]),
        graph_hidden_size=model_config.get("graph_hidden_size", 256),
        num_graph_layers=model_config.get("num_graph_layers", 2),
        use_reject_head=model_config.get("use_reject_head", False),
        use_graph=model_config.get("use_graph", True),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    return model


def _predict_for_checkpoint(
    checkpoint_path: Path,
    records: List[dict],
    cache_dir: Path,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int], List[dict]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    label_map = checkpoint["label_map"]
    model = _build_model(checkpoint, device)

    model_config = checkpoint.get("model_config", {})
    encoder_name = model_config.get("encoder_name", "roberta-base")
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    parsed_records = parse_and_cache(records, cache_dir / "analysis_parsed.pt")

    dataset = IntentDataset(parsed_records, tokenizer, label_map, max_length=max_length)
    collate_fn = build_collate_fn(tokenizer.pad_token_id or 0)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    logits, labels = predict(model, loader, device)
    predictions = logits.argmax(dim=-1)
    return predictions, labels, label_map, parsed_records


def _per_intent_f1(labels: torch.Tensor, preds: torch.Tensor, label_map: Dict[str, int]) -> Dict[str, float]:
    label_items = sorted(label_map.items(), key=lambda item: item[1])
    scores = f1_score(labels.numpy(), preds.numpy(), average=None, labels=list(range(len(label_items))))
    return {label: float(scores[idx]) for idx, (label, _) in enumerate(label_items)}


def _bucket_accuracy(indices: List[int], labels: torch.Tensor, preds: torch.Tensor) -> float:
    if not indices:
        return 0.0
    subset_labels = labels[indices]
    subset_preds = preds[indices]
    return float(accuracy_score(subset_labels.numpy(), subset_preds.numpy()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-checkpoint", type=str, required=True)
    parser.add_argument("--syntax-checkpoint", type=str, required=True)
    parser.add_argument("--test-path", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--output-dir", type=str, default="reports/analysis")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--depth-threshold", type=int, default=4)
    parser.add_argument("--max-examples", type=int, default=20)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(args.test_path)
    if args.max_samples:
        records = records[: args.max_samples]

    baseline_preds, labels, label_map, parsed_records = _predict_for_checkpoint(
        Path(args.baseline_checkpoint),
        records,
        Path(args.cache_dir),
        args.batch_size,
        args.max_length,
        device,
    )

    syntax_preds, labels_syntax, label_map_syntax, _ = _predict_for_checkpoint(
        Path(args.syntax_checkpoint),
        records,
        Path(args.cache_dir),
        args.batch_size,
        args.max_length,
        device,
    )

    if label_map != label_map_syntax:
        raise ValueError("Baseline and syntax checkpoints use different label maps; comparison is invalid.")
    if not torch.equal(labels, labels_syntax):
        raise ValueError("Label tensors differ between runs; check dataset or cache paths.")

    baseline_metrics = {
        "accuracy": float(accuracy_score(labels.numpy(), baseline_preds.numpy())),
        "macro_f1": float(f1_score(labels.numpy(), baseline_preds.numpy(), average="macro")),
    }
    syntax_metrics = {
        "accuracy": float(accuracy_score(labels.numpy(), syntax_preds.numpy())),
        "macro_f1": float(f1_score(labels.numpy(), syntax_preds.numpy(), average="macro")),
    }

    per_intent_baseline = _per_intent_f1(labels, baseline_preds, label_map)
    per_intent_syntax = _per_intent_f1(labels, syntax_preds, label_map)

    intent_deltas = []
    for intent, baseline_score in per_intent_baseline.items():
        syntax_score = per_intent_syntax.get(intent, 0.0)
        intent_deltas.append(
            {
                "intent": intent,
                "baseline_f1": baseline_score,
                "syntax_f1": syntax_score,
                "delta_f1": syntax_score - baseline_score,
            }
        )
    intent_deltas.sort(key=lambda item: item["delta_f1"], reverse=True)

    features = []
    for record in parsed_records:
        words = list(record.get("words") or [])
        if not words:
            words = str(record["text"]).split()
        token_count = len(words)
        depth = _dependency_depth(token_count, record.get("edges", []))
        features.append(
            {
                "token_count": token_count,
                "depth": depth,
                "length_bucket": _length_bucket(token_count),
                "multi_clause": _is_multi_clause(words),
                "dependency_heavy": depth >= args.depth_threshold,
            }
        )

    length_buckets: Dict[str, List[int]] = {"short": [], "medium": [], "long": []}
    clause_buckets: Dict[str, List[int]] = {"single_clause": [], "multi_clause": []}
    depth_buckets: Dict[str, List[int]] = {"light": [], "heavy": []}

    for index, feature in enumerate(features):
        length_buckets[feature["length_bucket"]].append(index)
        clause_buckets["multi_clause" if feature["multi_clause"] else "single_clause"].append(index)
        depth_buckets["heavy" if feature["dependency_heavy"] else "light"].append(index)

    def bucket_report(bucket_map: Dict[str, List[int]]) -> Dict[str, dict]:
        report = {}
        for bucket, indices in bucket_map.items():
            report[bucket] = {
                "count": len(indices),
                "baseline_accuracy": _bucket_accuracy(indices, labels, baseline_preds),
                "syntax_accuracy": _bucket_accuracy(indices, labels, syntax_preds),
            }
            report[bucket]["delta_accuracy"] = report[bucket]["syntax_accuracy"] - report[bucket]["baseline_accuracy"]
        return report

    bucket_analysis = {
        "length": bucket_report(length_buckets),
        "multi_clause": bucket_report(clause_buckets),
        "dependency_heavy": bucket_report(depth_buckets),
        "depth_threshold": args.depth_threshold,
    }

    baseline_wrong_syntax_correct = []
    baseline_correct_syntax_wrong = []
    label_items = sorted(label_map.items(), key=lambda item: item[1])
    id_to_label = {label_id: label for label, label_id in label_items}

    for index, record in enumerate(parsed_records):
        gold = int(labels[index].item())
        baseline_pred = int(baseline_preds[index].item())
        syntax_pred = int(syntax_preds[index].item())
        if baseline_pred != gold and syntax_pred == gold:
            baseline_wrong_syntax_correct.append(
                {
                    "text": record["text"],
                    "gold": id_to_label[gold],
                    "baseline_pred": id_to_label[baseline_pred],
                    "syntax_pred": id_to_label[syntax_pred],
                    "token_count": features[index]["token_count"],
                    "depth": features[index]["depth"],
                    "multi_clause": features[index]["multi_clause"],
                }
            )
        if baseline_pred == gold and syntax_pred != gold:
            baseline_correct_syntax_wrong.append(
                {
                    "text": record["text"],
                    "gold": id_to_label[gold],
                    "baseline_pred": id_to_label[baseline_pred],
                    "syntax_pred": id_to_label[syntax_pred],
                    "token_count": features[index]["token_count"],
                    "depth": features[index]["depth"],
                    "multi_clause": features[index]["multi_clause"],
                }
            )

    baseline_wrong_syntax_correct = baseline_wrong_syntax_correct[: args.max_examples]
    baseline_correct_syntax_wrong = baseline_correct_syntax_wrong[: args.max_examples]

    summary = {
        "baseline": baseline_metrics,
        "syntax": syntax_metrics,
        "delta": {
            "accuracy": syntax_metrics["accuracy"] - baseline_metrics["accuracy"],
            "macro_f1": syntax_metrics["macro_f1"] - baseline_metrics["macro_f1"],
        },
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "bucket_analysis.json").write_text(json.dumps(bucket_analysis, indent=2), encoding="utf-8")
    (output_dir / "per_intent_f1.json").write_text(
        json.dumps(
            {
                "per_intent_baseline_f1": per_intent_baseline,
                "per_intent_syntax_f1": per_intent_syntax,
                "top_improved": intent_deltas[:20],
                "top_degraded": list(reversed(intent_deltas[-20:])),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "examples_syntax_helps.json").write_text(
        json.dumps(baseline_wrong_syntax_correct, indent=2),
        encoding="utf-8",
    )
    (output_dir / "examples_syntax_hurts.json").write_text(
        json.dumps(baseline_correct_syntax_wrong, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
