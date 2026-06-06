from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .data_utils import IntentDataset, build_collate_fn, build_label_map, load_records, parse_and_cache
from .model import SyntaxAwareIntentModel


def run_epoch(model, loader, optimizer, device, scaler=None):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    start_time = time.time()

    for step, batch in enumerate(loader, start=1):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=scaler is not None):
            outputs = model(
                batch.input_ids.to(device),
                batch.attention_mask.to(device),
                batch.word_ids,
                batch.adjacency.to(device),
                batch.node_mask.to(device),
            )
            loss = criterion(outputs["logits"], batch.labels.to(device))

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        if step == 1 or step % 20 == 0:
            elapsed = time.time() - start_time
            print(f"step={step} loss={loss.item():.4f} elapsed_s={elapsed:.1f}", flush=True)

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    logits_list = []
    labels_list = []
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
    logits = torch.cat(logits_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    predictions = logits.argmax(dim=-1)
    return {
        "accuracy": float(accuracy_score(labels.numpy(), predictions.numpy())),
        "macro_f1": float(f1_score(labels.numpy(), predictions.numpy(), average="macro")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-path", type=str, required=True)
    parser.add_argument("--val-path", type=str, required=True)
    parser.add_argument("--test-path", type=str, default=None)
    parser.add_argument("--encoder-name", type=str, default="roberta-base")
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--encoder-learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--graph-hidden-size", type=int, default=256)
    parser.add_argument("--num-graph-layers", type=int, default=2)
    parser.add_argument("--no-graph", dest="use_graph", action="store_false")
    parser.set_defaults(use_graph=True)
    parser.add_argument("--use-amp", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder_name)

    train_records = load_records(args.train_path)
    val_records = load_records(args.val_path)
    label_map = build_label_map(train_records)

    train_records = parse_and_cache(train_records, Path(args.cache_dir) / "train_parsed.pt")
    val_records = parse_and_cache(val_records, Path(args.cache_dir) / "val_parsed.pt")

    train_dataset = IntentDataset(train_records, tokenizer, label_map, max_length=args.max_length)
    val_dataset = IntentDataset(val_records, tokenizer, label_map, max_length=args.max_length)

    collate_fn = build_collate_fn(tokenizer.pad_token_id or 0)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = SyntaxAwareIntentModel(
        encoder_name=args.encoder_name,
        num_labels=len(label_map),
        graph_hidden_size=args.graph_hidden_size,
        num_graph_layers=args.num_graph_layers,
        use_graph=args.use_graph,
    ).to(device)

    encoder_params = list(model.encoder.parameters())
    encoder_param_ids = {id(parameter) for parameter in encoder_params}
    head_params = [parameter for parameter in model.parameters() if id(parameter) not in encoder_param_ids]
    optimizer = AdamW(
        [
            {"params": encoder_params, "lr": args.encoder_learning_rate},
            {"params": head_params, "lr": args.learning_rate},
        ],
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda") if args.use_amp and device.type == "cuda" else None

    checkpoint_root = Path(args.checkpoint_dir)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_checkpoint_dir = checkpoint_root / run_id
    run_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    best_path = run_checkpoint_dir / "best_model.pt"
    latest_best_path = checkpoint_root / "best_model.pt"
    metrics_path = run_checkpoint_dir / "metrics.json"
    model_config = {
        "encoder_name": args.encoder_name,
        "graph_hidden_size": args.graph_hidden_size,
        "num_graph_layers": args.num_graph_layers,
        "use_reject_head": False,
        "use_graph": args.use_graph,
        "max_length": args.max_length,
        "encoder_learning_rate": args.encoder_learning_rate,
        "head_learning_rate": args.learning_rate,
    }

    for epoch in range(args.epochs):
        epoch_start = time.time()
        train_loss = run_epoch(model, train_loader, optimizer, device, scaler=scaler)
        val_metrics = evaluate(model, val_loader, device)
        score = val_metrics["macro_f1"]
        if score > best_score:
            best_score = score
            payload = {
                "state_dict": model.state_dict(),
                "label_map": label_map,
                "model_config": model_config,
                "epoch": epoch + 1,
                "val_metrics": val_metrics,
                "best_score": best_score,
            }
            torch.save(payload, best_path)
            torch.save(payload, latest_best_path)
            metrics_path.write_text(
                json.dumps({"epoch": epoch + 1, "val_metrics": val_metrics, "best_score": best_score}, indent=2),
                encoding="utf-8",
            )
        print(
            f"epoch={epoch + 1} loss={train_loss:.4f} val_accuracy={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f} epoch_s={time.time() - epoch_start:.1f}",
            flush=True,
        )

    print(f"best_checkpoint={best_path}", flush=True)
    print(f"latest_best_checkpoint={latest_best_path}", flush=True)


if __name__ == "__main__":
    main()
