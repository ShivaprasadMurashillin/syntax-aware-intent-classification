from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from .parse_utils import parse_text


TEXT_KEYS = ("text", "utterance", "query", "sentence", "example", "input")
LABEL_KEYS = ("label", "intent", "class", "category")


def _read_json_records(path: str | Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, list):
        return list(payload)

    if isinstance(payload, dict):
        for key in ("data", "examples", "records", "samples"):
            value = payload.get(key)
            if isinstance(value, list):
                return list(value)

    raise ValueError(f"Unsupported JSON structure in {path}")


def _first_present(record: Dict[str, Any], keys: Sequence[str]) -> Optional[Any]:
    for key in keys:
        if key in record:
            return record[key]
    return None


def normalize_record(record: Dict[str, Any], require_label: bool = True) -> Dict[str, Any]:
    text = _first_present(record, TEXT_KEYS)
    label = _first_present(record, LABEL_KEYS)
    if text is None:
        raise KeyError(f"Could not find text field in record: {sorted(record.keys())}")
    if label is None and require_label:
        raise KeyError(f"Could not find label field in record: {sorted(record.keys())}")
    return {
        "text": str(text).strip(),
        "label": str(label).strip() if label is not None else "__oos__",
    }


def load_records(path: str | Path, require_label: bool = True) -> List[Dict[str, Any]]:
    return [normalize_record(record, require_label=require_label) for record in _read_json_records(path)]


def build_label_map(records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    labels = sorted({record["label"] for record in records})
    return {label: index for index, label in enumerate(labels)}


def parse_and_cache(records: Sequence[Dict[str, Any]], cache_path: str | Path) -> List[Dict[str, Any]]:
    cache_path = Path(cache_path)
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    parsed: List[Dict[str, Any]] = []
    for record in records:
        words, edges = parse_text(record["text"])
        parsed.append({**record, "words": words, "edges": edges})

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(parsed, cache_path)
    return parsed


def _build_adj_matrix(num_nodes: int, edges: Sequence[Tuple[int, int]]) -> torch.Tensor:
    adjacency = torch.eye(num_nodes, dtype=torch.float32)
    for head, child in edges:
        if head < num_nodes and child < num_nodes:
            adjacency[head, child] = 1.0
            adjacency[child, head] = 1.0
    return adjacency


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    word_ids: List[List[Optional[int]]]
    adjacency: torch.Tensor
    node_mask: torch.Tensor


class IntentDataset(Dataset):
    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer,
        label_map: Optional[Dict[str, int]],
        max_length: int = 128,
        require_label: bool = True,
    ) -> None:
        self.records = list(records)
        self.tokenizer = tokenizer
        self.label_map = label_map
        self.max_length = max_length
        self.require_label = require_label

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        words = list(record.get("words") or [])
        if not words:
            words = record["text"].split()

        tokens = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            padding=False,
            max_length=self.max_length,
            return_attention_mask=True,
        )

        word_ids = tokens.word_ids()
        valid_word_ids = [word_id for word_id in word_ids if word_id is not None]
        num_nodes = max(valid_word_ids) + 1 if valid_word_ids else min(len(words), 1)
        truncated_words = words[:num_nodes]
        adjacency = _build_adj_matrix(num_nodes, record.get("edges", []))
        if self.require_label:
            if self.label_map is None:
                raise ValueError("label_map is required when require_label=True")
            label = self.label_map[record["label"]]
        else:
            label = self.label_map.get(record["label"], -1) if self.label_map else -1

        return {
            "input_ids": torch.tensor(tokens["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(tokens["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.long),
            "word_ids": word_ids,
            "adjacency": adjacency,
            "num_nodes": num_nodes,
            "words": truncated_words,
        }


def build_collate_fn(pad_token_id: int):
    def collate_batch(items: Sequence[Dict[str, Any]]) -> Batch:
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [item["input_ids"] for item in items], batch_first=True, padding_value=pad_token_id
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            [item["attention_mask"] for item in items], batch_first=True, padding_value=0
        )
        labels = torch.stack([item["labels"] for item in items])

        max_nodes = max((item["num_nodes"] for item in items), default=0)
        adjacency = torch.zeros((len(items), max_nodes, max_nodes), dtype=torch.float32)
        node_mask = torch.zeros((len(items), max_nodes), dtype=torch.bool)
        word_ids: List[List[Optional[int]]] = []

        for row, item in enumerate(items):
            count = item["num_nodes"]
            if count:
                adjacency[row, :count, :count] = item["adjacency"]
                node_mask[row, :count] = True
            ids = list(item["word_ids"])
            if len(ids) < len(item["input_ids"]):
                ids = ids + [None] * (len(item["input_ids"]) - len(ids))
            word_ids.append(ids)

        return Batch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            word_ids=word_ids,
            adjacency=adjacency,
            node_mask=node_mask,
        )

    return collate_batch


def collate_batch(items: Sequence[Dict[str, Any]]) -> Batch:
    input_ids = torch.nn.utils.rnn.pad_sequence(
        [item["input_ids"] for item in items], batch_first=True, padding_value=1
    )
    attention_mask = torch.nn.utils.rnn.pad_sequence(
        [item["attention_mask"] for item in items], batch_first=True, padding_value=0
    )
    labels = torch.stack([item["labels"] for item in items])

    max_nodes = max((item["num_nodes"] for item in items), default=0)
    adjacency = torch.zeros((len(items), max_nodes, max_nodes), dtype=torch.float32)
    node_mask = torch.zeros((len(items), max_nodes), dtype=torch.bool)
    word_ids: List[List[Optional[int]]] = []

    for row, item in enumerate(items):
        count = item["num_nodes"]
        if count:
            adjacency[row, :count, :count] = item["adjacency"]
            node_mask[row, :count] = True
        ids = list(item["word_ids"])
        if len(ids) < len(item["input_ids"]):
            ids = ids + [None] * (len(item["input_ids"]) - len(ids))
        word_ids.append(ids)

    return Batch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        word_ids=word_ids,
        adjacency=adjacency,
        node_mask=node_mask,
    )
