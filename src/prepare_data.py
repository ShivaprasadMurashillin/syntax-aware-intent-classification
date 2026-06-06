from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
from pathlib import Path
from typing import Iterable, List, Sequence
from urllib.request import urlretrieve


RAW_FILES = {
    "redwood_train.json": "https://raw.githubusercontent.com/gxlarson/redwood/main/data/redwood_train.json",
    "redwood_test.json": "https://raw.githubusercontent.com/gxlarson/redwood/main/data/redwood_test.json",
    "naive_redwood_train.json": "https://raw.githubusercontent.com/gxlarson/redwood/main/data/naive_redwood_train.json",
    "naive_redwood_test.json": "https://raw.githubusercontent.com/gxlarson/redwood/main/data/naive_redwood_test.json",
    "oos_clinc.json": "https://raw.githubusercontent.com/gxlarson/redwood/main/data/oos_clinc.json",
    "oos_vertanen.json": "https://raw.githubusercontent.com/gxlarson/redwood/main/data/oos_vertanen.json",
}


def _load_datasets_module():
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "datasets is required for CLINC150 preparation; install dependencies first with pip install -r requirements.txt"
        ) from exc
    return load_dataset


def _read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_path = Path(temp_file.name)
    try:
        urlretrieve(url, temp_path)
        shutil.move(str(temp_path), destination)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _ensure_list(payload) -> List[dict]:
    if isinstance(payload, list):
        return list(payload)
    if isinstance(payload, dict):
        for key in ("data", "examples", "records", "samples"):
            value = payload.get(key)
            if isinstance(value, list):
                return list(value)
    raise ValueError("Unsupported Redwood JSON format")


def _normalize_dataset_records(records: Iterable[dict], *, text_key: str = "text", label_key: str = "label") -> List[dict]:
    normalized: List[dict] = []
    for record in records:
        text = record.get(text_key)
        label = record.get(label_key)
        if text is None or label is None:
            continue
        normalized.append({"text": str(text).strip(), "label": str(label).strip()})
    return normalized


def _take_split(dataset, candidates: Sequence[str]) -> List[dict]:
    for name in candidates:
        if name in dataset:
            return _normalize_dataset_records(dataset[name])
    raise KeyError(f"None of the requested splits exist: {candidates}")


def _make_validation_split(records: Sequence[dict], validation_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    records = list(records)
    if not records:
        return [], []
    rng = random.Random(seed)
    indices = list(range(len(records)))
    rng.shuffle(indices)
    validation_size = max(1, int(round(len(records) * validation_ratio)))
    validation_indices = set(indices[:validation_size])
    train_records = [record for index, record in enumerate(records) if index not in validation_indices]
    val_records = [record for index, record in enumerate(records) if index in validation_indices]
    return train_records, val_records


def prepare_redwood(data_dir: Path, validation_ratio: float = 0.1, seed: int = 42, overwrite: bool = False) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)

    for filename, url in RAW_FILES.items():
        destination = data_dir / filename
        if destination.exists() and not overwrite:
            continue
        _download_file(url, destination)

    train_path = data_dir / "redwood_train.json"
    val_path = data_dir / "redwood_val.json"

    if not val_path.exists() or overwrite:
        train_records = _ensure_list(_read_json(train_path))
        train_split, val_split = _make_validation_split(train_records, validation_ratio=validation_ratio, seed=seed)
        _write_json(train_path, train_split)
        _write_json(val_path, val_split)

    oos_alias = data_dir / "oos.json"
    if not oos_alias.exists() or overwrite:
        shutil.copyfile(data_dir / "oos_clinc.json", oos_alias)


def prepare_clinc150(data_dir: Path, overwrite: bool = False) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    load_dataset = _load_datasets_module()
    dataset = load_dataset("clinc/clinc_oos", "plus")

    intent_names = dataset["train"].features["intent"].names

    def convert_split(split_name: str, keep_oos: bool) -> List[dict]:
        split = dataset[split_name]
        records: List[dict] = []
        for row in split:
            label_name = intent_names[int(row["intent"])]
            if keep_oos:
                if label_name != "oos":
                    continue
            else:
                if label_name == "oos":
                    continue
            records.append({"text": str(row["text"]).strip(), "label": label_name})
        return records

    train_records = convert_split("train", keep_oos=False)
    val_records = convert_split("validation", keep_oos=False)
    test_records = convert_split("test", keep_oos=False)
    oos_records = convert_split("test", keep_oos=True)

    if not (data_dir / "clinc150_train.json").exists() or overwrite:
        _write_json(data_dir / "clinc150_train.json", train_records)
    if not (data_dir / "clinc150_val.json").exists() or overwrite:
        _write_json(data_dir / "clinc150_val.json", val_records)
    if not (data_dir / "clinc150_test.json").exists() or overwrite:
        _write_json(data_dir / "clinc150_test.json", test_records)

    if not (data_dir / "clinc150_oos.json").exists() or overwrite:
        _write_json(data_dir / "clinc150_oos.json", oos_records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--dataset", type=str, default="redwood", choices=["redwood", "clinc150", "both"])
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.dataset in ("redwood", "both"):
        prepare_redwood(data_dir, validation_ratio=args.validation_ratio, seed=args.seed, overwrite=args.overwrite)
        print(f"Prepared Redwood data in {data_dir.resolve()}")
    if args.dataset in ("clinc150", "both"):
        prepare_clinc150(data_dir, overwrite=args.overwrite)
        print(f"Prepared CLINC150 data in {data_dir.resolve()}")


if __name__ == "__main__":
    main()