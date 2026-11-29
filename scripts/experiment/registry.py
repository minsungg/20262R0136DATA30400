"""Append-only experiment registry helpers."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

CSV_FIELDS = [
    "run_id", "experiment_id", "name", "status", "started_at", "finished_at",
    "git_commit", "architecture", "training_method", "Recall@10", "inference_time_sec",
    "training_time_sec", "run_dir",
]


def append_registry(root: Path, record: dict[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "registry.csv"
    jsonl_path = root / "registry.jsonl"
    row = {field: record.get(field, "") for field in CSV_FIELDS}
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\\n")
