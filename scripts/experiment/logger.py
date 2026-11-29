"""Logging and artifact helpers for experiment runs."""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Iterable


def setup_run_logger(run_dir: Path, run_id: str) -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"experiment.{run_id}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(run_dir / "log.txt", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
        f.write("\\n")


def write_predictions(path: Path, predictions: dict, scores: dict | None = None) -> None:
    """Write ranked predictions as query_id, rank, item_id, score (score optional)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    scores = scores or {}
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "rank", "item_id", "score"])
        for qid, items in predictions.items():
            query_scores = scores.get(qid, [])
            for rank, item_id in enumerate(items, start=1):
                score = query_scores[rank - 1] if rank - 1 < len(query_scores) else ""
                writer.writerow([qid, rank, item_id, score])


def write_rows_csv(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
