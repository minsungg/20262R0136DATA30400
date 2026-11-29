"""Run lifecycle and metadata management. Model checkpoints/embeddings are intentionally not saved."""
from __future__ import annotations

import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .logger import setup_run_logger, write_json, write_predictions
from .registry import append_registry


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unavailable"


class ExperimentRun:
    """Create a run folder, log lifecycle events, and persist config/metrics/predictions."""
    def __init__(self, config: dict[str, Any], experiment_root: str | Path = "experiments"):
        self.config = dict(config)
        self.root = Path(experiment_root)
        self.runs_root = self.root / "runs"
        self.started_at = _now()
        self.start_clock = time.perf_counter()
        exp_id = str(self.config.get("experiment_id", "EXP"))
        name = str(self.config.get("name", self.config.get("model", "experiment"))).replace(" ", "_")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{stamp}_{exp_id}_{name}_{uuid.uuid4().hex[:6]}"
        self.run_dir = self.runs_root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.logger = setup_run_logger(self.run_dir, self.run_id)
        self.record = {
            "run_id": self.run_id, "experiment_id": exp_id, "name": name,
            "status": "running", "started_at": self.started_at,
            "git_commit": _git_commit(), "run_dir": str(self.run_dir),
            "architecture": self.config.get("architecture", ""),
            "training_method": self.config.get("training_method", ""),
        }
        self.config["run_id"] = self.run_id
        self.config["git_commit"] = self.record["git_commit"]
        self.config["started_at"] = self.started_at
        write_json(self.run_dir / "config.json", self.config)
        self.logger.info("Experiment started | run_id=%s", self.run_id)
        self.logger.info("Configuration snapshot written")
        append_registry(self.root, self.record)

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        self.record.update(metrics)
        write_json(self.run_dir / "metrics.json", metrics)
        self.logger.info("Metrics: %s", metrics)

    def save_predictions(self, predictions: dict, scores: dict | None = None) -> Path:
        path = self.run_dir / "predictions.csv"
        write_predictions(path, predictions, scores)
        self.logger.info("Predictions saved: %s", path)
        return path

    def finish(self, status: str = "completed", error: str | None = None) -> None:
        if self.record.get("finished_at"):
            return
        self.record["status"] = status
        self.record["finished_at"] = _now()
        self.record["elapsed_sec"] = round(time.perf_counter() - self.start_clock, 3)
        if error:
            self.record["error"] = error
            self.logger.exception("Experiment failed: %s", error)
        else:
            self.logger.info("Experiment finished | status=%s | elapsed_sec=%s", status, self.record["elapsed_sec"])
        write_json(self.run_dir / "summary.json", self.record)
        append_registry(self.root, self.record)
        for handler in list(self.logger.handlers):
            handler.flush()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is not None:
            self.finish(status="failed", error=str(exc))
        else:
            self.finish()
        return False
