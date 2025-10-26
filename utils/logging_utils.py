"""Logging helpers and sensitivity calculations."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
from rich.console import Console
from rich.table import Table

LOGGER = logging.getLogger(__name__)


class JSONLLogger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, payload: Dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")


def compute_sensitivity(prediction: np.ndarray, target: np.ndarray) -> float:
    """Compute a Jacobian-like sensitivity metric between prediction and target."""
    if prediction.size == 0 or target.size == 0:
        return 0.0
    pred_grad = np.gradient(prediction.astype(np.float32))
    target_grad = np.gradient(target.astype(np.float32))
    numerator = sum((pg * tg).sum() for pg, tg in zip(pred_grad, target_grad))
    denominator = sum((tg ** 2).sum() for tg in target_grad) + 1e-8
    score = float(np.clip(numerator / denominator, 0.0, 1.0))
    return score


def render_training_summary(metrics: Dict[str, float]) -> None:
    console = Console()
    table = Table(title="Training Metrics")
    table.add_column("Metric")
    table.add_column("Value")
    for key, value in metrics.items():
        table.add_row(key, f"{value:.4f}")
    console.print(table)
