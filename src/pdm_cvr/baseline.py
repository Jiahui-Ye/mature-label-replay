from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def expected_calibration_error(y_true: np.ndarray, probability: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ids = np.clip(np.digitize(probability, edges, right=True) - 1, 0, bins - 1)
    result = 0.0
    for index in range(bins):
        mask = ids == index
        if mask.any():
            result += mask.mean() * abs(y_true[mask].mean() - probability[mask].mean())
    return float(result)


def prediction_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    clipped = np.clip(probability, 1e-7, 1 - 1e-7)
    return {
        "roc_auc": float(roc_auc_score(y_true, clipped)),
        "pr_auc": float(average_precision_score(y_true, clipped)),
        "log_loss": float(log_loss(y_true, clipped)),
        "brier": float(brier_score_loss(y_true, clipped)),
        "ece": expected_calibration_error(y_true, clipped),
        "prediction_mean": float(clipped.mean()),
        "label_mean": float(y_true.mean()),
    }
