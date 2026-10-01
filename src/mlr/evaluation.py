"""Evaluate all four access views on an explicit half-open time interval."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

REGIMES = ("all_fields", "drop_block_5", "drop_blocks_4_5", "core_block")


def metrics(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if y.ndim != 1 or p.shape != y.shape or not y.size:
        raise ValueError("Labels and probabilities must be aligned, nonempty vectors")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected binary labels and finite probabilities in [0, 1]")
    p = np.clip(p, 1e-7, 1 - 1e-7)
    both = np.unique(y).size == 2
    return {
        "log_loss": float(np.mean(-(y * np.log(p) + (1 - y) * np.log1p(-p)))),
        "brier": float(np.mean((p - y) ** 2)),
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "pr_auc": float(average_precision_score(y, p)) if both else None,
    }


def evaluate(path: Path, start: int, end: int):
    if start >= end:
        raise ValueError("start must precede end")
    with np.load(path, allow_pickle=False) as arrays:
        y = arrays["y_true"]
        p = arrays["probability"]
        hour = arrays["click_hour"]
    if p.shape != (len(y), 4) or hour.shape != y.shape:
        raise ValueError("Expected aligned labels, clock and four-column probability matrix")
    mask = (hour >= start) & (hour < end)
    if not mask.any():
        raise ValueError("No predictions in the requested interval")
    rows = [{"regime": name, **metrics(y[mask], p[mask, i])} for i, name in enumerate(REGIMES)]
    worst = max(rows, key=lambda row: row["log_loss"])
    return {
        "interval": [start, end],
        "rows": int(mask.sum()),
        "positives": int(y[mask].sum()),
        "by_regime": rows,
        "worst_logloss_regime": worst,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = evaluate(
        args.predictions, config["evaluation"]["start_hour"], config["evaluation"]["end_hour"]
    )
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
