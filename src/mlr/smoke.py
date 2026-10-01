"""Generate a small synthetic stream and exercise the CPU training path."""

import argparse
import json
from pathlib import Path
import numpy as np


def make_compact(directory: Path, seed=7):
    directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    groups = [f"block_{i}" for i in range(1, 6)]
    metadata = {
        "numeric_names": ["time", "history"],
        "numeric_group_ids": [0, 1],
        "numeric_means": [0.0, 0.0],
        "numeric_standard_deviations": [1.0, 1.0],
        "categorical_names": ["category", "item", "user"],
        "categorical_group_ids": [2, 3, 4],
        "categorical_buckets": [8, 12, 16],
        "group_order": groups,
        "privacy_regimes": {
            "all_fields": groups,
            "drop_block_5": groups[:4],
            "drop_blocks_4_5": groups[:3],
            "core_block": groups[:1],
        },
    }
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    for day in range(1, 31):
        n = 8
        click = (day - 1) * 3600 + np.arange(n, dtype=np.int32) * 400
        label = (np.arange(n) % 3 == 0).astype(np.uint8)
        pay = np.where(label, click + 1800, -1).astype(np.int32)
        np.savez_compressed(
            directory / f"day_{day:02d}.npz",
            numeric=rng.normal(size=(n, 2)).astype(np.float32),
            categorical=np.column_stack(
                [rng.integers(1, b + 1, size=n) for b in [8, 12, 16]]
            ).astype(np.int32),
            group_missing=np.zeros((n, 5), dtype=np.float32),
            y_final=label,
            y_observed=label,
        )
        np.savez_compressed(directory / f"day_{day:02d}_timing.npz", click_ts=click, pay_ts=pay)
    return directory


def smoke_config():
    return {
        "dataset": "synthetic",
        "architecture": [192, 96],
        "seeds": [7],
        "source_profile": "current",
        "protocol": {
            "archive_train_end_hour": 4,
            "stream_start_hour": 12,
            "development_end_hour": 14,
            "locked_test_end_hour": 16,
            "final_label_horizon_hours": 2,
            "correction_horizon_hours": 2,
            "wait_hours": [1, 2],
        },
        "training": {
            "batch_size": 16,
            "learning_rate": 0.0005,
            "correction_epochs": 1,
            "pretrain_epochs": 1,
            "reference_epochs": 1,
            "ulc_weight": 0.0,
            "smooth_temperature": 0.02,
            "macpd_weight": 0.0,
            "macpd_temperature": 2.0,
        },
        "replay": {
            "replay_batch_size": 8,
            "anchor_window_hours": 4,
            "replay_every_hours": 1,
            "replay_steps": 1,
            "recent_fraction": 0.5,
            "recent_window_hours": 4,
            "replay_lr_multiplier": 1.0,
        },
        "evaluation": {"start_hour": 14, "end_hour": 16},
        "execution_groups": {
            "MLR": ["mature_replay"],
            "MISS": ["archive_miss"],
            "baselines": ["archive_wait120", "archive_fnw", "archive_ddfm"],
        },
    }


def main():
    import torch

    from .experiment import run
    from .evaluation import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    compact = make_compact(args.output / "compact")
    result = run(smoke_config(), compact, args.output / "runs", "MLR", 7, "cpu")
    scored = evaluate(Path(result["output"]) / "predictions_mature_replay_seed_7.npz", 14, 16)
    print(json.dumps({"run": result, "evaluation": scored}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
