"""Run one archived method group and seed on a compact event stream."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import importlib
import json
from pathlib import Path
import platform
import time

import numpy as np

METHODS = {"archive_wait120", "archive_fnw", "archive_ddfm", "archive_miss", "mature_replay"}


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    p = config["protocol"]
    if not 0 < p["archive_train_end_hour"] < p["stream_start_hour"] < p["locked_test_end_hour"]:
        raise ValueError("Expected pretraining < stream start < stream end")
    if (
        not p["stream_start_hour"]
        <= config["evaluation"]["start_hour"]
        < config["evaluation"]["end_hour"]
        <= p["locked_test_end_hour"]
    ):
        raise ValueError("Evaluation interval lies outside the stream")
    if not isinstance(config["execution_groups"], dict) or not config["execution_groups"]:
        raise ValueError("Missing execution groups")
    for group in config["execution_groups"].values():
        if not group or len(group) != len(set(group)) or not set(group) <= METHODS:
            raise ValueError("Invalid or duplicate methods in an execution group")
    if config["architecture"] != [192, 96]:
        raise ValueError("The archived architecture is 192-96")
    replay = config.get("replay")
    if replay:
        if any(
            replay[k] <= 0
            for k in (
                "replay_batch_size",
                "anchor_window_hours",
                "replay_every_hours",
                "replay_steps",
                "recent_window_hours",
                "replay_lr_multiplier",
            )
        ):
            raise ValueError(
                "Replay sizes, intervals and learning-rate multiplier must be positive"
            )
        if not 0 <= replay["recent_fraction"] <= 1:
            raise ValueError("recent_fraction must lie in [0, 1]")
    return config


@contextmanager
def source_profile(name: str, methods: list[str]):
    from pdm_cvr import architecture_override

    module_name = "unified_online"
    if name == "sponsored":
        external = set(methods) <= {"archive_wait120", "archive_fnw", "archive_ddfm"}
        module_name = "sponsored_baselines" if external else "sponsored_mlr"
        if len(methods) != 1:
            raise ValueError("Sponsored Search uses one method per process")
    elif name != "current":
        raise ValueError(f"Unknown source profile: {name}")
    engine = importlib.import_module(f"pdm_cvr.{module_name}")
    original = architecture_override.unified_online
    architecture_override.unified_online = engine
    try:
        yield engine, architecture_override.run_unified_with_architecture
    finally:
        architecture_override.unified_online = original


def run(config: dict, compact: Path, output: Path, group: str, seed: int, device: str) -> dict:
    import torch
    from pdm_cvr.online import load_stream_arrays
    from .replay import tuned_replay_context
    from .ablations import VARIANTS, mechanism_context

    if group not in config["execution_groups"]:
        raise ValueError(f"Choose a group from {list(config['execution_groups'])}")
    if seed not in config["seeds"]:
        raise ValueError(f"Choose a seed from {config['seeds']}")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu for a small test")
    run_dir = output / config.get("suite", "main") / config["dataset"] / group / f"seed_{seed}"
    if run_dir.exists():
        raise FileExistsError(f"Refusing to reuse an existing run directory: {run_dir}")
    run_dir.mkdir(parents=True)
    protocol = config["protocol"]
    training = config["training"]
    replay = config.get("replay")
    methods = config["execution_groups"][group]
    with source_profile(config["source_profile"], methods) as (engine, runner):
        context = nullcontext({})
        if replay and methods == ["mature_replay"]:
            arrays = load_stream_arrays(compact)
            n_pretrain = int(
                np.searchsorted(
                    arrays.click_ts.astype(np.int64), protocol["archive_train_end_hour"] * 3600
                )
            )
            pre_calls = (
                (n_pretrain + training["batch_size"] - 1) // training["batch_size"]
            ) * training["reference_epochs"]
            kwargs = dict(
                stream_start_hour=protocol["stream_start_hour"],
                final_label_horizon_hours=protocol["final_label_horizon_hours"],
                **replay,
                seed=seed,
                pre_stream_reference_calls=pre_calls,
            )
            if group in VARIANTS:
                kwargs.pop("replay_lr_multiplier")
                context = mechanism_context(
                    engine,
                    arrays,
                    variant=group,
                    provisional_hours=config["provisional_hours"],
                    **kwargs,
                )
            else:
                context = tuned_replay_context(engine, arrays, **kwargs)
        started = time.perf_counter()
        with context as replay_stats:
            result = runner(
                compact,
                run_dir,
                hidden_dimensions=tuple(config["architecture"]),
                methods=methods,
                archive_train_end_hour=protocol["archive_train_end_hour"],
                stream_start_hour=protocol["stream_start_hour"],
                end_hour=protocol["locked_test_end_hour"],
                correction_horizon_hours=protocol["correction_horizon_hours"],
                wait_hours=tuple(protocol["wait_hours"]),
                **training,
                replay_batch_size=replay["replay_batch_size"]
                if replay
                else config["replay_batch_size"],
                seed=seed,
                device_name=device,
            )
        report = {
            "config": config,
            "group": group,
            "seed": seed,
            "replay_stats": replay_stats,
            "elapsed_seconds": time.perf_counter() - started,
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            "source_sha256": hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest(),
        }
        (run_dir / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        result["release_run"] = report
        (run_dir / f"unified_summary_seed_{seed}.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    return {"output": str(run_dir), "group": group, "seed": seed, "rows": result["rows"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = load_config(args.config)
    print(
        json.dumps(
            run(config, args.compact, args.output, args.group, args.seed, args.device), indent=2
        )
    )


if __name__ == "__main__":
    main()
