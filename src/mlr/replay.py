from __future__ import annotations
from contextlib import contextmanager
from typing import Any, Iterator
import numpy as np

SECONDS_PER_HOUR = 3600


def skipped_diagnostics() -> dict[str, Any]:
    return {
        "constraint_loss": None,
        "archive_risk": None,
        "reference_risk": None,
        "violation": None,
        "dual": None,
        "ulc_risk": None,
        "replay_skipped_by_cadence": True,
    }


@contextmanager
def tuned_replay_context(
    unified_online: Any,
    arrays: Any,
    *,
    stream_start_hour: int,
    final_label_horizon_hours: int,
    replay_batch_size: int,
    anchor_window_hours: int,
    replay_every_hours: int,
    replay_steps: int,
    recent_fraction: float,
    recent_window_hours: int,
    replay_lr_multiplier: float,
    seed: int,
    pre_stream_reference_calls: int,
) -> Iterator[dict[str, Any]]:
    if replay_every_hours < 1 or replay_steps < 1:
        raise ValueError("Replay cadence and replay steps must be positive")
    if not 0.0 <= recent_fraction <= 1.0:
        raise ValueError("recent_fraction must be in [0, 1]")
    if replay_lr_multiplier <= 0.0:
        raise ValueError("replay_lr_multiplier must be positive")

    click_ts = np.asarray(arrays.click_ts, dtype=np.int64)
    mature_anchor_end_hour = stream_start_hour - final_label_horizon_hours
    anchor_left_hour = max(0, mature_anchor_end_hour - anchor_window_hours)
    anchor_left = int(np.searchsorted(click_ts, anchor_left_hour * SECONDS_PER_HOUR, side="left"))
    anchor_right = int(
        np.searchsorted(click_ts, mature_anchor_end_hour * SECONDS_PER_HOUR, side="left")
    )
    anchor_pool = np.arange(anchor_left, anchor_right, dtype=np.int64)
    if anchor_pool.size < replay_batch_size:
        raise ValueError(
            f"Anchor window has {anchor_pool.size} rows, below batch {replay_batch_size}"
        )

    stream_left = int(np.searchsorted(click_ts, stream_start_hour * SECONDS_PER_HOUR, side="left"))
    rng = np.random.default_rng(seed + 91_733)
    original = unified_online._mature_replay_step
    stats: dict[str, Any] = {
        "pre_stream_reference_calls_expected": pre_stream_reference_calls,
        "pre_stream_reference_calls_observed": 0,
        "eligible_calls": 0,
        "executed_calls": 0,
        "optimizer_steps": 0,
        "anchor_window_hours": anchor_window_hours,
        "anchor_rows": int(anchor_pool.size),
        "recent_rows_last_call": 0,
        "recent_draws": 0,
        "anchor_draws": 0,
        "replay_lr_multiplier": replay_lr_multiplier,
    }

    def sample(pool: np.ndarray, size: int) -> np.ndarray:
        if size <= 0:
            return np.empty(0, dtype=np.int64)
        replace = pool.size < size
        return rng.choice(pool, size=size, replace=replace).astype(np.int64)

    def step(state: Any, transformer: Any, current_arrays: Any, _: np.ndarray) -> dict[str, Any]:
        if int(stats["pre_stream_reference_calls_observed"]) < pre_stream_reference_calls:
            stats["pre_stream_reference_calls_observed"] = (
                int(stats["pre_stream_reference_calls_observed"]) + 1
            )
            # Preserve the ordinary mature-reference fit exactly. It precedes the
            # online stream and is not an MLR trigger.
            return original(state, transformer, current_arrays, _)
        call_index = int(stats["eligible_calls"])
        stats["eligible_calls"] = call_index + 1
        if call_index % replay_every_hours != 0:
            return skipped_diagnostics()

        current_hour = stream_start_hour + call_index
        mature_cutoff = (current_hour - final_label_horizon_hours) * SECONDS_PER_HOUR
        recent_right = int(np.searchsorted(click_ts, mature_cutoff, side="right"))
        recent_left_time = (
            current_hour - final_label_horizon_hours - recent_window_hours
        ) * SECONDS_PER_HOUR
        recent_left = max(
            stream_left,
            int(np.searchsorted(click_ts, recent_left_time, side="left")),
        )
        if recent_right > recent_left:
            recent_pool = np.arange(recent_left, recent_right, dtype=np.int64)
        else:
            recent_pool = np.empty(0, dtype=np.int64)
        stats["recent_rows_last_call"] = int(recent_pool.size)

        effective_recent_fraction = recent_fraction if recent_pool.size else 0.0
        recent_n = int(round(replay_batch_size * effective_recent_fraction))
        anchor_n = replay_batch_size - recent_n
        output: dict[str, Any] | None = None
        for _step_index in range(replay_steps):
            selected = np.concatenate(
                [sample(anchor_pool, anchor_n), sample(recent_pool, recent_n)]
            )
            rng.shuffle(selected)
            # Change only the optimizer step size of online mature replay.  The
            # architecture, loss, data, pre-stream fit, and prediction order stay
            # untouched.  Restore the registered learning rates after every call.
            optimizers = [
                optimizer
                for optimizer in (
                    getattr(state, "optimizer", None),
                    getattr(state, "synth_optimizer", None),
                )
                if optimizer is not None
            ]
            original_lrs = [
                [float(group["lr"]) for group in optimizer.param_groups] for optimizer in optimizers
            ]
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    group["lr"] = float(group["lr"]) * replay_lr_multiplier
            try:
                output = original(state, transformer, current_arrays, selected)
            finally:
                for optimizer, learning_rates in zip(optimizers, original_lrs):
                    for group, learning_rate in zip(optimizer.param_groups, learning_rates):
                        group["lr"] = learning_rate
            stats["optimizer_steps"] += 1
            stats["recent_draws"] += recent_n
            stats["anchor_draws"] += anchor_n
        stats["executed_calls"] += 1
        assert output is not None
        output["replay_skipped_by_cadence"] = False
        output["tuned_replay_current_hour"] = current_hour
        output["tuned_replay_recent_pool_rows"] = int(recent_pool.size)
        return output

    unified_online._mature_replay_step = step
    try:
        yield stats
    finally:
        unified_online._mature_replay_step = original
