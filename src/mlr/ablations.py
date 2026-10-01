from __future__ import annotations
from contextlib import contextmanager
from typing import Any, Iterator
import numpy as np
import torch
import torch.nn.functional as F

SECONDS_PER_HOUR = 3600
VARIANTS = ("provisional_sync_all", "mature_richest_only", "mature_independent_regimes")


def diagnostics(loss: torch.Tensor, risks: torch.Tensor, **extra: Any) -> dict[str, Any]:
    return {
        "constraint_loss": float(loss.detach().cpu()),
        "archive_risk": risks.detach().cpu().tolist(),
        "reference_risk": None,
        "violation": None,
        "dual": None,
        "ulc_risk": None,
        **extra,
    }


def optimize(state: Any, loss: torch.Tensor) -> None:
    if state.optimizer is None or state.synth_optimizer is None:
        raise ValueError("Mechanism replay requires both optimizers")
    state.optimizer.zero_grad(set_to_none=True)
    state.synth_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    state.optimizer.step()
    state.synth_optimizer.step()


def all_regime_probability(
    unified_online: Any, state: Any, transformer: Any, arrays: Any, indices: np.ndarray
) -> torch.Tensor:
    if state.synthesizer is None:
        raise ValueError("Mechanism replay requires the MISS synthesizer")
    inputs = unified_online._policy_inputs(arrays, indices, transformer)
    return state.synthesizer(torch.sigmoid(state.model(*inputs))).reshape(-1, 4)


def single_regime_probability(
    state: Any, transformer: Any, arrays: Any, indices: np.ndarray, regime_index: int
) -> torch.Tensor:
    if state.synthesizer is None:
        raise ValueError("Mechanism replay requires the MISS synthesizer")
    device = transformer.device
    numeric = torch.as_tensor(arrays.numeric[indices], device=device)
    categorical = torch.as_tensor(arrays.categorical[indices], device=device)
    group_missing = torch.as_tensor(arrays.group_missing[indices], device=device)
    regimes = torch.full((indices.size,), regime_index, device=device, dtype=torch.long)
    numeric, numeric_missing, categorical, group_missing = transformer.transform(
        numeric, categorical, group_missing, regimes
    )
    head_probability = torch.sigmoid(
        state.model(numeric, numeric_missing, categorical, group_missing, regimes)
    )
    return state.synthesizer(head_probability)


@contextmanager
def mechanism_context(
    unified_online: Any,
    arrays: Any,
    *,
    variant: str,
    provisional_hours: int,
    stream_start_hour: int,
    final_label_horizon_hours: int,
    replay_batch_size: int,
    anchor_window_hours: int,
    replay_every_hours: int,
    replay_steps: int,
    recent_fraction: float,
    recent_window_hours: int,
    seed: int,
    pre_stream_reference_calls: int,
) -> Iterator[dict[str, Any]]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown mechanism variant: {variant}")
    click_ts = np.asarray(arrays.click_ts, dtype=np.int64)
    mature_anchor_end_hour = stream_start_hour - final_label_horizon_hours
    anchor_left_hour = max(0, mature_anchor_end_hour - anchor_window_hours)
    anchor_left = int(np.searchsorted(click_ts, anchor_left_hour * SECONDS_PER_HOUR, side="left"))
    anchor_right = int(
        np.searchsorted(click_ts, mature_anchor_end_hour * SECONDS_PER_HOUR, side="left")
    )
    anchor_pool = np.arange(anchor_left, anchor_right, dtype=np.int64)
    if anchor_pool.size < replay_batch_size:
        raise ValueError("Registered mechanism anchor is smaller than the replay batch")
    stream_left = int(np.searchsorted(click_ts, stream_start_hour * SECONDS_PER_HOUR, side="left"))
    rng = np.random.default_rng(seed + 511_733)
    original = unified_online._mature_replay_step
    stats: dict[str, Any] = {
        "variant": variant,
        "provisional_hours": provisional_hours,
        "pre_stream_reference_calls_expected": pre_stream_reference_calls,
        "pre_stream_reference_calls_observed": 0,
        "eligible_calls": 0,
        "executed_calls": 0,
        "optimizer_steps": 0,
        "anchor_rows": int(anchor_pool.size),
        "anchor_window_hours": anchor_window_hours,
        "recent_fraction": recent_fraction,
        "recent_window_hours": recent_window_hours,
        "replay_steps": replay_steps,
        "replay_every_hours": replay_every_hours,
        "independent_batch_draws": 0,
    }

    def draw(pool: np.ndarray, size: int) -> np.ndarray:
        if size <= 0:
            return np.empty(0, dtype=np.int64)
        return rng.choice(pool, size=size, replace=pool.size < size).astype(np.int64)

    def mixture(current_hour: int) -> tuple[np.ndarray, int]:
        mature_cutoff = (current_hour - final_label_horizon_hours) * SECONDS_PER_HOUR
        recent_right = int(np.searchsorted(click_ts, mature_cutoff, side="right"))
        recent_left_time = (
            current_hour - final_label_horizon_hours - recent_window_hours
        ) * SECONDS_PER_HOUR
        recent_left = max(
            stream_left, int(np.searchsorted(click_ts, recent_left_time, side="left"))
        )
        recent_pool = (
            np.arange(recent_left, recent_right, dtype=np.int64)
            if recent_right > recent_left
            else np.empty(0, dtype=np.int64)
        )
        effective_fraction = recent_fraction if recent_pool.size else 0.0
        recent_n = int(round(replay_batch_size * effective_fraction))
        selected = np.concatenate(
            [draw(anchor_pool, replay_batch_size - recent_n), draw(recent_pool, recent_n)]
        )
        rng.shuffle(selected)
        return selected, int(recent_pool.size)

    def update(
        state: Any, transformer: Any, current_arrays: Any, current_hour: int
    ) -> dict[str, Any]:
        state.model.eval()
        if state.synthesizer is None:
            raise ValueError("Mechanism replay requires a synthesizer")
        state.synthesizer.eval()
        if variant == "mature_independent_regimes":
            risks = []
            recent_rows = []
            for regime_index in range(4):
                selected, pool_rows = mixture(current_hour)
                recent_rows.append(pool_rows)
                probability = single_regime_probability(
                    state, transformer, current_arrays, selected, regime_index
                )
                target = torch.as_tensor(
                    current_arrays.y_final[selected], device=transformer.device, dtype=torch.float32
                )
                risks.append(F.binary_cross_entropy(probability.clamp(1e-7, 1 - 1e-7), target))
            risk_tensor = torch.stack(risks)
            loss = risk_tensor.mean()
            stats["independent_batch_draws"] = int(stats["independent_batch_draws"]) + 4
            same_event = False
        else:
            selected, pool_rows = mixture(current_hour)
            recent_rows = [pool_rows]
            probability = all_regime_probability(
                unified_online, state, transformer, current_arrays, selected
            )
            if variant == "provisional_sync_all":
                cutoff = (
                    current_arrays.click_ts[selected].astype(np.int64)
                    + provisional_hours * SECONDS_PER_HOUR
                )
                target_values = (
                    (current_arrays.pay_ts[selected] >= 0)
                    & (current_arrays.pay_ts[selected] <= cutoff)
                ).astype(np.float32)
            else:
                target_values = current_arrays.y_final[selected].astype(np.float32)
            target = torch.as_tensor(target_values, device=transformer.device)[:, None].expand_as(
                probability
            )
            risk_tensor = F.binary_cross_entropy(
                probability.clamp(1e-7, 1 - 1e-7), target, reduction="none"
            ).mean(dim=0)
            loss = risk_tensor[0] if variant == "mature_richest_only" else risk_tensor.mean()
            same_event = True
        optimize(state, loss)
        return diagnostics(
            loss,
            risk_tensor,
            mechanism_variant=variant,
            target_semantics="provisional_observed_conversion"
            if variant == "provisional_sync_all"
            else "fully_mature_final_label",
            same_event_across_regimes=same_event,
            optimized_regimes=[transformer.regime_names[0]]
            if variant == "mature_richest_only"
            else list(transformer.regime_names),
            current_hour=current_hour,
            recent_pool_rows=recent_rows,
            replay_skipped_by_cadence=False,
        )

    def step(
        state: Any, transformer: Any, current_arrays: Any, archive_batch: np.ndarray
    ) -> dict[str, Any]:
        if int(stats["pre_stream_reference_calls_observed"]) < pre_stream_reference_calls:
            stats["pre_stream_reference_calls_observed"] = (
                int(stats["pre_stream_reference_calls_observed"]) + 1
            )
            return original(state, transformer, current_arrays, archive_batch)
        call_index = int(stats["eligible_calls"])
        stats["eligible_calls"] = call_index + 1
        if call_index % replay_every_hours:
            return {
                "constraint_loss": None,
                "archive_risk": None,
                "reference_risk": None,
                "violation": None,
                "dual": None,
                "ulc_risk": None,
                "mechanism_variant": variant,
                "replay_skipped_by_cadence": True,
            }
        current_hour = stream_start_hour + call_index
        output: dict[str, Any] | None = None
        for _ in range(replay_steps):
            output = update(state, transformer, current_arrays, current_hour)
            stats["optimizer_steps"] = int(stats["optimizer_steps"]) + 1
        stats["executed_calls"] = int(stats["executed_calls"]) + 1
        assert output is not None
        return output

    unified_online._mature_replay_step = step
    try:
        yield stats
    finally:
        unified_online._mature_replay_step = original
