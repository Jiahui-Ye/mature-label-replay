from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .baseline import prediction_metrics
from .compact import load_compact_metadata
from .joint_neural import MaskTransformer
from .online import (
    DEFAULT_WAIT_HOURS,
    SECONDS_PER_HOUR,
    OnlineState,
    PolicyMultiHeadModel,
    StreamArrays,
    _event_payload,
    _make_state,
    _policy_inputs,
    _predict,
    _safe_metrics,
    _train_ddfm_auxiliary,
    _train_ddfm_events,
    _train_head_events,
    _train_synth_events,
    interval_from_sorted,
    load_stream_arrays,
    window_arrivals,
)


UNIFIED_METHODS = (
    "archive_wait120",
    "archive_fnw",
    "archive_ddfm",
    "archive_miss",
    "event_dro",
    "miss_ulc",
    "mature_replay",
    "robust_mature_replay",
    "safe_mature_teacher",
    "mature_constraint",
    "unified_ulc_miss",
    "unified_ulc_miss_macpd",
    "unified_mature_transport",
    "unified_ulc_miss_shared",
)

EXTERNAL_METHODS = ("archive_wait120", "archive_fnw", "archive_ddfm")
ULC_METHODS = (
    "miss_ulc",
    "unified_ulc_miss",
    "unified_ulc_miss_macpd",
    "unified_mature_transport",
    "unified_ulc_miss_shared",
)
CONSTRAINT_METHODS = (
    "mature_constraint",
    "unified_ulc_miss",
    "unified_ulc_miss_macpd",
    "unified_ulc_miss_shared",
)
SOFT_REGULARIZER_METHODS = ("unified_mature_transport",)
MACPD_METHODS = ("unified_ulc_miss_macpd", "unified_mature_transport")
SAFE_TEACHER_METHODS = ("safe_mature_teacher",)


def ulc_soft_targets(
    observed: torch.Tensor,
    hidden_positive_probability: torch.Tensor,
) -> torch.Tensor:
    """Policy-specific final-label expectation for a semi-mature cohort."""

    return observed[:, None] + (1.0 - observed[:, None]) * hidden_positive_probability


def smooth_worst(risks: torch.Tensor, temperature: float) -> torch.Tensor:
    """A normalized smooth maximum that equals the risk for equal groups."""

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return temperature * (
        torch.logsumexp(risks / temperature, dim=0) - math.log(risks.numel())
    )


def accept_safe_teacher_candidate(
    baseline_risks: torch.Tensor,
    candidate_risks: torch.Tensor,
    *,
    tolerance: float = 0.0,
) -> bool:
    """Accept a teacher step only when mature-label guard risk does not worsen.

    The actual worst regime and the mean across regimes must both satisfy the
    guard.  This prevents an improvement in easy views from hiding damage to a
    feature-missing view.
    """

    if tolerance < 0:
        raise ValueError("safe gate tolerance must be non-negative")
    if baseline_risks.ndim != 1 or candidate_risks.ndim != 1:
        raise ValueError("safe gate risks must be one-dimensional")
    if baseline_risks.shape != candidate_risks.shape or baseline_risks.numel() == 0:
        raise ValueError("safe gate risks must have the same non-empty shape")
    if not torch.isfinite(baseline_risks).all() or not torch.isfinite(candidate_risks).all():
        return False
    worst_safe = candidate_risks.max() <= baseline_risks.max() + tolerance
    mean_safe = candidate_risks.mean() <= baseline_risks.mean() + tolerance
    return bool((worst_safe & mean_safe).item())


def sample_disjoint_positions(
    population_size: int,
    excluded: np.ndarray,
    sample_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample without replacement from the complement without materializing it."""

    excluded_sorted = np.unique(np.asarray(excluded, dtype=np.int64))
    if population_size <= 0 or sample_size <= 0:
        raise ValueError("Population and safe guard sample sizes must be positive")
    if excluded_sorted.size and (
        excluded_sorted[0] < 0 or excluded_sorted[-1] >= population_size
    ):
        raise ValueError("Excluded position is outside the population")
    available = population_size - excluded_sorted.size
    if sample_size > available:
        raise ValueError("Safe guard sample exceeds the replay complement")

    ranks = rng.choice(available, size=sample_size, replace=False).astype(
        np.int64, copy=False
    )
    positions = ranks.copy()
    while True:
        shifted = ranks + np.searchsorted(excluded_sorted, positions, side="right")
        if np.array_equal(shifted, positions):
            return positions
        positions = shifted


def recent_fully_mature_guard_pool(
    click_ts: np.ndarray,
    *,
    stream_cutoff: int,
    hour_start: int,
    horizon_seconds: int,
    recent_hours: int,
) -> np.ndarray:
    """Return recent stream rows whose full outcome horizon is observable now."""

    fully_mature_end = hour_start - horizon_seconds
    guard_start = max(
        stream_cutoff,
        fully_mature_end - recent_hours * SECONDS_PER_HOUR,
    )
    return interval_from_sorted(
        click_ts,
        guard_start,
        fully_mature_end + 1,
    )


def prediction_logit_mean_shift(
    reference_probability: np.ndarray,
    current_probability: np.ndarray,
) -> float:
    """Maximum regime-wise shift between mean prediction logits."""

    if reference_probability.ndim != 2 or current_probability.ndim != 2:
        raise ValueError("Prediction shift inputs must be two-dimensional")
    if reference_probability.shape[1] != current_probability.shape[1]:
        raise ValueError("Prediction shift inputs must have the same regimes")
    if reference_probability.shape[0] == 0 or current_probability.shape[0] == 0:
        raise ValueError("Prediction shift inputs must be non-empty")
    reference_mean = np.clip(reference_probability.mean(axis=0), 1e-7, 1 - 1e-7)
    current_mean = np.clip(current_probability.mean(axis=0), 1e-7, 1 - 1e-7)
    reference_logit = np.log(reference_mean) - np.log1p(-reference_mean)
    current_logit = np.log(current_mean) - np.log1p(-current_mean)
    return float(np.max(np.abs(current_logit - reference_logit)))


def maturity_regularized_loss(
    mature_view_risks: torch.Tensor,
    semi_mature_risks: torch.Tensor | None,
    *,
    mature_view_weight: float,
    semi_mature_weight: float,
    temperature: float,
) -> torch.Tensor:
    """Single-level soft objective for mature-view and semi-mature risks."""

    if mature_view_weight < 0 or semi_mature_weight < 0:
        raise ValueError("risk weights must be non-negative")
    loss = mature_view_weight * smooth_worst(mature_view_risks, temperature)
    if semi_mature_risks is not None and semi_mature_weight > 0:
        loss = loss + semi_mature_weight * smooth_worst(semi_mature_risks, temperature)
    return loss


def correction_targets_by_mode(
    probability: torch.Tensor,
    mode: str,
    *,
    shared_regime_index: int = -1,
) -> torch.Tensor:
    """Return policy-conditioned corrections or one correction shared by all policies."""

    if mode == "policy_conditioned":
        return probability
    if mode == "shared_core":
        shared = probability[:, shared_regime_index].unsqueeze(1)
        return shared.expand_as(probability)
    raise ValueError(f"Unknown correction target mode: {mode}")


def softened_probability(probability: torch.Tensor, temperature: float) -> torch.Tensor:
    """Apply temperature scaling to probabilities without rebuilding logits."""

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    clipped = probability.clamp(1e-7, 1 - 1e-7)
    return torch.sigmoid(torch.logit(clipped) / temperature)


def binary_kl(
    teacher_probability: torch.Tensor,
    student_probability: torch.Tensor,
) -> torch.Tensor:
    """Elementwise KL(Bernoulli(teacher) || Bernoulli(student))."""

    teacher = teacher_probability.clamp(1e-7, 1 - 1e-7)
    student = student_probability.clamp(1e-7, 1 - 1e-7)
    return teacher * (torch.log(teacher) - torch.log(student)) + (1.0 - teacher) * (
        torch.log1p(-teacher) - torch.log1p(-student)
    )


def macpd_policy_risks(
    student_probability: torch.Tensor,
    teacher_probability: torch.Tensor,
    *,
    temperature: float,
    include_full_view: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Confidence-weighted mature-teacher risk over selected observation views."""

    if student_probability.ndim != 2 or student_probability.shape[1] < 2:
        raise ValueError("student_probability must contain full and partial policy columns")
    teacher = teacher_probability.reshape(-1, 1)
    if teacher.shape[0] != student_probability.shape[0]:
        raise ValueError("teacher and student batch sizes must match")
    teacher_soft = softened_probability(teacher, temperature)
    selected_probability = student_probability if include_full_view else student_probability[:, 1:]
    student_soft = softened_probability(selected_probability, temperature)
    entropy = -teacher * torch.log(teacher.clamp_min(1e-7)) - (1.0 - teacher) * torch.log(
        (1.0 - teacher).clamp_min(1e-7)
    )
    confidence = (1.0 - entropy / math.log(2.0)).clamp(0.0, 1.0)
    divergence = binary_kl(teacher_soft.expand_as(student_soft), student_soft)
    weighted = confidence * divergence * (temperature**2)
    risks = weighted.sum(dim=0) / confidence.sum().clamp_min(1e-7)
    return risks, confidence.mean()


def _process_rss_bytes() -> int | None:
    """Read the current process resident memory when psutil is available."""

    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.Process(os.getpid()).memory_info().rss)


def _cuda_peak_allocated_bytes(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    try:
        return int(torch.cuda.max_memory_allocated(device))
    except (AttributeError, RuntimeError):
        return None


def _policy_probability(
    model: PolicyMultiHeadModel,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    indices: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    output = np.empty((indices.size, 4), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, indices.size, batch_size):
            batch = indices[start : start + batch_size]
            inputs = _policy_inputs(arrays, batch, transformer)
            output[start : start + batch.size] = (
                torch.sigmoid(model(*inputs)[:, 0]).reshape(-1, 4).cpu().numpy()
            )
    return output


def _fit_ulc_correction(
    metadata: dict[str, Any],
    transformer: MaskTransformer,
    arrays: StreamArrays,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    *,
    horizon_seconds: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    rng: np.random.Generator,
) -> tuple[PolicyMultiHeadModel, dict[str, Any]]:
    device = transformer.device
    model = PolicyMultiHeadModel(
        metadata["categorical_buckets"], len(metadata["numeric_names"]), 1
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    train_delay = arrays.pay_ts[train_indices].astype(np.int64) - arrays.click_ts[train_indices]
    observed = (arrays.pay_ts[train_indices] >= 0) & (train_delay <= horizon_seconds)
    correction_indices = train_indices[~observed]
    targets = arrays.y_final[correction_indices].astype(np.float32)
    for _ in range(epochs):
        order = rng.permutation(correction_indices.size)
        model.train()
        for start in range(0, order.size, batch_size):
            selected = order[start : start + batch_size]
            inputs = _policy_inputs(arrays, correction_indices[selected], transformer)
            logits = model(*inputs)[:, 0].reshape(-1, 4)
            target = torch.as_tensor(targets[selected], device=device)[:, None].expand_as(logits)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    validation_delay = (
        arrays.pay_ts[validation_indices].astype(np.int64)
        - arrays.click_ts[validation_indices].astype(np.int64)
    )
    validation_observed = (
        (arrays.pay_ts[validation_indices] >= 0)
        & (validation_delay <= horizon_seconds)
    )
    validation_unobserved = validation_indices[~validation_observed]
    probability = _policy_probability(
        model, transformer, arrays, validation_unobserved, batch_size=batch_size
    )
    y_true = arrays.y_final[validation_unobserved]
    diagnostics: dict[str, Any] = {
        "train_unobserved_rows": int(correction_indices.size),
        "train_hidden_positives": int(targets.sum()),
        "train_hidden_positive_rate": float(targets.mean()),
        "validation_unobserved_rows": int(validation_unobserved.size),
        "validation_hidden_positive_rate": float(y_true.mean()),
        "by_regime": {},
    }
    for regime_index, regime in enumerate(transformer.regime_names):
        diagnostics["by_regime"][regime] = _safe_metrics(
            y_true, probability[:, regime_index]
        )
    model.eval()
    return model, diagnostics


def _pretrain_archive_miss(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    archive_indices: np.ndarray,
    wait_seconds: list[int],
    *,
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
    group_dro_step_size: float,
) -> None:
    archive_positive = archive_indices[arrays.pay_ts[archive_indices] >= 0]
    archive_delay = (
        arrays.pay_ts[archive_positive].astype(np.int64)
        - arrays.click_ts[archive_positive].astype(np.int64)
    )
    for head, wait in enumerate(wait_seconds):
        arrival = arrays.click_ts[archive_indices].astype(np.int64) + wait
        wait_labels = (
            (arrays.pay_ts[archive_indices] >= 0)
            & (arrays.pay_ts[archive_indices] <= arrival)
        ).astype(np.float32)
        corrections = archive_positive[archive_delay > wait]
        indices, labels = _event_payload(
            [archive_indices, corrections],
            [wait_labels, np.ones(corrections.size)],
        )
        for _ in range(epochs):
            _train_head_events(
                state,
                transformer,
                arrays,
                indices,
                labels,
                head=head,
                batch_size=batch_size,
                rng=rng,
                group_dro_step_size=group_dro_step_size,
            )

    longest = wait_seconds[-1]
    longest_arrival = arrays.click_ts[archive_indices].astype(np.int64) + longest
    not_converted_by_longest = (
        (arrays.pay_ts[archive_indices] < 0)
        | (arrays.pay_ts[archive_indices] > longest_arrival)
    )
    negative_indices = archive_indices[not_converted_by_longest]
    synth_indices, synth_labels = _event_payload(
        [archive_positive, negative_indices],
        [np.ones(archive_positive.size), np.zeros(negative_indices.size)],
    )
    for _ in range(epochs):
        _train_synth_events(
            state,
            transformer,
            arrays,
            synth_indices,
            synth_labels,
            batch_size=batch_size,
            rng=rng,
            group_dro_step_size=group_dro_step_size,
        )


def _pretrain_archive_wait(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    archive_indices: np.ndarray,
    *,
    wait_seconds: int,
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
    group_dro_step_size: float,
) -> None:
    """Fit the standard fixed-wait baseline on the fully matured archive."""

    arrival = arrays.click_ts[archive_indices].astype(np.int64) + wait_seconds
    labels = (
        (arrays.pay_ts[archive_indices] >= 0)
        & (arrays.pay_ts[archive_indices] <= arrival)
    ).astype(np.float32)
    for _ in range(epochs):
        _train_head_events(
            state,
            transformer,
            arrays,
            archive_indices,
            labels,
            head=0,
            batch_size=batch_size,
            rng=rng,
            group_dro_step_size=group_dro_step_size,
        )


def _pretrain_archive_fnw(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    archive_indices: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
    group_dro_step_size: float,
) -> None:
    """Fit FNW with click-time negatives and all matured positive corrections."""

    positives = archive_indices[arrays.pay_ts[archive_indices] >= 0]
    indices, labels = _event_payload(
        [archive_indices, positives],
        [np.zeros(archive_indices.size), np.ones(positives.size)],
    )
    for _ in range(epochs):
        _train_head_events(
            state,
            transformer,
            arrays,
            indices,
            labels,
            head=0,
            batch_size=batch_size,
            rng=rng,
            loss_name="fnw",
            group_dro_step_size=group_dro_step_size,
        )


def _pretrain_archive_ddfm(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    archive_indices: np.ndarray,
    *,
    cut_seconds: int,
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
    group_dro_step_size: float,
) -> None:
    """Fit causal DDFM using only final outcomes from the matured archive."""

    final_positive = arrays.pay_ts[archive_indices] >= 0
    delay = arrays.pay_ts[archive_indices].astype(np.int64) - arrays.click_ts[
        archive_indices
    ].astype(np.int64)
    _train_ddfm_auxiliary(
        state,
        transformer,
        arrays,
        archive_indices,
        true_negative=(~final_positive).astype(np.float32),
        delayed_positive=(final_positive & (delay > cut_seconds)).astype(np.float32),
        epochs=epochs,
        batch_size=batch_size,
        rng=rng,
    )

    cut_labels = (final_positive & (delay <= cut_seconds)).astype(np.float32)
    corrections = archive_indices[final_positive & (delay > cut_seconds)]
    real_negatives = archive_indices[~final_positive]
    indices, labels = _event_payload(
        [archive_indices, corrections, real_negatives],
        [cut_labels, np.ones(corrections.size), np.zeros(real_negatives.size)],
    )
    _, delay_labels = _event_payload(
        [archive_indices, corrections, real_negatives],
        [
            np.zeros(archive_indices.size),
            np.ones(corrections.size),
            np.ones(real_negatives.size),
        ],
    )
    for _ in range(epochs):
        _train_ddfm_events(
            state,
            transformer,
            arrays,
            indices,
            labels,
            delay_labels,
            batch_size=batch_size,
            rng=rng,
            group_dro_step_size=group_dro_step_size,
        )


def _stream_events(
    arrays: StreamArrays,
    pay_order: np.ndarray,
    pay_sorted: np.ndarray,
    cutoff: int,
    start: int,
    end: int,
    wait_seconds: list[int],
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    pay_indices = interval_from_sorted(pay_sorted, start, end, order=pay_order)
    pay_indices = pay_indices[arrays.click_ts[pay_indices] >= cutoff]
    pay_delay = arrays.pay_ts[pay_indices].astype(np.int64) - arrays.click_ts[pay_indices]
    head_events: list[tuple[np.ndarray, np.ndarray]] = []
    for wait in wait_seconds:
        wait_indices, wait_labels = window_arrivals(
            arrays.click_ts, arrays.pay_ts, wait, start, end
        )
        stream_mask = arrays.click_ts[wait_indices] >= cutoff
        wait_indices = wait_indices[stream_mask]
        wait_labels = wait_labels[stream_mask]
        corrections = pay_indices[pay_delay > wait]
        head_events.append(
            _event_payload(
                [wait_indices, corrections],
                [wait_labels, np.ones(corrections.size)],
            )
        )
    longest_indices, longest_labels = head_events[-1][0], head_events[-1][1]
    # Only the first part of the longest-head payload corresponds to wait events.
    pure_longest_indices, pure_longest_labels = window_arrivals(
        arrays.click_ts, arrays.pay_ts, wait_seconds[-1], start, end
    )
    stream_mask = arrays.click_ts[pure_longest_indices] >= cutoff
    pure_longest_indices = pure_longest_indices[stream_mask]
    pure_longest_labels = pure_longest_labels[stream_mask]
    negatives = pure_longest_indices[pure_longest_labels == 0]
    synth_indices, synth_labels = _event_payload(
        [pay_indices, negatives],
        [np.ones(pay_indices.size), np.zeros(negatives.size)],
    )
    return head_events, synth_indices, synth_labels


def _constraint_step(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    archive_batch: np.ndarray,
    reference_probability: np.ndarray,
    semi_mature_indices: np.ndarray,
    correction_model: PolicyMultiHeadModel,
    dual: torch.Tensor,
    *,
    horizon_seconds: int,
    constraint_slack: float,
    dual_learning_rate: float,
    dual_max: float,
    ulc_weight: float,
    smooth_temperature: float,
    batch_size: int,
    correction_target_mode: str,
    macpd_teacher_probability: np.ndarray | None = None,
    macpd_weight: float = 0.0,
    macpd_temperature: float = 2.0,
    macpd_include_full_view: bool = False,
) -> dict[str, Any]:
    if state.synthesizer is None or state.synth_optimizer is None:
        raise ValueError("The unified method requires a MISS synthesizer")
    device = transformer.device
    state.model.eval()
    state.synthesizer.eval()
    archive_inputs = _policy_inputs(arrays, archive_batch, transformer)
    archive_probability = state.synthesizer(torch.sigmoid(state.model(*archive_inputs))).reshape(-1, 4)
    archive_target = torch.as_tensor(
        arrays.y_final[archive_batch], device=device, dtype=torch.float32
    )[:, None].expand_as(archive_probability)
    archive_risk = F.binary_cross_entropy(
        archive_probability.clamp(1e-7, 1 - 1e-7), archive_target, reduction="none"
    ).mean(dim=0)
    reference = torch.as_tensor(reference_probability, device=device, dtype=torch.float32)
    reference_risk = F.binary_cross_entropy(
        reference.clamp(1e-7, 1 - 1e-7), archive_target, reduction="none"
    ).mean(dim=0)
    violation = archive_risk - reference_risk - constraint_slack
    with torch.no_grad():
        dual.add_(dual_learning_rate * violation.detach()).clamp_(0.0, dual_max)

    primal = torch.sum(dual.detach() * archive_risk)
    macpd_risk: torch.Tensor | None = None
    macpd_confidence: torch.Tensor | None = None
    if macpd_teacher_probability is not None and macpd_weight > 0:
        teacher_probability = torch.as_tensor(
            macpd_teacher_probability, device=device, dtype=torch.float32
        )
        macpd_risks, macpd_confidence = macpd_policy_risks(
            archive_probability,
            teacher_probability,
            temperature=macpd_temperature,
            include_full_view=macpd_include_full_view,
        )
        macpd_risk = smooth_worst(macpd_risks, smooth_temperature)
        primal = primal + macpd_weight * macpd_risk
    ulc_risk: torch.Tensor | None = None
    if semi_mature_indices.size and ulc_weight > 0:
        semi_inputs = _policy_inputs(arrays, semi_mature_indices, transformer)
        semi_probability = state.synthesizer(torch.sigmoid(state.model(*semi_inputs))).reshape(-1, 4)
        with torch.no_grad():
            correction_probability = torch.sigmoid(correction_model(*semi_inputs)[:, 0]).reshape(-1, 4)
            correction_probability = correction_targets_by_mode(
                correction_probability, correction_target_mode
            )
            delay = (
                arrays.pay_ts[semi_mature_indices].astype(np.int64)
                - arrays.click_ts[semi_mature_indices].astype(np.int64)
            )
            observed_numpy = (
                (arrays.pay_ts[semi_mature_indices] >= 0)
                & (delay <= horizon_seconds)
            ).astype(np.float32)
            observed = torch.as_tensor(observed_numpy, device=device)
            target = ulc_soft_targets(observed, correction_probability)
        ulc_risk = F.binary_cross_entropy(
            semi_probability.clamp(1e-7, 1 - 1e-7), target, reduction="none"
        ).mean(dim=0)
        primal = primal + ulc_weight * smooth_worst(ulc_risk, smooth_temperature)

    state.optimizer.zero_grad(set_to_none=True)
    state.synth_optimizer.zero_grad(set_to_none=True)
    primal.backward()
    state.optimizer.step()
    state.synth_optimizer.step()
    return {
        "constraint_loss": float(primal.detach().cpu()),
        "archive_risk": archive_risk.detach().cpu().tolist(),
        "reference_risk": reference_risk.detach().cpu().tolist(),
        "violation": violation.detach().cpu().tolist(),
        "dual": dual.detach().cpu().tolist(),
        "ulc_risk": ulc_risk.detach().cpu().tolist() if ulc_risk is not None else None,
        "macpd_risk": float(macpd_risk.detach().cpu()) if macpd_risk is not None else None,
        "macpd_confidence": (
            float(macpd_confidence.detach().cpu()) if macpd_confidence is not None else None
        ),
    }


def _soft_regularizer_step(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    archive_batch: np.ndarray,
    teacher_probability: np.ndarray,
    semi_mature_indices: np.ndarray,
    correction_model: PolicyMultiHeadModel,
    *,
    horizon_seconds: int,
    ulc_weight: float,
    smooth_temperature: float,
    correction_target_mode: str,
    mature_view_weight: float,
    mature_view_temperature: float,
) -> dict[str, Any]:
    """Update MVRL with mature-view and semi-mature risks as soft penalties."""

    if state.synthesizer is None or state.synth_optimizer is None:
        raise ValueError("MVRL requires a MISS synthesizer")
    device = transformer.device
    state.model.eval()
    state.synthesizer.eval()

    archive_inputs = _policy_inputs(arrays, archive_batch, transformer)
    archive_probability = state.synthesizer(
        torch.sigmoid(state.model(*archive_inputs))
    ).reshape(-1, 4)
    teacher = torch.as_tensor(teacher_probability, device=device, dtype=torch.float32)
    mature_view_risks, mature_confidence = macpd_policy_risks(
        archive_probability,
        teacher,
        temperature=mature_view_temperature,
        include_full_view=True,
    )

    semi_mature_risks: torch.Tensor | None = None
    if semi_mature_indices.size and ulc_weight > 0:
        semi_inputs = _policy_inputs(arrays, semi_mature_indices, transformer)
        semi_probability = state.synthesizer(
            torch.sigmoid(state.model(*semi_inputs))
        ).reshape(-1, 4)
        with torch.no_grad():
            correction_probability = torch.sigmoid(
                correction_model(*semi_inputs)[:, 0]
            ).reshape(-1, 4)
            correction_probability = correction_targets_by_mode(
                correction_probability, correction_target_mode
            )
            delay = (
                arrays.pay_ts[semi_mature_indices].astype(np.int64)
                - arrays.click_ts[semi_mature_indices].astype(np.int64)
            )
            observed = torch.as_tensor(
                (
                    (arrays.pay_ts[semi_mature_indices] >= 0)
                    & (delay <= horizon_seconds)
                ).astype(np.float32),
                device=device,
            )
            target = ulc_soft_targets(observed, correction_probability)
        semi_mature_risks = F.binary_cross_entropy(
            semi_probability.clamp(1e-7, 1 - 1e-7), target, reduction="none"
        ).mean(dim=0)

    loss = maturity_regularized_loss(
        mature_view_risks,
        semi_mature_risks,
        mature_view_weight=mature_view_weight,
        semi_mature_weight=ulc_weight,
        temperature=smooth_temperature,
    )
    state.optimizer.zero_grad(set_to_none=True)
    state.synth_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    state.optimizer.step()
    state.synth_optimizer.step()
    return {
        "regularizer_loss": float(loss.detach().cpu()),
        "mature_view_risks": mature_view_risks.detach().cpu().tolist(),
        "mature_view_confidence": float(mature_confidence.detach().cpu()),
        "semi_mature_risks": (
            semi_mature_risks.detach().cpu().tolist()
            if semi_mature_risks is not None
            else None
        ),
        "dual": None,
    }


def _ulc_step(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    semi_mature_indices: np.ndarray,
    correction_model: PolicyMultiHeadModel,
    *,
    horizon_seconds: int,
    ulc_weight: float,
    smooth_temperature: float,
    correction_target_mode: str = "policy_conditioned",
) -> dict[str, Any]:
    """ULC-only online correction on top of the same MISS event backbone."""

    if state.synthesizer is None or state.synth_optimizer is None:
        raise ValueError("MISS+ULC requires a MISS synthesizer")
    if semi_mature_indices.size == 0:
        return {
            "constraint_loss": math.nan,
            "archive_risk": None,
            "reference_risk": None,
            "violation": None,
            "dual": None,
            "ulc_risk": None,
        }
    device = transformer.device
    state.model.eval()
    state.synthesizer.eval()
    inputs = _policy_inputs(arrays, semi_mature_indices, transformer)
    probability = state.synthesizer(torch.sigmoid(state.model(*inputs))).reshape(-1, 4)
    with torch.no_grad():
        correction_probability = torch.sigmoid(correction_model(*inputs)[:, 0]).reshape(-1, 4)
        correction_probability = correction_targets_by_mode(
            correction_probability, correction_target_mode
        )
        delay = (
            arrays.pay_ts[semi_mature_indices].astype(np.int64)
            - arrays.click_ts[semi_mature_indices].astype(np.int64)
        )
        observed = torch.as_tensor(
            (
                (arrays.pay_ts[semi_mature_indices] >= 0)
                & (delay <= horizon_seconds)
            ).astype(np.float32),
            device=device,
        )
        target = ulc_soft_targets(observed, correction_probability)
    ulc_risk = F.binary_cross_entropy(
        probability.clamp(1e-7, 1 - 1e-7), target, reduction="none"
    ).mean(dim=0)
    loss = ulc_weight * smooth_worst(ulc_risk, smooth_temperature)
    state.optimizer.zero_grad(set_to_none=True)
    state.synth_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    state.optimizer.step()
    state.synth_optimizer.step()
    return {
        "constraint_loss": float(loss.detach().cpu()),
        "archive_risk": None,
        "reference_risk": None,
        "violation": None,
        "dual": None,
        "ulc_risk": ulc_risk.detach().cpu().tolist(),
    }


def _mature_replay_step(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    archive_batch: np.ndarray,
) -> dict[str, Any]:
    """Compute-matched ERM replay baseline without risk constraints."""

    if state.synthesizer is None or state.synth_optimizer is None:
        raise ValueError("Mature replay requires a MISS synthesizer")
    state.model.eval()
    state.synthesizer.eval()
    inputs = _policy_inputs(arrays, archive_batch, transformer)
    probability = state.synthesizer(torch.sigmoid(state.model(*inputs))).reshape(-1, 4)
    target = torch.as_tensor(
        arrays.y_final[archive_batch],
        device=transformer.device,
        dtype=torch.float32,
    )[:, None].expand_as(probability)
    risks = F.binary_cross_entropy(
        probability.clamp(1e-7, 1 - 1e-7), target, reduction="none"
    ).mean(dim=0)
    loss = risks.mean()
    state.optimizer.zero_grad(set_to_none=True)
    state.synth_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    state.optimizer.step()
    state.synth_optimizer.step()
    return {
        "constraint_loss": float(loss.detach().cpu()),
        "archive_risk": risks.detach().cpu().tolist(),
        "reference_risk": None,
        "violation": None,
        "dual": None,
        "ulc_risk": None,
    }


def _robust_mature_replay_step(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    archive_batch: np.ndarray,
    *,
    smooth_temperature: float,
) -> dict[str, Any]:
    """Replay mature hard labels while prioritizing the worst availability regime."""

    if state.synthesizer is None or state.synth_optimizer is None:
        raise ValueError("Robust mature replay requires a MISS synthesizer")
    state.model.eval()
    state.synthesizer.eval()
    inputs = _policy_inputs(arrays, archive_batch, transformer)
    probability = state.synthesizer(torch.sigmoid(state.model(*inputs))).reshape(-1, 4)
    target = torch.as_tensor(
        arrays.y_final[archive_batch],
        device=transformer.device,
        dtype=torch.float32,
    )[:, None].expand_as(probability)
    risks = F.binary_cross_entropy(
        probability.clamp(1e-7, 1 - 1e-7), target, reduction="none"
    ).mean(dim=0)
    loss = smooth_worst(risks, smooth_temperature)
    state.optimizer.zero_grad(set_to_none=True)
    state.synth_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    state.optimizer.step()
    state.synth_optimizer.step()
    return {
        "constraint_loss": float(loss.detach().cpu()),
        "archive_risk": risks.detach().cpu().tolist(),
        "reference_risk": None,
        "violation": None,
        "dual": None,
        "ulc_risk": None,
    }


def _mature_guard_risks(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    guard_batch: np.ndarray,
) -> torch.Tensor:
    """Evaluate final-label risk for every feature-availability regime."""

    if state.synthesizer is None:
        raise ValueError("Mature guard evaluation requires a MISS synthesizer")
    if guard_batch.size == 0:
        raise ValueError("Mature guard batch must not be empty")
    state.model.eval()
    state.synthesizer.eval()
    with torch.no_grad():
        inputs = _policy_inputs(arrays, guard_batch, transformer)
        probability = state.synthesizer(
            torch.sigmoid(state.model(*inputs))
        ).reshape(-1, 4)
        target = torch.as_tensor(
            arrays.y_final[guard_batch],
            device=transformer.device,
            dtype=torch.float32,
        )[:, None].expand_as(probability)
        return F.binary_cross_entropy(
            probability.clamp(1e-7, 1 - 1e-7),
            target,
            reduction="none",
        ).mean(dim=0)


def _snapshot_teacher_transaction(state: OnlineState) -> dict[str, Any]:
    if state.optimizer is None or state.synthesizer is None or state.synth_optimizer is None:
        raise ValueError("Safe teacher transaction requires model and synthesizer optimizers")
    return {
        "model": copy.deepcopy(state.model.state_dict()),
        "optimizer": copy.deepcopy(state.optimizer.state_dict()),
        "synthesizer": copy.deepcopy(state.synthesizer.state_dict()),
        "synth_optimizer": copy.deepcopy(state.synth_optimizer.state_dict()),
        "torch_rng_state": torch.get_rng_state().clone(),
        "cuda_rng_states": (
            [value.clone() for value in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
    }


def _restore_teacher_transaction(state: OnlineState, snapshot: dict[str, Any]) -> None:
    if state.optimizer is None or state.synthesizer is None or state.synth_optimizer is None:
        raise ValueError("Safe teacher transaction requires model and synthesizer optimizers")
    state.model.load_state_dict(snapshot["model"])
    state.optimizer.load_state_dict(snapshot["optimizer"])
    state.synthesizer.load_state_dict(snapshot["synthesizer"])
    state.synth_optimizer.load_state_dict(snapshot["synth_optimizer"])
    torch.set_rng_state(snapshot["torch_rng_state"])
    if snapshot["cuda_rng_states"] is not None:
        torch.cuda.set_rng_state_all(snapshot["cuda_rng_states"])
    state.optimizer.zero_grad(set_to_none=True)
    state.synth_optimizer.zero_grad(set_to_none=True)


def _safe_mature_teacher_step(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    replay_batch: np.ndarray,
    guard_batch: np.ndarray,
    current_batch: np.ndarray,
    teacher_probability: np.ndarray,
    correction_model: PolicyMultiHeadModel,
    *,
    horizon_seconds: int,
    smooth_temperature: float,
    mature_view_weight: float,
    mature_view_temperature: float,
    gate_tolerance: float,
    maximum_logit_shift: float,
) -> dict[str, Any]:
    """Apply replay unconditionally and transact a teacher update behind a guard."""

    if np.intersect1d(replay_batch, guard_batch, assume_unique=False).size:
        raise ValueError("Replay and mature guard batches must be disjoint")

    replay_diagnostics = _mature_replay_step(
        state, transformer, arrays, replay_batch
    )
    baseline_guard = _mature_guard_risks(
        state, transformer, arrays, guard_batch
    )
    guard_probability = _predict(
        state,
        transformer,
        arrays,
        guard_batch,
        batch_size=guard_batch.size,
    )
    current_probability = _predict(
        state,
        transformer,
        arrays,
        current_batch,
        batch_size=current_batch.size,
    )
    logit_shift = prediction_logit_mean_shift(
        guard_probability,
        current_probability,
    )
    if logit_shift > maximum_logit_shift:
        return {
            "constraint_loss": replay_diagnostics["constraint_loss"],
            "archive_risk": replay_diagnostics["archive_risk"],
            "reference_risk": None,
            "violation": None,
            "dual": None,
            "ulc_risk": None,
            "safe_gate_deferred": True,
            "safe_gate_deferred_reason": "current-to-mature prediction logit shift exceeds limit",
            "safe_gate_logit_shift": logit_shift,
            "safe_gate_maximum_logit_shift": maximum_logit_shift,
        }
    snapshot = _snapshot_teacher_transaction(state)
    teacher_diagnostics = _soft_regularizer_step(
        state,
        transformer,
        arrays,
        replay_batch,
        teacher_probability,
        np.empty(0, dtype=np.int64),
        correction_model,
        horizon_seconds=horizon_seconds,
        ulc_weight=0.0,
        smooth_temperature=smooth_temperature,
        correction_target_mode="policy_conditioned",
        mature_view_weight=mature_view_weight,
        mature_view_temperature=mature_view_temperature,
    )
    candidate_guard = _mature_guard_risks(
        state, transformer, arrays, guard_batch
    )
    accepted = accept_safe_teacher_candidate(
        baseline_guard,
        candidate_guard,
        tolerance=gate_tolerance,
    )
    if not accepted:
        _restore_teacher_transaction(state, snapshot)

    baseline_cpu = baseline_guard.detach().cpu()
    candidate_cpu = candidate_guard.detach().cpu()
    return {
        "constraint_loss": replay_diagnostics["constraint_loss"],
        "archive_risk": replay_diagnostics["archive_risk"],
        "reference_risk": None,
        "violation": None,
        "dual": None,
        "ulc_risk": None,
        "teacher_regularizer_loss": teacher_diagnostics["regularizer_loss"],
        "mature_view_risks": teacher_diagnostics["mature_view_risks"],
        "mature_view_confidence": teacher_diagnostics["mature_view_confidence"],
        "guard_baseline_risk": baseline_cpu.tolist(),
        "guard_candidate_risk": candidate_cpu.tolist(),
        "guard_worst_delta": float(candidate_cpu.max() - baseline_cpu.max()),
        "guard_mean_delta": float(candidate_cpu.mean() - baseline_cpu.mean()),
        "safe_gate_accepted": accepted,
        "safe_gate_tolerance": gate_tolerance,
        "safe_gate_logit_shift": logit_shift,
        "safe_gate_maximum_logit_shift": maximum_logit_shift,
    }


def _fit_mature_reference(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    archive_indices: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
) -> None:
    """Fit the feasible final-risk target using only the mature archive."""

    for _ in range(epochs):
        order = rng.permutation(archive_indices.size)
        for start in range(0, order.size, batch_size):
            selected = archive_indices[order[start : start + batch_size]]
            _mature_replay_step(state, transformer, arrays, selected)


def run_unified_online_experiment(
    compact_dir: Path,
    output_dir: Path,
    *,
    methods: list[str] | None = None,
    archive_train_end_hour: int = 336,
    stream_start_hour: int = 360,
    end_hour: int | None = None,
    correction_horizon_hours: int = 120,
    wait_hours: tuple[int, ...] = DEFAULT_WAIT_HOURS,
    correction_epochs: int = 1,
    pretrain_epochs: int = 1,
    reference_epochs: int = 1,
    batch_size: int = 16_384,
    replay_batch_size: int = 8_192,
    learning_rate: float = 5e-4,
    group_dro_step_size: float = 0.05,
    constraint_slack: float = 1e-3,
    dual_learning_rate: float = 0.2,
    dual_max: float = 10.0,
    ulc_weight: float = 0.1,
    smooth_temperature: float = 0.02,
    macpd_weight: float = 20.0,
    macpd_temperature: float = 2.0,
    safe_guard_batch_size: int | None = None,
    safe_guard_recent_hours: int = 24,
    safe_guard_current_hours: int = 24,
    safe_gate_maximum_logit_shift: float = 0.2,
    safe_gate_tolerance: float = 0.0,
    seed: int = 20260714,
    device_name: str | None = None,
) -> dict[str, Any]:
    selected_methods = list(methods or UNIFIED_METHODS)
    unknown = sorted(set(selected_methods) - set(UNIFIED_METHODS))
    if unknown:
        raise ValueError(f"Unknown unified methods: {unknown}")
    if archive_train_end_hour >= stream_start_hour:
        raise ValueError("A held-out mature anchor is required before the stream")
    if macpd_weight < 0:
        raise ValueError("macpd_weight must be non-negative")
    if macpd_temperature <= 0:
        raise ValueError("macpd_temperature must be positive")
    guard_batch_size = (
        replay_batch_size
        if safe_guard_batch_size is None
        else int(safe_guard_batch_size)
    )
    if guard_batch_size <= 0:
        raise ValueError("safe_guard_batch_size must be positive")
    if safe_guard_recent_hours <= 0:
        raise ValueError("safe_guard_recent_hours must be positive")
    if safe_guard_current_hours <= 0:
        raise ValueError("safe_guard_current_hours must be positive")
    if safe_gate_maximum_logit_shift < 0:
        raise ValueError("safe_gate_maximum_logit_shift must be non-negative")
    if safe_gate_tolerance < 0:
        raise ValueError("safe_gate_tolerance must be non-negative")
    started = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except (AttributeError, RuntimeError):
            pass
    rss_peak_bytes = _process_rss_bytes()
    metadata = load_compact_metadata(compact_dir)
    transformer = MaskTransformer(metadata, device)
    arrays = load_stream_arrays(compact_dir)
    archive_train_end = archive_train_end_hour * SECONDS_PER_HOUR
    cutoff = stream_start_hour * SECONDS_PER_HOUR
    horizon_seconds = correction_horizon_hours * SECONDS_PER_HOUR
    wait_seconds = [hours * SECONDS_PER_HOUR for hours in wait_hours]
    maximum_hour = int(arrays.click_ts[-1] // SECONDS_PER_HOUR) + 1
    final_hour = min(end_hour or maximum_hour, maximum_hour)
    archive_train = interval_from_sorted(arrays.click_ts, 0, archive_train_end)
    archive_anchor = interval_from_sorted(arrays.click_ts, archive_train_end, cutoff)
    if archive_anchor.size < replay_batch_size:
        raise ValueError("The mature anchor is smaller than replay_batch_size")

    torch.manual_seed(seed + 20)
    correction_model, correction_diagnostics = _fit_ulc_correction(
        metadata,
        transformer,
        arrays,
        archive_train,
        archive_anchor,
        horizon_seconds=horizon_seconds,
        epochs=correction_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        rng=np.random.default_rng(seed + 20),
    )

    torch.manual_seed(seed + 30)
    base_state = _make_state(
        metadata,
        device,
        heads=len(wait_seconds),
        robust=False,
        learning_rate=learning_rate,
        synthesizer=True,
    )
    _pretrain_archive_miss(
        base_state,
        transformer,
        arrays,
        archive_train,
        wait_seconds,
        epochs=pretrain_epochs,
        batch_size=batch_size,
        rng=np.random.default_rng(seed + 30),
        group_dro_step_size=group_dro_step_size,
    )
    stream_start_anchor_probability = _predict(
        base_state, transformer, arrays, archive_anchor, batch_size=batch_size
    )
    reference_state = copy.deepcopy(base_state)
    _fit_mature_reference(
        reference_state,
        transformer,
        arrays,
        archive_train,
        epochs=reference_epochs,
        batch_size=batch_size,
        rng=np.random.default_rng(seed + 31),
    )
    reference_anchor_probability = _predict(
        reference_state, transformer, arrays, archive_anchor, batch_size=batch_size
    )
    anchor_target = arrays.y_final[archive_anchor]
    reference_diagnostics = {
        regime: {
            "stream_start_log_loss": float(
                prediction_metrics(anchor_target, stream_start_anchor_probability[:, index])["log_loss"]
            ),
            "mature_reference_log_loss": float(
                prediction_metrics(anchor_target, reference_anchor_probability[:, index])["log_loss"]
            ),
        }
        for index, regime in enumerate(transformer.regime_names)
    }

    states = {
        method: copy.deepcopy(base_state)
        for method in selected_methods
        if method not in EXTERNAL_METHODS
    }
    if "archive_wait120" in selected_methods:
        torch.manual_seed(seed + 50)
        wait_state = _make_state(
            metadata,
            device,
            heads=1,
            robust=False,
            learning_rate=learning_rate,
            synthesizer=False,
        )
        _pretrain_archive_wait(
            wait_state,
            transformer,
            arrays,
            archive_train,
            wait_seconds=wait_seconds[-1],
            epochs=pretrain_epochs,
            batch_size=batch_size,
            rng=np.random.default_rng(seed + 50),
            group_dro_step_size=group_dro_step_size,
        )
        states["archive_wait120"] = wait_state
    if "archive_fnw" in selected_methods:
        torch.manual_seed(seed + 51)
        fnw_state = _make_state(
            metadata,
            device,
            heads=1,
            robust=False,
            learning_rate=learning_rate,
            synthesizer=False,
        )
        _pretrain_archive_fnw(
            fnw_state,
            transformer,
            arrays,
            archive_train,
            epochs=pretrain_epochs,
            batch_size=batch_size,
            rng=np.random.default_rng(seed + 51),
            group_dro_step_size=group_dro_step_size,
        )
        states["archive_fnw"] = fnw_state
    if "archive_ddfm" in selected_methods:
        torch.manual_seed(seed + 52)
        ddfm_state = _make_state(
            metadata,
            device,
            heads=1,
            robust=False,
            learning_rate=learning_rate,
            synthesizer=False,
            auxiliary=True,
        )
        _pretrain_archive_ddfm(
            ddfm_state,
            transformer,
            arrays,
            archive_train,
            cut_seconds=wait_seconds[0],
            epochs=pretrain_epochs,
            batch_size=batch_size,
            rng=np.random.default_rng(seed + 52),
            group_dro_step_size=group_dro_step_size,
        )
        states["archive_ddfm"] = ddfm_state
    if "event_dro" in states:
        states["event_dro"].robust = True
        states["event_dro"].group_weights.fill_(0.25)
        assert states["event_dro"].synth_group_weights is not None
        states["event_dro"].synth_group_weights.fill_(0.25)
    duals = {
        method: torch.zeros(4, device=device)
        for method in selected_methods
        if method in CONSTRAINT_METHODS
    }
    rngs = {
        method: np.random.default_rng(
            seed
            + {
                "archive_wait120": 60,
                "archive_fnw": 61,
                "archive_ddfm": 62,
            }.get(method, 40)
        )
        for method in selected_methods
    }
    guard_rngs = {
        method: np.random.default_rng(seed + 140)
        for method in selected_methods
        if method in SAFE_TEACHER_METHODS
    }
    current_guard_rngs = {
        method: np.random.default_rng(seed + 240)
        for method in selected_methods
        if method in SAFE_TEACHER_METHODS
    }

    positive_indices = np.flatnonzero(arrays.pay_ts >= 0)
    pay_order = positive_indices[
        np.argsort(arrays.pay_ts[positive_indices], kind="stable")
    ]
    pay_sorted = arrays.pay_ts[pay_order]
    prediction_parts: dict[str, list[np.ndarray]] = {method: [] for method in selected_methods}
    y_parts: list[np.ndarray] = []
    hour_parts: list[np.ndarray] = []
    constraint_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    method_timing = {
        method: {
            "prediction_seconds": 0.0,
            "event_update_seconds": 0.0,
            "constraint_update_seconds": 0.0,
            "predicted_rows": 0,
            "event_examples": 0,
            "constraint_steps": 0,
        }
        for method in selected_methods
    }
    stream_started = time.perf_counter()

    for hour in range(stream_start_hour, final_hour):
        hour_start = hour * SECONDS_PER_HOUR
        hour_end = (hour + 1) * SECONDS_PER_HOUR
        click_indices = interval_from_sorted(arrays.click_ts, hour_start, hour_end)
        y_parts.append(arrays.y_final[click_indices])
        hour_parts.append(np.full(click_indices.size, hour, dtype=np.int16))
        for method in selected_methods:
            stage_started = time.perf_counter()
            prediction_parts[method].append(
                _predict(states[method], transformer, arrays, click_indices, batch_size=batch_size)
            )
            method_timing[method]["prediction_seconds"] += time.perf_counter() - stage_started
            method_timing[method]["predicted_rows"] += int(click_indices.size)

        head_events, synth_indices, synth_labels = _stream_events(
            arrays,
            pay_order,
            pay_sorted,
            cutoff,
            hour_start,
            hour_end,
            wait_seconds,
        )
        stream_pay_indices = interval_from_sorted(
            pay_sorted, hour_start, hour_end, order=pay_order
        )
        stream_pay_indices = stream_pay_indices[
            arrays.click_ts[stream_pay_indices] >= cutoff
        ]
        for method in selected_methods:
            state = states[method]
            stage_started = time.perf_counter()
            head_loss = math.nan
            synth_loss = math.nan
            if method == "archive_wait120":
                event_indices, event_labels = window_arrivals(
                    arrays.click_ts,
                    arrays.pay_ts,
                    wait_seconds[-1],
                    hour_start,
                    hour_end,
                )
                stream_mask = arrays.click_ts[event_indices] >= cutoff
                event_indices = event_indices[stream_mask]
                event_labels = event_labels[stream_mask]
                total_events = int(event_indices.size)
                head_loss = _train_head_events(
                    state,
                    transformer,
                    arrays,
                    event_indices,
                    event_labels,
                    head=0,
                    batch_size=batch_size,
                    rng=rngs[method],
                    group_dro_step_size=group_dro_step_size,
                )
            elif method == "archive_fnw":
                event_indices, event_labels = _event_payload(
                    [click_indices, stream_pay_indices],
                    [
                        np.zeros(click_indices.size),
                        np.ones(stream_pay_indices.size),
                    ],
                )
                total_events = int(event_indices.size)
                head_loss = _train_head_events(
                    state,
                    transformer,
                    arrays,
                    event_indices,
                    event_labels,
                    head=0,
                    batch_size=batch_size,
                    rng=rngs[method],
                    loss_name="fnw",
                    group_dro_step_size=group_dro_step_size,
                )
            elif method == "archive_ddfm":
                cut_indices, cut_labels = window_arrivals(
                    arrays.click_ts,
                    arrays.pay_ts,
                    wait_seconds[0],
                    hour_start,
                    hour_end,
                )
                stream_mask = arrays.click_ts[cut_indices] >= cutoff
                cut_indices = cut_indices[stream_mask]
                cut_labels = cut_labels[stream_mask]
                pay_delay = (
                    arrays.pay_ts[stream_pay_indices].astype(np.int64)
                    - arrays.click_ts[stream_pay_indices].astype(np.int64)
                )
                corrections = stream_pay_indices[pay_delay > wait_seconds[0]]
                mature_indices, mature_labels = window_arrivals(
                    arrays.click_ts,
                    arrays.pay_ts,
                    wait_seconds[-1],
                    hour_start,
                    hour_end,
                )
                stream_mask = arrays.click_ts[mature_indices] >= cutoff
                mature_indices = mature_indices[stream_mask]
                mature_labels = mature_labels[stream_mask]
                real_negatives = mature_indices[mature_labels == 0]
                event_indices, event_labels = _event_payload(
                    [cut_indices, corrections, real_negatives],
                    [
                        cut_labels,
                        np.ones(corrections.size),
                        np.zeros(real_negatives.size),
                    ],
                )
                _, delay_labels = _event_payload(
                    [cut_indices, corrections, real_negatives],
                    [
                        np.zeros(cut_indices.size),
                        np.ones(corrections.size),
                        np.ones(real_negatives.size),
                    ],
                )
                total_events = int(event_indices.size)
                head_loss = _train_ddfm_events(
                    state,
                    transformer,
                    arrays,
                    event_indices,
                    event_labels,
                    delay_labels,
                    batch_size=batch_size,
                    rng=rngs[method],
                    group_dro_step_size=group_dro_step_size,
                )
            else:
                head_losses: list[float] = []
                total_events = int(synth_indices.size)
                for head, (indices, labels) in enumerate(head_events):
                    total_events += int(indices.size)
                    head_losses.append(
                        _train_head_events(
                            state,
                            transformer,
                            arrays,
                            indices,
                            labels,
                            head=head,
                            batch_size=batch_size,
                            rng=rngs[method],
                            group_dro_step_size=group_dro_step_size,
                        )
                    )
                synth_loss = _train_synth_events(
                    state,
                    transformer,
                    arrays,
                    synth_indices,
                    synth_labels,
                    batch_size=batch_size,
                    rng=rngs[method],
                    group_dro_step_size=group_dro_step_size,
                )
                finite = [value for value in head_losses if np.isfinite(value)]
                head_loss = float(np.mean(finite)) if finite else math.nan
            method_timing[method]["event_update_seconds"] += time.perf_counter() - stage_started
            method_timing[method]["event_examples"] += total_events
            event_rows.append(
                {
                    "hour": hour,
                    "method": method,
                    "events": total_events,
                    "head_loss": head_loss,
                    "synth_loss": synth_loss,
                }
            )

            if method == "miss_ulc":
                semi_mature_indices, _ = window_arrivals(
                    arrays.click_ts,
                    arrays.pay_ts,
                    horizon_seconds,
                    hour_start,
                    hour_end,
                )
                semi_mature_indices = semi_mature_indices[
                    arrays.click_ts[semi_mature_indices] >= cutoff
                ]
                stage_started = time.perf_counter()
                diagnostics = _ulc_step(
                    state,
                    transformer,
                    arrays,
                    semi_mature_indices,
                    correction_model,
                    horizon_seconds=horizon_seconds,
                    ulc_weight=ulc_weight,
                    smooth_temperature=smooth_temperature,
                )
                method_timing[method]["constraint_update_seconds"] += (
                    time.perf_counter() - stage_started
                )
                method_timing[method]["constraint_steps"] += 1
                constraint_rows.append(
                    {
                        "hour": hour,
                        "method": method,
                        "semi_mature_rows": int(semi_mature_indices.size),
                        **diagnostics,
                    }
                )
                continue

            if (
                method not in duals
                and method != "mature_replay"
                and method != "robust_mature_replay"
                and method not in SOFT_REGULARIZER_METHODS
                and method not in SAFE_TEACHER_METHODS
            ):
                continue
            guard_batch: np.ndarray | None = None
            current_guard_batch: np.ndarray | None = None
            if method in SAFE_TEACHER_METHODS:
                replay_positions = rngs[method].choice(
                    archive_anchor.size, size=replay_batch_size, replace=False
                )
                guard_pool = recent_fully_mature_guard_pool(
                    arrays.click_ts,
                    stream_cutoff=cutoff,
                    hour_start=hour_start,
                    horizon_seconds=horizon_seconds,
                    recent_hours=safe_guard_recent_hours,
                )
                if guard_pool.size >= guard_batch_size:
                    guard_positions = guard_rngs[method].choice(
                        guard_pool.size,
                        size=guard_batch_size,
                        replace=False,
                    )
                    guard_batch = guard_pool[guard_positions]
                    current_pool = interval_from_sorted(
                        arrays.click_ts,
                        max(
                            cutoff,
                            hour_start - safe_guard_current_hours * SECONDS_PER_HOUR,
                        ),
                        hour_start,
                    )
                    if current_pool.size >= guard_batch_size:
                        current_positions = current_guard_rngs[method].choice(
                            current_pool.size,
                            size=guard_batch_size,
                            replace=False,
                        )
                        current_guard_batch = current_pool[current_positions]
            else:
                replay_positions = rngs[method].choice(
                    archive_anchor.size, size=replay_batch_size, replace=False
                )
            archive_batch = archive_anchor[replay_positions]
            stage_started = time.perf_counter()
            if method == "mature_replay":
                semi_mature_indices = np.empty(0, dtype=np.int64)
                diagnostics = _mature_replay_step(
                    state, transformer, arrays, archive_batch
                )
            elif method == "robust_mature_replay":
                semi_mature_indices = np.empty(0, dtype=np.int64)
                diagnostics = _robust_mature_replay_step(
                    state,
                    transformer,
                    arrays,
                    archive_batch,
                    smooth_temperature=smooth_temperature,
                )
            elif method in SAFE_TEACHER_METHODS:
                semi_mature_indices = np.empty(0, dtype=np.int64)
                if guard_batch is None or current_guard_batch is None:
                    replay_diagnostics = _mature_replay_step(
                        state, transformer, arrays, archive_batch
                    )
                    diagnostics = {
                        "constraint_loss": replay_diagnostics["constraint_loss"],
                        "archive_risk": replay_diagnostics["archive_risk"],
                        "reference_risk": None,
                        "violation": None,
                        "dual": None,
                        "ulc_risk": None,
                        "safe_gate_deferred": True,
                        "safe_gate_deferred_reason": (
                            "fewer than the registered guard batch size in the recent "
                            "fully-mature in-stream window"
                        ),
                    }
                else:
                    diagnostics = _safe_mature_teacher_step(
                        state,
                        transformer,
                        arrays,
                        archive_batch,
                        guard_batch,
                        current_guard_batch,
                        reference_anchor_probability[replay_positions, 0],
                        correction_model,
                        horizon_seconds=horizon_seconds,
                        smooth_temperature=smooth_temperature,
                        mature_view_weight=macpd_weight,
                        mature_view_temperature=macpd_temperature,
                        gate_tolerance=safe_gate_tolerance,
                        maximum_logit_shift=safe_gate_maximum_logit_shift,
                    )
                    diagnostics.setdefault("safe_gate_deferred", False)
                    diagnostics["safe_guard_source"] = "recent_fully_mature_stream"
                    diagnostics["safe_guard_recent_hours"] = safe_guard_recent_hours
            elif method in SOFT_REGULARIZER_METHODS:
                semi_mature_indices, _ = window_arrivals(
                    arrays.click_ts,
                    arrays.pay_ts,
                    horizon_seconds,
                    hour_start,
                    hour_end,
                )
                semi_mature_indices = semi_mature_indices[
                    arrays.click_ts[semi_mature_indices] >= cutoff
                ]
                diagnostics = _soft_regularizer_step(
                    state,
                    transformer,
                    arrays,
                    archive_batch,
                    reference_anchor_probability[replay_positions, 0],
                    semi_mature_indices,
                    correction_model,
                    horizon_seconds=horizon_seconds,
                    ulc_weight=ulc_weight,
                    smooth_temperature=smooth_temperature,
                    correction_target_mode="policy_conditioned",
                    mature_view_weight=macpd_weight,
                    mature_view_temperature=macpd_temperature,
                )
            else:
                semi_mature_indices, _ = window_arrivals(
                    arrays.click_ts,
                    arrays.pay_ts,
                    horizon_seconds,
                    hour_start,
                    hour_end,
                )
                semi_mature_indices = semi_mature_indices[
                    arrays.click_ts[semi_mature_indices] >= cutoff
                ]
                diagnostics = _constraint_step(
                    state,
                    transformer,
                    arrays,
                    archive_batch,
                    reference_anchor_probability[replay_positions],
                    semi_mature_indices,
                    correction_model,
                    duals[method],
                    horizon_seconds=horizon_seconds,
                    constraint_slack=constraint_slack,
                    dual_learning_rate=dual_learning_rate,
                    dual_max=dual_max,
                    ulc_weight=ulc_weight if method in ULC_METHODS else 0.0,
                    smooth_temperature=smooth_temperature,
                    batch_size=batch_size,
                    correction_target_mode=(
                        "shared_core"
                        if method == "unified_ulc_miss_shared"
                        else "policy_conditioned"
                    ),
                    macpd_teacher_probability=(
                        reference_anchor_probability[replay_positions, 0]
                        if method in MACPD_METHODS
                        else None
                    ),
                    macpd_weight=macpd_weight if method in MACPD_METHODS else 0.0,
                    macpd_temperature=macpd_temperature,
                    macpd_include_full_view=(method == "unified_mature_transport"),
                )
            method_timing[method]["constraint_update_seconds"] += (
                time.perf_counter() - stage_started
            )
            method_timing[method]["constraint_steps"] += 1
            constraint_rows.append(
                {
                    "hour": hour,
                    "method": method,
                    "semi_mature_rows": int(semi_mature_indices.size),
                    **diagnostics,
                }
            )

        if (hour - stream_start_hour + 1) % 24 == 0 or hour == final_hour - 1:
            print(
                f"unified hour {hour + 1}/{final_hour} "
                f"({hour - stream_start_hour + 1}/{final_hour - stream_start_hour})",
                flush=True,
            )
        current_rss = _process_rss_bytes()
        if current_rss is not None:
            rss_peak_bytes = max(rss_peak_bytes or 0, current_rss)

    stream_seconds = time.perf_counter() - stream_started
    y_true = np.concatenate(y_parts)
    click_hour = np.concatenate(hour_parts)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    hourly_results: list[dict[str, Any]] = []
    for method in selected_methods:
        probability = np.concatenate(prediction_parts[method], axis=0)
        np.savez_compressed(
            output_dir / f"predictions_{method}_seed_{seed}.npz",
            y_true=y_true,
            probability=probability,
            click_hour=click_hour,
        )
        method_rows: list[dict[str, Any]] = []
        for regime_index, regime in enumerate(transformer.regime_names):
            row = {
                "seed": seed,
                "method": method,
                "regime": regime,
                "rows": int(y_true.size),
                **_safe_metrics(y_true, probability[:, regime_index]),
            }
            method_rows.append(row)
            results.append(row)
            for hour in range(stream_start_hour, final_hour):
                selected = click_hour == hour
                hourly_results.append(
                    {
                        "seed": seed,
                        "method": method,
                        "regime": regime,
                        "hour": hour,
                        "rows": int(selected.sum()),
                        **_safe_metrics(
                            y_true[selected], probability[selected, regime_index]
                        ),
                    }
                )
        worst_loss = max(row["log_loss"] for row in method_rows)
        for row in method_rows:
            row["worst_policy_log_loss"] = worst_loss

    pd.DataFrame(results).to_csv(output_dir / f"unified_results_seed_{seed}.csv", index=False)
    pd.DataFrame(hourly_results).to_csv(
        output_dir / f"unified_hourly_seed_{seed}.csv", index=False
    )
    pd.DataFrame(event_rows).to_json(
        output_dir / f"unified_events_seed_{seed}.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
    )
    pd.DataFrame(constraint_rows).to_json(
        output_dir / f"unified_constraints_seed_{seed}.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
    )
    checkpoints: dict[str, Any] = {}
    for method, state in states.items():
        checkpoint = {
            "model": state.model.state_dict(),
            "synthesizer": state.synthesizer.state_dict() if state.synthesizer is not None else None,
            "auxiliary": state.auxiliary.state_dict() if state.auxiliary is not None else None,
            "dual": duals[method].detach().cpu() if method in duals else None,
            "group_weights": state.group_weights.detach().cpu(),
            "synth_group_weights": state.synth_group_weights.detach().cpu()
            if state.synth_group_weights is not None
            else None,
        }
        torch.save(checkpoint, output_dir / f"{method}_seed_{seed}.pt")
        checkpoints[method] = {
            "dual": checkpoint["dual"].tolist() if checkpoint["dual"] is not None else None,
            "group_weights": checkpoint["group_weights"].tolist(),
        }
    torch.save(
        {"state_dict": correction_model.state_dict(), "diagnostics": correction_diagnostics},
        output_dir / f"ulc_correction_seed_{seed}.pt",
    )
    torch.save(
        {
            "model": reference_state.model.state_dict(),
            "synthesizer": reference_state.synthesizer.state_dict()
            if reference_state.synthesizer is not None
            else None,
            "teacher_policy": transformer.regime_names[0],
            "training_rows": int(archive_train.size),
        },
        output_dir / f"mature_teacher_seed_{seed}.pt",
    )
    safe_gate_diagnostics: dict[str, Any] = {}
    for method in selected_methods:
        if method not in SAFE_TEACHER_METHODS:
            continue
        gate_rows = [
            row
            for row in constraint_rows
            if row["method"] == method and "safe_gate_accepted" in row
        ]
        accepted = sum(bool(row["safe_gate_accepted"]) for row in gate_rows)
        worst_deltas = [float(row["guard_worst_delta"]) for row in gate_rows]
        mean_deltas = [float(row["guard_mean_delta"]) for row in gate_rows]
        safe_gate_diagnostics[method] = {
            "deferred": sum(
                bool(row.get("safe_gate_deferred", False))
                for row in constraint_rows
                if row["method"] == method
            ),
            "attempts": len(gate_rows),
            "accepted": accepted,
            "rejected": len(gate_rows) - accepted,
            "acceptance_rate": (
                float(accepted / len(gate_rows)) if gate_rows else math.nan
            ),
            "candidate_guard_worst_delta_mean": (
                float(np.mean(worst_deltas)) if worst_deltas else math.nan
            ),
            "candidate_guard_worst_delta_max": (
                float(np.max(worst_deltas)) if worst_deltas else math.nan
            ),
            "candidate_guard_mean_delta_mean": (
                float(np.mean(mean_deltas)) if mean_deltas else math.nan
            ),
            "candidate_guard_mean_delta_max": (
                float(np.max(mean_deltas)) if mean_deltas else math.nan
            ),
        }
    summary = {
        "protocol": {
            "archive_train_hours": [0, archive_train_end_hour],
            "mature_anchor_hours": [archive_train_end_hour, stream_start_hour],
            "logical_maturation_gap_hours": 720,
            "stream_hours": [stream_start_hour, final_hour],
            "correction_horizon_hours": correction_horizon_hours,
            "wait_hours": list(wait_hours),
            "ordering": (
                "predict first, convert newly available supervision into maturity-conditioned "
                "risk records, then update semi-mature and balanced mature-view risk"
            ),
            "constraint_slack": (
                constraint_slack
                if any(method in CONSTRAINT_METHODS for method in selected_methods)
                else None
            ),
            "reference_epochs": reference_epochs,
            "ulc_weight": ulc_weight,
            "smooth_temperature": smooth_temperature,
            "macpd_weight": macpd_weight,
            "macpd_temperature": macpd_temperature,
            "macpd_teacher_policy": transformer.regime_names[0],
            "safe_teacher_gate": {
                method: {
                    "base_update": "mature_hard_label_replay",
                    "candidate_update": "mature_full_view_teacher_regularizer",
                    "guard_batch_size": guard_batch_size,
                    "guard_source": "recent_fully_mature_stream",
                    "guard_recent_hours": safe_guard_recent_hours,
                    "current_unlabeled_window_hours": safe_guard_current_hours,
                    "maximum_current_to_guard_prediction_logit_shift": (
                        safe_gate_maximum_logit_shift
                    ),
                    "activation": (
                        "teacher candidate is disabled until the recent fully-mature "
                        "in-stream pool contains a complete guard batch"
                    ),
                    "guard_batch_disjoint_from_replay_batch": True,
                    "replay_rng_seed_offset": 40,
                    "guard_rng_seed_offset": 140,
                    "acceptance": "candidate_worst_and_mean_guard_log_loss_not_worse",
                    "tolerance": safe_gate_tolerance,
                    "rejected_action": "restore_post_replay_model_and_optimizer_state",
                    "ulc_enabled": False,
                }
                for method in selected_methods
                if method in SAFE_TEACHER_METHODS
            },
            "macpd_view_scope": {
                method: (
                    "all_views" if method == "unified_mature_transport" else "partial_views"
                )
                for method in selected_methods
                if method in MACPD_METHODS
            },
            "optimization": {
                method: (
                    "transactional_replay_plus_guarded_teacher"
                    if method in SAFE_TEACHER_METHODS
                    else "single_level_soft_regularizer"
                    if method in SOFT_REGULARIZER_METHODS
                    else "projected_dual_constraint"
                    if method in CONSTRAINT_METHODS
                    else "event_or_replay"
                )
                for method in selected_methods
            },
            "correction_target_modes": {
                method: (
                    "shared_core"
                    if method == "unified_ulc_miss_shared"
                    else "policy_conditioned"
                    if method in ULC_METHODS
                    else None
                )
                for method in selected_methods
            },
        },
        "seed": seed,
        "device": str(device),
        "rows": int(y_true.size),
        "runtime_seconds": time.perf_counter() - started,
        "system": {
            "setup_seconds": stream_started - started,
            "stream_seconds": stream_seconds,
            "stream_rows_per_second": float(y_true.size / max(stream_seconds, 1e-12)),
            "process_peak_rss_bytes": rss_peak_bytes,
            "cuda_peak_allocated_bytes": _cuda_peak_allocated_bytes(device),
            "per_method": {
                method: {
                    **timing,
                    "prediction_rows_per_second": float(
                        timing["predicted_rows"] / max(timing["prediction_seconds"], 1e-12)
                    ),
                    "event_examples_per_second": float(
                        timing["event_examples"]
                        / max(timing["event_update_seconds"], 1e-12)
                    ),
                }
                for method, timing in method_timing.items()
            },
        },
        "correction_diagnostics": correction_diagnostics,
        "mature_reference_diagnostics": reference_diagnostics,
        "safe_gate_diagnostics": safe_gate_diagnostics,
        "checkpoints": checkpoints,
        "results": results,
    }
    (output_dir / f"unified_summary_seed_{seed}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
