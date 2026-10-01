from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baseline import prediction_metrics
from .compact import load_compact_day, load_compact_metadata
from .joint_neural import MaskTransformer

SECONDS_PER_HOUR = 3600
DEFAULT_WAIT_HOURS = (1, 6, 24, 48, 120)


@dataclass
class StreamArrays:
    numeric: np.ndarray
    categorical: np.ndarray
    group_missing: np.ndarray
    y_final: np.ndarray
    click_ts: np.ndarray
    pay_ts: np.ndarray

    def __len__(self) -> int:
        return int(self.y_final.size)


def load_stream_arrays(compact_dir: Path) -> StreamArrays:
    """Load row-aligned features and causal clocks in timestamp order."""

    compact_dir = Path(compact_dir)
    pieces: dict[str, list[np.ndarray]] = {
        "numeric": [],
        "categorical": [],
        "group_missing": [],
        "y_final": [],
        "click_ts": [],
        "pay_ts": [],
    }
    for day in range(1, 31):
        payload = load_compact_day(compact_dir, day)
        timing_path = compact_dir / f"day_{day:02d}_timing.npz"
        if not timing_path.exists():
            raise FileNotFoundError(
                f"Missing {timing_path.name}; run scripts/prepare_attribution_stream.py first"
            )
        with np.load(timing_path) as timing:
            click_ts = timing["click_ts"]
            pay_ts = timing["pay_ts"]
        if click_ts.size != payload["y_final"].size:
            raise ValueError(f"Feature/timing row mismatch in day {day}")
        pieces["numeric"].append(payload["numeric"])
        pieces["categorical"].append(payload["categorical"])
        pieces["group_missing"].append(payload["group_missing"])
        pieces["y_final"].append(payload["y_final"].astype(np.uint8, copy=False))
        pieces["click_ts"].append(click_ts.astype(np.int32, copy=False))
        pieces["pay_ts"].append(pay_ts.astype(np.int32, copy=False))
    arrays = StreamArrays(**{name: np.concatenate(value) for name, value in pieces.items()})
    if np.any(np.diff(arrays.click_ts.astype(np.int64)) < 0):
        raise ValueError("Clicked impressions must be ordered by timestamp")
    if not np.array_equal(arrays.y_final, (arrays.pay_ts >= 0).astype(np.uint8)):
        raise ValueError("Final labels and conversion clocks disagree")
    return arrays


def interval_from_sorted(
    sorted_values: np.ndarray,
    start: int,
    end: int,
    *,
    order: np.ndarray | None = None,
) -> np.ndarray:
    """Return original row ids whose event clocks fall in ``[start, end)``."""

    left = int(np.searchsorted(sorted_values, start, side="left"))
    right = int(np.searchsorted(sorted_values, end, side="left"))
    if order is None:
        return np.arange(left, right, dtype=np.int64)
    return order[left:right]


def window_arrivals(
    click_ts: np.ndarray,
    pay_ts: np.ndarray,
    wait_seconds: int,
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal labels becoming available after a fixed waiting window."""

    indices = interval_from_sorted(click_ts, start - wait_seconds, end - wait_seconds)
    arrival = click_ts[indices].astype(np.int64) + wait_seconds
    labels = ((pay_ts[indices] >= 0) & (pay_ts[indices] <= arrival)).astype(np.float32)
    return indices, labels


def fake_negative_weighted_elementwise(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Official FNW objective, written with stable softplus operations."""

    probability = torch.sigmoid(logits).detach()
    positive = (1.0 + probability) * F.softplus(-logits)
    negative = (1.0 - probability.square()) * F.softplus(logits)
    return labels * positive + (1.0 - labels) * negative


class PolicyMultiHeadModel(nn.Module):
    def __init__(
        self,
        categorical_buckets: list[int],
        numeric_count: int,
        heads: int,
        *,
        embedding_dimension: int = 6,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(int(buckets) + 1, embedding_dimension) for buckets in categorical_buckets]
        )
        self.policy_embedding = nn.Embedding(4, 4)
        input_dimension = len(categorical_buckets) * embedding_dimension + numeric_count * 2 + 5 + 4
        self.bottom = nn.Sequential(
            nn.Linear(input_dimension, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.heads = nn.Linear(64, heads)

    def forward(
        self,
        numeric: torch.Tensor,
        numeric_missing: torch.Tensor,
        categorical: torch.Tensor,
        group_missing: torch.Tensor,
        regimes: torch.Tensor,
    ) -> torch.Tensor:
        embedded = [embedding(categorical[:, index]) for index, embedding in enumerate(self.embeddings)]
        inputs = torch.cat(
            embedded
            + [numeric, numeric_missing.float(), group_missing, self.policy_embedding(regimes)],
            dim=1,
        )
        return self.heads(self.bottom(inputs))


class MissSynthesizer(nn.Module):
    """Dynamic convex combination of window heads from the MISS paper."""

    def __init__(self, heads: int) -> None:
        super().__init__()
        self.weight_network = nn.Sequential(
            nn.Linear(heads * 2, 32),
            nn.ReLU(),
            nn.Linear(32, heads),
        )

    def forward(self, head_probability: torch.Tensor) -> torch.Tensor:
        normalized = head_probability / head_probability.sum(dim=1, keepdim=True).clamp_min(1e-6)
        weights = torch.softmax(
            self.weight_network(torch.cat([head_probability, normalized], dim=1)), dim=1
        )
        return (weights * head_probability).sum(dim=1)


@dataclass
class OnlineState:
    model: PolicyMultiHeadModel
    optimizer: torch.optim.Optimizer | None
    robust: bool
    group_weights: torch.Tensor
    synthesizer: MissSynthesizer | None = None
    synth_optimizer: torch.optim.Optimizer | None = None
    synth_group_weights: torch.Tensor | None = None
    auxiliary: PolicyMultiHeadModel | None = None
    auxiliary_optimizer: torch.optim.Optimizer | None = None


def _policy_inputs(
    arrays: StreamArrays,
    indices: np.ndarray,
    transformer: MaskTransformer,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    count = int(indices.size)
    device = transformer.device
    numeric = torch.as_tensor(arrays.numeric[indices], device=device).repeat_interleave(4, dim=0)
    categorical = torch.as_tensor(arrays.categorical[indices], device=device).repeat_interleave(4, dim=0)
    group_missing = torch.as_tensor(arrays.group_missing[indices], device=device).repeat_interleave(4, dim=0)
    regimes = torch.arange(4, device=device, dtype=torch.long).repeat(count)
    numeric, numeric_missing, categorical, group_missing = transformer.transform(
        numeric, categorical, group_missing, regimes
    )
    return numeric, numeric_missing, categorical, group_missing, regimes


def _objective(
    elementwise: torch.Tensor,
    group_weights: torch.Tensor,
    *,
    robust: bool,
    group_dro_step_size: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    regime_losses = elementwise.mean(dim=0)
    if robust:
        with torch.no_grad():
            group_weights.mul_(torch.exp(group_dro_step_size * regime_losses.detach()))
            group_weights.div_(group_weights.sum())
        loss = torch.sum(group_weights * regime_losses)
    else:
        loss = regime_losses.mean()
    return loss, regime_losses


def ddfm_elementwise(
    logits: torch.Tensor,
    labels: torch.Tensor,
    delay_labels: torch.Tensor,
    tn_logits: torch.Tensor,
    dp_logits: torch.Tensor,
) -> torch.Tensor:
    """DDFM mixture loss from the authors' public implementation."""

    probability = torch.sigmoid(logits.detach())
    true_negative_probability = torch.sigmoid(tn_logits.detach())
    delayed_positive_probability = torch.sigmoid(dp_logits.detach())
    z1 = true_negative_probability
    z2 = 1.0 - probability + delayed_positive_probability
    positive = F.softplus(-logits)
    negative = F.softplus(logits)
    early_negative_mixture = (1.0 - z1) * positive + z1 * negative
    delayed_negative_mixture = (1.0 - z2) * positive + z2 * negative
    early = labels * positive + (1.0 - labels) * early_negative_mixture
    delayed = labels * positive + (1.0 - labels) * delayed_negative_mixture
    return (1.0 - delay_labels) * early + delay_labels * delayed


def _train_head_events(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    indices: np.ndarray,
    labels: np.ndarray,
    *,
    head: int,
    batch_size: int,
    rng: np.random.Generator,
    loss_name: str = "bce",
    shuffle: bool = True,
    group_dro_step_size: float = 0.05,
) -> float:
    if indices.size == 0 or state.optimizer is None:
        return math.nan
    order = rng.permutation(indices.size) if shuffle else np.arange(indices.size)
    losses: list[float] = []
    state.model.train()
    for start in range(0, order.size, batch_size):
        selected = order[start : start + batch_size]
        batch_indices = indices[selected]
        targets = torch.as_tensor(labels[selected], device=transformer.device).float()
        inputs = _policy_inputs(arrays, batch_indices, transformer)
        logits = state.model(*inputs).reshape(-1, 4, state.model.heads.out_features)[:, :, head]
        expanded_targets = targets[:, None].expand_as(logits)
        if loss_name == "fnw":
            elementwise = fake_negative_weighted_elementwise(logits, expanded_targets)
        else:
            elementwise = F.binary_cross_entropy_with_logits(
                logits, expanded_targets, reduction="none"
            )
        loss, _ = _objective(
            elementwise,
            state.group_weights,
            robust=state.robust,
            group_dro_step_size=group_dro_step_size,
        )
        state.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        state.optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def _train_synth_events(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    indices: np.ndarray,
    labels: np.ndarray,
    *,
    batch_size: int,
    rng: np.random.Generator,
    shuffle: bool = True,
    group_dro_step_size: float = 0.05,
) -> float:
    if indices.size == 0 or state.synthesizer is None or state.synth_optimizer is None:
        return math.nan
    order = rng.permutation(indices.size) if shuffle else np.arange(indices.size)
    losses: list[float] = []
    state.model.eval()
    state.synthesizer.train()
    assert state.synth_group_weights is not None
    for start in range(0, order.size, batch_size):
        selected = order[start : start + batch_size]
        batch_indices = indices[selected]
        targets = torch.as_tensor(labels[selected], device=transformer.device).float()
        inputs = _policy_inputs(arrays, batch_indices, transformer)
        with torch.no_grad():
            head_probability = torch.sigmoid(state.model(*inputs))
        probability = state.synthesizer(head_probability).reshape(-1, 4)
        expanded_targets = targets[:, None].expand_as(probability)
        elementwise = F.binary_cross_entropy(
            probability.clamp(1e-7, 1 - 1e-7), expanded_targets, reduction="none"
        )
        loss, _ = _objective(
            elementwise,
            state.synth_group_weights,
            robust=state.robust,
            group_dro_step_size=group_dro_step_size,
        )
        state.synth_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        state.synth_optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def _train_ddfm_events(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    indices: np.ndarray,
    labels: np.ndarray,
    delay_labels: np.ndarray,
    *,
    batch_size: int,
    rng: np.random.Generator,
    group_dro_step_size: float = 0.05,
) -> float:
    if indices.size == 0 or state.optimizer is None or state.auxiliary is None:
        return math.nan
    order = rng.permutation(indices.size)
    losses: list[float] = []
    state.model.train()
    state.auxiliary.eval()
    for start in range(0, order.size, batch_size):
        selected = order[start : start + batch_size]
        batch_indices = indices[selected]
        targets = torch.as_tensor(labels[selected], device=transformer.device).float()
        delay = torch.as_tensor(delay_labels[selected], device=transformer.device).float()
        inputs = _policy_inputs(arrays, batch_indices, transformer)
        logits = state.model(*inputs).reshape(-1, 4)
        with torch.no_grad():
            auxiliary_logits = state.auxiliary(*inputs).reshape(-1, 4, 2)
        expanded_targets = targets[:, None].expand_as(logits)
        expanded_delay = delay[:, None].expand_as(logits)
        elementwise = ddfm_elementwise(
            logits,
            expanded_targets,
            expanded_delay,
            auxiliary_logits[:, :, 0],
            auxiliary_logits[:, :, 1],
        )
        loss, _ = _objective(
            elementwise,
            state.group_weights,
            robust=False,
            group_dro_step_size=group_dro_step_size,
        )
        state.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        state.optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def _train_ddfm_auxiliary(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    indices: np.ndarray,
    true_negative: np.ndarray,
    delayed_positive: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
) -> None:
    if state.auxiliary is None or state.auxiliary_optimizer is None:
        raise ValueError("DDFM auxiliary model is missing")
    targets_numpy = np.column_stack([true_negative, delayed_positive]).astype(np.float32)
    for _ in range(epochs):
        order = rng.permutation(indices.size)
        state.auxiliary.train()
        for start in range(0, order.size, batch_size):
            selected = order[start : start + batch_size]
            inputs = _policy_inputs(arrays, indices[selected], transformer)
            logits = state.auxiliary(*inputs).reshape(-1, 4, 2)
            targets = torch.as_tensor(
                targets_numpy[selected], device=transformer.device
            )[:, None, :].expand_as(logits)
            loss = F.binary_cross_entropy_with_logits(logits, targets)
            state.auxiliary_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            state.auxiliary_optimizer.step()
    state.auxiliary.eval()


def _predict(
    state: OnlineState,
    transformer: MaskTransformer,
    arrays: StreamArrays,
    indices: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    output = np.empty((indices.size, 4), dtype=np.float32)
    state.model.eval()
    if state.synthesizer is not None:
        state.synthesizer.eval()
    with torch.no_grad():
        for start in range(0, indices.size, batch_size):
            batch_indices = indices[start : start + batch_size]
            inputs = _policy_inputs(arrays, batch_indices, transformer)
            head_probability = torch.sigmoid(state.model(*inputs))
            if state.synthesizer is None:
                probability = head_probability[:, 0]
            else:
                probability = state.synthesizer(head_probability)
            output[start : start + batch_indices.size] = probability.reshape(-1, 4).cpu().numpy()
    return output


def _event_payload(indices: Iterable[np.ndarray], labels: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    index_parts = [part.astype(np.int64, copy=False) for part in indices if part.size]
    label_parts = [part.astype(np.float32, copy=False) for part in labels if part.size]
    if not index_parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    return np.concatenate(index_parts), np.concatenate(label_parts)


def _make_state(
    metadata: dict[str, Any],
    device: torch.device,
    *,
    heads: int,
    robust: bool,
    learning_rate: float,
    synthesizer: bool,
    auxiliary: bool = False,
) -> OnlineState:
    model = PolicyMultiHeadModel(
        metadata["categorical_buckets"], len(metadata["numeric_names"]), heads
    ).to(device)
    group_weights = torch.full((4,), 0.25, device=device)
    synth = MissSynthesizer(heads).to(device) if synthesizer else None
    auxiliary_model = PolicyMultiHeadModel(
        metadata["categorical_buckets"], len(metadata["numeric_names"]), 2
    ).to(device) if auxiliary else None
    return OnlineState(
        model=model,
        optimizer=torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5),
        robust=robust,
        group_weights=group_weights,
        synthesizer=synth,
        synth_optimizer=torch.optim.AdamW(synth.parameters(), lr=learning_rate, weight_decay=1e-5)
        if synth is not None
        else None,
        synth_group_weights=torch.full((4,), 0.25, device=device) if synth is not None else None,
        auxiliary=auxiliary_model,
        auxiliary_optimizer=torch.optim.AdamW(
            auxiliary_model.parameters(), lr=learning_rate, weight_decay=1e-5
        ) if auxiliary_model is not None else None,
    )


def _safe_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    if np.unique(y_true).size < 2:
        return {
            "roc_auc": math.nan,
            "pr_auc": math.nan,
            "log_loss": math.nan,
            "brier": math.nan,
            "ece": math.nan,
            "prediction_mean": float(probability.mean()),
            "label_mean": float(y_true.mean()),
        }
    return prediction_metrics(y_true, probability)
