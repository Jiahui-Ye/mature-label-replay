from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn

from . import online, unified_online


def policy_model_class(hidden_dimensions: tuple[int, int]) -> type[nn.Module]:
    first, second = (int(value) for value in hidden_dimensions)
    if first <= 0 or second <= 0:
        raise ValueError("hidden dimensions must be positive")

    class ArchitecturePolicyMultiHeadModel(nn.Module):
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
                [
                    nn.Embedding(int(buckets) + 1, embedding_dimension)
                    for buckets in categorical_buckets
                ]
            )
            self.policy_embedding = nn.Embedding(4, 4)
            input_dimension = (
                len(categorical_buckets) * embedding_dimension
                + numeric_count * 2
                + 5
                + 4
            )
            self.bottom = nn.Sequential(
                nn.Linear(input_dimension, first),
                nn.ReLU(),
                nn.LayerNorm(first),
                nn.Dropout(0.1),
                nn.Linear(first, second),
                nn.ReLU(),
                nn.Dropout(0.1),
            )
            self.heads = nn.Linear(second, heads)

        def forward(
            self,
            numeric: torch.Tensor,
            numeric_missing: torch.Tensor,
            categorical: torch.Tensor,
            group_missing: torch.Tensor,
            regimes: torch.Tensor,
        ) -> torch.Tensor:
            if group_missing.shape[1] != 5:
                raise ValueError("The frozen policy network requires exactly five feature groups")
            embedded = [
                embedding(categorical[:, index])
                for index, embedding in enumerate(self.embeddings)
            ]
            inputs = torch.cat(
                embedded
                + [
                    numeric,
                    numeric_missing.float(),
                    group_missing,
                    self.policy_embedding(regimes),
                ],
                dim=1,
            )
            return self.heads(self.bottom(inputs))

    ArchitecturePolicyMultiHeadModel.__name__ = (
        f"PolicyMultiHeadModel_{first}_{second}"
    )
    return ArchitecturePolicyMultiHeadModel


@contextmanager
def selected_policy_architecture(
    hidden_dimensions: tuple[int, int],
) -> Iterator[type[nn.Module]]:
    """Patch both frozen module bindings without editing their source files."""

    selected = policy_model_class(hidden_dimensions)
    original_online = online.PolicyMultiHeadModel
    original_unified = unified_online.PolicyMultiHeadModel
    online.PolicyMultiHeadModel = selected
    unified_online.PolicyMultiHeadModel = selected
    try:
        yield selected
    finally:
        online.PolicyMultiHeadModel = original_online
        unified_online.PolicyMultiHeadModel = original_unified


def run_unified_with_architecture(
    compact_dir: Path,
    output_dir: Path,
    *,
    hidden_dimensions: tuple[int, int],
    **kwargs: Any,
) -> dict[str, Any]:
    with selected_policy_architecture(hidden_dimensions):
        result = unified_online.run_unified_online_experiment(
            compact_dir,
            output_dir,
            **kwargs,
        )
    architecture = {
        "categorical_embedding_dimension": 6,
        "policy_embedding_dimension": 4,
        "hidden_dimensions": list(hidden_dimensions),
        "dropout": 0.1,
        "activation": "ReLU",
        "normalization": "LayerNorm_after_first_hidden_layer",
        "capacity_matching": "all selected methods use this architecture",
    }
    result["architecture"] = architecture
    seed = int(result["seed"])
    summary_path = Path(output_dir) / f"unified_summary_seed_{seed}.json"
    summary_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (Path(output_dir) / f"architecture_seed_{seed}.json").write_text(
        json.dumps(architecture, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


__all__ = [
    "policy_model_class",
    "run_unified_with_architecture",
    "selected_policy_architecture",
]
