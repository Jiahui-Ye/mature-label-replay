from __future__ import annotations

from typing import Any

import torch


class MaskTransformer:
    def __init__(self, metadata: dict[str, Any], device: torch.device) -> None:
        self.device = device
        self.means = torch.tensor(metadata["numeric_means"], dtype=torch.float32, device=device)
        self.scales = torch.tensor(
            metadata["numeric_standard_deviations"], dtype=torch.float32, device=device
        )
        self.numeric_groups = torch.tensor(
            metadata["numeric_group_ids"], dtype=torch.long, device=device
        )
        self.categorical_groups = torch.tensor(
            metadata["categorical_group_ids"], dtype=torch.long, device=device
        )
        group_order = metadata["group_order"]
        regime_names = list(metadata["privacy_regimes"])
        enabled = torch.zeros((len(regime_names), len(group_order)), dtype=torch.bool, device=device)
        for regime_index, regime in enumerate(regime_names):
            for group in metadata["privacy_regimes"][regime]:
                enabled[regime_index, group_order.index(group)] = True
        self.enabled = enabled
        self.regime_names = regime_names

    def transform(
        self,
        numeric: torch.Tensor,
        categorical: torch.Tensor,
        group_missing: torch.Tensor,
        regimes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        numeric = numeric.to(self.device, dtype=torch.float32, non_blocking=True)
        categorical = categorical.to(self.device, dtype=torch.long, non_blocking=True)
        group_missing = group_missing.to(self.device, dtype=torch.float32, non_blocking=True)
        regimes = regimes.to(self.device, dtype=torch.long, non_blocking=True)
        original_missing = ~torch.isfinite(numeric)
        numeric = torch.where(original_missing, self.means.expand_as(numeric), numeric)
        numeric = (numeric - self.means) / self.scales
        numeric = torch.clamp(numeric, -10.0, 10.0)

        numeric_allowed = torch.ones_like(numeric, dtype=torch.bool)
        numeric_grouped = self.numeric_groups >= 0
        if bool(numeric_grouped.any()):
            numeric_allowed[:, numeric_grouped] = self.enabled[regimes][:, self.numeric_groups[numeric_grouped]]
        numeric = torch.where(numeric_allowed, numeric, torch.zeros_like(numeric))
        numeric_missing = original_missing | ~numeric_allowed

        categorical_allowed = torch.ones_like(categorical, dtype=torch.bool)
        categorical_grouped = self.categorical_groups >= 0
        if bool(categorical_grouped.any()):
            categorical_allowed[:, categorical_grouped] = self.enabled[regimes][
                :, self.categorical_groups[categorical_grouped]
            ]
        categorical = torch.where(
            categorical_allowed, categorical, torch.zeros_like(categorical)
        )
        group_missing = torch.where(
            self.enabled[regimes], group_missing, torch.ones_like(group_missing)
        )
        return numeric, numeric_missing, categorical, group_missing
