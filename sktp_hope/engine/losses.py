"""Formally verified loss functions fixing SKTP-HOPE v1 defects.

- `ClassBalancedFocalLoss`: Implements true per-class weighting `α_y` (fixing v1's
  constant scalar `α` bug proved in Lean 4 theorem `v1_focal_constant_alpha_zero_rebalancing`).
- `DeepSupervisionLoss`: Convex combination over recurrent loop iterations `k = 1..K`,
  guaranteed bounded in `[min L_k, max L_k]` (`deep_supervision_convex_bound`).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_weights(labels: np.ndarray, num_classes: int, power: float = 0.5) -> torch.Tensor:
    """Compute smoothed inverse-frequency class weights strictly from training labels.

    Using `power = 0.5` (square-root inverse frequency) prevents unstable gradient explosions
    on highly imbalanced datasets (e.g., VesselMNIST3D / AdrenalMNIST3D) while genuinely
    upweighting minority classes.
    """
    counts = np.bincount(np.asarray(labels, dtype=np.int64).reshape(-1), minlength=num_classes)
    safe_counts = np.maximum(counts, 1).astype(np.float64)
    inv = (1.0 / safe_counts) ** power
    weights = inv / inv.mean()
    return torch.tensor(weights, dtype=torch.float32)


class ClassBalancedFocalLoss(nn.Module):
    """True per-class-weighted Focal Loss with optional label smoothing.

    For binary tasks with scalar `binary_pos_alpha = α ∈ (0, 1)`, assigns weight `α`
    to class 1 and `1 - α` to class 0 (`v2_focal_class_alpha_amplifies_minority`).
    For multi-class tasks, accepts a tensor `class_weights` of shape `[C]`.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: torch.Tensor | None = None,
        binary_pos_alpha: float | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        self.gamma = gamma
        self.label_smoothing = label_smoothing

        if binary_pos_alpha is not None:
            if not (0.0 < binary_pos_alpha < 1.0):
                raise ValueError(f"binary_pos_alpha must lie in (0, 1), got {binary_pos_alpha}")
            cw = torch.tensor([1.0 - binary_pos_alpha, binary_pos_alpha], dtype=torch.float32)
            self.register_buffer("class_weights", cw)
        elif class_weights is not None:
            self.register_buffer("class_weights", class_weights.float().clone())
        else:
            self.register_buffer("class_weights", None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Unweighted per-sample CE for computing true probability p_t
        ce_raw = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_raw).clamp(min=1e-7, max=1.0)
        focal_mod = (1.0 - pt) ** self.gamma

        ce_smooth = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        loss = focal_mod * ce_smooth

        if self.class_weights is not None:
            alpha_t = self.class_weights.to(device=logits.device, dtype=logits.dtype)[targets]
            loss = alpha_t * loss
        return loss.mean()


class DeepSupervisionLoss(nn.Module):
    """Convex deep-supervision loss over `K` recurrent loop outputs `[logits_1, ..., logits_K]`.

    Assigns geometrically increasing convex weights `w_k ∝ decay^(K - k)` normalized to `Σ w_k = 1`,
    strictly satisfying Lean 4 theorem `deep_supervision_convex_bound`.
    """

    def __init__(self, base_criterion: nn.Module, step_decay: float = 0.6) -> None:
        super().__init__()
        if not (0.0 < step_decay <= 1.0):
            raise ValueError(f"step_decay must be in (0, 1], got {step_decay}")
        self.base_criterion = base_criterion
        self.step_decay = step_decay

    def step_weights(self, num_steps: int) -> list[float]:
        raw = [self.step_decay ** (num_steps - 1 - k) for k in range(num_steps)]
        total = sum(raw)
        return [w / total for w in raw]

    def forward(
        self,
        outputs: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(outputs, torch.Tensor):
            return self.base_criterion(outputs, targets)
        weights = self.step_weights(len(outputs))
        total_loss = torch.zeros((), device=targets.device, dtype=outputs[-1].dtype)
        for w, logits_k in zip(weights, outputs, strict=True):
            total_loss = total_loss + w * self.base_criterion(logits_k, targets)
        return total_loss
