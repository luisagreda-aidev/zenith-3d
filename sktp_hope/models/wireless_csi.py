"""Corrected SKTP-HOPE 5G Massive MIMO CSI prediction model (zero shape/import crashes)."""

from __future__ import annotations

import torch
import torch.nn as nn

from sktp_hope.models.operators3d import BoundedChebyshevExpansion


class _SE1DVec(nn.Module):
    """Squeeze-and-Excitation gating for `[B, C]` feature vectors."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class SKTPHOPE5GCSI(nn.Module):
    """Compact Chebyshev-spectral 5G Massive MIMO CSI next-step predictor."""

    def __init__(
        self,
        n_input: int,
        n_output: int,
        hidden_dim: int = 64,
        cheb_degree: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.expand = BoundedChebyshevExpansion(degree=cheb_degree, squash="rational", dim=1)
        self.emb = nn.Sequential(
            nn.Linear(n_input * cheb_degree, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            _SE1DVec(hidden_dim, reduction=4),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            _SE1DVec(hidden_dim, reduction=4),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, n_output),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.emb(self.expand(x))
        z = z + self.block1(z)
        z = z + self.block2(z)
        return self.head(z)
