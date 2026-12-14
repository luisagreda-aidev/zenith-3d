"""Corrected SKTP-HOPE v2 classic point-cloud variants and Fair PointNet3D baseline.

All models accept `[B, N, C]` point clouds (`C >= 3`: `[x, y, z]` plus optional intensity,
Sobel gradient magnitude, and surface normals) and enforce:
- Bounded Chebyshev spectral expansion (`RationalSquash` -> `T_1..T_3 ∈ [-1, 1]`),
- Self-loop-free k-NN neighborhoods,
- Proper nonlinearities in every classifier head (fixing `HOPE_v8_Nested`'s linear collapse),
- GroupNorm/LayerNorm options resilient to small batch sizes,
- Exact trainable parameter counting via `count_trainable_parameters(model)`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sktp_hope.models.operators3d import (
    BoundedChebyshevExpansion,
    DualTropicalPool1D,
    SELayer1D,
    TropicalGraphMorphology3D,
    gather_neighbors,
    knn_indices_no_self_loop,
)


def count_trainable_parameters(model: nn.Module) -> int:
    """Return exact count of trainable parameters (excluding non-trainable BN buffers)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class SKTPHOPENanoV2(nn.Module):
    """Corrected ultra-compact SKTP-HOPE Nano V2 (~17K–22K trainable params)."""

    def __init__(
        self,
        num_classes: int = 11,
        in_channels: int = 8,
        hidden_dim: int = 64,
        cheb_degree: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.extra_channels = max(in_channels - 3, 0)
        self.cheb = BoundedChebyshevExpansion(degree=cheb_degree, squash="rational", dim=-1)
        expanded_dim = 3 * cheb_degree + self.extra_channels

        self.emb = nn.Sequential(
            nn.Conv1d(expanded_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.local_block = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
            SELayer1D(hidden_dim, reduction=4),
            nn.Dropout(dropout),
        )
        self.pool = DualTropicalPool1D()
        self.global_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        xyz = pc[:, :, :3]
        cheb_xyz = self.cheb(xyz)
        feat = torch.cat([cheb_xyz, pc[:, :, 3:]], dim=-1) if self.extra_channels > 0 else cheb_xyz
        x = self.emb(feat.transpose(1, 2).contiguous())
        x = x + self.local_block(x)
        g = self.global_proj(self.pool(x))
        return self.head(g)


class SKTPHOPEMicroV2(nn.Module):
    """Corrected SKTP-HOPE Micro V2 with two SE residual spectral blocks."""

    def __init__(
        self,
        num_classes: int = 11,
        in_channels: int = 8,
        hidden_dim: int = 96,
        cheb_degree: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.extra_channels = max(in_channels - 3, 0)
        self.cheb = BoundedChebyshevExpansion(degree=cheb_degree, squash="rational", dim=-1)
        expanded_dim = 3 * cheb_degree + self.extra_channels

        self.emb = nn.Sequential(
            nn.Conv1d(expanded_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.local_1 = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
            SELayer1D(hidden_dim, reduction=4),
        )
        self.local_2 = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
            SELayer1D(hidden_dim, reduction=4),
            nn.Dropout(dropout),
        )
        self.pool = DualTropicalPool1D()
        self.global_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        cheb_xyz = self.cheb(pc[:, :, :3])
        feat = torch.cat([cheb_xyz, pc[:, :, 3:]], dim=-1) if self.extra_channels > 0 else cheb_xyz
        x = self.emb(feat.transpose(1, 2).contiguous())
        x = x + self.local_1(x)
        x = x + self.local_2(x)
        return self.head(self.global_proj(self.pool(x)))


class SKTPHOPEEdgeV2(nn.Module):
    """Corrected SKTP-HOPE Edge V2 operating on verified `float32` Sobel edges & normals."""

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 8,
        hidden_dim: int = 80,
        cheb_degree: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.extra_channels = max(in_channels - 3, 0)
        self.cheb = BoundedChebyshevExpansion(degree=cheb_degree, squash="rational", dim=-1)
        expanded_dim = 3 * cheb_degree + self.extra_channels

        self.emb = nn.Sequential(
            nn.Conv1d(expanded_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.edge_block = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
            SELayer1D(hidden_dim, reduction=4),
            nn.Dropout(dropout),
        )
        self.pool = DualTropicalPool1D()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        cheb_xyz = self.cheb(pc[:, :, :3])
        feat = torch.cat([cheb_xyz, pc[:, :, 3:]], dim=-1) if self.extra_channels > 0 else cheb_xyz
        x = self.emb(feat.transpose(1, 2).contiguous())
        x = x + self.edge_block(x)
        return self.classifier(self.pool(x))


class SKTPHOPEGraphNanoV2(nn.Module):
    """Corrected SKTP-HOPE Graph Nano V2 with self-loop-free Tropical k-NN graph reasoning."""

    def __init__(
        self,
        num_classes: int = 11,
        in_channels: int = 8,
        hidden_dim: int = 64,
        k: int = 12,
        cheb_degree: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.extra_channels = max(in_channels - 3, 0)
        self.cheb = BoundedChebyshevExpansion(degree=cheb_degree, squash="rational", dim=-1)
        expanded_dim = 3 * cheb_degree + self.extra_channels

        self.emb = nn.Sequential(
            nn.Conv1d(expanded_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.graph_trop = TropicalGraphMorphology3D(hidden_dim, k=k)
        self.pool = DualTropicalPool1D()
        self.global_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        cheb_xyz = self.cheb(pc[:, :, :3])
        feat = torch.cat([cheb_xyz, pc[:, :, 3:]], dim=-1) if self.extra_channels > 0 else cheb_xyz
        x = self.emb(feat.transpose(1, 2).contiguous())
        x = x + self.graph_trop(x)
        return self.head(self.global_proj(self.pool(x)))


class _BoundedGreenBlock(nn.Module):
    """Self-loop-free bounded Chebyshev EdgeConv block (fixes v1 unbounded `edge**2` after ReLU6)."""

    def __init__(self, in_c: int, out_c: int, k: int = 16) -> None:
        super().__init__()
        self.k = k
        self.cheb = BoundedChebyshevExpansion(degree=2, squash="rational", dim=1)
        # edge (T1, T2) + center (T1, T2) => 4 * in_c strictly bounded in [-1, 1]
        self.net = nn.Sequential(
            nn.Conv2d(in_c * 4, out_c // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_c // 2, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx = knn_indices_no_self_loop(x, self.k)
        neigh = gather_neighbors(x, idx)  # [B, C, N, k]
        center = x.unsqueeze(-1).expand_as(neigh)
        edge = neigh - center
        combined = torch.cat([self.cheb(edge), self.cheb(center)], dim=1)
        return self.net(combined).max(dim=-1).values


class HOPEGreenV2(nn.Module):
    """Corrected HOPE v8 Green Nano V2 (~250K params) with bounded Chebyshev and self-loop-free k-NN."""

    def __init__(
        self,
        num_classes: int = 11,
        in_channels: int = 8,
        hidden_dim: int = 64,
        k: int = 16,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.b1 = _BoundedGreenBlock(in_channels, hidden_dim, k=k)
        self.b2 = _BoundedGreenBlock(hidden_dim, hidden_dim * 2, k=k)
        self.fusion = nn.Sequential(
            nn.Conv1d(hidden_dim * 3, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
        )
        self.pool = DualTropicalPool1D()
        self.classifier = nn.Sequential(
            nn.Linear(256 * 3, 256, bias=False),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        x = pc.transpose(1, 2).contiguous()
        f1 = self.b1(x)
        f2 = self.b2(f1)
        feat = self.fusion(torch.cat([f1, f2], dim=1))
        return self.classifier(self.pool(feat))


class FairPointNet3D(nn.Module):
    """Fair PointNet baseline consuming the EXACT same `[B, N, C]` normalized point clouds as SKTP-HOPE.

    Fixes v1 `pointnet_medmnist3d.py` which fed PointNet a uniform random noise cube with no
    intensity channels (artificially collapsing PointNet to 33.44%).
    """

    def __init__(
        self,
        num_classes: int = 11,
        in_channels: int = 8,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(in_channels, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 512, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, 256, bias=False),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128, bias=False),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        x = pc.transpose(1, 2).contiguous()
        feat = self.mlp1(x)
        global_max = F.adaptive_max_pool1d(feat, 1).squeeze(-1)
        return self.classifier(global_max)


class _ConvNeXtBlock3D(nn.Module):
    """Standard 3D ConvNeXt block (Liu et al., CVPR 2022) without algebraic/tropical operators."""

    def __init__(self, dim: int, kernel_size: int = 3, expand: int = 2, layer_scale_init: float = 1e-2) -> None:
        super().__init__()
        self.dwconv = nn.Conv3d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.norm = nn.GroupNorm(num_groups=1, num_channels=dim)  # Equivalent to 3D LayerNorm
        hidden = dim * expand
        self.pw1 = nn.Conv3d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv3d(hidden, dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1, 1), layer_scale_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pw2(self.act(self.pw1(h)))
        return x + self.gamma * h


class ConvNeXt3DBaseline(nn.Module):
    """Parameter-matched (~100K) pure 3D ConvNeXt baseline for peer-review architectural ablation.

    Consumes native 3D volumetric scans `[B, 1, D, H, W]` at any resolution (`28^3` or `64^3`)
    with ZERO tropical morphology, ZERO Clifford rotors, ZERO looped Banach recurrence, and ZERO
    Chebyshev point-cloud branch.
    """

    accepts_voxel: bool = True
    use_voxel: bool = True

    def __init__(
        self,
        num_classes: int = 11,
        dims: tuple[int, int, int] = (20, 44, 68),
        depths: tuple[int, int, int] = (2, 2, 2),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        c0, c1, c2 = dims
        self.stem = nn.Sequential(
            nn.Conv3d(1, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=1, num_channels=c0),
        )
        self.stage0 = nn.Sequential(*[_ConvNeXtBlock3D(c0, kernel_size=5) for _ in range(depths[0])])
        self.down1 = nn.Sequential(
            nn.GroupNorm(num_groups=1, num_channels=c0),
            nn.Conv3d(c0, c1, kernel_size=2, stride=2),
        )
        self.stage1 = nn.Sequential(*[_ConvNeXtBlock3D(c1, kernel_size=3) for _ in range(depths[1])])
        self.down2 = nn.Sequential(
            nn.GroupNorm(num_groups=1, num_channels=c1),
            nn.Conv3d(c1, c2, kernel_size=2, stride=2),
        )
        self.stage2 = nn.Sequential(*[_ConvNeXtBlock3D(c2, kernel_size=3) for _ in range(depths[2])])
        self.norm = nn.LayerNorm(c2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(c2, num_classes)
        self.feature_dim = c2

    def encode(self, voxel: torch.Tensor) -> torch.Tensor:
        x = self.stem(voxel)
        x = self.stage0(x)
        x = self.stage1(self.down1(x))
        x = self.stage2(self.down2(x))
        g = F.adaptive_avg_pool3d(x, 1).flatten(1)
        return self.norm(g)

    def forward(self, pc: torch.Tensor, voxel: torch.Tensor | None = None) -> torch.Tensor:
        if voxel is None:
            raise ValueError("ConvNeXt3DBaseline requires a 3D voxel tensor.")
        return self.head(self.drop(self.encode(voxel)))
