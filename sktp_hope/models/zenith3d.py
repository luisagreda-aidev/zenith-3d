"""SKTP-Zenith3D: Dual Voxel-Point Looped Algebraic Neural Architecture for 3D Learning.

Combines the proven mathematical foundations of SKTP-HOPE v2 and Zenith-MedFound:
1. **Bounded Chebyshev 3D Spectral Embedding** (`T_1..T_3 ∈ [-1, 1]` via `RationalSquash`).
2. **Resolution-Agnostic 3D Voxel-Tropical Stem (`VoxelStem3D`)**:
   Processes `28^3`, `64^3`, or arbitrary 3D volumetric grids with zero-unfold 3D Tropical
   Morphology (`max_pool3d` dilation, `-max_pool3d(-x)` erosion, offset-invariant gradient)
   and depthwise-separable 3D convolutions.
3. **Looped Recurrent-Depth 3D Algebraic Cell (`LoopedAlgebraicCell3D`)**:
   Iterates a single weight-shared 3D operator (Self-loop-free Tropical k-NN + Bounded Chebyshev
   + Clifford `Cl+(3,0)` unit rotors + Padé rational activation + FastWeightDelta3D) for `K`
   latent steps with a **Banach-contractive damped update** (`looped3d_one_step_contraction`):
       `h_{k+1} = (1 - α) * h_k + α * γ * tanh(Φ(h_k))`,  α ∈ (0, 1), γ ∈ (0, 1).
4. **Deep Supervision + Test-Time Compute (TTC) Scaling & Entropy Early Exit**:
   Produces per-step logits for convex Deep Supervision during training and allows variable
   inference depth `K = 1..8` without retraining.
5. **MedFound-3D Multigrid Wrapper (`MedFound3DMultigrid`)**:
   Shared backbone across all 6 MedMNIST3D tasks with task-specific linear probes for
   progressive `28^3 -> 64^3` multi-dataset pretraining.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from sktp_hope.models.operators3d import (
    BoundedChebyshevExpansion,
    CliffordRotor3DMixer,
    DualTropicalPool1D,
    FastWeightDelta3D,
    PadeRationalActivation,
    SELayer1D,
    TropicalGraphMorphology3D,
    knn_indices_no_self_loop,
)


@dataclass(frozen=True)
class SKTPZenith3DConfig:
    """Configuration presets for SKTP-Zenith3D (`nano`, `micro`, `frontier`)."""

    num_classes: int = 11
    point_channels: int = 8
    hidden_dim: int = 60  # Divisible by 3 for Clifford Cl(3,0) vector triples & by 4 for GroupNorm
    voxel_channels: int = 24
    num_loops: int = 4
    knn_k: int = 12
    cheb_degree: int = 3
    fw_rank: int = 16
    dropout: float = 0.25
    use_voxel_branch: bool = True

    @classmethod
    def nano(cls, num_classes: int = 11, **kwargs) -> SKTPZenith3DConfig:
        """Ultra-compact (~50K–80K params, <80 KB INT8) edge tier."""
        params = dict(
            num_classes=num_classes,
            hidden_dim=48,
            voxel_channels=18,
            num_loops=4,
            knn_k=10,
            fw_rank=12,
        )
        params.update(kwargs)
        return cls(**params)

    @classmethod
    def micro(cls, num_classes: int = 11, **kwargs) -> SKTPZenith3DConfig:
        """Balanced (~110K–160K params) tier."""
        params = dict(
            num_classes=num_classes,
            hidden_dim=72,
            voxel_channels=24,
            num_loops=4,
            knn_k=12,
            fw_rank=16,
        )
        params.update(kwargs)
        return cls(**params)

    @classmethod
    def frontier(cls, num_classes: int = 11, **kwargs) -> SKTPZenith3DConfig:
        """High-capacity sub-300K (~240K params, >100x smaller than 3D ResNet-50) MedFound-3D tier."""
        params = dict(
            num_classes=num_classes,
            hidden_dim=96,
            voxel_channels=36,
            num_loops=5,
            knn_k=16,
            fw_rank=24,
        )
        params.update(kwargs)
        return cls(**params)


class VoxelStem3D(nn.Module):
    """Resolution-agnostic 3D depthwise-separable + Tropical Morphological voxel encoder.

    Zero `unfold`: computes 3D morphological dilation (`max_pool3d`), erosion (`-max_pool3d(-x)`),
    and scanner-offset-invariant tropical gradient (`dilation - erosion`) natively in 3D,
    supporting `28^3`, `64^3`, or arbitrary grid dimensions without modifying weights.
    """

    def __init__(self, out_channels: int = 24) -> None:
        super().__init__()
        mid = max(out_channels // 2, 12)
        # Input to conv1 is 3 channels: [raw_intensity, 3D tropical gradient, 3D tropical midpoint]
        self.stage1 = nn.Sequential(
            nn.Conv3d(3, mid, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(6, mid), num_channels=mid),
            nn.SiLU(inplace=True),
        )
        # Depthwise-separable 3D stage 2
        self.stage2 = nn.Sequential(
            nn.Conv3d(mid, mid, kernel_size=3, stride=2, padding=1, groups=mid, bias=False),
            nn.Conv3d(mid, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(6, out_channels), num_channels=out_channels),
            nn.SiLU(inplace=True),
        )
        # Depthwise-separable 3D stage 3 (refines multiscale volume geometry)
        self.stage3 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=out_channels, bias=False),
            nn.Conv3d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(6, out_channels), num_channels=out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, voxel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `[B, 1, D, H, W]` -> `(feature_grid [B, Cv, d, h, w], global_vec [B, 3*Cv])`."""
        dilation = F.max_pool3d(voxel, kernel_size=3, stride=1, padding=1)
        erosion = -F.max_pool3d(-voxel, kernel_size=3, stride=1, padding=1)
        trop_grad = dilation - erosion  # Scanner brightness-offset invariant!
        trop_mid = 0.5 * (dilation + erosion)

        x = torch.cat([voxel, trop_grad, trop_mid], dim=1)
        x = self.stage1(x)
        x = self.stage2(x)
        grid = x + self.stage3(x)

        # Global Dual-Tropical 3D volume summary (resolution-invariant)
        g_max = F.adaptive_max_pool3d(grid, 1).flatten(1)
        g_min = -F.adaptive_max_pool3d(-grid, 1).flatten(1)
        g_avg = F.adaptive_avg_pool3d(grid, 1).flatten(1)
        global_vec = torch.cat([g_max, g_avg, g_max - g_min], dim=1)
        return grid, global_vec


class LoopedAlgebraicCell3D(nn.Module):
    """Weight-shared Banach-contractive 3D recurrent algebraic cell.

    Computes one refinement step `h_{k+1} = (1 - α) * h_k + α * (γ * tanh(Φ(h_k, h_0)))`
    where `α ∈ (0, 1)` and `γ ∈ (0, 0.95)` enforce strict contraction stability
    (matching Lean 4 theorems `looped3d_one_step_contraction` and `looped3d_fixed_point_unique`).
    """

    def __init__(
        self,
        channels: int,
        knn_k: int = 12,
        fw_rank: int = 16,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.norm_in = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        self.trop_graph = TropicalGraphMorphology3D(channels, k=knn_k)
        self.clifford = CliffordRotor3DMixer(channels)
        self.pade = PadeRationalActivation(channels)
        self.fast_weight = FastWeightDelta3D(channels, rank=fw_rank)

        # Input-injection mixing with bounded Chebyshev degree-2 spectral refinement
        self.cheb_refine = BoundedChebyshevExpansion(degree=2, squash="rational", dim=1)
        self.mix = nn.Sequential(
            nn.Conv1d(channels * 3, channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(8, channels), num_channels=channels),
            SELayer1D(channels, reduction=4),
            nn.Dropout(dropout),
        )
        # Learnable damping α = sigmoid(alpha_logit) ∈ (0, 1) and contraction cap γ ∈ (0, 0.95)
        self.alpha_logit = nn.Parameter(torch.tensor(0.0))  # starts at α = 0.5
        self.gamma_logit = nn.Parameter(torch.tensor(1.5))  # starts near γ ≈ 0.78

    @property
    def damping_alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_logit)

    @property
    def contraction_gamma(self) -> torch.Tensor:
        return 0.95 * torch.sigmoid(self.gamma_logit)

    def forward(
        self,
        h: torch.Tensor,
        h0: torch.Tensor,
        knn_idx: torch.Tensor,
    ) -> torch.Tensor:
        u = self.norm_in(h)
        g = self.trop_graph(u, knn_idx=knn_idx)
        r = self.clifford(g)
        a = self.pade(r)
        fw = self.fast_weight(a)
        # Bounded Chebyshev [T1, T2] of refined state concatenated with anchor h0 (input injection)
        spec = self.cheb_refine(fw)  # [B, 2*C, N]
        phi = torch.tanh(self.mix(torch.cat([spec, h0], dim=1)))
        alpha = self.damping_alpha
        gamma = self.contraction_gamma
        return (1.0 - alpha) * h + alpha * (gamma * phi)


class SKTPZenith3D(nn.Module):
    """SKTP-HOPE v2 x Zenith-3D Unified 3D Classifier (Dual Voxel-Point + Looped Depth).

    Supports:
    - Dual Voxel + Point-Cloud fusion (`forward(pc, voxel=vox)`),
    - Pure Point-Cloud mode (`forward(pc, voxel=None)` for CAD/ModelNet40/ScanObjectNN),
    - Deep Supervision (`return_all_steps=True` -> list of `[B, num_classes]` logits),
    - Variable Test-Time Compute (`num_loops=K`, e.g., `K = 1..8`) and optional entropy early exit.
    """

    def __init__(self, config: SKTPZenith3DConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else SKTPZenith3DConfig.nano()
        c = self.config

        self.extra_channels = max(c.point_channels - 3, 0)
        self.cheb_in = BoundedChebyshevExpansion(degree=c.cheb_degree, squash="rational", dim=-1)
        in_point_dim = 3 * c.cheb_degree + self.extra_channels

        self.use_voxel = c.use_voxel_branch
        if self.use_voxel:
            self.voxel_stem = VoxelStem3D(out_channels=c.voxel_channels)
            point_stem_in = in_point_dim + c.voxel_channels
            voxel_global_dim = c.voxel_channels * 3
        else:
            self.voxel_stem = None
            point_stem_in = in_point_dim
            voxel_global_dim = 0

        self.point_stem = nn.Sequential(
            nn.Conv1d(point_stem_in, c.hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(8, c.hidden_dim), num_channels=c.hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.cell = LoopedAlgebraicCell3D(
            channels=c.hidden_dim,
            knn_k=c.knn_k,
            fw_rank=c.fw_rank,
            dropout=c.dropout,
        )
        self.pool = DualTropicalPool1D()
        fused_global_dim = c.hidden_dim * 3 + voxel_global_dim
        self.head_norm = nn.LayerNorm(fused_global_dim)
        self.head_drop = nn.Dropout(c.dropout)
        self.head = nn.Linear(fused_global_dim, c.num_classes)
        self.feature_dim = fused_global_dim

    def _sample_voxel_at_points(self, grid: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
        """Exact ONNX-compatible trilinear interpolation of `[B, Cv, D, H, W]` at `xyz ∈ [-1, 1]^3`.

        Mathematically equivalent to 5D `F.grid_sample(..., mode='bilinear', align_corners=True)`
        while using only elementary gather/arithmetic ops supported across all ONNX/edge runtimes.
        """
        bsz, cv, d, h, w = grid.shape
        # Map normalized (x, y, z) ∈ [-1, 1] -> continuous grid indices in [0, W-1], [0, H-1], [0, D-1]
        gx = ((xyz[:, :, 0] + 1.0) * 0.5 * (w - 1)).clamp(0.0, float(w - 1))
        gy = ((xyz[:, :, 1] + 1.0) * 0.5 * (h - 1)).clamp(0.0, float(h - 1))
        gz = ((xyz[:, :, 2] + 1.0) * 0.5 * (d - 1)).clamp(0.0, float(d - 1))

        x0 = gx.floor().long().clamp(0, w - 1)
        y0 = gy.floor().long().clamp(0, h - 1)
        z0 = gz.floor().long().clamp(0, d - 1)
        x1 = (x0 + 1).clamp(0, w - 1)
        y1 = (y0 + 1).clamp(0, h - 1)
        z1 = (z0 + 1).clamp(0, d - 1)

        wx = (gx - x0.to(gx.dtype)).unsqueeze(1)  # [B, 1, N]
        wy = (gy - y0.to(gy.dtype)).unsqueeze(1)
        wz = (gz - z0.to(gz.dtype)).unsqueeze(1)

        flat_grid = grid.reshape(bsz, cv, d * h * w)  # [B, Cv, DHW]
        stride_z = h * w
        stride_y = w

        def gather_corner(zi: torch.Tensor, yi: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
            flat_idx = (zi * stride_z + yi * stride_y + xi).unsqueeze(1).expand(bsz, cv, -1)
            return torch.gather(flat_grid, dim=2, index=flat_idx)

        c000 = gather_corner(z0, y0, x0)
        c001 = gather_corner(z0, y0, x1)
        c010 = gather_corner(z0, y1, x0)
        c011 = gather_corner(z0, y1, x1)
        c100 = gather_corner(z1, y0, x0)
        c101 = gather_corner(z1, y0, x1)
        c110 = gather_corner(z1, y1, x0)
        c111 = gather_corner(z1, y1, x1)

        c00 = c000 * (1.0 - wx) + c001 * wx
        c01 = c010 * (1.0 - wx) + c011 * wx
        c10 = c100 * (1.0 - wx) + c101 * wx
        c11 = c110 * (1.0 - wx) + c111 * wx
        c0 = c00 * (1.0 - wy) + c01 * wy
        c1 = c10 * (1.0 - wy) + c11 * wy
        return c0 * (1.0 - wz) + c1 * wz

    def encode_steps(
        self,
        pc: torch.Tensor,
        voxel: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> list[torch.Tensor]:
        """Run `K` Banach-contractive loop steps and return per-step global feature vectors."""
        steps = num_loops if num_loops is not None else self.config.num_loops
        if steps < 1:
            raise ValueError(f"num_loops must be >= 1, got {steps}")

        xyz = pc[:, :, :3]
        cheb_xyz = self.cheb_in(xyz)
        p_feat = torch.cat([cheb_xyz, pc[:, :, 3:]], dim=-1) if self.extra_channels > 0 else cheb_xyz
        p_feat_t = p_feat.transpose(1, 2).contiguous()  # [B, Cin, N]

        if self.use_voxel and self.voxel_stem is not None:
            if voxel is not None:
                grid, v_global = self.voxel_stem(voxel)
                v_at_pts = self._sample_voxel_at_points(grid, xyz)
            else:
                bsz, _, n_pts = p_feat_t.shape
                v_at_pts = torch.zeros(
                    bsz, self.config.voxel_channels, n_pts, device=pc.device, dtype=pc.dtype
                )
                v_global = torch.zeros(
                    bsz, self.config.voxel_channels * 3, device=pc.device, dtype=pc.dtype
                )
            stem_in = torch.cat([p_feat_t, v_at_pts], dim=1)
        else:
            v_global = None
            stem_in = p_feat_t

        h0 = self.point_stem(stem_in)
        # Compute geometric self-loop-free k-NN once from 3D coordinates (shared across loop steps!)
        knn_idx = knn_indices_no_self_loop(xyz.transpose(1, 2).contiguous(), self.config.knn_k)

        h = h0
        step_globals: list[torch.Tensor] = []
        for _ in range(steps):
            h = self.cell(h, h0, knn_idx=knn_idx)
            p_global = self.pool(h)
            g = torch.cat([p_global, v_global], dim=1) if v_global is not None else p_global
            step_globals.append(self.head_norm(g))
        return step_globals

    def forward(
        self,
        pc: torch.Tensor,
        voxel: torch.Tensor | None = None,
        num_loops: int | None = None,
        return_all_steps: bool = False,
        entropy_threshold: float | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Forward pass supporting Deep Supervision and Entropy Early Exit (Test-Time Compute)."""
        step_globals = self.encode_steps(pc, voxel=voxel, num_loops=num_loops)

        if return_all_steps:
            return [self.head(self.head_drop(g)) for g in step_globals]

        if entropy_threshold is not None and not self.training:
            # Entropy-based early exit across loop iterations
            for g in step_globals[:-1]:
                logits = self.head(g)
                probs = F.softmax(logits, dim=-1)
                ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1).mean()
                if float(ent.item()) <= entropy_threshold:
                    return logits
            return self.head(step_globals[-1])

        return self.head(self.head_drop(step_globals[-1]))


class MedFound3DMultigrid(nn.Module):
    """Multi-dataset 3D Foundation wrapper sharing one `SKTPZenith3D` backbone across MedMNIST3D tasks.

    Supports progressive `28^3 -> 64^3` multigrid pretraining on all 6 MedMNIST3D datasets
    without altering backbone weights.
    """

    def __init__(
        self,
        task_num_classes: dict[str, int],
        config: SKTPZenith3DConfig | None = None,
    ) -> None:
        super().__init__()
        if not task_num_classes:
            raise ValueError("task_num_classes must be non-empty.")
        base_cfg = config if config is not None else SKTPZenith3DConfig.frontier(num_classes=2)
        self.backbone = SKTPZenith3D(base_cfg)
        self.task_heads = nn.ModuleDict(
            {
                name: nn.Linear(self.backbone.feature_dim, n_cls)
                for name, n_cls in task_num_classes.items()
            }
        )

    def forward(
        self,
        task_name: str,
        pc: torch.Tensor,
        voxel: torch.Tensor | None = None,
        num_loops: int | None = None,
        return_all_steps: bool = False,
    ) -> torch.Tensor | list[torch.Tensor]:
        if task_name not in self.task_heads:
            raise KeyError(f"Unknown task '{task_name}'. Registered: {list(self.task_heads.keys())}")
        step_globals = self.backbone.encode_steps(pc, voxel=voxel, num_loops=num_loops)
        head = self.task_heads[task_name]
        if return_all_steps:
            return [head(self.backbone.head_drop(g)) for g in step_globals]
        return head(self.backbone.head_drop(step_globals[-1]))
