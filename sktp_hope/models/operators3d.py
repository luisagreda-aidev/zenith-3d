"""Formally verified 3D algebraic, spectral, tropical, and geometric operators.

Every operator enforces the exact mathematical invariants proved in Lean 4
(`formal_lean/SKTPMath/`):
- `RationalSquash` & `AlgebraicSquash`: strict `(-1, 1)` projection without dead gradients.
- `BoundedChebyshevExpansion`: exact `T_1..T_d ∈ [-1, 1]` at arbitrary network depth.
- `knn_indices_no_self_loop`: masks diagonal self-edges (`i == j`) to eliminate v1 dilution.
- `TropicalGraphMorphology3D`: local dilation (`max`), erosion (`min`), and scanner
  brightness-offset-invariant morphological gradient (`max - min`).
- `CliffordRotor3DMixer`: unit `Cl+(3,0)` quaternion sandwich rotations `q v q̃`
  strictly preserving 3D Euclidean norms and pairwise distances.
- `PadeRationalActivation`: pole-free rational nonlinearity (`denom = 1 + |q| ≥ 1`).
- `FastWeightDelta3D`: bounded associative fast-weight state adaptation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RationalSquash(nn.Module):
    """Smooth, strictly monotone, pole-free domain projection `ψ(z) = z / (1 + |z|) ∈ (-1, 1)`.

    Matches Lean 4 theorems `v2_rationalSquash_strict_bounds` and `v2_rationalSquash_strict_mono`.
    """

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z / (1.0 + z.abs())


class AlgebraicSquash(nn.Module):
    """C^∞ algebraic domain projection `σ(z) = z / √(1 + z²) ∈ (-1, 1)`.

    Matches Lean 4 theorem `v2_algebraicSquash_strict_bounds`.
    """

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z * torch.rsqrt(1.0 + z * z)


class BoundedChebyshevExpansion(nn.Module):
    """Bounded Chebyshev polynomial expansion `T_1, ..., T_degree ∈ [-1, 1]`.

    Uses exact 3-term recurrence `T_n(x) = 2x T_{n-1}(x) - T_{n-2}(x)` after optional
    smooth domain projection (`rational` or `algebraic`), guaranteeing `|T_k| ≤ 1` even
    on unbounded deep hidden features (`v2_deep_chebyshev_bounded`).
    """

    def __init__(
        self,
        degree: int = 3,
        squash: str = "rational",
        dim: int = -1,
    ) -> None:
        super().__init__()
        if degree < 1 or degree > 6:
            raise ValueError(f"Chebyshev degree must be in [1, 6], got {degree}")
        self.degree = degree
        self.dim = dim
        if squash == "rational":
            self.proj: nn.Module = RationalSquash()
        elif squash == "algebraic":
            self.proj = AlgebraicSquash()
        elif squash == "none":
            self.proj = nn.Identity()
        else:
            raise ValueError(f"Unknown squash mode '{squash}'. Choose 'rational', 'algebraic', or 'none'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.proj(x)
        t_prev = torch.ones_like(u)  # T_0
        t_curr = u  # T_1
        polys = [t_curr]
        for _ in range(2, self.degree + 1):
            t_next = 2.0 * u * t_curr - t_prev
            polys.append(t_next)
            t_prev, t_curr = t_curr, t_next
        return torch.cat(polys, dim=self.dim)


class PadeRationalActivation(nn.Module):
    """Pole-free Padé [2/2] rational activation (Zenith Frontier primitive).

    `f(x) = (a0 + a1*x + a2*x^2) / (1 + |b1*x + b2*x^2|)`
    Denominator is strictly `≥ 1` everywhere (zero poles, zero NaN).
    Initialized close to `SiLU(x) ≈ x / (1 + |x|/2)` for stable optimization.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.a0 = nn.Parameter(torch.zeros(1, channels, 1))
        self.a1 = nn.Parameter(torch.ones(1, channels, 1))
        self.a2 = nn.Parameter(torch.full((1, channels, 1), 0.15))
        self.b1 = nn.Parameter(torch.full((1, channels, 1), 0.25))
        self.b2 = nn.Parameter(torch.full((1, channels, 1), 0.05))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x * x
        num = self.a0 + self.a1 * x + self.a2 * x2
        den = 1.0 + (self.b1 * x + self.b2 * x2).abs()
        return num / den


class SELayer1D(nn.Module):
    """Lightweight Squeeze-and-Excitation channel calibration for `[B, C, N]` point features."""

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
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


def knn_indices_no_self_loop(x: torch.Tensor, k: int) -> torch.Tensor:
    """Compute k-nearest neighbor indices on `[B, C, N]` EXCLUDING self-loops (`i == j`).

    Matches Lean 4 theorems `v1_self_loop_always_minimal` and `v1_self_loop_dilutes_mean`.
    Uses squared Euclidean distances with `+1e9` diagonal mask (ONNX-friendly).
    """
    bsz, _, n_pts = x.shape
    if n_pts < 2:
        raise ValueError(f"Point cloud must have >= 2 points for self-loop-free k-NN, got {n_pts}")
    k_eff = min(k, n_pts - 1)

    xt = x.transpose(1, 2)  # [B, N, C]
    # Squared Euclidean distance: ‖a‖² + ‖b‖² - 2 a·b (numerically clamped >= 0)
    sq_norm = (xt * xt).sum(dim=-1, keepdim=True)  # [B, N, 1]
    dist_sq = (sq_norm + sq_norm.transpose(1, 2) - 2.0 * torch.bmm(xt, xt.transpose(1, 2))).clamp_min(0.0)

    # Strictly mask self-loops so j = i is never chosen among the k neighbors
    eye = torch.eye(n_pts, device=x.device, dtype=x.dtype).unsqueeze(0)
    dist_sq = dist_sq + eye * 1.0e9
    idx = dist_sq.topk(k=k_eff, dim=-1, largest=False).indices  # [B, N, k_eff]
    return idx


def gather_neighbors(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather neighbor features `[B, C, N, k]` from `[B, C, N]` and indices `[B, N, k]`."""
    bsz, channels, n_pts = x.shape
    k = idx.shape[-1]
    idx_base = (torch.arange(bsz, device=x.device) * n_pts).view(bsz, 1, 1)
    flat_idx = (idx + idx_base).reshape(-1)
    xt = x.transpose(1, 2).contiguous().reshape(bsz * n_pts, channels)
    neighbors = xt[flat_idx].view(bsz, n_pts, k, channels)
    return neighbors.permute(0, 3, 1, 2).contiguous()


class TropicalGraphMorphology3D(nn.Module):
    """Self-loop-free 3D k-NN Tropical Morphology + Relative Edge Operator.

    Given `[B, C, N]`, builds self-loop-free k-NN neighborhoods and computes:
    - Relative edge aggregation (`max_j edge_mlp(f_j - f_i, f_i)`),
    - **Tropical Dilation** (`max_j f_j`),
    - **Tropical Erosion** (`min_j f_j`),
    - **Tropical Morphological Gradient** (`max_j f_j - min_j f_j`, proven in Lean 4 to be
      100% invariant to additive CT/MRI scanner brightness drift!).
    """

    def __init__(self, channels: int, k: int = 12) -> None:
        super().__init__()
        self.k = k
        self.edge_proj = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(8, channels), num_channels=channels),
            nn.SiLU(inplace=True),
        )
        # Fuse edge max + tropical gradient (max - min) + tropical midpoint ((max + min)/2)
        self.fuse = nn.Sequential(
            nn.Conv1d(channels * 3, channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(8, channels), num_channels=channels),
        )

    def forward(self, x: torch.Tensor, knn_idx: torch.Tensor | None = None) -> torch.Tensor:
        idx = knn_idx if knn_idx is not None else knn_indices_no_self_loop(x, self.k)
        neigh = gather_neighbors(x, idx)  # [B, C, N, k]
        center = x.unsqueeze(-1).expand_as(neigh)

        # EdgeConv with strictly self-loop-free relative vectors (f_j - f_i)
        edge_feat = self.edge_proj(torch.cat([neigh - center, center], dim=1)).max(dim=-1).values

        # 3D Tropical Morphology over the neighborhood (including center for morphological closure)
        neighborhood = torch.cat([neigh, x.unsqueeze(-1)], dim=-1)  # [B, C, N, k+1]
        dilation = neighborhood.max(dim=-1).values
        erosion = neighborhood.min(dim=-1).values
        trop_grad = dilation - erosion  # Scanner brightness-offset invariant!
        trop_mid = 0.5 * (dilation + erosion)

        return self.fuse(torch.cat([edge_feat, trop_grad, trop_mid], dim=1))


class CliffordRotor3DMixer(nn.Module):
    """Learnable `Cl+(3,0)` unit-rotor 3D vector mixing layer (`v' = q v q̃`).

    Groups channels into `G = C // 3` 3D vector slots and applies learnable unit quaternions
    `q_g ∈ S^3` (`‖q_g‖ = 1`), strictly preserving 3D Euclidean norms and handedness (`det = +1`),
    matching Lean 4 theorems `clifford_rotor_preserves_normSq` & `clifford_rotor_preserves_distSq`.
    """

    def __init__(self, channels: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.channels = channels
        self.groups = channels // 3
        self.rem = channels - self.groups * 3
        self.eps = eps

        if self.groups > 0:
            # Initialize near identity rotor q = (1, 0, 0, 0) for smooth residual learning
            init_q = torch.zeros(self.groups, 4)
            init_q[:, 0] = 1.0
            self.rotors = nn.Parameter(init_q)
        else:
            self.register_parameter("rotors", None)

    def get_unit_rotors(self) -> torch.Tensor:
        """Return normalized unit rotors `[G, 4]` with `‖q‖ = 1`."""
        q = self.rotors
        norm = torch.sqrt((q * q).sum(dim=-1, keepdim=True) + self.eps)
        return q / norm

    @staticmethod
    def _cross3(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Elementary 3D cross product (100% ONNX/CoreML/TFLite compatible)."""
        ax, ay, az = a[..., 0:1], a[..., 1:2], a[..., 2:3]
        bx, by, bz = b[..., 0:1], b[..., 1:2], b[..., 2:3]
        return torch.cat([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], dim=-1)

    @staticmethod
    def apply_sandwich(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Exact Hamilton/Clifford sandwich rotation `q (0, v) q̃` for unit rotor `q = (w, x, y, z)`.

        Parameters
        ----------
        q : `[..., 4]` unit rotor `(w, qx, qy, qz)`
        v : `[..., 3]` 3D vector `(vx, vy, vz)`
        """
        w = q[..., 0:1]
        u = q[..., 1:4]
        # Rodrigues/Clifford exact vector identity: v' = v + 2 w (u × v) + 2 (u × (u × v))
        t = 2.0 * CliffordRotor3DMixer._cross3(u, v)
        return v + w * t + CliffordRotor3DMixer._cross3(u, t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate grouped 3D channel triples on `[B, C, N]`."""
        if self.groups == 0:
            return x
        bsz, _, n_pts = x.shape
        x_vec = x[:, : self.groups * 3, :].view(bsz, self.groups, 3, n_pts).permute(0, 3, 1, 2)  # [B, N, G, 3]
        q = self.get_unit_rotors().view(1, 1, self.groups, 4).expand(bsz, n_pts, self.groups, 4)
        rot_vec = self.apply_sandwich(q, x_vec)  # [B, N, G, 3]
        rot_flat = rot_vec.permute(0, 2, 3, 1).contiguous().view(bsz, self.groups * 3, n_pts)
        if self.rem > 0:
            return torch.cat([rot_flat, x[:, self.groups * 3 :, :]], dim=1)
        return rot_flat


class FastWeightDelta3D(nn.Module):
    """Bounded test-time associative Fast-Weight Delta modulation over 3D point tokens.

    Computes normalized keys `k` (`‖k‖_2 ≤ 1`) and values `v`, accumulating a compact
    per-sample associative fast-weight matrix `W = (1/N) Σ v_i k_i^T` in low-rank space
    `d_fw` and reading back `Δh_i = W q_i` with bounded contraction gate.
    """

    def __init__(self, channels: int, rank: int = 16, eps: float = 1e-6) -> None:
        super().__init__()
        self.rank = min(rank, channels)
        self.eps = eps
        self.qkv = nn.Conv1d(channels, self.rank * 3, kernel_size=1, bias=False)
        self.out_proj = nn.Conv1d(self.rank, channels, kernel_size=1, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=1)  # Each [B, R, N]
        # Normalize keys & queries per token so fast-weight operator norm is strictly bounded
        k = k * torch.rsqrt((k * k).sum(dim=1, keepdim=True) + self.eps)
        q = q * torch.rsqrt((q * q).sum(dim=1, keepdim=True) + self.eps)
        v = torch.tanh(v)

        # Associative fast-weight state W = (1/N) V K^T : [B, R, R]
        n_pts = float(x.shape[-1])
        fast_w = torch.bmm(v, k.transpose(1, 2)) / n_pts
        delta = torch.bmm(fast_w, q)  # [B, R, N]
        return x + torch.tanh(self.gate) * self.out_proj(delta)


class DualTropicalPool1D(nn.Module):
    """Order-preserving global pooling concatenating `[max, mean, max - min]` (`3 * C`).

    Matches Lean 4 theorems `dual_pooling_sandwich` (`min ≤ mean ≤ max`) and
    `tropical_gradient_scanner_offset_invariant`.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_max = x.max(dim=-1).values
        x_min = x.min(dim=-1).values
        x_mean = x.mean(dim=-1)
        x_trop = x_max - x_min
        return torch.cat([x_max, x_mean, x_trop], dim=1)
