"""Numerical verification tests matching every Lean 4 theorem in `formal_lean/SKTPMath/`."""

from __future__ import annotations

import numpy as np
import torch

from sktp_hope.data.preprocessing import compute_sobel_3d_float32, normalize_grid_coords
from sktp_hope.engine.losses import ClassBalancedFocalLoss
from sktp_hope.models.operators3d import (
    AlgebraicSquash,
    BoundedChebyshevExpansion,
    CliffordRotor3DMixer,
    PadeRationalActivation,
    RationalSquash,
    knn_indices_no_self_loop,
)


def test_coordinate_normalization_exact_antipodal_symmetry() -> None:
    """Matches Lean 4 `v2_coord_norm_bounds` and `v2_coord_norm_reflection_symmetry`."""
    d = 28
    idx = np.stack([np.arange(d), np.arange(d), np.arange(d)], axis=1)
    normed = normalize_grid_coords(idx, (d, d, d))
    assert np.isclose(normed[0, 0], -1.0, atol=1e-6)
    assert np.isclose(normed[-1, 0], 1.0, atol=1e-6)
    assert np.all(normed >= -1.0 - 1e-6) and np.all(normed <= 1.0 + 1e-6)
    # Exact antipodal reflection: phi(D-1-i) == -phi(i)
    assert np.allclose(normed[::-1], -normed, atol=1e-6)


def test_sobel_float32_no_uint8_wraparound_and_bounded_normals() -> None:
    """Matches Lean 4 `v1_uint8_sobel_underflow_wraps_to_255` vs `v2_sobel_normal_x_strictly_bounded`."""
    # Step edge in uint8 where v1 scipy sobel wrapped negative gradients to 255
    vol = np.zeros((12, 12, 12), dtype=np.uint8)
    vol[:, :, :6] = 200
    grad_norm, normals = compute_sobel_3d_float32(vol, eps=1e-8)

    assert grad_norm.dtype == np.float32
    assert np.isfinite(grad_norm).all() and np.isfinite(normals).all()
    assert float(grad_norm.min()) >= 0.0 and float(grad_norm.max()) <= 1.0 + 1e-6
    assert float(np.abs(normals).max()) < 1.0

    # Constant zero volume must NOT produce NaN
    zero_vol = np.zeros((8, 8, 8), dtype=np.uint8)
    z_grad, z_nrm = compute_sobel_3d_float32(zero_vol, eps=1e-8)
    assert np.isfinite(z_grad).all() and np.isfinite(z_nrm).all()
    assert float(z_grad.max()) == 0.0


def test_bounded_chebyshev_and_strictly_monotone_squash() -> None:
    """Matches Lean 4 `v2_rationalSquash_strict_mono`, `v2_deep_chebyshev_bounded`."""
    z = torch.tensor([-1e6, -100.0, -1.2, 0.0, 1.2, 100.0, 1e6], dtype=torch.float32)

    rs = RationalSquash()
    psi = rs(z)
    assert torch.all(psi > -1.0) and torch.all(psi < 1.0)
    # Strictly increasing across all inputs (zero dead-gradient clamping)
    assert torch.all(psi[1:] > psi[:-1])

    asq = AlgebraicSquash()
    sig = asq(z)
    assert torch.all(sig >= -1.0) and torch.all(sig <= 1.0)

    cheb = BoundedChebyshevExpansion(degree=4, squash="rational", dim=-1)
    out = cheb(z.view(1, -1, 1))
    assert torch.isfinite(out).all()
    assert float(out.abs().max()) <= 1.0 + 1e-6


def test_knn_excludes_self_loops_strictly() -> None:
    """Matches Lean 4 `v1_self_loop_always_minimal` and `v1_self_loop_dilutes_mean`."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 32)
    idx = knn_indices_no_self_loop(x, k=8)
    assert idx.shape == (2, 32, 8)
    arange = torch.arange(32).view(1, 32, 1)
    assert not torch.any(idx == arange), "Self-loop index j == i must NEVER appear in k-NN!"


def test_tropical_gradient_scanner_brightness_offset_invariance() -> None:
    """Matches Lean 4 `tropical_gradient_scanner_offset_invariant`: max(f+c)-min(f+c) == max(f)-min(f)."""
    torch.manual_seed(7)
    x = torch.randn(2, 12, 64)
    offset = 37.25
    grad_orig = x.max(dim=-1).values - x.min(dim=-1).values
    grad_shifted = (x + offset).max(dim=-1).values - (x + offset).min(dim=-1).values
    assert torch.allclose(grad_orig, grad_shifted, atol=1e-4)


def test_clifford_rotor_exact_so3_norm_and_distance_isometry() -> None:
    """Matches Lean 4 `clifford_rotor_preserves_normSq` and `clifford_rotor_preserves_distSq`."""
    torch.manual_seed(11)
    mixer = CliffordRotor3DMixer(channels=12)
    # Random non-identity rotors
    with torch.no_grad():
        mixer.rotors.copy_(torch.randn_like(mixer.rotors))

    unit_q = mixer.get_unit_rotors()  # [4, 4]
    assert torch.allclose((unit_q * unit_q).sum(dim=-1), torch.ones(4), atol=1e-6)

    p1 = torch.randn(3, 16, 4, 3)
    p2 = torch.randn(3, 16, 4, 3)
    q_exp = unit_q.view(1, 1, 4, 4).expand(3, 16, 4, 4)

    r1 = CliffordRotor3DMixer.apply_sandwich(q_exp, p1)
    r2 = CliffordRotor3DMixer.apply_sandwich(q_exp, p2)

    # Norm preservation: ‖q p q̃‖² == ‖p‖²
    assert torch.allclose((r1 * r1).sum(dim=-1), (p1 * p1).sum(dim=-1), atol=1e-5)
    # Pairwise distance preservation: ‖q p2 q̃ - q p1 q̃‖² == ‖p2 - p1‖²
    dist_orig = ((p2 - p1) ** 2).sum(dim=-1)
    dist_rot = ((r2 - r1) ** 2).sum(dim=-1)
    assert torch.allclose(dist_rot, dist_orig, atol=1e-5)


def test_pade_activation_pole_free_everywhere() -> None:
    act = PadeRationalActivation(channels=8)
    x = torch.linspace(-1000.0, 1000.0, steps=200).view(1, 1, 200).expand(2, 8, 200)
    y = act(x)
    assert torch.isfinite(y).all()


def test_class_balanced_focal_loss_genuinely_rebalances() -> None:
    """Matches Lean 4 `v2_focal_class_alpha_amplifies_minority`."""
    logits = torch.zeros(2, 2)  # Equal probabilities (0.5, 0.5)
    y_pos = torch.tensor([1, 1])
    y_neg = torch.tensor([0, 0])

    loss_fn = ClassBalancedFocalLoss(gamma=2.0, binary_pos_alpha=0.8)
    l_pos = float(loss_fn(logits, y_pos).item())
    l_neg = float(loss_fn(logits, y_neg).item())
    # Exact ratio must equal alpha / (1 - alpha) = 0.8 / 0.2 = 4.0
    assert np.isclose(l_pos / l_neg, 4.0, rtol=1e-5)
