"""Architecture tests for all v2 baselines, SKTP-Zenith3D, TTC scaling, and MedFound-3D."""

from __future__ import annotations

import pytest
import torch

from sktp_hope.cli import build_model
from sktp_hope.models.baselines import count_trainable_parameters
from sktp_hope.models.zenith3d import (
    MedFound3DMultigrid,
    SKTPZenith3D,
    SKTPZenith3DConfig,
)


@pytest.mark.parametrize(
    "arch",
    [
        "nano_v2",
        "graph_nano_v2",
        "edge_v2",
        "micro_v2",
        "green_v2",
        "fair_pointnet",
        "zenith3d_nano",
        "zenith3d_micro",
        "zenith3d_frontier",
    ],
)
def test_all_architectures_forward_and_finite_backward(arch: str) -> None:
    model = build_model(arch, num_classes=11, in_channels=8)
    pc = torch.randn(2, 64, 8)
    vox = torch.rand(2, 1, 28, 28, 28)

    out = model(pc, voxel=vox) if hasattr(model, "encode_steps") else model(pc)
    assert out.shape == (2, 11)
    assert torch.isfinite(out).all()

    loss = out.pow(2).mean()
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing gradient on {arch}.{name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {arch}.{name}"

    params = count_trainable_parameters(model)
    assert params > 0
    if arch.startswith("zenith3d_"):
        assert params < 350_000, f"{arch} exceeded sub-350K budget: {params:,}"


def test_zenith3d_multiresolution_28_and_64_plus_ttc_and_point_only() -> None:
    model = SKTPZenith3D(SKTPZenith3DConfig.nano(num_classes=3, point_channels=8))
    pc = torch.randn(2, 64, 8)
    vox28 = torch.rand(2, 1, 28, 28, 28)
    vox64 = torch.rand(2, 1, 64, 64, 64)

    # Same single set of weights works at 28^3, 64^3, and point-only (voxel=None)!
    out28 = model(pc, voxel=vox28)
    out64 = model(pc, voxel=vox64)
    out_pt = model(pc, voxel=None)
    assert out28.shape == out64.shape == out_pt.shape == (2, 3)

    # Deep supervision returns K step logits
    steps_out = model(pc, voxel=vox28, num_loops=5, return_all_steps=True)
    assert isinstance(steps_out, list) and len(steps_out) == 5
    assert all(s.shape == (2, 3) for s in steps_out)

    # Test-time compute early exit
    model.eval()
    out_ttc = model(pc, voxel=vox28, num_loops=6, entropy_threshold=10.0)
    assert out_ttc.shape == (2, 3)

    # Verify Banach contraction parameters remain strictly inside (0, 1)
    alpha = float(model.cell.damping_alpha.item())
    gamma = float(model.cell.contraction_gamma.item())
    assert 0.0 < alpha < 1.0
    assert 0.0 < gamma < 0.95


def test_medfound3d_multigrid_all_six_tasks() -> None:
    task_map = {
        "organmnist3d": 11,
        "nodulemnist3d": 2,
        "fracturemnist3d": 3,
        "adrenalmnist3d": 2,
        "vesselmnist3d": 2,
        "synapsemnist3d": 2,
    }
    mf = MedFound3DMultigrid(task_map, config=SKTPZenith3DConfig.nano(num_classes=2))
    pc = torch.randn(2, 64, 8)
    vox = torch.rand(2, 1, 28, 28, 28)
    for task, n_cls in task_map.items():
        logits = mf(task, pc, voxel=vox)
        assert logits.shape == (2, n_cls)
        assert torch.isfinite(logits).all()
