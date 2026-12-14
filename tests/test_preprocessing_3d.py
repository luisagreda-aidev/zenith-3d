"""Tests for 3D preprocessing, binary-mask sampling, and laterality-safe augmentation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sktp_hope.data.medmnist3d import MEDMNIST3D_REGISTRY, MedMNIST3DDataset
from sktp_hope.data.preprocessing import (
    AnatomicalAugment3D,
    BatchAnatomicalAugment3D,
    volume_to_pointcloud,
)


def test_continuous_and_binary_volume_extraction() -> None:
    rng = np.random.default_rng(123)
    cont_vol = rng.integers(0, 256, size=(28, 28, 28), dtype=np.uint8)
    pc8 = volume_to_pointcloud(cont_vol, num_points=256, include_normals=True, seed=7)
    pc5 = volume_to_pointcloud(cont_vol, num_points=256, include_normals=False, seed=7)

    assert pc8.shape == (256, 8)
    assert pc5.shape == (256, 5)
    assert np.isfinite(pc8).all()
    assert pc8[:, :3].min() >= -1.0 - 1e-6 and pc8[:, :3].max() <= 1.0 + 1e-6
    assert pc8[:, 3].min() >= 0.0 and pc8[:, 3].max() <= 1.0 + 1e-6
    assert np.abs(pc8[:, 5:8]).max() < 1.0

    # Binary vessel-like diagonal tube spanning entire Z range [0..27]
    vessel = np.zeros((28, 28, 28), dtype=np.uint8)
    for z in range(28):
        vessel[z, max(0, z - 1) : min(28, z + 2), max(0, z - 1) : min(28, z + 2)] = 255
    pc_v = volume_to_pointcloud(vessel, num_points=128, include_normals=True, seed=7)
    assert pc_v.shape == (128, 8)
    # Must span both bottom (z < -0.7) and top (z > 0.7) of the vessel tree
    assert pc_v[:, 2].min() < -0.7 and pc_v[:, 2].max() > 0.7


def test_laterality_preserving_augmentation() -> None:
    """Right-side organ centroid (x = +0.7, y = 0, z = 0) stays strictly in x > 0 under OrganMNIST3D aug."""
    aug = AnatomicalAugment3D(preserve_laterality=True, max_angle_deg=10.0, jitter_std=0.005)
    vox = torch.full((1, 28, 28, 28), 0.5)
    pc = torch.zeros((64, 8))
    pc[:, 0] = 0.7  # Right hemisphere
    pc[:, 3] = 0.5

    rng = np.random.default_rng(99)
    for _ in range(30):
        _, pc_aug = aug(vox, pc, rng=rng)
        assert float(pc_aug[:, 0].mean()) > 0.5, "Laterality-safe aug must never flip Left/Right organs!"


def test_synchronized_voxel_and_pointcloud_so3_rotation() -> None:
    """Voxel rotation MUST remain spatially aligned with point-cloud SO(3) rotation."""
    d = 28
    lin = torch.linspace(-1.0, 1.0, d)
    zz, yy, xx = torch.meshgrid(lin, lin, lin, indexing="ij")
    p0 = torch.tensor([0.35, -0.25, 0.20], dtype=torch.float32)
    blob = torch.exp(-((xx - p0[0]) ** 2 + (yy - p0[1]) ** 2 + (zz - p0[2]) ** 2) / (2.0 * 0.18**2))
    vox = blob.unsqueeze(0)  # [1, D, H, W]

    pc = torch.zeros((4, 8), dtype=torch.float32)
    pc[0, :3] = p0
    pc[1, :3] = torch.tensor([-0.3, 0.2, -0.1])
    pc[:, 3] = 1.0

    aug = AnatomicalAugment3D(
        preserve_laterality=False,
        jitter_std=0.0,
        intensity_scale_range=(1.0, 1.0),
        intensity_shift_range=(0.0, 0.0),
        gamma_range=(1.0, 1.0),
        point_dropout_prob=0.0,
    )
    rng = np.random.default_rng(2026)
    for _ in range(10):
        vox_rot, pc_rot = aug(vox, pc, rng=rng)
        # Sample rotated voxel at rotated point p0' -> MUST recover the peak (~0.90-1.0)!
        grid_pt = pc_rot[0, :3].view(1, 1, 1, 1, 3)
        sampled = torch.nn.functional.grid_sample(
            vox_rot.unsqueeze(0), grid_pt, mode="bilinear", align_corners=True
        ).item()
        anti_pt = (-pc_rot[0, :3]).view(1, 1, 1, 1, 3)
        sampled_anti = torch.nn.functional.grid_sample(
            vox_rot.unsqueeze(0), anti_pt, mode="bilinear", align_corners=True
        ).item()
        assert sampled > 0.88, f"Voxel-point misalignment after SO(3) rotation: peak={sampled:.4f}"
        assert sampled_anti < 0.05, f"Unexpected mass at antipodal point: {sampled_anti:.4f}"

    # Also verify GPU-style BatchAnatomicalAugment3D synchronization on a batch of 4
    b_aug = BatchAnatomicalAugment3D(
        preserve_laterality=False,
        jitter_std=0.0,
        intensity_scale_range=(1.0, 1.0),
        intensity_shift_range=(0.0, 0.0),
        gamma_range=(1.0, 1.0),
        point_dropout_prob=0.0,
    )
    vox_b = vox.unsqueeze(0).repeat(4, 1, 1, 1, 1)
    pc_b = pc.unsqueeze(0).repeat(4, 1, 1)
    vox_b_rot, pc_b_rot = b_aug(vox_b, pc_b)
    assert vox_b_rot is not None
    for b in range(4):
        gp = pc_b_rot[b, 0, :3].view(1, 1, 1, 1, 3)
        val = torch.nn.functional.grid_sample(
            vox_b_rot[b : b + 1], gp, mode="bilinear", align_corners=True
        ).item()
        assert val > 0.88, f"Batch voxel-point misalignment at item {b}: peak={val:.4f}"


def test_medmnist3d_registry_has_all_six_datasets_and_blocks_val_augment() -> None:
    expected = {
        "organmnist3d",
        "nodulemnist3d",
        "fracturemnist3d",
        "adrenalmnist3d",
        "vesselmnist3d",
        "synapsemnist3d",
    }
    assert set(MEDMNIST3D_REGISTRY.keys()) == expected
    assert MEDMNIST3D_REGISTRY["organmnist3d"].preserve_laterality is True

    dummy_imgs = np.random.randint(0, 255, size=(4, 28, 28, 28), dtype=np.uint8)
    dummy_lbls = np.array([0, 1, 0, 1], dtype=np.int64)

    with pytest.raises(ValueError, match="Anti-leakage guard"):
        MedMNIST3DDataset("nodulemnist3d", split="val", augment=True, raw_arrays=(dummy_imgs, dummy_lbls))
    with pytest.raises(ValueError, match="Anti-leakage guard"):
        MedMNIST3DDataset("nodulemnist3d", split="test", augment=True, raw_arrays=(dummy_imgs, dummy_lbls))
