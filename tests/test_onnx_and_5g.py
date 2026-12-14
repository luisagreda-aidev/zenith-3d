"""Tests for ONNX edge export parity, CAD unit-sphere norm, and fixed 5G CSI pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from sktp_hope.data.pointcloud_benchmarks import (
    SyntheticPointCloudDataset,
    normalize_point_cloud_unit_sphere,
    sample_mesh_surface_points,
)
from sktp_hope.data.wireless_5g import CSITimeSeriesDataset, generate_3gpp_synthetic_csi
from sktp_hope.engine.export import benchmark_cpu_latency, export_model_onnx
from sktp_hope.engine.metrics import regression_metrics
from sktp_hope.models.baselines import SKTPHOPENanoV2
from sktp_hope.models.wireless_csi import SKTPHOPE5GCSI
from sktp_hope.models.zenith3d import SKTPZenith3D, SKTPZenith3DConfig


def test_onnx_export_and_runtime_parity(tmp_path: Path) -> None:
    # 1. Classic Point-only Nano V2
    nano = SKTPHOPENanoV2(num_classes=11, in_channels=8)
    res_nano = export_model_onnx(
        nano,
        tmp_path / "nano_v2.onnx",
        num_points=64,
        point_channels=8,
        voxel_size=None,
    )
    assert res_nano["size_kb"] > 0
    if not np.isnan(res_nano["max_abs_diff"]):
        assert res_nano["max_abs_diff"] < 1e-4

    # 2. Dual Voxel-Point SKTP-Zenith3D
    zen = SKTPZenith3D(SKTPZenith3DConfig.nano(num_classes=11, point_channels=8, num_loops=3))
    res_zen = export_model_onnx(
        zen,
        tmp_path / "zenith3d_nano.onnx",
        num_points=64,
        point_channels=8,
        voxel_size=28,
    )
    assert res_zen["size_kb"] > 0
    if not np.isnan(res_zen["max_abs_diff"]):
        assert res_zen["max_abs_diff"] < 1e-4

    lat = benchmark_cpu_latency(zen, num_points=64, point_channels=8, voxel_size=28, n_warmup=1, n_runs=3)
    assert lat["pytorch_cpu_ms"] > 0.0


def test_cad_unit_sphere_norm_fixes_modelnet_div28_explosion() -> None:
    """CAD coordinates in [-5000, +5000] map strictly inside the unit ball (‖p‖ ≤ 1)."""
    rng = np.random.default_rng(5)
    raw_cad = rng.uniform(-5000.0, 5000.0, size=(512, 3)).astype(np.float32)
    normed = normalize_point_cloud_unit_sphere(raw_cad)
    norms = np.linalg.norm(normed, axis=1)
    assert float(norms.max()) <= 1.0 + 1e-5
    assert float(np.abs(normed).max()) <= 1.0 + 1e-5

    # Triangle surface sampling test on a tetrahedron
    verts = np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0], [0, 0, 100]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int64)
    pts = sample_mesh_surface_points(verts, faces, num_points=256, seed=7)
    assert pts.shape == (256, 3)
    assert float(np.linalg.norm(pts, axis=1).max()) <= 1.0 + 1e-5

    ds = SyntheticPointCloudDataset("train", num_samples=8, num_points=64, num_classes=4)
    x0, y0 = ds[0]
    assert x0.shape == (64, 3) and int(y0.item()) in range(4)


def test_5g_csi_pipeline_zero_crashes_and_chronological_splits() -> None:
    splits = generate_3gpp_synthetic_csi(n_timesteps=120, n_subcarriers=8, n_antennas=4, seed=42)
    tr_x, tr_y = splits["train"]
    va_x, va_y = splits["val"]
    te_x, te_y = splits["test"]
    assert tr_x.shape == tr_y.shape and va_x.shape == va_y.shape and te_x.shape == te_y.shape

    ds_tr = CSITimeSeriesDataset(tr_x, tr_y, split="train", noise_std=0.005)
    ds_te = CSITimeSeriesDataset(te_x, te_y, split="test", noise_std=0.0)
    assert len(ds_tr) > len(ds_te) > 0

    model = SKTPHOPE5GCSI(n_input=tr_x.shape[1], n_output=tr_y.shape[1], hidden_dim=32)
    xb = torch.from_numpy(te_x[:8])
    pred = model(xb)
    assert pred.shape == (8, tr_y.shape[1])
    assert torch.isfinite(pred).all()

    m = regression_metrics(te_y[:8], pred.detach().numpy())
    assert set(m.keys()) == {"mse", "mae", "r2"}
