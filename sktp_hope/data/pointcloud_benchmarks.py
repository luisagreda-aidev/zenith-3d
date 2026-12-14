"""Clean 3D CAD / scanned point-cloud preprocessing (ModelNet40 / ScanObjectNN).

Fixes all v1 defects in `SKTP_HOPE_Extended_Experiments/`:
- Replaces the catastrophic `/ 28.0 * 2.0 - 1.0` voxel normalization (which caused
  `T_3(10) = 3970` explosion on CAD meshes) with exact centroid + unit-sphere normalization
  strictly guaranteeing `‖p‖_2 ≤ 1` (`p_k ∈ [-1, 1]`).
- Implements proper area-weighted triangle surface sampling instead of clustering on raw
  mesh vertices.
- Enforces explicit `train` / `val` / `test` split creation (never leaks `test` into Optuna).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset


def normalize_point_cloud_unit_sphere(points: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Center a 3D point cloud at the origin and scale strictly inside the unit ball `‖p‖ ≤ 1`.

    Guarantees every coordinate lies inside `[-1, 1]` so Chebyshev polynomials `T_k` remain
    strictly bounded in `[-1, 1]` regardless of raw CAD units (mm, cm, m).
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) point cloud, got {pts.shape}")
    centroid = pts.mean(axis=0, keepdims=True)
    centered = pts - centroid
    max_norm = float(np.sqrt(np.sum(centered * centered, axis=1)).max())
    if max_norm <= eps:
        return np.zeros_like(centered, dtype=np.float32)
    return (centered / max_norm).astype(np.float32)


def sample_mesh_surface_points(
    vertices: np.ndarray,
    faces: np.ndarray,
    num_points: int = 1024,
    seed: int = 42,
) -> np.ndarray:
    """Uniformly sample points on a triangulated 3D mesh surface weighted by triangle area."""
    verts = np.asarray(vertices, dtype=np.float32)
    tris = np.asarray(faces, dtype=np.int64)
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) == 0:
        raise ValueError(f"Expected non-empty triangle faces (F, 3), got {tris.shape}")

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(areas.sum())
    rng = np.random.default_rng(seed)

    probs = areas / total_area if total_area > 1e-12 else np.full(len(tris), 1.0 / len(tris))
    chosen_faces = rng.choice(len(tris), size=num_points, replace=True, p=probs)

    # Uniform barycentric sampling inside each chosen triangle
    r1 = np.sqrt(rng.random(num_points, dtype=np.float32))[:, None]
    r2 = rng.random(num_points, dtype=np.float32)[:, None]
    pts = (1.0 - r1) * v0[chosen_faces] + (r1 * (1.0 - r2)) * v1[chosen_faces] + (r1 * r2) * v2[chosen_faces]
    return normalize_point_cloud_unit_sphere(pts)


class SyntheticPointCloudDataset(Dataset):
    """Deterministic multi-class geometric point-cloud dataset (spheres, cubes, cones, tori)
    for self-contained unit tests and ModelNet40/ScanObjectNN pipeline verification."""

    def __init__(
        self,
        split: Literal["train", "val", "test"],
        num_samples: int = 64,
        num_points: int = 256,
        num_classes: int = 4,
        seed: int = 42,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")
        self.split = split
        self.num_classes = num_classes
        split_offset = {"train": 0, "val": 10_000, "test": 20_000}[split]
        rng = np.random.default_rng(seed + split_offset)

        pcs = []
        labels = []
        for idx in range(num_samples):
            cls = idx % num_classes
            if cls == 0:  # Sphere
                pts = rng.normal(size=(num_points, 3)).astype(np.float32)
                pts /= np.linalg.norm(pts, axis=1, keepdims=True) + 1e-8
            elif cls == 1:  # Cube surface
                pts = rng.uniform(-1.0, 1.0, size=(num_points, 3)).astype(np.float32)
                axis = rng.integers(0, 3, size=num_points)
                sign = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=num_points)
                pts[np.arange(num_points), axis] = sign
            elif cls == 2:  # Torus
                u = rng.uniform(0.0, 2.0 * np.pi, size=num_points)
                v = rng.uniform(0.0, 2.0 * np.pi, size=num_points)
                r_maj, r_min = 0.7, 0.25
                x = (r_maj + r_min * np.cos(v)) * np.cos(u)
                y = (r_maj + r_min * np.cos(v)) * np.sin(u)
                z = r_min * np.sin(v)
                pts = np.stack([x, y, z], axis=1).astype(np.float32)
            else:  # Cone
                h = rng.uniform(-1.0, 1.0, size=num_points)
                r = 0.5 * (1.0 - h)
                theta = rng.uniform(0.0, 2.0 * np.pi, size=num_points)
                pts = np.stack([r * np.cos(theta), r * np.sin(theta), h], axis=1).astype(np.float32)

            pts = normalize_point_cloud_unit_sphere(pts + rng.normal(0.0, 0.01, size=pts.shape).astype(np.float32))
            pcs.append(pts)
            labels.append(cls)

        self.points = torch.from_numpy(np.stack(pcs, axis=0))
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.points[idx], self.labels[idx]
