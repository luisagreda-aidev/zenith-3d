"""Unified MedMNIST3D loader supporting all 6/6 official 3D datasets (28^3 and 64^3).

Zero dependency on `sklearn`/`medmnist` binary extensions: loads official Zenodo `.npz`
archives directly via `numpy` + `urllib`, preserving strict `train` / `val` / `test`
split provenance to prevent data leakage.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from sktp_hope.data.preprocessing import (
    AnatomicalAugment3D,
    volume_to_float01,
    volume_to_pointcloud,
    volumes_to_pointclouds_batch,
)

SplitName = Literal["train", "val", "test"]
DEFAULT_MEDMNIST_ROOT = Path.home() / ".medmnist"


@dataclass(frozen=True)
class MedMNIST3DInfo:
    """Official MedMNIST v2 / MedMNIST+ 3D dataset specification."""

    name: str
    num_classes: int
    task: Literal["binary-class", "multi-class"]
    preserve_laterality: bool
    is_binary_mask: bool
    alpha_intensity: float
    zenodo_record: str = "10519652"

    def filename(self, size: int = 28) -> str:
        if size == 28:
            return f"{self.name}.npz"
        if size == 64:
            return f"{self.name}_64.npz"
        raise ValueError(f"Unsupported MedMNIST3D resolution: {size}. Use 28 or 64.")

    def download_url(self, size: int = 28) -> str:
        return f"https://zenodo.org/records/{self.zenodo_record}/files/{self.filename(size)}?download=1"


MEDMNIST3D_REGISTRY: dict[str, MedMNIST3DInfo] = {
    "organmnist3d": MedMNIST3DInfo(
        name="organmnist3d",
        num_classes=11,
        task="multi-class",
        preserve_laterality=True,  # Kidney-L/R, Femur-L/R, Lung-L/R must NEVER be 180-flipped!
        is_binary_mask=False,
        alpha_intensity=0.60,
    ),
    "nodulemnist3d": MedMNIST3DInfo(
        name="nodulemnist3d",
        num_classes=2,
        task="binary-class",
        preserve_laterality=False,
        is_binary_mask=False,
        alpha_intensity=0.50,
    ),
    "fracturemnist3d": MedMNIST3DInfo(
        name="fracturemnist3d",
        num_classes=3,
        task="multi-class",
        preserve_laterality=False,
        is_binary_mask=False,
        alpha_intensity=0.25,  # Edge/fracture-weighted importance
    ),
    "adrenalmnist3d": MedMNIST3DInfo(
        name="adrenalmnist3d",
        num_classes=2,
        task="binary-class",
        preserve_laterality=False,
        is_binary_mask=False,
        alpha_intensity=0.35,
    ),
    "vesselmnist3d": MedMNIST3DInfo(
        name="vesselmnist3d",
        num_classes=2,
        task="binary-class",
        preserve_laterality=False,
        is_binary_mask=True,
        alpha_intensity=0.50,
    ),
    "synapsemnist3d": MedMNIST3DInfo(
        name="synapsemnist3d",
        num_classes=2,
        task="binary-class",
        preserve_laterality=False,
        is_binary_mask=False,
        alpha_intensity=0.45,
    ),
}


def ensure_medmnist3d_npz(
    dataset_name: str,
    root: str | Path = DEFAULT_MEDMNIST_ROOT,
    size: int = 28,
    download: bool = True,
) -> Path:
    """Locate or download an official MedMNIST3D `.npz` archive."""
    key = dataset_name.lower()
    if key not in MEDMNIST3D_REGISTRY:
        raise KeyError(
            f"Unknown MedMNIST3D dataset '{dataset_name}'. "
            f"Available: {sorted(MEDMNIST3D_REGISTRY.keys())}"
        )
    info = MEDMNIST3D_REGISTRY[key]
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    npz_path = root_path / info.filename(size=size)
    if not npz_path.exists():
        if not download:
            raise FileNotFoundError(f"Dataset file not found: {npz_path}")
        url = info.download_url(size=size)
        urllib.request.urlretrieve(url, str(npz_path))
    return npz_path


class MedMNIST3DDataset(Dataset):
    """Dual Voxel + Point-Cloud dataset with strict split provenance tags.

    Returns `(voxel, point_cloud, label)`:
    - `voxel`: `torch.FloatTensor` of shape `[1, D, H, W]` in `[0, 1]`
    - `point_cloud`: `torch.FloatTensor` of shape `[N, C]` (`C = 8` with normals, `5` without)
    - `label`: `torch.LongTensor` scalar class index
    """

    def __init__(
        self,
        dataset_name: str,
        split: SplitName,
        root: str | Path = DEFAULT_MEDMNIST_ROOT,
        size: int = 28,
        num_points: int = 512,
        include_normals: bool = True,
        augment: bool = False,
        download: bool = True,
        precompute_pointclouds: bool = True,
        seed: int = 42,
        raw_arrays: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split '{split}'. Must be 'train', 'val', or 'test'.")
        if split != "train" and augment:
            raise ValueError(
                f"Anti-leakage guard: augmentation MUST NOT be enabled on split='{split}'."
            )

        key = dataset_name.lower()
        if key not in MEDMNIST3D_REGISTRY:
            raise KeyError(f"Unknown dataset '{dataset_name}'.")

        self.dataset_name = key
        self.info = MEDMNIST3D_REGISTRY[key]
        self.split: SplitName = split
        self.size = size
        self.num_points = num_points
        self.include_normals = include_normals
        self.seed = seed

        if raw_arrays is not None:
            images, labels = raw_arrays
        else:
            npz_path = ensure_medmnist3d_npz(key, root=root, size=size, download=download)
            data = np.load(npz_path)
            images = data[f"{split}_images"]
            labels = data[f"{split}_labels"]

        self.images = np.asarray(images)
        self.labels = np.asarray(labels).reshape(-1).astype(np.int64)
        self.augmenter = (
            AnatomicalAugment3D(preserve_laterality=self.info.preserve_laterality)
            if augment
            else None
        )

        self._pcs: np.ndarray | None = None
        if precompute_pointclouds:
            cache_file: Path | None = None
            if raw_arrays is None:
                cache_dir = Path(root) / "pc_cache"
                cache_dir.mkdir(parents=True, exist_ok=True)
                nrm_tag = "n8" if self.include_normals else "n5"
                cache_file = (
                    cache_dir
                    / f"{key}_{size}_{split}_p{self.num_points}_{nrm_tag}_s{self.seed}.npy"
                )
            if cache_file is not None and cache_file.exists():
                self._pcs = np.load(cache_file)
            else:
                self._pcs = volumes_to_pointclouds_batch(
                    self.images,
                    num_points=self.num_points,
                    alpha_intensity=self.info.alpha_intensity,
                    include_normals=self.include_normals,
                    seed=self.seed,
                )
                if cache_file is not None:
                    np.save(cache_file, self._pcs)

    @property
    def num_classes(self) -> int:
        return self.info.num_classes

    @property
    def point_dim(self) -> int:
        return 8 if self.include_normals else 5

    def class_counts(self) -> np.ndarray:
        return np.bincount(self.labels, minlength=self.num_classes)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vol_f = volume_to_float01(self.images[idx])
        vox = torch.from_numpy(vol_f[None, :, :, :])  # [1, D, H, W]

        if self._pcs is not None:
            pc_np = self._pcs[idx]
        else:
            pc_np = volume_to_pointcloud(
                self.images[idx],
                num_points=self.num_points,
                alpha_intensity=self.info.alpha_intensity,
                include_normals=self.include_normals,
                seed=self.seed + idx,
            )
        pc = torch.from_numpy(pc_np)

        if self.augmenter is not None:
            vox, pc = self.augmenter(vox, pc)

        label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return vox, pc, label


def create_medmnist3d_splits(
    dataset_name: str,
    root: str | Path = DEFAULT_MEDMNIST_ROOT,
    size: int = 28,
    num_points: int = 512,
    include_normals: bool = True,
    download: bool = True,
    seed: int = 42,
    augment_train: bool = True,
) -> tuple[MedMNIST3DDataset, MedMNIST3DDataset, MedMNIST3DDataset]:
    """Create canonical `(train_ds, val_ds, test_ds)` with strict split isolation."""
    train_ds = MedMNIST3DDataset(
        dataset_name,
        split="train",
        root=root,
        size=size,
        num_points=num_points,
        include_normals=include_normals,
        augment=augment_train,
        download=download,
        seed=seed,
    )
    val_ds = MedMNIST3DDataset(
        dataset_name,
        split="val",
        root=root,
        size=size,
        num_points=num_points,
        include_normals=include_normals,
        augment=False,
        download=download,
        seed=seed + 10_000,
    )
    test_ds = MedMNIST3DDataset(
        dataset_name,
        split="test",
        root=root,
        size=size,
        num_points=num_points,
        include_normals=include_normals,
        augment=False,
        download=download,
        seed=seed + 20_000,
    )
    return train_ds, val_ds, test_ds
