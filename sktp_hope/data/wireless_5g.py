"""Clean 5G Massive MIMO CSI time-series benchmark (zero-leakage chronological splits).

Fixes all v1 crashes and leakage bugs in `SKTP_HOPE_5G_Real_CSI.py`:
- Chronological `train` / `val` / `test` splitting (zero future-to-past temporal leakage!).
- Exact matching flattened input/target shapes `[N, F] -> [N, F]`.
- Training-only normalization statistics (`train_max`) applied to `val` and `test`.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset


def generate_3gpp_synthetic_csi(
    n_timesteps: int = 1200,
    n_subcarriers: int = 16,
    n_antennas: int = 8,
    velocity_kmh: float = 60.0,
    snr_db: float = 20.0,
    seed: int = 42,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Generate chronologically split `(train, val, test)` 3GPP Rayleigh + Jakes Doppler CSI pairs."""
    if n_timesteps < 30:
        raise ValueError("n_timesteps must be >= 30 for chronological train/val/test splits.")

    rng = np.random.default_rng(seed)
    h_re = rng.normal(size=(n_timesteps, n_subcarriers, n_antennas)).astype(np.float32)
    h_im = rng.normal(size=(n_timesteps, n_subcarriers, n_antennas)).astype(np.float32)
    h_raw = np.sqrt(h_re * h_re + h_im * h_im + 1e-8) / np.sqrt(2.0)

    # Jakes AR(1) temporal Doppler correlation
    fc = 3.5e9
    c_light = 3.0e8
    fd = (velocity_kmh * 1000.0 / 3600.0) * fc / c_light
    rho = float(np.exp(-2.0 * np.pi * fd * 0.001))
    innov_scale = float(np.sqrt(max(1.0 - rho * rho, 1e-8)))

    h_corr = np.empty_like(h_raw)
    h_corr[0] = h_raw[0]
    for t in range(1, n_timesteps):
        h_corr[t] = rho * h_corr[t - 1] + innov_scale * h_raw[t]

    noise_std = float(10.0 ** (-snr_db / 20.0))
    h_noisy = np.clip(h_corr + rng.normal(0.0, noise_std, size=h_corr.shape).astype(np.float32), 0.0, None)

    # Next-step forecasting pairs (t -> t+1) without wrap-around np.roll leakage!
    x_all = h_noisy[:-1].reshape(n_timesteps - 1, -1)
    y_all = h_noisy[1:].reshape(n_timesteps - 1, -1)

    n = len(x_all)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    # Fit normalization strictly on training split ONLY (zero val/test statistics leakage)
    scale = float(x_all[:n_train].max()) + 1e-8
    x_all = (x_all / scale).astype(np.float32)
    y_all = (y_all / scale).astype(np.float32)

    return {
        "train": (x_all[:n_train], y_all[:n_train]),
        "val": (x_all[n_train : n_train + n_val], y_all[n_train : n_train + n_val]),
        "test": (x_all[n_train + n_val :], y_all[n_train + n_val :]),
    }


class CSITimeSeriesDataset(Dataset):
    """Strict split-tagged 5G CSI regression dataset."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        split: Literal["train", "val", "test"],
        noise_std: float = 0.0,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")
        if split != "train" and noise_std > 0.0:
            raise ValueError("Anti-leakage guard: noise augmentation forbidden on val/test.")
        self.split = split
        self.x = torch.from_numpy(np.asarray(x, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.float32))
        if self.x.shape != self.y.shape:
            raise ValueError(f"CSI input/target shape mismatch: {self.x.shape} vs {self.y.shape}")
        self.noise_std = noise_std

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        xi = self.x[idx]
        if self.noise_std > 0.0:
            xi = xi + torch.randn_like(xi) * self.noise_std
        return xi, self.y[idx]
