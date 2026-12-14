"""Strict anti-leakage tests for ZeroLeakageTrainer and pure-NumPy clinical metrics."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from sktp_hope.data.medmnist3d import MedMNIST3DDataset
from sktp_hope.engine.losses import ClassBalancedFocalLoss, DeepSupervisionLoss
from sktp_hope.engine.medfound3d import (
    MedFound3DConfig,
    MedFound3DPretrainer,
    evaluate_scanner_brightness_ood,
    evaluate_ttc_banach_scaling,
    transfer_medfound_weights,
)
from sktp_hope.engine.metrics import (
    binary_roc_auc,
    expected_calibration_error,
    macro_ovr_roc_auc,
)
from sktp_hope.engine.trainer import TrainConfig, ZeroLeakageTrainer
from sktp_hope.models.zenith3d import MedFound3DMultigrid, SKTPZenith3D, SKTPZenith3DConfig


def _make_synthetic_medmnist3d_splits(seed: int = 7):
    rng = np.random.default_rng(seed)

    def make_split(n: int):
        imgs = rng.integers(0, 80, size=(n, 28, 28, 28), dtype=np.uint8)
        lbls = np.array([i % 2 for i in range(n)], dtype=np.int64)
        for i in range(n):
            if lbls[i] == 1:
                imgs[i, 10:18, 10:18, 10:18] = 220
        return imgs, lbls

    tr = MedMNIST3DDataset(
        "nodulemnist3d", split="train", num_points=48, augment=True, raw_arrays=make_split(16), seed=seed
    )
    va = MedMNIST3DDataset(
        "nodulemnist3d", split="val", num_points=48, augment=False, raw_arrays=make_split(10), seed=seed + 1
    )
    te = MedMNIST3DDataset(
        "nodulemnist3d", split="test", num_points=48, augment=False, raw_arrays=make_split(12), seed=seed + 2
    )
    return tr, va, te


def test_pure_numpy_auc_and_ece_exact() -> None:
    y = np.array([0, 0, 1, 1])
    assert np.isclose(binary_roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
    assert np.isclose(binary_roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)
    assert np.isclose(binary_roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)

    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    assert np.isclose(macro_ovr_roc_auc(y, probs), 1.0)
    ece = expected_calibration_error(y, probs, n_bins=10)
    assert 0.0 <= ece <= 1.0


def test_trainer_blocks_test_leakage_and_double_test_peeking() -> None:
    tr, va, te = _make_synthetic_medmnist3d_splits()
    tr_loader = DataLoader(tr, batch_size=8, shuffle=True)
    va_loader = DataLoader(va, batch_size=8, shuffle=False)
    te_loader = DataLoader(te, batch_size=8, shuffle=False)

    model = SKTPZenith3D(SKTPZenith3DConfig.nano(num_classes=2, point_channels=8, num_loops=2))
    criterion = ClassBalancedFocalLoss(gamma=1.5, binary_pos_alpha=0.5)
    trainer = ZeroLeakageTrainer(
        model,
        criterion,
        config=TrainConfig(epochs=2, lr=3e-3, use_amp=False, device="cpu", seed=42),
    )

    # 1. Passing `test` split as validation MUST FAIL immediately!
    with pytest.raises(ValueError, match="Anti-leakage violation"):
        trainer.fit(tr_loader, te_loader)

    # 2. Proper Train -> Val -> Sealed Test run succeeds
    res = trainer.fit(tr_loader, va_loader)
    assert 1 <= res.best_epoch <= 2

    # Verify best_state_dict is an independent deep copy (mutating live weights does not corrupt it)
    snap_val = res.best_state_dict["head.weight"].clone()
    with torch.no_grad():
        model.head.weight.zero_()
    assert torch.equal(res.best_state_dict["head.weight"], snap_val)

    # 3. Evaluate sealed test ONCE
    sealed = trainer.evaluate_sealed_test(res, te_loader, n_bootstrap=30)
    assert "val" in sealed and "test" in sealed and "val_to_test_gap" in sealed

    # 4. Second evaluation on sealed test MUST FAIL (anti-peeking lock)
    with pytest.raises(RuntimeError, match="Anti-leakage lock"):
        trainer.evaluate_sealed_test(res, te_loader, n_bootstrap=10)


def test_deep_supervision_loss_convex_bounds() -> None:
    base = torch.nn.CrossEntropyLoss()
    ds_loss = DeepSupervisionLoss(base, step_decay=0.6)
    weights = ds_loss.step_weights(4)
    assert np.isclose(sum(weights), 1.0)
    assert all(w > 0.0 for w in weights)

    targets = torch.tensor([0, 1, 2])
    step_logits = [torch.randn(3, 3) for _ in range(4)]
    indiv = [float(base(lg, targets).item()) for lg in step_logits]
    comb = float(ds_loss(step_logits, targets).item())
    assert min(indiv) - 1e-6 <= comb <= max(indiv) + 1e-6


def test_medfound3d_pretrainer_anti_leakage_transfer_and_diagnostics() -> None:
    tr, va, te = _make_synthetic_medmnist3d_splits(seed=11)
    tr_l = DataLoader(tr, batch_size=8, shuffle=True)
    va_l = DataLoader(va, batch_size=8, shuffle=False)
    te_l = DataLoader(te, batch_size=8, shuffle=False)

    mf = MedFound3DMultigrid(
        {"nodulemnist3d": 2},
        config=SKTPZenith3DConfig.nano(num_classes=2, point_channels=8, num_loops=2),
    )
    crit = {"nodulemnist3d": ClassBalancedFocalLoss(gamma=1.5)}
    pre = MedFound3DPretrainer(mf, crit, config=MedFound3DConfig(epochs=2, lr=2e-3, use_amp=False, device="cpu"))

    # Anti-leakage guard: passing test loader to fit_stage MUST raise ValueError
    with pytest.raises(ValueError, match="Anti-leakage violation"):
        pre.fit_stage("28^3", {"nodulemnist3d": tr_l}, {"nodulemnist3d": te_l})

    res = pre.fit_stage("28^3", {"nodulemnist3d": tr_l}, {"nodulemnist3d": va_l})
    assert 1 <= res.best_epoch <= 2

    # Transfer into standalone SKTPZenith3D classifier
    target = SKTPZenith3D(SKTPZenith3DConfig.nano(num_classes=2, point_channels=8, num_loops=2))
    transfer_medfound_weights(target, res.best_state_dict, task_name="nodulemnist3d")

    # Verify TTC Banach scaling and scanner brightness OOD evaluation run cleanly
    ttc = evaluate_ttc_banach_scaling(target, te_l, loop_counts=(1, 2, 3), device="cpu")
    assert set(ttc["metrics_by_k"].keys()) == {"1", "2", "3"}
    assert len(ttc["mean_state_delta_norm"]) == 2

    ood = evaluate_scanner_brightness_ood(target, te_l, shifts=(-0.10, 0.0, 0.10), device="cpu")
    assert set(ood.keys()) == {"-0.10", "+0.00", "+0.10"}
