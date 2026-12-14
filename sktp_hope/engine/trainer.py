"""Strictly zero-leakage training & sealed-test evaluation engine.

Architectural anti-leakage guarantees:
1. `fit()` accepts ONLY `(train_loader, val_loader)` and programmatically asserts
   `train_loader.dataset.split == 'train'` and `val_loader.dataset.split == 'val'`.
   Passing a `'test'` dataset to `fit()` raises `ValueError` immediately!
2. Selects **ONE single checkpoint** using deep-copied state_dict (fixing v1's shallow
   `.copy()` bug and dual-epoch ACC/AUC cherry-picking).
3. Uses Exponential Moving Average (`ModelEMA`) to eliminate high-variance overfitting on
   small validation splits (e.g., `OrganMNIST3D` `val = 161`).
4. Properly steps `OneCycleLR` per batch (ONLY when AMP scaler actually stepped) and
   `CosineAnnealingLR` per epoch (fixing v1's `scheduler.step(epoch + t_loss/N)` bug).
5. `evaluate_sealed_test()` unlocks the official `'test'` split **ONCE** on the frozen
   validation-selected checkpoint and reports `val`, `test`, `gap`, ECE, and 95% CI.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sktp_hope.engine.losses import DeepSupervisionLoss
from sktp_hope.engine.metrics import (
    ClassificationReport,
    bootstrap_ci,
    compute_classification_metrics,
)


def seed_everything(seed: int = 42) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelEMA:
    """Exponential Moving Average of model parameters for robust test generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must lie in [0, 1), got {decay}")
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)


@dataclass
class TrainConfig:
    """Hyperparameters for zero-leakage training."""

    epochs: int = 40
    lr: float = 2e-3
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    scheduler: Literal["onecycle", "cosine"] = "onecycle"
    select_metric: Literal["auc", "acc", "macro_f1"] = "auc"
    use_ema: bool = True
    ema_decay: float = 0.99
    use_deep_supervision: bool = True
    deep_supervision_decay: float = 0.6
    use_amp: bool = True
    seed: int = 42
    device: str = "auto"


@dataclass
class TrainResult:
    """Complete auditable training and validation summary (before sealed test evaluation)."""

    best_epoch: int
    select_metric: str
    best_val_report: ClassificationReport
    best_state_dict: dict[str, torch.Tensor]
    history: dict[str, list[float]] = field(default_factory=dict)


def _assert_dataset_split(loader: DataLoader, expected: str) -> None:
    ds = loader.dataset
    split = getattr(ds, "split", None)
    if split != expected:
        raise ValueError(
            f"Anti-leakage violation: expected loader with dataset.split=='{expected}', "
            f"got '{split}'."
        )


def _unpack_batch(
    batch: tuple,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Support both dual `(voxel, pc, label)` and point-only `(pc, label)` datasets."""
    nb = device.type == "cuda"
    if len(batch) == 3:
        vox, pc, y = batch
        return vox.to(device, non_blocking=nb), pc.to(device, non_blocking=nb), y.to(device, non_blocking=nb)
    if len(batch) == 2:
        pc, y = batch
        return None, pc.to(device, non_blocking=nb), y.to(device, non_blocking=nb)
    raise ValueError(f"Unsupported batch tuple length: {len(batch)}")


def _forward_model(
    model: nn.Module,
    pc: torch.Tensor,
    vox: torch.Tensor | None,
    return_all_steps: bool = False,
) -> torch.Tensor | list[torch.Tensor]:
    """Dispatch forward call transparently to dual-input (`SKTPZenith3D`), voxel, or point-only models."""
    if hasattr(model, "encode_steps"):
        return model(pc, voxel=vox, return_all_steps=return_all_steps)
    if getattr(model, "accepts_voxel", False):
        return model(pc, voxel=vox)
    return model(pc)


class ZeroLeakageTrainer:
    """Auditable, zero-leakage trainer with sealed one-shot test evaluation."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        config: TrainConfig | None = None,
        train_augmenter: object | None = None,
    ) -> None:
        self.config = config if config is not None else TrainConfig()
        if self.config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.device)

        self.model = model.to(self.device)
        self.base_criterion = criterion.to(self.device)
        self.train_augmenter = train_augmenter
        self.train_criterion: nn.Module = (
            DeepSupervisionLoss(self.base_criterion, step_decay=self.config.deep_supervision_decay)
            if self.config.use_deep_supervision and hasattr(model, "encode_steps")
            else self.base_criterion
        )
        self._test_evaluated = False

    @torch.no_grad()
    def evaluate_loader(self, model: nn.Module, loader: DataLoader) -> tuple[ClassificationReport, np.ndarray, np.ndarray]:
        model.eval()
        all_probs, all_targets = [], []
        total_loss = 0.0
        n_total = 0

        for batch in loader:
            vox, pc, y = _unpack_batch(batch, self.device)
            logits = _forward_model(model, pc, vox, return_all_steps=False)
            assert isinstance(logits, torch.Tensor)
            loss = self.base_criterion(logits, y)
            bs = y.size(0)
            total_loss += float(loss.item()) * bs
            n_total += bs
            all_probs.append(F.softmax(logits, dim=-1).cpu().numpy())
            all_targets.append(y.cpu().numpy())

        probs = np.concatenate(all_probs, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        report = compute_classification_metrics(targets, probs, avg_loss=total_loss / max(n_total, 1))
        return report, targets, probs

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> TrainResult:
        """Train using `train_loader` and select ONE checkpoint strictly on `val_loader`."""
        _assert_dataset_split(train_loader, "train")
        _assert_dataset_split(val_loader, "val")

        seed_everything(self.config.seed)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        steps_per_epoch = max(len(train_loader), 1)
        if self.config.scheduler == "onecycle":
            scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=self.config.lr,
                epochs=self.config.epochs,
                steps_per_epoch=steps_per_epoch,
                pct_start=0.2,
            )
            step_per_batch = True
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(self.config.epochs, 1),
            )
            step_per_batch = False

        use_cuda = self.device.type == "cuda"
        amp_enabled = self.config.use_amp and use_cuda
        amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
        use_scaler = amp_enabled and amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        ema = ModelEMA(self.model, decay=self.config.ema_decay) if self.config.use_ema else None

        history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": [], "val_auc": []}
        best_score = -float("inf")
        best_epoch = 0
        best_report: ClassificationReport | None = None
        best_state: dict[str, torch.Tensor] | None = None

        use_ds = isinstance(self.train_criterion, DeepSupervisionLoss)

        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            n_seen = 0

            for batch in train_loader:
                vox, pc, y = _unpack_batch(batch, self.device)
                if self.train_augmenter is not None:
                    vox, pc = self.train_augmenter(vox, pc)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(self.device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = _forward_model(self.model, pc, vox, return_all_steps=use_ds)
                    loss = self.train_criterion(out, y)

                if use_scaler:
                    prev_scale = scaler.get_scale()
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if self.config.grad_clip_norm > 0.0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    stepped = scaler.get_scale() >= prev_scale
                else:
                    loss.backward()
                    if self.config.grad_clip_norm > 0.0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                    optimizer.step()
                    stepped = True

                if stepped and step_per_batch:
                    scheduler.step()
                if ema is not None:
                    ema.update(self.model)

                bs = y.size(0)
                epoch_loss += float(loss.item()) * bs
                n_seen += bs

            if not step_per_batch:
                scheduler.step()

            eval_model = ema.ema if ema is not None else self.model
            val_report, _, _ = self.evaluate_loader(eval_model, val_loader)

            history["train_loss"].append(epoch_loss / max(n_seen, 1))
            history["val_loss"].append(val_report.loss)
            history["val_acc"].append(val_report.acc)
            history["val_auc"].append(val_report.auc)

            score = getattr(val_report, self.config.select_metric)
            if np.isnan(score):
                score = val_report.acc
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_report = val_report
                # Deep-copy weights to CPU so subsequent epochs NEVER mutate best checkpoint!
                best_state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}

        assert best_report is not None and best_state is not None
        self.model.load_state_dict(best_state)
        return TrainResult(
            best_epoch=best_epoch,
            select_metric=self.config.select_metric,
            best_val_report=best_report,
            best_state_dict=best_state,
            history=history,
        )

    def evaluate_sealed_test(
        self,
        train_result: TrainResult,
        test_loader: DataLoader,
        n_bootstrap: int = 200,
    ) -> dict[str, object]:
        """One-shot evaluation on the sealed official `test` split (guards against repeated test peeking)."""
        if self._test_evaluated:
            raise RuntimeError(
                "Anti-leakage lock: sealed test split was already evaluated for this trainer instance."
            )
        _assert_dataset_split(test_loader, "test")
        self._test_evaluated = True

        self.model.load_state_dict(train_result.best_state_dict)
        test_report, y_true, probs = self.evaluate_loader(self.model, test_loader)
        ci = bootstrap_ci(y_true, probs, n_bootstrap=n_bootstrap, seed=self.config.seed)

        val_r = train_result.best_val_report
        return {
            "best_epoch": train_result.best_epoch,
            "select_metric": train_result.select_metric,
            "val": val_r.to_dict(),
            "test": test_report.to_dict(),
            "val_to_test_gap": {
                "acc_delta": round(test_report.acc - val_r.acc, 6),
                "auc_delta": round(test_report.auc - val_r.auc, 6),
            },
            "test_bootstrap_ci95": {
                "acc": [round(ci["acc_ci95"][0], 6), round(ci["acc_ci95"][1], 6)],
                "auc": [round(ci["auc_ci95"][0], 6), round(ci["auc_ci95"][1], 6)],
            },
        }
