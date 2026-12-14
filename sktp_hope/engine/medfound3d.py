"""Zero-leakage MedFound-3D Multigrid (28^3 -> 64^3) pretraining and clinical diagnostics.

Architectural guarantees:
1. Pretraining accepts ONLY `train` and `val` loaders across the 6 MedMNIST3D datasets;
   passing any `test` split raises `ValueError` immediately.
2. Progressive multigrid curriculum trains one shared `SKTPZenith3D` backbone at `28^3`
   and continues seamlessly at `64^3` without changing any weight shapes.
3. Diagnostics empirically test Lean 4 theorems on frozen checkpoints:
   - Banach Contraction & Test-Time Compute (TTC) scaling (`K = 1..8`),
   - CT/MRI Scanner Brightness-Offset OOD Shift (`voxel + c`),
   - Zero-Shot Multiresolution generalization (`28^3 <-> 64^3`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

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
from sktp_hope.engine.trainer import (
    ModelEMA,
    _assert_dataset_split,
    _forward_model,
    _unpack_batch,
    seed_everything,
)
from sktp_hope.models.zenith3d import MedFound3DMultigrid, SKTPZenith3D


@dataclass
class MedFound3DConfig:
    """Hyperparameters for one progressive multigrid pretraining stage."""

    epochs: int = 45
    lr: float = 2.5e-3
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.99
    deep_supervision_decay: float = 0.6
    use_amp: bool = True
    seed: int = 42
    device: str = "auto"


@dataclass
class MedFound3DStageResult:
    """Auditable output of one MedFound-3D pretraining stage (zero test exposure)."""

    stage_name: str
    best_epoch: int
    best_mean_val_auc: float
    per_task_val: dict[str, dict[str, float]]
    best_state_dict: dict[str, torch.Tensor]
    history: dict[str, list[float]] = field(default_factory=dict)


class MedFound3DPretrainer:
    """Strictly zero-leakage multi-dataset 3D Foundation pretrainer."""

    def __init__(
        self,
        model: MedFound3DMultigrid,
        task_criteria: dict[str, nn.Module],
        config: MedFound3DConfig | None = None,
        task_augmenters: dict[str, object] | None = None,
    ) -> None:
        self.config = config if config is not None else MedFound3DConfig()
        if self.config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.device)

        self.model = model.to(self.device)
        self.base_criteria = {k: v.to(self.device) for k, v in task_criteria.items()}
        self.task_augmenters = task_augmenters or {}
        self.ds_criteria = {
            k: DeepSupervisionLoss(v, step_decay=self.config.deep_supervision_decay)
            for k, v in self.base_criteria.items()
        }

    @torch.no_grad()
    def evaluate_tasks(
        self,
        model: MedFound3DMultigrid,
        loaders: dict[str, DataLoader],
    ) -> tuple[float, dict[str, ClassificationReport]]:
        model.eval()
        reports: dict[str, ClassificationReport] = {}
        aucs: list[float] = []
        for task, loader in loaders.items():
            all_probs, all_targets = [], []
            total_loss = 0.0
            n_total = 0
            crit = self.base_criteria[task]
            for batch in loader:
                vox, pc, y = _unpack_batch(batch, self.device)
                logits = model(task, pc, voxel=vox, return_all_steps=False)
                assert isinstance(logits, torch.Tensor)
                loss = crit(logits, y)
                bs = y.size(0)
                total_loss += float(loss.item()) * bs
                n_total += bs
                all_probs.append(F.softmax(logits, dim=-1).cpu().numpy())
                all_targets.append(y.cpu().numpy())
            probs = np.concatenate(all_probs, axis=0)
            targets = np.concatenate(all_targets, axis=0)
            rep = compute_classification_metrics(targets, probs, avg_loss=total_loss / max(n_total, 1))
            reports[task] = rep
            aucs.append(rep.auc if not np.isnan(rep.auc) else rep.acc)
        return float(np.mean(aucs)), reports

    def fit_stage(
        self,
        stage_name: str,
        train_loaders: dict[str, DataLoader],
        val_loaders: dict[str, DataLoader],
    ) -> MedFound3DStageResult:
        """Train across all tasks using ONLY `train` and `val` loaders."""
        task_names = sorted(train_loaders.keys())
        if not task_names or set(task_names) != set(val_loaders.keys()):
            raise ValueError("train_loaders and val_loaders must share the exact same non-empty task keys.")
        for t in task_names:
            _assert_dataset_split(train_loaders[t], "train")
            _assert_dataset_split(val_loaders[t], "val")

        seed_everything(self.config.seed)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        max_steps_per_epoch = max(max(len(train_loaders[t]), 1) for t in task_names)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.config.lr,
            epochs=self.config.epochs,
            steps_per_epoch=max_steps_per_epoch,
            pct_start=0.15,
        )

        use_cuda = self.device.type == "cuda"
        amp_enabled = self.config.use_amp and use_cuda
        amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
        use_scaler = amp_enabled and amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        ema = ModelEMA(self.model, decay=self.config.ema_decay)

        best_mean_auc = -float("inf")
        best_epoch = 0
        best_val_dict: dict[str, dict[str, float]] = {}
        best_state: dict[str, torch.Tensor] | None = None
        history: dict[str, list[float]] = {"train_loss": [], "mean_val_auc": []}

        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            iters = {t: iter(train_loaders[t]) for t in task_names}
            epoch_loss = 0.0

            for _ in range(max_steps_per_epoch):
                optimizer.zero_grad(set_to_none=True)
                step_loss_val = 0.0
                scale_factor = 1.0 / len(task_names)

                for t in task_names:
                    try:
                        batch = next(iters[t])
                    except StopIteration:
                        iters[t] = iter(train_loaders[t])
                        batch = next(iters[t])
                    vox, pc, y = _unpack_batch(batch, self.device)
                    aug = self.task_augmenters.get(t)
                    if aug is not None:
                        vox, pc = aug(vox, pc)
                    with torch.amp.autocast(self.device.type, dtype=amp_dtype, enabled=amp_enabled):
                        outs = self.model(t, pc, voxel=vox, return_all_steps=True)
                        loss = self.ds_criteria[t](outs, y) * scale_factor
                    if use_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    step_loss_val += float(loss.item())

                if use_scaler:
                    prev_scale = scaler.get_scale()
                    scaler.unscale_(optimizer)
                    if self.config.grad_clip_norm > 0.0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    stepped = scaler.get_scale() >= prev_scale
                else:
                    if self.config.grad_clip_norm > 0.0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                    optimizer.step()
                    stepped = True

                if stepped:
                    scheduler.step()
                ema.update(self.model)
                epoch_loss += step_loss_val

            mean_val_auc, val_reports = self.evaluate_tasks(ema.ema, val_loaders)
            history["train_loss"].append(epoch_loss / max(max_steps_per_epoch, 1))
            history["mean_val_auc"].append(mean_val_auc)

            if mean_val_auc > best_mean_auc:
                best_mean_auc = mean_val_auc
                best_epoch = epoch
                best_val_dict = {t: r.to_dict() for t, r in val_reports.items()}
                best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}

            if epoch == 1 or epoch % 10 == 0 or epoch == self.config.epochs:
                print(
                    f"  [MedFound-3D {stage_name}] Ep {epoch:02d}/{self.config.epochs} | "
                    f"loss={history['train_loss'][-1]:.4f} | mean_val_auc={mean_val_auc:.4f} "
                    f"(best={best_mean_auc:.4f} @ ep {best_epoch})",
                    flush=True,
                )

        assert best_state is not None
        self.model.load_state_dict(best_state)
        return MedFound3DStageResult(
            stage_name=stage_name,
            best_epoch=best_epoch,
            best_mean_val_auc=best_mean_auc,
            per_task_val=best_val_dict,
            best_state_dict=best_state,
            history=history,
        )

    @torch.no_grad()
    def evaluate_multitask_sealed_test(
        self,
        stage_result: MedFound3DStageResult,
        test_loaders: dict[str, DataLoader],
        n_bootstrap: int = 200,
    ) -> dict[str, dict[str, object]]:
        """Evaluate the frozen multi-task foundation model ONCE on each sealed official test split."""
        for loader in test_loaders.values():
            _assert_dataset_split(loader, "test")
        self.model.load_state_dict(stage_result.best_state_dict)
        self.model.eval()

        out: dict[str, dict[str, object]] = {}
        for task, loader in sorted(test_loaders.items()):
            all_probs, all_targets = [], []
            total_loss = 0.0
            n_total = 0
            crit = self.base_criteria[task]
            for batch in loader:
                vox, pc, y = _unpack_batch(batch, self.device)
                logits = self.model(task, pc, voxel=vox, return_all_steps=False)
                assert isinstance(logits, torch.Tensor)
                loss = crit(logits, y)
                bs = y.size(0)
                total_loss += float(loss.item()) * bs
                n_total += bs
                all_probs.append(F.softmax(logits, dim=-1).cpu().numpy())
                all_targets.append(y.cpu().numpy())
            probs = np.concatenate(all_probs, axis=0)
            targets = np.concatenate(all_targets, axis=0)
            rep = compute_classification_metrics(targets, probs, avg_loss=total_loss / max(n_total, 1))
            ci = bootstrap_ci(targets, probs, n_bootstrap=n_bootstrap, seed=self.config.seed)
            val_d = stage_result.per_task_val[task]
            out[task] = {
                "best_epoch": stage_result.best_epoch,
                "val": val_d,
                "test": rep.to_dict(),
                "val_to_test_gap": {
                    "acc_delta": round(rep.acc - float(val_d["acc"]), 6),
                    "auc_delta": round(rep.auc - float(val_d["auc"]), 6),
                },
                "test_bootstrap_ci95": {
                    "acc": [round(ci["acc_ci95"][0], 6), round(ci["acc_ci95"][1], 6)],
                    "auc": [round(ci["auc_ci95"][0], 6), round(ci["auc_ci95"][1], 6)],
                },
            }
        return out


def transfer_medfound_weights(
    target_model: SKTPZenith3D,
    medfound_state: dict[str, torch.Tensor],
    task_name: str | None = None,
) -> None:
    """Load pretrained `MedFound3DMultigrid` backbone (and optional task head) into `SKTPZenith3D`."""
    backbone_sd: dict[str, torch.Tensor] = {}
    for k, v in medfound_state.items():
        if k.startswith("backbone."):
            sub = k[len("backbone.") :]
            if not sub.startswith("head."):
                backbone_sd[sub] = v.clone()
    if task_name is not None:
        w_key = f"task_heads.{task_name}.weight"
        b_key = f"task_heads.{task_name}.bias"
        if w_key in medfound_state and b_key in medfound_state:
            backbone_sd["head.weight"] = medfound_state[w_key].clone()
            backbone_sd["head.bias"] = medfound_state[b_key].clone()
    missing, unexpected = target_model.load_state_dict(backbone_sd, strict=False)
    allowed_missing = {"head.weight", "head.bias"}
    bad_missing = [m for m in missing if m not in allowed_missing]
    if bad_missing or unexpected:
        raise RuntimeError(f"Weight transfer mismatch: missing={bad_missing}, unexpected={unexpected}")


@torch.no_grad()
def evaluate_ttc_banach_scaling(
    model: SKTPZenith3D,
    loader: DataLoader,
    loop_counts: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8),
    device: torch.device | str = "cuda",
) -> dict[str, object]:
    """Empirical test of Lean 4 Banach Contraction (`looped3d_k_step_contraction`) across `K=1..8`."""
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    model = model.to(dev).eval()
    max_k = max(loop_counts)

    per_k_probs: dict[int, list[np.ndarray]] = {k: [] for k in loop_counts}
    all_targets: list[np.ndarray] = []
    step_deltas = np.zeros(max_k - 1, dtype=np.float64)
    n_samples = 0

    for batch in loader:
        vox, pc, y = _unpack_batch(batch, dev)
        steps = model.encode_steps(pc, voxel=vox, num_loops=max_k)
        bs = y.size(0)
        n_samples += bs
        for idx in range(max_k - 1):
            diff_norm = (steps[idx + 1] - steps[idx]).norm(dim=-1).sum().item()
            step_deltas[idx] += diff_norm
        for k in loop_counts:
            logits = model.head(steps[k - 1])
            per_k_probs[k].append(F.softmax(logits, dim=-1).cpu().numpy())
        all_targets.append(y.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    k_metrics: dict[str, dict[str, float]] = {}
    for k in loop_counts:
        probs = np.concatenate(per_k_probs[k], axis=0)
        rep = compute_classification_metrics(y_true, probs)
        k_metrics[str(k)] = rep.to_dict()

    # Measure relative runtime for K=1 vs trained K vs max K on one fixed batch
    sample_batch = next(iter(loader))
    vox0, pc0, _ = _unpack_batch(sample_batch, dev)
    latencies_ms: dict[str, float] = {}
    for k in loop_counts:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            _ = model(pc0, voxel=vox0, num_loops=k)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms[str(k)] = round(((time.perf_counter() - t0) / 5.0) * 1000.0, 3)

    return {
        "damping_alpha": round(float(model.cell.damping_alpha.item()), 5),
        "contraction_gamma": round(float(model.cell.contraction_gamma.item()), 5),
        "mean_state_delta_norm": [round(float(x / max(n_samples, 1)), 5) for x in step_deltas],
        "metrics_by_k": k_metrics,
        "batch_latency_ms_by_k": latencies_ms,
    }


@torch.no_grad()
def evaluate_scanner_brightness_ood(
    model: nn.Module,
    loader: DataLoader,
    shifts: tuple[float, ...] = (-0.20, -0.10, 0.0, 0.10, 0.20),
    device: torch.device | str = "cuda",
) -> dict[str, dict[str, float]]:
    """Evaluate resilience under additive CT/MRI scanner brightness offsets `I -> clamp(I + c, 0, 1)`.

    Directly tests Lean 4 theorem `tropical_gradient_scanner_offset_invariant`.
    """
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    model = model.to(dev).eval()
    results: dict[str, dict[str, float]] = {}

    for c in shifts:
        all_probs, all_targets = [], []
        for batch in loader:
            vox, pc, y = _unpack_batch(batch, dev)
            pc_shift = pc.clone()
            if pc_shift.shape[-1] >= 4:
                pc_shift[:, :, 3] = torch.clamp(pc_shift[:, :, 3] + c, 0.0, 1.0)
            vox_shift = torch.clamp(vox + c, 0.0, 1.0) if vox is not None else None
            logits = _forward_model(model, pc_shift, vox_shift, return_all_steps=False)
            assert isinstance(logits, torch.Tensor)
            all_probs.append(F.softmax(logits, dim=-1).cpu().numpy())
            all_targets.append(y.cpu().numpy())
        probs = np.concatenate(all_probs, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        rep = compute_classification_metrics(targets, probs)
        results[f"{c:+.2f}"] = rep.to_dict()
    return results


@torch.no_grad()
def evaluate_zero_shot_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str = "cuda",
) -> dict[str, float]:
    """Evaluate a frozen model zero-shot on a different resolution loader (e.g., 28^3 -> 64^3)."""
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    model = model.to(dev).eval()
    all_probs, all_targets = [], []
    for batch in loader:
        vox, pc, y = _unpack_batch(batch, dev)
        logits = _forward_model(model, pc, vox, return_all_steps=False)
        assert isinstance(logits, torch.Tensor)
        all_probs.append(F.softmax(logits, dim=-1).cpu().numpy())
        all_targets.append(y.cpu().numpy())
    probs = np.concatenate(all_probs, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    return compute_classification_metrics(targets, probs).to_dict()
