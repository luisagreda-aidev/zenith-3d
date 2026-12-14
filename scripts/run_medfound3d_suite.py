"""Full zero-leakage 6/6 MedMNIST3D (28^3 & 64^3) + MedFound-3D Multigrid publication suite.

Features:
- Strictly enforces zero test-split leakage via `ZeroLeakageTrainer` and `MedFound3DPretrainer`.
- Saves incremental JSON & best checkpoints after every run (100% crash/resume-safe).
- Runs four publication phases:
  1. `scratch28`: 6/6 MedMNIST3D at 28^3 across v2 baselines & SKTP-Zenith3D tiers (multi-seed).
  2. `scratch64`: 6/6 MedMNIST+ 3D at 64^3 across SKTP-Zenith3D tiers (multi-seed).
  3. `medfound`:  Progressive 28^3 -> 64^3 MedFound-3D Multigrid foundation pretraining
                  (zero-shot multi-task shared-backbone test + per-dataset zero-leakage FT
                  at both 28^3 and 64^3 across multi-seed).
  4. `diagnostics`: Empirical verification of Lean 4 theorems on frozen checkpoints:
                  - Test-Time Compute (TTC) Banach contraction scaling (K = 1..8),
                  - CT/MRI Scanner Brightness-Offset OOD Shift (c in [-0.20, +0.20]),
                  - Zero-Shot Multiresolution Transfer (28^3 <-> 64^3),
                  - ONNX FP32 export parity and CPU edge latency.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sktp_hope.cli import build_model
from sktp_hope.data.medmnist3d import MEDMNIST3D_REGISTRY, create_medmnist3d_splits
from sktp_hope.data.preprocessing import BatchAnatomicalAugment3D
from sktp_hope.engine.export import export_model_onnx
from sktp_hope.engine.losses import ClassBalancedFocalLoss, compute_class_weights
from sktp_hope.engine.medfound3d import (
    MedFound3DConfig,
    MedFound3DPretrainer,
    evaluate_scanner_brightness_ood,
    evaluate_ttc_banach_scaling,
    evaluate_zero_shot_loader,
    transfer_medfound_weights,
)
from sktp_hope.engine.trainer import TrainConfig, ZeroLeakageTrainer
from sktp_hope.models.baselines import count_trainable_parameters
from sktp_hope.models.zenith3d import MedFound3DMultigrid, SKTPZenith3D, SKTPZenith3DConfig

ALL_DATASETS = [
    "organmnist3d",
    "nodulemnist3d",
    "fracturemnist3d",
    "adrenalmnist3d",
    "vesselmnist3d",
    "synapsemnist3d",
]


def _worker_kwargs() -> dict[str, object]:
    """Use zero forked workers because point clouds are RAM-cached and augmentation runs on GPU."""
    return {"num_workers": 0, "pin_memory": torch.cuda.is_available()}


def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _zenith_cfg(arch: str, num_classes: int, point_channels: int = 8) -> SKTPZenith3DConfig:
    if arch == "zenith3d_nano":
        return SKTPZenith3DConfig.nano(num_classes=num_classes, point_channels=point_channels)
    if arch == "zenith3d_micro":
        return SKTPZenith3DConfig.micro(num_classes=num_classes, point_channels=point_channels)
    if arch == "zenith3d_frontier":
        return SKTPZenith3DConfig.frontier(num_classes=num_classes, point_channels=point_channels)
    raise ValueError(f"Unsupported MedFound-3D backbone arch: {arch}")


def _aggregate_seed_runs(runs: list[dict]) -> dict[str, float]:
    val_accs = [r["val"]["acc"] for r in runs]
    val_aucs = [r["val"]["auc"] for r in runs]
    test_accs = [r["test"]["acc"] for r in runs]
    test_aucs = [r["test"]["auc"] for r in runs]
    test_f1s = [r["test"]["macro_f1"] for r in runs]
    test_eces = [r["test"]["ece"] for r in runs]
    gap_accs = [r["val_to_test_gap"]["acc_delta"] for r in runs]
    gap_aucs = [r["val_to_test_gap"]["auc_delta"] for r in runs]
    return {
        "n_seeds": len(runs),
        "val_acc_mean": round(float(np.mean(val_accs)), 6),
        "val_acc_std": round(float(np.std(val_accs)), 6),
        "val_auc_mean": round(float(np.mean(val_aucs)), 6),
        "val_auc_std": round(float(np.std(val_aucs)), 6),
        "test_acc_mean": round(float(np.mean(test_accs)), 6),
        "test_acc_std": round(float(np.std(test_accs)), 6),
        "test_auc_mean": round(float(np.mean(test_aucs)), 6),
        "test_auc_std": round(float(np.std(test_aucs)), 6),
        "test_macro_f1_mean": round(float(np.mean(test_f1s)), 6),
        "test_ece_mean": round(float(np.mean(test_eces)), 6),
        "gap_acc_mean": round(float(np.mean(gap_accs)), 6),
        "gap_auc_mean": round(float(np.mean(gap_aucs)), 6),
    }


def _get_dataset_splits(
    cache: dict,
    ds_name: str,
    size: int,
    num_points: int,
    root: Path,
):
    key = (ds_name, size, num_points)
    if key not in cache:
        cache[key] = create_medmnist3d_splits(
            ds_name,
            root=root,
            size=size,
            num_points=num_points,
            seed=0,  # Deterministic geometric extraction; GPU-batched augmentation applied per step
            augment_train=False,
        )
    return cache[key]


def run_scratch_suite(
    out_dir: Path,
    results_path: Path,
    state: dict,
    ds_cache: dict,
    root: Path,
    *,
    section_key: str,
    archs: list[str],
    size: int,
    num_points: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seeds: list[int],
    datasets: list[str],
) -> None:
    sec = state.setdefault(section_key, {})
    ckpt_dir = out_dir / "checkpoints" / section_key
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    wk = _worker_kwargs()

    for arch in archs:
        arch_dict = sec.setdefault(arch, {})
        for ds_name in datasets:
            ds_dict = arch_dict.setdefault(ds_name, {"runs": []})
            done_seeds = {r["seed"] for r in ds_dict["runs"]}

            train_ds, val_ds, test_ds = _get_dataset_splits(ds_cache, ds_name, size, num_points, root)
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **wk)
            val_loader = DataLoader(val_ds, batch_size=max(batch_size, 64), shuffle=False, **wk)
            test_loader = DataLoader(test_ds, batch_size=max(batch_size, 64), shuffle=False, **wk)

            for seed in seeds:
                if seed in done_seeds:
                    print(f"[SKIP] {section_key} | {arch} | {ds_name} | seed={seed}", flush=True)
                    continue
                t0 = time.perf_counter()
                model = build_model(arch, num_classes=train_ds.num_classes, in_channels=train_ds.point_dim)
                cw = compute_class_weights(train_ds.labels, num_classes=train_ds.num_classes)
                criterion = ClassBalancedFocalLoss(gamma=1.5, class_weights=cw, label_smoothing=0.05)

                cfg = TrainConfig(epochs=epochs, lr=lr, seed=seed, ema_decay=0.985)
                gpu_aug = BatchAnatomicalAugment3D(preserve_laterality=train_ds.info.preserve_laterality)
                trainer = ZeroLeakageTrainer(model, criterion, config=cfg, train_augmenter=gpu_aug)
                tr_res = trainer.fit(train_loader, val_loader)
                sealed = trainer.evaluate_sealed_test(tr_res, test_loader, n_bootstrap=200)
                dt = time.perf_counter() - t0

                sealed["seed"] = seed
                sealed["size"] = size
                sealed["num_points"] = num_points
                sealed["trainable_params"] = count_trainable_parameters(model)
                sealed["wall_time_s"] = round(dt, 2)
                ds_dict["runs"].append(sealed)
                ds_dict["summary"] = _aggregate_seed_runs(ds_dict["runs"])

                # Save seed-42 (first seed) checkpoint for downstream diagnostics & ONNX
                if seed == seeds[0]:
                    torch.save(
                        tr_res.best_state_dict,
                        ckpt_dir / f"{arch}_{ds_name}_s{size}_seed{seed}.pt",
                    )

                _save_json(results_path, state)
                print(
                    f"[{section_key}] {arch:17s} | {ds_name:15s} | s={seed} | "
                    f"Val AUC={sealed['val']['auc']:.4f} Acc={sealed['val']['acc']*100:5.2f}% | "
                    f"TEST AUC={sealed['test']['auc']:.4f} Acc={sealed['test']['acc']*100:5.2f}% "
                    f"ECE={sealed['test']['ece']:.4f} | {dt:.1f}s",
                    flush=True,
                )


def run_medfound_suite(
    out_dir: Path,
    results_path: Path,
    state: dict,
    ds_cache: dict,
    root: Path,
    *,
    backbone_archs: list[str],
    num_points_28: int,
    num_points_64: int,
    pretrain_epochs_28: int,
    pretrain_epochs_64: int,
    ft_epochs_28: int,
    ft_epochs_64: int,
    batch_28: int,
    batch_64: int,
    seeds: list[int],
    datasets: list[str],
) -> None:
    mf_sec = state.setdefault("medfound_3d", {})
    ckpt_dir = out_dir / "checkpoints" / "medfound_3d"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    wk = _worker_kwargs()

    task_num_classes = {d: MEDMNIST3D_REGISTRY[d].num_classes for d in datasets}

    # Build all 28^3 and 64^3 loaders once
    train28, val28, test28, crit_map, aug_map = {}, {}, {}, {}, {}
    train64, val64, test64 = {}, {}, {}
    for d in datasets:
        tr28, va28, te28 = _get_dataset_splits(ds_cache, d, 28, num_points_28, root)
        train28[d] = DataLoader(tr28, batch_size=batch_28, shuffle=True, **wk)
        val28[d] = DataLoader(va28, batch_size=64, shuffle=False, **wk)
        test28[d] = DataLoader(te28, batch_size=64, shuffle=False, **wk)

        tr64, va64, te64 = _get_dataset_splits(ds_cache, d, 64, num_points_64, root)
        train64[d] = DataLoader(tr64, batch_size=batch_64, shuffle=True, **wk)
        val64[d] = DataLoader(va64, batch_size=64, shuffle=False, **wk)
        test64[d] = DataLoader(te64, batch_size=64, shuffle=False, **wk)

        cw = compute_class_weights(tr28.labels, num_classes=tr28.num_classes)
        crit_map[d] = ClassBalancedFocalLoss(gamma=1.5, class_weights=cw, label_smoothing=0.05)
        aug_map[d] = BatchAnatomicalAugment3D(preserve_laterality=tr28.info.preserve_laterality)

    for arch in backbone_archs:
        arch_sec = mf_sec.setdefault(arch, {})
        ckpt_28 = ckpt_dir / f"medfound_{arch}_stage28.pt"
        ckpt_64 = ckpt_dir / f"medfound_{arch}_stage64.pt"

        mf_model = MedFound3DMultigrid(
            task_num_classes=task_num_classes,
            config=_zenith_cfg(arch, num_classes=2, point_channels=8),
        )
        arch_sec["shared_backbone_params"] = count_trainable_parameters(mf_model.backbone)
        arch_sec["total_multitask_params"] = count_trainable_parameters(mf_model)

        # Phase 1A: Progressive Multigrid Stage 1 (28^3 across all 6 MedMNIST3D datasets)
        if not ckpt_28.exists() or "stage_28_multitask_test" not in arch_sec:
            print(f"\n=== MedFound-3D Phase 1A ({arch}, 28^3 across {len(datasets)} datasets) ===", flush=True)
            t0 = time.perf_counter()
            pre28 = MedFound3DPretrainer(
                mf_model,
                crit_map,
                config=MedFound3DConfig(epochs=pretrain_epochs_28, lr=2.5e-3, seed=42),
                task_augmenters=aug_map,
            )
            res28 = pre28.fit_stage("28^3", train28, val28)
            torch.save(res28.best_state_dict, ckpt_28)
            mt_test28 = pre28.evaluate_multitask_sealed_test(res28, test28, n_bootstrap=200)
            arch_sec["stage_28_meta"] = {
                "best_epoch": res28.best_epoch,
                "best_mean_val_auc": round(res28.best_mean_val_auc, 6),
                "wall_time_s": round(time.perf_counter() - t0, 2),
            }
            arch_sec["stage_28_multitask_test"] = mt_test28
            _save_json(results_path, state)
            mean_t28 = float(np.mean([v["test"]["auc"] for v in mt_test28.values()]))
            print(f"  -> Shared-Backbone 28^3 SEALED TEST Mean AUC = {mean_t28:.4f}", flush=True)
        else:
            mf_model.load_state_dict(torch.load(ckpt_28, map_location="cpu", weights_only=True))

        # Phase 1B: Progressive Multigrid Stage 2 (64^3 continuation on the EXACT SAME backbone!)
        if not ckpt_64.exists() or "stage_64_multitask_test" not in arch_sec:
            print(f"\n=== MedFound-3D Phase 1B ({arch}, 64^3 Multigrid Continuation) ===", flush=True)
            t0 = time.perf_counter()
            mf_model.load_state_dict(torch.load(ckpt_28, map_location="cpu", weights_only=True))
            pre64 = MedFound3DPretrainer(
                mf_model,
                crit_map,
                config=MedFound3DConfig(epochs=pretrain_epochs_64, lr=1.2e-3, seed=42),
                task_augmenters=aug_map,
            )
            res64 = pre64.fit_stage("64^3", train64, val64)
            torch.save(res64.best_state_dict, ckpt_64)
            mt_test64 = pre64.evaluate_multitask_sealed_test(res64, test64, n_bootstrap=200)
            arch_sec["stage_64_meta"] = {
                "best_epoch": res64.best_epoch,
                "best_mean_val_auc": round(res64.best_mean_val_auc, 6),
                "wall_time_s": round(time.perf_counter() - t0, 2),
            }
            arch_sec["stage_64_multitask_test"] = mt_test64
            _save_json(results_path, state)
            mean_t64 = float(np.mean([v["test"]["auc"] for v in mt_test64.values()]))
            print(f"  -> Shared-Backbone 64^3 SEALED TEST Mean AUC = {mean_t64:.4f}", flush=True)

        state28 = torch.load(ckpt_28, map_location="cpu", weights_only=True)
        state64 = torch.load(ckpt_64, map_location="cpu", weights_only=True)

        # Phase 2A (28^3 FT) & Phase 2B (64^3 FT) per-dataset zero-leakage specialization
        for ft_tag, size, pre_sd, tr_map, va_map, te_map, ft_ep, ft_lr in [
            ("ft_28", 28, state28, train28, val28, test28, ft_epochs_28, 1.0e-3),
            ("ft_64", 64, state64, train64, val64, test64, ft_epochs_64, 8.0e-4),
        ]:
            ft_sec = arch_sec.setdefault(ft_tag, {})
            for d in datasets:
                ds_dict = ft_sec.setdefault(d, {"runs": []})
                done_seeds = {r["seed"] for r in ds_dict["runs"]}
                n_cls = MEDMNIST3D_REGISTRY[d].num_classes

                for seed in seeds:
                    if seed in done_seeds:
                        print(f"[SKIP] medfound_{arch} {ft_tag} | {d} | seed={seed}", flush=True)
                        continue
                    t0 = time.perf_counter()
                    model = SKTPZenith3D(_zenith_cfg(arch, num_classes=n_cls, point_channels=8))
                    transfer_medfound_weights(model, pre_sd, task_name=d)
                    cfg = TrainConfig(epochs=ft_ep, lr=ft_lr, seed=seed, ema_decay=0.985)
                    trainer = ZeroLeakageTrainer(
                        model, crit_map[d], config=cfg, train_augmenter=aug_map[d]
                    )
                    tr_res = trainer.fit(tr_map[d], va_map[d])
                    sealed = trainer.evaluate_sealed_test(tr_res, te_map[d], n_bootstrap=200)
                    dt = time.perf_counter() - t0

                    sealed["seed"] = seed
                    sealed["size"] = size
                    sealed["trainable_params"] = count_trainable_parameters(model)
                    sealed["wall_time_s"] = round(dt, 2)
                    ds_dict["runs"].append(sealed)
                    ds_dict["summary"] = _aggregate_seed_runs(ds_dict["runs"])

                    if seed == seeds[0]:
                        torch.save(
                            tr_res.best_state_dict,
                            ckpt_dir / f"medfound_{arch}_{ft_tag}_{d}_seed{seed}.pt",
                        )

                    _save_json(results_path, state)
                    print(
                        f"[MedFound-{ft_tag}] {arch:17s} | {d:15s} | s={seed} | "
                        f"Val AUC={sealed['val']['auc']:.4f} Acc={sealed['val']['acc']*100:5.2f}% | "
                        f"TEST AUC={sealed['test']['auc']:.4f} Acc={sealed['test']['acc']*100:5.2f}% "
                        f"ECE={sealed['test']['ece']:.4f} | {dt:.1f}s",
                        flush=True,
                    )


def run_diagnostics_suite(
    out_dir: Path,
    results_path: Path,
    state: dict,
    ds_cache: dict,
    root: Path,
    *,
    num_points_28: int,
    num_points_64: int,
    datasets: list[str],
    seed0: int,
) -> None:
    diag = state.setdefault("diagnostics", {})
    wk = _worker_kwargs()
    mf_ckpt_dir = out_dir / "checkpoints" / "medfound_3d"
    s28_ckpt_dir = out_dir / "checkpoints" / "scratch_28"

    # 1. Test-Time Compute (TTC) Banach Contraction Scaling (K = 1..8) across all 6 datasets (64^3 MedFound frontier)
    ttc_sec = diag.setdefault("ttc_banach_scaling_64", {})
    for d in datasets:
        if d in ttc_sec:
            continue
        ckpt = mf_ckpt_dir / f"medfound_zenith3d_frontier_ft_64_{d}_seed{seed0}.pt"
        if not ckpt.exists():
            continue
        _, _, test64 = _get_dataset_splits(ds_cache, d, 64, num_points_64, root)
        te_loader = DataLoader(test64, batch_size=64, shuffle=False, **wk)
        model = SKTPZenith3D(_zenith_cfg("zenith3d_frontier", num_classes=test64.num_classes))
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        ttc_sec[d] = evaluate_ttc_banach_scaling(model, te_loader, loop_counts=(1, 2, 3, 4, 5, 6, 8))
        _save_json(results_path, state)
        print(
            f"[Diag-TTC] {d:15s} | alpha={ttc_sec[d]['damping_alpha']} "
            f"gamma={ttc_sec[d]['contraction_gamma']} | "
            f"AUC(K=1)={ttc_sec[d]['metrics_by_k']['1']['auc']:.4f} -> "
            f"AUC(K=5)={ttc_sec[d]['metrics_by_k']['5']['auc']:.4f} -> "
            f"AUC(K=8)={ttc_sec[d]['metrics_by_k']['8']['auc']:.4f}",
            flush=True,
        )

    # 2. Scanner Brightness-Offset OOD Shift Stress Test: Tropical Zenith3D vs PointNet/Nano v2 on Organ & Nodule (28^3)
    ood_sec = diag.setdefault("scanner_brightness_ood_28", {})
    for d in ["organmnist3d", "nodulemnist3d", "adrenalmnist3d"]:
        if d not in datasets:
            continue
        d_ood = ood_sec.setdefault(d, {})
        _, _, test28 = _get_dataset_splits(ds_cache, d, 28, num_points_28, root)
        te_loader = DataLoader(test28, batch_size=64, shuffle=False, **wk)

        candidates = [
            ("fair_pointnet", s28_ckpt_dir / f"fair_pointnet_{d}_s28_seed{seed0}.pt"),
            ("nano_v2", s28_ckpt_dir / f"nano_v2_{d}_s28_seed{seed0}.pt"),
            ("zenith3d_nano", s28_ckpt_dir / f"zenith3d_nano_{d}_s28_seed{seed0}.pt"),
            ("medfound_zenith3d_frontier", mf_ckpt_dir / f"medfound_zenith3d_frontier_ft_28_{d}_seed{seed0}.pt"),
        ]
        for label, ckpt in candidates:
            if label in d_ood or not ckpt.exists():
                continue
            arch_name = "zenith3d_frontier" if label.startswith("medfound_") else label
            model = build_model(arch_name, num_classes=test28.num_classes, in_channels=test28.point_dim)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            d_ood[label] = evaluate_scanner_brightness_ood(model, te_loader)
            _save_json(results_path, state)
            print(
                f"[Diag-OOD] {d:13s} | {label:26s} | "
                f"c=-0.20:{d_ood[label]['-0.20']['auc']:.4f} | "
                f"c=0.00:{d_ood[label]['+0.00']['auc']:.4f} | "
                f"c=+0.20:{d_ood[label]['+0.20']['auc']:.4f}",
                flush=True,
            )

    # 3. Zero-Shot Multiresolution Transfer (28^3-trained -> 64^3 test, and 64^3-trained -> 28^3 test)
    zs_sec = diag.setdefault("zero_shot_multires", {})
    for d in datasets:
        if d in zs_sec:
            continue
        ckpt_28 = mf_ckpt_dir / f"medfound_zenith3d_frontier_ft_28_{d}_seed{seed0}.pt"
        ckpt_64 = mf_ckpt_dir / f"medfound_zenith3d_frontier_ft_64_{d}_seed{seed0}.pt"
        if not (ckpt_28.exists() and ckpt_64.exists()):
            continue
        _, _, test28 = _get_dataset_splits(ds_cache, d, 28, num_points_28, root)
        _, _, test64 = _get_dataset_splits(ds_cache, d, 64, num_points_64, root)
        te28_l = DataLoader(test28, batch_size=64, shuffle=False, **wk)
        te64_l = DataLoader(test64, batch_size=64, shuffle=False, **wk)

        m28 = SKTPZenith3D(_zenith_cfg("zenith3d_frontier", num_classes=test28.num_classes))
        m28.load_state_dict(torch.load(ckpt_28, map_location="cpu", weights_only=True))
        m64 = SKTPZenith3D(_zenith_cfg("zenith3d_frontier", num_classes=test64.num_classes))
        m64.load_state_dict(torch.load(ckpt_64, map_location="cpu", weights_only=True))

        zs_sec[d] = {
            "trained_28_eval_64": evaluate_zero_shot_loader(m28, te64_l),
            "trained_64_eval_28": evaluate_zero_shot_loader(m64, te28_l),
        }
        _save_json(results_path, state)
        print(
            f"[Diag-MultiRes] {d:15s} | 28->64 AUC={zs_sec[d]['trained_28_eval_64']['auc']:.4f} | "
            f"64->28 AUC={zs_sec[d]['trained_64_eval_28']['auc']:.4f}",
            flush=True,
        )

    # 4. ONNX FP32 export & parity verification for all 3 Zenith-3D tiers
    onnx_sec = diag.setdefault("onnx_edge_exports", {})
    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    for arch in ["zenith3d_nano", "zenith3d_micro", "zenith3d_frontier", "nano_v2"]:
        if arch in onnx_sec:
            continue
        try:
            model = build_model(arch, num_classes=11, in_channels=8)
            res = export_model_onnx(
                model,
                onnx_dir / f"{arch}_organ28.onnx",
                num_points=num_points_28,
                point_channels=8,
                voxel_size=28,
            )
            onnx_sec[arch] = res
            _save_json(results_path, state)
            print(f"[Diag-ONNX] {arch:17s} | {res}", flush=True)
        except Exception as exc:
            onnx_sec[arch] = {"error": str(exc)}
            _save_json(results_path, state)


def main() -> int:
    parser = argparse.ArgumentParser(description="SKTP-HOPE v2 x Zenith-3D Publication Benchmark Suite")
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["all", "scratch28", "scratch64", "medfound", "diagnostics"],
    )
    parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--num-points-28", type=int, default=256)
    parser.add_argument("--num-points-64", type=int, default=384)
    parser.add_argument("--epochs-28", type=int, default=60)
    parser.add_argument("--epochs-64", type=int, default=55)
    parser.add_argument("--pretrain-epochs-28", type=int, default=55)
    parser.add_argument("--pretrain-epochs-64", type=int, default=35)
    parser.add_argument("--ft-epochs-28", type=int, default=45)
    parser.add_argument("--ft-epochs-64", type=int, default=40)
    parser.add_argument("--batch-28", type=int, default=64)
    parser.add_argument("--batch-64", type=int, default=32)
    parser.add_argument(
        "--medfound-archs",
        nargs="+",
        default=["zenith3d_nano", "zenith3d_frontier"],
    )
    parser.add_argument("--data-root", type=str, default=str(Path.home() / ".medmnist"))
    parser.add_argument("--out-dir", type=str, default="outputs/publication_suite")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    state = _load_json(results_path)
    state["environment"] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "seeds": args.seeds,
        "datasets": args.datasets,
        "num_points_28": args.num_points_28,
        "num_points_64": args.num_points_64,
    }
    _save_json(results_path, state)
    print(f"Environment: {json.dumps(state['environment'])}", flush=True)

    root = Path(args.data_root)
    ds_cache: dict = {}

    if args.phase in ("all", "scratch28"):
        run_scratch_suite(
            out_dir,
            results_path,
            state,
            ds_cache,
            root,
            section_key="scratch_28",
            archs=[
                "nano_v2",
                "edge_v2",
                "graph_nano_v2",
                "fair_pointnet",
                "zenith3d_nano",
                "zenith3d_micro",
                "zenith3d_frontier",
            ],
            size=28,
            num_points=args.num_points_28,
            epochs=args.epochs_28,
            batch_size=args.batch_28,
            lr=2.5e-3,
            seeds=args.seeds,
            datasets=args.datasets,
        )

    if args.phase in ("all", "scratch64"):
        run_scratch_suite(
            out_dir,
            results_path,
            state,
            ds_cache,
            root,
            section_key="scratch_64",
            archs=["zenith3d_nano", "zenith3d_frontier"],
            size=64,
            num_points=args.num_points_64,
            epochs=args.epochs_64,
            batch_size=args.batch_64,
            lr=2.0e-3,
            seeds=args.seeds,
            datasets=args.datasets,
        )

    if args.phase in ("all", "medfound"):
        run_medfound_suite(
            out_dir,
            results_path,
            state,
            ds_cache,
            root,
            backbone_archs=args.medfound_archs,
            num_points_28=args.num_points_28,
            num_points_64=args.num_points_64,
            pretrain_epochs_28=args.pretrain_epochs_28,
            pretrain_epochs_64=args.pretrain_epochs_64,
            ft_epochs_28=args.ft_epochs_28,
            ft_epochs_64=args.ft_epochs_64,
            batch_28=args.batch_28,
            batch_64=args.batch_64,
            seeds=args.seeds,
            datasets=args.datasets,
        )

    if args.phase in ("all", "diagnostics"):
        run_diagnostics_suite(
            out_dir,
            results_path,
            state,
            ds_cache,
            root,
            num_points_28=args.num_points_28,
            num_points_64=args.num_points_64,
            datasets=args.datasets,
            seed0=args.seeds[0],
        )

    print(f"\nALL REQUESTED PHASES COMPLETE. Full results saved to {results_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
