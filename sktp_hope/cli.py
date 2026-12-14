"""Command-line interface for SKTP-HOPE v2 x Zenith-3D."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from sktp_hope.data.medmnist3d import MEDMNIST3D_REGISTRY, create_medmnist3d_splits
from sktp_hope.engine.export import benchmark_cpu_latency
from sktp_hope.engine.losses import ClassBalancedFocalLoss, compute_class_weights
from sktp_hope.engine.trainer import TrainConfig, ZeroLeakageTrainer
from sktp_hope.models.baselines import (
    ConvNeXt3DBaseline,
    FairPointNet3D,
    HOPEGreenV2,
    SKTPHOPEEdgeV2,
    SKTPHOPEGraphNanoV2,
    SKTPHOPEMicroV2,
    SKTPHOPENanoV2,
    count_trainable_parameters,
)
from sktp_hope.models.zenith3d import SKTPZenith3D, SKTPZenith3DConfig


def build_model(arch: str, num_classes: int, in_channels: int = 8):
    key = arch.lower()
    if key == "zenith3d_nano":
        return SKTPZenith3D(SKTPZenith3DConfig.nano(num_classes=num_classes, point_channels=in_channels))
    if key == "zenith3d_micro":
        return SKTPZenith3D(SKTPZenith3DConfig.micro(num_classes=num_classes, point_channels=in_channels))
    if key == "zenith3d_frontier":
        return SKTPZenith3D(SKTPZenith3DConfig.frontier(num_classes=num_classes, point_channels=in_channels))
    if key == "nano_v2":
        return SKTPHOPENanoV2(num_classes=num_classes, in_channels=in_channels)
    if key == "micro_v2":
        return SKTPHOPEMicroV2(num_classes=num_classes, in_channels=in_channels)
    if key == "graph_nano_v2":
        return SKTPHOPEGraphNanoV2(num_classes=num_classes, in_channels=in_channels)
    if key == "edge_v2":
        return SKTPHOPEEdgeV2(num_classes=num_classes, in_channels=in_channels)
    if key == "green_v2":
        return HOPEGreenV2(num_classes=num_classes, in_channels=in_channels)
    if key == "fair_pointnet":
        return FairPointNet3D(num_classes=num_classes, in_channels=in_channels)
    if key == "convnext3d_100k":
        return ConvNeXt3DBaseline(num_classes=num_classes)
    raise ValueError(f"Unknown architecture: {arch}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sktp-hope", description="SKTP-HOPE v2 x Zenith-3D CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Print parameter budgets and CPU benchmarks for all v2 models")

    p_train = sub.add_parser("train", help="Run zero-leakage Train/Val/Sealed-Test benchmark")
    p_train.add_argument("--dataset", choices=sorted(MEDMNIST3D_REGISTRY.keys()), default="organmnist3d")
    p_train.add_argument("--arch", default="zenith3d_nano")
    p_train.add_argument("--size", type=int, choices=[28, 64], default=28)
    p_train.add_argument("--num-points", type=int, default=256)
    p_train.add_argument("--epochs", type=int, default=40)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=2e-3)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--out", type=str, default="results.json")

    args = parser.parse_args(argv)

    if args.command == "info":
        archs = [
            "nano_v2",
            "graph_nano_v2",
            "edge_v2",
            "micro_v2",
            "green_v2",
            "fair_pointnet",
            "zenith3d_nano",
            "zenith3d_micro",
            "zenith3d_frontier",
        ]
        rows = []
        for a in archs:
            m = build_model(a, num_classes=11, in_channels=8)
            stats = benchmark_cpu_latency(m, num_points=256, point_channels=8, voxel_size=28, n_warmup=2, n_runs=5)
            rows.append({"arch": a, "params": count_trainable_parameters(m), **stats})
        print(json.dumps(rows, indent=2))
        return 0

    if args.command == "train":
        train_ds, val_ds, test_ds = create_medmnist3d_splits(
            args.dataset,
            size=args.size,
            num_points=args.num_points,
            seed=args.seed,
        )
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

        model = build_model(args.arch, num_classes=train_ds.num_classes, in_channels=train_ds.point_dim)
        cw = compute_class_weights(train_ds.labels, num_classes=train_ds.num_classes)
        criterion = ClassBalancedFocalLoss(gamma=1.5, class_weights=cw, label_smoothing=0.05)

        cfg = TrainConfig(epochs=args.epochs, lr=args.lr, seed=args.seed)
        trainer = ZeroLeakageTrainer(model, criterion, config=cfg)
        train_res = trainer.fit(train_loader, val_loader)
        sealed = trainer.evaluate_sealed_test(train_res, test_loader)
        sealed["dataset"] = args.dataset
        sealed["arch"] = args.arch
        sealed["trainable_params"] = count_trainable_parameters(model)

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(sealed, indent=2), encoding="utf-8")
        print(json.dumps(sealed, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
