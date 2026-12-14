"""Zero-leakage 6/6 MedMNIST3D benchmark runner (single-dataset and MedFound-3D multigrid).

Usage:
    python scripts/run_medmnist3d_benchmark.py --arch zenith3d_nano --datasets all --epochs 60
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from sktp_hope.cli import build_model
from sktp_hope.data.medmnist3d import MEDMNIST3D_REGISTRY, create_medmnist3d_splits
from sktp_hope.engine.losses import ClassBalancedFocalLoss, compute_class_weights
from sktp_hope.engine.trainer import TrainConfig, ZeroLeakageTrainer
from sktp_hope.models.baselines import count_trainable_parameters


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-Leakage 6/6 MedMNIST3D Benchmark Runner")
    parser.add_argument("--arch", type=str, default="zenith3d_nano")
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--size", type=int, choices=[28, 64], default=28)
    parser.add_argument("--num-points", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--out", type=str, default="outputs/medmnist3d_benchmark.json")
    args = parser.parse_args()

    ds_list = sorted(MEDMNIST3D_REGISTRY.keys()) if "all" in args.datasets else args.datasets
    results: dict[str, list[dict[str, object]]] = {}

    for ds_name in ds_list:
        results[ds_name] = []
        for seed in args.seeds:
            print(f"\n>>> [{args.arch}] {ds_name} (size={args.size}^3, seed={seed})")
            train_ds, val_ds, test_ds = create_medmnist3d_splits(
                ds_name,
                size=args.size,
                num_points=args.num_points,
                seed=seed,
            )
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
            val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
            test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

            model = build_model(args.arch, num_classes=train_ds.num_classes, in_channels=train_ds.point_dim)
            cw = compute_class_weights(train_ds.labels, num_classes=train_ds.num_classes)
            criterion = ClassBalancedFocalLoss(gamma=1.5, class_weights=cw, label_smoothing=0.05)

            cfg = TrainConfig(epochs=args.epochs, lr=args.lr, seed=seed)
            trainer = ZeroLeakageTrainer(model, criterion, config=cfg)
            tr_res = trainer.fit(train_loader, val_loader)
            sealed = trainer.evaluate_sealed_test(tr_res, test_loader)
            sealed["seed"] = seed
            sealed["trainable_params"] = count_trainable_parameters(model)
            results[ds_name].append(sealed)
            print(
                f"    Val AUC={sealed['val']['auc']:.4f} Acc={sealed['val']['acc']*100:.2f}% | "
                f"SEALED TEST AUC={sealed['test']['auc']:.4f} Acc={sealed['test']['acc']*100:.2f}%"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved zero-leakage benchmark results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
