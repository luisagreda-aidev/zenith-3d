"""Matched-budget ConvNeXt3D-100K peer-review ablation (Scratch 28^3/64^3 + MedFound-3D + OOD + MultiRes).

Isolates cleanly how much performance comes from the MedFound-3D Multigrid recipe vs.
our Lean-4-verified SKTP-Zenith3D algebraic architecture (Clifford Cl+(3,0) + Tropical 3D + Looped Banach).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sktp_hope.data.medmnist3d import MEDMNIST3D_REGISTRY, create_medmnist3d_splits
from sktp_hope.data.preprocessing import BatchAnatomicalAugment3D
from sktp_hope.engine.losses import ClassBalancedFocalLoss, compute_class_weights
from sktp_hope.engine.medfound3d import (
    evaluate_scanner_brightness_ood,
    evaluate_zero_shot_loader,
)
from sktp_hope.engine.metrics import bootstrap_ci, compute_classification_metrics
from sktp_hope.engine.trainer import ModelEMA, TrainConfig, ZeroLeakageTrainer, seed_everything
from sktp_hope.models.baselines import ConvNeXt3DBaseline, count_trainable_parameters

ALL_DATASETS = [
    "organmnist3d",
    "nodulemnist3d",
    "fracturemnist3d",
    "adrenalmnist3d",
    "vesselmnist3d",
    "synapsemnist3d",
]


class ConvNeXt3DMultigrid(nn.Module):
    """Multi-task 3D foundation wrapper for ConvNeXt3D-100K (mirrors MedFound3DMultigrid)."""

    def __init__(self, task_num_classes: dict[str, int]) -> None:
        super().__init__()
        self.backbone = ConvNeXt3DBaseline(num_classes=2)
        self.task_heads = nn.ModuleDict(
            {k: nn.Linear(self.backbone.feature_dim, n) for k, n in task_num_classes.items()}
        )

    def forward(self, task: str, voxel: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.drop(self.backbone.encode(voxel))
        return self.task_heads[task](feat)


def _agg(runs: list[dict]) -> dict[str, float]:
    return {
        "n_seeds": len(runs),
        "val_acc_mean": round(float(np.mean([r["val"]["acc"] for r in runs])), 6),
        "val_auc_mean": round(float(np.mean([r["val"]["auc"] for r in runs])), 6),
        "test_acc_mean": round(float(np.mean([r["test"]["acc"] for r in runs])), 6),
        "test_acc_std": round(float(np.std([r["test"]["acc"] for r in runs])), 6),
        "test_auc_mean": round(float(np.mean([r["test"]["auc"] for r in runs])), 6),
        "test_auc_std": round(float(np.std([r["test"]["auc"] for r in runs])), 6),
        "test_macro_f1_mean": round(float(np.mean([r["test"]["macro_f1"] for r in runs])), 6),
        "test_ece_mean": round(float(np.mean([r["test"]["ece"] for r in runs])), 6),
        "gap_acc_mean": round(float(np.mean([r["val_to_test_gap"]["acc_delta"] for r in runs])), 6),
        "gap_auc_mean": round(float(np.mean([r["val_to_test_gap"]["auc_delta"] for r in runs])), 6),
    }


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _pretrain_convnext_stage(
    model: ConvNeXt3DMultigrid,
    stage_name: str,
    train_loaders: dict[str, DataLoader],
    val_loaders: dict[str, DataLoader],
    test_loaders: dict[str, DataLoader],
    crit_map: dict[str, nn.Module],
    aug_map: dict[str, BatchAnatomicalAugment3D],
    epochs: int,
    lr: float,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    seed_everything(42)
    model = model.to(device)
    tasks = sorted(train_loaders.keys())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    max_steps = max(len(train_loaders[t]) for t in tasks)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=max_steps, pct_start=0.15)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    ema = ModelEMA(model, decay=0.99)

    best_auc, best_ep, best_state, best_val = -1.0, 0, None, {}
    for ep in range(1, epochs + 1):
        model.train()
        iters = {t: iter(train_loaders[t]) for t in tasks}
        for _ in range(max_steps):
            opt.zero_grad(set_to_none=True)
            for t in tasks:
                try:
                    vox, pc, y = next(iters[t])
                except StopIteration:
                    iters[t] = iter(train_loaders[t])
                    vox, pc, y = next(iters[t])
                vox = vox.to(device, non_blocking=True)
                pc = pc.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                vox, _ = aug_map[t](vox, pc)
                assert vox is not None
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    loss = crit_map[t](model(t, vox), y) / len(tasks)
                loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(model)

        # Eval on Val ONLY
        ema.ema.eval()
        aucs, val_d = [], {}
        with torch.no_grad():
            for t in tasks:
                ps, ys = [], []
                for vox, _, y in val_loaders[t]:
                    logits = ema.ema(t, vox.to(device, non_blocking=True))
                    ps.append(F.softmax(logits, dim=-1).cpu().numpy())
                    ys.append(y.numpy())
                rep = compute_classification_metrics(np.concatenate(ys), np.concatenate(ps))
                aucs.append(rep.auc)
                val_d[t] = rep.to_dict()
        m_auc = float(np.mean(aucs))
        if m_auc > best_auc:
            best_auc, best_ep, best_val = m_auc, ep, val_d
            best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"  [ConvNeXt3D-MF {stage_name}] Ep {ep:02d}/{epochs} | mean_val_auc={m_auc:.4f} (best={best_auc:.4f})", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    mt_test = {}
    with torch.no_grad():
        for t in tasks:
            ps, ys = [], []
            for vox, _, y in test_loaders[t]:
                logits = model(t, vox.to(device, non_blocking=True))
                ps.append(F.softmax(logits, dim=-1).cpu().numpy())
                ys.append(y.numpy())
            probs, targets = np.concatenate(ps), np.concatenate(ys)
            rep = compute_classification_metrics(targets, probs)
            ci = bootstrap_ci(targets, probs, n_bootstrap=200, seed=42)
            mt_test[t] = {
                "best_epoch": best_ep,
                "val": best_val[t],
                "test": rep.to_dict(),
                "val_to_test_gap": {
                    "acc_delta": round(rep.acc - float(best_val[t]["acc"]), 6),
                    "auc_delta": round(rep.auc - float(best_val[t]["auc"]), 6),
                },
                "test_bootstrap_ci95": {
                    "acc": [round(ci["acc_ci95"][0], 6), round(ci["acc_ci95"][1], 6)],
                    "auc": [round(ci["auc_ci95"][0], 6), round(ci["auc_ci95"][1], 6)],
                },
            }
    return best_state, {"best_epoch": best_ep, "best_mean_val_auc": round(best_auc, 6), "multitask_test": mt_test}


def _transfer_convnext(model: ConvNeXt3DBaseline, mf_state: dict[str, torch.Tensor], task: str) -> None:
    sd = {k[len("backbone."):]: v.clone() for k, v in mf_state.items() if k.startswith("backbone.") and not k.startswith("backbone.head.")}
    sd["head.weight"] = mf_state[f"task_heads.{task}.weight"].clone()
    sd["head.bias"] = mf_state[f"task_heads.{task}.bias"].clone()
    model.load_state_dict(sd, strict=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="ConvNeXt3D-100K Peer-Review Ablation")
    parser.add_argument("--data-root", type=str, default="/workspace/medmnist_data")
    parser.add_argument("--out-dir", type=str, default="/workspace/publication_suite/convnext3d_ablation")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "convnext3d_results.json"

    probe = ConvNeXt3DBaseline(num_classes=11)
    n_params = count_trainable_parameters(probe)
    print(f"=== ConvNeXt3D-100K Ablation | Trainable Params (11-cls) = {n_params:,} ({n_params/1024:.1f} KB INT8) ===", flush=True)

    root = Path(args.data_root)
    wk = {"num_workers": 0, "pin_memory": device.type == "cuda"}
    tr28, va28, te28, tr64, va64, te64, crit_map, aug_map = {}, {}, {}, {}, {}, {}, {}, {}
    for d in ALL_DATASETS:
        a, b, c = create_medmnist3d_splits(d, root=root, size=28, num_points=256, seed=0, augment_train=False)
        tr28[d], va28[d], te28[d] = DataLoader(a, batch_size=64, shuffle=True, **wk), DataLoader(b, batch_size=64, shuffle=False, **wk), DataLoader(c, batch_size=64, shuffle=False, **wk)
        a6, b6, c6 = create_medmnist3d_splits(d, root=root, size=64, num_points=384, seed=0, augment_train=False)
        tr64[d], va64[d], te64[d] = DataLoader(a6, batch_size=32, shuffle=True, **wk), DataLoader(b6, batch_size=64, shuffle=False, **wk), DataLoader(c6, batch_size=64, shuffle=False, **wk)
        cw = compute_class_weights(a.labels, num_classes=a.num_classes)
        crit_map[d] = ClassBalancedFocalLoss(gamma=1.5, class_weights=cw, label_smoothing=0.05).to(device)
        aug_map[d] = BatchAnatomicalAugment3D(preserve_laterality=a.info.preserve_laterality)

    res: dict[str, object] = {"arch": "convnext3d_100k", "trainable_params_11cls": n_params, "scratch_28": {}, "scratch_64": {}, "medfound_3d": {}, "diagnostics": {}}

    # 1. Scratch 28^3 and 64^3
    for tag, tr_m, va_m, te_m, ep, lr in [("scratch_28", tr28, va28, te28, 60, 2.5e-3), ("scratch_64", tr64, va64, te64, 55, 2.0e-3)]:
        sec = {}
        for d in ALL_DATASETS:
            runs = []
            for seed in args.seeds:
                t0 = time.perf_counter()
                m = ConvNeXt3DBaseline(num_classes=MEDMNIST3D_REGISTRY[d].num_classes)
                trainer = ZeroLeakageTrainer(m, crit_map[d], config=TrainConfig(epochs=ep, lr=lr, seed=seed, ema_decay=0.985), train_augmenter=aug_map[d])
                tr_r = trainer.fit(tr_m[d], va_m[d])
                sealed = trainer.evaluate_sealed_test(tr_r, te_m[d], n_bootstrap=200)
                sealed["seed"] = seed
                sealed["trainable_params"] = count_trainable_parameters(m)
                sealed["wall_time_s"] = round(time.perf_counter() - t0, 2)
                runs.append(sealed)
                if seed == args.seeds[0]:
                    torch.save(tr_r.best_state_dict, ckpt_dir / f"convnext3d_{tag}_{d}_s{seed}.pt")
                print(f"[ConvNeXt3D-{tag}] {d:15s} s={seed} | TEST AUC={sealed['test']['auc']:.4f} Acc={sealed['test']['acc']*100:.2f}% | {sealed['wall_time_s']:.1f}s", flush=True)
            sec[d] = {"runs": runs, "summary": _agg(runs)}
            res[tag] = sec
            _save(out_json, res)

    # 2. MedFound-3D Multigrid (28^3 -> 64^3) + 64^3 FT
    mf = ConvNeXt3DMultigrid({d: MEDMNIST3D_REGISTRY[d].num_classes for d in ALL_DATASETS})
    sd28, meta28 = _pretrain_convnext_stage(mf, "28^3", tr28, va28, te28, crit_map, aug_map, epochs=55, lr=2.5e-3, device=device)
    torch.save(sd28, ckpt_dir / "convnext3d_mf_stage28.pt")
    mf.load_state_dict(sd28)
    sd64, meta64 = _pretrain_convnext_stage(mf, "64^3", tr64, va64, te64, crit_map, aug_map, epochs=35, lr=1.2e-3, device=device)
    torch.save(sd64, ckpt_dir / "convnext3d_mf_stage64.pt")

    ft64 = {}
    for d in ALL_DATASETS:
        runs = []
        for seed in args.seeds:
            t0 = time.perf_counter()
            m = ConvNeXt3DBaseline(num_classes=MEDMNIST3D_REGISTRY[d].num_classes)
            _transfer_convnext(m, sd64, d)
            trainer = ZeroLeakageTrainer(m, crit_map[d], config=TrainConfig(epochs=40, lr=8e-4, seed=seed, ema_decay=0.985), train_augmenter=aug_map[d])
            tr_r = trainer.fit(tr64[d], va64[d])
            sealed = trainer.evaluate_sealed_test(tr_r, te64[d], n_bootstrap=200)
            sealed["seed"] = seed
            sealed["trainable_params"] = count_trainable_parameters(m)
            sealed["wall_time_s"] = round(time.perf_counter() - t0, 2)
            runs.append(sealed)
            if seed == args.seeds[0]:
                torch.save(tr_r.best_state_dict, ckpt_dir / f"convnext3d_mf_ft64_{d}_s{seed}.pt")
            print(f"[ConvNeXt3D-MF-ft64] {d:15s} s={seed} | TEST AUC={sealed['test']['auc']:.4f} Acc={sealed['test']['acc']*100:.2f}% | {sealed['wall_time_s']:.1f}s", flush=True)
        ft64[d] = {"runs": runs, "summary": _agg(runs)}
        res["medfound_3d"] = {"stage_28": meta28, "stage_64": meta64, "ft_64": ft64}
        _save(out_json, res)

    # 3. OOD Scanner Brightness Shift & Zero-Shot MultiRes diagnostics
    ood = {}
    for d in ["organmnist3d", "nodulemnist3d", "adrenalmnist3d"]:
        m = ConvNeXt3DBaseline(num_classes=MEDMNIST3D_REGISTRY[d].num_classes)
        m.load_state_dict(torch.load(ckpt_dir / f"convnext3d_scratch_28_{d}_s{args.seeds[0]}.pt", map_location="cpu", weights_only=True))
        ood[d] = evaluate_scanner_brightness_ood(m, te28[d], device=device)

    zs = {}
    for d in ALL_DATASETS:
        m28 = ConvNeXt3DBaseline(num_classes=MEDMNIST3D_REGISTRY[d].num_classes)
        m28.load_state_dict(torch.load(ckpt_dir / f"convnext3d_scratch_28_{d}_s{args.seeds[0]}.pt", map_location="cpu", weights_only=True))
        m64 = ConvNeXt3DBaseline(num_classes=MEDMNIST3D_REGISTRY[d].num_classes)
        m64.load_state_dict(torch.load(ckpt_dir / f"convnext3d_mf_ft64_{d}_s{args.seeds[0]}.pt", map_location="cpu", weights_only=True))
        zs[d] = {
            "trained_28_eval_64": evaluate_zero_shot_loader(m28, te64[d], device=device),
            "trained_64_eval_28": evaluate_zero_shot_loader(m64, te28[d], device=device),
        }

    res["diagnostics"] = {"scanner_brightness_ood_28": ood, "zero_shot_multires": zs}
    _save(out_json, res)
    print(f"=== CONVNEXT3D-100K ABLATION COMPLETE -> {out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
