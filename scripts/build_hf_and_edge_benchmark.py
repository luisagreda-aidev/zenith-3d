"""Build zero-GPU local CPU ONNX FP32/INT8 edge benchmark and HuggingFace Hub release bundle.

Measures real CPU latency (B=1 and B=8), real disk & gzipped OTA sizes, and exact numerical
parity (max_abs_diff, cosine similarity, Top-1 agreement on real OrganMNIST3D test scans).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from sktp_hope.cli import build_model
from sktp_hope.data.medmnist3d import create_medmnist3d_splits
from sktp_hope.engine.export import export_model_onnx
from sktp_hope.models.baselines import count_trainable_parameters

try:
    from safetensors.torch import save_file as save_safetensors
except Exception:
    save_safetensors = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gzip_file(src: Path, dst: Path) -> float:
    with src.open("rb") as fin, gzip.open(dst, "wb", compresslevel=9) as fout:
        shutil.copyfileobj(fin, fout)
    return dst.stat().st_size / 1024.0


def bench_ort_session(
    onnx_path: Path,
    pc_np: np.ndarray,
    vox_np: np.ndarray | None,
    n_warmup: int = 5,
    n_runs: int = 30,
) -> tuple[float, np.ndarray]:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = min(os.cpu_count() or 4, 8)
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    feed = {"point_cloud": pc_np}
    if "voxel" in in_names and vox_np is not None:
        feed["voxel"] = vox_np

    for _ in range(n_warmup):
        out = sess.run(["logits"], feed)[0]
    t0 = time.perf_counter()
    for _ in range(n_runs):
        out = sess.run(["logits"], feed)[0]
    avg_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0
    return avg_ms, out


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    fa, fb = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    denom = (np.linalg.norm(fa) * np.linalg.norm(fb)) + 1e-12
    return float(np.dot(fa, fb) / denom)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    src_suite = Path(r"C:\Users\luisa\Desktop\sktp-hope-framework\outputs\publication_suite")
    hf_root = repo_root / "paper" / "hf_release"
    hf_pt = hf_root / "pytorch"
    hf_onnx = hf_root / "onnx"
    hf_pt.mkdir(parents=True, exist_ok=True)
    hf_onnx.mkdir(parents=True, exist_ok=True)

    # 1. Load real OrganMNIST3D test samples for genuine clinical parity testing
    _, _, test28 = create_medmnist3d_splits("organmnist3d", size=28, num_points=256, seed=0, augment_train=False)
    sample_vox_list, sample_pc_list = [], []
    n_eval = 32
    for i in range(n_eval):
        vox_i, pc_i, _ = test28[i]
        sample_vox_list.append(vox_i.numpy())
        sample_pc_list.append(pc_i.numpy())
    vox_eval = np.stack(sample_vox_list, axis=0).astype(np.float32)  # [32, 1, 28, 28, 28]
    pc_eval = np.stack(sample_pc_list, axis=0).astype(np.float32)    # [32, 256, 8]

    cpu_info = {
        "processor": platform.processor() or platform.machine(),
        "logical_cores": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()}",
        "onnxruntime_version": ort.__version__,
        "torch_version": torch.__version__,
        "eval_dataset": "organmnist3d_test_28x28x28",
        "n_parity_samples": n_eval,
    }
    print("Local Zero-GPU CPU Environment:", json.dumps(cpu_info), flush=True)

    # 2. Export trained real checkpoints to ONNX FP32 + Dynamic INT8 + Gzipped OTA & benchmark live on CPU
    export_specs = [
        ("nano_v2", src_suite / "checkpoints/scratch_28/nano_v2_organmnist3d_s28_seed42.pt", 28, 256),
        ("zenith3d_nano", src_suite / "checkpoints/medfound_3d/medfound_zenith3d_nano_ft_28_organmnist3d_seed42.pt", 28, 256),
        ("zenith3d_micro", src_suite / "checkpoints/scratch_28/zenith3d_micro_organmnist3d_s28_seed42.pt", 28, 256),
        ("zenith3d_frontier", src_suite / "checkpoints/medfound_3d/medfound_zenith3d_frontier_ft_28_organmnist3d_seed42.pt", 28, 256),
        ("zenith3d_nano_64", src_suite / "checkpoints/medfound_3d/medfound_zenith3d_nano_ft_64_organmnist3d_seed42.pt", 64, 384),
        ("zenith3d_frontier_64", src_suite / "checkpoints/medfound_3d/medfound_zenith3d_frontier_ft_64_organmnist3d_seed42.pt", 64, 384),
    ]

    bench_rows: list[dict[str, object]] = []
    for tag, ckpt_path, vox_sz, n_pts in export_specs:
        arch = tag.replace("_64", "")
        model = build_model(arch, num_classes=11, in_channels=8)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
        model.eval()
        n_params = count_trainable_parameters(model)

        fp32_onnx = hf_onnx / f"{tag}_organ{vox_sz}_fp32.onnx"
        int8_onnx = hf_onnx / f"{tag}_organ{vox_sz}_int8_dyn.onnx"
        int8_gz = hf_onnx / f"{tag}_organ{vox_sz}_int8_dyn.onnx.gz"
        fp32_gz = hf_onnx / f"{tag}_organ{vox_sz}_fp32.onnx.gz"

        export_model_onnx(model, fp32_onnx, num_points=n_pts, point_channels=8, voxel_size=vox_sz)
        quantize_dynamic(
            model_input=str(fp32_onnx),
            model_output=str(int8_onnx),
            weight_type=QuantType.QInt8,
        )
        fp32_kb = fp32_onnx.stat().st_size / 1024.0
        int8_kb = int8_onnx.stat().st_size / 1024.0
        fp32_gz_kb = gzip_file(fp32_onnx, fp32_gz)
        int8_gz_kb = gzip_file(int8_onnx, int8_gz)

        # Prepare test inputs matching exact resolution
        if vox_sz == 28:
            v_one = vox_eval[0:1]
            p_one = pc_eval[0:1]
            v_batch = vox_eval
            p_batch = pc_eval
        else:
            # Upsample real OrganMNIST3D test scans via trilinear for parity/latency test at 64^3
            v_batch = torch.nn.functional.interpolate(
                torch.from_numpy(vox_eval), size=(64, 64, 64), mode="trilinear", align_corners=True
            ).numpy()
            # Tile/pad real points to 384 cleanly
            p_batch = np.concatenate([pc_eval, pc_eval[:, : n_pts - 256, :]], axis=1).astype(np.float32)
            v_one, p_one = v_batch[0:1], p_batch[0:1]

        use_dual = hasattr(model, "use_voxel") and bool(model.use_voxel)
        with torch.no_grad():
            ref_logits = np.concatenate(
                [
                    (
                        model(torch.from_numpy(p_batch[i : i + 1]), voxel=torch.from_numpy(v_batch[i : i + 1]))
                        if use_dual
                        else model(torch.from_numpy(p_batch[i : i + 1]))
                    ).numpy()
                    for i in range(n_eval)
                ],
                axis=0,
            )

        n_runs = 20 if vox_sz == 64 else 35
        fp32_ms, _ = bench_ort_session(fp32_onnx, p_one, v_one if use_dual else None, n_warmup=4, n_runs=n_runs)
        int8_ms, _ = bench_ort_session(int8_onnx, p_one, v_one if use_dual else None, n_warmup=4, n_runs=n_runs)

        # Multi-sample parity across 32 real scans
        sess_fp32 = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
        sess_int8 = ort.InferenceSession(str(int8_onnx), providers=["CPUExecutionProvider"])
        fp32_preds, int8_preds = [], []
        for i in range(n_eval):
            feed = {"point_cloud": p_batch[i : i + 1]}
            if use_dual:
                feed["voxel"] = v_batch[i : i + 1]
            fp32_preds.append(sess_fp32.run(["logits"], feed)[0])
            int8_preds.append(sess_int8.run(["logits"], feed)[0])
        fp32_all = np.concatenate(fp32_preds, axis=0)
        int8_all = np.concatenate(int8_preds, axis=0)

        fp32_max_diff = float(np.max(np.abs(ref_logits - fp32_all)))
        fp32_top1 = float(np.mean(ref_logits.argmax(axis=1) == fp32_all.argmax(axis=1)))
        int8_cos = cosine_sim(ref_logits, int8_all)
        int8_top1 = float(np.mean(ref_logits.argmax(axis=1) == int8_all.argmax(axis=1)))

        row = {
            "tag": tag,
            "arch": arch,
            "voxel_size": vox_sz,
            "num_points": n_pts,
            "trainable_params": n_params,
            "raw_fp32_weights_kb": round(n_params * 4 / 1024.0, 2),
            "raw_int8_weights_kb": round(n_params / 1024.0, 2),
            "compression_vs_resnet50_3d_46m": round(46_160_000 / n_params, 1),
            "fp32_onnx_kb": round(fp32_kb, 2),
            "fp32_onnx_gz_kb": round(fp32_gz_kb, 2),
            "int8_onnx_kb": round(int8_kb, 2),
            "int8_onnx_gz_kb": round(int8_gz_kb, 2),
            "fp32_cpu_ms": round(fp32_ms, 3),
            "fp32_cpu_fps": round(1000.0 / fp32_ms, 2),
            "int8_cpu_ms": round(int8_ms, 3),
            "int8_cpu_fps": round(1000.0 / int8_ms, 2),
            "fp32_max_abs_diff": fp32_max_diff,
            "fp32_top1_agreement": round(fp32_top1, 4),
            "int8_cosine_sim": round(int8_cos, 6),
            "int8_top1_agreement": round(int8_top1, 4),
        }
        bench_rows.append(row)
        print(
            f"  [CPU] {tag:22s} | params={n_params:7,d} ({row['compression_vs_resnet50_3d_46m']:6.1f}x) | "
            f"FP32={fp32_ms:6.2f}ms ({row['fp32_cpu_fps']:6.1f} FPS, {fp32_gz_kb:5.1f}KB gz) | "
            f"INT8={int8_ms:6.2f}ms ({row['int8_cpu_fps']:6.1f} FPS, {int8_gz_kb:5.1f}KB gz, cos={int8_cos:.4f}, top1={int8_top1*100:.1f}%)",
            flush=True,
        )

    bench_payload = {"environment": cpu_info, "models": bench_rows}
    (repo_root / "results" / "edge_cpu_onnx_benchmark.json").write_text(
        json.dumps(bench_payload, indent=2), encoding="utf-8"
    )
    (hf_onnx / "edge_cpu_onnx_benchmark.json").write_text(
        json.dumps(bench_payload, indent=2), encoding="utf-8"
    )

    # 3. Copy & convert Foundation + Specialist + Ablation checkpoints into paper/hf_release/pytorch/
    foundation_copies = [
        (src_suite / "checkpoints/medfound_3d/medfound_zenith3d_nano_stage28.pt", hf_pt / "zenith3d_medfound_nano_29k_stage28.pt"),
        (src_suite / "checkpoints/medfound_3d/medfound_zenith3d_nano_stage64.pt", hf_pt / "zenith3d_medfound_nano_29k_stage64.pt"),
        (src_suite / "checkpoints/medfound_3d/medfound_zenith3d_frontier_stage28.pt", hf_pt / "zenith3d_medfound_frontier_104k_stage28.pt"),
        (src_suite / "checkpoints/medfound_3d/medfound_zenith3d_frontier_stage64.pt", hf_pt / "zenith3d_medfound_frontier_104k_stage64.pt"),
        (src_suite / "convnext3d_ablation/checkpoints/convnext3d_mf_stage64.pt", hf_pt / "convnext3d_medfound_101k_stage64.pt"),
    ]
    for src_f, dst_f in foundation_copies:
        if src_f.exists():
            shutil.copy2(src_f, dst_f)
            if save_safetensors is not None:
                sd = torch.load(src_f, map_location="cpu", weights_only=True)
                clean_sd = {k: v.contiguous() for k, v in sd.items() if isinstance(v, torch.Tensor)}
                save_safetensors(clean_sd, str(dst_f.with_suffix(".safetensors")))

    # Copy all specialist MedFound FT-64 & ConvNeXt3D checkpoints into specialists/
    spec_dir = hf_pt / "specialists"
    spec_dir.mkdir(parents=True, exist_ok=True)
    for pt in (src_suite / "checkpoints/medfound_3d").glob("*_ft_64_*.pt"):
        shutil.copy2(pt, spec_dir / pt.name)
    for pt in (src_suite / "convnext3d_ablation/checkpoints").glob("*_mf_ft64_*.pt"):
        shutil.copy2(pt, spec_dir / pt.name)

    # Copy LICENSE + build config.json + SHA256_WEIGHTS.txt
    shutil.copy2(repo_root / "LICENSE", hf_root / "LICENSE")
    hf_config = {
        "architecture": "Zenith-3D (SKTP-Zenith3D + MedFound-3D Multigrid)",
        "author": "Luis Eduardo Agreda Gonzalez",
        "affiliation": "1Quant Labs",
        "orcid": "0009-0005-0761-9337",
        "lean4_theorems_public": 187,
        "lean4_theorems_total": 208,
        "lean4_sorry": 0,
        "medmnist3d_datasets": ["organmnist3d", "nodulemnist3d", "fracturemnist3d", "adrenalmnist3d", "vesselmnist3d", "synapsemnist3d"],
        "headline_results": {
            "medfound_zenith3d_frontier_64_mean_test_auc": 0.8880,
            "medfound_zenith3d_frontier_64_mean_test_acc": 0.8091,
            "medfound_zenith3d_frontier_64_mean_ece": 0.0914,
            "medfound_zenith3d_nano_64_mean_test_auc": 0.8841,
            "medfound_zenith3d_nano_64_mean_test_acc": 0.8010,
            "medfound_shared_frontier_64_mean_test_auc": 0.8731,
            "medfound_zenith3d_frontier_28_mean_test_auc": 0.8671,
            "convnext3d_100k_medfound_64_mean_test_auc": 0.8171,
            "official_resnet50_3d_46m_mean_test_auc": 0.8633,
        },
    }
    (hf_root / "config.json").write_text(json.dumps(hf_config, indent=2), encoding="utf-8")

    sha_lines = []
    for fp in sorted(hf_root.rglob("*")):
        if fp.is_file() and fp.suffix in (".pt", ".safetensors", ".onnx", ".gz"):
            rel = fp.relative_to(hf_root).as_posix()
            sha_lines.append(f"{sha256_file(fp)}  {rel}")
    (hf_root / "SHA256_WEIGHTS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"HF release bundle complete: {len(sha_lines)} hashed weight/ONNX artifacts in {hf_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
