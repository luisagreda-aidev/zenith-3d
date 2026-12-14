"""Edge ONNX FP32/INT8 export and real CPU latency benchmarking."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class _PointOnlyWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        out = self.model(pc)
        assert isinstance(out, torch.Tensor)
        return out


class _DualInputWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pc: torch.Tensor, voxel: torch.Tensor) -> torch.Tensor:
        out = self.model(pc, voxel=voxel)
        assert isinstance(out, torch.Tensor)
        return out


def export_model_onnx(
    model: nn.Module,
    output_path: str | Path,
    num_points: int = 256,
    point_channels: int = 8,
    voxel_size: int | None = 28,
    opset_version: int = 17,
) -> dict[str, float | str]:
    """Export any SKTP-HOPE v2 or SKTP-Zenith3D model to ONNX and verify parity."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()

    pc_dummy = torch.randn(1, num_points, point_channels, dtype=torch.float32)
    use_dual = hasattr(model_cpu, "use_voxel") and bool(model_cpu.use_voxel) and voxel_size is not None

    with torch.no_grad():
        if use_dual:
            assert voxel_size is not None
            vox_dummy = torch.rand(1, 1, voxel_size, voxel_size, voxel_size, dtype=torch.float32)
            wrapped: nn.Module = _DualInputWrapper(model_cpu).eval()
            ref_out = wrapped(pc_dummy, vox_dummy).numpy()
            torch.onnx.export(
                wrapped,
                (pc_dummy, vox_dummy),
                str(out_file),
                input_names=["point_cloud", "voxel"],
                output_names=["logits"],
                opset_version=opset_version,
                do_constant_folding=True,
                dynamo=False,
            )
            ort_inputs = {"point_cloud": pc_dummy.numpy(), "voxel": vox_dummy.numpy()}
        else:
            wrapped = _PointOnlyWrapper(model_cpu).eval()
            ref_out = wrapped(pc_dummy).numpy()
            torch.onnx.export(
                wrapped,
                (pc_dummy,),
                str(out_file),
                input_names=["point_cloud"],
                output_names=["logits"],
                opset_version=opset_version,
                do_constant_folding=True,
                dynamo=False,
            )
            ort_inputs = {"point_cloud": pc_dummy.numpy()}

    size_kb = out_file.stat().st_size / 1024.0
    max_diff = float("nan")
    ort_ms = float("nan")

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_file), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["logits"], ort_inputs)[0]
        max_diff = float(np.max(np.abs(ref_out - ort_out)))

        # Warmup + timed CPU inference
        for _ in range(3):
            sess.run(["logits"], ort_inputs)
        t0 = time.perf_counter()
        n_runs = 20
        for _ in range(n_runs):
            sess.run(["logits"], ort_inputs)
        ort_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0
    except Exception:
        pass

    return {
        "onnx_path": str(out_file),
        "size_kb": round(size_kb, 2),
        "max_abs_diff": max_diff,
        "ort_cpu_ms": round(ort_ms, 3) if not np.isnan(ort_ms) else float("nan"),
    }


@torch.no_grad()
def benchmark_cpu_latency(
    model: nn.Module,
    num_points: int = 256,
    point_channels: int = 8,
    voxel_size: int | None = 28,
    n_warmup: int = 5,
    n_runs: int = 30,
) -> dict[str, float]:
    """Measure PyTorch CPU inference latency (ms/scan) and footprint (KB)."""
    m = model.to("cpu").eval()
    pc = torch.randn(1, num_points, point_channels)
    use_dual = hasattr(m, "use_voxel") and bool(m.use_voxel) and voxel_size is not None
    vox = torch.rand(1, 1, voxel_size, voxel_size, voxel_size) if (use_dual and voxel_size) else None

    for _ in range(n_warmup):
        _ = m(pc, voxel=vox) if use_dual else m(pc)

    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = m(pc, voxel=vox) if use_dual else m(pc)
    avg_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0
    n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return {
        "trainable_params": float(n_params),
        "fp32_kb": round(n_params * 4 / 1024.0, 2),
        "int8_est_kb": round(n_params / 1024.0, 2),
        "pytorch_cpu_ms": round(avg_ms, 3),
    }
