"""Zero-leakage training engine, pure-NumPy clinical metrics, verified losses, and ONNX export."""

from sktp_hope.engine.export import benchmark_cpu_latency, export_model_onnx
from sktp_hope.engine.losses import (
    ClassBalancedFocalLoss,
    DeepSupervisionLoss,
    compute_class_weights,
)
from sktp_hope.engine.metrics import (
    ClassificationReport,
    binary_roc_auc,
    bootstrap_ci,
    compute_classification_metrics,
    expected_calibration_error,
    macro_f1_score,
    macro_ovr_roc_auc,
    regression_metrics,
)
from sktp_hope.engine.trainer import (
    ModelEMA,
    TrainConfig,
    TrainResult,
    ZeroLeakageTrainer,
    seed_everything,
)

__all__ = [
    "ClassBalancedFocalLoss",
    "ClassificationReport",
    "DeepSupervisionLoss",
    "ModelEMA",
    "TrainConfig",
    "TrainResult",
    "ZeroLeakageTrainer",
    "benchmark_cpu_latency",
    "binary_roc_auc",
    "bootstrap_ci",
    "compute_class_weights",
    "compute_classification_metrics",
    "expected_calibration_error",
    "export_model_onnx",
    "macro_f1_score",
    "macro_ovr_roc_auc",
    "regression_metrics",
    "seed_everything",
]
