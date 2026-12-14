"""Pure-NumPy clinical classification, calibration (ECE), bootstrap CI, and regression metrics.

Zero dependency on external Cython extensions (`sklearn`), guaranteeing identical exact
results across Windows, Linux, and edge platforms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def binary_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-adjusted Mann-Whitney U ROC-AUC (equivalent to sklearn.metrics.roc_auc_score)."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(ys, kind="mergesort")
    sorted_scores = ys[order]
    ranks = np.empty(len(sorted_scores), dtype=np.float64)

    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[yt == 1]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def macro_ovr_roc_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Exact ROC-AUC for binary (`C = 2`) or multi-class macro one-vs-rest (`C > 2`)."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pr = np.asarray(probs, dtype=np.float64)
    if pr.ndim != 2:
        raise ValueError(f"Expected 2D probability matrix (N, C), got {pr.shape}")
    n_classes = pr.shape[1]
    if n_classes == 2:
        return binary_roc_auc((yt == 1).astype(np.int64), pr[:, 1])
    aucs = [binary_roc_auc((yt == c).astype(np.int64), pr[:, c]) for c in range(n_classes)]
    valid = [a for a in aucs if not np.isnan(a)]
    return float(np.mean(valid)) if valid else float("nan")


def macro_f1_score(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Exact macro-averaged F1 score."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error (ECE) over confidence bins in `[0, 1]`."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pr = np.asarray(probs, dtype=np.float64)
    confidences = pr.max(axis=1)
    preds = pr.argmax(axis=1)
    accuracies = (preds == yt).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    if n == 0:
        return 0.0
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (confidences >= lo) & (confidences <= hi) if b == 0 else (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return float(ece)


def bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Non-parametric 95% bootstrap confidence intervals for ACC and AUC."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pr = np.asarray(probs, dtype=np.float64)
    n = len(yt)
    rng = np.random.default_rng(seed)
    accs, aucs = [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt_b = yt[idx]
        pr_b = pr[idx]
        accs.append(float(np.mean(pr_b.argmax(axis=1) == yt_b)))
        auc_b = macro_ovr_roc_auc(yt_b, pr_b)
        if not np.isnan(auc_b):
            aucs.append(auc_b)
    acc_ci = (float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5)))
    auc_ci = (
        (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)))
        if aucs
        else (float("nan"), float("nan"))
    )
    return {"acc_ci95": acc_ci, "auc_ci95": auc_ci}


@dataclass(frozen=True)
class ClassificationReport:
    """Comprehensive clinical classification metrics bundle."""

    loss: float
    acc: float
    auc: float
    macro_f1: float
    ece: float
    n_samples: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "loss": round(self.loss, 6),
            "acc": round(self.acc, 6),
            "auc": round(self.auc, 6),
            "macro_f1": round(self.macro_f1, 6),
            "ece": round(self.ece, 6),
            "n_samples": self.n_samples,
        }


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    avg_loss: float = 0.0,
) -> ClassificationReport:
    """Compute ACC, ROC-AUC, Macro-F1, and ECE from ground-truth labels and softmax probs."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pr = np.asarray(probs, dtype=np.float64)
    preds = pr.argmax(axis=1)
    n_classes = pr.shape[1]
    return ClassificationReport(
        loss=float(avg_loss),
        acc=float(np.mean(preds == yt)),
        auc=macro_ovr_roc_auc(yt, pr),
        macro_f1=macro_f1_score(yt, preds, num_classes=n_classes),
        ece=expected_calibration_error(yt, pr),
        n_samples=len(yt),
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute exact MSE, MAE, and R² for regression benchmarks (e.g., 5G CSI)."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    diff = yt - yp
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {"mse": mse, "mae": mae, "r2": r2}
