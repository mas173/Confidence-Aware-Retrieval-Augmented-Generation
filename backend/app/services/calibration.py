from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

CalibrationMethod = Literal["platt", "isotonic"]


def _validate_arrays(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    probs = np.asarray(scores, dtype=np.float64).reshape(-1)
    targets = np.asarray(labels, dtype=np.float64).reshape(-1)

    if probs.size == 0:
        raise ValueError("Input arrays must not be empty.")
    if probs.size != targets.size:
        raise ValueError(
            f"scores length ({probs.size}) must match labels length ({targets.size})."
        )
    if not np.isfinite(probs).all():
        raise ValueError("scores must contain only finite values.")
    if not np.isin(targets, [0.0, 1.0]).all():
        raise ValueError("labels must be binary (0 or 1).")
    return probs, targets


def brier_score(
    probabilities: Sequence[float] | np.ndarray,
    labels: Sequence[int | float] | np.ndarray,
) -> float:
    """Compute Brier Score = mean((p - y)^2) for probabilities in [0, 1]."""
    probs, targets = _validate_arrays(probabilities, labels)
    if (probs < 0.0).any() or (probs > 1.0).any():
        raise ValueError("probabilities must lie in [0.0, 1.0].")
    return float(np.mean((probs - targets) ** 2))


def expected_calibration_error(
    probabilities: Sequence[float] | np.ndarray,
    labels: Sequence[int | float] | np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute equal-width Expected Calibration Error (ECE) with bin breakdown."""
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins <= 0:
        raise ValueError("n_bins must be a positive integer.")

    probs, targets = _validate_arrays(probabilities, labels)
    if (probs < 0.0).any() or (probs > 1.0).any():
        raise ValueError("probabilities must lie in [0.0, 1.0].")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_total = probs.size
    ece = 0.0
    bins: list[dict[str, Any]] = []

    for i in range(n_bins):
        lower, upper = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (probs >= lower) & (probs <= upper)
        else:
            mask = (probs >= lower) & (probs < upper)

        count = int(np.sum(mask))
        if count == 0:
            bins.append({
                "lower": lower,
                "upper": upper,
                "count": 0,
                "avg_confidence": None,
                "avg_accuracy": None,
                "gap": None,
            })
            continue

        avg_conf = float(np.mean(probs[mask]))
        avg_acc = float(np.mean(targets[mask]))
        gap = abs(avg_acc - avg_conf)
        ece += (count / n_total) * gap
        bins.append({
            "lower": lower,
            "upper": upper,
            "count": count,
            "avg_confidence": avg_conf,
            "avg_accuracy": avg_acc,
            "gap": gap,
        })

    return {
        "ece": float(ece),
        "n_samples": int(n_total),
        "n_bins": n_bins,
        "bins": bins,
    }


@dataclass
class Calibrator:
    """Fitted mapping from raw confidence scores to calibrated probabilities."""

    method: CalibrationMethod
    model: Any
    n_fit_samples: int

    def predict_proba(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(scores, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("scores must contain only finite values.")

        if self.method == "platt":
            probs = self.model.predict_proba(arr.reshape(-1, 1))[:, 1]
        else:
            probs = self.model.predict(arr)
        return np.clip(probs, 0.0, 1.0).astype(np.float64)


def fit_calibrator(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | float] | np.ndarray,
    method: CalibrationMethod = "platt",
) -> Calibrator:
    """Fit Platt (logistic) or isotonic calibration on validation/calibration data."""
    if method not in {"platt", "isotonic"}:
        raise ValueError(f"Unsupported calibration method '{method}'. Use 'platt' or 'isotonic'.")

    x, y = _validate_arrays(scores, labels)
    if method == "platt":
        if np.unique(y).size < 2:
            raise ValueError(
                "Platt scaling requires both positive (1) and negative (0) calibration labels."
            )
        model = LogisticRegression(solver="lbfgs")
        model.fit(x.reshape(-1, 1), y.astype(int))
    else:
        model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        model.fit(x, y)

    return Calibrator(method=method, model=model, n_fit_samples=int(x.size))


def evaluate_calibration(
    test_scores: Sequence[float] | np.ndarray,
    test_labels: Sequence[int | float] | np.ndarray,
    calibrator: Calibrator | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate ECE and Brier Score on held-out test data.

    Warns explicitly if no calibrator is provided, because raw composite
    confidence scores are not automatically calibrated probabilities.
    """
    scores, labels = _validate_arrays(test_scores, test_labels)
    warnings: list[str] = []

    if calibrator is not None:
        probs = calibrator.predict_proba(scores)
        calibrated = True
        method = calibrator.method
    else:
        probs = np.clip(scores, 0.0, 1.0)
        calibrated = False
        method = "uncalibrated"
        warnings.append(
            "Scores were evaluated without a fitted calibrator; raw confidence "
            "scores are composite indicators, not guaranteed probabilities."
        )

    ece_report = expected_calibration_error(probs, labels, n_bins=n_bins)
    brier = brier_score(probs, labels)

    return {
        "calibrated": calibrated,
        "method": method,
        "n_fit_samples": calibrator.n_fit_samples if calibrator is not None else 0,
        "n_samples": ece_report["n_samples"],
        "n_bins": n_bins,
        "ece": ece_report["ece"],
        "brier_score": brier,
        "bins": ece_report["bins"],
        "warnings": warnings,
    }
