"""Reproduce the fluorescence-image discrimination analysis from the two source TIFF files.

The spatial patch split avoids placing neighboring quadrants in both train and test
within the same fold. It is an internal image-level diagnostic, not independent
biological-batch validation.
"""

from __future__ import annotations

import csv
import itertools
import math
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
RAW_IMAGES = PROJECT_ROOT / "data" / "raw_experiment_sources" / "batch_2" / "细菌靶向荧光"
FEATURES = ("mean_red", "sd_red", "p90_red", "bright_fraction", "gradient")


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def image_tiles(path: Path, label: int, image_name: str, tile_size: int = 30) -> list[dict[str, object]]:
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    height, width, _ = image.shape
    rows: list[dict[str, object]] = []
    patch_id = 0
    for y0 in range(0, height - tile_size + 1, tile_size):
        for x0 in range(0, width - tile_size + 1, tile_size):
            red = image[y0:y0 + tile_size, x0:x0 + tile_size, 0]
            horizontal = np.abs(np.diff(red, axis=1)).ravel()
            vertical = np.abs(np.diff(red, axis=0)).ravel()
            gradient = float(np.concatenate((horizontal, vertical)).mean())
            patch_id += 1
            rows.append({
                "patch_id": f"{image_name}_{patch_id:03d}",
                "image_class": image_name,
                "label": label,
                "spatial_fold": (1 if x0 >= width / 2 else 0) + (2 if y0 >= height / 2 else 0),
                "x": x0,
                "y": y0,
                "mean_red": float(red.mean()),
                "sd_red": float(red.std(ddof=0)),
                "p90_red": float(np.percentile(red, 90, method="linear")),
                "bright_fraction": float((red >= 32).mean()),
                "gradient": gradient,
            })
    return rows


def matrix(rows: list[dict[str, object]], features: tuple[str, ...] = FEATURES) -> np.ndarray:
    return np.asarray([[float(row[name]) for name in features] for row in rows], dtype=np.float64)


def standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    means = train.mean(axis=0)
    sds = train.std(axis=0, ddof=1)
    sds = np.maximum(sds, 1e-9)
    return (train - means) / sds, (test - means) / sds, means, sds


def fit_logistic(x: np.ndarray, y: np.ndarray, penalty: float = 0.25, iterations: int = 3500, lr: float = 0.04) -> np.ndarray:
    weights = np.zeros(x.shape[1] + 1, dtype=np.float64)
    for iteration in range(iterations):
        probabilities = sigmoid(weights[0] + x @ weights[1:])
        error = probabilities - y
        gradient = np.empty_like(weights)
        gradient[0] = error.mean()
        gradient[1:] = (x.T @ error) / len(x) + penalty * weights[1:] / len(x)
        step = lr / math.sqrt(1.0 + iteration / 500.0)
        weights -= step * gradient
    return weights


def auc_score(y: np.ndarray, probability: np.ndarray) -> float:
    positive = probability[y == 1]
    negative = probability[y == 0]
    comparisons = (positive[:, None] > negative[None, :]).sum()
    ties = (positive[:, None] == negative[None, :]).sum()
    return float((comparisons + 0.5 * ties) / (len(positive) * len(negative)))


def metric_rows(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    prediction = (probability >= 0.5).astype(int)
    tp = int(((prediction == 1) & (y == 1)).sum())
    tn = int(((prediction == 0) & (y == 0)).sum())
    fp = int(((prediction == 1) & (y == 0)).sum())
    fn = int(((prediction == 0) & (y == 1)).sum())
    sensitivity = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    return {
        "patch_count": float(len(y)),
        "auc": auc_score(y, probability),
        "accuracy": float((prediction == y).mean()),
        "balanced_accuracy": (sensitivity + specificity) / 2.0,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "brier_score": float(np.mean((probability - y) ** 2)),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def spatial_cv(rows: list[dict[str, object]], features: tuple[str, ...]) -> tuple[np.ndarray, dict[str, float]]:
    x_all = matrix(rows, features)
    y_all = np.asarray([int(row["label"]) for row in rows], dtype=int)
    folds = np.asarray([int(row["spatial_fold"]) for row in rows], dtype=int)
    probability = np.zeros(len(rows), dtype=np.float64)
    for fold in range(4):
        train_index = folds != fold
        test_index = folds == fold
        x_train, x_test, _, _ = standardize(x_all[train_index], x_all[test_index])
        weights = fit_logistic(x_train, y_all[train_index])
        probability[test_index] = sigmoid(weights[0] + x_test @ weights[1:])
    return probability, metric_rows(y_all, probability)


def balanced_accuracy(y: np.ndarray, prediction: np.ndarray) -> float:
    sensitivity = ((prediction == 1) & (y == 1)).sum() / max(1, (y == 1).sum())
    specificity = ((prediction == 0) & (y == 0)).sum() / max(1, (y == 0).sum())
    return float((sensitivity + specificity) / 2.0)


def threshold_baseline(rows: list[dict[str, object]]) -> dict[str, float]:
    score = np.asarray([float(row["mean_red"]) for row in rows], dtype=np.float64)
    y = np.asarray([int(row["label"]) for row in rows], dtype=int)
    folds = np.asarray([int(row["spatial_fold"]) for row in rows], dtype=int)
    prediction = np.zeros(len(rows), dtype=int)
    thresholds = []
    for fold in range(4):
        train = folds != fold
        test = folds == fold
        unique = np.unique(score[train])
        candidates = np.concatenate((
            [unique[0] - 1e-9],
            (unique[:-1] + unique[1:]) / 2.0,
            [unique[-1] + 1e-9],
        ))
        best = max(candidates, key=lambda threshold: (balanced_accuracy(y[train], (score[train] >= threshold).astype(int)), -threshold))
        thresholds.append(float(best))
        prediction[test] = (score[test] >= best).astype(int)
    sensitivity = ((prediction == 1) & (y == 1)).sum() / (y == 1).sum()
    specificity = ((prediction == 0) & (y == 0)).sum() / (y == 0).sum()
    return {
        "auc": auc_score(y, score),
        "accuracy": float((prediction == y).mean()),
        "balanced_accuracy": float((sensitivity + specificity) / 2.0),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "median_training_threshold": float(np.median(thresholds)),
    }


def exact_spatial_block_permutation(rows: list[dict[str, object]]) -> dict[str, float]:
    # Eight blocks = two source images x four spatial quadrants.  The statistic is
    # the difference in block-level mean red intensity, avoiding patch-level
    # pseudoreplication in the inferential test.
    groups: dict[tuple[str, int], list[float]] = {}
    labels: dict[tuple[str, int], int] = {}
    for row in rows:
        key = (str(row["image_class"]), int(row["spatial_fold"]))
        groups.setdefault(key, []).append(float(row["mean_red"]))
        labels[key] = int(row["label"])
    keys = sorted(groups)
    block_score = np.asarray([np.mean(groups[key]) for key in keys], dtype=np.float64)
    true_positive = {index for index, key in enumerate(keys) if labels[key] == 1}
    observed = float(block_score[list(true_positive)].mean() - block_score[[i for i in range(len(keys)) if i not in true_positive]].mean())
    distribution = []
    for positive in itertools.combinations(range(len(keys)), len(true_positive)):
        positive = set(positive)
        statistic = float(block_score[list(positive)].mean() - block_score[[i for i in range(len(keys)) if i not in positive]].mean())
        distribution.append(statistic)
    exceed = sum(value >= observed - 1e-12 for value in distribution)
    return {
        "block_count": float(len(keys)),
        "permutation_count": float(len(distribution)),
        "observed_mean_red_difference": observed,
        "one_sided_exact_p": exceed / len(distribution),
        "null_95th_percentile": float(np.percentile(distribution, 95, method="linear")),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run() -> dict[str, float]:
    rows = image_tiles(RAW_IMAGES / "金葡.tif", 1, "S_aureus")
    rows.extend(image_tiles(RAW_IMAGES / "大肠.tif", 0, "E_coli"))
    x_all = matrix(rows)
    y_all = np.asarray([int(row["label"]) for row in rows], dtype=int)
    folds = np.asarray([int(row["spatial_fold"]) for row in rows], dtype=int)
    cv_probability = np.zeros(len(rows), dtype=np.float64)
    for fold in range(4):
        train_index = folds != fold
        test_index = folds == fold
        x_train, x_test, _, _ = standardize(x_all[train_index], x_all[test_index])
        weights = fit_logistic(x_train, y_all[train_index])
        cv_probability[test_index] = sigmoid(weights[0] + x_test @ weights[1:])

    x_scaled, _, means, sds = standardize(x_all, x_all)
    full_weights = fit_logistic(x_scaled, y_all)
    full_probability = sigmoid(full_weights[0] + x_scaled @ full_weights[1:])
    for index, row in enumerate(rows):
        row["cv_target_probability"] = float(cv_probability[index])
        row["full_model_probability"] = float(full_probability[index])

    metrics = metric_rows(y_all, cv_probability)
    metrics["S_aureus_mean_cv_probability"] = float(cv_probability[y_all == 1].mean())
    metrics["E_coli_mean_cv_probability"] = float(cv_probability[y_all == 0].mean())
    metrics["independent_biological_batches"] = 0.0
    write_csv(HERE / "targeting_image_patch_features.csv", rows)
    write_csv(HERE / "targeting_image_metrics.csv", [
        {
            "metric": name,
            "value": value,
            "scope": "spatial_four_fold_internal_validation_on_two_source_images",
        }
        for name, value in metrics.items()
    ])
    parameter_rows = [
        {"term": "intercept", "training_mean": "", "training_sd": "", "coefficient": float(full_weights[0])}
    ]
    parameter_rows.extend(
        {
            "term": name,
            "training_mean": float(means[index]),
            "training_sd": float(sds[index]),
            "coefficient": float(full_weights[index + 1]),
        }
        for index, name in enumerate(FEATURES)
    )
    write_csv(HERE / "targeting_image_model_parameters.csv", parameter_rows)
    baseline = threshold_baseline(rows)
    ablation_rows = [{
        "model": "red_mean_threshold_baseline",
        "features": "mean_red",
        "auc": baseline["auc"],
        "accuracy": baseline["accuracy"],
        "balanced_accuracy": baseline["balanced_accuracy"],
        "sensitivity": baseline["sensitivity"],
        "specificity": baseline["specificity"],
        "brier_score": "",
        "median_training_threshold": baseline["median_training_threshold"],
    }]
    feature_sets = [("full_logistic", FEATURES)]
    feature_sets.extend((f"drop_{name}", tuple(feature for feature in FEATURES if feature != name)) for name in FEATURES)
    feature_sets.append(("mean_red_logistic", ("mean_red",)))
    for model_name, feature_set in feature_sets:
        _, result = spatial_cv(rows, feature_set)
        ablation_rows.append({
            "model": model_name,
            "features": ";".join(feature_set),
            "auc": result["auc"],
            "accuracy": result["accuracy"],
            "balanced_accuracy": result["balanced_accuracy"],
            "sensitivity": result["sensitivity"],
            "specificity": result["specificity"],
            "brier_score": result["brier_score"],
            "median_training_threshold": "",
        })
    write_csv(HERE / "targeting_image_ablation.csv", ablation_rows)
    permutation = exact_spatial_block_permutation(rows)
    write_csv(HERE / "targeting_image_block_permutation.csv", [{
        **permutation,
        "scope": "exact_label_permutation_on_8_image_quadrant_blocks_using_mean_red",
        "limitation": "internal_image_separation_not_independent_biological_validation",
    }])
    return metrics


if __name__ == "__main__":
    result = run()
    for key, value in result.items():
        print(f"{key}={value:.9g}")
