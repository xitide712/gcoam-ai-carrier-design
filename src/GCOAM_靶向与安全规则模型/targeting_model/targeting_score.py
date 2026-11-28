from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def parse_float(value: str):
    value = (value or "").strip()
    return None if value == "" else float(value)


def parse_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def log_score(ratio: float | None, anchor: float) -> float | None:
    if ratio is None:
        return None
    if ratio <= 1:
        return 0.0
    return min(100.0, 100.0 * math.log(ratio) / math.log(anchor))


def sample_variance(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    center = sum(values) / len(values)
    return sum((value - center) ** 2 for value in values) / (len(values) - 1)


def read_statistical_evidence(path: Path) -> dict[str, float]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    roi = [row for row in rows if row["assay"] == "Y_channel_ROI"]
    transwell = next(row for row in rows if row["assay"] == "Transwell_summary")
    target = [float(row["target_value"]) for row in roi]
    comparator = [float(row["comparator_value"]) for row in roi]
    ratios = [a / b for a, b in zip(target, comparator)]
    log_ratios = [math.log(value) for value in ratios]
    roi_log_mean = sum(log_ratios) / len(log_ratios)
    roi_log_variance_of_mean = sample_variance(log_ratios) / len(log_ratios)

    target_mean = float(transwell["target_value"])
    comparator_mean = float(transwell["comparator_value"])
    target_sd = float(transwell["target_sd"])
    comparator_sd = float(transwell["comparator_sd"])
    target_n = int(transwell["target_n"])
    comparator_n = int(transwell["comparator_n"])
    transwell_ratio = target_mean / comparator_mean
    transwell_log_mean = math.log(transwell_ratio)
    transwell_log_variance = (
        target_sd ** 2 / (target_n * target_mean ** 2)
        + comparator_sd ** 2 / (comparator_n * comparator_mean ** 2)
    )
    roi_weight = 1.0 / roi_log_variance_of_mean
    transwell_weight = 1.0 / transwell_log_variance
    combined_log = (
        roi_weight * roi_log_mean + transwell_weight * transwell_log_mean
    ) / (roi_weight + transwell_weight)
    combined_se = math.sqrt(1.0 / (roi_weight + transwell_weight))
    return {
        "species_ratio_ratio_of_means": (sum(target) / len(target)) / (sum(comparator) / len(comparator)),
        "species_ratio_paired_mean": sum(ratios) / len(ratios),
        "species_ratio_geometric_mean": math.exp(roi_log_mean),
        "transwell_ratio_calculated": transwell_ratio,
        "combined_targeting_ratio": math.exp(combined_log),
        "combined_targeting_95ci_low": math.exp(combined_log - 1.96 * combined_se),
        "combined_targeting_95ci_high": math.exp(combined_log + 1.96 * combined_se),
    }


def read_image_metrics(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["metric"]: float(row["value"]) for row in csv.DictReader(handle)}


def read_image_model_selection(path: Path) -> dict[str, str | float]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    preferred = max(rows, key=lambda row: (float(row["balanced_accuracy"]), float(row["auc"])))
    return {
        "preferred_image_model": preferred["model"],
        "preferred_image_auc": float(preferred["auc"]),
        "preferred_image_balanced_accuracy": float(preferred["balanced_accuracy"]),
        "preferred_image_threshold": float(preferred["median_training_threshold"]) if preferred["median_training_threshold"] else math.nan,
    }


def score_row(
    row: dict,
    cfg: dict,
    statistical: dict[str, float] | None = None,
    image: dict[str, float] | None = None,
    image_selection: dict[str, str | float] | None = None,
) -> dict:
    ratio = parse_float(row.get("bacteria_cell_ratio", ""))
    species_ratio = parse_float(row.get("sa_ecoli_ratio", ""))
    species_grade = parse_float(row.get("species_evidence", ""))
    conjugation_grade = parse_float(row.get("conjugation_evidence", ""))
    n_rep = int(float(row.get("n_replicates") or 0))
    raw_roi = parse_bool(row.get("raw_roi_available", ""))
    receptor = parse_bool(row.get("receptor_verified", ""))

    ratio_component = log_score(ratio, cfg["ratio_anchor"])
    species_component = log_score(species_ratio, cfg["ratio_anchor"])
    if species_component is None and species_grade is not None:
        species_component = max(0.0, min(100.0, species_grade * 100.0))
    conjugation_component = None if conjugation_grade is None else max(0.0, min(100.0, conjugation_grade * 100.0))

    components = {
        "bacteria_cell_selectivity": ratio_component,
        "species_selectivity": species_component,
        "conjugation_evidence": conjugation_component,
    }
    available_weight = sum(cfg["weights"][k] for k, v in components.items() if v is not None)
    raw_score = None
    if available_weight:
        raw_score = sum(cfg["weights"][k] * v for k, v in components.items() if v is not None) / available_weight

    cp = cfg["confidence_points"]
    confidence = 0
    confidence += cp["bacteria_cell_ratio"] if ratio is not None else 0
    confidence += cp["species_ratio_quantitative"] if species_ratio is not None else (cp["species_result_qualitative"] if species_grade is not None else 0)
    confidence += cp["replicates_at_least_3"] if n_rep >= 3 else 0
    confidence += cp["raw_roi_available"] if raw_roi else 0
    confidence += cp["receptor_verified"] if receptor else 0

    adjusted = None if raw_score is None else raw_score * (0.5 + 0.5 * confidence / 100.0)
    if raw_score is None:
        level = "不可评分"
    elif raw_score >= cfg["interpretation"]["strong"]:
        level = "强靶向证据"
    elif raw_score >= cfg["interpretation"]["moderate"]:
        level = "中等靶向证据"
    else:
        level = "弱/不足靶向证据"
    confidence_level = "高" if confidence >= 80 else ("中" if confidence >= 50 else "低")

    statistical = statistical or {}
    image = image or {}
    image_selection = image_selection or {}
    return {
        **row,
        "ratio_component_0_100": "" if ratio_component is None else f"{ratio_component:.3f}",
        "species_component_0_100": "" if species_component is None else f"{species_component:.3f}",
        "conjugation_component_0_100": "" if conjugation_component is None else f"{conjugation_component:.3f}",
        "raw_targeting_score_0_100": "" if raw_score is None else f"{raw_score:.3f}",
        "evidence_completeness_0_100": str(confidence),
        "evidence_adjusted_score_0_100": "" if adjusted is None else f"{adjusted:.3f}",
        "targeting_level": level,
        "confidence_level": confidence_level,
        "species_ratio_ratio_of_means": f"{statistical.get('species_ratio_ratio_of_means', math.nan):.6f}",
        "species_ratio_paired_mean": f"{statistical.get('species_ratio_paired_mean', math.nan):.6f}",
        "species_ratio_geometric_mean": f"{statistical.get('species_ratio_geometric_mean', math.nan):.6f}",
        "transwell_ratio_calculated": f"{statistical.get('transwell_ratio_calculated', math.nan):.6f}",
        "combined_targeting_ratio": f"{statistical.get('combined_targeting_ratio', math.nan):.6f}",
        "combined_targeting_95ci_low": f"{statistical.get('combined_targeting_95ci_low', math.nan):.6f}",
        "combined_targeting_95ci_high": f"{statistical.get('combined_targeting_95ci_high', math.nan):.6f}",
        "image_patch_count": f"{image.get('patch_count', math.nan):.0f}",
        "image_cv_auc": f"{image.get('auc', math.nan):.6f}",
        "image_cv_balanced_accuracy": f"{image.get('balanced_accuracy', math.nan):.6f}",
        "preferred_image_model": image_selection.get("preferred_image_model", ""),
        "preferred_image_auc": f"{float(image_selection.get('preferred_image_auc', math.nan)):.6f}",
        "preferred_image_balanced_accuracy": f"{float(image_selection.get('preferred_image_balanced_accuracy', math.nan)):.6f}",
        "preferred_image_threshold": f"{float(image_selection.get('preferred_image_threshold', math.nan)):.6f}",
        "image_validation_scope": "空间四折内部图像验证；非独立生物批次",
        "allowed_interpretation": "同一实验方案下用于筛选；不是结合常数或训练模型预测",
    }


def run(
    input_path: Path,
    output_path: Path,
    config_path: Path = HERE / "config.json",
    replicate_path: Path = HERE / "targeting_replicates.csv",
    image_metrics_path: Path = HERE / "targeting_image_metrics.csv",
    image_ablation_path: Path = HERE / "targeting_image_ablation.csv",
):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    with input_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    statistical = read_statistical_evidence(replicate_path)
    image = read_image_metrics(image_metrics_path)
    image_selection = read_image_model_selection(image_ablation_path)
    results = [score_row(row, cfg, statistical, image, image_selection) for row in rows]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=HERE / "reference_cases.csv")
    parser.add_argument("--output", type=Path, default=HERE / "targeting_scores.csv")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    args = parser.parse_args()
    run(args.input, args.output, args.config)
