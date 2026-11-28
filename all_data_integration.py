"""Summarize every structured experimental input used by the GCO@AM project.

This module creates traceable, calculation-ready summaries from the two batches of
provided experimental data. It does not replace raw source files and does not promote
platform-level wet-lab evidence to candidate-specific evidence.
"""

from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw_experiment_sources"
RESULTS = ROOT / "results"
TARGETING = ROOT / "src" / "GCOAM_靶向与安全规则模型" / "targeting_model"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_manifest() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for batch in ("batch_1", "batch_2"):
        batch_root = RAW / batch
        for source in sorted(path for path in batch_root.rglob("*") if path.is_file()):
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            suffix = source.suffix.lower()
            role = {
                ".opju": "Origin_source_workbook",
                ".xlsx": "structured_experiment_data",
                ".csv": "structured_experiment_data",
                ".pdf": "flow_cytometry_source",
                ".tif": "targeting_fluorescence_source",
                ".docx": "experiment_note_or_ROI_table",
            }.get(suffix, "source_asset")
            rows.append({
                "batch": batch,
                "relative_path": source.relative_to(RAW).as_posix(),
                "bytes": source.stat().st_size,
                "sha256": digest,
                "role": role,
            })
    return rows


def experimental_summary() -> list[dict[str, object]]:
    endpoints = read_csv(RAW / "batch_1" / "deliverables" / "01_实验端点结构化数据.csv")
    flow = read_csv(RAW / "batch_1" / "deliverables" / "02_流式四象限数据.csv")
    gox = read_csv(RAW / "batch_1" / "deliverables" / "03_GOx动力学补充数据.csv")
    rows: list[dict[str, object]] = []

    def select(assay: str) -> list[dict[str, str]]:
        return [row for row in endpoints if row["assay"] == assay]

    cfu = {row["group"]: float(row["mean"]) for row in select("CFU")}
    cv = {row["group"]: float(row["mean"]) for row in select("crystal_violet_biofilm_mass")}
    control_cfu = cfu["Control"]
    control_cv = cv["Control"]
    for group in ("AM", "G@AM", "GC@AM", "CO@AM", "GCO@AM"):
        rows.append({
            "domain": "delivery_validation",
            "metric": "CFU_reduction_vs_control",
            "group": group,
            "value": 1.0 - cfu[group] / control_cfu,
            "unit": "fraction",
            "source": "batch_1/CFU.opju",
            "interpretation": "wet_lab_platform_comparison",
        })
        rows.append({
            "domain": "delivery_validation",
            "metric": "crystal_violet_reduction_vs_control",
            "group": group,
            "value": 1.0 - cv[group] / control_cv,
            "unit": "fraction",
            "source": "batch_1/结晶紫定量.opju",
            "interpretation": "wet_lab_platform_comparison",
        })

    hemo = [row for row in endpoints if row["assay"] == "hemolysis_absorbance"]
    neg = next(float(row["mean"]) for row in hemo if row["group"] == "NaCl_negative_control")
    pos = next(float(row["mean"]) for row in hemo if row["group"] == "Water_positive_control")
    for row in hemo:
        if row["group"] != "GCO@AM":
            continue
        rate = (float(row["mean"]) - neg) / (pos - neg) * 100.0
        rows.append({
            "domain": "safety_validation",
            "metric": "hemolysis_rate",
            "group": f"GCO@AM_{row['dose']}{row['dose_unit']}",
            "value": rate,
            "unit": "percent",
            "source": "batch_1/溶血.opju; batch_2/溶血.opju_identical_hash",
            "interpretation": "wet_lab_platform_safety",
        })

    mtt = [row for row in endpoints if row["assay"] == "MTT_absorbance"]
    control_mtt = next(float(row["mean"]) for row in mtt if row["dose"] == "0")
    for row in mtt:
        rows.append({
            "domain": "safety_validation",
            "metric": "relative_MTT_signal",
            "group": f"GCO@AM_{row['dose']}{row['dose_unit']}",
            "value": float(row["mean"]) / control_mtt * 100.0,
            "unit": "percent_of_untreated_signal",
            "source": "batch_1/mtt.opju; batch_2/mtt.opju_identical_hash",
            "interpretation": "metabolic_signal_not_blank_corrected_viability",
        })

    for row in flow:
        rows.append({
            "domain": "safety_validation",
            "metric": "total_apoptosis_Q1_plus_Q2",
            "group": row["group"],
            "value": float(row["Q1_plus_Q2_percent"]),
            "unit": "percent",
            "source": f"batch_1/{row['source_file']}",
            "interpretation": "paper_confirmed_total_apoptosis",
        })

    for assay in ("IL10", "IL6", "TGF_beta", "TNF_alpha"):
        for row in select(assay):
            rows.append({
                "domain": "safety_validation",
                "metric": assay,
                "group": row["group"],
                "value": float(row["mean"]),
                "unit": row["unit"],
                "source": f"batch_1/{row['source_file']}",
                "interpretation": "inflammation_or_repair_context",
            })

    for row in gox:
        if row["substrate"] != "glucose":
            continue
        rows.append({
            "domain": "reaction_validation",
            "metric": "GOx_delta_absorbance",
            "group": f"glucose_{row['substrate_concentration_mM']}mM",
            "value": float(row["delta_abs_mean"]),
            "unit": "absorbance_change",
            "source": "batch_1/补充数据.xlsx",
            "interpretation": "calibration_curve_with_unknown_absorbance_conversion",
        })

    # Replicate-level targeting evidence is kept in one model input table.
    targeting = read_csv(TARGETING / "targeting_replicates.csv")
    roi = [row for row in targeting if row["assay"] == "Y_channel_ROI"]
    sa = tuple(float(row["target_value"]) for row in roi)
    ec = tuple(float(row["comparator_value"]) for row in roi)
    for species, values in (("S_aureus", sa), ("E_coli", ec)):
        for index, value in enumerate(values, start=1):
            rows.append({
                "domain": "targeting_validation",
                "metric": "fluorescence_ROI_area",
                "group": f"{species}_area_{index}",
                "value": value,
                "unit": "document_labeled_area",
                "source": "batch_2/细菌靶向荧光/新建 DOCX 文档.docx",
                "interpretation": "three_reported_ROI_values",
            })
    rows.append({
        "domain": "targeting_validation",
        "metric": "S_aureus_to_E_coli_ROI_ratio",
        "group": "GCO@AM",
        "value": (sum(sa) / len(sa)) / (sum(ec) / len(ec)),
        "unit": "ratio",
        "source": "batch_2/细菌靶向荧光/TIF_and_ROI_table",
        "interpretation": "quantitative_species_selectivity",
    })
    paired_ratios = [a / b for a, b in zip(sa, ec)]
    log_ratios = [math.log(value) for value in paired_ratios]
    log_center = sum(log_ratios) / len(log_ratios)
    log_variance = sum((value - log_center) ** 2 for value in log_ratios) / (len(log_ratios) - 1) / len(log_ratios)
    rows.append({
        "domain": "targeting_validation",
        "metric": "S_aureus_to_E_coli_paired_ratio_mean",
        "group": "GCO@AM",
        "value": sum(paired_ratios) / len(paired_ratios),
        "unit": "ratio",
        "source": "batch_2/细菌靶向荧光/TIF_and_ROI_table",
        "interpretation": "paired_area_selectivity_summary",
    })
    transwell = next(row for row in targeting if row["assay"] == "Transwell_summary")
    target_mean = float(transwell["target_value"])
    comparator_mean = float(transwell["comparator_value"])
    target_sd = float(transwell["target_sd"])
    comparator_sd = float(transwell["comparator_sd"])
    target_n = int(transwell["target_n"])
    comparator_n = int(transwell["comparator_n"])
    transwell_ratio = target_mean / comparator_mean
    transwell_log = math.log(transwell_ratio)
    transwell_variance = (
        target_sd ** 2 / (target_n * target_mean ** 2)
        + comparator_sd ** 2 / (comparator_n * comparator_mean ** 2)
    )
    weight_roi = 1.0 / log_variance
    weight_transwell = 1.0 / transwell_variance
    combined_log = (weight_roi * log_center + weight_transwell * transwell_log) / (weight_roi + weight_transwell)
    combined_se = math.sqrt(1.0 / (weight_roi + weight_transwell))
    for metric, value, interpretation in (
        ("S_aureus_to_HUVEC_Transwell_ratio", transwell_ratio, "bacteria_layer_to_cell_layer_selectivity"),
        ("combined_targeting_ratio", math.exp(combined_log), "inverse_variance_log_ratio_fusion"),
        ("combined_targeting_ratio_95ci_low", math.exp(combined_log - 1.96 * combined_se), "normal_approximation"),
        ("combined_targeting_ratio_95ci_high", math.exp(combined_log + 1.96 * combined_se), "normal_approximation"),
    ):
        rows.append({
            "domain": "targeting_validation",
            "metric": metric,
            "group": "GCO@AM",
            "value": value,
            "unit": "ratio",
            "source": "batch_1/细胞靶向.opju; batch_2/细菌靶向荧光/TIF_and_ROI_table",
            "interpretation": interpretation,
        })
    image_metrics_path = TARGETING / "targeting_image_metrics.csv"
    if image_metrics_path.exists():
        image_metrics = {row["metric"]: float(row["value"]) for row in read_csv(image_metrics_path)}
        for metric in ("auc", "balanced_accuracy", "sensitivity", "specificity", "brier_score"):
            rows.append({
                "domain": "targeting_validation",
                "metric": f"image_spatial_CV_{metric}",
                "group": "S_aureus_vs_E_coli",
                "value": image_metrics[metric],
                "unit": "fraction",
                "source": "batch_2/细菌靶向荧光/金葡.tif; 大肠.tif",
                "interpretation": "internal_spatial_cross_validation_not_independent_biological_batches",
            })
    return rows


def main() -> None:
    manifest = source_manifest()
    summary = experimental_summary()
    write_csv(RESULTS / "all_source_manifest.csv", manifest)
    write_csv(RESULTS / "all_experimental_data_summary.csv", summary)
    print(f"Integrated {len(manifest)} source assets and {len(summary)} derived experimental records")


if __name__ == "__main__":
    main()
