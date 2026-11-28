"""Robustness checks and uncertainty propagation for the targeting evidence model."""

from __future__ import annotations

import csv
import itertools
import math
import random
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
RESULTS = PROJECT_ROOT / "results"
SEED = 20260927
MONTE_CARLO_DRAWS = 100_000


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample_variance(values: list[float]) -> float:
    center = sum(values) / len(values)
    return sum((value - center) ** 2 for value in values) / (len(values) - 1)


def quantile(sorted_values: list[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def fused_ratio(roi_logs: list[float], transwell_log: float, transwell_variance: float) -> tuple[float, float]:
    roi_variance_of_mean = sample_variance(roi_logs) / len(roi_logs)
    roi_weight = 1.0 / roi_variance_of_mean
    transwell_weight = 1.0 / transwell_variance
    combined_log = (roi_weight * (sum(roi_logs) / len(roi_logs)) + transwell_weight * transwell_log) / (roi_weight + transwell_weight)
    combined_se = math.sqrt(1.0 / (roi_weight + transwell_weight))
    return math.exp(combined_log), combined_se


def run() -> dict[str, float]:
    rows = read_csv(HERE / "targeting_replicates.csv")
    roi = [row for row in rows if row["assay"] == "Y_channel_ROI"]
    transwell = next(row for row in rows if row["assay"] == "Transwell_summary")
    target = [float(row["target_value"]) for row in roi]
    comparator = [float(row["comparator_value"]) for row in roi]
    ratios = [a / b for a, b in zip(target, comparator)]
    logs = [math.log(value) for value in ratios]

    target_mean = float(transwell["target_value"])
    comparator_mean = float(transwell["comparator_value"])
    target_sd = float(transwell["target_sd"])
    comparator_sd = float(transwell["comparator_sd"])
    target_n = int(transwell["target_n"])
    comparator_n = int(transwell["comparator_n"])
    transwell_log = math.log(target_mean / comparator_mean)
    transwell_variance = (
        target_sd ** 2 / (target_n * target_mean ** 2)
        + comparator_sd ** 2 / (comparator_n * comparator_mean ** 2)
    )
    full_ratio, full_se = fused_ratio(logs, transwell_log, transwell_variance)

    leave_one_out = []
    for omitted in range(len(logs)):
        retained = [value for index, value in enumerate(logs) if index != omitted]
        ratio, standard_error = fused_ratio(retained, transwell_log, transwell_variance)
        leave_one_out.append({
            "omitted_roi_pair": omitted + 1,
            "retained_pair_count": len(retained),
            "retained_species_geometric_mean_ratio": math.exp(sum(retained) / len(retained)),
            "combined_targeting_ratio": ratio,
            "combined_95ci_low": math.exp(math.log(ratio) - 1.96 * standard_error),
            "combined_95ci_high": math.exp(math.log(ratio) + 1.96 * standard_error),
            "relative_change_vs_full": ratio / full_ratio - 1.0,
        })
    write_csv(HERE / "targeting_roi_leave_one_out.csv", leave_one_out)

    observed_ratio = (sum(target) / len(target)) / (sum(comparator) / len(comparator))
    values = target + comparator
    permutation_statistics = []
    for positive_indices in itertools.combinations(range(len(values)), len(target)):
        positive = set(positive_indices)
        group_a = [value for index, value in enumerate(values) if index in positive]
        group_b = [value for index, value in enumerate(values) if index not in positive]
        permutation_statistics.append((sum(group_a) / len(group_a)) / (sum(group_b) / len(group_b)))
    exact_roi_p = sum(value >= observed_ratio - 1e-12 for value in permutation_statistics) / len(permutation_statistics)

    rng = random.Random(SEED)
    roi_variance_of_mean = sample_variance(logs) / len(logs)
    roi_weight = 1.0 / roi_variance_of_mean
    transwell_weight = 1.0 / transwell_variance
    simulated_ratios = []
    for _ in range(MONTE_CARLO_DRAWS):
        roi_sample = [logs[rng.randrange(len(logs))] for _ in range(len(logs))]
        simulated_transwell = rng.gauss(transwell_log, math.sqrt(transwell_variance))
        simulated_log = (
            roi_weight * (sum(roi_sample) / len(roi_sample))
            + transwell_weight * simulated_transwell
        ) / (roi_weight + transwell_weight)
        simulated_ratios.append(math.exp(simulated_log))
    simulated_ratios.sort()
    mc_low = quantile(simulated_ratios, 0.025)
    mc_median = quantile(simulated_ratios, 0.5)
    mc_high = quantile(simulated_ratios, 0.975)

    image_permutation = read_csv(HERE / "targeting_image_block_permutation.csv")[0]
    summary = {
        "full_combined_targeting_ratio": full_ratio,
        "analytic_95ci_low": math.exp(math.log(full_ratio) - 1.96 * full_se),
        "analytic_95ci_high": math.exp(math.log(full_ratio) + 1.96 * full_se),
        "leave_one_out_min_ratio": min(float(row["combined_targeting_ratio"]) for row in leave_one_out),
        "leave_one_out_max_ratio": max(float(row["combined_targeting_ratio"]) for row in leave_one_out),
        "leave_one_out_max_abs_relative_change": max(abs(float(row["relative_change_vs_full"])) for row in leave_one_out),
        "roi_exact_permutation_count": float(len(permutation_statistics)),
        "roi_exact_one_sided_p": exact_roi_p,
        "paired_direction_one_sided_sign_p": 1.0 / (2 ** len(ratios)),
        "image_block_exact_one_sided_p": float(image_permutation["one_sided_exact_p"]),
        "mc_draws": float(MONTE_CARLO_DRAWS),
        "mc_seed": float(SEED),
        "mc_targeting_ratio_p2_5": mc_low,
        "mc_targeting_ratio_p50": mc_median,
        "mc_targeting_ratio_p97_5": mc_high,
    }
    write_csv(HERE / "targeting_robustness_summary.csv", [
        {"metric": metric, "value": value, "scope": "existing_data_only_no_new_wet_lab"}
        for metric, value in summary.items()
    ])

    propagation = []
    candidates = read_csv(RESULTS / "pareto_v2_nominal_results.csv")
    for row in candidates:
        mean_auc = float(row["H_AUC_mean_mM_h"])
        max_auc = float(row["H_AUC_max_mM_h"])
        propagation.append({
            "candidate_id": row["candidate_id"],
            "selection_role": row["selection_role"],
            "nominal_H_AUC_mean_mM_h": mean_auc,
            "nominal_H_AUC_max_mM_h": max_auc,
            "targeting_weighted_mean_exposure_index_p2_5": mean_auc * mc_low,
            "targeting_weighted_mean_exposure_index_p50": mean_auc * mc_median,
            "targeting_weighted_mean_exposure_index_p97_5": mean_auc * mc_high,
            "targeting_weighted_max_exposure_index_p2_5": max_auc * mc_low,
            "targeting_weighted_max_exposure_index_p50": max_auc * mc_median,
            "targeting_weighted_max_exposure_index_p97_5": max_auc * mc_high,
            "ranking_effect": "unchanged_shared_platform_factor",
            "interpretation": "scenario_index_not_physical_H2O2_prediction",
        })
    write_csv(HERE / "targeting_uncertainty_propagation.csv", propagation)
    write_csv(RESULTS / "targeting_uncertainty_propagation.csv", propagation)
    return summary


if __name__ == "__main__":
    results = run()
    for key, value in results.items():
        print(f"{key}={value:.9g}")
