"""Generate the standardized carrier candidate table from frozen V2 results."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read_by_id(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["candidate_id"]: row for row in csv.DictReader(handle)}


def main() -> Path:
    selected = read_by_id(RESULTS / "selected_candidates.csv")
    v2 = read_by_id(RESULTS / "pareto_v2_nominal_results.csv")
    robust = read_by_id(RESULTS / "robustness_ranking.csv")
    output = RESULTS / "results.csv"
    fields = [
        "candidate_id", "track", "carrier_design", "biofilm_thickness_um",
        "carrier_depth_fraction", "effective_source_multiplier",
        "GOx_activity_multiplier", "H2O2_AUC_mean_mM_h",
        "H2O2_AUC_max_mM_h", "H2O2_relative50_coverage",
        "O2_mean_after_mM", "hypoxia_relief_points",
        "glucose_at_carrier_mM", "robustness_order",
        "pass_probability", "median_rank", "top3_probability",
        "model_version", "run_version", "selection_role", "remarks",
    ]
    rows = []
    for candidate_id, nominal in v2.items():
        sel = selected[candidate_id]
        rob = robust[candidate_id]
        caveat = (
            "LOW-05 has oxygen-threshold risk under perturbation; "
            "Monte Carlo ranks are surrogate stress-test estimates."
            if candidate_id == "LOW-05"
            else "Nominal metrics independently recomputed with frozen 2D V2 solver; "
                 "Monte Carlo ranks are surrogate stress-test estimates."
        )
        rows.append({
            "candidate_id": candidate_id,
            "track": "赛道四：递送载体设计",
            "carrier_design": "GCO@AM parameterized composite carrier",
            "biofilm_thickness_um": nominal["biofilm_thickness_um"],
            "carrier_depth_fraction": nominal["carrier_depth_fraction"],
            "effective_source_multiplier": nominal["effective_source_multiplier"],
            "GOx_activity_multiplier": nominal["GOx_activity_multiplier"],
            "H2O2_AUC_mean_mM_h": nominal["H_AUC_mean_mM_h"],
            "H2O2_AUC_max_mM_h": nominal["H_AUC_max_mM_h"],
            "H2O2_relative50_coverage": nominal["H_relative50_coverage"],
            "O2_mean_after_mM": nominal["O2_mean_after_mM"],
            "hypoxia_relief_points": nominal["hypoxia_relief_points"],
            "glucose_at_carrier_mM": nominal["glucose_at_carrier_mM"],
            "robustness_order": rob["robustness_order"],
            "pass_probability": rob["pass_probability"],
            "median_rank": rob["median_rank"],
            "top3_probability": rob["top3_probability"],
            "model_version": "GP/RF/XGBoost active-learning V2, n=286",
            "run_version": "frozen-2D-V2-2026-09-13",
            "selection_role": sel["selection_role"],
            "remarks": caveat,
        })
    rows.sort(key=lambda row: int(row["robustness_order"]))
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated {output} with {len(rows)} candidates")
    return output


if __name__ == "__main__":
    main()
