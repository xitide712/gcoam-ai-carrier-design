"""Run targeting and safety evidence models and merge them with carrier results."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODULE_ROOT = ROOT / "src" / "GCOAM_靶向与安全规则模型"


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load model module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write an empty result table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> Path:
    targeting_dir = MODULE_ROOT / "targeting_model"
    safety_dir = MODULE_ROOT / "safety_model"
    targeting = load_module("gcoam_targeting_model", targeting_dir / "targeting_score.py")
    targeting_image = load_module("gcoam_targeting_image_model", targeting_dir / "targeting_image_model.py")
    targeting_robustness = load_module("gcoam_targeting_robustness", targeting_dir / "targeting_robustness.py")
    safety = load_module("gcoam_safety_model", safety_dir / "safety_constraints.py")

    targeting_image.run()
    targeting_robustness.run()

    targeting_output = RESULTS / "targeting_scores.csv"
    safety_output = RESULTS / "safety_screen_results.csv"
    target_rows = targeting.run(
        targeting_dir / "reference_cases.csv",
        targeting_output,
        targeting_dir / "config.json",
    )
    safety_rows = safety.run(
        safety_dir / "candidate_inputs.csv",
        safety_output,
        safety_dir / "config.json",
    )

    if len(target_rows) != 1:
        raise RuntimeError("The current platform-level targeting model expects exactly one paper case")
    target = target_rows[0]
    safety_by_id = {row["candidate_id"]: row for row in safety_rows}
    propagation_by_id = {row["candidate_id"]: row for row in read_rows(RESULTS / "targeting_uncertainty_propagation.csv")}
    carrier_rows = read_rows(RESULTS / "results.csv")

    merged: list[dict[str, object]] = []
    for row in carrier_rows:
        candidate_id = row["candidate_id"]
        if candidate_id not in safety_by_id:
            raise RuntimeError(f"Missing safety result for {candidate_id}")
        srow = safety_by_id[candidate_id]
        prow = propagation_by_id[candidate_id]
        merged.append({
            **row,
            "targeting_scope": "GCO@AM平台级基准研究证据；不可解释为候选间差异",
            "platform_targeting_score_0_100": target["raw_targeting_score_0_100"],
            "targeting_evidence_completeness_0_100": target["evidence_completeness_0_100"],
            "targeting_evidence_adjusted_score_0_100": target["evidence_adjusted_score_0_100"],
            "targeting_level": target["targeting_level"],
            "targeting_confidence": target["confidence_level"],
            "platform_combined_targeting_ratio": target["combined_targeting_ratio"],
            "platform_combined_targeting_95ci_low": target["combined_targeting_95ci_low"],
            "platform_combined_targeting_95ci_high": target["combined_targeting_95ci_high"],
            "targeting_image_spatial_cv_auc": target["image_cv_auc"],
            "targeting_image_spatial_cv_balanced_accuracy": target["image_cv_balanced_accuracy"],
            "targeting_preferred_image_model": target["preferred_image_model"],
            "targeting_preferred_image_auc": target["preferred_image_auc"],
            "targeting_preferred_image_balanced_accuracy": target["preferred_image_balanced_accuracy"],
            "targeting_weighted_mean_exposure_index_p2_5": prow["targeting_weighted_mean_exposure_index_p2_5"],
            "targeting_weighted_mean_exposure_index_p50": prow["targeting_weighted_mean_exposure_index_p50"],
            "targeting_weighted_mean_exposure_index_p97_5": prow["targeting_weighted_mean_exposure_index_p97_5"],
            "targeting_uncertainty_ranking_effect": prow["ranking_effect"],
            "safety_engineering_constraint_pass": srow["engineering_constraint_pass"],
            "safety_platform_evidence_pass": srow["wet_platform_evidence_pass"],
            "safety_evidence_coverage_pct": srow["safety_evidence_coverage_pct"],
            "safety_failed_constraints": srow["failed_constraints"],
            "safety_status": srow["integrated_status"],
        })

    output = RESULTS / "integrated_results.csv"
    write_rows(output, merged)
    print(
        f"Generated {targeting_output.name}, {safety_output.name}, and "
        f"{output.name} with {len(merged)} candidates"
    )
    return output


if __name__ == "__main__":
    main()
