from pathlib import Path
import csv
import importlib.util


ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


target = load("targeting_score", ROOT / "targeting_model" / "targeting_score.py")
safety = load("safety_constraints", ROOT / "safety_model" / "safety_constraints.py")

target_rows = target.run(ROOT / "targeting_model" / "reference_cases.csv", ROOT / "targeting_model" / "targeting_scores.csv")
assert len(target_rows) == 1
assert target_rows[0]["targeting_level"] == "强靶向证据"
assert target_rows[0]["confidence_level"] == "高"
assert target_rows[0]["preferred_image_model"] == "red_mean_threshold_baseline"
assert float(target_rows[0]["preferred_image_balanced_accuracy"]) > 0.95

with (ROOT / "targeting_model" / "targeting_roi_leave_one_out.csv").open("r", encoding="utf-8-sig", newline="") as f:
    leave_one_out = list(csv.DictReader(f))
assert len(leave_one_out) == 3
assert all(float(row["combined_targeting_ratio"]) > 1.0 for row in leave_one_out)

with (ROOT / "targeting_model" / "targeting_robustness_summary.csv").open("r", encoding="utf-8-sig", newline="") as f:
    robustness = {row["metric"]: float(row["value"]) for row in csv.DictReader(f)}
assert robustness["mc_draws"] == 100000
assert robustness["mc_targeting_ratio_p2_5"] > 1.0
assert robustness["mc_targeting_ratio_p97_5"] > robustness["mc_targeting_ratio_p2_5"]

with (ROOT / "targeting_model" / "targeting_uncertainty_propagation.csv").open("r", encoding="utf-8-sig", newline="") as f:
    propagation = list(csv.DictReader(f))
assert len(propagation) == 6
assert all(row["ranking_effect"] == "unchanged_shared_platform_factor" for row in propagation)

safety_rows = safety.run(ROOT / "safety_model" / "candidate_inputs.csv", ROOT / "safety_model" / "safety_screen_results.csv")
by_id = {r["candidate_id"]: r for r in safety_rows}
assert by_id["BAL-01"]["engineering_constraint_pass"] == 1
assert by_id["LOW-05"]["engineering_constraint_pass"] == 0
assert by_id["LOW-05"]["failed_constraints"] == "O2_95%下界"
assert all(r["wet_platform_evidence_pass"] == 1 for r in safety_rows)

with (ROOT / "data" / "external_literature_evidence.csv").open("r", encoding="utf-8-sig", newline="") as f:
    literature = list(csv.DictReader(f))
assert len(literature) >= 15
assert all(r["usable_as_project_training_label"] == "No" for r in literature)

print("ALL TESTS PASSED")
