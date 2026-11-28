#!/usr/bin/env python3
"""Compare original and active-learning surrogate versions on six locked V2 points."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
TRUTH = ROOT / "data" / "active_learning_confirmation_results_LOCKED.csv"
VERSIONS = {
    "original_256": (ROOT / "results" / "confirmation_predictions_original256.csv", OUT / "GCOAM_代理模型训练" / "models" / "model_selection.json"),
    "updated_286": (ROOT / "results" / "confirmation_predictions_updated286.csv", OUT / "GCOAM_代理模型训练_主动学习V2" / "models" / "model_selection.json"),
}
RULES = json.loads((ROOT / "retrain_decision_rules.json").read_text(encoding="utf-8"))
TARGETS = ["H_AUC_mean_mM_h", "H_AUC_max_mM_h", "H_relative50_coverage", "O2_mean_after_mM", "hypoxia_relief_points", "glucose_at_carrier_mM"]
CONTINUOUS = set(RULES["continuous_targets"])


def read(path):
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def suffix(model):
    return {"Gaussian_process": "gp", "Random_forest": "rf", "XGBoost": "xgb"}[model]


def main():
    truth = {r["active_learning_id"]: r for r in read(TRUTH)}
    rows = []
    for version, (prediction_path, selection_path) in VERSIONS.items():
        prediction_rows = read(prediction_path)
        predictions = {r["sample_id"]: r for r in prediction_rows}
        if not set(truth).issubset(predictions):
            if len(prediction_rows) != len(truth):
                raise ValueError(f"Prediction row count mismatch for {version}")
            predictions = dict(zip(truth, prediction_rows))
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        for sample_id, observed in truth.items():
            prediction = predictions[sample_id]
            for target in TARGETS:
                model = selection[target]
                pred = float(prediction[f"{target}_{suffix(model)}"])
                actual = float(observed[target])
                absolute = abs(pred - actual)
                relative = absolute / max(abs(actual), 1e-12)
                if target in CONTINUOUS:
                    metric, value = "relative_error", relative
                    acceptable = RULES["continuous_relative_error"]["acceptable"]
                    trigger = RULES["continuous_relative_error"]["active_learning_trigger"]
                else:
                    metric, value = "absolute_error", absolute
                    acceptable = RULES["threshold_absolute_error"]["acceptable"]
                    trigger = RULES["threshold_absolute_error"]["active_learning_trigger"]
                rows.append({
                    "version": version, "active_learning_id": sample_id, "source_pareto_id": observed["source_pareto_id"],
                    "target": target, "selected_model": model, "predicted": pred, "v2_confirmation": actual,
                    "absolute_error": absolute, "relative_error": relative, "decision_metric": metric,
                    "decision_value": value, "acceptable_limit": acceptable, "active_learning_trigger": trigger,
                    "pass_flag": "PASS" if value <= acceptable else "FAIL",
                    "action": "KEEP" if value <= acceptable else ("REVIEW" if value <= trigger else "ACTIVE_LEARNING"),
                })
    write(ROOT / "results" / "locked_confirmation_metrics.csv", rows)
    summary = []
    for version in VERSIONS:
        for target in TARGETS:
            rr = [r for r in rows if r["version"] == version and r["target"] == target]
            summary.append({
                "version": version, "target": target, "selected_model": rr[0]["selected_model"], "n": len(rr),
                "mae": float(np.mean([r["absolute_error"] for r in rr])),
                "median_relative_error": float(np.median([r["relative_error"] for r in rr])),
                "pass_count": sum(r["pass_flag"] == "PASS" for r in rr),
                "active_learning_count": sum(r["action"] == "ACTIVE_LEARNING" for r in rr),
            })
    write(ROOT / "results" / "locked_confirmation_summary.csv", summary)
    updated = [r for r in rows if r["version"] == "updated_286"]
    decision = "ACCEPT_UPDATED_MODEL" if all(r["action"] != "ACTIVE_LEARNING" for r in updated) else "SECOND_ACTIVE_LEARNING_REQUIRED"
    comparison = {}
    for target in TARGETS:
        old = next(r for r in summary if r["version"] == "original_256" and r["target"] == target)
        new = next(r for r in summary if r["version"] == "updated_286" and r["target"] == target)
        comparison[target] = {"old_mae": old["mae"], "new_mae": new["mae"], "mae_change_percent": 100 * (new["mae"] - old["mae"]) / max(old["mae"], 1e-12), "old_pass_count": old["pass_count"], "new_pass_count": new["pass_count"]}
    outcome = {"decision": decision, "confirmation_points": len(truth), "updated_failed_metrics": sum(r["pass_flag"] == "FAIL" for r in updated), "updated_active_learning_triggers": sum(r["action"] == "ACTIVE_LEARNING" for r in updated), "comparison": comparison, "confirmation_excluded_from_training": True}
    (ROOT / "results" / "locked_confirmation_decision.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2), encoding="utf-8")

    W, H = 1300, 650
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    draw.text((25, 18), "Locked confirmation MAE: original 256 vs updated 286", fill="#111827")
    for i, target in enumerate(TARGETS):
        y = 75 + i * 88
        old, new = comparison[target]["old_mae"], comparison[target]["new_mae"]
        maximum = max(old, new, 1e-12)
        draw.text((15, y + 18), target, fill="#111827")
        draw.rectangle((330, y, 330 + 700 * old / maximum, y + 28), fill="#94A3B8")
        draw.rectangle((330, y + 34, 330 + 700 * new / maximum, y + 62), fill="#2563EB")
        draw.text((1050, y + 5), f"old {old:.4g}", fill="#64748B")
        draw.text((1050, y + 37), f"new {new:.4g}", fill="#2563EB")
    image.save(ROOT / "figures" / "Fig_02_locked_confirmation_model_update.png")
    print(json.dumps(outcome, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
